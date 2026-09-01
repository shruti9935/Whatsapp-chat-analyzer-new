"""Question answering over a parsed WhatsApp export.

A 205k-message chat is far too big to hand to a model on every question, so a
question is answered from two things instead:

  * a compact FACTS block -- the same aggregates the dashboard already computes,
    which is what most questions ("who talks more", "busiest month") actually
    need, and which the model must not recompute by eye; and
  * EXCERPTS -- the handful of messages that best match the question, pulled
    from an in-memory inverted index and widened into short conversation
    windows so a quoted line still has the reply that followed it.

Nothing else from the chat reaches the model.
"""

import math
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd

import helper

DEFAULT_MODEL = 'gemini-3.7-flash'
KEY_ENV = 'GEMINI_API_KEY'

# Letters and digits in any script; keeps Hinglish and emoji-free tokens.
TOKEN_RE = re.compile(r'[^\W_]+', re.UNICODE)

# Excerpt budget. Roughly 8k tokens of transcript -- enough for a real answer,
# small enough that a follow-up question is still cheap.
MAX_EXCERPT_CHARS = 18000
WINDOW = 2          # messages of context kept either side of a hit
TOP_HITS = 45

# Replaying the whole conversation costs input tokens on every question and
# grows without bound. Answers can run to 1600 tokens each, so a turn count
# alone is not a budget -- cap the characters too.
MAX_HISTORY_TURNS = 8
MAX_HISTORY_CHARS = 4000

# A question can name a period that no message actually spells out -- "July 2026"
# is a timestamp, not a word anyone typed. Without this, such a question reached
# only the handful of messages containing the string "july", from any year.
MONTHS = {name.lower(): i for i, name in enumerate(helper.MONTH_ORDER, 1)}
MONTH_ABBR = {name.lower()[:3]: i for i, name in enumerate(helper.MONTH_ORDER, 1)}
MONTH_ABBR['sept'] = 9

# Month names that are ordinary English words too. Standing alone, "we may go"
# and "the long march" would scope an answer to a month nobody asked about, so
# these count as a period only when a year sits beside them.
AMBIGUOUS_MONTHS = {'may', 'march', 'august'}

# When a period is named but nothing in the question narrows it ("what did we
# talk about in July?"), walk the period evenly rather than returning the few
# messages that happen to share a word with the question.
SCOPE_SAMPLE = 80
SCOPE_MIN_HITS = 12

# The shortest prefix any two related words must share. Also the bucket width of
# the stem table, which is why it is a constant rather than a local.
STEM_FLOOR = 4

# An inflection is weaker evidence than the word itself: "travelling" answers a
# question about "travel", "travis" does not, and once both are candidates only
# a weight separates them.
INFLECTION_WEIGHT = 0.4

SYSTEM_PROMPT = """You are an analyst reading one specific WhatsApp conversation.

You are given:
  * FACTS -- statistics computed exactly from the full export. Trust these
    numbers over any counting you might do yourself, and quote them when asked
    about volumes, rankings or dates.
  * EXCERPTS -- messages retrieved as relevant to the question, in the form
    [date, time] sender: message. These are a small sample, not the whole chat.
    Their header says which words were actually searched for; if it reports that
    a word of the question appears nowhere in the chat, say so plainly instead
    of treating the excerpts as being about it. When the header says the
    excerpts are a sample spread across a period, treat them as representative:
    name the recurring themes you can see, with a short example each, and note
    that they come from a sample rather than the whole period.

Rules:
  * Ground every claim in the FACTS or the EXCERPTS. Never invent a message, a
    date, or a number.
  * Quote sparingly and verbatim, with the date and sender attached.
  * If the excerpts do not contain what was asked, say what you could not find
    and suggest a more specific question -- do not guess.
  * The chat is largely Hinglish. Answer in English unless asked otherwise, and
    quote messages in their original language.
  * Be concise and concrete. Short paragraphs or bullets, no preamble."""


# --------------------------------------------------------------------------- #
# credentials
# --------------------------------------------------------------------------- #

def api_key():
    """The Gemini key from the environment, else from the project's .env."""
    key = os.environ.get(KEY_ENV)
    if key:
        return key.strip()

    env_file = Path(__file__).parent / '.env'
    if env_file.exists():
        for line in env_file.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line.startswith(KEY_ENV + '='):
                return line.split('=', 1)[1].strip().strip('"').strip("'")
    return None


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #

class ChatIndex:
    """Everything retrieval needs, built once per upload (~0.3s on 200k rows).

    The three parallel lists are not a micro-optimisation: rendering excerpts
    through ``df.iloc[j]`` materialises a Series per row, which cost more than
    the search itself. Reading them from plain lists is an order of magnitude
    cheaper and keeps the DataFrame out of the hot path entirely.
    """

    def __init__(self, df):
        self.dates = df['date'].tolist()
        self.users = df['user'].astype(str).tolist()
        self.messages = df['message'].astype(str).tolist()
        self.n = max(len(self.messages), 1)

        postings = {}
        for i, message in enumerate(self.messages):
            for token in set(TOKEN_RE.findall(message.lower())):
                postings.setdefault(token, []).append(i)
        self.postings = postings

        # prefix -> tokens starting with it. Without this, finding the forms of
        # a query word meant a linear scan of all 30k keys, per word, per query.
        stems = {}
        for token in postings:
            stems.setdefault(token[:STEM_FLOOR], []).append(token)
        self.stems = stems

        # Rows grouped by calendar period, so a question naming a month or a
        # year reaches messages by their timestamp rather than their text.
        # .indices gives positional rows, which is what the parallel lists above
        # are indexed by; the DataFrame's own index need not start at zero.
        ym = pd.Series((df['date'].dt.year * 100 + df['date'].dt.month).to_numpy())
        self.by_month, self.by_year = {}, {}
        for key, positions in ym.groupby(ym).indices.items():   # NaT drops out
            key = int(key)
            rows = positions.tolist()
            self.by_month['%04d-%02d' % (key // 100, key % 100)] = rows
            self.by_year.setdefault('%04d' % (key // 100), []).extend(rows)
        for rows in self.by_year.values():
            rows.sort()

    def __len__(self):
        return len(self.messages)


def build_index(df):
    return ChatIndex(df)


def _query_terms(question):
    terms = set(TOKEN_RE.findall(question.lower()))
    return [t for t in terms if len(t) > 1 and t not in helper.STOP_WORDS]


def _stem(term):
    """How much of a query word a token must share to count as one of its forms.

    A flat four characters was too loose on long words: "photosynthesis" matched
    "photos" and "photographer", "blockchain" matched "blocked", and the model
    was then handed a pile of unrelated messages labelled as matches. Keeping
    all but the last two characters scales the cut with the word, so "argue"
    still reaches "arguing" while "photosynthesis" reaches nothing.
    """
    return term[:max(STEM_FLOOR, len(term) - 2)]


def _candidates(index, term):
    """(token, weight) pairs for one query word: the word itself, then its forms."""
    found = [(term, 1.0)] if term in index.postings else []
    if len(term) < 5:
        return found

    stem = _stem(term)
    bucket = index.stems.get(term[:STEM_FLOOR], ())
    forms = [t for t in bucket if t != term and t.startswith(stem)]
    forms.sort(key=lambda t: len(index.postings[t]), reverse=True)
    return found + [(t, INFLECTION_WEIGHT) for t in forms[:5]]


def _date_scope(index, question):
    """The rows a question's named period covers, if it names one.

    Returns (rows, label, consumed): matching rows oldest-first, a phrase for
    the prompt, and the question words the period used up. Those words must not
    also be scored as keywords -- otherwise "july" pulls in every message that
    mentions a holiday, from any year, and outranks the period itself.
    """
    words = TOKEN_RE.findall(question.lower())
    years = [w for w in words if len(w) == 4 and w.isdigit() and '1990' <= w <= '2099']

    # Abbreviations are only safe next to a year: "mar", "sep" and "aug" are far
    # too easy to hit by accident on their own.
    table = dict(MONTHS, **MONTH_ABBR) if years else MONTHS
    months = [(w, table[w]) for w in words
              if w in table and (years or w not in AMBIGUOUS_MONTHS)]
    if not months and not years:
        return None, None, set()

    consumed = {w for w, _ in months} | set(years)

    if months and years:
        keys = sorted({'%s-%02d' % (y, m) for y in years for _, m in months})
        source = index.by_month
    elif months:
        # No year given, so every occurrence of that month in the chat.
        wanted = {m for _, m in months}
        keys = sorted(k for k in index.by_month if int(k[5:]) in wanted)
        source = index.by_month
    else:
        keys = sorted(set(years))
        source = index.by_year

    rows = sorted(i for key in keys for i in source.get(key, ()))
    return rows, ', '.join(keys) or ', '.join(sorted(consumed)), consumed


def search(index, question, k=TOP_HITS):
    """Best-matching rows, plus what they matched on.

    Returns (rows, matched, missing, note): the hits, the chat words actually
    searched, the question words that appear nowhere in the chat, and how a
    named period changed the result. The caller passes all three on to the
    model -- a bare hit count gave it no way to tell "45 messages about this"
    from "45 messages sharing a prefix".
    """
    scope, label, consumed = _date_scope(index, question)

    scores = Counter()
    weights, matched, missing = {}, [], []

    for word in _query_terms(question):
        if word in consumed:
            continue
        found = _candidates(index, word)
        if found:
            matched.extend(token for token, _ in found)
        else:
            missing.append(word)
        for token, weight in found:
            weights[token] = max(weights.get(token, 0.0), weight)

    within = None if scope is None else set(scope)
    for token, weight in weights.items():
        rows = index.postings[token]
        # A term in a quarter of all messages ("ok", "hn") separates nothing and
        # would swamp the score with thousands of irrelevant hits.
        if len(rows) > index.n * 0.25:
            continue
        idf = math.log(1 + index.n / len(rows)) * weight
        for i in rows:
            if within is None or i in within:
                scores[i] += idf

    hits = [i for i, _ in scores.most_common(k)]

    if scope is None:
        return hits, matched, missing, None
    if not scope:
        return [], matched, missing, 'the chat has no messages from %s at all' % label
    if len(hits) >= SCOPE_MIN_HITS:
        return hits, matched, missing, 'restricted to %s' % label

    # Spend the sample on messages that carry a topic. Blank lines, media
    # placeholders and join/leave notices fill the excerpt budget with nothing.
    pool = [i for i in scope
            if index.users[i] != 'group_notification'
            and index.messages[i].strip()
            and not helper.MEDIA_RE.search(index.messages[i])] or scope
    step = max(1, len(pool) // SCOPE_SAMPLE)
    sample = pool[::step][:SCOPE_SAMPLE]
    note = ('restricted to %s; the question named nothing to search for within '
            'it, so these are %d messages spread evenly across the %d sent in '
            'that period -- a sample of it, not all of it'
            % (label, len(sample), len(pool)))
    return sorted(set(hits) | set(sample)), matched, missing, note


def excerpts(index, rows, window=WINDOW, max_chars=MAX_EXCERPT_CHARS):
    """Render hits as transcript windows, oldest first, with gaps marked."""
    if not rows:
        return ''

    keep = set()
    for i in rows:
        keep.update(range(max(0, i - window), min(len(index), i + window + 1)))

    out, total, previous = [], 0, None
    for j in sorted(keep):
        if previous is not None and j != previous + 1:
            out.append('...')
        stamp = index.dates[j]
        stamp = ('unknown date' if pd.isna(stamp)
                 else stamp.strftime('%d %b %Y, %H:%M'))
        line = '[%s] %s: %s' % (stamp, index.users[j], index.messages[j].strip())

        total += len(line) + 1
        if total > max_chars:
            out.append('... (further matches omitted)')
            break
        out.append(line)
        previous = j

    return '\n'.join(out)


# --------------------------------------------------------------------------- #
# facts
# --------------------------------------------------------------------------- #

def _people(df):
    return [u for u in df['user'].unique().tolist() if u != 'group_notification']


def facts(df, bundle):
    """The dashboard's own numbers, flattened into a block the model can read.

    ``bundle`` is what app.py's ``analyse(text, 'Overall')`` already computed and
    cached to draw the charts. Recomputing those five aggregates here cost 1.9s
    per upload for identical results.
    """
    lines = []

    # min/max skip NaT and groupby drops it, so none of this needs the dropna()
    # copy of the whole frame that used to sit here.
    first, last = df['date'].min(), df['date'].max()
    if pd.notna(first):
        lines.append('Date range: %s to %s (%d days)' % (
            first.strftime('%d %b %Y'), last.strftime('%d %b %Y'),
            df['only_date'].nunique()))

    messages, words, media, links = bundle['stats']
    lines.append('Totals: %d messages, %d words, %d media, %d links'
                 % (messages, words, media, links))

    # The one figure the dashboard does not already hold: it charts who is
    # busiest, but never breaks words/media/links down per person.
    lines.append('')
    lines.append('Per participant:')
    per_user = helper.stats_by_user(df)
    for person in _people(df):
        row = per_user.loc[person]
        lines.append('  %s: %d messages, %d words, %d media, %d links'
                     % (person, row['messages'], row['words'],
                        row['media'], row['links']))

    week = bundle['week']
    lines.append('')
    lines.append('Messages by weekday: '
                 + ', '.join('%s %d' % (d, int(v)) for d, v in week.items()))

    hours = df.groupby('period').size().sort_index()
    if not hours.empty:
        busiest = hours.sort_values(ascending=False).head(5)
        lines.append('Busiest hours: '
                     + ', '.join('%s %d' % (h, int(v)) for h, v in busiest.items()))

    monthly = bundle['monthly']
    if not monthly.empty:
        lines.append('')
        lines.append('Messages per month:')
        lines.append('  ' + ', '.join('%s %d' % (t, int(m)) for t, m
                                      in zip(monthly['time'], monthly['message'])))

    common = bundle['common']
    if not common.empty:
        lines.append('')
        lines.append('Most common words (stop words removed): '
                     + ', '.join('%s %d' % (w, int(c)) for w, c
                                 in zip(common['word'], common['count'])))

    emojis = bundle['emoji']
    if not emojis.empty:
        top = emojis.head(12)
        lines.append('Most used emoji: '
                     + ', '.join('%s %d' % (e, int(c)) for e, c
                                 in zip(top['emoji'], top['count'])))

    return '\n'.join(lines)


def build_prompt(index, question):
    """The per-question half of the prompt: what was retrieved, and the ask.

    The FACTS ride in the system instruction instead, because they are identical
    for every question in a conversation and belong in the stable prefix.
    """
    hits, matched, missing, scope = search(index, question)
    sample = excerpts(index, hits)

    notes = []
    if scope:
        notes.append(scope)
    if matched:
        notes.append('searched for: ' + ', '.join(sorted(set(matched))[:12]))
    if missing:
        notes.append('these words of the question appear NOWHERE in the chat: '
                     + ', '.join(sorted(set(missing))))
    header = ('EXCERPTS (%d matching messages with surrounding context%s)'
              % (len(hits), '; ' + '; '.join(notes) if notes else ''))

    if not sample:
        sample = ('(no message matched the words in this question -- answer from '
                  'the FACTS alone, and say that no specific messages were found)')

    return '%s\n========\n%s\n\nQUESTION\n========\n%s' % (header, sample, question)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #

_CLIENTS = {}


def _client():
    """One client per key, reused.

    Each google-genai client owns an httpx connection pool, so building one per
    question meant a fresh TLS handshake to the API on every message sent.
    """
    key = api_key()
    if not key:
        raise RuntimeError(
            'No %s found. Add it to the .env file in the project folder, or set '
            'it as an environment variable, then reload the page.' % KEY_ENV)

    if key not in _CLIENTS:
        from google import genai  # imported lazily so the dashboard runs without it
        _CLIENTS[key] = genai.Client(api_key=key)
    return _CLIENTS[key]


def _recent(history):
    """The tail of the conversation, under both the turn and character budget."""
    kept, total = [], 0
    for turn in reversed(history[-MAX_HISTORY_TURNS:]):
        total += len(turn['content'])
        if total > MAX_HISTORY_CHARS and kept:
            break
        kept.append(turn)
    return list(reversed(kept))


def answer_stream(index, question, history, cached_facts, model=None):
    """Yield the answer in chunks, for st.write_stream."""
    from google.genai import types

    client = _client()
    contents = []

    # Prior turns keep follow-ups ("and in 2024?") meaningful. Each one carried
    # its own excerpts already, so only the plain text is replayed.
    for turn in _recent(history):
        role = 'user' if turn['role'] == 'user' else 'model'
        contents.append(types.Content(
            role=role, parts=[types.Part(text=turn['content'])]))

    contents.append(types.Content(
        role='user', parts=[types.Part(text=build_prompt(index, question))]))

    config = types.GenerateContentConfig(
        system_instruction='%s\n\nFACTS\n=====\n%s' % (SYSTEM_PROMPT, cached_facts),
        temperature=0.3,
        max_output_tokens=1600,
        # Thinking adds seconds per turn and buys little on grounded lookup.
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        # No tools are declared; disabling AFC just silences the SDK's warning.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    stream = client.models.generate_content_stream(
        model=model or os.environ.get('GEMINI_MODEL', DEFAULT_MODEL),
        contents=contents,
        config=config,
    )

    finish = None
    for chunk in stream:
        if chunk.text:
            yield chunk.text
        candidates = getattr(chunk, 'candidates', None)
        if candidates:
            finish = getattr(candidates[0], 'finish_reason', None) or finish

    # Hitting max_output_tokens used to end the answer mid-sentence with nothing
    # to distinguish it from a complete one.
    if finish is not None and str(finish).endswith('MAX_TOKENS'):
        yield ('\n\n*(cut off at the length limit — ask about one part of this '
               'for the rest)*')
