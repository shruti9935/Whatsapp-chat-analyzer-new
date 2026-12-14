"""Retrieval and the Gemini client, shared by the agents and the MCP server.

A 205k-message chat is far too big to hand to a model, so the agents reach it
through tools (tools.py). The keyword side of those tools lives here: an
in-memory inverted index with inflection matching and date scoping, widened
into short conversation windows so a quoted line keeps the reply that followed.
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
# model
# --------------------------------------------------------------------------- #

_CLIENTS = {}


def client():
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


def recent_history(history):
    """The tail of the conversation, under both the turn and character budget."""
    kept, total = [], 0
    for turn in reversed(history[-MAX_HISTORY_TURNS:]):
        total += len(turn['content'])
        if total > MAX_HISTORY_CHARS and kept:
            break
        kept.append(turn)
    return list(reversed(kept))


def friendly_error(exc):
    """A one-line, human message for an API failure (the raw SDK error is a JSON dump)."""
    code = getattr(exc, 'code', None) or getattr(exc, 'status_code', None)
    text = str(exc)
    if 'free tier is not available' in text or ('billing' in text.lower() and code == 403):
        return ('The Gemini key works, but its Google project has no billing set up, so '
                'the API refuses every request. Turn on billing at '
                'https://aistudio.google.com/billing or use a key from a project that has it. '
                'The charts above still work without it.')
    if code in (401, 403) or 'API_KEY_INVALID' in text or 'PERMISSION_DENIED' in text:
        return 'Gemini rejected the API key (%s). Check GEMINI_API_KEY in .env.' % code
    if code == 429 or 'RESOURCE_EXHAUSTED' in text:
        return 'Gemini rate limit or quota reached. Wait a minute and ask again.'
    if code == 404:
        return 'Gemini model not found (%s). Set GEMINI_MODEL in .env to a model your key can use.' % text[:120]
    if code and int(code) >= 500:
        return 'Gemini is having trouble right now (HTTP %s). Try again shortly.' % code
    return 'Could not reach Gemini: %s' % text[:200]
