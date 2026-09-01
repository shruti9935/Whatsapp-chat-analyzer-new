import re
from collections import Counter
from pathlib import Path

import emoji
import pandas as pd
from urlextract import URLExtract
from wordcloud import WordCloud

extract = URLExtract()

DAY_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday',
             'Saturday', 'Sunday']

MONTH_ORDER = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
               'August', 'September', 'October', 'November', 'December']

# Placeholders WhatsApp writes in place of content it does not export as text.
# Matched as a substring: exports end lines with \r on some platforms, so an
# equality test against '<Media omitted>\n' never fires.
MEDIA_RE = re.compile(
    r'<Media omitted>'
    r'|(?:image|video|audio|sticker|document|GIF|Contact card) omitted'
    r'|This message was deleted'
    r'|You deleted this message',
    re.IGNORECASE,
)

# Loaded once, as a set. `word in stop_words` against a single string is a
# substring test, which silently discards "no", "ot", "th", "u" and friends.
STOP_WORDS = set(
    (Path(__file__).parent / 'stop_hinglish.txt').read_text(encoding='utf-8').split()
)

# Trimmed from the edges of a token before the stop-word lookup: splitting on
# whitespace alone leaves "baat." a different word from "baat", so neither the
# stop list nor the frequency count sees them as the same thing.
PUNCTUATION = '!"#$%&\'()*+,-./:;<=>?@[\]^_`{|}~\u2026\u201c\u201d\u2018\u2019\u201e\u00ab\u00bb\u2013\u2014'

# A message can only hold a URL if it holds "://", a dotted domain, or a dotted
# IP. urlextract is slow (~15s over 200k messages); this prefilter is a strict
# superset of what it can match, so the counts are identical and it runs once
# over a vectorised str.contains instead.
URL_HINT_RE = re.compile(r'://|\S\.[A-Za-z]{2,}|\d\.\d')

# One letter or digit, any script. A token without one is punctuation or an
# emoji run ("\U0001fac2\U0001fac2\U0001fac2") -- the Emoji panel already
# counts those, so they have no business ranking in Most Common Words.
HAS_WORD_CHAR = re.compile(r'[^\W_]', re.UNICODE)


def _for_user(selected_user, df):
    if selected_user != 'Overall':
        return df[df['user'] == selected_user]
    return df


def _clean_word(token):
    """Normalise one whitespace-split token, or None if it is not a word."""
    token = token.strip(PUNCTUATION)
    if not token or not HAS_WORD_CHAR.search(token):
        return None
    return token


def _content_words(df):
    """Words left after dropping system messages, media placeholders, stop words."""
    temp = df[df['user'] != 'group_notification']
    temp = temp[~temp['message'].str.contains(MEDIA_RE, na=False)]

    words = []
    for message in temp['message']:
        for token in message.lower().split():
            word = _clean_word(token)
            if word and word not in STOP_WORDS:
                words.append(word)
    return words


def fetch_stats(selected_user, df):
    temp_df = _for_user(selected_user, df)

    num_messages = temp_df.shape[0]

    is_media = temp_df['message'].str.contains(MEDIA_RE, na=False)
    num_media_messages = int(is_media.sum())

    # Placeholder text is not something anyone typed. Counting "<Media omitted>"
    # as two words inflated Total Words by ~6% on a media-heavy chat, and those
    # rows are already reported by their own metric.
    words = []
    for message in temp_df.loc[~is_media, 'message']:
        words.extend(message.split())

    links = []
    for message in temp_df.loc[temp_df['message'].str.contains(URL_HINT_RE, na=False),
                               'message']:
        links.extend(extract.find_urls(message))

    return num_messages, len(words), num_media_messages, len(links)


def stats_by_user(df):
    """fetch_stats for every participant at once, as a frame indexed by user.

    The chatbot needs a per-person breakdown, and calling fetch_stats in a loop
    rescanned the whole frame with two regexes per person -- fine for a
    two-person chat, minutes for a large group. One vectorised pass gives
    byte-identical numbers regardless of how many people are in the export.
    """
    message = df['message'].astype(str)
    is_media = message.str.contains(MEDIA_RE, na=False)

    # Counting non-whitespace runs equals len(message.split()) without building
    # a list per row, which is what .str.split().str.len() would do.
    words = message.str.count(r'\S+').where(~is_media, 0)

    links = pd.Series(0, index=df.index)
    hinted = message.str.contains(URL_HINT_RE, na=False)
    if hinted.any():
        links.loc[hinted] = [len(extract.find_urls(m)) for m in message[hinted]]

    return pd.DataFrame({
        'user': df['user'],
        'messages': 1,
        'words': words,
        'media': is_media.astype(int),
        'links': links,
    }).groupby('user').sum()


def most_busy_users(df):
    counts = df['user'].value_counts()
    percent = (counts / max(len(df), 1) * 100).round(2).reset_index()
    # Renamed positionally: value_counts().reset_index() produces
    # ['index', 'user'] on pandas 1.x but ['user', 'count'] on 2.x, so renaming
    # by label silently mislabels the table on one of them.
    percent.columns = ['name', 'percent']
    return counts.head(), percent


def create_wordcloud(selected_user, df):
    # Same filtering as most_common_words -- the two panels should agree.
    words = _content_words(_for_user(selected_user, df))
    if not words:
        return None  # WordCloud.generate('') raises "We need at least 1 word"

    wc = WordCloud(width=800, height=400, background_color='white')
    return wc.generate(' '.join(words))


def most_common_words(selected_user, df):
    words = _content_words(_for_user(selected_user, df))
    return pd.DataFrame(Counter(words).most_common(20), columns=['word', 'count'])


def emoji_helper(selected_user, df):
    temp_df = _for_user(selected_user, df)

    emojis = []
    for message in temp_df['message']:
        emojis.extend([c for c in message if c in emoji.EMOJI_DATA])

    return pd.DataFrame(Counter(emojis).most_common(), columns=['emoji', 'count'])


def monthly_timeline(selected_user, df):
    temp_df = _for_user(selected_user, df).dropna(subset=['date'])

    timeline = (temp_df.groupby(['year', 'month_num', 'month'], as_index=False)
                       .size()
                       .rename(columns={'size': 'message'}))
    timeline['time'] = ['%s-%d' % (month, year)
                        for month, year in zip(timeline['month'], timeline['year'])]

    return timeline


def daily_message(selected_user, df):
    temp_df = _for_user(selected_user, df).dropna(subset=['only_date'])

    daily = temp_df.groupby('only_date').size().reset_index(name='message')
    daily.rename(columns={'only_date': 'time'}, inplace=True)

    return daily


def week_activity_map(selected_user, df):
    temp_df = _for_user(selected_user, df)
    # reindex, not value_counts order -- the bar chart is a calendar, not a rank.
    return temp_df['day_name'].value_counts().reindex(DAY_ORDER, fill_value=0)


def month_activity_map(selected_user, df):
    temp_df = _for_user(selected_user, df)
    return temp_df['month'].value_counts().reindex(MONTH_ORDER, fill_value=0)


def activity_heatmap(selected_user, df):
    temp_df = _for_user(selected_user, df).dropna(subset=['day_name', 'period'])
    if temp_df.empty:
        return pd.DataFrame()

    user_heatmap = temp_df.pivot_table(
        index='day_name',
        columns='period',
        values='message',
        aggfunc='count'
    ).fillna(0)

    return user_heatmap.reindex([d for d in DAY_ORDER if d in user_heatmap.index])
