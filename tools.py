"""The tools the agents (and the MCP server) can call on one parsed chat.

Every tool returns plain JSON-serialisable data. Message results carry an ``id``
(the row position in the export) plus date and sender, so an answer can cite
exactly which message it is quoting.

``TOOL_SPECS`` describes each tool once -- name, description, JSON schema -- and
both the Gemini function declarations and the MCP server are built from it.
"""

import pandas as pd

import chatbot
import helper

# Arguments shared by most tools.
_USER = {'type': 'string',
         'description': "Participant name exactly as listed by chat_overview. "
                        "Omit for everyone."}
_START = {'type': 'string',
          'description': 'Inclusive start: YYYY, YYYY-MM or YYYY-MM-DD. Omit for '
                         'the beginning of the chat.'}
_END = {'type': 'string',
        'description': 'Inclusive end: YYYY, YYYY-MM or YYYY-MM-DD. Omit for the '
                       'end of the chat.'}


def _schema(properties=None, required=()):
    return {'type': 'object', 'properties': properties or {},
            'required': list(required)}


TOOL_SPECS = {
    'chat_overview': {
        'description': 'Participants, date range and overall totals of the chat. '
                       'Call this first if you need participant names.',
        'parameters': _schema(),
    },
    'user_stats': {
        'description': 'Message, word, media and link counts per participant '
                       '(or for one participant) in an optional date range.',
        'parameters': _schema({'user': _USER, 'start': _START, 'end': _END}),
    },
    'most_active_users': {
        'description': 'Participants ranked by number of messages, with share of '
                       'the total, in an optional date range.',
        'parameters': _schema({'start': _START, 'end': _END,
                               'top': {'type': 'integer',
                                       'description': 'How many to return (default 5).'}}),
    },
    'activity_timeline': {
        'description': 'Message counts over time: by month, day, weekday or hour '
                       'of day. Returns the counts and the busiest bucket.',
        'parameters': _schema({
            'granularity': {'type': 'string',
                            'enum': ['month', 'day', 'weekday', 'hour'],
                            'description': 'Bucket size (default month).'},
            'user': _USER, 'start': _START, 'end': _END}),
    },
    'top_words': {
        'description': 'Most used words (stop words, media placeholders and system '
                       'messages removed).',
        'parameters': _schema({'user': _USER, 'start': _START, 'end': _END,
                               'n': {'type': 'integer',
                                     'description': 'How many (default 15).'}}),
    },
    'top_emojis': {
        'description': 'Most used emoji with counts.',
        'parameters': _schema({'user': _USER, 'start': _START, 'end': _END,
                               'n': {'type': 'integer',
                                     'description': 'How many (default 10).'}}),
    },
    'keyword_search': {
        'description': 'Find messages containing the words of a query (also '
                       'matches inflections, e.g. travel -> travelling). Best for '
                       'exact names, places and words.',
        'parameters': _schema({'query': {'type': 'string'},
                               'user': _USER, 'start': _START, 'end': _END,
                               'k': {'type': 'integer',
                                     'description': 'Max results (default 15).'}},
                              required=['query']),
    },
    'semantic_search': {
        'description': 'Find conversation passages about a topic by meaning, even '
                       'when the words differ (e.g. "trip planning" finds "Goa '
                       'tickets book karein?"). Falls back to keyword search when '
                       'embeddings are unavailable.',
        'parameters': _schema({'query': {'type': 'string'},
                               'k': {'type': 'integer',
                                     'description': 'Max passages (default 6).'}},
                              required=['query']),
    },
    'get_messages': {
        'description': 'A chronological sample of messages from a period (and '
                       'optionally one participant), spread evenly across it. '
                       'Use to read what a period was about before summarising.',
        'parameters': _schema({'start': _START, 'end': _END, 'user': _USER,
                               'limit': {'type': 'integer',
                                         'description': 'Max messages (default 60).'}}),
    },
    'get_context': {
        'description': 'The messages immediately before and after one message id, '
                       'to read a quote in context.',
        'parameters': _schema({'message_id': {'type': 'integer'},
                               'window': {'type': 'integer',
                                          'description': 'Messages each side (default 3).'}},
                              required=['message_id']),
    },
}


def _bound(value, end=False):
    """'2024', '2024-07' or '2024-07-15' -> a Timestamp at the start or end."""
    if not value:
        return None
    value = str(value).strip()
    try:
        if len(value) == 4:
            stamp = pd.Timestamp(year=int(value), month=1, day=1)
            return stamp + pd.DateOffset(years=1) - pd.Timedelta(1) if end else stamp
        if len(value) == 7:
            stamp = pd.Timestamp(value + '-01')
            return stamp + pd.DateOffset(months=1) - pd.Timedelta(1) if end else stamp
        stamp = pd.Timestamp(value)
        return stamp + pd.Timedelta(days=1) - pd.Timedelta(1) if end else stamp
    except (ValueError, TypeError):
        raise ValueError('Could not read date %r; use YYYY, YYYY-MM or YYYY-MM-DD.'
                         % value)


def _clamp(value, default, low=1, high=200):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


class ChatTools:
    """Tool implementations over one parsed chat.

    ``vector_store`` is optional; without it ``semantic_search`` uses keywords.
    ``user_label`` lets privacy mode show senders as aliases in results.
    """

    def __init__(self, df, index=None, vector_store=None, user_label=None):
        self.df = df.reset_index(drop=True)
        self.index = index or chatbot.build_index(self.df)
        self.vector_store = vector_store
        self.label = user_label or (lambda user: user)

    # -- plumbing ---------------------------------------------------------------

    def call(self, name, args=None):
        """Run a tool by name. Errors come back as data, never as exceptions,
        so a bad argument from the model becomes something it can correct."""
        if name not in TOOL_SPECS:
            return {'error': 'Unknown tool %r.' % name}
        try:
            return getattr(self, name)(**(args or {}))
        except TypeError as exc:
            return {'error': 'Bad arguments for %s: %s' % (name, exc)}
        except ValueError as exc:
            return {'error': str(exc)}

    def participants(self):
        return sorted(u for u in self.df['user'].unique()
                      if u != 'group_notification')

    def _check_user(self, user):
        if user and user != 'Overall' and user not in set(self.df['user']):
            raise ValueError('No participant named %r. Known participants: %s'
                             % (user, ', '.join(self.label(p) for p in self.participants())))

    def _subset(self, user=None, start=None, end=None):
        self._check_user(user)
        df = self.df
        lo, hi = _bound(start), _bound(end, end=True)
        if lo is not None:
            df = df[df['date'] >= lo]
        if hi is not None:
            df = df[df['date'] <= hi]
        if user and user != 'Overall':
            df = df[df['user'] == user]
        return df

    def _message(self, i):
        stamp = self.df.at[i, 'date']
        return {
            'id': int(i),
            'date': '' if pd.isna(stamp) else stamp.strftime('%Y-%m-%d %H:%M'),
            'sender': self.label(self.df.at[i, 'user']),
            'text': str(self.df.at[i, 'message']).strip()[:500],
        }

    @staticmethod
    def _scope(user, start, end):
        return {'user': user or 'everyone', 'start': start or 'beginning',
                'end': end or 'end'}

    # -- statistics -------------------------------------------------------------

    def chat_overview(self):
        df = self.df
        first, last = df['date'].min(), df['date'].max()
        people = self.participants()
        return {
            'participants': [self.label(p) for p in people],
            'first_message': None if pd.isna(first) else first.strftime('%Y-%m-%d'),
            'last_message': None if pd.isna(last) else last.strftime('%Y-%m-%d'),
            'active_days': int(df['only_date'].nunique()),
            'total_messages': int(len(df)),
            'system_notifications': int((df['user'] == 'group_notification').sum()),
        }

    def user_stats(self, user=None, start=None, end=None):
        df = self._subset(user, start, end)
        out = {'scope': self._scope(user, start, end)}
        if df.empty:
            out['per_user'] = []
            return out
        table = helper.stats_by_user(df)
        table = table[table.index != 'group_notification'].sort_values(
            'messages', ascending=False)
        out['per_user'] = [
            {'user': self.label(u), 'messages': int(r['messages']),
             'words': int(r['words']), 'media': int(r['media']),
             'links': int(r['links'])}
            for u, r in table.iterrows()]
        return out

    def most_active_users(self, start=None, end=None, top=5):
        df = self._subset(None, start, end)
        df = df[df['user'] != 'group_notification']
        counts = df['user'].value_counts().head(_clamp(top, 5, high=50))
        total = max(len(df), 1)
        return {'scope': self._scope(None, start, end), 'total_messages': int(len(df)),
                'ranking': [{'user': self.label(u), 'messages': int(c),
                             'percent': round(c / total * 100, 2)}
                            for u, c in counts.items()]}

    def activity_timeline(self, granularity='month', user=None, start=None, end=None):
        df = self._subset(user, start, end).dropna(subset=['date'])
        granularity = granularity or 'month'
        if granularity == 'month':
            series = df.groupby(df['date'].dt.strftime('%Y-%m')).size()
        elif granularity == 'day':
            series = df.groupby(df['date'].dt.strftime('%Y-%m-%d')).size()
        elif granularity == 'weekday':
            series = df['day_name'].value_counts().reindex(helper.DAY_ORDER, fill_value=0)
        elif granularity == 'hour':
            series = df['period'].value_counts().sort_index()
        else:
            raise ValueError('granularity must be month, day, weekday or hour')

        out = {'scope': self._scope(user, start, end), 'granularity': granularity,
               'total_messages': int(len(df))}
        if series.empty or series.sum() == 0:
            out['counts'] = {}
            return out
        busiest = series.idxmax()
        out['busiest'] = {'bucket': str(busiest), 'messages': int(series[busiest])}
        # Days can run to thousands of buckets; the busiest ones are what matter.
        if granularity == 'day' and len(series) > 60:
            series = series.sort_values(ascending=False).head(60).sort_index()
            out['note'] = 'only the 60 busiest days are listed'
        out['counts'] = {str(k): int(v) for k, v in series.items()}
        return out

    def top_words(self, user=None, start=None, end=None, n=15):
        df = self._subset(user, start, end)
        table = helper.most_common_words('Overall', df).head(_clamp(n, 15, high=50))
        return {'scope': self._scope(user, start, end),
                'words': [{'word': w, 'count': int(c)}
                          for w, c in zip(table['word'], table['count'])]}

    def top_emojis(self, user=None, start=None, end=None, n=10):
        df = self._subset(user, start, end)
        table = helper.emoji_helper('Overall', df).head(_clamp(n, 10, high=50))
        return {'scope': self._scope(user, start, end),
                'emojis': [{'emoji': e, 'count': int(c)}
                           for e, c in zip(table['emoji'], table['count'])]}

    # -- retrieval --------------------------------------------------------------

    def keyword_search(self, query, user=None, start=None, end=None, k=15):
        k = _clamp(k, 15, high=50)
        allowed = set(self._subset(user, start, end).index)
        hits, matched, missing, note = chatbot.search(self.index, query, k=max(k * 10, 200))
        rows = [i for i in hits if i in allowed][:k]
        out = {'query': query, 'scope': self._scope(user, start, end),
               'matches': [self._message(i) for i in sorted(rows)]}
        if missing:
            out['words_not_in_chat'] = sorted(set(missing))
        if note:
            out['note'] = note
        return out

    def semantic_search(self, query, k=6):
        k = _clamp(k, 6, high=20)
        if self.vector_store is None or not self.vector_store.ready:
            result = self.keyword_search(query, k=k * 2)
            result['mode'] = 'keyword (semantic index unavailable)'
            return result
        passages = []
        for hit in self.vector_store.query(query, k):
            rows = range(hit['start'], hit['end'] + 1)
            passages.append({'similarity': round(hit['similarity'], 3),
                             'messages': [self._message(i) for i in rows]})
        return {'query': query, 'mode': 'semantic', 'passages': passages}

    def get_messages(self, start=None, end=None, user=None, limit=60):
        limit = _clamp(limit, 60, high=150)
        df = self._subset(user, start, end)
        pool = df[(df['user'] != 'group_notification')
                  & ~df['message'].str.contains(helper.MEDIA_RE, na=False)
                  & df['message'].str.strip().astype(bool)]
        step = max(1, len(pool) // limit)
        rows = list(pool.index[::step][:limit])
        return {'scope': self._scope(user, start, end),
                'messages_in_period': int(len(pool)),
                'sampled': len(rows),
                'messages': [self._message(i) for i in rows]}

    def get_context(self, message_id, window=3):
        i = int(message_id)
        if not 0 <= i < len(self.df):
            raise ValueError('message_id must be between 0 and %d' % (len(self.df) - 1))
        w = _clamp(window, 3, high=15)
        rows = range(max(0, i - w), min(len(self.df), i + w + 1))
        return {'message_id': i, 'messages': [self._message(j) for j in rows]}
