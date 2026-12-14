import json


from conftest import fake_embed
from tools import TOOL_SPECS, ChatTools
from vector_store import VectorStore, chunk_rows


def test_every_spec_has_an_implementation(tools):
    for name, spec in TOOL_SPECS.items():
        assert callable(getattr(tools, name)), name
        assert spec['parameters']['type'] == 'object'
        for required in spec['parameters']['required']:
            assert required in spec['parameters']['properties']


def test_results_are_json_serialisable(tools):
    for name in ('chat_overview', 'user_stats', 'most_active_users',
                 'activity_timeline', 'top_words', 'top_emojis', 'get_messages'):
        json.dumps(tools.call(name, {}), ensure_ascii=False)


def test_overview(tools):
    out = tools.chat_overview()
    assert out['participants'] == ['Asha Verma', 'Ben', 'Chetan']
    assert out['first_message'] == '2025-06-01'
    assert out['last_message'] == '2026-01-04'
    assert out['total_messages'] == 17
    assert out['system_notifications'] == 2


def test_user_stats_counts(tools):
    rows = {r['user']: r for r in tools.user_stats()['per_user']}
    assert rows['Asha Verma']['messages'] == 6
    assert rows['Ben']['messages'] == 5
    assert rows['Ben']['media'] == 1
    assert rows['Asha Verma']['links'] == 1
    assert 'group_notification' not in rows


def test_user_stats_date_range_and_user(tools):
    out = tools.user_stats(user='Chetan', start='2025-07', end='2025-07')
    assert out['per_user'] == [{'user': 'Chetan', 'messages': 1, 'words': 6,
                                'media': 0, 'links': 0}]


def test_most_active_users(tools):
    out = tools.most_active_users(start='2025', end='2025')
    assert out['ranking'][0] == {'user': 'Asha Verma', 'messages': 5, 'percent': 41.67}
    assert out['total_messages'] == 12   # system notice excluded


def test_activity_timeline_month_and_weekday(tools):
    month = tools.activity_timeline('month')
    assert month['counts'] == {'2025-06': 8, '2025-07': 5, '2026-01': 4}
    assert month['busiest'] == {'bucket': '2025-06', 'messages': 8}
    weekday = tools.activity_timeline('weekday', user='Ben')
    assert sum(weekday['counts'].values()) == 5


def test_top_words_and_emojis(tools):
    words = {w['word']: w['count'] for w in tools.top_words()['words']}
    assert words['happy'] == 3
    emojis = {e['emoji']: e['count'] for e in tools.top_emojis()['emojis']}
    assert emojis['🎉'] == 3
    assert emojis['😂'] == 3


def test_keyword_search_finds_inflections_and_filters(tools):
    out = tools.keyword_search('travel')
    texts = [m['text'] for m in out['matches']]
    assert any('travelling to Pune' in t for t in texts)
    assert all(set(m) == {'id', 'date', 'sender', 'text'} for m in out['matches'])

    only_asha = tools.keyword_search('travel', user='Asha Verma')
    assert [m['sender'] for m in only_asha['matches']] == ['Asha Verma']


def test_keyword_search_reports_missing_words(tools):
    out = tools.keyword_search('bitcoin')
    assert out['matches'] == []
    assert out['words_not_in_chat'] == ['bitcoin']


def test_get_messages_skips_media_and_system(tools):
    out = tools.get_messages(start='2025-06-01', end='2025-06-30')
    texts = [m['text'] for m in out['messages']]
    assert '<Media omitted>' not in texts
    assert out['messages_in_period'] == 6
    assert all(m['sender'] != 'group_notification' for m in out['messages'])


def test_get_context_window(tools):
    out = tools.get_context(9, window=1)
    assert [m['id'] for m in out['messages']] == [8, 9, 10]


def test_errors_come_back_as_data(tools):
    assert 'error' in tools.call('nope')
    assert 'error' in tools.call('get_context', {'message_id': 999})
    assert 'No participant' in tools.call('user_stats', {'user': 'Zed'})['error']
    assert 'Could not read date' in tools.call('user_stats', {'start': 'last week'})['error']
    assert 'Bad arguments' in tools.call('chat_overview', {'x': 1})['error']


def test_user_label_applies_to_results(df):
    tools = ChatTools(df, user_label=lambda u: u.upper())
    assert tools.chat_overview()['participants'] == ['ASHA VERMA', 'BEN', 'CHETAN']
    assert 'ASHA VERMA' in tools.keyword_search('Goa')['matches'][0]['sender']


# -- semantic search -------------------------------------------------------------

def test_semantic_falls_back_to_keywords_without_index(tools):
    out = tools.semantic_search('Goa')
    assert out['mode'].startswith('keyword')
    assert out['matches']


def test_chunks_skip_windows_of_only_system_messages(df):
    assert chunk_rows(df, size=4) == [(0, 3), (4, 7), (8, 11), (12, 15)]
    assert len(chunk_rows(df, size=1, max_chunks=5)) <= 5


def test_semantic_search_with_chroma(df):
    store = VectorStore(fake_embed)
    # redaction is applied to what gets embedded
    seen = []

    def redact(text):
        seen.append(text)
        return text.replace('+91 90000 12345', '[phone]')

    store.build(df, redact=redact)
    assert store.ready and store.size == 2   # 8-message windows; the last is system-only
    assert not any('+91 90000 12345' in t for t in store._collection.get()['documents'])

    tools = ChatTools(df, vector_store=store)
    out = tools.semantic_search('exam result celebration', k=1)
    assert out['mode'] == 'semantic'
    ids = [m['id'] for m in out['passages'][0]['messages']]
    assert 8 in ids        # the exam-results window ranks first
