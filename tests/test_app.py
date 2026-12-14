"""Runs app.py end to end with Streamlit's AppTest, the model replaced by a fake."""

import hashlib

from streamlit.testing.v1 import AppTest

import agents
import chatbot
from conftest import ROOT, FakeLLM, call
from agents import Step


def _app(chat_text):
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60)
    at.session_state['chat_text'] = chat_text
    at.session_state['chat_id'] = hashlib.blake2b(
        chat_text.encode(), digest_size=16).hexdigest()
    at.session_state['chat_name'] = 'sample_chat.txt'
    at.session_state['upload_id'] = 'test'
    at.session_state['chat_log'] = []
    return at


def test_dashboard_renders_without_key(chat_text, monkeypatch):
    monkeypatch.setattr(chatbot, 'api_key', lambda: None)
    at = _app(chat_text).run()
    assert not at.exception
    assert [m.value for m in at.metric][:1] == ['17']
    assert any('GEMINI_API_KEY' in i.value for i in at.info)
    assert [t.label for t in at.toggle] == ['Privacy mode', 'Mask names', 'Semantic search']


def test_question_runs_through_agents(chat_text, monkeypatch):
    monkeypatch.setattr(chatbot, 'api_key', lambda: 'fake-key')
    monkeypatch.setattr(chatbot, 'client', lambda: object())
    fake = FakeLLM({
        'orchestrator': [Step(calls=[call('ask_stats_agent', task='top sender')]),
                         lambda r: Step(text='Top sender: ' + r[0]['answer'])],
        'Stats': [Step(calls=[call('most_active_users', top=1)]),
                  lambda r: Step(text=r[0]['ranking'][0]['user'])],
    })
    monkeypatch.setattr(agents, 'GeminiLLM', lambda client: fake)

    at = _app(chat_text).run()
    at.toggle[2].set_value(False)          # semantic search off: no embedding call
    at.session_state['pending'] = 'Who talks most?'
    at.run()

    assert not at.exception
    log = at.session_state['chat_log']
    assert log[-1]['content'] == 'Top sender: Asha Verma'
    assert any(e['tool'] == 'most_active_users' for e in log[-1]['trace']
               if e['kind'] == 'tool')
