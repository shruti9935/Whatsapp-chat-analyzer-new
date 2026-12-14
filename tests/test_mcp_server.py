import asyncio

import pytest

import mcp_server
from conftest import FIXTURE
from tools import TOOL_SPECS


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setenv('WHATSAPP_SEMANTIC', 'off')      # never call an embedding API
    monkeypatch.delenv('WHATSAPP_PRIVACY', raising=False)
    monkeypatch.delenv('WHATSAPP_MASK_NAMES', raising=False)
    mcp_server._STATE.update(tools=None, redactor=None, name=None)


def test_registers_every_tool():
    listed = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in listed}
    assert names == set(TOOL_SPECS) | {'load_chat'}
    by_name = {t.name: t for t in listed}
    assert by_name['keyword_search'].description == TOOL_SPECS['keyword_search']['description']
    tool = by_name['keyword_search']
    schema = getattr(tool, 'input_schema', None) or getattr(tool, 'inputSchema')
    assert 'query' in schema['required']


def test_tools_need_a_loaded_chat():
    assert 'No chat loaded' in mcp_server.chat_overview()['error']


def test_load_and_query_with_default_privacy():
    overview = mcp_server.load_chat(str(FIXTURE))
    assert overview['participants'] == ['Asha Verma', 'Ben', 'Chetan']
    assert overview['semantic_search'] is False

    hit = mcp_server.keyword_search('booking')['matches'][0]
    assert '[phone]' in hit['text']                 # redacted by default
    assert mcp_server.user_stats(user='Ben')['per_user'][0]['messages'] == 5


def test_name_masking_via_env(monkeypatch):
    monkeypatch.setenv('WHATSAPP_MASK_NAMES', 'on')
    overview = mcp_server.load_chat(str(FIXTURE))
    assert overview['participants'] == ['Person 1', 'Person 2', 'Person 3']
    # aliases are accepted as arguments
    assert mcp_server.user_stats(user='Person 2')['per_user'][0]['messages'] == 5


def test_privacy_off_via_env(monkeypatch):
    monkeypatch.setenv('WHATSAPP_PRIVACY', 'off')
    mcp_server.load_chat(str(FIXTURE))
    assert '+91 90000 12345' in mcp_server.keyword_search('booking')['matches'][0]['text']


def test_bad_path_is_reported():
    assert 'error' in mcp_server.load_chat('Z:/does/not/exist.txt')
