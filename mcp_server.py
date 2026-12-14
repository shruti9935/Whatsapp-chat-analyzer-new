"""MCP server: the analyzer's tools for Claude Desktop, Cursor or any MCP client.

Run it over stdio:

    python mcp_server.py

The client calls ``load_chat`` with the path of a WhatsApp export (or the server
loads ``WHATSAPP_CHAT_PATH`` at start), then any of the analysis tools -- the
same ones the in-app agents use, defined once in tools.TOOL_SPECS.

Privacy: tool results go to whichever model the client runs, so phone numbers
and emails are redacted by default. Set ``WHATSAPP_PRIVACY=off`` to disable, or
``WHATSAPP_MASK_NAMES=on`` to show participants as Person 1, Person 2...
Semantic search uses Gemini embeddings when ``GEMINI_API_KEY`` is set and falls
back to keyword search otherwise.
"""

import os
from pathlib import Path
from typing import Optional

try:                                    # mcp >= 2
    from mcp.server.mcpserver import MCPServer
except ImportError:                     # mcp 1.x, where it was called FastMCP
    from mcp.server.fastmcp import FastMCP as MCPServer

import chatbot
import preprocessor
from privacy import Redactor
from tools import TOOL_SPECS, ChatTools

mcp = MCPServer('whatsapp-chat-analyzer')

_STATE = {'tools': None, 'redactor': None, 'name': None}


def _flag(name, default):
    return os.environ.get(name, default).strip().lower() not in ('0', 'off', 'false', 'no')


def _semantic_store(df, redactor):
    if not chatbot.api_key() or not _flag('WHATSAPP_SEMANTIC', 'on'):
        return None
    try:
        from vector_store import VectorStore, gemini_embedder
        return VectorStore(gemini_embedder(chatbot.client())).build(
            df, redact=redactor.redact, label=redactor.user_label)
    except Exception as exc:     # no quota, no network: keyword search still works
        _STATE['semantic_error'] = chatbot.friendly_error(exc)
        return None


def load(path):
    _STATE['semantic_error'] = None
    path = Path(path).expanduser()
    text = path.read_text(encoding='utf-8', errors='replace')
    df = preprocessor.preprocessor(text)
    redactor = Redactor(df['user'].unique(),
                        enabled=_flag('WHATSAPP_PRIVACY', 'on'),
                        mask_names=_flag('WHATSAPP_MASK_NAMES', 'off'))
    _STATE.update(
        redactor=redactor, name=path.name,
        tools=ChatTools(df, vector_store=_semantic_store(df, redactor),
                        user_label=redactor.user_label))
    return _STATE['tools']


def _run(name, **args):
    tools = _STATE['tools']
    if tools is None:
        return {'error': 'No chat loaded. Call load_chat with the path of a '
                         'WhatsApp .txt export first.'}
    redactor = _STATE['redactor']
    args = {k: v for k, v in args.items() if v is not None}
    if args.get('user'):
        args['user'] = redactor.resolve_user(args['user'])
    return _redact(tools.call(name, args), redactor)


def _redact(value, redactor):
    if isinstance(value, str):
        return redactor.redact(value)
    if isinstance(value, dict):
        return {k: _redact(v, redactor) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v, redactor) for v in value]
    return value


def _doc(name):
    return TOOL_SPECS[name]['description']


@mcp.tool(description='Load a WhatsApp chat export (.txt) by absolute path. '
                      'Must be called before the other tools.')
def load_chat(path: str) -> dict:
    try:
        tools = load(path)
    except (OSError, ValueError) as exc:
        return {'error': str(exc)}
    overview = _run('chat_overview')
    overview['file'] = _STATE['name']
    overview['semantic_search'] = bool(tools.vector_store and tools.vector_store.ready)
    if _STATE.get('semantic_error'):
        overview['semantic_search_note'] = ('Using keyword search: ' + _STATE['semantic_error'])
    return overview


@mcp.tool(description=_doc('chat_overview'))
def chat_overview() -> dict:
    return _run('chat_overview')


@mcp.tool(description=_doc('user_stats'))
def user_stats(user: Optional[str] = None, start: Optional[str] = None,
               end: Optional[str] = None) -> dict:
    return _run('user_stats', user=user, start=start, end=end)


@mcp.tool(description=_doc('most_active_users'))
def most_active_users(start: Optional[str] = None, end: Optional[str] = None,
                      top: int = 5) -> dict:
    return _run('most_active_users', start=start, end=end, top=top)


@mcp.tool(description=_doc('activity_timeline'))
def activity_timeline(granularity: str = 'month', user: Optional[str] = None,
                      start: Optional[str] = None, end: Optional[str] = None) -> dict:
    return _run('activity_timeline', granularity=granularity, user=user,
                start=start, end=end)


@mcp.tool(description=_doc('top_words'))
def top_words(user: Optional[str] = None, start: Optional[str] = None,
              end: Optional[str] = None, n: int = 15) -> dict:
    return _run('top_words', user=user, start=start, end=end, n=n)


@mcp.tool(description=_doc('top_emojis'))
def top_emojis(user: Optional[str] = None, start: Optional[str] = None,
               end: Optional[str] = None, n: int = 10) -> dict:
    return _run('top_emojis', user=user, start=start, end=end, n=n)


@mcp.tool(description=_doc('keyword_search'))
def keyword_search(query: str, user: Optional[str] = None, start: Optional[str] = None,
                   end: Optional[str] = None, k: int = 15) -> dict:
    return _run('keyword_search', query=query, user=user, start=start, end=end, k=k)


@mcp.tool(description=_doc('semantic_search'))
def semantic_search(query: str, k: int = 6) -> dict:
    return _run('semantic_search', query=query, k=k)


@mcp.tool(description=_doc('get_messages'))
def get_messages(start: Optional[str] = None, end: Optional[str] = None,
                 user: Optional[str] = None, limit: int = 60) -> dict:
    return _run('get_messages', start=start, end=end, user=user, limit=limit)


@mcp.tool(description=_doc('get_context'))
def get_context(message_id: int, window: int = 3) -> dict:
    return _run('get_context', message_id=message_id, window=window)


if __name__ == '__main__':
    if os.environ.get('WHATSAPP_CHAT_PATH'):
        load(os.environ['WHATSAPP_CHAT_PATH'])
    mcp.run()
