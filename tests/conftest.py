import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")   # AppTest runs app.py in a worker thread; a GUI backend hangs there

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import preprocessor  # noqa: E402
from agents import Step  # noqa: E402
from tools import ChatTools  # noqa: E402

FIXTURE = ROOT / 'tests' / 'fixtures' / 'sample_chat.txt'


@pytest.fixture(scope='session')
def chat_text():
    return FIXTURE.read_text(encoding='utf-8')


@pytest.fixture
def df(chat_text):
    return preprocessor.preprocessor(chat_text)


@pytest.fixture
def tools(df):
    return ChatTools(df)


def fake_embed(texts, task):
    """Deterministic bag-of-topics vectors: enough for Chroma to rank by meaning."""
    topics = [('trip', 'goa', 'flight', 'ticket', 'hotel', 'travel', 'book'),
              ('exam', 'result', 'celebrate', 'cafe'),
              ('new year', 'happy', '🎉')]
    vectors = []
    for text in texts:
        low = text.lower()
        vec = [float(sum(low.count(w) for w in words)) for words in topics]
        vec.append(0.1)   # never a zero vector
        vectors.append(vec)
    return vectors


class FakeLLM:
    """Scripted stand-in for GeminiLLM.

    ``scripts`` maps an agent keyword ('orchestrator', 'Stats', 'Search',
    'Summary') to a list of replies. A reply is a Step, or a callable taking
    what was just sent and returning a Step. Everything sent is recorded in
    ``sent`` so tests can check what would have reached the model.
    """

    def __init__(self, scripts):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.sent = []
        self.systems = []

    def session(self, system, specs):
        key = next(k for k in self.scripts if k.lower() in system[:60].lower())
        self.systems.append(system)
        return _FakeSession(self, key, specs)


class _FakeSession:
    def __init__(self, llm, key, specs):
        self.llm, self.key, self.specs = llm, key, specs

    def _next(self, payload):
        self.llm.sent.append((self.key, payload))
        reply = self.llm.scripts[self.key].pop(0)
        return reply(payload) if callable(reply) else reply

    def send_text(self, text, allow_tools=True):
        return self._next(text)

    def send_results(self, results):
        return self._next([result for _, result in results])


def call(name, **args):
    return {'id': 'call-' + name, 'name': name, 'args': args}


@pytest.fixture
def make_llm():
    return FakeLLM


__all__ = ['Step', 'call', 'fake_embed']
