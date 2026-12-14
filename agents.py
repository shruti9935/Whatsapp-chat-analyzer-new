"""A small multi-agent system over one WhatsApp chat, on Gemini function calling.

    question
       |
    Orchestrator  -- plans, delegates, writes the final answer
       |-- ask_stats_agent   -> Stats agent   (counts, rankings, timelines, words, emoji)
       |-- ask_search_agent  -> Search agent  (semantic + keyword search, context)
       `-- ask_summary_agent -> Summary agent (reads a period and summarises it)

Each specialist runs its own tool-calling loop over ``tools.ChatTools`` and
hands back a short answer with the numbers and message ids it relied on. The
orchestrator only sees those answers, never the raw tool output, which keeps its
context small and makes each agent easy to test on its own.

Everything sent to the model passes through ``privacy.Redactor`` first; tool
arguments that name a participant are mapped back from aliases locally.

The model is behind a two-method interface (``LLM.session`` -> ``send_text`` /
``send_results``), so the tests drive the whole system with a scripted fake and
no API key.
"""

import json
import os
import time
from dataclasses import dataclass, field

import chatbot
from tools import TOOL_SPECS

MAX_STEPS = 6           # tool rounds per agent before it must answer
MAX_RESULT_CHARS = 12000

CITATION_RULES = """Citations: when you rely on a message, cite it as [#id, YYYY-MM-DD, sender]
using the id, date and sender from the tool result. Quote messages verbatim and
briefly, in their original language. Give exact numbers from tool results; never
estimate a count yourself. Never invent a message, date or number. If the tools
do not contain the answer, say what you could not find."""


@dataclass
class Agent:
    name: str
    delegate_tool: str
    purpose: str
    system: str
    tools: tuple


STATS = Agent(
    name='Stats agent',
    delegate_tool='ask_stats_agent',
    purpose='Numbers about the chat: message/word/media/link counts, who is most '
            'active, activity over months/days/weekdays/hours, most used words and '
            'emoji -- for everyone or one participant, in any date range.',
    system='You are the Stats agent for one WhatsApp chat. Answer the task using '
           'only your tools; call several if the task needs several numbers. '
           'Report the figures with their scope (who, which dates).\n\n' + CITATION_RULES,
    tools=('chat_overview', 'user_stats', 'most_active_users', 'activity_timeline',
           'top_words', 'top_emojis'),
)

SEARCH = Agent(
    name='Search agent',
    delegate_tool='ask_search_agent',
    purpose='Finding specific messages or conversations: when something was said, '
            'who mentioned a topic, quotes about a person, place or plan.',
    system='You are the Search agent for one WhatsApp chat. Use semantic_search for '
           'topics and paraphrases, keyword_search for exact words or names, and '
           'get_context to read around a hit. Report what you found with '
           'citations, newest-relevant first, or say clearly that nothing '
           'matched.\n\n' + CITATION_RULES,
    tools=('semantic_search', 'keyword_search', 'get_context', 'chat_overview'),
)

SUMMARY = Agent(
    name='Summary agent',
    delegate_tool='ask_summary_agent',
    purpose='Summaries and insights: what a period or person\'s messages were about, '
            'recurring themes, how the tone or topics changed over time.',
    system='You are the Summary agent for one WhatsApp chat. Read messages with '
           'get_messages (pass a date range) and, where useful, '
           'activity_timeline to find the busy periods first. Name the recurring '
           'themes with one cited example each. get_messages returns an even '
           'sample, so say that the summary is based on a sample of N messages '
           'out of M.\n\n' + CITATION_RULES,
    tools=('get_messages', 'activity_timeline', 'keyword_search', 'chat_overview'),
)

SPECIALISTS = (STATS, SEARCH, SUMMARY)

ORCHESTRATOR_SYSTEM = """You are the orchestrator of a team of agents that analyse one WhatsApp chat.

You cannot read the chat yourself. Delegate to the specialists with a clear,
self-contained task (include names and dates), then write the final answer from
what they report:
{agents}

Rules:
  * Use the agents for every factual claim. Split a question that needs several
    kinds of information into several delegations; you may call more than one
    agent in the same turn.
  * Keep the specialists' exact numbers and their [#id, date, sender] citations.
  * Answer in English unless asked otherwise. Be concise: short paragraphs or
    bullets, no preamble, no mention of the agents themselves.

CHAT OVERVIEW
{overview}"""


def _delegate_spec(agent):
    return {'description': agent.purpose,
            'parameters': {'type': 'object',
                           'properties': {'task': {
                               'type': 'string',
                               'description': 'A self-contained instruction for the agent.'}},
                           'required': ['task']}}


# --------------------------------------------------------------------------- #
# the model interface
# --------------------------------------------------------------------------- #

@dataclass
class Step:
    text: str = ''
    calls: list = field(default_factory=list)   # [{'id', 'name', 'args'}]


class GeminiLLM:
    """google-genai function calling, one session per agent run."""

    def __init__(self, client, model=None):
        self.client = client
        self.model = model or os.environ.get('GEMINI_MODEL', chatbot.DEFAULT_MODEL)

    def session(self, system, specs):
        return GeminiSession(self.client, self.model, system, specs)


class GeminiSession:
    def __init__(self, client, model, system, specs):
        from google.genai import types

        self.types = types
        self.client = client
        self.model = model
        self.contents = []
        declarations = [types.FunctionDeclaration(
            name=name, description=spec['description'],
            parameters_json_schema=spec['parameters']) for name, spec in specs.items()]
        common = dict(
            system_instruction=system,
            temperature=0.2,
            max_output_tokens=2000,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            # The loop below runs the tools itself, so it can redact results
            # and record a trace; the SDK's automatic calling would bypass both.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        tools = [types.Tool(function_declarations=declarations)] if declarations else None
        self.config = types.GenerateContentConfig(tools=tools, **common)
        self.final_config = types.GenerateContentConfig(
            tools=tools,
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode='NONE')) if tools else None,
            **common)

    def send_text(self, text, allow_tools=True):
        t = self.types
        self.contents.append(t.Content(role='user', parts=[t.Part(text=text)]))
        return self._step(self.config if allow_tools else self.final_config)

    def send_results(self, results):
        """results: [(call, result_dict)] for the calls of the previous step."""
        t = self.types
        parts = [t.Part(function_response=t.FunctionResponse(
            id=call.get('id'), name=call['name'], response={'result': result}))
            for call, result in results]
        self.contents.append(t.Content(role='user', parts=parts))
        return self._step(self.config)

    def _step(self, config):
        response = self.client.models.generate_content(
            model=self.model, contents=self.contents, config=config)
        candidate = (response.candidates or [None])[0]
        content = getattr(candidate, 'content', None)
        if content is not None:
            # Replay the model's own turn as returned: Gemini 3 attaches thought
            # signatures to function-call parts and rejects a history without them.
            self.contents.append(content)
        parts = getattr(content, 'parts', None) or []
        calls = [{'id': p.function_call.id, 'name': p.function_call.name,
                  'args': dict(p.function_call.args or {})}
                 for p in parts if getattr(p, 'function_call', None)]
        text = ''.join(p.text for p in parts
                       if getattr(p, 'text', None) and not getattr(p, 'thought', False))
        return Step(text=text, calls=calls)


# --------------------------------------------------------------------------- #
# the agent loop
# --------------------------------------------------------------------------- #

def _shorten(result):
    """Cap what goes back to the model; a 60-message sample is plenty."""
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) <= MAX_RESULT_CHARS:
        return result
    return {'truncated': True, 'partial_json': text[:MAX_RESULT_CHARS]}


def _summarise(result):
    """One line for the trace panel."""
    if not isinstance(result, dict):
        return str(result)[:120]
    if 'error' in result:
        return 'error: ' + str(result['error'])[:120]
    if 'answer' in result:
        return str(result['answer'])[:160]
    bits = []
    for key in ('matches', 'messages', 'passages', 'per_user', 'ranking', 'words',
                'emojis', 'counts'):
        if key in result:
            bits.append('%d %s' % (len(result[key]), key.replace('_', ' ')))
    for key in ('busiest', 'mode', 'total_messages'):
        if key in result:
            bits.append('%s: %s' % (key.replace('_', ' '), result[key]))
    return ', '.join(bits) or ', '.join(list(result)[:5])


class ChatAgents:
    """Orchestrator + specialists over one chat."""

    def __init__(self, tools, llm, redactor, max_steps=MAX_STEPS):
        self.tools = tools
        self.llm = llm
        self.redactor = redactor
        self.max_steps = max_steps

    # -- privacy boundary -------------------------------------------------------

    def _outgoing(self, value):
        """Redact every string in a tool result before the model sees it."""
        if isinstance(value, str):
            return self.redactor.redact(value)
        if isinstance(value, dict):
            return {k: self._outgoing(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._outgoing(v) for v in value]
        return value

    def _incoming(self, args):
        args = dict(args)
        if args.get('user'):
            args['user'] = self.redactor.resolve_user(args['user'])
        return args

    # -- loop -------------------------------------------------------------------

    def _run(self, name, system, specs, task, execute, trace):
        session = self.llm.session(system, specs)
        step = session.send_text(task)
        for _ in range(self.max_steps):
            if not step.calls:
                break
            results = []
            for call in step.calls:
                started = time.perf_counter()
                result = execute(call['name'], call['args'])
                trace.append({'agent': name, 'kind': 'tool', 'tool': call['name'],
                              'args': call['args'], 'result': _summarise(result),
                              'ms': int((time.perf_counter() - started) * 1000)})
                results.append((call, result))
            step = session.send_results(results)
        else:
            if step.calls:
                step = session.send_text(
                    'Tool budget used up. Answer now from the results you have.',
                    allow_tools=False)
        text = step.text.strip() or '(no answer)'
        trace.append({'agent': name, 'kind': 'answer', 'result': text[:300]})
        return text

    def _specialist(self, agent, task, trace):
        specs = {n: TOOL_SPECS[n] for n in agent.tools}

        def execute(tool, args):
            if tool not in specs:
                return {'error': '%s has no tool %r.' % (agent.name, tool)}
            return self._outgoing(_shorten(self.tools.call(tool, self._incoming(args))))

        return self._run(agent.name, agent.system, specs, task, execute, trace)

    def ask(self, question, history=()):
        """Answer one question. Returns (answer_for_display, trace)."""
        trace = []
        by_tool = {a.delegate_tool: a for a in SPECIALISTS}
        specs = {a.delegate_tool: _delegate_spec(a) for a in SPECIALISTS}

        def execute(tool, args):
            agent = by_tool.get(tool)
            if agent is None:
                return {'error': 'Unknown agent %r.' % tool}
            task = str(args.get('task', '')).strip()
            trace.append({'agent': 'Orchestrator', 'kind': 'delegate',
                          'tool': agent.name, 'args': {'task': task}})
            return {'agent': agent.name,
                    'answer': self._specialist(agent, task, trace)}

        overview = json.dumps(self._outgoing(self.tools.chat_overview()),
                              ensure_ascii=False)
        system = ORCHESTRATOR_SYSTEM.format(
            agents='\n'.join('  * %s (%s): %s' % (a.delegate_tool, a.name, a.purpose)
                             for a in SPECIALISTS),
            overview=overview)

        answer = self._run('Orchestrator', system, specs,
                           self._prompt(question, history), execute, trace)
        return self.redactor.unmask(answer), trace

    def _prompt(self, question, history):
        lines = []
        recent = chatbot.recent_history(list(history))
        if recent:
            lines.append('EARLIER IN THIS CONVERSATION')
            for turn in recent:
                who = 'User' if turn['role'] == 'user' else 'Assistant'
                lines.append('%s: %s' % (who, turn['content']))
            lines.append('')
        lines.append('QUESTION')
        lines.append(question)
        return self.redactor.redact('\n'.join(lines))
