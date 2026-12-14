import json

from google.genai import types

from agents import ChatAgents, GeminiSession, Step
from conftest import FakeLLM, call
from privacy import Redactor
from tools import TOOL_SPECS, ChatTools


def team(df, scripts, mask_names=False, privacy=True, max_steps=6):
    redactor = Redactor(df['user'].unique(), enabled=privacy, mask_names=mask_names)
    llm = FakeLLM(scripts)
    tools = ChatTools(df, user_label=redactor.user_label)
    return ChatAgents(tools, llm, redactor, max_steps=max_steps), llm


def test_orchestrator_routes_to_stats_agent(df):
    agents, llm = team(df, {
        'orchestrator': [
            Step(calls=[call('ask_stats_agent', task='Who sent the most messages?')]),
            lambda results: Step(text='Asha Verma sent the most: ' + results[0]['answer']),
        ],
        'Stats': [
            Step(calls=[call('most_active_users', top=1)]),
            lambda results: Step(text='%d messages' % results[0]['ranking'][0]['messages']),
        ],
    })
    answer, trace = agents.ask('Who talks the most?')

    assert answer == 'Asha Verma sent the most: 6 messages'
    kinds = [(e['agent'], e['kind'], e.get('tool')) for e in trace]
    assert ('Orchestrator', 'delegate', 'Stats agent') in kinds
    assert ('Stats agent', 'tool', 'most_active_users') in kinds
    assert kinds[-1] == ('Orchestrator', 'answer', None)


def test_specialists_only_get_their_own_tools(df):
    agents, llm = team(df, {
        'orchestrator': [Step(calls=[call('ask_stats_agent', task='search Goa')]),
                         Step(text='done')],
        'Stats': [Step(calls=[call('keyword_search', query='Goa')]),
                  lambda results: Step(text=results[0]['error'])],
    })
    answer, trace = agents.ask('q')
    stats_answer = [e for e in trace if e['agent'] == 'Stats agent' and e['kind'] == 'answer']
    assert 'has no tool' in stats_answer[0]['result']


def test_parallel_delegation_to_two_agents(df):
    agents, llm = team(df, {
        'orchestrator': [
            Step(calls=[call('ask_stats_agent', task='busiest month'),
                        call('ask_search_agent', task='find Goa trip')]),
            lambda results: Step(text=' | '.join(r['agent'] for r in results)),
        ],
        'Stats': [Step(calls=[call('activity_timeline', granularity='month')]),
                  lambda r: Step(text=r[0]['busiest']['bucket'])],
        'Search': [Step(calls=[call('semantic_search', query='Goa trip')]),
                   lambda r: Step(text='[#%d]' % r[0]['matches'][0]['id'])],
    })
    answer, trace = agents.ask('When was the trip and which month was busiest?')
    assert answer == 'Stats agent | Search agent'
    answers = {e['agent']: e['result'] for e in trace if e['kind'] == 'answer'}
    assert answers['Stats agent'] == '2025-06'
    assert answers['Search agent'] == '[#1]'


def test_summary_agent_reads_a_period(df):
    agents, llm = team(df, {
        'orchestrator': [Step(calls=[call('ask_summary_agent', task='Summarise July 2025')]),
                         lambda r: Step(text=r[0]['answer'])],
        'Summary': [Step(calls=[call('get_messages', start='2025-07', end='2025-07')]),
                    lambda r: Step(text='%d of %d' % (r[0]['sampled'],
                                                      r[0]['messages_in_period']))],
    })
    answer, _ = agents.ask('What happened in July 2025?')
    assert answer == '5 of 5'


def test_privacy_redacts_tool_results_and_masks_names(df):
    agents, llm = team(df, {
        'orchestrator': [Step(calls=[call('ask_search_agent', task='find the booking number')]),
                         Step(text='Person 1 shared a number [#4, 2025-06-01, Person 1]')],
        'Search': [Step(calls=[call('keyword_search', query='booking', user='Person 1')]),
                   Step(text='found it')],
    }, mask_names=True)
    answer, trace = agents.ask('What number did Asha Verma share?')

    sent = json.dumps(llm.sent, ensure_ascii=False)
    assert '90000 12345' not in sent          # phone redacted
    assert 'Asha' not in sent                 # name masked everywhere, question included
    assert 'Verma' not in sent
    assert 'Person 1' in sent
    assert 'Asha' not in ''.join(llm.systems)

    # the alias in the tool call was mapped back, so the search found her message
    search_result = [p for k, p in llm.sent if k == 'Search' and isinstance(p, list)][0][0]
    assert search_result['matches'][0]['id'] == 4
    assert search_result['matches'][0]['sender'] == 'Person 1'
    assert '[phone]' in search_result['matches'][0]['text']

    # the user sees real names again
    assert answer == 'Asha Verma shared a number [#4, 2025-06-01, Asha Verma]'


def test_privacy_off_sends_raw_text(df):
    agents, llm = team(df, {
        'orchestrator': [Step(calls=[call('ask_search_agent', task='booking')]),
                         Step(text='ok')],
        'Search': [Step(calls=[call('keyword_search', query='booking')]),
                   Step(text='ok')],
    }, privacy=False)
    agents.ask('q')
    assert '+91 90000 12345' in json.dumps(llm.sent, ensure_ascii=False)


def test_history_is_replayed_and_redacted(df):
    agents, llm = team(df, {'orchestrator': [Step(text='hi')]})
    agents.ask('and in 2026?', history=[
        {'role': 'user', 'content': 'my number is 9876543210'},
        {'role': 'assistant', 'content': 'noted'},
    ])
    prompt = llm.sent[0][1]
    assert 'EARLIER IN THIS CONVERSATION' in prompt
    assert '[phone]' in prompt and '9876543210' not in prompt
    assert prompt.rstrip().endswith('and in 2026?')


def test_step_budget_forces_an_answer(df):
    looping = Step(calls=[call('chat_overview')])
    agents, llm = team(df, {
        'orchestrator': [Step(calls=[call('ask_stats_agent', task='loop')]),
                         lambda r: Step(text=r[0]['answer'])],
        'Stats': [looping, looping, looping, Step(text='forced')],
    }, max_steps=2)
    answer, trace = agents.ask('q')
    assert answer == 'forced'
    assert sum(1 for e in trace if e['kind'] == 'tool' and e['agent'] == 'Stats agent') == 2


def test_overview_in_orchestrator_prompt(df):
    agents, llm = team(df, {'orchestrator': [Step(text='hi')]})
    agents.ask('hello')
    assert '2025-06-01' in llm.systems[0]
    for name in ('ask_stats_agent', 'ask_search_agent', 'ask_summary_agent'):
        assert name in llm.systems[0]


# -- the real Gemini session, with a fake client ----------------------------------

class _FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate_content(self, model, contents, config):
        self.requests.append({'model': model, 'contents': list(contents), 'config': config})
        return self.responses.pop(0)


class _FakeClient:
    def __init__(self, responses):
        self.models = _FakeModels(responses)


def _response(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role='model', parts=list(parts)))])


def test_gemini_session_round_trip():
    client = _FakeClient([
        _response(types.Part(function_call=types.FunctionCall(
            id='c1', name='user_stats', args={'user': 'Ben'}))),
        _response(types.Part(text='Ben sent ', thought=False), types.Part(text='5.')),
    ])
    specs = {'user_stats': TOOL_SPECS['user_stats']}
    session = GeminiSession(client, 'gemini-test', 'system', specs)

    step = session.send_text('How many did Ben send?')
    assert step.calls == [{'id': 'c1', 'name': 'user_stats', 'args': {'user': 'Ben'}}]

    step = session.send_results([(step.calls[0], {'per_user': [{'messages': 5}]})])
    assert step.text == 'Ben sent 5.'

    last = client.models.requests[-1]
    roles = [c.role for c in last['contents']]
    assert roles == ['user', 'model', 'user']           # model turn replayed as returned
    reply = last['contents'][2].parts[0].function_response
    assert reply.id == 'c1' and reply.name == 'user_stats'
    declared = last['config'].tools[0].function_declarations[0]
    assert declared.name == 'user_stats'
    assert last['config'].automatic_function_calling.disable is True


def test_gemini_session_final_turn_disables_tools():
    client = _FakeClient([_response(types.Part(text='ok'))])
    session = GeminiSession(client, 'm', 's', {'chat_overview': TOOL_SPECS['chat_overview']})
    session.send_text('answer now', allow_tools=False)
    config = client.models.requests[0]['config']
    assert config.tool_config.function_calling_config.mode == 'NONE'
