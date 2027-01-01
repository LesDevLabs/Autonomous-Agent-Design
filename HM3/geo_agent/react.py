import json
import time
from datetime import datetime, timezone
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from geo_agent.llm import llm
from geo_agent.tools import TOOLS, tool_error

MAX_LLM_STEPS = 10
TIMEOUT_SECONDS = 120
MAX_REPEATS = 3

SYSTEM_PROMPT = (
    'Ти агент для географічних запитів про міста й гори.\n'
    'Висоти, відстані й координати бери тільки з результатів tools, не з пам\'яті.\n'
    'Не додавай у відповідь чисел, яких немає в результатах tools.\n'
    'Описові факти шукай через search_knowledge, а якщо відповіді там немає, через web_search.\n'
    'Назви міст і гір передавай у tools англійською.\n'
    'Якщо tool повернув status "error", виправ аргументи або скажи, що даних немає.\n'
    'Виконуй тільки те, що просять. Відповідай коротко, українською.'
)

llm_with_tools = llm.bind_tools(TOOLS)


class ReactState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    start_time: float
    stop_reason: str | None


def stop(state: ReactState, reason: str) -> dict:
    """Зупиняє агента: AIMessage без tool_calls веде в END, зібрані дані не губляться."""
    collected = [m.text for m in state['messages'] if m.type == 'tool']
    text = f'Зупинено ({reason}). Зібрані дані: {collected}'

    return {'messages': [AIMessage(text)], 'stop_reason': reason}


def agent_node(state: ReactState) -> dict:
    """Викликає LLM. Перед викликом перевіряє max_steps і timeout, після нього повтори."""
    if state['step_count'] >= MAX_LLM_STEPS:
        return stop(state, f'max_steps: {MAX_LLM_STEPS}')
    if time.monotonic() - state['start_time'] > TIMEOUT_SECONDS:
        return stop(state, f'timeout: {TIMEOUT_SECONDS} с')

    response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state['messages'])
    step_count = state['step_count'] + 1

    calls = []
    for m in state['messages'] + [response]:
        if m.type == 'ai':
            for tc in m.tool_calls:
                calls.append((tc['name'], json.dumps(tc['args'], sort_keys=True)))

    last_calls = calls[-MAX_REPEATS:]
    if len(last_calls) == MAX_REPEATS and len(set(last_calls)) == 1:
        return {**stop(state, f'повтор виклику: {last_calls[0][0]}'), 'step_count': step_count}

    return {'messages': [response], 'step_count': step_count}


def should_continue(state: ReactState) -> Literal['tools', END]:
    if state['messages'][-1].tool_calls:
        return 'tools'
    return END


react_graph = StateGraph(ReactState)

react_graph.add_node('agent', agent_node)
react_graph.add_node('tools', ToolNode(TOOLS, handle_tool_errors=tool_error))

react_graph.add_edge(START, 'agent')
react_graph.add_conditional_edges('agent', should_continue)
react_graph.add_edge('tools', 'agent')

react_app = react_graph.compile(checkpointer=False)

trajectories = []


def run_react(query: str) -> dict:
    """Запускає ReAct-агента, пише траєкторію в trajectory.json, повертає відповідь."""
    initial = {
        'messages': [HumanMessage(query)],
        'step_count': 0,
        'start_time': time.monotonic(),
        'stop_reason': None,
    }
    config = {'recursion_limit': MAX_LLM_STEPS * 2 + 5}  # Один крок LLM це два вузли графа, тому ліміт графа більший за max_steps
    log = {'query': query, 'answer': None, 'stop_reason': None, 'steps': []}

    try:
        for update in react_app.stream(initial, config=config, stream_mode='updates'):
            for node, output in update.items():
                for m in output['messages']:
                    tool_calls = []

                    if m.type == 'ai':
                        for tc in m.tool_calls:
                            tool_calls.append({'name': tc['name'], 'args': tc['args']})
                        log['answer'] = m.text

                    log['steps'].append({
                        'step': len(log['steps']) + 1,
                        'node': node,
                        'output': m.text,
                        'tool_calls': tool_calls,
                        'timestamp': datetime.now(tz=timezone.utc).isoformat(),
                    })

                if output.get('stop_reason'):
                    log['stop_reason'] = output['stop_reason']
    finally:
        trajectories.append(log)

        with open('trajectory.json', 'w', encoding='utf-8') as f:
            json.dump(trajectories, f, ensure_ascii=False, indent=2)

    return log
