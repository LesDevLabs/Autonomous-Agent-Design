from langchain_core.messages import AIMessage
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from geo_agent.llm import llm
from geo_agent.plan_execute import PlanExecuteState, planner_node, replanner_node, should_end
from geo_agent.tools import HITL_TOOLS, RISKY_TOOLS


def hitl_planner_node(state: PlanExecuteState) -> dict:
    """Той самий planner, але він бачить і book_flight."""
    return planner_node(state, HITL_TOOLS)


def executor_with_hitl(state: PlanExecuteState) -> dict:
    """Executor з interrupt для ризикових tools."""
    tools_by_name = {t.name: t for t in HITL_TOOLS}
    step_idx = state['current_step']
    plan = state['plan']

    if step_idx >= len(plan):
        return {'completed': True}

    current_step = plan[step_idx]
    llm_with_tools = llm.bind_tools(HITL_TOOLS)
    response = llm_with_tools.invoke(
        f'Виконай крок: {current_step}\nРезультати: {state["results"]}'
    )

    result = response.text
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_outputs = []
        for tc in response.tool_calls:
            tool_fn = tools_by_name.get(tc['name'])
            if tool_fn:
                args = tc['args']
                edited_note = ''

                if tc['name'] in RISKY_TOOLS:
                    approval = interrupt({
                        'action': tc['name'],
                        'args': tc['args'],
                        'message': (
                            f'Підтвердіть ризикову дію:\n'
                            f'Tool: {tc["name"]}\n'
                            f'Параметри: {tc["args"]}'
                        ),
                    })

                    if not approval.get('approved'):
                        tool_outputs.append(f'{tc["name"]}: Відхилено оператором: {approval.get("reason", "")}')
                        continue

                    new_args = approval.get('args', args)
                    if new_args != args:
                        edited_note = f' (параметри змінено оператором: {new_args})'
                    args = new_args

                try:
                    tool_result = tool_fn.invoke(args)
                except ValidationError as e:
                    tool_result = f'Помилка валідації: {e.errors()[0]["msg"]}'
                tool_outputs.append(f'{tc["name"]}{edited_note}: {tool_result}')

        result = '; '.join(tool_outputs)

    return {
        'current_step': step_idx + 1,
        'results': [*state['results'], f'Крок {step_idx+1}: {result}'],
        'messages': [AIMessage(content=f'Крок {step_idx+1}: {result}')],
    }


hitl_graph = StateGraph(PlanExecuteState)
hitl_graph.add_node('planner', hitl_planner_node)
hitl_graph.add_node('executor', executor_with_hitl)
hitl_graph.add_node('replanner', replanner_node)
hitl_graph.add_edge(START, 'planner')
hitl_graph.add_edge('planner', 'executor')
hitl_graph.add_edge('executor', 'replanner')
hitl_graph.add_conditional_edges('replanner', should_end)
