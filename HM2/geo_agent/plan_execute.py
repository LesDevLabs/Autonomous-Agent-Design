import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage
from langgraph.graph import START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from geo_agent.llm import llm
from geo_agent.tools import TOOLS


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description='Головна ціль задачі')
    steps: list[str] = Field(description='Список кроків для досягнення цілі')


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal['continue', 'replan', 'finish'] = Field(
        description=(
            'continue = виконати наступний крок плану; '
            'replan = змінити план (якщо поточні кроки не підходять або потрібні нові); '
            'finish = завершити (якщо ціль задачі вже досягнута).'
        )
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description='Оновлені кроки (тільки якщо action=replan).',
    )
    reasoning: str = Field(description='Пояснення рішення.')


planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)


class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]           # список кроків
    current_step: int         # поточний крок (0)
    results: list[str]        # результати виконаних кроків
    completed: bool


def planner_node(state: PlanExecuteState, tools: list = TOOLS) -> dict:
    """Генерує план виконання задачі."""

    tools_desc = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    user_msg = state['messages'][0].content if state['messages'] else ''

    prompt = (
        f'Створи план для виконання задачі: {user_msg}\n'
        f'Розбий на 2-5 конкретних кроків. Кожен крок має бути виконуваним.\n'
        f'Доступні tools:\n{tools_desc}\n'
        f'У кожному кроці вкажи, який tool використати, або що крок виконується без tool.'
    )

    plan = planner_llm.invoke(prompt)

    return {
        'plan': plan.steps,
        'current_step': 0,
        'results': [],
        'messages': [AIMessage(content=f'План: {plan.steps}')],
    }


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок плану."""

    tools_by_name = {t.name: t for t in TOOLS}
    step_idx = state['current_step']
    plan = state['plan']

    if step_idx >= len(plan):
        return {'completed': True}

    current_step = plan[step_idx]

    llm_with_tools = llm.bind_tools(TOOLS)
    response = llm_with_tools.invoke(
        f'Виконай цей крок: {current_step}\n'
        f'Попередні результати: {state["results"]}'
    )

    result = response.text
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_outputs = []

        for tc in response.tool_calls:
            tool_fn = tools_by_name.get(tc['name'])
            if tool_fn:
                try:
                    tool_result = tool_fn.invoke(tc['args'])
                except ValidationError as e:
                    tool_result = f'Помилка валідації: {e.errors()[0]["msg"]}'

                tool_outputs.append(f'{tc["name"]}: {tool_result}')
        result = '; '.join(tool_outputs)

    return {
        'current_step': step_idx + 1,
        'results': [*state['results'], f'Крок {step_idx+1}: {result}'],
        'messages': [AIMessage(content=f'Виконано крок {step_idx+1}: {result}')],
    }


def replanner_node(state: PlanExecuteState) -> dict:
    """Вирішує: продовжити, перепланувати або завершити."""

    plan = state['plan']
    step_idx = state['current_step']
    results = state['results']

    if step_idx >= len(plan):
        return {'completed': True}

    remaining = plan[step_idx:]
    prompt = (
        f'Задача користувача: {state["messages"][0].content}\n'
        f'Оціни прогрес виконання:\n'
        f'План: {plan}\n'
        f'Виконано кроків: {step_idx}/{len(plan)}\n'
        f'Результати: {results}\n'
        f'Залишилось: {remaining}\n'
        f'Рішення: continue (наступний крок), replan (змінити план), finish (завершити)?\n'
        f'Якщо replan — в updated_steps дай тільки нові кроки, які ще треба виконати.'
    )
    decision = replanner_llm.invoke(prompt)

    msg = AIMessage(content=f'Replanner: {decision.action} — {decision.reasoning}')

    if decision.action == 'finish':
        return {'completed': True, 'messages': [msg]}
    elif decision.action == 'replan' and decision.updated_steps:
        return {'plan': plan[:step_idx] + decision.updated_steps, 'current_step': step_idx, 'messages': [msg]}

    return {'messages': [msg]}


def should_end(state: PlanExecuteState) -> Literal['executor', '__end__']:
    if state.get('completed'):
        return '__end__'
    return 'executor'


plan_graph = StateGraph(PlanExecuteState)
plan_graph.add_node('planner', planner_node)
plan_graph.add_node('executor', executor_node)
plan_graph.add_node('replanner', replanner_node)

plan_graph.add_edge(START, 'planner')
plan_graph.add_edge('planner', 'executor')
plan_graph.add_edge('executor', 'replanner')
plan_graph.add_conditional_edges('replanner', should_end)
