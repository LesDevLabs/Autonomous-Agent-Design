import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from geo_agent.llm import llm
from geo_agent.react import run_react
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


def last_user_message(messages: list) -> str:
    """Повертає останнє питання користувача, навіть якщо в сесії їх кілька."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.content
    return ''


def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план виконання задачі."""
    tools_desc = "\n".join(f"- {t.name}: {t.description}" for t in TOOLS)
    user_msg = last_user_message(state['messages'])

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
        'completed': False,
        'messages': [AIMessage(content=f'План: {plan.steps}')],
    }


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок плану вкладеним ReAct-агентом."""
    step_idx = state['current_step']
    plan = state['plan']

    if step_idx >= len(plan):
        return {'completed': True}

    log = run_react(
        f'Виконай цей крок: {plan[step_idx]}\n'
        f'Попередні результати: {state["results"]}'
    )
    result = log['answer']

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
        f'Задача користувача: {last_user_message(state["messages"])}\n'
        f'Оціни прогрес виконання:\n'
        f'План: {plan}\n'
        f'Виконано кроків: {step_idx}/{len(plan)}\n'
        f'Результати: {results}\n'
        f'Залишилось: {remaining}\n'
        f'Обирай finish, щойно в результатах є все для відповіді користувачу, навіть якщо в плані лишились кроки без tools.\n'
        f'Рішення: continue (наступний крок), replan (змінити план), finish (завершити)?\n'
        f'Якщо replan - в updated_steps дай тільки нові кроки, які ще треба виконати.'
    )
    decision = replanner_llm.invoke(prompt)

    msg = AIMessage(content=f'Replanner: {decision.action} — {decision.reasoning}')

    if decision.action == 'finish':
        return {'completed': True, 'messages': [msg]}
    elif decision.action == 'replan' and decision.updated_steps:
        return {'plan': plan[:step_idx] + decision.updated_steps, 'current_step': step_idx, 'messages': [msg]}

    return {'messages': [msg]}


def should_end(state: PlanExecuteState) -> Literal['executor', END]:
    if state.get('completed'):
        return END
    return 'executor'


plan_graph = StateGraph(PlanExecuteState)

plan_graph.add_node('planner', planner_node)
plan_graph.add_node('executor', executor_node)
plan_graph.add_node('replanner', replanner_node)

plan_graph.add_edge(START, 'planner')
plan_graph.add_edge('planner', 'executor')
plan_graph.add_edge('executor', 'replanner')
plan_graph.add_conditional_edges('replanner', should_end)
