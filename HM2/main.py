import argparse
import sqlite3
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from geo_agent.hitl import hitl_graph
from geo_agent.plan_execute import plan_graph
from geo_agent.tools import TOOLS, search_knowledge

DB_PATH = 'agent_state.db'


def run_queries(queries: list[str]):
    app = plan_graph.compile()

    for q in queries:
        print(f"\n=== {q}")
        result = app.invoke({"messages": [HumanMessage(q)]}, config={"recursion_limit": 25})

        for m in result["messages"][1:]:
            print(m.content + '\n')


def demo_plan():
    print(plan_graph.compile().get_graph().draw_mermaid())

    queries = [
        "Яка висота Говерли?",
        "Що вище Еверест чи Говерла, на скільки метрів?",
        "Яке місто ближче до Києва - Львів чи Берлін? Поверни відстані.",
    ]
    run_queries(queries)


def demo_rag():
    result = search_knowledge.invoke({'query': 'first ascent of Everest'})
    print(f'RAG result:\n{result}')

    TOOLS.append(search_knowledge)

    # 1 — тільки RAG (опис), 2 — тільки tool (число), 3 — обидва (число + факт)
    queries = [
        "Чим відома Говерла і де вона знаходиться?",
        "Яка висота Говерли?",
        "Що вище: Еверест чи K2? Хто першим піднявся на вищу з них?",
    ]
    run_queries(queries)


def demo_checkpoint():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)

    # interrupt_after зупиняє граф після кроку executor: імітація падіння посередині плану
    app = plan_graph.compile(checkpointer=SqliteSaver(conn), interrupt_after=['executor'])
    config = {'configurable': {'thread_id': f'session-001-{uuid4()}'}}

    result = app.invoke(
        {'messages': [HumanMessage('Яке місто ближче до Києва: Львів чи Берлін? Дай координати цього міста.')]},
        config=config,
    )
    print(f'Steps completed: {result["current_step"]}')

    result = app.invoke(None, config=config)
    print(f'Steps completed: {result["current_step"]}')

    # нове з'єднання: стан лишається тільки у файлі
    conn.close()
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    app = plan_graph.compile(checkpointer=SqliteSaver(conn))

    state = app.get_state(config)
    print(f'Restored state: step={state.values.get("current_step")}')
    print(f'Plan: {state.values.get("plan")}')
    print(f'Results so far: {state.values.get("results")}')

    result = app.invoke(None, config=config)
    for m in result['messages'][1:]:
        print(m.content)

    # нова сесія має незалежний стан
    config2 = {'configurable': {'thread_id': f'session-002-{uuid4()}'}}
    print(f'session-002 before run: {app.get_state(config2).values}')
    result2 = app.invoke({'messages': [HumanMessage('Яка висота Говерли?')]}, config=config2)
    print(f'session-002 plan: {result2["plan"]}')
    print(f'session-001 plan: {app.get_state(config).values["plan"]}')

    conn.close()


def demo_hitl():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    app = hitl_graph.compile(checkpointer=SqliteSaver(conn))

    query = "Забронюй переліт з Києва до Варшави на 2027-01-15."

    for scenario in ['approve', 'reject', 'edit']:
        config = {'configurable': {'thread_id': f'hitl-{scenario}-{uuid4()}'}, 'recursion_limit': 15}

        result = app.invoke({'messages': [HumanMessage(query)]}, config=config)
        details = result['__interrupt__'][0].value
        print(f"\n=== {scenario}\n{details['message']}")

        if scenario == 'approve':
            decision = {'approved': True, 'args': details['args']}
        elif scenario == 'reject':
            decision = {'approved': False, 'reason': 'Занадто дорого'}
        else:
            decision = {'approved': True, 'args': {**details['args'], 'date': '2027-01-20'}}

        result = app.invoke(Command(resume=decision), config=config)
        for m in result['messages'][1:]:
            print(m.content)

    conn.close()


DEMOS = {'plan': demo_plan, 'checkpoint': demo_checkpoint, 'rag': demo_rag, 'hitl': demo_hitl}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('demo', choices=DEMOS)
    DEMOS[parser.parse_args().demo]()
