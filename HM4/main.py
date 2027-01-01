import argparse
import json
import sqlite3
from uuid import uuid4

from geo_agent.hitl import hitl_graph
from geo_agent.plan_execute import plan_graph
from geo_agent.react import run_react
from langchain_core.globals import set_debug
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

set_debug(False)

DB_PATH = "agent_state.db"


def demo_react():
    queries = [
        "Що вище: Еверест чи K2, і на скільки метрів?",
        "Чим відома Говерла і де вона знаходиться?",
        "Яка висота Говерли?",
        "Що вище: Еверест чи K2? Хто першим піднявся на вищу з них?",
        "Хто і коли першим піднявся на Кіліманджаро?",
    ]

    for q in queries:
        log = run_react(q)
        used_tools = []

        for step in log["steps"]:
            for tc in step["tool_calls"]:
                used_tools.append(tc["name"])

        print(f"\n-- {q}\nTools: {used_tools}\n{log['answer']}")


def demo_plan():
    app = plan_graph.compile()
    print(app.get_graph().draw_mermaid())

    queries = [
        "Яка висота Говерли?",
        "Що вище Еверест чи Говерла, на скільки метрів?",
        "Яке місто ближче до Києва - Львів чи Берлін? Поверни відстані.",
    ]

    for q in queries:
        print(f"\n=== {q}")
        result = app.invoke(
            {"messages": [HumanMessage(q)]}, config={"recursion_limit": 25}
        )

        for m in result["messages"][1:]:
            print(m.content + "\n")


def demo_checkpoint():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)

    # interrupt_after зупиняє граф після першого кроку executor: імітація падіння посередині плану
    app = plan_graph.compile(
        checkpointer=SqliteSaver(conn), interrupt_after=["executor"]
    )
    config = {"configurable": {"thread_id": f"session-001-{uuid4()}"}}

    result = app.invoke(
        {
            "messages": [
                HumanMessage(
                    "Яке місто ближче до Києва: Львів чи Берлін? Дай координати цього міста."
                )
            ]
        },
        config=config,
    )
    print(f"Steps completed: {result['current_step']}")

    # нове з'єднання: стан лишається тільки у файлі
    conn.close()
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    app = plan_graph.compile(checkpointer=SqliteSaver(conn))

    state = app.get_state(config)
    print(f"Restored state: step={state.values.get('current_step')}, next={state.next}")
    print(f"Plan: {state.values.get('plan')}")
    print(f"Results so far: {state.values.get('results')}")

    result = app.invoke(None, config=config)
    for m in result["messages"][1:]:
        print(m.content)

    # нова сесія має незалежний стан
    config2 = {"configurable": {"thread_id": f"session-002-{uuid4()}"}}
    print(f"session-002 before run: {app.get_state(config2).values}")

    # два запити в одній сесії: історія зберігається, план складається для нового питання
    for q in ["Яка висота Говерли?", "Яка висота K2?"]:
        result2 = app.invoke({"messages": [HumanMessage(q)]}, config=config2)
        print(f"\n{q}\nПлан: {result2['plan']}")

    print("\nІсторія питань у session-002:")
    for m in app.get_state(config2).values["messages"]:
        if m.type == "human":
            print("-", m.content)

    conn.close()


def demo_hitl():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    app = hitl_graph.compile(
        checkpointer=SqliteSaver(conn), interrupt_before=["risky_tools"]
    )  # краще було б interrupt в середині book_flight

    query = "Забронюй переліт з Києва до Варшави на 2027-01-15."

    for scenario in ["approve", "reject"]:
        config = {
            "configurable": {"thread_id": f"hitl-{scenario}-{uuid4()}"},
            "recursion_limit": 15,
        }

        app.invoke({"messages": [HumanMessage(query)]}, config=config)

        state = app.get_state(config)
        tool_calls = state.values["messages"][-1].tool_calls

        print(f"\n=== {scenario}")
        print("Зупинка перед вузлом:", state.next)

        for tc in tool_calls:
            print("Очікує підтвердження:", tc["name"], tc["args"])

        if scenario == "reject":
            # Відмова записується замість результату tool, тому risky_tools не виконується
            rejected = []
            for tc in tool_calls:
                rejected.append(
                    ToolMessage(
                        json.dumps(
                            {
                                "status": "error",
                                "error": "Відхилено оператором: занадто дорого",
                            },
                            ensure_ascii=False,
                        ),
                        tool_call_id=tc["id"],
                    )
                )

            app.update_state(config, {"messages": rejected}, as_node="risky_tools")

        result = app.invoke(None, config=config)

        for m in result["messages"]:
            if m.type == "tool":
                print("Результат tool:", m.text)

        print("Відповідь:", result["messages"][-1].text)

    conn.close()


DEMOS = {
    "react": demo_react,
    "plan": demo_plan,
    "checkpoint": demo_checkpoint,
    "hitl": demo_hitl,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("demo", choices=DEMOS)
    DEMOS[parser.parse_args().demo]()
