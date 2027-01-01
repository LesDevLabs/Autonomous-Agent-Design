import time

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from geo_agent import react


# Замість LLM фейкова модель, тому тест не витрачає токени
def invoke_react(monkeypatch, fake_llm):
    monkeypatch.setattr(react, "llm_with_tools", RunnableLambda(fake_llm))
    return react.react_app.invoke({
        "messages": [HumanMessage("Яка висота Говерли?")],
        "step_count": 0,
        "start_time": time.monotonic(),
        "stop_reason": None,
    })


def hoverla_call(messages):
    return AIMessage("", tool_calls=[
        {"name": "get_mountain_height", "args": {"mountain": "Hoverla"}, "id": f"call_{len(messages)}"},
    ])


def test_react_cycle(monkeypatch):
    def fake_llm(messages):
        if messages[-1].type == "tool":
            return AIMessage("2061 м")
        return hoverla_call(messages)

    result = invoke_react(monkeypatch, fake_llm)
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool", "ai"]
    assert result["messages"][-1].text == "2061 м"
    assert result["stop_reason"] is None


def test_react_stops_on_repeats(monkeypatch):
    result = invoke_react(monkeypatch, hoverla_call)
    assert result["stop_reason"] == "повтор виклику: get_mountain_height"
