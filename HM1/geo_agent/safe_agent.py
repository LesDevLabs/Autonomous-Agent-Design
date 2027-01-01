import json
import time
from datetime import datetime, timezone
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from geo_agent.react import SYSTEM_PROMPT, FinalAnswer, formatter_node, llm_with_tools, should_continue
from geo_agent.tools import TOOLS


MAX_LLM_STEPS = 10
TIMEOUT_SECONDS = 60
MAX_REPEATS = 3


class SafeAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    final_answer: FinalAnswer | None
    start_time: float
    stop_reason: str | None


def stop(reason: str, step: int) -> dict:
    """Зупинка: AIMessage без tool_calls, тому router відправить його у formatter (часткова відповідь)."""
    return {"messages": [AIMessage(f"Stopped ({reason}). Answer using only the data collected so far.")], "step_count": step, "stop_reason": reason}


def safe_agent_node(state: SafeAgentState) -> dict:
    """Agent з max_steps, timeout і детекцією зациклення."""
    step = state["step_count"]

    if step >= MAX_LLM_STEPS:
        return stop(f"max_steps: limit of {MAX_LLM_STEPS} LLM calls reached", step)
    if time.monotonic() - state["start_time"] > TIMEOUT_SECONDS:
        return stop(f"timeout: exceeded {TIMEOUT_SECONDS} s", step)

    response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])

    calls = []
    for m in state["messages"] + [response]:
        if m.type == "ai":
            for c in m.tool_calls:
                calls.append((c["name"], json.dumps(c["args"], sort_keys=True)))

    last = calls[-MAX_REPEATS:]
    if len(last) == MAX_REPEATS and len(set(last)) == 1:
        return stop(f"loop: {last[0][0]}({last[0][1]}) repeated {MAX_REPEATS} times in a row", step + 1)

    return {"messages": [response], "step_count": step + 1}


safe_graph = StateGraph(SafeAgentState)
safe_graph.add_node("agent", safe_agent_node)
safe_graph.add_node("tools", ToolNode(TOOLS))
safe_graph.add_node("formatter", formatter_node)
safe_graph.add_edge(START, "agent")
safe_graph.add_conditional_edges("agent", should_continue)
safe_graph.add_edge("tools", "agent")
safe_graph.add_edge("formatter", END)
safe_app = safe_graph.compile()


trajectories = []


def run_agent(query: str) -> dict:
    """Запускає safe_app, логує кожен крок у trajectory.json і повертає підсумок запуску."""
    start = time.monotonic()
    initial = {"messages": [HumanMessage(query)], "step_count": 0, "start_time": start, "stop_reason": None}
    result = {"final_answer": None, "stop_reason": None, "step_count": 0, "tool_calls": []}
    steps = []
    node_input, step_start = query, start
    error = None

    try:
        for update in safe_app.stream(initial, stream_mode="updates"):
            for node, output in update.items():
                calls = []
                if node == "formatter":
                    result["final_answer"] = output["final_answer"]
                    text = output["final_answer"].model_dump_json()
                else:
                    for m in output["messages"]:
                        if m.type == "ai":
                            for c in m.tool_calls:
                                calls.append({"name": c["name"], "args": c["args"]})

                    text = "; ".join(m.text for m in output["messages"] if m.text) or json.dumps(calls, ensure_ascii=False)

                result["step_count"] = output.get("step_count", result["step_count"])
                result["stop_reason"] = output.get("stop_reason", result["stop_reason"])
                result["tool_calls"] += [c["name"] for c in calls]

                now = time.monotonic()
                steps.append({
                    "step": len(steps) + 1,
                    "node": node,
                    "input": node_input[:500],
                    "output": text[:500],
                    "tool_calls": calls,
                    "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                    "duration_ms": int((now - step_start) * 1000),
                })

                node_input, step_start = text, now

    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:500]
        raise
    finally:
        trajectories.append({
            "query": query,
            "total_steps": len(steps),
            "total_time_ms": int((time.monotonic() - start) * 1000),
            "stop_reason": result["stop_reason"],
            "final_answer": result["final_answer"].model_dump() if result["final_answer"] else None,
            "error": error,
            "trajectory": steps,
        })
        with open("trajectory.json", "w", encoding="utf-8") as f:
            json.dump(trajectories, f, ensure_ascii=False, indent=2)

    return result
