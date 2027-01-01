import argparse
import json
import time

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from geo_agent import safe_agent
from geo_agent.react import app
from geo_agent.safe_agent import run_agent
from geo_agent.tools import TOOLS, calculate_distance, get_city_coordinates, get_mountain_height


TEST_CASES = [
    {"id": "TC-001", "complexity": "simple", "query": "Яка висота Говерли?",
     "expected": "2061 м; get_mountain_height × 1"},
    {"id": "TC-002", "complexity": "medium", "query": "Які координати Токіо і яка пряма відстань від нього до Лондона?",
     "expected": "35.6762, 139.6503; 9559 км; get_city_coordinates + calculate_distance"},
    {"id": "TC-003", "complexity": "medium", "query": "Що вище: Еверест чи K2, і на скільки метрів?",
     "expected": "Еверест 8849 м, K2 8611 м, різниця 238 м; get_mountain_height × 2"},
    {"id": "TC-004", "complexity": "complex", "query": "Яке місто ближче до Києва: Львів чи Берлін, і на скільки кілометрів?",
     "expected": "Львів 468 км, Берлін 1204 км, різниця 736 км; calculate_distance × 2"},
    {"id": "TC-005", "complexity": "edge", "query": "Яка відстань від Києва до Атлантиди?",
     "expected": "Атлантиди немає в даних; агент не вигадує число"},
]


def demo_tools():
    bad_inputs = [
        (get_city_coordinates, {"city": " "}),
        (get_city_coordinates, {"city": "Kyiv123"}),
        (calculate_distance, {"city_from": "Kyiv", "city_to": "W4rsaw"}),
        (calculate_distance, {"city_from": "Kyiv"}),
        (get_mountain_height, {"mountain": "K"}),
        (get_mountain_height, {"mountain": "Everest", "unit": "ft"}),
        (calculate_distance, {"city_from": "Kyiv", "city_to": "Wфrsaw"}),
        (calculate_distance, {"city_from": "Kyiv"}),
        (calculate_distance, {"city_from": "Kyiv", "city_to": "Warsaw"}),
        (calculate_distance, {"city_from": "Kyiv"}),
        (get_mountain_height, {"mountain": "Kyiv"}),
        (get_mountain_height, {"mountain": "Everest", "unit": "ft"}),
    ]

    for t, args in bad_inputs:
        try:
            t.invoke(args)
            print(f"Працює: {t.name}({args})")
        except ValidationError as e:
            print(f"{t.name}({args}) -> {e.errors()[0]['msg']}")

    for t in TOOLS:
        f = convert_to_openai_tool(t)["function"]
        print(f"{f['name']}: {f['description'].splitlines()[0]}")
        print(f"  args: {list(f['parameters']['properties'])}, required: {f['parameters']['required']}")

    assert get_city_coordinates.invoke({"city": "  kyiv "}) == "Kyiv: lat=50.4501, lon=30.5234"
    assert "not found" in get_city_coordinates.invoke({"city": "Atlantis"})

    assert calculate_distance.invoke({"city_from": "Warsaw", "city_to": "Kyiv"}) == "Warsaw - Kyiv: 689 km"

    assert get_mountain_height.invoke({"mountain": "mont blanc"}) == "Mont Blanc: 4806 m"
    assert "not found" in get_mountain_height.invoke({"mountain": "Olympus"})

    print("тести пройдено")


def demo_react():
    print(app.get_graph().draw_mermaid())

    for q in ["Яка висота Говерли?", "Яка пряма відстань між Києвом і Парижем?", "Яка відстань від Києва до Атлантиди?"]:
        result = app.invoke({"messages": [HumanMessage(q)], "step_count": 0})
        calls = [f"{c['name']}({c['args']})" for m in result["messages"] if m.type == "ai" for c in m.tool_calls]

        print(f"Q: {q}\n  steps: {result['step_count']}\n  tool calls: {calls}\n  final: {result['final_answer'].model_dump()}\n")


def demo_limits():
    """Штучно викликає кожну зупинку: max_steps, timeout, зациклення."""
    safe_agent.MAX_LLM_STEPS = 1
    r = run_agent("Яка пряма відстань між Києвом і Парижем?")
    print("max_steps:", r["step_count"], r["stop_reason"], "|", r["final_answer"].answer)
    safe_agent.MAX_LLM_STEPS = 10

    safe_agent.TIMEOUT_SECONDS = 1
    r = run_agent("Що вище: Еверест чи K2, і на скільки метрів?")
    print("timeout:  ", r["step_count"], r["stop_reason"], "|", r["final_answer"].answer)
    safe_agent.TIMEOUT_SECONDS = 60

    real_llm_with_tools = safe_agent.llm_with_tools
    safe_agent.llm_with_tools = RunnableLambda(lambda msgs: AIMessage("", tool_calls=[
        {"name": "get_mountain_height", "args": {"mountain": "Everest"}, "id": f"call_{len(msgs)}"}]))
    r = run_agent("Яка висота Евересту?")
    print("loop:     ", r["step_count"], r["stop_reason"], "|", r["final_answer"].answer)
    safe_agent.llm_with_tools = real_llm_with_tools


def demo_cases():
    results = []
    for tc in TEST_CASES:
        start = time.monotonic()

        try:
            r = run_agent(tc["query"])
        except Exception as e:
            results.append({"test_id": tc["id"], "query": tc["query"], "status": "error", "error": str(e)})
            continue

        results.append({
            "test_id": tc["id"],
            "complexity": tc["complexity"],
            "query": tc["query"],
            "expected": tc["expected"],
            "actual": r["final_answer"].answer,
            "status": "stopped" if r["stop_reason"] else "success",
            "steps": r["step_count"],
            "tool_calls": r["tool_calls"],
            "elapsed_ms": int((time.monotonic() - start) * 1000),
            "stop_reason": r["stop_reason"],
        })

    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    for r in results:
        print(r["test_id"], r["status"], r.get("steps"), r.get("tool_calls"), r.get("elapsed_ms"), "|", r.get("actual", r.get("error")))


DEMOS = {'tools': demo_tools, 'react': demo_react, 'limits': demo_limits, 'cases': demo_cases}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('demo', choices=DEMOS)
    DEMOS[parser.parse_args().demo]()
