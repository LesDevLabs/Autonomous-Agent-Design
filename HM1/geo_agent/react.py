from typing import Annotated, Literal, TypedDict

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from geo_agent.llm import llm
from geo_agent.tools import TOOLS

llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = """You are a geography assistant.
Use ONLY the tools for coordinates, distances and mountain heights; never use numbers from your own knowledge.
Pass city and mountain names to the tools in English (Київ -> Kyiv).
If a tool returns an error or "not found", fix the arguments or honestly say the data is unavailable.
Reply in the same language as the user's question."""


class FinalAnswer(BaseModel):
    answer: str = Field(description="Final answer to the user in the same language as the user's question")
    confidence: float = Field(description="Confidence from 0.0 to 1.0: 1 if all numbers come from tools, lower if data is missing")
    sources: list[str] = Field(description="Names of the tools whose results were used in the answer")


structured_llm = llm.with_structured_output(FinalAnswer)


def formatter_node(state: dict) -> dict:
    """Після завершення циклу перетворює вільний текст агента на FinalAnswer."""
    tool_results = [f"{m.name}: {m.content}" for m in state["messages"] if m.type == "tool"]
    final = structured_llm.invoke(
        f"Question: {state['messages'][0].content}\n"
        f"Agent answer: {state['messages'][-1].content}\n"
        f"Tool results: {tool_results}\n"
        "Build a structured answer using only this data. Reply in the same language as the user's question."
    )
    return {"final_answer": final}


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    final_answer: FinalAnswer | None


def agent_node(state: AgentState) -> dict:
    """LLM вирішує: викликати tool чи дати фінальну відповідь."""
    response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
    return {"messages": [response], "step_count": state["step_count"] + 1}


def should_continue(state: AgentState) -> Literal["tools", "formatter"]:
    """Router: є tool_calls -> виконати tools, інакше -> форматувати відповідь."""
    return "tools" if state["messages"][-1].tool_calls else "formatter"


graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(TOOLS))
graph.add_node("formatter", formatter_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue)
graph.add_edge("tools", "agent")
graph.add_edge("formatter", END)
app = graph.compile()
