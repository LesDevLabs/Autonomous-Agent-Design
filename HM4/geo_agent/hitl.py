from typing import Literal

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from geo_agent.llm import llm
from geo_agent.react import SYSTEM_PROMPT
from geo_agent.tools import RISKY_TOOLS, TOOLS, tool_error

RISKY_NAMES = {t.name for t in RISKY_TOOLS}
HITL_TOOLS = TOOLS + RISKY_TOOLS

HITL_PROMPT = SYSTEM_PROMPT + (
    '\nТи також бронюєш перельоти через book_flight.\n'
    'Якщо оператор відхилив дію, не повторюй її, а повідом користувачу причину.'
)

hitl_llm = llm.bind_tools(HITL_TOOLS)


def hitl_agent_node(state: MessagesState) -> dict:
    response = hitl_llm.invoke([SystemMessage(HITL_PROMPT)] + state['messages'])
    return {'messages': [response]}


def route_tools(state: MessagesState) -> Literal['tools', 'risky_tools', END]:
    """Ризиковий виклик іде в окремий вузол, перед яким граф зупиняється."""
    tool_calls = state['messages'][-1].tool_calls

    if not tool_calls:
        return END

    for tc in tool_calls:
        if tc['name'] in RISKY_NAMES:
            return 'risky_tools'

    return 'tools'


hitl_graph = StateGraph(MessagesState)

hitl_graph.add_node('agent', hitl_agent_node)
hitl_graph.add_node('tools', ToolNode(TOOLS, handle_tool_errors=tool_error))
hitl_graph.add_node('risky_tools', ToolNode(HITL_TOOLS, handle_tool_errors=tool_error))

hitl_graph.add_edge(START, 'agent')
hitl_graph.add_conditional_edges('agent', route_tools)
hitl_graph.add_edge('tools', 'agent')
hitl_graph.add_edge('risky_tools', 'agent')
