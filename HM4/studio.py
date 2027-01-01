"""Графи для LangGraph Studio. Studio передає лише messages, тому решту стану задаємо тут."""
import time
from typing import Annotated, Literal

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from geo_agent.hitl import hitl_graph
from geo_agent.plan_execute import PlanExecuteState, executor_node, planner_node, replanner_node, should_end
from geo_agent.react import ReactState, agent_node, should_continue
from geo_agent.tools import TOOLS, tool_error


def init_node(state: ReactState) -> dict:
    return {'step_count': 0, 'start_time': time.monotonic(), 'stop_reason': None}


react = StateGraph(ReactState, input_schema=MessagesState)
react.add_node('init', init_node)
react.add_node('agent', agent_node)
react.add_node('tools', ToolNode(TOOLS, handle_tool_errors=tool_error))
react.add_edge(START, 'init')
react.add_edge('init', 'agent')
react.add_conditional_edges('agent', should_continue)
react.add_edge('tools', 'agent')
react_app = react.compile()


# operator.add лишає повідомлення зі Studio словниками, а add_messages робить з них HumanMessage
class StudioPlanState(PlanExecuteState):
    messages: Annotated[list, add_messages]


def next_step(state: StudioPlanState) -> Literal['executor', END]:
    return should_end(state)


plan = StateGraph(StudioPlanState, input_schema=MessagesState)
plan.add_node('planner', planner_node, input_schema=StudioPlanState)
plan.add_node('executor', executor_node, input_schema=StudioPlanState)
plan.add_node('replanner', replanner_node, input_schema=StudioPlanState)
plan.add_edge(START, 'planner')
plan.add_edge('planner', 'executor')
plan.add_edge('executor', 'replanner')
plan.add_conditional_edges('replanner', next_step)
plan_app = plan.compile()

hitl_app = hitl_graph.compile(interrupt_before=['risky_tools'])
