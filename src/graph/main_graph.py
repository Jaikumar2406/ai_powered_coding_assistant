import logging

from langgraph.graph import END, StateGraph

from src.agents.action_agent import action_node
from src.agents.memory_agent import memory_node
from src.agents.observation_agent import observation_node
from src.agents.planning_agent import planning_node
from src.agents.reasoning_agent import reasoning_node
from src.agents.supervisor_agent import supervisor_node
from src.agents.tutor_agent import tutor_node
from src.agents.verification_agent import verification_node
from src.state.agent_state import AgentState

logger = logging.getLogger(__name__)

ALL_AGENTS = {
    "observe": observation_node,
    "memory": memory_node,
    "reason": reasoning_node,
    "plan": planning_node,
    "act": action_node,
    "tutor": tutor_node,
    "verify": verification_node,
}


def pipeline_router(state: AgentState) -> str:
    pipeline = state.get("pipeline", [])
    index = state.get("pipeline_index", 0)
    if index < len(pipeline):
        next_agent = pipeline[index]
        logger.info("Router: pipeline_index=%d/%d → %s", index, len(pipeline), next_agent)
        return next_agent
    logger.info("Router: pipeline complete → END")
    return END


def build_agent_graph() -> StateGraph:
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_node)

    for name, node_fn in ALL_AGENTS.items():
        builder.add_node(name, node_fn)

    builder.set_entry_point("supervisor")

    agent_map: dict[str, str] = {name: name for name in ALL_AGENTS}
    agent_map[END] = END

    builder.add_conditional_edges("supervisor", pipeline_router, agent_map)

    for name in ALL_AGENTS:
        builder.add_conditional_edges(name, pipeline_router, agent_map)

    return builder.compile()
