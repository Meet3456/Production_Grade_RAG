from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.agent_graph.nodes.generator import generate_node
from app.agent_graph.nodes.planner import planner_node
from app.agent_graph.nodes.retriever import retrieve_node
from app.agent_graph.state import AgentState

# 1. Initialize the State Graph
workflow = StateGraph(AgentState)


# 2. Define the Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("retriever", retrieve_node)
workflow.add_node("generator", generate_node)


# 3. Define the Edges & Routing Logic
def route_planner(state: AgentState):
    """
    Routes the workflow based on the planner's decision.
    """
    if state["current_query"] == "CONVERSATIONAL":
        return "generator"
    return "retriever"

# The planner node is the entry point of the workflow, determining whether to route to the retriever or directly to the generator based on the user's query.
workflow.set_entry_point("planner")

# Conditional Edge: Planner -> Router -> (Retriever OR generator)
workflow.add_conditional_edges(
    "planner", 
    # It decides the next node based on the planner's output. If the planner determines that the query is conversational, it routes to the generator; otherwise, it routes to the retriever for technical context retrieval.
    route_planner, 
    {
        "retriever": "retriever", 
        "generator": "generator"
    }
)

# from retriever it goes to generator node for generating the final response based on the retrieved documents 
workflow.add_edge("retriever", "generator")

# End of the workflow
workflow.add_edge("generator", END)


# --- MEMORY UPGRADE ---
# MemorySaver allows the agent to remember conversations based on 'thread_id'
checkpointer = MemorySaver()


# 4. Compile the Graph with Memory
rag_agent = workflow.compile(checkpointer=checkpointer)
