import logfire
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from app.agent_graph.nodes.generator import generate_node
from app.agent_graph.nodes.planner import planner_node
from app.agent_graph.nodes.retriever import retrieve_node
from app.agent_graph.state import AgentState
from app.config import settings


def create_checkpointer() -> BaseCheckpointSaver:
    """
    Create a durable Postgres checkpointer for production.
    Falls back to in-memory MemorySaver only if Postgres is unreachable.
    """
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=settings.postgres_uri,
            max_size=20,
            open=False,
            timeout=10,
            num_workers=3,
            check=ConnectionPool.check_connection,
            max_idle=240
        )

        # Verifying connectivity before connecting to postgres otherwise the first request will fail and the agent will not start
        pool.open()
        conn = pool.getconn()
        pool.putconn(conn)

        # Run migrations on a separate autocommit connection so that CREATE INDEX CONCURRENTLY succeeds on Neon.
        try:
            with PostgresSaver.from_conn_string(settings.postgres_uri) as saver:
                saver.setup()
        except Exception as e:
            logfire.warning(
                f"⚠️ Postgres checkpointer setup failed ({e}); falling back to MemorySaver."
            )
            pool.close()
            return MemorySaver()

        checkpointer = PostgresSaver(pool)
        logfire.info("✅ Postgres checkpointer initialized successfully.")
        return checkpointer
        
    except Exception as e:
        logfire.warning(
            f"⚠️ Postgres checkpointer unavailable ({e}); falling back to MemorySaver. "
            "Do not use MemorySaver in production — state is lost on restart."
        )
        return MemorySaver()


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> StateGraph:

    if checkpointer is None:
        checkpointer = create_checkpointer()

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

    # 4. Compile the Graph with Memory
    return workflow.compile(checkpointer=checkpointer)
