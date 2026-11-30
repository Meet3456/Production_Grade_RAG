# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import os
from contextlib import asynccontextmanager
from typing import Optional

import logfire
from dotenv import load_dotenv

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response
from pydantic import BaseModel

from app.agent_graph.graph import rag_agent
from app.guardrails.rails import guard, initialize_rails

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_rails()
    yield


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API",lifespan=lifespan)


class QueryRequest(BaseModel):
    q: str 
    thread_id: Optional[str] = "default_user"


@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}


# Helper function to get last n messages from history
async def _get_recent_history(config: dict, limit: int = 4) -> list[dict[str, str]]:
    """Fetch last N turns from LangGraph memory so guard() understands follow-ups."""
    try:
        state = await rag_agent.aget_state(config)
        raw_messages = (
            state.values.get("messages", []) if state and state.values else []
        )
    except Exception:
        return []

    history = []
    for msg in raw_messages[-limit:]:

        if isinstance(msg, dict) and "role" in msg and "content" in msg:
            history.append({"role": msg["role"], "content": str(msg["content"])})
        elif hasattr(msg, "type") and hasattr(msg, "content"):
            role = "user" if msg.type == "human" else "assistant"
            history.append({"role": role, "content": str(msg.content)})

    return history


@app.post("/query")
async def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow via a POST request.
    No conversation memory yet — every call starts from a blank slate.
    """
    input_query = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": input_query}],
        "current_query": input_query,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph...",
    }

    # configure the checkpointer to use the provided thread_id for memory persistence
    config = {"configurable": {"thread_id": thread_id}}

    try:

        # Gate 1: Deterministic checks + NeMo input rails (async)
        recent_history = await _get_recent_history(config)
        rail_fired, rail_response = await guard(message=input_query, history=recent_history)

        if rail_fired:
            logfire.info("Request handled by guardrails", thread_id=thread_id)
            return {
                "question": input_query,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Handled", "Retrieval: Skipped"],
                "status": "Handled by guardrails.",
                "sources": [],
            }

        # Gate 2: LangGraph Graph RAG pipeline (async)
        final_output = await rag_agent.ainvoke(initial_state, config=config)

        return {
            "question": input_query,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", []),
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": input_query,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": [],
        }
