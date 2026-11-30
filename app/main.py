# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import os
from typing import Optional

import logfire
from dotenv import load_dotenv

# Now safe to import app modules - logfire is already active
from fastapi import FastAPI, Response
from pydantic import BaseModel

from app.agent_graph.graph import rag_agent


load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")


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


@app.post("/query")
def query(request: QueryRequest):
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
        final_output = rag_agent.invoke(initial_state, config=config)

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
