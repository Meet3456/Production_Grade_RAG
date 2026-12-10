import logfire

from app.agent_graph.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.reranking_service import rerank_documents


def retrieve_node(state: AgentState):
    """
    Performs vector search for technical queries.
    Reranking arrives in a later stage — for now we use Qdrant's top results directly.
    """
    query = state["current_query"]

    with logfire.span(" Knowledge Retrieval "):
        logfire.info(f"Searching Qdrant for: {query}")

        # step 1 - Search Qdrant vector database for relevant documents = retrieves top 15 candidates based on vector similarity
        raw_results = search_enterprise_knowledge(query, limit=15)
        logfire.info(f"Retrieved {len(raw_results)} candidates from Vector DB")

        # Get the content of the retrieved documents
        doc_contents = [doc["content"] for doc in raw_results]

        # step 2 - Rerank the retrieved documents using FlashRank Cross-Encoder for semantic relevance and return the top 5 most relevant documents
        with logfire.span(" Reranking "):
            reranked_docs = rerank_documents(query, doc_contents, top_n=5)
            logfire.info(f"Reranked to {len(reranked_docs)} top documents")

        formatted_docs = [f"CONTENT : {doc}" for doc in reranked_docs]

    return {
        "documents": formatted_docs,
        "status": "Found technical context.",
        "plan": state["plan"] + ["Context Retrieved"],
    }
