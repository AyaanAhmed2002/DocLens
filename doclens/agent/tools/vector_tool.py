"""
Vector search tool — lets the agent answer narrative / contextual questions
by searching text chunks stored in ChromaDB.

Interview notes:
- This tool finds the top-k most similar text chunks to the user's question.
- Each result carries metadata (file, page, source_type) so we can
  build accurate citations.
- We use cosine similarity via the sentence-transformer embeddings.
"""

import logging
from doclens.vectorstore.store import VectorStore, SearchResult
from doclens.agent.logger import ToolLogger
from doclens.agent.citations import Citation, CitationType

logger = logging.getLogger(__name__)


def run_vector_search(
    query: str,
    vector_store: VectorStore,
    k: int = 5,
    tool_logger: ToolLogger | None = None,
) -> dict:
    """
    Search the vector store for chunks matching the query.

    Args:
        query: Natural language search query.
        vector_store: Initialised VectorStore instance.
        k: Number of results to return.
        tool_logger: Optional logger for recording the call.

    Returns:
        dict with keys:
        - "success": bool
        - "results": list[dict] — matching chunks with metadata
        - "citations": list[Citation]
        - "error": str (if not success)
    """
    if tool_logger:
        tool_logger.start("vector_search", {"query": query, "k": k})

    try:
        results = vector_store.search(query, k=k)
    except Exception as e:
        error_msg = f"Vector search error: {e}"
        logger.error(error_msg)
        if tool_logger:
            tool_logger.end(error_msg, success=False, error_message=error_msg)
        return {"success": False, "error": error_msg, "results": [], "citations": []}

    # Build structured results and citations
    result_dicts = []
    citations = []
    for r in results:
        result_dicts.append({
            "text": r.text,
            "score": round(r.score, 4),
            "page_number": r.page_number,
            "source_file": r.source_file,
            "source_type": r.source_type,
        })
        citations.append(Citation(
            source_file=r.source_file,
            page_number=r.page_number,
            citation_type=CitationType.TEXT,
            evidence=r.text,
            relevance_score=r.score,
        ))

    output_summary = f"{len(results)} chunks found"
    if tool_logger:
        tool_logger.end(output_summary, success=True)

    return {
        "success": True,
        "results": result_dicts,
        "citations": citations,
    }
