"""
Ask endpoint — submit a natural-language question and get an answer.

POST /ask  →  {question: str} → {answer, citations, tool_log}
"""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from doclens.app.dependencies import get_db, get_llm_provider, get_vector_store
from doclens.agent.graph import DocLensAgent
from doclens.llm.base import BaseLLM
from doclens.vectorstore.store import VectorStore

router = APIRouter()


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    citations: list[dict]
    tool_log: list[dict]
    error: str = ""


@router.post("/ask", response_model=AskResponse)
def ask_question(
    request: AskRequest,
    db: Session = Depends(get_db),
):
    """
    Ask a natural-language question about the uploaded documents.

    The agent decides which tool(s) to use (SQL, vector search, calc),
    runs them, and synthesises an answer with citations.
    """
    if not request.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    try:
        llm = get_llm_provider()
    except Exception as e:
        raise HTTPException(503, f"LLM provider not configured: {e}")

    try:
        vector_store = get_vector_store()
    except Exception as e:
        raise HTTPException(503, f"Vector store not available: {e}")

    agent = DocLensAgent(llm=llm, db_session=db, vector_store=vector_store)

    try:
        result = agent.ask(request.question)
    except Exception as e:
        raise HTTPException(500, f"Agent error: {e}")

    return AskResponse(
        answer=result.get("answer", ""),
        citations=result.get("citations", []),
        tool_log=result.get("tool_log", []),
        error=result.get("error", ""),
    )
