"""
Shared FastAPI dependencies.

Provides database sessions, the LLM provider, and the vector store
as injectable dependencies for route handlers.
"""

import logging
from functools import lru_cache
from typing import Generator

from sqlalchemy.orm import Session

from doclens.config import get_settings
from doclens.db.session import get_session, create_tables
from doclens.llm.factory import create_llm
from doclens.llm.base import BaseLLM
from doclens.vectorstore.store import VectorStore

logger = logging.getLogger(__name__)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and close it when done."""
    session = get_session()
    try:
        yield session
    finally:
        session.close()


@lru_cache(maxsize=1)
def get_llm_provider() -> BaseLLM:
    """Return the configured LLM provider (singleton)."""
    return create_llm()


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return the vector store (singleton)."""
    return VectorStore()


def startup() -> None:
    """Run once at application startup."""
    create_tables()
    settings = get_settings()

    # Ensure upload directory exists
    import os
    os.makedirs(settings.upload_dir, exist_ok=True)

    logger.info("DocLens API started — DB tables ensured, upload dir ready")
