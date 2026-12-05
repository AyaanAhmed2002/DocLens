"""
Application configuration loaded from environment variables.

Uses pydantic-settings for type-safe, validated configuration.
All settings can be overridden via environment variables or a .env file.

Interview notes:
- pydantic-settings reads env vars automatically, matching field names.
- The Settings class is a lazy singleton so we parse .env only once.
- Switching from SQLite to PostgreSQL means changing just DATABASE_URL.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global application settings."""

    # ── LLM ─────────────────────────────────────
    llm_provider: str = "openai"
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""
    llm_model: str = ""          # blank → provider default
    llm_vision_model: str = ""   # blank → provider default

    # ── Embeddings ──────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── Database ────────────────────────────────
    database_url: str = "sqlite:///./doclens.db"

    # ── ChromaDB ────────────────────────────────
    chroma_persist_dir: str = "./chroma_data"

    # ── SQL guardrails ──────────────────────────
    sql_max_rows: int = 100
    sql_timeout_seconds: int = 5
    sql_max_retries: int = 3

    # ── Upload ──────────────────────────────────
    upload_dir: str = "./uploads"

    # ── OCR ─────────────────────────────────────
    tesseract_cmd: str | None = None
    ocr_dpi: int = 300
    ocr_lang: str = "eng"
    ocr_confidence_threshold: float = 60.0

    # ── Chunking ────────────────────────────────
    chunk_size: int = 800
    chunk_overlap: int = 150

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


# ── Lazy singleton ──────────────────────────────
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the global Settings instance, creating it on first call."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
