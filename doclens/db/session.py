"""
Database session management.

Creates the SQLAlchemy engine and session factory from DATABASE_URL.
Switching from SQLite to PostgreSQL requires changing only this URL.

Interview notes:
- ``create_engine`` with ``echo=False`` keeps logs clean in production.
- For SQLite we set ``check_same_thread=False`` because FastAPI is
  async and may access the DB from different threads.
- ``create_tables()`` is a development convenience — in production
  you'd use Alembic migrations instead.
"""

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from doclens.config import get_settings
from doclens.db.models import Base


def _build_engine(database_url: str | None = None):
    """Create a SQLAlchemy engine from the configured DATABASE_URL."""
    url = database_url or get_settings().database_url
    connect_args = {}

    # SQLite-specific: allow multi-threaded access
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False

    engine = create_engine(url, connect_args=connect_args, echo=False)

    # Enable WAL mode for SQLite (better concurrent read performance)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_wal(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


# Default engine & session factory (lazy-initialised)
_engine = None
_SessionFactory = None


def get_engine(database_url: str | None = None):
    """Get or create the global engine."""
    global _engine
    if _engine is None:
        _engine = _build_engine(database_url)
    return _engine


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Get or create the global session factory."""
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine(database_url), expire_on_commit=False)
    return _SessionFactory


def get_session(database_url: str | None = None) -> Session:
    """Create a new database session."""
    factory = get_session_factory(database_url)
    return factory()


def create_tables(database_url: str | None = None) -> None:
    """
    Create all tables defined in the ORM models.

    Safe to call multiple times — it only creates tables that don't exist.
    """
    engine = get_engine(database_url)
    Base.metadata.create_all(engine)


def reset_globals() -> None:
    """Reset engine and session factory (useful in tests)."""
    global _engine, _SessionFactory
    if _engine:
        _engine.dispose()
    _engine = None
    _SessionFactory = None
