"""
SQL guardrails — validates and sanitises LLM-generated SQL before execution.

This is the SECURITY layer between the LLM and the database.
Every generated query must pass all checks here before it touches SQLite.

Interview notes:
- We use sqlglot to parse the SQL into an AST. This catches syntax errors
  and lets us inspect the query structure without fragile regex.
- Multiple lines of defence: keyword blocklist, single-statement check,
  AST type check, row limit wrapping, and execution timeout.
- We also wrap the query in a subquery with LIMIT to cap output size.
- On failure, we return the error so the agent can retry with feedback.
"""

import re
import logging
import time
import threading
from dataclasses import dataclass
from enum import Enum

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)

# DML / DDL keywords that must NEVER appear in a query
BLOCKED_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "TRUNCATE", "REPLACE", "MERGE", "GRANT", "REVOKE",
    "ATTACH", "DETACH", "VACUUM", "REINDEX", "PRAGMA",
}

DEFAULT_MAX_ROWS = 100
DEFAULT_TIMEOUT_SECONDS = 5


class GuardrailVerdict(str, Enum):
    SAFE = "safe"
    BLOCKED = "blocked"
    ERROR = "error"


@dataclass
class GuardrailResult:
    """Result of validating a SQL query."""

    verdict: GuardrailVerdict
    sanitised_sql: str = ""       # The safe, row-limited query (if SAFE)
    error_message: str = ""       # Human-readable reason (if BLOCKED/ERROR)
    original_sql: str = ""


def validate_sql(
    sql: str,
    max_rows: int = DEFAULT_MAX_ROWS,
    dialect: str = "sqlite",
) -> GuardrailResult:
    """
    Validate and sanitise a SQL query.

    Checks (in order):
    1. Not empty
    2. No semicolons (blocks multi-statement injection)
    3. No blocked keywords (DML/DDL)
    4. Parses as valid SQL via sqlglot
    5. Is exactly one SELECT statement (no INSERT, UPDATE, etc.)
    6. Wrap in LIMIT if not already limited

    Args:
        sql: The raw SQL from the LLM.
        max_rows: Maximum rows to return.
        dialect: SQL dialect for parsing.

    Returns:
        GuardrailResult with verdict and sanitised query or error.
    """
    original = sql.strip()

    # ── 1. Empty check ──────────────────────────
    if not original:
        return GuardrailResult(
            verdict=GuardrailVerdict.BLOCKED,
            error_message="Query is empty",
            original_sql=original,
        )

    # ── 2. Semicolon check (multi-statement) ────
    # Remove trailing semicolon (common in LLM output) but block embedded ones
    cleaned = original.rstrip(";").strip()
    if ";" in cleaned:
        return GuardrailResult(
            verdict=GuardrailVerdict.BLOCKED,
            error_message="Multiple statements detected (semicolons not allowed)",
            original_sql=original,
        )

    # ── 3. Blocked keywords ─────────────────────
    # Check uppercase tokens against blocklist
    tokens = re.findall(r'[A-Za-z_]+', cleaned.upper())
    found_blocked = BLOCKED_KEYWORDS.intersection(tokens)
    if found_blocked:
        return GuardrailResult(
            verdict=GuardrailVerdict.BLOCKED,
            error_message=f"Blocked SQL keywords found: {', '.join(sorted(found_blocked))}",
            original_sql=original,
        )

    # ── 4. Parse with sqlglot ───────────────────
    try:
        statements = sqlglot.parse(cleaned, dialect=dialect)
    except Exception as e:
        return GuardrailResult(
            verdict=GuardrailVerdict.ERROR,
            error_message=f"SQL parse error: {e}",
            original_sql=original,
        )

    # ── 5. Exactly one SELECT ───────────────────
    if len(statements) != 1:
        return GuardrailResult(
            verdict=GuardrailVerdict.BLOCKED,
            error_message=f"Expected 1 statement, got {len(statements)}",
            original_sql=original,
        )

    stmt = statements[0]
    if not isinstance(stmt, exp.Select):
        return GuardrailResult(
            verdict=GuardrailVerdict.BLOCKED,
            error_message=f"Only SELECT statements are allowed, got {type(stmt).__name__}",
            original_sql=original,
        )

    # ── 6. Add LIMIT if missing ─────────────────
    existing_limit = stmt.find(exp.Limit)
    if existing_limit is None:
        stmt = stmt.limit(max_rows)
    else:
        # Cap existing limit to max_rows
        try:
            current_limit = int(existing_limit.expression.this)
            if current_limit > max_rows:
                stmt = stmt.limit(max_rows)
        except (ValueError, AttributeError):
            pass  # Leave as-is if we can't parse the limit value

    sanitised = stmt.sql(dialect=dialect)

    return GuardrailResult(
        verdict=GuardrailVerdict.SAFE,
        sanitised_sql=sanitised,
        original_sql=original,
    )


def execute_sql_with_timeout(
    session,
    sql: str,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[list[dict], float]:
    """
    Execute a SQL query with a timeout.

    Args:
        session: SQLAlchemy session.
        sql: Pre-validated SQL query.
        timeout_seconds: Max execution time in seconds.

    Returns:
        Tuple of (list of row dicts, latency in milliseconds).

    Raises:
        TimeoutError: If the query exceeds the timeout.
        Exception: If the query fails.
    """
    result_container: dict = {"rows": None, "error": None}
    start = time.perf_counter()

    def _run():
        try:
            from sqlalchemy import text
            result = session.execute(text(sql))
            columns = list(result.keys())
            rows = [dict(zip(columns, row)) for row in result.fetchall()]
            result_container["rows"] = rows
        except Exception as e:
            result_container["error"] = e

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=timeout_seconds)

    latency_ms = (time.perf_counter() - start) * 1000

    if thread.is_alive():
        raise TimeoutError(f"Query timed out after {timeout_seconds}s")

    if result_container["error"] is not None:
        raise result_container["error"]

    return result_container["rows"], latency_ms
