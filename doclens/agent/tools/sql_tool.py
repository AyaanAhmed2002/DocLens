"""
SQL query tool — lets the agent answer structured-data questions
by running read-only SQL against the extracted data in SQLite.

Every query passes through the guardrails layer before execution.
On failure, the error is returned so the agent can retry.

Interview notes:
- This tool NEVER modifies data — it only runs validated SELECTs.
- The retry loop is in the AGENT (not here). This tool reports errors
  clearly so the agent can fix its query.
- We return column names + rows as a dict so the agent can reason
  about the results without guessing the schema.
"""

import logging
from sqlalchemy.orm import Session

from doclens.agent.guardrails import (
    validate_sql,
    execute_sql_with_timeout,
    GuardrailVerdict,
)
from doclens.agent.logger import ToolLogger
from doclens.agent.citations import Citation, CitationType
from doclens.config import get_settings

logger = logging.getLogger(__name__)


def get_db_schema_description() -> str:
    """
    Return a human-readable description of the database schema.

    The agent uses this to know which tables and columns are available.
    """
    return """\
Available tables and their columns:

1. documents (id, filename, file_path, file_hash, doc_type, status, total_pages, uploaded_at, processed_at)
2. pages (id, document_id, page_number, page_type, raw_text, text_method, ocr_confidence, has_tables, has_images)
3. extracted_tables (id, page_id, table_index, headers [JSON], table_data [JSON list of row dicts], extraction_method)
4. invoices (id, document_id, vendor_name, invoice_number, invoice_date, due_date, currency, subtotal, tax_amount, total_amount, raw_extraction [JSON])
5. invoice_line_items (id, invoice_id, line_number, description, quantity, unit_price, amount)
6. report_metrics (id, document_id, page_id, metric_name, metric_value, unit, period, source_context)
7. validation_flags (id, document_id, entity_type, entity_id, flag_type, message, details [JSON], created_at)

Key relationships:
- documents.id → pages.document_id, invoices.document_id, report_metrics.document_id
- pages.id → extracted_tables.page_id, report_metrics.page_id
- invoices.id → invoice_line_items.invoice_id
"""


def run_sql_query(
    query: str,
    session: Session,
    tool_logger: ToolLogger | None = None,
) -> dict:
    """
    Validate and execute a SQL query against the database.

    Args:
        query: The SQL query string (from the agent).
        session: SQLAlchemy session.
        tool_logger: Optional logger for recording the call.

    Returns:
        dict with keys:
        - "success": bool
        - "columns": list[str] (if success)
        - "rows": list[dict] (if success)
        - "row_count": int (if success)
        - "query_used": str — the sanitised query that was actually run
        - "error": str (if not success)
        - "citations": list[Citation]
    """
    settings = get_settings()

    if tool_logger:
        tool_logger.start("sql_tool", {"query": query})

    # 1. Validate through guardrails
    guard_result = validate_sql(query, max_rows=settings.sql_max_rows)

    if guard_result.verdict != GuardrailVerdict.SAFE:
        error_msg = f"Query blocked: {guard_result.error_message}"
        if tool_logger:
            tool_logger.end(error_msg, success=False, error_message=error_msg)
        return {
            "success": False,
            "error": error_msg,
            "query_used": query,
            "citations": [],
        }

    # 2. Execute with timeout
    try:
        rows, latency_ms = execute_sql_with_timeout(
            session,
            guard_result.sanitised_sql,
            timeout_seconds=settings.sql_timeout_seconds,
        )
    except TimeoutError:
        error_msg = f"Query timed out after {settings.sql_timeout_seconds}s"
        if tool_logger:
            tool_logger.end(error_msg, success=False, error_message=error_msg)
        return {
            "success": False,
            "error": error_msg,
            "query_used": guard_result.sanitised_sql,
            "citations": [],
        }
    except Exception as e:
        error_msg = f"Query execution error: {e}"
        if tool_logger:
            tool_logger.end(error_msg, success=False, error_message=error_msg)
        return {
            "success": False,
            "error": error_msg,
            "query_used": guard_result.sanitised_sql,
            "citations": [],
        }

    # 3. Build result
    columns = list(rows[0].keys()) if rows else []

    # Build citations from result metadata
    citations = []
    source_files = set()
    for row in rows:
        if "filename" in row:
            source_files.add(row["filename"])
        elif "source_file" in row:
            source_files.add(row["source_file"])

    for sf in source_files:
        citations.append(Citation(
            source_file=sf,
            page_number=None,
            citation_type=CitationType.SQL,
            evidence=guard_result.sanitised_sql,
        ))

    # If no source info in results, cite the query itself
    if not citations:
        citations.append(Citation(
            source_file="database",
            page_number=None,
            citation_type=CitationType.SQL,
            evidence=guard_result.sanitised_sql,
        ))

    output_summary = f"{len(rows)} rows, {len(columns)} columns"
    if tool_logger:
        tool_logger.end(output_summary, success=True)

    return {
        "success": True,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "query_used": guard_result.sanitised_sql,
        "citations": citations,
    }
