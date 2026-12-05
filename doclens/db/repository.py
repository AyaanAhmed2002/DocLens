"""
Repository layer — CRUD operations for persisting ingestion and extraction results.

Keeps all SQLAlchemy ORM interactions in one place so the rest of the
codebase doesn't need to import or think about ORM models.

Interview notes:
- This follows the "Repository" pattern: business logic calls
  ``save_ingestion_result()`` and doesn't know about sessions or commits.
- Using ``session.flush()`` inside helpers lets the caller wrap
  multiple saves in a single transaction if needed.
"""

import datetime
import logging

from sqlalchemy.orm import Session

from doclens.db.models import (
    Document,
    ExtractedTableRow,
    Invoice,
    InvoiceLineItemRow,
    Page,
    ReportMetricRow,
    ValidationFlagRow,
    ToolCallLog,
)
from doclens.ingestion.pipeline import IngestionResult
from doclens.extraction.schemas import ExtractionResult
from doclens.extraction.validator import ValidationFlag

logger = logging.getLogger(__name__)


# ── Ingestion persistence ───────────────────────


def save_ingestion_result(session: Session, result: IngestionResult) -> Document:
    """
    Persist an IngestionResult (pages, tables, raw text) to the database.

    Returns the created Document ORM object (with its ``id`` set).
    """
    doc = Document(
        filename=result.source_file,
        file_path=result.file_path,
        file_hash=result.file_hash,
        total_pages=result.total_pages,
        status="processing",
        uploaded_at=datetime.datetime.now(datetime.UTC),
    )
    session.add(doc)
    session.flush()  # assigns doc.id

    for page_result in result.pages:
        page = Page(
            document_id=doc.id,
            page_number=page_result.page_number,
            page_type=page_result.classification.page_type.value,
            raw_text=page_result.text,
            text_method=page_result.text_method,
            ocr_confidence=page_result.ocr_confidence,
            has_tables=len(page_result.tables) > 0,
            has_images=page_result.classification.has_images,
        )
        session.add(page)
        session.flush()

        # Save extracted tables for this page
        for table in page_result.tables:
            table_row = ExtractedTableRow(
                page_id=page.id,
                table_index=table.table_index,
                headers=table.headers,
                table_data=table.rows,
                extraction_method=table.method,
            )
            session.add(table_row)

    session.commit()
    logger.info("Saved ingestion result for document %d (%s)", doc.id, doc.filename)
    return doc


# ── Extraction persistence ──────────────────────


def save_extraction_result(
    session: Session,
    doc: Document,
    extraction: ExtractionResult,
    page_id: int | None = None,
) -> None:
    """
    Persist structured extraction results (invoice or report metrics).
    """
    doc.doc_type = extraction.doc_type

    if extraction.invoice:
        inv = extraction.invoice
        invoice_row = Invoice(
            document_id=doc.id,
            vendor_name=inv.vendor_name,
            invoice_number=inv.invoice_number,
            invoice_date=str(inv.invoice_date) if inv.invoice_date else None,
            due_date=str(inv.due_date) if inv.due_date else None,
            currency=inv.currency,
            subtotal=inv.subtotal,
            tax_amount=inv.tax_amount,
            total_amount=inv.total_amount,
            raw_extraction=inv.model_dump(mode="json"),
        )
        session.add(invoice_row)
        session.flush()

        for item in inv.line_items:
            li_row = InvoiceLineItemRow(
                invoice_id=invoice_row.id,
                line_number=item.line_number,
                description=item.description,
                quantity=item.quantity,
                unit_price=item.unit_price,
                amount=item.amount,
            )
            session.add(li_row)

    if extraction.report:
        for metric in extraction.report.metrics:
            m_row = ReportMetricRow(
                document_id=doc.id,
                page_id=page_id,
                metric_name=metric.metric_name,
                metric_value=metric.metric_value,
                unit=metric.unit,
                period=metric.period,
                source_context=metric.source_context,
            )
            session.add(m_row)

    session.commit()
    logger.info("Saved extraction result for document %d (type=%s)", doc.id, extraction.doc_type)


# ── Validation flags ────────────────────────────


def save_validation_flags(
    session: Session,
    doc: Document,
    flags: list[ValidationFlag],
    entity_id: int | None = None,
) -> None:
    """Persist validation flags to the database."""
    for flag in flags:
        row = ValidationFlagRow(
            document_id=doc.id,
            entity_type=flag.entity_type,
            entity_id=entity_id,
            flag_type=flag.flag_type.value,
            message=flag.message,
            details=flag.details,
        )
        session.add(row)

    session.commit()
    if flags:
        logger.info("Saved %d validation flags for document %d", len(flags), doc.id)


# ── Document status ─────────────────────────────


def mark_document_complete(session: Session, doc: Document) -> None:
    """Mark a document as fully processed."""
    doc.status = "completed"
    doc.processed_at = datetime.datetime.now(datetime.UTC)
    session.commit()


def mark_document_failed(session: Session, doc: Document, error: str = "") -> None:
    """Mark a document as failed."""
    doc.status = "failed"
    doc.processed_at = datetime.datetime.now(datetime.UTC)
    session.commit()
    logger.error("Document %d marked as failed: %s", doc.id, error)


# ── Queries ─────────────────────────────────────


def get_document_by_hash(session: Session, file_hash: str) -> Document | None:
    """Find a document by its file hash (for deduplication)."""
    return session.query(Document).filter(Document.file_hash == file_hash).first()


def get_document_by_id(session: Session, doc_id: int) -> Document | None:
    """Find a document by its database ID."""
    return session.query(Document).filter(Document.id == doc_id).first()


def get_all_documents(session: Session) -> list[Document]:
    """Return all documents ordered by upload time (newest first)."""
    return session.query(Document).order_by(Document.uploaded_at.desc()).all()


# ── Tool call logging ──────────────────────────


def log_tool_call(
    session: Session,
    session_id: str,
    tool_name: str,
    input_data: dict,
    output_data: dict,
    latency_ms: float,
    success: bool = True,
    error_message: str | None = None,
) -> None:
    """Log a single tool call from the QA agent."""
    row = ToolCallLog(
        session_id=session_id,
        tool_name=tool_name,
        input_data=input_data,
        output_data=output_data,
        latency_ms=latency_ms,
        success=success,
        error_message=error_message,
    )
    session.add(row)
    session.commit()
