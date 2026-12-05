"""
SQLAlchemy ORM models for the DocLens database.

These map directly to the ER diagram in the implementation plan.
Every model uses SQLAlchemy 2.0 declarative style with type hints.

Interview notes:
- We use SQLAlchemy (not raw SQL) so we can switch from SQLite to
  PostgreSQL by changing just the DATABASE_URL connection string.
- Relationships use ``back_populates`` for explicit bidirectional navigation.
- JSON columns store nested data (table rows, raw LLM output) that
  doesn't need its own relational table.
- ``server_default`` for timestamps means the DB sets the value,
  keeping it consistent across application instances.
"""

import datetime
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    JSON,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


class Document(Base):
    """A single uploaded document (PDF or image)."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1000), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    doc_type: Mapped[str] = mapped_column(String(50), default="unknown")  # invoice | report | unknown
    status: Mapped[str] = mapped_column(String(50), default="processing")  # processing | completed | failed
    total_pages: Mapped[int] = mapped_column(Integer, default=0)
    uploaded_at: Mapped[datetime.datetime] = mapped_column(
        DateTime, server_default=func.now()
    )
    processed_at: Mapped[datetime.datetime | None] = mapped_column(DateTime, nullable=True)

    # Relationships
    pages: Mapped[list["Page"]] = relationship("Page", back_populates="document", cascade="all, delete-orphan")
    invoices: Mapped[list["Invoice"]] = relationship("Invoice", back_populates="document", cascade="all, delete-orphan")
    report_metrics: Mapped[list["ReportMetricRow"]] = relationship(
        "ReportMetricRow", back_populates="document", cascade="all, delete-orphan"
    )
    validation_flags: Mapped[list["ValidationFlagRow"]] = relationship(
        "ValidationFlagRow", back_populates="document", cascade="all, delete-orphan"
    )


class Page(Base):
    """One page of a document."""

    __tablename__ = "pages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("documents.id"), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    page_type: Mapped[str] = mapped_column(String(20), nullable=False)  # digital | scanned
    raw_text: Mapped[str] = mapped_column(Text, default="")
    text_method: Mapped[str] = mapped_column(String(20), default="")  # pymupdf | tesseract | vision_llm
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    has_tables: Mapped[bool] = mapped_column(Boolean, default=False)
    has_images: Mapped[bool] = mapped_column(Boolean, default=False)

    # Relationships
    document: Mapped["Document"] = relationship("Document", back_populates="pages")
    extracted_tables: Mapped[list["ExtractedTableRow"]] = relationship(
        "ExtractedTableRow", back_populates="page", cascade="all, delete-orphan"
    )
    report_metrics: Mapped[list["ReportMetricRow"]] = relationship(
        "ReportMetricRow", back_populates="page", cascade="all, delete-orphan"
    )


class ExtractedTableRow(Base):
    """A table extracted from a page (stored as JSON rows)."""

    __tablename__ = "extracted_tables"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    page_id: Mapped[int] = mapped_column(Integer, ForeignKey("pages.id"), nullable=False)
    table_index: Mapped[int] = mapped_column(Integer, default=0)
    headers: Mapped[dict] = mapped_column(JSON, default=list)       # list[str]
    table_data: Mapped[dict] = mapped_column(JSON, default=list)    # list[dict]
    extraction_method: Mapped[str] = mapped_column(String(30), default="pdfplumber")

    page: Mapped["Page"] = relationship("Page", back_populates="extracted_tables")


class Invoice(Base):
    """Structured invoice data extracted from a document."""

    __tablename__ = "invoices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("documents.id"), nullable=False)
    vendor_name: Mapped[str] = mapped_column(String(500), default="")
    invoice_number: Mapped[str] = mapped_column(String(200), default="")
    invoice_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    due_date: Mapped[str | None] = mapped_column(String(20), nullable=True)
    currency: Mapped[str] = mapped_column(String(10), default="USD")
    subtotal: Mapped[float | None] = mapped_column(Float, nullable=True)
    tax_amount: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_amount: Mapped[float] = mapped_column(Float, default=0.0)
    raw_extraction: Mapped[dict] = mapped_column(JSON, default=dict)

    # Relationships
    document: Mapped["Document"] = relationship("Document", back_populates="invoices")
    line_items: Mapped[list["InvoiceLineItemRow"]] = relationship(
        "InvoiceLineItemRow", back_populates="invoice", cascade="all, delete-orphan"
    )


class InvoiceLineItemRow(Base):
    """A single line item from an invoice."""

    __tablename__ = "invoice_line_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    invoice_id: Mapped[int] = mapped_column(Integer, ForeignKey("invoices.id"), nullable=False)
    line_number: Mapped[int] = mapped_column(Integer, default=0)
    description: Mapped[str] = mapped_column(String(500), default="")
    quantity: Mapped[float] = mapped_column(Float, default=1.0)
    unit_price: Mapped[float] = mapped_column(Float, default=0.0)
    amount: Mapped[float] = mapped_column(Float, default=0.0)

    invoice: Mapped["Invoice"] = relationship("Invoice", back_populates="line_items")


class ReportMetricRow(Base):
    """A metric extracted from a report document."""

    __tablename__ = "report_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("documents.id"), nullable=False)
    page_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("pages.id"), nullable=True)
    metric_name: Mapped[str] = mapped_column(String(300), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    unit: Mapped[str] = mapped_column(String(50), default="")
    period: Mapped[str] = mapped_column(String(50), default="")
    source_context: Mapped[str] = mapped_column(Text, default="")

    document: Mapped["Document"] = relationship("Document", back_populates="report_metrics")
    page: Mapped["Page | None"] = relationship("Page", back_populates="report_metrics")


class ValidationFlagRow(Base):
    """A validation issue found during data extraction."""

    __tablename__ = "validation_flags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(Integer, ForeignKey("documents.id"), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)  # invoice | report_metric
    entity_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    flag_type: Mapped[str] = mapped_column(String(50), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime.datetime] = mapped_column(DateTime, server_default=func.now())

    document: Mapped["Document"] = relationship("Document", back_populates="validation_flags")


class ToolCallLog(Base):
    """Log entry for every tool call made by the QA agent."""

    __tablename__ = "tool_call_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(100), default="")
    tool_name: Mapped[str] = mapped_column(String(50), nullable=False)
    input_data: Mapped[dict] = mapped_column(JSON, default=dict)
    output_data: Mapped[dict] = mapped_column(JSON, default=dict)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    called_at: Mapped[datetime.datetime] = mapped_column(DateTime, server_default=func.now())
