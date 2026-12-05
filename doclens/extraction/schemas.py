"""
Pydantic schemas for structured data extraction from documents.

These schemas define EXACTLY what the LLM must return when it
extracts fields from invoices, reports, and other document types.

Interview notes:
- Pydantic v2 validates types at construction time, so if the LLM
  returns "abc" for a float field it raises a clear ValidationError
  instead of silently propagating bad data.
- model_json_schema() generates a JSON Schema that we pass to the LLM
  as part of the extraction prompt, so the model knows the shape we expect.
- Optional fields with defaults let extraction succeed even when a
  document doesn't contain every field (we flag missing data separately).
"""

from datetime import date
from pydantic import BaseModel, Field


# ── Invoice schemas ─────────────────────────────


class InvoiceLineItem(BaseModel):
    """A single line item on an invoice."""

    line_number: int = Field(description="Position of this item (1-based)")
    description: str = Field(description="Name or description of the item")
    quantity: float = Field(default=1.0, description="Number of units")
    unit_price: float = Field(description="Price per unit")
    amount: float = Field(description="Total for this line (qty × unit_price)")


class InvoiceData(BaseModel):
    """Structured data extracted from an invoice document."""

    vendor_name: str = Field(description="Name of the vendor / seller")
    invoice_number: str = Field(default="", description="Invoice or receipt number")
    invoice_date: date | None = Field(default=None, description="Date of the invoice (YYYY-MM-DD)")
    due_date: date | None = Field(default=None, description="Payment due date (YYYY-MM-DD)")
    currency: str = Field(default="USD", description="Currency code (USD, EUR, INR, etc.)")
    line_items: list[InvoiceLineItem] = Field(
        default_factory=list,
        description="Individual items / services billed",
    )
    subtotal: float | None = Field(default=None, description="Sum before tax")
    tax_amount: float | None = Field(default=None, description="Tax amount")
    total_amount: float = Field(description="Grand total (subtotal + tax)")


# ── Report / Financial-metric schemas ───────────


class ReportMetric(BaseModel):
    """A single metric extracted from a financial or business report."""

    metric_name: str = Field(description="Name of the metric (e.g., Revenue, EBITDA)")
    metric_value: float = Field(description="Numeric value of the metric")
    unit: str = Field(
        default="",
        description="Unit or scale (e.g., USD, %, millions, employees)",
    )
    period: str = Field(
        default="",
        description="Time period (e.g., Q1 2024, FY2023, YTD)",
    )
    source_context: str = Field(
        default="",
        description="Short snippet of surrounding text for citation",
    )


class ReportData(BaseModel):
    """Collection of metrics extracted from a report page or section."""

    metrics: list[ReportMetric] = Field(default_factory=list)


# ── Wrapper for extraction results ──────────────


class ExtractionResult(BaseModel):
    """
    Wraps the output of LLM-based field extraction for one document.

    The extractor populates either ``invoice`` or ``report`` (or both
    if the document contains mixed content).
    """

    doc_type: str = Field(
        default="unknown",
        description="Detected document type: 'invoice', 'report', or 'unknown'",
    )
    invoice: InvoiceData | None = None
    report: ReportData | None = None
    raw_llm_output: str = Field(
        default="",
        description="The raw LLM response text, kept for debugging",
    )
    extraction_model: str = Field(
        default="",
        description="Which LLM model performed the extraction",
    )
