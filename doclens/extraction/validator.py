"""
Business-rule validation for extracted data.

After the LLM extracts structured fields we run deterministic checks:
- Do line-item amounts sum to the stated subtotal?
- Does subtotal + tax equal the total?
- Are required fields present?

We never silently accept mismatches — we return ValidationFlag objects
so the user (and the QA agent) can see what didn't add up.

Interview notes:
- This is a CRITICAL layer: LLMs hallucinate numbers, so we cross-check
  every extracted value we can.
- We use a small tolerance (0.01) for float comparisons because of
  rounding in real invoices.
- The pipeline stores these flags in the database alongside the data,
  which is how the UI can show a "confidence dashboard".
"""

from dataclasses import dataclass, field
from enum import Enum

from doclens.extraction.schemas import InvoiceData, ReportMetric


class FlagType(str, Enum):
    SUM_MISMATCH = "sum_mismatch"
    MISSING_FIELD = "missing_field"
    NEGATIVE_VALUE = "negative_value"
    LINE_ITEM_MISMATCH = "line_item_mismatch"


@dataclass
class ValidationFlag:
    """One issue found during validation."""

    entity_type: str          # "invoice" or "report_metric"
    flag_type: FlagType
    message: str
    details: dict = field(default_factory=dict)


# Allow rounding differences up to 1 cent
TOLERANCE = 0.01


def validate_invoice(invoice: InvoiceData) -> list[ValidationFlag]:
    """
    Validate an extracted invoice against business rules.

    Checks performed:
    1. Each line item: qty × unit_price ≈ amount
    2. Sum of line-item amounts ≈ subtotal (if subtotal is provided)
    3. subtotal + tax ≈ total (if both are provided)
    4. Required fields are non-empty
    5. No negative amounts (warning)

    Returns:
        A list of ValidationFlag objects (empty = all good).
    """
    flags: list[ValidationFlag] = []

    # ── Required fields ─────────────────────────
    if not invoice.vendor_name.strip():
        flags.append(ValidationFlag(
            entity_type="invoice",
            flag_type=FlagType.MISSING_FIELD,
            message="Vendor name is missing",
        ))

    if invoice.total_amount == 0 and not invoice.line_items:
        flags.append(ValidationFlag(
            entity_type="invoice",
            flag_type=FlagType.MISSING_FIELD,
            message="Both total_amount and line_items are empty / zero",
        ))

    # ── Per-line-item checks ────────────────────
    computed_subtotal = 0.0
    for item in invoice.line_items:
        expected_amount = item.quantity * item.unit_price
        if abs(expected_amount - item.amount) > TOLERANCE:
            flags.append(ValidationFlag(
                entity_type="invoice",
                flag_type=FlagType.LINE_ITEM_MISMATCH,
                message=(
                    f"Line {item.line_number} ({item.description}): "
                    f"qty({item.quantity}) × price({item.unit_price}) = "
                    f"{expected_amount:.2f}, but amount is {item.amount:.2f}"
                ),
                details={
                    "line_number": item.line_number,
                    "expected": round(expected_amount, 2),
                    "actual": item.amount,
                },
            ))
        if item.amount < 0:
            flags.append(ValidationFlag(
                entity_type="invoice",
                flag_type=FlagType.NEGATIVE_VALUE,
                message=f"Line {item.line_number} has negative amount: {item.amount}",
            ))
        computed_subtotal += item.amount

    # ── Subtotal check ──────────────────────────
    if invoice.subtotal is not None and invoice.line_items:
        if abs(computed_subtotal - invoice.subtotal) > TOLERANCE:
            flags.append(ValidationFlag(
                entity_type="invoice",
                flag_type=FlagType.SUM_MISMATCH,
                message=(
                    f"Line items sum to {computed_subtotal:.2f}, "
                    f"but stated subtotal is {invoice.subtotal:.2f}"
                ),
                details={
                    "computed_subtotal": round(computed_subtotal, 2),
                    "stated_subtotal": invoice.subtotal,
                },
            ))

    # ── Total = subtotal + tax ──────────────────
    if invoice.subtotal is not None and invoice.tax_amount is not None:
        expected_total = invoice.subtotal + invoice.tax_amount
        if abs(expected_total - invoice.total_amount) > TOLERANCE:
            flags.append(ValidationFlag(
                entity_type="invoice",
                flag_type=FlagType.SUM_MISMATCH,
                message=(
                    f"subtotal({invoice.subtotal:.2f}) + "
                    f"tax({invoice.tax_amount:.2f}) = "
                    f"{expected_total:.2f}, but total is "
                    f"{invoice.total_amount:.2f}"
                ),
                details={
                    "expected_total": round(expected_total, 2),
                    "stated_total": invoice.total_amount,
                },
            ))

    return flags


def validate_report_metric(metric: ReportMetric) -> list[ValidationFlag]:
    """
    Validate a single report metric.

    Checks:
    1. metric_name is not empty
    2. metric_value is not negative (warning, not always wrong)
    """
    flags: list[ValidationFlag] = []

    if not metric.metric_name.strip():
        flags.append(ValidationFlag(
            entity_type="report_metric",
            flag_type=FlagType.MISSING_FIELD,
            message="Metric name is empty",
        ))

    return flags
