"""
Tests for the extraction validation logic.

These are CRITICAL tests — they verify that we catch bad LLM output
(wrong sums, missing fields) instead of silently accepting it.
"""

import pytest

from doclens.extraction.schemas import InvoiceData, InvoiceLineItem, ReportMetric
from doclens.extraction.validator import (
    validate_invoice,
    validate_report_metric,
    FlagType,
)


class TestInvoiceValidation:
    """Tests for invoice validation rules."""

    def test_valid_invoice_no_flags(self):
        """A perfectly consistent invoice should produce zero flags."""
        invoice = InvoiceData(
            vendor_name="Acme Corp",
            invoice_number="INV-001",
            total_amount=38.50,
            subtotal=35.00,
            tax_amount=3.50,
            line_items=[
                InvoiceLineItem(
                    line_number=1, description="Widget A",
                    quantity=2, unit_price=10.00, amount=20.00,
                ),
                InvoiceLineItem(
                    line_number=2, description="Widget B",
                    quantity=3, unit_price=5.00, amount=15.00,
                ),
            ],
        )
        flags = validate_invoice(invoice)
        assert len(flags) == 0

    def test_line_item_math_mismatch(self):
        """Flag when qty × price ≠ amount."""
        invoice = InvoiceData(
            vendor_name="Test Vendor",
            total_amount=100.00,
            line_items=[
                InvoiceLineItem(
                    line_number=1, description="Item",
                    quantity=2, unit_price=10.00, amount=25.00,  # Should be 20
                ),
            ],
        )
        flags = validate_invoice(invoice)
        line_flags = [f for f in flags if f.flag_type == FlagType.LINE_ITEM_MISMATCH]
        assert len(line_flags) == 1
        assert "25.00" in line_flags[0].message

    def test_subtotal_mismatch(self):
        """Flag when line items don't sum to stated subtotal."""
        invoice = InvoiceData(
            vendor_name="Test Vendor",
            total_amount=50.00,
            subtotal=99.99,  # Wrong
            line_items=[
                InvoiceLineItem(
                    line_number=1, description="Item",
                    quantity=1, unit_price=50.00, amount=50.00,
                ),
            ],
        )
        flags = validate_invoice(invoice)
        sum_flags = [f for f in flags if f.flag_type == FlagType.SUM_MISMATCH]
        assert len(sum_flags) >= 1

    def test_total_equals_subtotal_plus_tax(self):
        """Flag when subtotal + tax ≠ total."""
        invoice = InvoiceData(
            vendor_name="Test Vendor",
            total_amount=100.00,
            subtotal=80.00,
            tax_amount=10.00,  # 80 + 10 = 90 ≠ 100
        )
        flags = validate_invoice(invoice)
        sum_flags = [f for f in flags if f.flag_type == FlagType.SUM_MISMATCH]
        assert len(sum_flags) >= 1
        assert "90.00" in sum_flags[0].message

    def test_missing_vendor_name(self):
        """Flag when vendor_name is empty."""
        invoice = InvoiceData(vendor_name="", total_amount=10.00)
        flags = validate_invoice(invoice)
        missing = [f for f in flags if f.flag_type == FlagType.MISSING_FIELD]
        assert len(missing) >= 1

    def test_negative_line_item_flagged(self):
        """Flag negative amounts."""
        invoice = InvoiceData(
            vendor_name="Test",
            total_amount=-5.00,
            line_items=[
                InvoiceLineItem(
                    line_number=1, description="Refund",
                    quantity=1, unit_price=-5.00, amount=-5.00,
                ),
            ],
        )
        flags = validate_invoice(invoice)
        neg_flags = [f for f in flags if f.flag_type == FlagType.NEGATIVE_VALUE]
        assert len(neg_flags) >= 1

    def test_rounding_tolerance(self):
        """Small rounding differences (< 0.01) should NOT be flagged."""
        invoice = InvoiceData(
            vendor_name="Test Vendor",
            total_amount=38.50,
            subtotal=35.00,
            tax_amount=3.50,
            line_items=[
                InvoiceLineItem(
                    line_number=1, description="Item A",
                    quantity=3, unit_price=11.6667, amount=35.00,  # 3 × 11.6667 ≈ 35.0001
                ),
            ],
        )
        flags = validate_invoice(invoice)
        line_flags = [f for f in flags if f.flag_type == FlagType.LINE_ITEM_MISMATCH]
        # 3 × 11.6667 = 35.0001 — difference is 0.0001, within tolerance
        assert len(line_flags) == 0

    def test_empty_invoice_flags_missing(self):
        """An invoice with no items and zero total should flag missing data."""
        invoice = InvoiceData(vendor_name="", total_amount=0.0)
        flags = validate_invoice(invoice)
        assert len(flags) >= 2  # missing vendor + missing items/total


class TestReportMetricValidation:
    """Tests for report metric validation."""

    def test_valid_metric_no_flags(self):
        metric = ReportMetric(
            metric_name="Revenue",
            metric_value=1200.0,
            unit="USD millions",
            period="FY2024",
        )
        flags = validate_report_metric(metric)
        assert len(flags) == 0

    def test_missing_metric_name(self):
        metric = ReportMetric(metric_name="", metric_value=100.0)
        flags = validate_report_metric(metric)
        assert len(flags) >= 1
        assert flags[0].flag_type == FlagType.MISSING_FIELD
