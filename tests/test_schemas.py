"""
Tests for Pydantic extraction schemas.

Verifies that schemas accept valid data, reject invalid data,
and serialise correctly to/from JSON (which is how the LLM
returns them).
"""

import json
import pytest
from datetime import date

from doclens.extraction.schemas import (
    InvoiceData,
    InvoiceLineItem,
    ReportMetric,
    ReportData,
    ExtractionResult,
)


class TestInvoiceSchemas:
    """Tests for invoice Pydantic models."""

    def test_valid_invoice_from_dict(self):
        data = {
            "vendor_name": "Acme Corp",
            "invoice_number": "INV-001",
            "invoice_date": "2024-01-15",
            "total_amount": 38.50,
            "subtotal": 35.00,
            "tax_amount": 3.50,
            "currency": "USD",
            "line_items": [
                {
                    "line_number": 1,
                    "description": "Widget A",
                    "quantity": 2,
                    "unit_price": 10.00,
                    "amount": 20.00,
                }
            ],
        }
        invoice = InvoiceData(**data)
        assert invoice.vendor_name == "Acme Corp"
        assert invoice.total_amount == 38.50
        assert len(invoice.line_items) == 1
        assert invoice.invoice_date == date(2024, 1, 15)

    def test_invoice_from_json_string(self):
        """Simulate what complete_with_schema returns."""
        json_str = json.dumps({
            "vendor_name": "Test",
            "total_amount": 100.0,
            "line_items": [],
        })
        invoice = InvoiceData.model_validate_json(json_str)
        assert invoice.vendor_name == "Test"
        assert invoice.total_amount == 100.0

    def test_invoice_defaults(self):
        """Optional fields should have sensible defaults."""
        invoice = InvoiceData(vendor_name="X", total_amount=10.0)
        assert invoice.invoice_number == ""
        assert invoice.currency == "USD"
        assert invoice.line_items == []
        assert invoice.subtotal is None
        assert invoice.tax_amount is None

    def test_invoice_rejects_missing_required_fields(self):
        """total_amount and vendor_name are required."""
        with pytest.raises(Exception):
            InvoiceData()  # type: ignore

    def test_invoice_serialises_to_json(self):
        invoice = InvoiceData(vendor_name="Test", total_amount=42.0)
        d = invoice.model_dump(mode="json")
        assert d["vendor_name"] == "Test"
        assert d["total_amount"] == 42.0

    def test_line_item_model(self):
        item = InvoiceLineItem(
            line_number=1, description="Widget", quantity=3, unit_price=5.0, amount=15.0
        )
        assert item.line_number == 1
        assert item.amount == 15.0


class TestReportSchemas:
    """Tests for report metric Pydantic models."""

    def test_valid_metric(self):
        m = ReportMetric(
            metric_name="Revenue",
            metric_value=1200.0,
            unit="USD millions",
            period="FY2024",
        )
        assert m.metric_name == "Revenue"
        assert m.metric_value == 1200.0

    def test_report_data_collection(self):
        rd = ReportData(
            metrics=[
                ReportMetric(metric_name="Revenue", metric_value=1200.0),
                ReportMetric(metric_name="EBITDA", metric_value=310.0),
            ]
        )
        assert len(rd.metrics) == 2

    def test_metric_from_json(self):
        json_str = '{"metric_name": "Profit", "metric_value": 500.0}'
        m = ReportMetric.model_validate_json(json_str)
        assert m.metric_name == "Profit"


class TestExtractionResult:
    """Tests for the ExtractionResult wrapper."""

    def test_invoice_result(self):
        result = ExtractionResult(
            doc_type="invoice",
            invoice=InvoiceData(vendor_name="X", total_amount=10.0),
        )
        assert result.doc_type == "invoice"
        assert result.invoice is not None
        assert result.report is None

    def test_report_result(self):
        result = ExtractionResult(
            doc_type="report",
            report=ReportData(metrics=[]),
        )
        assert result.doc_type == "report"
        assert result.report is not None
        assert result.invoice is None
