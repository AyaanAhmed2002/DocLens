"""Shared pytest fixtures."""

from pathlib import Path

import pytest


@pytest.fixture
def data_dir() -> Path:
    """Path to the data/samples directory."""
    return Path(__file__).resolve().parent.parent / "data" / "samples"


@pytest.fixture
def tmp_pdf(tmp_path: Path) -> Path:
    """
    Create a minimal valid PDF for testing.

    Uses PyMuPDF to create a 2-page PDF:
      - Page 1: digital text + a simple table
      - Page 2: just text
    """
    import fitz

    doc = fitz.open()

    # Page 1 — text and a "table" (simulated with text)
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text(
        (72, 72),
        "INVOICE\n\nVendor: Acme Corp\nDate: 2024-01-15\n"
        "Invoice #: INV-001\n\n"
        "Item          Qty   Price   Amount\n"
        "Widget A       2    10.00    20.00\n"
        "Widget B       3     5.00    15.00\n"
        "\n"
        "Subtotal: 35.00\nTax (10%): 3.50\nTotal: 38.50",
        fontsize=11,
    )

    # Page 2 — narrative text
    page2 = doc.new_page(width=612, height=792)
    page2.insert_text(
        (72, 72),
        "Annual Report 2024 — Executive Summary\n\n"
        "Revenue grew 15% year-over-year to $1.2 billion.\n"
        "Operating margin improved from 18% to 21%.\n"
        "The company opened 50 new locations in Q4.\n\n"
        "Key metrics:\n"
        "  Revenue: $1,200M (FY2024)\n"
        "  EBITDA:  $310M (FY2024)\n"
        "  Employees: 8,500",
        fontsize=11,
    )

    out_path = tmp_path / "test_document.pdf"
    doc.save(str(out_path))
    doc.close()

    return out_path
