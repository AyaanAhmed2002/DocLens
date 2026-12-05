"""Generate sample PDF documents for testing and evaluation."""

from pathlib import Path
import pymupdf

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def create_sample_invoice():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    content = """INVOICE

Vendor Name: Acme Corp
Invoice Number: INV-001
Invoice Date: 2024-01-15
Due Date: 2024-02-15
Currency: USD

Billed Items:
Line 1: Widget A | Quantity: 2 | Unit Price: 10.00 | Amount: 20.00
Line 2: Widget B | Quantity: 3 | Unit Price: 5.00 | Amount: 15.00

Summary:
Subtotal: 35.00
Tax Amount: 3.50
Total Amount: 38.50

Payment Terms: Net 30 days. Thank you for your business!
"""
    page.insert_text((72, 72), content, fontsize=12)
    output_path = SAMPLES_DIR / "sample_invoice.pdf"
    doc.save(str(output_path))
    doc.close()
    print(f"Created: {output_path}")


def create_sample_report():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    content = """Annual Report 2024 — Executive Summary

Performance Overview:
Revenue grew 15% year-over-year to $1,200 million for FY2024.
The operating margin improved from 18% to 21% during the fiscal year.
EBITDA reached $310 million for FY2024.
The company opened 50 new locations in Q4 alone, bringing the global network to record reach.
Total headcount at year-end was 8,500 employees worldwide.

Key Financial Metrics:
- Metric: Revenue | Value: 1200 | Unit: USD millions | Period: FY2024
- Metric: EBITDA | Value: 310 | Unit: USD millions | Period: FY2024
- Metric: Operating Margin | Value: 21 | Unit: % | Period: FY2024
- Metric: Headcount | Value: 8500 | Unit: employees | Period: FY2024

Outlook:
Management expects continued growth and efficiency improvements heading into FY2025.
"""
    page.insert_text((72, 72), content, fontsize=12)
    output_path = SAMPLES_DIR / "sample_report.pdf"
    doc.save(str(output_path))
    doc.close()
    print(f"Created: {output_path}")


if __name__ == "__main__":
    create_sample_invoice()
    create_sample_report()
