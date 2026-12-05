"""
Table extraction from PDF pages using pdfplumber.

pdfplumber uses line-detection heuristics to find table structures.
Each extracted table includes its page number and position for citation.

Interview notes:
- pdfplumber detects tables by looking for intersecting horizontal and
  vertical lines on the page.  It works well for typical business tables
  but can miss borderless tables or merged cells.
- We normalise headers and pad short rows so every row-dict has the
  same keys — this makes downstream SQL loading straightforward.
- If a page has no headers, we generate column_0, column_1, … names.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber


@dataclass
class ExtractedTable:
    """A single table extracted from a PDF page."""

    page_number: int                   # 1-indexed
    table_index: int                   # Which table on the page (0-based)
    headers: list[str]                 # Column names
    rows: list[dict[str, str]]         # Each row as {header: value}
    source_file: str
    method: str = "pdfplumber"
    raw_data: list[list[str]] = field(default_factory=list, repr=False)


def _clean_cell(value: str | None) -> str:
    """Clean a single cell value — replace None with empty string."""
    if value is None:
        return ""
    return str(value).strip()


def extract_tables_from_page(
    pdf: pdfplumber.PDF,
    page_index: int,
    source_file: str,
) -> list[ExtractedTable]:
    """
    Extract all tables from one PDF page.

    Returns a list because a page can contain multiple tables.
    """
    page = pdf.pages[page_index]
    tables = page.extract_tables()

    results: list[ExtractedTable] = []
    for table_idx, table in enumerate(tables):
        if not table or len(table) < 2:
            continue  # skip empty tables or header-only tables

        # First row → headers; generate names for blank headers
        raw_headers = table[0]
        headers = [
            _clean_cell(h) or f"column_{i}" for i, h in enumerate(raw_headers)
        ]

        # Remaining rows → list of dicts
        rows: list[dict[str, str]] = []
        for row in table[1:]:
            # Pad if the row has fewer cells than headers
            padded = list(row) + [None] * (len(headers) - len(row))
            row_dict = {
                headers[i]: _clean_cell(padded[i]) for i in range(len(headers))
            }
            rows.append(row_dict)

        # Keep the raw 2-D list for debugging / fallback
        raw_data = [[_clean_cell(c) for c in r] for r in table]

        results.append(
            ExtractedTable(
                page_number=page_index + 1,
                table_index=table_idx,
                headers=headers,
                rows=rows,
                source_file=source_file,
                raw_data=raw_data,
            )
        )

    return results


def extract_tables_from_document(
    file_path: str | Path,
    source_file: str,
    page_indices: list[int] | None = None,
) -> list[ExtractedTable]:
    """
    Extract tables from a PDF file.

    Args:
        file_path: Path to the PDF on disk.
        source_file: Original filename for provenance.
        page_indices: Zero-based page indices.  ``None`` → all pages.
    """
    all_tables: list[ExtractedTable] = []

    with pdfplumber.open(str(file_path)) as pdf:
        if page_indices is None:
            page_indices = list(range(len(pdf.pages)))

        for idx in page_indices:
            if idx < len(pdf.pages):
                all_tables.extend(extract_tables_from_page(pdf, idx, source_file))

    return all_tables
