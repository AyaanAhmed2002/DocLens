"""
Text extraction from digital PDF pages using PyMuPDF.

Extracts clean text with page-level provenance (file name, page number).
Uses PyMuPDF's "text" mode which preserves natural reading order.

Interview notes:
- PyMuPDF (fitz) is a C-based library — extremely fast.
- "text" mode follows the document's internal text-drawing order,
  which usually matches reading order for single-column layouts.
- We clean up excessive whitespace while preserving paragraph breaks
  so the downstream chunker and LLM see tidy input.
"""

from dataclasses import dataclass

import fitz  # PyMuPDF


@dataclass
class ExtractedText:
    """Text extracted from a single PDF page."""

    page_number: int    # 1-indexed
    text: str
    source_file: str    # Original filename for citation
    method: str = "pymupdf"


def extract_text_from_page(
    doc: fitz.Document,
    page_index: int,
    source_file: str,
) -> ExtractedText:
    """
    Extract text from a single digital PDF page.

    Args:
        doc: An open PyMuPDF document.
        page_index: Zero-based page index.
        source_file: Original filename (for provenance).
    """
    page = doc[page_index]
    text = page.get_text("text")

    # Clean up: collapse runs of blank lines but keep paragraph structure
    lines = text.split("\n")
    cleaned_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped:
            cleaned_lines.append(stripped)
        elif cleaned_lines and cleaned_lines[-1] != "":
            cleaned_lines.append("")  # keep one blank line as a paragraph break

    cleaned_text = "\n".join(cleaned_lines).strip()

    return ExtractedText(
        page_number=page_index + 1,
        text=cleaned_text,
        source_file=source_file,
    )


def extract_text_from_document(
    doc: fitz.Document,
    source_file: str,
    page_indices: list[int] | None = None,
) -> list[ExtractedText]:
    """
    Extract text from multiple pages of a PDF.

    Args:
        doc: An open PyMuPDF document.
        source_file: Original filename for provenance tracking.
        page_indices: Zero-based page indices. ``None`` means all pages.
    """
    if page_indices is None:
        page_indices = list(range(len(doc)))

    return [extract_text_from_page(doc, i, source_file) for i in page_indices]
