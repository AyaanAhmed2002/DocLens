"""
OCR engine using Tesseract for scanned PDF pages.

Renders each page to a high-resolution image with PyMuPDF,
runs Tesseract, and returns the recognised text with a confidence score.

Interview notes:
- We render at 300 DPI (the standard for OCR) because lower DPI
  degrades accuracy, especially for small text.
- pytesseract.image_to_data() gives per-word confidence — we average
  them (excluding -1 = "no text") to get an overall page confidence.
- If the confidence is below a threshold the pipeline can fall back
  to a vision LLM for better accuracy (at higher cost).
"""

import io
import os
from dataclasses import dataclass

import fitz  # PyMuPDF — renders pages to images
import pytesseract
from PIL import Image


@dataclass
class OCRResult:
    """OCR output for a single page."""

    page_number: int      # 1-indexed
    text: str
    confidence: float     # Average per-word confidence (0.0 – 100.0)
    source_file: str
    method: str = "tesseract"


# Apply custom Tesseract path if set in the environment
_tesseract_cmd = os.getenv("TESSERACT_CMD")
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd


def page_to_image(
    doc: fitz.Document, page_index: int, dpi: int = 300
) -> Image.Image:
    """
    Render a PDF page to a PIL Image at the given DPI.

    PyMuPDF's default rendering is 72 DPI, so we scale accordingly.
    """
    page = doc[page_index]
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    pixmap = page.get_pixmap(matrix=matrix)

    img_bytes = pixmap.tobytes("png")
    return Image.open(io.BytesIO(img_bytes))


def ocr_page(
    doc: fitz.Document,
    page_index: int,
    source_file: str,
    dpi: int = 300,
    lang: str = "eng",
) -> OCRResult:
    """
    Run OCR on a single PDF page.

    Args:
        doc: An open PyMuPDF document.
        page_index: Zero-based page index.
        source_file: Original filename for provenance.
        dpi: Rendering resolution (300 recommended).
        lang: Tesseract language pack code.
    """
    image = page_to_image(doc, page_index, dpi=dpi)

    # Detailed data gives per-word confidence scores
    ocr_data = pytesseract.image_to_data(
        image, lang=lang, output_type=pytesseract.Output.DICT
    )

    confidences = [float(c) for c in ocr_data["conf"] if int(c) >= 0]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    # Plain text extraction
    text = pytesseract.image_to_string(image, lang=lang).strip()

    return OCRResult(
        page_number=page_index + 1,
        text=text,
        confidence=avg_confidence,
        source_file=source_file,
    )


def ocr_document(
    doc: fitz.Document,
    source_file: str,
    page_indices: list[int] | None = None,
    dpi: int = 300,
    lang: str = "eng",
) -> list[OCRResult]:
    """
    Run OCR on multiple pages of a PDF.

    Args:
        doc: An open PyMuPDF document.
        source_file: Original filename.
        page_indices: Pages to OCR (0-based).  ``None`` → all pages.
    """
    if page_indices is None:
        page_indices = list(range(len(doc)))

    return [ocr_page(doc, i, source_file, dpi=dpi, lang=lang) for i in page_indices]
