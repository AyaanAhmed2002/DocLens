"""
Page classifier: determines if a PDF page is digital (has embedded text)
or scanned (is essentially an image that needs OCR).

Interview notes:
- A "digital" PDF has text encoded as characters (copy-pasteable).
- A "scanned" PDF has the content as a raster image — no selectable text.
- We distinguish them by checking how much text PyMuPDF can extract.
  If it's below a threshold we assume it's a scanned image.
- Pages with images are flagged so the vision analyzer can examine them
  for charts and figures even if the page also contains text.
"""

from dataclasses import dataclass
from enum import Enum

import fitz  # PyMuPDF


class PageType(str, Enum):
    """Whether a page has embedded text or needs OCR."""

    DIGITAL = "digital"
    SCANNED = "scanned"


@dataclass
class PageClassification:
    """Result of classifying a single PDF page."""

    page_number: int      # 1-indexed
    page_type: PageType
    text_length: int      # Number of characters extracted by PyMuPDF
    has_images: bool
    image_count: int
    confidence: float     # 0.0 – 1.0


# Minimum characters of embedded text before we call a page "digital"
MIN_TEXT_CHARS = 50


def classify_page(doc: fitz.Document, page_index: int) -> PageClassification:
    """
    Classify a single PDF page as digital or scanned.

    Args:
        doc: An open PyMuPDF document.
        page_index: Zero-based page index.

    Returns:
        PageClassification with the detection result.
    """
    page = doc[page_index]
    text = page.get_text("text").strip()
    text_length = len(text)

    # Count images on the page
    image_list = page.get_images(full=True)
    image_count = len(image_list)

    # Check if any image covers a large portion of the page
    has_large_image = False
    page_area = page.rect.width * page.rect.height

    for img_info in image_list:
        xref = img_info[0]
        try:
            img_rects = page.get_image_rects(xref)
            for rect in img_rects:
                img_area = rect.width * rect.height
                if page_area > 0 and img_area / page_area > 0.5:
                    has_large_image = True
                    break
        except Exception:
            pass  # Some image types don't expose bounding-box info

    # Classification logic
    if text_length >= MIN_TEXT_CHARS:
        page_type = PageType.DIGITAL
        confidence = min(1.0, text_length / 200)
    elif has_large_image:
        page_type = PageType.SCANNED
        confidence = 0.9
    elif image_count > 0 and text_length < MIN_TEXT_CHARS:
        page_type = PageType.SCANNED
        confidence = 0.7
    else:
        # Almost-empty page — classify as digital (might just be blank)
        page_type = PageType.DIGITAL
        confidence = 0.5

    return PageClassification(
        page_number=page_index + 1,
        page_type=page_type,
        text_length=text_length,
        has_images=image_count > 0,
        image_count=image_count,
        confidence=confidence,
    )


def classify_document(doc: fitz.Document) -> list[PageClassification]:
    """Classify every page in a PDF document."""
    return [classify_page(doc, i) for i in range(len(doc))]
