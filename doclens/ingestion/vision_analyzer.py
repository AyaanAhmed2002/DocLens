"""
Vision analyzer: sends page images to a vision-capable LLM to describe
charts, graphs, and figures, and to extract their underlying data.

Also serves as a fallback when Tesseract OCR confidence is too low.

Interview notes:
- We render at 200 DPI for vision analysis (lower than OCR) because
  LLM vision models work well at moderate resolution and higher DPI
  just burns more tokens.
- The prompt asks for a structured DESCRIPTION / DATA_POINTS / CHART_TYPE
  block so we can parse the response deterministically.
- The fallback prompt asks the LLM to simply transcribe the page — this
  can be more accurate than Tesseract on unusual fonts or languages.
"""

import io
from dataclasses import dataclass

import fitz  # PyMuPDF

from doclens.llm.base import BaseLLM
from doclens.ingestion.ocr_engine import page_to_image


@dataclass
class VisionAnalysis:
    """Result of vision-LLM analysis of a page image."""

    page_number: int           # 1-indexed
    description: str           # Natural-language description
    data_points: str           # Structured data extracted (text / JSON-like)
    chart_type: str | None     # "bar chart", "line graph", etc. — or None
    source_file: str
    method: str = "vision_llm"


# ── Prompts ─────────────────────────────────────

CHART_ANALYSIS_PROMPT = """\
Analyze this document page image. Provide:

1. **Description**: A clear, detailed description of what is on this page.
   Focus on any charts, graphs, figures, or complex tables.

2. **Data Points**: If there are charts or graphs, extract the actual data
   values that are visible. Format as a structured list.
   If it is a table that is hard to parse, reproduce its content.

3. **Chart Type**: If there is a chart or graph, identify its type
   (bar chart, line graph, pie chart, scatter plot, etc.).
   If there is no chart, write "none".

Format your response EXACTLY like this:

DESCRIPTION:
<your description>

DATA_POINTS:
<extracted data>

CHART_TYPE:
<type or "none">
"""

OCR_FALLBACK_PROMPT = """\
This is a scanned document page where automated OCR produced low-confidence
results. Please read and transcribe ALL text visible on this page as
accurately as possible. Preserve the layout structure (headings, paragraphs,
lists, tables) as much as you can.

Respond with ONLY the transcribed text, nothing else.
"""


# ── Public API ──────────────────────────────────


def analyze_page_image(
    doc: fitz.Document,
    page_index: int,
    source_file: str,
    llm: BaseLLM,
    dpi: int = 200,
) -> VisionAnalysis:
    """
    Send a page image to a vision LLM for analysis.

    Args:
        doc: An open PyMuPDF document.
        page_index: Zero-based page index.
        source_file: Original filename.
        llm: A concrete BaseLLM with vision support.
        dpi: Rendering DPI (200 is a good quality / cost trade-off).
    """
    img_bytes = _render_page_to_png(doc, page_index, dpi)

    response = llm.vision(
        prompt=CHART_ANALYSIS_PROMPT,
        images=[img_bytes],
        system="You are a document-analysis expert. Extract information accurately.",
    )

    description, data_points, chart_type = _parse_vision_response(response.content)

    return VisionAnalysis(
        page_number=page_index + 1,
        description=description,
        data_points=data_points,
        chart_type=chart_type,
        source_file=source_file,
    )


def ocr_fallback(
    doc: fitz.Document,
    page_index: int,
    source_file: str,
    llm: BaseLLM,
    dpi: int = 300,
) -> str:
    """
    Use a vision LLM as fallback OCR when Tesseract confidence is low.

    Returns the transcribed text.
    """
    img_bytes = _render_page_to_png(doc, page_index, dpi)

    response = llm.vision(
        prompt=OCR_FALLBACK_PROMPT,
        images=[img_bytes],
        system="You are an expert document reader and transcriber.",
    )

    return response.content.strip()


# ── Helpers ─────────────────────────────────────


def _render_page_to_png(doc: fitz.Document, page_index: int, dpi: int) -> bytes:
    """Render a page to a PNG byte-string."""
    image = page_to_image(doc, page_index, dpi=dpi)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _parse_vision_response(
    response_text: str,
) -> tuple[str, str, str | None]:
    """
    Parse the structured DESCRIPTION / DATA_POINTS / CHART_TYPE response.

    Returns ``(description, data_points, chart_type)``.
    """
    markers = ["DESCRIPTION:", "DATA_POINTS:", "CHART_TYPE:"]
    sections: dict[str, str] = {}

    upper_text = response_text.upper()

    for i, marker in enumerate(markers):
        start = upper_text.find(marker)
        if start == -1:
            continue

        content_start = start + len(marker)

        # Find where this section ends — at the next marker or end-of-string
        end = len(response_text)
        for next_marker in markers[i + 1 :]:
            next_pos = upper_text.find(next_marker, content_start)
            if next_pos != -1:
                end = next_pos
                break

        sections[marker] = response_text[content_start:end].strip()

    description = sections.get("DESCRIPTION:", "")
    data_points = sections.get("DATA_POINTS:", "")
    raw_chart = sections.get("CHART_TYPE:", "")
    chart_type = raw_chart if raw_chart.lower() not in ("none", "") else None

    # Fallback: if parsing failed entirely, use the whole response
    if not description and not data_points:
        description = response_text.strip()

    return description, data_points, chart_type
