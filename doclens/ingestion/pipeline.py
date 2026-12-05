"""
Ingestion pipeline: orchestrates the full document processing flow.

Steps:
1. Open the PDF and classify each page (digital vs scanned).
2. For digital pages → extract text (PyMuPDF) and tables (pdfplumber).
3. For scanned pages → OCR (Tesseract); fall back to vision LLM if low confidence.
4. For pages with images/charts → run vision analysis.
5. Chunk all text for vector storage.
6. Return a structured IngestionResult with everything extracted.

Interview notes:
- We process one page at a time to keep memory usage bounded.
- Errors on individual pages are caught and logged — they don't crash
  the whole ingestion.  The IngestionResult.errors list lets the caller
  decide what to do.
- The LLM parameter is optional so the pipeline can run in
  "text-only mode" (no vision) for free, e.g. during unit tests.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

from doclens.ingestion.classifier import (
    PageClassification,
    PageType,
    classify_document,
)
from doclens.ingestion.chunker import TextChunk, chunk_text
from doclens.ingestion.ocr_engine import ocr_page, OCRResult
from doclens.ingestion.table_extractor import ExtractedTable, extract_tables_from_document
from doclens.ingestion.text_extractor import ExtractedText, extract_text_from_page
from doclens.ingestion.vision_analyzer import (
    VisionAnalysis,
    analyze_page_image,
    ocr_fallback,
)
from doclens.llm.base import BaseLLM

logger = logging.getLogger(__name__)

# Fall back to vision LLM when Tesseract confidence is below this %
OCR_CONFIDENCE_THRESHOLD = 60.0


# ── Result dataclasses ──────────────────────────


@dataclass
class PageResult:
    """Everything extracted from a single page."""

    page_number: int
    classification: PageClassification
    text: str
    text_method: str                              # "pymupdf" | "tesseract" | "vision_llm"
    ocr_confidence: float | None = None
    tables: list[ExtractedTable] = field(default_factory=list)
    vision_analysis: VisionAnalysis | None = None
    chunks: list[TextChunk] = field(default_factory=list)


@dataclass
class IngestionResult:
    """Complete output of ingesting one document."""

    source_file: str
    file_path: str
    file_hash: str
    total_pages: int
    pages: list[PageResult]
    all_tables: list[ExtractedTable]
    all_chunks: list[TextChunk]
    errors: list[str] = field(default_factory=list)


# ── Public API ──────────────────────────────────


def compute_file_hash(file_path: str | Path) -> str:
    """SHA-256 hash of a file — used for deduplication."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


def ingest_document(
    file_path: str | Path,
    llm: BaseLLM | None = None,
    enable_vision: bool = True,
    ocr_dpi: int = 300,
    ocr_lang: str = "eng",
) -> IngestionResult:
    """
    Ingest a single PDF through the full pipeline.

    Args:
        file_path: Path to the PDF file on disk.
        llm: LLM provider instance (required for vision analysis).
        enable_vision: Set ``False`` to skip all vision-LLM calls
                       (useful for cost-free "text-only" mode).
        ocr_dpi: Rendering DPI for OCR pages.
        ocr_lang: Tesseract language code.

    Returns:
        An ``IngestionResult`` containing pages, tables, and text chunks.
    """
    file_path = Path(file_path)
    source_file = file_path.name
    file_hash = compute_file_hash(file_path)

    logger.info("Starting ingestion: %s (hash: %s…)", source_file, file_hash[:12])

    doc = fitz.open(str(file_path))
    total_pages = len(doc)

    # 1. Classify pages ──────────────────────────
    classifications = classify_document(doc)
    n_digital = sum(1 for c in classifications if c.page_type == PageType.DIGITAL)
    n_scanned = sum(1 for c in classifications if c.page_type == PageType.SCANNED)
    logger.info("Classified %d pages: %d digital, %d scanned", total_pages, n_digital, n_scanned)

    # 2. Extract tables (pdfplumber operates on the file path) ──────
    all_tables = extract_tables_from_document(str(file_path), source_file)
    tables_by_page: dict[int, list[ExtractedTable]] = {}
    for t in all_tables:
        tables_by_page.setdefault(t.page_number, []).append(t)

    # 3. Process each page ───────────────────────
    page_results: list[PageResult] = []
    all_chunks: list[TextChunk] = []
    errors: list[str] = []

    for cls in classifications:
        try:
            result = _process_page(
                doc=doc,
                page_index=cls.page_number - 1,
                classification=cls,
                source_file=source_file,
                tables=tables_by_page.get(cls.page_number, []),
                llm=llm,
                enable_vision=enable_vision,
                ocr_dpi=ocr_dpi,
                ocr_lang=ocr_lang,
            )
            page_results.append(result)
            all_chunks.extend(result.chunks)
        except Exception as exc:
            msg = f"Error processing page {cls.page_number}: {exc}"
            logger.error(msg)
            errors.append(msg)

    doc.close()

    logger.info(
        "Ingestion complete: %s — %d pages, %d tables, %d chunks, %d errors",
        source_file,
        len(page_results),
        len(all_tables),
        len(all_chunks),
        len(errors),
    )

    return IngestionResult(
        source_file=source_file,
        file_path=str(file_path),
        file_hash=file_hash,
        total_pages=total_pages,
        pages=page_results,
        all_tables=all_tables,
        all_chunks=all_chunks,
        errors=errors,
    )


# ── Per-page processing ────────────────────────


def _process_page(
    doc: fitz.Document,
    page_index: int,
    classification: PageClassification,
    source_file: str,
    tables: list[ExtractedTable],
    llm: BaseLLM | None,
    enable_vision: bool,
    ocr_dpi: int,
    ocr_lang: str,
) -> PageResult:
    """Process a single page according to its classification."""

    text = ""
    text_method = ""
    ocr_confidence: float | None = None
    vision_analysis: VisionAnalysis | None = None

    # ── Text extraction ─────────────────────────
    if classification.page_type == PageType.DIGITAL:
        extracted = extract_text_from_page(doc, page_index, source_file)
        text = extracted.text
        text_method = "pymupdf"
        logger.debug("Page %d: digital, %d chars", classification.page_number, len(text))

    else:
        # Scanned → Tesseract first
        try:
            ocr_result = ocr_page(doc, page_index, source_file, dpi=ocr_dpi, lang=ocr_lang)
            text = ocr_result.text
            text_method = "tesseract"
            ocr_confidence = ocr_result.confidence
            logger.debug(
                "Page %d: scanned, OCR confidence=%.1f%%",
                classification.page_number,
                ocr_confidence,
            )

            # Low confidence → vision-LLM fallback
            if ocr_confidence < OCR_CONFIDENCE_THRESHOLD and llm and enable_vision:
                logger.info(
                    "Page %d: low OCR confidence (%.1f%%), trying vision-LLM fallback",
                    classification.page_number,
                    ocr_confidence,
                )
                fallback_text = ocr_fallback(doc, page_index, source_file, llm, dpi=ocr_dpi)
                if len(fallback_text) > len(text):
                    text = fallback_text
                    text_method = "vision_llm"

        except Exception as exc:
            logger.warning("Page %d: Tesseract failed (%s)", classification.page_number, exc)
            if llm and enable_vision:
                text = ocr_fallback(doc, page_index, source_file, llm, dpi=ocr_dpi)
                text_method = "vision_llm"
            else:
                raise

    # ── Vision analysis (charts / images) ───────
    if classification.has_images and llm and enable_vision:
        try:
            vision_analysis = analyze_page_image(doc, page_index, source_file, llm)
            logger.debug(
                "Page %d: vision analysis done, chart_type=%s",
                classification.page_number,
                vision_analysis.chart_type,
            )
        except Exception as exc:
            logger.warning("Page %d: vision analysis failed (%s)", classification.page_number, exc)

    # ── Chunking ────────────────────────────────
    source_type = "ocr" if classification.page_type == PageType.SCANNED else "text"
    chunks = chunk_text(
        text=text,
        page_number=classification.page_number,
        source_file=source_file,
        source_type=source_type,
    )

    # Also chunk the vision description if available
    if vision_analysis and vision_analysis.description:
        vision_chunks = chunk_text(
            text=vision_analysis.description,
            page_number=classification.page_number,
            source_file=source_file,
            source_type="vision",
        )
        chunks.extend(vision_chunks)

    return PageResult(
        page_number=classification.page_number,
        classification=classification,
        text=text,
        text_method=text_method,
        ocr_confidence=ocr_confidence,
        tables=tables,
        vision_analysis=vision_analysis,
        chunks=chunks,
    )
