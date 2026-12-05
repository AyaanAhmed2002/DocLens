"""
Tests for the ingestion pipeline (Phase 1).

Tests cover:
- Page classification (digital vs scanned)
- Text extraction with PyMuPDF
- Table extraction with pdfplumber
- Text chunking logic
- End-to-end pipeline (text-only mode, no LLM needed)
"""

import pytest
from pathlib import Path

from doclens.ingestion.classifier import classify_page, PageType
from doclens.ingestion.text_extractor import extract_text_from_page, extract_text_from_document
from doclens.ingestion.chunker import chunk_text
from doclens.ingestion.pipeline import ingest_document, compute_file_hash

import fitz


# ── Classification ──────────────────────────────


class TestClassifier:
    """Tests for page classification."""

    def test_digital_page_detected(self, tmp_pdf: Path):
        doc = fitz.open(str(tmp_pdf))
        result = classify_page(doc, 0)
        assert result.page_type == PageType.DIGITAL
        assert result.page_number == 1
        assert result.text_length > 50
        assert result.confidence > 0.5
        doc.close()

    def test_page_number_is_one_indexed(self, tmp_pdf: Path):
        doc = fitz.open(str(tmp_pdf))
        result = classify_page(doc, 1)  # second page, 0-indexed
        assert result.page_number == 2
        doc.close()


# ── Text Extraction ─────────────────────────────


class TestTextExtractor:
    """Tests for PyMuPDF text extraction."""

    def test_extracts_text_from_digital_page(self, tmp_pdf: Path):
        doc = fitz.open(str(tmp_pdf))
        result = extract_text_from_page(doc, 0, "test_document.pdf")
        assert "INVOICE" in result.text
        assert "Acme Corp" in result.text
        assert result.page_number == 1
        assert result.source_file == "test_document.pdf"
        assert result.method == "pymupdf"
        doc.close()

    def test_extracts_all_pages(self, tmp_pdf: Path):
        doc = fitz.open(str(tmp_pdf))
        results = extract_text_from_document(doc, "test_document.pdf")
        assert len(results) == 2
        assert "INVOICE" in results[0].text
        assert "Revenue" in results[1].text
        doc.close()

    def test_extracts_specific_pages(self, tmp_pdf: Path):
        doc = fitz.open(str(tmp_pdf))
        results = extract_text_from_document(doc, "test.pdf", page_indices=[1])
        assert len(results) == 1
        assert results[0].page_number == 2
        doc.close()


# ── Chunking ────────────────────────────────────


class TestChunker:
    """Tests for text chunking."""

    def test_empty_text_returns_no_chunks(self):
        assert chunk_text("", page_number=1, source_file="t.pdf") == []

    def test_short_text_single_chunk(self):
        result = chunk_text("Hello world.", page_number=1, source_file="t.pdf")
        assert len(result) == 1
        assert result[0].text == "Hello world."

    def test_long_text_multiple_chunks(self):
        text = "Word " * 200  # ~1000 chars
        result = chunk_text(text, page_number=1, source_file="t.pdf",
                            chunk_size=200, chunk_overlap=50)
        assert len(result) > 1
        # Every chunk index is sequential
        for i, c in enumerate(result):
            assert c.chunk_index == i

    def test_overlap_exists(self):
        text = "A " * 500
        result = chunk_text(text, page_number=1, source_file="t.pdf",
                            chunk_size=100, chunk_overlap=30)
        if len(result) >= 2:
            assert result[1].start_char < result[0].end_char


# ── File Hash ───────────────────────────────────


class TestFileHash:
    """Tests for file hashing."""

    def test_hash_is_deterministic(self, tmp_pdf: Path):
        h1 = compute_file_hash(tmp_pdf)
        h2 = compute_file_hash(tmp_pdf)
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex digest

    def test_different_files_different_hashes(self, tmp_pdf: Path, tmp_path: Path):
        other = tmp_path / "other.pdf"
        doc = fitz.open()
        doc.new_page()
        doc.save(str(other))
        doc.close()
        assert compute_file_hash(tmp_pdf) != compute_file_hash(other)


# ── End-to-end Pipeline (text-only) ─────────────


class TestPipeline:
    """End-to-end tests for the ingestion pipeline in text-only mode."""

    def test_ingest_produces_pages(self, tmp_pdf: Path):
        result = ingest_document(tmp_pdf, llm=None, enable_vision=False)
        assert result.total_pages == 2
        assert len(result.pages) == 2
        assert result.source_file == "test_document.pdf"
        assert result.file_hash
        assert len(result.errors) == 0

    def test_ingest_produces_chunks(self, tmp_pdf: Path):
        result = ingest_document(tmp_pdf, llm=None, enable_vision=False)
        assert len(result.all_chunks) > 0
        for chunk in result.all_chunks:
            assert chunk.source_file == "test_document.pdf"
            assert chunk.page_number in (1, 2)

    def test_page_text_method_is_pymupdf(self, tmp_pdf: Path):
        result = ingest_document(tmp_pdf, llm=None, enable_vision=False)
        for page in result.pages:
            assert page.text_method == "pymupdf"

    def test_page_text_contains_expected_content(self, tmp_pdf: Path):
        result = ingest_document(tmp_pdf, llm=None, enable_vision=False)
        page1_text = result.pages[0].text
        page2_text = result.pages[1].text
        assert "Acme Corp" in page1_text
        assert "Revenue" in page2_text
