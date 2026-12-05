"""
Unit tests for the text chunker.

Tests the chunking logic, overlap behaviour, and edge cases
without needing any PDF files or external dependencies.
"""

import pytest

from doclens.ingestion.chunker import chunk_text, TextChunk


class TestChunkText:
    """Test suite for chunk_text()."""

    def test_empty_text_returns_no_chunks(self):
        result = chunk_text("", page_number=1, source_file="test.pdf")
        assert result == []

    def test_whitespace_only_returns_no_chunks(self):
        result = chunk_text("   \n\n  ", page_number=1, source_file="test.pdf")
        assert result == []

    def test_short_text_returns_single_chunk(self):
        text = "This is a short sentence."
        result = chunk_text(text, page_number=1, source_file="test.pdf", chunk_size=100)
        assert len(result) == 1
        assert result[0].text == text
        assert result[0].page_number == 1
        assert result[0].source_file == "test.pdf"
        assert result[0].chunk_index == 0

    def test_long_text_produces_multiple_chunks(self):
        # Create text longer than one chunk
        text = "Word " * 200  # 1000 chars
        result = chunk_text(
            text, page_number=1, source_file="test.pdf",
            chunk_size=200, chunk_overlap=50,
        )
        assert len(result) > 1

    def test_chunks_have_overlap(self):
        text = "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five."
        result = chunk_text(
            text, page_number=1, source_file="test.pdf",
            chunk_size=40, chunk_overlap=15,
        )
        # With overlap, the end of one chunk should overlap with the start of the next
        if len(result) >= 2:
            # The second chunk should start before the first chunk ends
            assert result[1].start_char < result[0].end_char

    def test_metadata_is_propagated(self):
        text = "Some document text here."
        result = chunk_text(
            text, page_number=5, source_file="report.pdf",
            source_type="ocr",
        )
        assert len(result) == 1
        chunk = result[0]
        assert chunk.page_number == 5
        assert chunk.source_file == "report.pdf"
        assert chunk.source_type == "ocr"

    def test_break_on_paragraph(self):
        text = "First paragraph content.\n\nSecond paragraph content."
        result = chunk_text(
            text, page_number=1, source_file="test.pdf",
            chunk_size=35, chunk_overlap=5,
        )
        # Should prefer to break at \n\n rather than mid-sentence
        assert len(result) >= 2
        assert result[0].text.endswith("content.")

    def test_chunk_indices_are_sequential(self):
        text = "Word " * 200
        result = chunk_text(
            text, page_number=1, source_file="test.pdf",
            chunk_size=100, chunk_overlap=20,
        )
        for i, chunk in enumerate(result):
            assert chunk.chunk_index == i
