"""Document ingestion pipeline — PDF parsing, OCR, and vision analysis."""

from doclens.ingestion.pipeline import ingest_document, IngestionResult

__all__ = ["ingest_document", "IngestionResult"]
