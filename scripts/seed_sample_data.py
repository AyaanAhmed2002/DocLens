"""
Seed sample documents into SQLite database and ChromaDB vector store.

Usage:
    python scripts/seed_sample_data.py
"""

import sys
import logging
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from doclens.config import get_settings
from doclens.db.session import get_session, create_tables
from doclens.llm.factory import create_llm
from doclens.vectorstore.store import VectorStore
from doclens.ingestion.pipeline import ingest_document, compute_file_hash
from doclens.extraction.extractor import extract_fields
from doclens.extraction.validator import validate_invoice, validate_report_metric
from doclens.db.repository import (
    save_ingestion_result,
    save_extraction_result,
    save_validation_flags,
    mark_document_complete,
    get_document_by_hash,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger("seed_data")

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def seed():
    create_tables()
    session = get_session()
    llm = create_llm()
    vector_store = VectorStore()

    sample_files = list(SAMPLES_DIR.glob("*.pdf"))
    if not sample_files:
        logger.warning("No PDF sample files found in %s", SAMPLES_DIR)
        return

    logger.info("Seeding %d sample document(s)...", len(sample_files))

    for pdf_path in sample_files:
        file_hash = compute_file_hash(pdf_path)
        existing = get_document_by_hash(session, file_hash)
        if existing:
            logger.info("Skipping '%s' — already indexed (ID %d)", pdf_path.name, existing.id)
            continue

        logger.info("Ingesting '%s'...", pdf_path.name)
        ingestion_result = ingest_document(pdf_path, llm=llm, enable_vision=False)

        doc = save_ingestion_result(session, ingestion_result)

        if ingestion_result.all_chunks:
            vector_store.add_chunks(ingestion_result.all_chunks)

        # Structured extraction
        full_text = "\n\n".join(p.text for p in ingestion_result.pages if p.text)
        try:
            extraction = extract_fields(full_text, llm)
            save_extraction_result(session, doc, extraction)

            flags = []
            if extraction.invoice:
                flags.extend(validate_invoice(extraction.invoice))
            if extraction.report:
                for metric in extraction.report.metrics:
                    flags.extend(validate_report_metric(metric))

            if flags:
                save_validation_flags(session, doc, flags)
        except Exception as e:
            logger.warning("Extraction warning for '%s': %s", pdf_path.name, e)

        mark_document_complete(session, doc)
        logger.info("Successfully ingested '%s' (Document ID %d)", pdf_path.name, doc.id)

    session.close()
    logger.info("Done seeding!")


if __name__ == "__main__":
    seed()
