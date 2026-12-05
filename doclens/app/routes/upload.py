"""
Upload endpoint — accepts PDF files and runs the ingestion pipeline.

POST /upload  →  accepts a file, returns a job_id.
"""

import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, Depends, HTTPException
from sqlalchemy.orm import Session

from doclens.app.dependencies import get_db, get_llm_provider, get_vector_store
from doclens.config import get_settings
from doclens.ingestion.pipeline import ingest_document
from doclens.extraction.extractor import extract_fields
from doclens.extraction.validator import validate_invoice, validate_report_metric
from doclens.db.repository import (
    save_ingestion_result,
    save_extraction_result,
    save_validation_flags,
    mark_document_complete,
    mark_document_failed,
    get_document_by_hash,
)
from doclens.ingestion.pipeline import compute_file_hash
from doclens.llm.base import BaseLLM
from doclens.vectorstore.store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/upload")
def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Upload a PDF document for processing.

    Steps:
    1. Save file to disk
    2. Check for duplicates (by hash)
    3. Run ingestion pipeline
    4. Run structured extraction (if LLM available)
    5. Validate and store results
    """
    settings = get_settings()

    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted")

    # Save to disk
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / file.filename

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Check for duplicates
    file_hash = compute_file_hash(file_path)
    existing = get_document_by_hash(db, file_hash)
    if existing:
        return {
            "status": "duplicate",
            "message": f"Document already processed (id={existing.id})",
            "document_id": existing.id,
        }

    # Run ingestion
    try:
        llm = get_llm_provider()
    except Exception:
        llm = None
        logger.warning("No LLM configured — running in text-only mode")

    try:
        vector_store = get_vector_store()
    except Exception:
        vector_store = None
        logger.warning("Vector store unavailable")

    try:
        ingestion_result = ingest_document(
            file_path,
            llm=llm,
            enable_vision=llm is not None,
        )

        # Save to database
        doc = save_ingestion_result(db, ingestion_result)

        # Store chunks in vector store
        if vector_store and ingestion_result.all_chunks:
            vector_store.add_chunks(ingestion_result.all_chunks)

        # Run structured extraction (if LLM available)
        if llm:
            try:
                full_text = "\n\n".join(p.text for p in ingestion_result.pages if p.text)
                extraction = extract_fields(full_text, llm)
                save_extraction_result(db, doc, extraction)

                # Validate
                flags = []
                if extraction.invoice:
                    flags.extend(validate_invoice(extraction.invoice))
                if extraction.report:
                    for metric in extraction.report.metrics:
                        flags.extend(validate_report_metric(metric))

                if flags:
                    save_validation_flags(db, doc, flags)

            except Exception as e:
                logger.error("Extraction failed: %s", e)

        mark_document_complete(db, doc)

        return {
            "status": "completed",
            "document_id": doc.id,
            "filename": doc.filename,
            "total_pages": doc.total_pages,
            "tables_found": len(ingestion_result.all_tables),
            "chunks_indexed": len(ingestion_result.all_chunks),
            "errors": ingestion_result.errors,
        }

    except Exception as e:
        logger.error("Upload processing failed: %s", e)
        raise HTTPException(500, f"Processing failed: {e}")
