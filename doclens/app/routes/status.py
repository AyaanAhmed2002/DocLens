"""
Status endpoint — check the processing status of a document.

GET /status/{document_id}
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from doclens.app.dependencies import get_db
from doclens.db.repository import get_document_by_id
from doclens.db.models import ValidationFlagRow

router = APIRouter()


@router.get("/status/{document_id}")
def get_status(document_id: int, db: Session = Depends(get_db)):
    """Return the processing status and summary for a document."""
    doc = get_document_by_id(db, document_id)
    if not doc:
        raise HTTPException(404, f"Document {document_id} not found")

    # Count validation flags
    flags = (
        db.query(ValidationFlagRow)
        .filter(ValidationFlagRow.document_id == doc.id)
        .all()
    )

    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "status": doc.status,
        "doc_type": doc.doc_type,
        "total_pages": doc.total_pages,
        "uploaded_at": str(doc.uploaded_at) if doc.uploaded_at else None,
        "processed_at": str(doc.processed_at) if doc.processed_at else None,
        "validation_flags": [
            {"type": f.flag_type, "message": f.message}
            for f in flags
        ],
    }


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    """List all uploaded documents."""
    from doclens.db.repository import get_all_documents

    docs = get_all_documents(db)
    return [
        {
            "document_id": d.id,
            "filename": d.filename,
            "status": d.status,
            "doc_type": d.doc_type,
            "total_pages": d.total_pages,
            "uploaded_at": str(d.uploaded_at) if d.uploaded_at else None,
        }
        for d in docs
    ]
