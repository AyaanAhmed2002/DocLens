"""
Tests for the database layer: session management, ORM models, and repository.

Uses an in-memory SQLite database so tests don't touch the real DB.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from doclens.db.models import Base, Document, Page, Invoice, InvoiceLineItemRow
from doclens.db.repository import (
    save_ingestion_result,
    save_extraction_result,
    save_validation_flags,
    mark_document_complete,
    get_document_by_hash,
    get_all_documents,
)
from doclens.ingestion.pipeline import IngestionResult, PageResult
from doclens.ingestion.classifier import PageClassification, PageType
from doclens.extraction.schemas import (
    ExtractionResult,
    InvoiceData,
    InvoiceLineItem,
    ReportData,
    ReportMetric,
)
from doclens.extraction.validator import ValidationFlag, FlagType


@pytest.fixture
def db_session():
    """Create an in-memory SQLite session for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    yield session
    session.close()


@pytest.fixture
def sample_ingestion_result() -> IngestionResult:
    """Create a minimal IngestionResult for testing."""
    page = PageResult(
        page_number=1,
        classification=PageClassification(
            page_number=1,
            page_type=PageType.DIGITAL,
            text_length=200,
            has_images=False,
            image_count=0,
            confidence=1.0,
        ),
        text="INVOICE\nVendor: Acme Corp\nTotal: 38.50",
        text_method="pymupdf",
    )
    return IngestionResult(
        source_file="test.pdf",
        file_path="/tmp/test.pdf",
        file_hash="abc123def456",
        total_pages=1,
        pages=[page],
        all_tables=[],
        all_chunks=[],
    )


class TestDatabasePersistence:
    """Tests for saving and querying data via the repository."""

    def test_save_ingestion_result(self, db_session: Session, sample_ingestion_result):
        doc = save_ingestion_result(db_session, sample_ingestion_result)
        assert doc.id is not None
        assert doc.filename == "test.pdf"
        assert doc.file_hash == "abc123def456"
        assert doc.status == "processing"

    def test_save_creates_pages(self, db_session: Session, sample_ingestion_result):
        doc = save_ingestion_result(db_session, sample_ingestion_result)
        pages = db_session.query(Page).filter(Page.document_id == doc.id).all()
        assert len(pages) == 1
        assert pages[0].page_number == 1
        assert pages[0].page_type == "digital"
        assert "Acme Corp" in pages[0].raw_text

    def test_find_by_hash(self, db_session: Session, sample_ingestion_result):
        save_ingestion_result(db_session, sample_ingestion_result)
        found = get_document_by_hash(db_session, "abc123def456")
        assert found is not None
        assert found.filename == "test.pdf"

    def test_find_by_hash_not_found(self, db_session: Session):
        found = get_document_by_hash(db_session, "nonexistent")
        assert found is None

    def test_get_all_documents(self, db_session: Session, sample_ingestion_result):
        save_ingestion_result(db_session, sample_ingestion_result)
        docs = get_all_documents(db_session)
        assert len(docs) == 1

    def test_mark_complete(self, db_session: Session, sample_ingestion_result):
        doc = save_ingestion_result(db_session, sample_ingestion_result)
        mark_document_complete(db_session, doc)
        assert doc.status == "completed"
        assert doc.processed_at is not None


class TestExtractionPersistence:
    """Tests for saving extraction results."""

    def test_save_invoice_extraction(self, db_session: Session, sample_ingestion_result):
        doc = save_ingestion_result(db_session, sample_ingestion_result)

        extraction = ExtractionResult(
            doc_type="invoice",
            invoice=InvoiceData(
                vendor_name="Acme Corp",
                invoice_number="INV-001",
                total_amount=38.50,
                subtotal=35.00,
                tax_amount=3.50,
                line_items=[
                    InvoiceLineItem(
                        line_number=1, description="Widget",
                        quantity=2, unit_price=10.0, amount=20.0,
                    ),
                ],
            ),
        )
        save_extraction_result(db_session, doc, extraction)

        invoices = db_session.query(Invoice).filter(Invoice.document_id == doc.id).all()
        assert len(invoices) == 1
        assert invoices[0].vendor_name == "Acme Corp"
        assert invoices[0].total_amount == 38.50

        items = db_session.query(InvoiceLineItemRow).filter(
            InvoiceLineItemRow.invoice_id == invoices[0].id
        ).all()
        assert len(items) == 1
        assert items[0].description == "Widget"

    def test_save_report_extraction(self, db_session: Session, sample_ingestion_result):
        doc = save_ingestion_result(db_session, sample_ingestion_result)

        extraction = ExtractionResult(
            doc_type="report",
            report=ReportData(
                metrics=[
                    ReportMetric(metric_name="Revenue", metric_value=1200.0, unit="USD M"),
                ]
            ),
        )
        save_extraction_result(db_session, doc, extraction)
        assert doc.doc_type == "report"


class TestValidationFlagPersistence:
    """Tests for saving validation flags."""

    def test_save_flags(self, db_session: Session, sample_ingestion_result):
        doc = save_ingestion_result(db_session, sample_ingestion_result)

        flags = [
            ValidationFlag(
                entity_type="invoice",
                flag_type=FlagType.SUM_MISMATCH,
                message="Items sum to 50 but subtotal says 60",
                details={"computed": 50, "stated": 60},
            ),
        ]
        save_validation_flags(db_session, doc, flags)

        from doclens.db.models import ValidationFlagRow
        saved = db_session.query(ValidationFlagRow).filter(
            ValidationFlagRow.document_id == doc.id
        ).all()
        assert len(saved) == 1
        assert saved[0].flag_type == "sum_mismatch"
        assert "50" in saved[0].message
