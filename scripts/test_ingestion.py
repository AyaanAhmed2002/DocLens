"""
Quick smoke-test script for the ingestion pipeline.

Usage:
    python -m scripts.test_ingestion <path-to-pdf>

Runs the ingestion pipeline on a single PDF (without a vision LLM)
and prints a summary of what was extracted.
"""

import json
import sys
import logging
from pathlib import Path

# Add project root to path so imports work when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from doclens.ingestion.pipeline import ingest_document


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    if len(sys.argv) < 2:
        print("Usage: python -m scripts.test_ingestion <path-to-pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  DocLens Ingestion — Smoke Test")
    print(f"  File: {pdf_path.name}")
    print(f"{'='*60}\n")

    # Run pipeline without vision LLM (text-only mode)
    result = ingest_document(pdf_path, llm=None, enable_vision=False)

    # ── Summary ─────────────────────────────────
    print(f"Source file : {result.source_file}")
    print(f"File hash   : {result.file_hash[:16]}…")
    print(f"Total pages : {result.total_pages}")
    print(f"Errors      : {len(result.errors)}")
    print()

    # Per-page summary
    for page in result.pages:
        cls = page.classification
        print(
            f"  Page {page.page_number:>3d}  "
            f"[{cls.page_type.value:<8s}]  "
            f"confidence={cls.confidence:.2f}  "
            f"method={page.text_method:<10s}  "
            f"text={len(page.text):>5d} chars  "
            f"tables={len(page.tables)}  "
            f"images={cls.image_count}"
        )

    print()
    print(f"Tables extracted : {len(result.all_tables)}")
    print(f"Text chunks      : {len(result.all_chunks)}")

    # Show first table (if any)
    if result.all_tables:
        t = result.all_tables[0]
        print(f"\n── First table (page {t.page_number}, #{t.table_index}) ──")
        print(f"Headers: {t.headers}")
        for row in t.rows[:3]:
            print(f"  {row}")
        if len(t.rows) > 3:
            print(f"  … ({len(t.rows) - 3} more rows)")

    # Show first chunk (if any)
    if result.all_chunks:
        c = result.all_chunks[0]
        preview = c.text[:200].replace("\n", " ")
        print(f"\n── First text chunk (page {c.page_number}) ──")
        print(f"  {preview}…")

    # Errors
    if result.errors:
        print(f"\n── Errors ──")
        for err in result.errors:
            print(f"  ⚠ {err}")

    print()


if __name__ == "__main__":
    main()
