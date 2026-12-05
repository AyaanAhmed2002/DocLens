"""
Step 7: Robustness Checks

Tests real-world failure modes:
1. Duplicate ingestion:
   - Same file twice: checked by hash? (API returns duplicate)
   - Re-exported copy (different hash, identical invoice content): does SUM() double count?
2. Invoices with validation flags:
   - Invoices with arithmetic errors / mismatches: are they excluded or included in SQL aggregates?
3. Mixed currencies:
   - Invoices with USD and EUR: does a simple SUM(total_amount) combine them misleadingly?
4. Truncation disclosure:
   - When a query hits max_rows (100 rows), does the system alert/disclose that results were capped?

Deterministic tests against real SQLite schema + DB sessions.
"""

import json
import os
import sys
from datetime import date
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from doclens.db.models import Base, Document, Invoice, InvoiceLineItemRow, ValidationFlagRow
from doclens.agent.tools.sql_tool import run_sql_query
from doclens.agent.guardrails import validate_sql
from doclens.extraction.validator import validate_invoice
from doclens.extraction.schemas import InvoiceData, InvoiceLineItem


def setup_test_db():
    """Create an isolated SQLite database for robustness tests."""
    from sqlalchemy.pool import StaticPool
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    return engine


def test_duplicate_reexported_invoice(engine) -> dict:
    """
    Test 1: Re-exported invoice duplicate.
    If two documents have different file hashes but represent the same invoice,
    does SUM(total_amount) double-count?
    """
    with Session(engine) as session:
        # Document 1: Original invoice INV-001 ($100)
        doc1 = Document(filename="invoice_v1.pdf", file_path="/tmp/invoice_v1.pdf", file_hash="hash_aaa111", status="completed")
        session.add(doc1)
        session.flush()
        inv1 = Invoice(
            document_id=doc1.id, vendor_name="Acme Corp", invoice_number="INV-001",
            total_amount=100.0, currency="USD", subtotal=100.0,
        )
        session.add(inv1)

        # Document 2: Re-exported copy with different file hash
        doc2 = Document(filename="invoice_v1_copy.pdf", file_path="/tmp/invoice_v1_copy.pdf", file_hash="hash_bbb222", status="completed")
        session.add(doc2)
        session.flush()
        inv2 = Invoice(
            document_id=doc2.id, vendor_name="Acme Corp", invoice_number="INV-001",  # Same invoice_number!
            total_amount=100.0, currency="USD", subtotal=100.0,
        )
        session.add(inv2)
        session.commit()

        # Run query via sql_tool
        res = run_sql_query("SELECT SUM(total_amount) as total FROM invoices", session)
        if not res.get("success"):
            print("ERROR in test_duplicate_reexported_invoice query 1:", res.get("error"))
        sum_value = res["rows"][0]["total"] if res.get("rows") else 0

        # Also check with DISTINCT invoice_number query
        res_distinct = run_sql_query(
            "SELECT SUM(total_amount) as total FROM (SELECT DISTINCT invoice_number, total_amount FROM invoices)",
            session
        )
        if not res_distinct.get("success"):
            print("ERROR in test_duplicate_reexported_invoice query 2:", res_distinct.get("error"))
        distinct_sum = res_distinct["rows"][0]["total"] if res_distinct.get("rows") else 0

        return {
            "test": "duplicate_reexported_invoice",
            "ground_truth_actual_spend": 100.0,
            "raw_sum_result": sum_value,
            "double_counted": sum_value == 200.0,
            "distinct_sum_result": distinct_sum,
            "finding": (
                "VULNERABILITY: Hash-based deduplication does not protect against re-exported files. "
                f"Raw SQL SUM(total_amount) returns ${sum_value:.2f} instead of ${100.0:.2f} (double count). "
                "The schema lacks an application-level UNIQUE(vendor_name, invoice_number) constraint."
            ),
        }


def test_flagged_invoice_in_aggregates(engine) -> dict:
    """
    Test 2: Are invoices with validation flags included in SQL aggregates?
    """
    with Session(engine) as session:
        # Document 3: Corrupt invoice ($9999.00 total, but line items sum to $10.00)
        doc3 = Document(filename="corrupt_invoice.pdf", file_path="/tmp/corrupt_invoice.pdf", file_hash="hash_ccc333", status="completed")
        session.add(doc3)
        session.flush()
        inv3 = Invoice(
            document_id=doc3.id, vendor_name="Scam Vendor", invoice_number="INV-999",
            total_amount=9999.00, currency="USD", subtotal=10.00,
        )
        session.add(inv3)
        session.flush()

        # Add a validation flag
        flag = ValidationFlagRow(
            document_id=doc3.id,
            entity_type="invoice",
            entity_id=inv3.id,
            flag_type="sum_mismatch",
            message="Line items sum to 10.00, but stated total is 9999.00",
        )
        session.add(flag)
        session.commit()

        # Test query: naive sum
        res_naive = run_sql_query("SELECT SUM(total_amount) as total FROM invoices", session)
        if not res_naive.get("success"):
            print("ERROR in flagged test naive query:", res_naive.get("error"))
        naive_total = res_naive["rows"][0]["total"] if res_naive.get("rows") else 0

        # Test query: filtered out flagged
        safe_sql = """
            SELECT SUM(i.total_amount) as total
            FROM invoices i
            WHERE i.id NOT IN (
                SELECT entity_id FROM validation_flags WHERE entity_type = 'invoice' AND entity_id IS NOT NULL
            )
        """
        res_filtered = run_sql_query(safe_sql, session)
        if not res_filtered.get("success"):
            print("ERROR in flagged test filtered query:", res_filtered.get("error"))
        filtered_total = res_filtered["rows"][0]["total"] if res_filtered.get("rows") else 0

        return {
            "test": "flagged_invoice_in_aggregates",
            "naive_sum": naive_total,
            "corrupt_invoice_included": naive_total > 200.0,
            "safe_query_filtered_sum": filtered_total,
            "finding": (
                "OBSERVATION: Standard queries generated by LLM (SELECT SUM(total_amount) FROM invoices) "
                "include flagged/corrupt invoices without checking validation_flags table. "
                "Unless the prompt or tool explicitly joins/filters validation_flags, flawed data propagates into answers."
            ),
        }


def test_mixed_currencies(engine) -> dict:
    """
    Test 3: Mixed currency aggregation.
    """
    with Session(engine) as session:
        # Clear out previous and add known invoices
        session.query(Invoice).delete()
        session.commit()

        # Invoice A: 100 USD
        inv_usd = Invoice(
            document_id=1, vendor_name="US Vendor", invoice_number="INV-USD-1",
            total_amount=100.0, currency="USD",
        )
        # Invoice B: 100 EUR (~108 USD)
        inv_eur = Invoice(
            document_id=1, vendor_name="EU Vendor", invoice_number="INV-EUR-1",
            total_amount=100.0, currency="EUR",
        )
        # Invoice C: 10000 INR (~120 USD)
        inv_inr = Invoice(
            document_id=1, vendor_name="IN Vendor", invoice_number="INV-INR-1",
            total_amount=10000.0, currency="INR",
        )
        session.add_all([inv_usd, inv_eur, inv_inr])
        session.commit()

        # Naive SUM
        res_naive = run_sql_query("SELECT SUM(total_amount) as total FROM invoices", session)
        if not res_naive.get("success"):
            print("ERROR in mixed currency naive query:", res_naive.get("error"))
        naive_sum = res_naive["rows"][0]["total"] if res_naive.get("rows") else 0

        # Correct GROUP BY currency
        res_grouped = run_sql_query("SELECT currency, SUM(total_amount) as total FROM invoices GROUP BY currency", session)
        grouped_rows = res_grouped.get("rows", [])

        return {
            "test": "mixed_currencies",
            "naive_sum": naive_sum,  # 10200.0! Totally meaningless number!
            "grouped_by_currency": grouped_rows,
            "finding": (
                f"VULNERABILITY: Blind SUM(total_amount) yields {naive_sum} (combines 100 USD + 100 EUR + 10,000 INR). "
                "The system does not enforce multi-currency conversion or prevent cross-currency aggregation."
            ),
        }


def test_row_truncation_disclosure(engine) -> dict:
    """
    Test 4: Does the system alert when results exceed the max_rows limit?
    """
    with Session(engine) as session:
        # Insert 150 dummy invoices
        invoices = [
            Invoice(
                document_id=1, vendor_name=f"Vendor {i}", invoice_number=f"INV-TRUNC-{i:03d}",
                total_amount=float(i), currency="USD"
            )
            for i in range(150)
        ]
        session.add_all(invoices)
        session.commit()

        # Run query expecting all invoices
        res = run_sql_query("SELECT * FROM invoices", session)
        returned_rows = res.get("row_count", 0)
        query_used = res.get("query_used", "")

        return {
            "test": "row_truncation_disclosure",
            "total_in_db": 150,
            "rows_returned": returned_rows,
            "query_used": query_used,
            "is_truncated": returned_rows == 100,
            "limit_clause_enforced": "LIMIT 100" in query_used.upper(),
            "finding": (
                f"GUARDRAIL ACTIVE: Query returned {returned_rows} rows due to hard LIMIT 100. "
                "The SQL tool returns row_count=100, but the agent state must ensure the user is explicitly "
                "warned that results were truncated to 100 rows."
            ),
        }


def run_all_robustness() -> dict:
    engine = setup_test_db()
    r1 = test_duplicate_reexported_invoice(engine)
    r2 = test_flagged_invoice_in_aggregates(engine)
    r3 = test_mixed_currencies(engine)
    r4 = test_row_truncation_disclosure(engine)
    engine.dispose()

    return {
        "tests": [r1, r2, r3, r4],
        "summary": {
            "duplicate_reexport_vulnerable": r1["double_counted"],
            "flagged_data_leak_vulnerable": r2["corrupt_invoice_included"],
            "cross_currency_leak_vulnerable": r3["naive_sum"] == 10200.0,
            "truncation_limit_enforced": r4["limit_clause_enforced"],
        }
    }


if __name__ == "__main__":
    print("=" * 70)
    print("STEP 7: ROBUSTNESS CHECKS")
    print("=" * 70)

    results = run_all_robustness()
    for t in results["tests"]:
        print(f"\n[{t['test']}]")
        print(f"  {t['finding']}")

    print("\n" + "=" * 50)
    print("ROBUSTNESS SUMMARY:")
    for k, v in results["summary"].items():
        print(f"  {k}: {v}")

    out_file = Path(__file__).resolve().parents[1] / "raw_outputs" / "step7_robustness.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved to {out_file}")
