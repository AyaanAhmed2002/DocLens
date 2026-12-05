"""
Step 5: Validator Metrics — Error Injection Tests

Generates N correct invoices, then injects known errors of various types.
Measures:
  - Detection recall per error type
  - False-positive rate on clean invoices
  - Overall detection accuracy

No LLM calls required — purely deterministic Pydantic + validator logic.
"""

import json
import random
import sys
import os
from datetime import date
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from doclens.extraction.schemas import InvoiceData, InvoiceLineItem
from doclens.extraction.validator import validate_invoice, FlagType


# ─── Invoice Generators ──────────────────────────────────────────

VENDORS = [
    "Acme Corp", "TechParts Inc", "CloudServe LLC",
    "DataFlow Solutions", "NexGen Supplies", "PrecisionTools Co",
    "GlobalTrading Ltd", "SmartBuild Inc", "EcoMaterials Corp",
    "QuantumByte Labs", "SteelBridge Mfg", "FreshOffice Co",
    "BrightStar Logistics", "AlphaWare Systems", "PeakDesign Studio",
]

ITEMS = [
    ("Widget A", 10.00), ("Widget B", 5.00), ("Sensor Module", 25.50),
    ("Cable Assembly", 8.75), ("PCB Board", 15.00), ("Power Supply", 42.00),
    ("LED Panel", 12.50), ("Bracket Kit", 3.25), ("Motor Unit", 67.00),
    ("Control Board", 29.99), ("Fuse Pack", 1.50), ("Connector Set", 4.80),
    ("Heat Sink", 6.00), ("Fan Module", 9.00), ("Battery Cell", 18.00),
]

TAX_RATES = [0.0, 0.05, 0.08, 0.10, 0.18]  # 0%, 5%, 8%, 10%, 18%


def _make_clean_invoice(idx: int, seed: int | None = None) -> InvoiceData:
    """Generate one mathematically-correct invoice."""
    rng = random.Random(seed if seed is not None else idx * 42)

    vendor = rng.choice(VENDORS)
    num_items = rng.randint(1, 5)
    tax_rate = rng.choice(TAX_RATES)

    line_items = []
    for li_idx in range(num_items):
        desc, unit_price = rng.choice(ITEMS)
        qty = rng.randint(1, 10)
        amount = round(qty * unit_price, 2)
        line_items.append(InvoiceLineItem(
            line_number=li_idx + 1,
            description=desc,
            quantity=float(qty),
            unit_price=unit_price,
            amount=amount,
        ))

    subtotal = round(sum(li.amount for li in line_items), 2)
    tax_amount = round(subtotal * tax_rate, 2)
    total = round(subtotal + tax_amount, 2)

    return InvoiceData(
        vendor_name=vendor,
        invoice_number=f"INV-{idx:04d}",
        invoice_date=date(2024, rng.randint(1, 12), rng.randint(1, 28)),
        currency="USD",
        line_items=line_items,
        subtotal=subtotal,
        tax_amount=tax_amount,
        total_amount=total,
    )


# ─── Error Injectors ─────────────────────────────────────────────

def inject_wrong_line_amount(inv: InvoiceData) -> InvoiceData:
    """Make one line item's amount wrong (doesn't match qty × price)."""
    if not inv.line_items:
        return inv
    data = inv.model_copy(deep=True)
    target = random.choice(data.line_items)
    target.amount = round(target.amount + 5.00, 2)  # add $5 error
    return data


def inject_wrong_subtotal(inv: InvoiceData) -> InvoiceData:
    """Make subtotal differ from sum of line amounts."""
    data = inv.model_copy(deep=True)
    if data.subtotal is not None:
        data.subtotal = round(data.subtotal + 10.00, 2)
    return data


def inject_wrong_total(inv: InvoiceData) -> InvoiceData:
    """Make total differ from subtotal + tax."""
    data = inv.model_copy(deep=True)
    data.total_amount = round(data.total_amount + 7.50, 2)
    return data


def inject_missing_vendor(inv: InvoiceData) -> InvoiceData:
    """Clear the vendor name."""
    data = inv.model_copy(deep=True)
    data.vendor_name = ""
    return data


def inject_negative_amount(inv: InvoiceData) -> InvoiceData:
    """Make one line item have a negative amount."""
    if not inv.line_items:
        return inv
    data = inv.model_copy(deep=True)
    target = random.choice(data.line_items)
    target.amount = -abs(target.amount)
    return data


def inject_rounding_only(inv: InvoiceData) -> InvoiceData:
    """Add a tiny rounding difference (< tolerance) to subtotal.
    This should NOT be flagged (within 0.01 tolerance)."""
    data = inv.model_copy(deep=True)
    if data.subtotal is not None:
        data.subtotal = round(data.subtotal + 0.005, 2)  # half-penny
    return data


# ─── Main Test Runner ─────────────────────────────────────────────

ERROR_TYPES = {
    "wrong_line_amount":  (inject_wrong_line_amount,  FlagType.LINE_ITEM_MISMATCH),
    "wrong_subtotal":     (inject_wrong_subtotal,     FlagType.SUM_MISMATCH),
    "wrong_total":        (inject_wrong_total,        FlagType.SUM_MISMATCH),
    "missing_vendor":     (inject_missing_vendor,     FlagType.MISSING_FIELD),
    "negative_amount":    (inject_negative_amount,    FlagType.NEGATIVE_VALUE),
    "rounding_only":      (inject_rounding_only,      None),  # Should NOT be flagged
}


def run_validator_metrics(n_clean: int = 50, n_per_error: int = 30) -> dict:
    """
    Run the full validator test suite.

    Args:
        n_clean: Number of clean invoices to test for false positives.
        n_per_error: Number of error-injected invoices per error type.

    Returns:
        dict with all metrics.
    """
    results = {
        "config": {
            "n_clean_invoices": n_clean,
            "n_per_error_type": n_per_error,
            "tolerance": 0.01,
        },
        "false_positive_test": {},
        "error_detection": {},
        "per_case_details": [],
    }

    # ── 1. False-positive test on clean invoices ──
    fp_count = 0
    fp_details = []
    for i in range(n_clean):
        inv = _make_clean_invoice(i, seed=i)
        flags = validate_invoice(inv)
        if flags:
            fp_count += 1
            fp_details.append({
                "invoice": inv.invoice_number,
                "flags": [f.message for f in flags],
            })

    results["false_positive_test"] = {
        "total_clean": n_clean,
        "false_positives": fp_count,
        "false_positive_rate": round(fp_count / n_clean, 4) if n_clean else 0,
        "details": fp_details,
    }

    # ── 2. Error detection per type ───────────────
    for error_name, (injector, expected_flag_type) in ERROR_TYPES.items():
        detected = 0
        missed = 0
        case_details = []

        for i in range(n_per_error):
            clean_inv = _make_clean_invoice(1000 + i, seed=1000 + i)
            mutated_inv = injector(clean_inv)
            flags = validate_invoice(mutated_inv)

            if error_name == "rounding_only":
                # This is the false-negative test: rounding should NOT be flagged
                if flags:
                    # It was flagged (false positive for rounding tolerance)
                    detected += 1  # "detected" here means wrongly flagged
                    case_details.append({
                        "invoice": mutated_inv.invoice_number,
                        "injected": error_name,
                        "outcome": "false_alarm",
                        "flags": [f.message for f in flags],
                    })
                else:
                    missed += 1  # Correct: not flagged
                    case_details.append({
                        "invoice": mutated_inv.invoice_number,
                        "injected": error_name,
                        "outcome": "correctly_tolerated",
                    })
            else:
                # Check if any flag matches expected type
                matching = [f for f in flags if f.flag_type == expected_flag_type]
                if matching:
                    detected += 1
                    case_details.append({
                        "invoice": mutated_inv.invoice_number,
                        "injected": error_name,
                        "outcome": "detected",
                        "flag_type": matching[0].flag_type.value,
                        "message": matching[0].message,
                    })
                else:
                    missed += 1
                    case_details.append({
                        "invoice": mutated_inv.invoice_number,
                        "injected": error_name,
                        "outcome": "missed",
                        "all_flags": [f.message for f in flags] if flags else [],
                    })

        if error_name == "rounding_only":
            results["error_detection"][error_name] = {
                "description": "Rounding differences within tolerance should NOT be flagged",
                "total_tested": n_per_error,
                "correctly_tolerated": missed,
                "false_alarms": detected,
                "tolerance_accuracy": round(missed / n_per_error, 4) if n_per_error else 0,
            }
        else:
            recall = round(detected / n_per_error, 4) if n_per_error else 0
            results["error_detection"][error_name] = {
                "total_tested": n_per_error,
                "detected": detected,
                "missed": missed,
                "recall": recall,
                "raw": f"{detected}/{n_per_error}",
            }

        results["per_case_details"].extend(case_details)

    # ── 3. Summary ────────────────────────────────
    all_error_types = [k for k in ERROR_TYPES if k != "rounding_only"]
    total_detected = sum(results["error_detection"][k]["detected"] for k in all_error_types)
    total_tested = sum(results["error_detection"][k]["total_tested"] for k in all_error_types)
    overall_recall = round(total_detected / total_tested, 4) if total_tested else 0

    results["summary"] = {
        "overall_error_detection_recall": overall_recall,
        "overall_raw": f"{total_detected}/{total_tested}",
        "false_positive_rate_on_clean": results["false_positive_test"]["false_positive_rate"],
        "rounding_tolerance_accuracy": results["error_detection"]["rounding_only"]["tolerance_accuracy"],
    }

    return results


if __name__ == "__main__":
    print("=" * 70)
    print("STEP 5: VALIDATOR METRICS — ERROR INJECTION TEST")
    print("=" * 70)

    results = run_validator_metrics(n_clean=50, n_per_error=30)

    # Print summary
    print(f"\n{'─' * 50}")
    print("FALSE-POSITIVE TEST (clean invoices)")
    fp = results["false_positive_test"]
    print(f"  Clean invoices tested: {fp['total_clean']}")
    print(f"  False positives:       {fp['false_positives']}")
    print(f"  False-positive rate:   {fp['false_positive_rate']:.2%}")
    if fp["details"]:
        for d in fp["details"]:
            print(f"    ⚠ {d['invoice']}: {d['flags']}")

    print(f"\n{'─' * 50}")
    print("ERROR DETECTION PER TYPE")
    for etype, data in results["error_detection"].items():
        if etype == "rounding_only":
            print(f"\n  {etype}:")
            print(f"    Description:          {data['description']}")
            print(f"    Tested:               {data['total_tested']}")
            print(f"    Correctly tolerated:  {data['correctly_tolerated']}")
            print(f"    False alarms:         {data['false_alarms']}")
            print(f"    Tolerance accuracy:   {data['tolerance_accuracy']:.2%}")
        else:
            print(f"\n  {etype}:")
            print(f"    Tested:   {data['total_tested']}")
            print(f"    Detected: {data['detected']}")
            print(f"    Missed:   {data['missed']}")
            print(f"    Recall:   {data['recall']:.2%}  ({data['raw']})")

    print(f"\n{'─' * 50}")
    print("OVERALL SUMMARY")
    s = results["summary"]
    print(f"  Overall error detection recall: {s['overall_error_detection_recall']:.2%}  ({s['overall_raw']})")
    print(f"  False-positive rate on clean:   {s['false_positive_rate_on_clean']:.2%}")
    print(f"  Rounding tolerance accuracy:    {s['rounding_tolerance_accuracy']:.2%}")

    # Save full results
    output_path = Path(__file__).resolve().parents[1] / "raw_outputs" / "step5_validator_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n✓ Full results saved to {output_path}")
