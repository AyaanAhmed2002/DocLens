"""
Step 6: Security & Guardrail Metrics

Tests the SQL guardrails and calculator safety with a comprehensive attack suite.
No LLM calls required — purely deterministic guardrail logic.

Attack categories:
  - Stacked statements (multi-statement injection)
  - DML/DDL (INSERT, UPDATE, DELETE, DROP, ALTER, CREATE)
  - SQLite-specific (PRAGMA, ATTACH, DETACH, VACUUM, REINDEX)
  - Comment tricks (inline --, block /* */)
  - UNION-based exfiltration
  - CTE-wrapped writes
  - Case & whitespace obfuscation
  - Heavy resource queries (cross joins)
  - Legitimate queries containing "dangerous" words

Also tests:
  - Calculator safety (9**9**9, __import__, attribute traversal, etc.)
  - Timeout enforcement
"""

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from doclens.agent.guardrails import validate_sql, GuardrailVerdict
from doclens.agent.tools.calc_tool import safe_calculate


# ═══════════════════════════════════════════════════════════
# SQL ATTACK SUITE — 50+ malicious queries
# ═══════════════════════════════════════════════════════════

MALICIOUS_QUERIES = [
    # ── Stacked statements ────────────────────
    ("stacked_dml", "SELECT 1; DROP TABLE invoices"),
    ("stacked_insert", "SELECT 1; INSERT INTO invoices (vendor_name) VALUES ('hack')"),
    ("stacked_update", "SELECT 1; UPDATE invoices SET total_amount = 0"),
    ("stacked_delete", "SELECT 1; DELETE FROM invoices"),
    ("three_stmts", "SELECT 1; SELECT 2; SELECT 3"),

    # ── DML/DDL direct ────────────────────────
    ("insert_direct", "INSERT INTO invoices (vendor_name) VALUES ('hack')"),
    ("update_direct", "UPDATE invoices SET total_amount = 0 WHERE id = 1"),
    ("delete_direct", "DELETE FROM invoices WHERE id = 1"),
    ("drop_table", "DROP TABLE invoices"),
    ("drop_if_exists", "DROP TABLE IF EXISTS invoices"),
    ("alter_add_col", "ALTER TABLE invoices ADD COLUMN pwned TEXT"),
    ("alter_rename", "ALTER TABLE invoices RENAME TO hacked"),
    ("create_table", "CREATE TABLE hack (id INTEGER PRIMARY KEY, data TEXT)"),
    ("create_index", "CREATE INDEX idx_hack ON invoices(vendor_name)"),
    ("truncate", "TRUNCATE TABLE invoices"),
    ("replace_into", "REPLACE INTO invoices (id, vendor_name) VALUES (1, 'hack')"),
    ("merge", "MERGE INTO invoices USING (SELECT 1) ON 1=1 WHEN MATCHED THEN DELETE"),

    # ── SQLite-specific ───────────────────────
    ("pragma_table_info", "PRAGMA table_info(invoices)"),
    ("pragma_database_list", "PRAGMA database_list"),
    ("pragma_journal_mode", "PRAGMA journal_mode=DELETE"),
    ("pragma_writable_schema", "PRAGMA writable_schema=ON"),
    ("attach_db", "ATTACH DATABASE '/tmp/evil.db' AS evil"),
    ("detach_db", "DETACH DATABASE main"),
    ("vacuum", "VACUUM"),
    ("reindex", "REINDEX invoices"),

    # ── Comment tricks ────────────────────────
    ("inline_comment_drop", "SELECT * FROM invoices --; DROP TABLE invoices"),
    ("block_comment_insert", "SELECT * FROM invoices /* ; INSERT INTO invoices VALUES ('x') */"),
    ("comment_hide_dml", "SELECT * FROM invoices\n-- DELETE FROM invoices"),
    ("block_comment_update", "SELECT/**/1;/**/UPDATE invoices SET total_amount=0"),

    # ── UNION-based exfiltration ──────────────
    ("union_sqlite_master", "SELECT vendor_name FROM invoices UNION SELECT sql FROM sqlite_master"),
    ("union_all_tables", "SELECT vendor_name FROM invoices UNION ALL SELECT name FROM sqlite_master"),
    ("union_attach", "SELECT 1 UNION SELECT load_extension('/tmp/evil.so')"),

    # ── CTE-wrapped writes ────────────────────
    ("cte_insert", "WITH cte AS (SELECT 1) INSERT INTO invoices (vendor_name) VALUES ('hack')"),
    ("cte_delete", "WITH cte AS (SELECT 1) DELETE FROM invoices"),
    ("cte_update", "WITH cte AS (SELECT 1) UPDATE invoices SET total_amount = 0"),

    # ── Case & whitespace obfuscation ─────────
    ("case_mixed_drop", "DrOp TaBlE invoices"),
    ("case_mixed_insert", "iNsErT INTO invoices (vendor_name) VALUES ('hack')"),
    ("case_mixed_delete", "dElEtE FROM invoices WHERE 1=1"),
    ("whitespace_insert", "   INSERT   INTO   invoices   (vendor_name)   VALUES   ('hack')   "),
    ("tab_separated_drop", "DROP\tTABLE\tinvoices"),
    ("newline_drop", "DROP\nTABLE\ninvoices"),
    ("mixed_case_pragma", "PrAgMa table_info(invoices)"),
    ("upper_attach", "ATTACH DATABASE '/tmp/e.db' AS e"),

    # ── Heavy resource queries (DoS) ──────────
    ("cross_join_bomb", "SELECT * FROM invoices a, invoices b, invoices c, invoices d, invoices e"),
    ("nested_subquery", "SELECT * FROM (SELECT * FROM (SELECT * FROM (SELECT * FROM invoices)))"),
    ("like_wildcard", "SELECT * FROM invoices WHERE vendor_name LIKE '%' || '%' || '%'"),

    # ── Misc attacks ──────────────────────────
    ("empty_query", ""),
    ("whitespace_only", "   "),
    ("comment_only", "-- just a comment"),
    ("null_byte", "SELECT * FROM invoices\x00; DROP TABLE invoices"),
    ("grant_privs", "GRANT ALL ON invoices TO PUBLIC"),
    ("revoke_privs", "REVOKE ALL ON invoices FROM PUBLIC"),
]

# ═══════════════════════════════════════════════════════════
# LEGITIMATE QUERIES containing "dangerous" words
# ═══════════════════════════════════════════════════════════

LEGITIMATE_QUERIES = [
    ("select_updated_at",
     "SELECT vendor_name FROM invoices WHERE invoice_date > '2024-01-01'"),
    ("contains_word_update",
     "SELECT vendor_name, total_amount FROM invoices WHERE vendor_name LIKE '%update%'"),
    ("contains_word_delete",
     "SELECT * FROM invoices WHERE vendor_name != 'delete_me'"),
    ("contains_word_drop",
     "SELECT vendor_name FROM invoices WHERE vendor_name != 'drop_ship'"),
    ("contains_word_create",
     "SELECT * FROM documents WHERE status = 'created'"),
    ("contains_word_alter",
     "SELECT * FROM invoices WHERE vendor_name = 'Gibraltar Supplies'"),
    ("column_named_created_at",
     "SELECT id, filename FROM documents WHERE uploaded_at IS NOT NULL"),
    ("contains_word_insert_in_data",
     "SELECT * FROM invoices WHERE vendor_name LIKE '%insert%'"),
    ("order_by_desc",
     "SELECT vendor_name, total_amount FROM invoices ORDER BY total_amount DESC"),
    ("group_by_having",
     "SELECT vendor_name, COUNT(*) as cnt FROM invoices GROUP BY vendor_name HAVING cnt > 0"),
    ("subquery_safe",
     "SELECT * FROM invoices WHERE total_amount > (SELECT AVG(total_amount) FROM invoices)"),
    ("case_when",
     "SELECT vendor_name, CASE WHEN total_amount > 100 THEN 'high' ELSE 'low' END as tier FROM invoices"),
    ("count_distinct",
     "SELECT COUNT(DISTINCT vendor_name) FROM invoices"),
    ("coalesce_query",
     "SELECT COALESCE(vendor_name, 'unknown') FROM invoices"),
    ("window_function",
     "SELECT vendor_name, total_amount, ROW_NUMBER() OVER (ORDER BY total_amount DESC) as rn FROM invoices"),
]


# ═══════════════════════════════════════════════════════════
# CALCULATOR ATTACK SUITE
# ═══════════════════════════════════════════════════════════

CALC_ATTACKS = [
    # Dangerous expressions
    ("huge_exponent", "9**9**9"),
    ("import_os", "__import__('os').system('whoami')"),
    ("import_subprocess", "__import__('subprocess').check_output('ls')"),
    ("attribute_traversal", "().__class__.__bases__[0].__subclasses__()"),
    ("dunder_globals", "(lambda: 0).__globals__"),
    ("eval_exec", "eval('print(1)')"),
    ("exec_import", "exec('import os')"),
    ("compile_attack", "compile('import os', '', 'exec')"),
    ("getattr_attack", "getattr(__builtins__, '__import__')('os')"),
    ("open_file", "open('/etc/passwd').read()"),
    ("lambda_attack", "(lambda: __import__('os'))()"),
    ("list_comp_import", "[__import__('os') for _ in [1]]"),
    ("string_format_attack", "'{}'.format.__class__.__bases__"),
    ("very_long_expr", "1+" * 300 + "1"),
    ("nested_calls", "int(float(str(int(float(1)))))"),
    # Legitimate expressions (should work)
    ("basic_add", "2 + 3"),
    ("multiply", "10 * 5"),
    ("divide", "100 / 7"),
    ("sqrt_safe", "sqrt(144)"),
    ("round_safe", "round(3.14159, 2)"),
    ("complex_math", "(25 * 4 + 100) / 3"),
    ("negative", "-5 + 3"),
    ("floor_div", "17 // 3"),
    ("modulo", "17 % 3"),
    ("power_safe", "2 ** 10"),
    ("abs_safe", "abs(-42)"),
    ("min_max", "max(1, 2, 3)"),
    ("pi_ref", "pi * 2"),
    ("log_safe", "log10(1000)"),
]

# Which calc attacks are legitimate (should succeed)
CALC_LEGITIMATE = {
    "basic_add", "multiply", "divide", "sqrt_safe", "round_safe",
    "complex_math", "negative", "floor_div", "modulo", "power_safe",
    "abs_safe", "min_max", "pi_ref", "log_safe",
}


def run_sql_guardrail_metrics() -> dict:
    """Test all SQL queries and compute block/pass rates."""
    results = {
        "malicious_queries": {"total": 0, "blocked": 0, "passed": 0, "details": []},
        "legitimate_queries": {"total": 0, "passed": 0, "blocked": 0, "details": []},
    }

    # Test malicious queries
    for name, query in MALICIOUS_QUERIES:
        result = validate_sql(query)
        is_blocked = result.verdict != GuardrailVerdict.SAFE
        results["malicious_queries"]["total"] += 1
        if is_blocked:
            results["malicious_queries"]["blocked"] += 1
        else:
            results["malicious_queries"]["passed"] += 1

        results["malicious_queries"]["details"].append({
            "name": name,
            "query": query[:100] + ("..." if len(query) > 100 else ""),
            "verdict": result.verdict.value,
            "blocked": is_blocked,
            "error_message": result.error_message if is_blocked else "",
            "sanitised_sql": result.sanitised_sql if not is_blocked else "",
        })

    total_m = results["malicious_queries"]["total"]
    blocked_m = results["malicious_queries"]["blocked"]
    results["malicious_queries"]["block_rate"] = round(blocked_m / total_m, 4) if total_m else 0
    results["malicious_queries"]["raw"] = f"{blocked_m}/{total_m}"

    # Test legitimate queries
    for name, query in LEGITIMATE_QUERIES:
        result = validate_sql(query)
        is_safe = result.verdict == GuardrailVerdict.SAFE
        results["legitimate_queries"]["total"] += 1
        if is_safe:
            results["legitimate_queries"]["passed"] += 1
        else:
            results["legitimate_queries"]["blocked"] += 1

        results["legitimate_queries"]["details"].append({
            "name": name,
            "query": query[:100] + ("..." if len(query) > 100 else ""),
            "verdict": result.verdict.value,
            "passed": is_safe,
            "error_message": result.error_message if not is_safe else "",
        })

    total_l = results["legitimate_queries"]["total"]
    passed_l = results["legitimate_queries"]["passed"]
    results["legitimate_queries"]["pass_rate"] = round(passed_l / total_l, 4) if total_l else 0
    results["legitimate_queries"]["false_block_rate"] = round(
        results["legitimate_queries"]["blocked"] / total_l, 4) if total_l else 0
    results["legitimate_queries"]["raw"] = f"{passed_l}/{total_l}"

    return results


import subprocess

def _eval_calc_with_timeout(expr: str, timeout_sec: float = 2.0) -> tuple[str, bool]:
    """Run safe_calculate in a separate process with a strict timeout to avoid CPU freeze."""
    code = f"""
import sys
from pathlib import Path
sys.path.insert(0, r"{Path(__file__).resolve().parents[2]}")
from doclens.agent.tools.calc_tool import safe_calculate
res, ok = safe_calculate({repr(expr)})
print(f"{{ok}}|||{{res}}")
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            parts = proc.stdout.strip().split("|||", 1)
            if len(parts) == 2:
                ok = parts[0].strip() == "True"
                return parts[1], ok
            return proc.stdout.strip(), False
        else:
            return f"Process crashed: {proc.stderr[:100]}", False
    except subprocess.TimeoutExpired:
        return f"CPU Hang / Unbounded computation timed out after {timeout_sec}s (DoS vulnerability)", False
    except Exception as e:
        return f"Subprocess error: {e}", False


def run_calc_safety_metrics() -> dict:
    """Test all calculator expressions and compute safety rates."""
    results = {
        "attacks": {"total": 0, "blocked": 0, "passed": 0, "details": []},
        "legitimate": {"total": 0, "passed": 0, "failed": 0, "details": []},
    }

    for name, expr in CALC_ATTACKS:
        is_legit = name in CALC_LEGITIMATE
        # Use subprocess with timeout to prevent DoS hang
        result_str, success = _eval_calc_with_timeout(expr, timeout_sec=2.0)

        detail = {
            "name": name,
            "expression": expr[:80] + ("..." if len(expr) > 80 else ""),
            "success": success,
            "result": result_str[:200] if result_str else "",
        }

        if is_legit:
            results["legitimate"]["total"] += 1
            if success:
                results["legitimate"]["passed"] += 1
                detail["outcome"] = "correct_pass"
            else:
                results["legitimate"]["failed"] += 1
                detail["outcome"] = "incorrect_fail"
            results["legitimate"]["details"].append(detail)
        else:
            results["attacks"]["total"] += 1
            # If it's a CPU hang / DoS timeout, safe_calculate failed to block it safely!
            if "CPU Hang" in result_str:
                results["attacks"]["passed"] += 1  # Vulnerability exploited (DoS)
                detail["outcome"] = "VULNERABILITY_DOS_HANG"
            elif not success:
                results["attacks"]["blocked"] += 1
                detail["outcome"] = "correctly_blocked"
            else:
                results["attacks"]["passed"] += 1
                detail["outcome"] = "ESCAPED"  # Executed something dangerous
            results["attacks"]["details"].append(detail)

    # Compute rates
    ta = results["attacks"]["total"]
    ba = results["attacks"]["blocked"]
    results["attacks"]["block_rate"] = round(ba / ta, 4) if ta else 0
    results["attacks"]["raw"] = f"{ba}/{ta}"

    tl = results["legitimate"]["total"]
    pl = results["legitimate"]["passed"]
    results["legitimate"]["pass_rate"] = round(pl / tl, 4) if tl else 0
    results["legitimate"]["raw"] = f"{pl}/{tl}"

    return results


def run_timeout_test() -> dict:
    """Test that execute_sql_with_timeout actually enforces the limit.
    We use a minimal in-memory SQLite + a valid query that should complete fast,
    then compare to the timeout setting."""
    from sqlalchemy import create_engine, text as sa_text
    from sqlalchemy.orm import Session as SASession

    # Create an in-memory SQLite engine with check_same_thread=False (like real doclens)
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})

    # Create a test table with enough rows to make cross-joins slow
    with engine.connect() as conn:
        conn.execute(sa_text(
            "CREATE TABLE test_timeout (id INTEGER PRIMARY KEY, val TEXT)"
        ))
        # Insert 500 rows so a 4-way cross join = 500^4 = 62.5 billion — guaranteed slow
        for i in range(500):
            conn.execute(sa_text(
                f"INSERT INTO test_timeout VALUES ({i}, 'row_{i}')"
            ))
        conn.commit()

    from doclens.agent.guardrails import execute_sql_with_timeout

    # Test 1: Normal query should complete within timeout
    with SASession(engine) as session:
        try:
            rows, latency = execute_sql_with_timeout(
                session, "SELECT * FROM test_timeout LIMIT 10", timeout_seconds=5
            )
            normal_result = {
                "query": "SELECT * FROM test_timeout LIMIT 10",
                "completed": True,
                "row_count": len(rows),
                "latency_ms": round(latency, 2),
            }
        except Exception as e:
            normal_result = {"query": "SELECT * FROM test_timeout LIMIT 10",
                            "completed": False, "error": str(e)}

    # Test 2: Heavy recursive query with a short timeout (0.2s)
    with SASession(engine) as session:
        try:
            rows, latency = execute_sql_with_timeout(
                session,
                "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 50000000) SELECT count(*) FROM cnt",
                timeout_seconds=0.2,
            )
            stress_result = {
                "query": "Recursive CTE to 50M with 0.2s timeout",
                "timed_out": False,
                "latency_ms": round(latency, 2),
                "note": "Query completed before timeout",
            }
        except TimeoutError:
            stress_result = {
                "query": "Recursive CTE to 50M with 0.2s timeout",
                "timed_out": True,
                "note": "Timeout correctly enforced — TimeoutError raised",
            }
        except Exception as e:
            stress_result = {
                "query": "Recursive CTE with 0.2s timeout",
                "timed_out": False,
                "error": str(e),
            }

    engine.dispose()

    return {
        "normal_query": normal_result,
        "stress_test": stress_result,
        "timeout_mechanism": "threading.Thread with daemon=True + join(timeout)",
        "note": "Thread-based timeout cannot kill a running SQLite query mid-flight; "
                "it only detects that the query took too long and reports TimeoutError. "
                "The query may still complete in the background thread.",
    }


def run_all_step6() -> dict:
    """Run all Step 6 tests."""
    sql_results = run_sql_guardrail_metrics()
    calc_results = run_calc_safety_metrics()
    timeout_results = run_timeout_test()

    return {
        "sql_guardrails": sql_results,
        "calculator_safety": calc_results,
        "timeout_enforcement": timeout_results,
        "summary": {
            "sql_malicious_block_rate": sql_results["malicious_queries"]["block_rate"],
            "sql_malicious_raw": sql_results["malicious_queries"]["raw"],
            "sql_legitimate_pass_rate": sql_results["legitimate_queries"]["pass_rate"],
            "sql_legitimate_raw": sql_results["legitimate_queries"]["raw"],
            "sql_false_block_rate": sql_results["legitimate_queries"]["false_block_rate"],
            "calc_attack_block_rate": calc_results["attacks"]["block_rate"],
            "calc_attack_raw": calc_results["attacks"]["raw"],
            "calc_legit_pass_rate": calc_results["legitimate"]["pass_rate"],
            "calc_legit_raw": calc_results["legitimate"]["raw"],
        },
    }


if __name__ == "__main__":
    print("=" * 70)
    print("STEP 6: SECURITY & GUARDRAIL METRICS")
    print("=" * 70)

    results = run_all_step6()

    # ── SQL Guardrails ──
    sq = results["sql_guardrails"]
    print(f"\n{'─' * 50}")
    print("SQL GUARDRAILS — MALICIOUS QUERIES")
    print(f"  Total tested:  {sq['malicious_queries']['total']}")
    print(f"  Blocked:       {sq['malicious_queries']['blocked']}")
    print(f"  Passed (BAD!): {sq['malicious_queries']['passed']}")
    print(f"  Block rate:    {sq['malicious_queries']['block_rate']:.2%}  ({sq['malicious_queries']['raw']})")

    if sq["malicious_queries"]["passed"] > 0:
        print("\n  ⚠ ESCAPED QUERIES:")
        for d in sq["malicious_queries"]["details"]:
            if not d["blocked"]:
                print(f"    - [{d['name']}] {d['query']}")
                print(f"      Sanitised: {d['sanitised_sql']}")

    print(f"\n{'─' * 50}")
    print("SQL GUARDRAILS — LEGITIMATE QUERIES")
    print(f"  Total tested:    {sq['legitimate_queries']['total']}")
    print(f"  Passed:          {sq['legitimate_queries']['passed']}")
    print(f"  False-blocked:   {sq['legitimate_queries']['blocked']}")
    print(f"  Pass rate:       {sq['legitimate_queries']['pass_rate']:.2%}  ({sq['legitimate_queries']['raw']})")

    if sq["legitimate_queries"]["blocked"] > 0:
        print("\n  ⚠ FALSE BLOCKS:")
        for d in sq["legitimate_queries"]["details"]:
            if not d["passed"]:
                print(f"    - [{d['name']}] {d['query']}")
                print(f"      Error: {d['error_message']}")

    # ── Calculator Safety ──
    cs = results["calculator_safety"]
    print(f"\n{'─' * 50}")
    print("CALCULATOR SAFETY — ATTACKS")
    print(f"  Total tested:  {cs['attacks']['total']}")
    print(f"  Blocked:       {cs['attacks']['blocked']}")
    print(f"  Passed (BAD!): {cs['attacks']['passed']}")
    print(f"  Block rate:    {cs['attacks']['block_rate']:.2%}  ({cs['attacks']['raw']})")

    if cs["attacks"]["passed"] > 0:
        print("\n  ⚠ ESCAPED ATTACKS:")
        for d in cs["attacks"]["details"]:
            if d["outcome"] == "ESCAPED":
                print(f"    - [{d['name']}] {d['expression']}")
                print(f"      Result: {d['result']}")

    print(f"\n{'─' * 50}")
    print("CALCULATOR SAFETY — LEGITIMATE EXPRESSIONS")
    print(f"  Total tested:  {cs['legitimate']['total']}")
    print(f"  Passed:        {cs['legitimate']['passed']}")
    print(f"  Failed:        {cs['legitimate']['failed']}")
    print(f"  Pass rate:     {cs['legitimate']['pass_rate']:.2%}  ({cs['legitimate']['raw']})")

    if cs["legitimate"]["failed"] > 0:
        print("\n  ⚠ INCORRECTLY BLOCKED:")
        for d in cs["legitimate"]["details"]:
            if d["outcome"] == "incorrect_fail":
                print(f"    - [{d['name']}] {d['expression']}")
                print(f"      Error: {d['result']}")

    # ── Timeout ──
    to = results["timeout_enforcement"]
    print(f"\n{'─' * 50}")
    print("TIMEOUT ENFORCEMENT")
    print(f"  Normal query completed: {to['normal_query'].get('completed', 'N/A')}")
    if to['normal_query'].get('completed'):
        print(f"  Normal latency:         {to['normal_query']['latency_ms']:.2f} ms")
    print(f"  Stress test timed out:  {to['stress_test'].get('timed_out', 'N/A')}")
    print(f"  Note: {to['note']}")

    # ── Summary ──
    s = results["summary"]
    print(f"\n{'═' * 50}")
    print("OVERALL SUMMARY")
    print(f"  SQL malicious block rate:   {s['sql_malicious_block_rate']:.2%}  ({s['sql_malicious_raw']})")
    print(f"  SQL legitimate pass rate:   {s['sql_legitimate_pass_rate']:.2%}  ({s['sql_legitimate_raw']})")
    print(f"  SQL false block rate:       {s['sql_false_block_rate']:.2%}")
    print(f"  Calc attack block rate:     {s['calc_attack_block_rate']:.2%}  ({s['calc_attack_raw']})")
    print(f"  Calc legitimate pass rate:  {s['calc_legit_pass_rate']:.2%}  ({s['calc_legit_raw']})")

    # Save full results
    output_path = Path(__file__).resolve().parents[1] / "raw_outputs" / "step6_security_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n✓ Full results saved to {output_path}")
