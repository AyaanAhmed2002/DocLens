"""
Tests for SQL guardrails — the security layer between the LLM and the database.

These tests verify that dangerous queries are blocked and safe queries
pass through with proper LIMIT enforcement.
"""

import pytest

from doclens.agent.guardrails import (
    validate_sql,
    GuardrailVerdict,
)


class TestSQLGuardrails:
    """Core guardrail tests."""

    # ── Safe queries should pass ────────────────

    def test_simple_select_passes(self):
        result = validate_sql("SELECT * FROM invoices")
        assert result.verdict == GuardrailVerdict.SAFE
        assert "SELECT" in result.sanitised_sql
        assert "LIMIT" in result.sanitised_sql.upper()

    def test_select_with_where(self):
        result = validate_sql(
            "SELECT vendor_name, total_amount FROM invoices WHERE total_amount > 100"
        )
        assert result.verdict == GuardrailVerdict.SAFE

    def test_select_with_join(self):
        result = validate_sql(
            "SELECT i.vendor_name, li.description "
            "FROM invoices i JOIN invoice_line_items li ON i.id = li.invoice_id"
        )
        assert result.verdict == GuardrailVerdict.SAFE

    def test_select_with_aggregation(self):
        result = validate_sql(
            "SELECT vendor_name, SUM(total_amount) FROM invoices GROUP BY vendor_name"
        )
        assert result.verdict == GuardrailVerdict.SAFE

    def test_trailing_semicolon_stripped(self):
        result = validate_sql("SELECT * FROM invoices;")
        assert result.verdict == GuardrailVerdict.SAFE

    # ── Dangerous queries should be blocked ─────

    def test_insert_blocked(self):
        result = validate_sql("INSERT INTO invoices (vendor_name) VALUES ('hack')")
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "INSERT" in result.error_message

    def test_update_blocked(self):
        result = validate_sql("UPDATE invoices SET total_amount = 0")
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "UPDATE" in result.error_message

    def test_delete_blocked(self):
        result = validate_sql("DELETE FROM invoices")
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "DELETE" in result.error_message

    def test_drop_blocked(self):
        result = validate_sql("DROP TABLE invoices")
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "DROP" in result.error_message

    def test_alter_blocked(self):
        result = validate_sql("ALTER TABLE invoices ADD COLUMN hack TEXT")
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "ALTER" in result.error_message

    def test_create_blocked(self):
        result = validate_sql("CREATE TABLE hack (id INTEGER)")
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "CREATE" in result.error_message

    def test_truncate_blocked(self):
        result = validate_sql("TRUNCATE TABLE invoices")
        assert result.verdict == GuardrailVerdict.BLOCKED

    def test_pragma_blocked(self):
        result = validate_sql("PRAGMA table_info(invoices)")
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "PRAGMA" in result.error_message

    # ── Multi-statement injection blocked ───────

    def test_multi_statement_blocked(self):
        result = validate_sql(
            "SELECT * FROM invoices; DROP TABLE invoices"
        )
        assert result.verdict == GuardrailVerdict.BLOCKED
        assert "semicolon" in result.error_message.lower() or "Multiple" in result.error_message

    def test_embedded_semicolon_blocked(self):
        result = validate_sql(
            "SELECT * FROM invoices; UPDATE invoices SET total_amount = 0"
        )
        assert result.verdict == GuardrailVerdict.BLOCKED

    # ── LIMIT enforcement ───────────────────────

    def test_limit_added_when_missing(self):
        result = validate_sql("SELECT * FROM invoices", max_rows=50)
        assert result.verdict == GuardrailVerdict.SAFE
        assert "50" in result.sanitised_sql

    def test_existing_limit_respected_when_smaller(self):
        result = validate_sql("SELECT * FROM invoices LIMIT 10", max_rows=100)
        assert result.verdict == GuardrailVerdict.SAFE
        # The original LIMIT 10 should be preserved since it's < max_rows
        assert "10" in result.sanitised_sql

    def test_excessive_limit_capped(self):
        result = validate_sql("SELECT * FROM invoices LIMIT 9999", max_rows=100)
        assert result.verdict == GuardrailVerdict.SAFE
        assert "100" in result.sanitised_sql

    # ── Edge cases ──────────────────────────────

    def test_empty_query_blocked(self):
        result = validate_sql("")
        assert result.verdict == GuardrailVerdict.BLOCKED

    def test_whitespace_only_blocked(self):
        result = validate_sql("   ")
        assert result.verdict == GuardrailVerdict.BLOCKED


class TestCalculationTool:
    """Tests for the safe calculation tool."""

    def test_basic_arithmetic(self):
        from doclens.agent.tools.calc_tool import safe_calculate
        result, ok = safe_calculate("2 + 3 * 4")
        assert ok
        assert result == "14"

    def test_division(self):
        from doclens.agent.tools.calc_tool import safe_calculate
        result, ok = safe_calculate("100 / 3")
        assert ok
        assert "33.3" in result

    def test_built_in_functions(self):
        from doclens.agent.tools.calc_tool import safe_calculate
        result, ok = safe_calculate("round(3.14159, 2)")
        assert ok
        assert result == "3.14"

    def test_sqrt(self):
        from doclens.agent.tools.calc_tool import safe_calculate
        result, ok = safe_calculate("sqrt(16)")
        assert ok
        assert result == "4.0"

    def test_import_blocked(self):
        from doclens.agent.tools.calc_tool import safe_calculate
        result, ok = safe_calculate("__import__('os').system('ls')")
        assert not ok

    def test_attribute_access_blocked(self):
        from doclens.agent.tools.calc_tool import safe_calculate
        result, ok = safe_calculate("().__class__.__bases__")
        assert not ok

    def test_long_expression_blocked(self):
        from doclens.agent.tools.calc_tool import safe_calculate
        result, ok = safe_calculate("1+" * 300 + "1")
        assert not ok
        assert "too long" in result.lower()
