"""
Tool-call logger — records every tool invocation for transparency.

The log is stored in the ToolCallLog database table AND returned
in the agent response so the UI can show a "Show My Work" panel.

Interview notes:
- We capture input, output, latency, and success/error for each call.
- In-memory list (``session_log``) is used during a single question
  so we can return the full trace without hitting the DB again.
- The DB log persists across sessions for evaluation and debugging.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ToolCallEntry:
    """One logged tool call."""

    tool_name: str
    input_data: dict
    output_summary: str       # Shortened output for display
    latency_ms: float
    success: bool
    error_message: str = ""


class ToolLogger:
    """
    Accumulates tool-call entries during a single QA session.

    Usage:
        tl = ToolLogger(session_id="q-123")
        with tl.track("sql_tool", {"query": "SELECT ..."}):
            result = run_query(...)
        tl.record_output("sql_tool", str(result))
        entries = tl.get_log()
    """

    def __init__(self, session_id: str = ""):
        self.session_id = session_id
        self.entries: list[ToolCallEntry] = []
        self._pending_start: float = 0.0
        self._pending_name: str = ""
        self._pending_input: dict = {}

    def start(self, tool_name: str, input_data: dict) -> None:
        """Mark the beginning of a tool call."""
        self._pending_start = time.perf_counter()
        self._pending_name = tool_name
        self._pending_input = input_data

    def end(
        self,
        output_summary: str,
        success: bool = True,
        error_message: str = "",
    ) -> ToolCallEntry:
        """Mark the end of a tool call and record it."""
        latency_ms = (time.perf_counter() - self._pending_start) * 1000

        entry = ToolCallEntry(
            tool_name=self._pending_name,
            input_data=self._pending_input,
            output_summary=output_summary[:500],  # Cap for display
            latency_ms=round(latency_ms, 2),
            success=success,
            error_message=error_message,
        )
        self.entries.append(entry)

        logger.info(
            "Tool call: %s | %.1fms | %s",
            entry.tool_name,
            entry.latency_ms,
            "OK" if success else f"FAIL: {error_message}",
        )

        return entry

    def get_log(self) -> list[dict]:
        """Return all entries as a list of dicts (JSON-serialisable)."""
        return [
            {
                "tool_name": e.tool_name,
                "input": e.input_data,
                "output_summary": e.output_summary,
                "latency_ms": e.latency_ms,
                "success": e.success,
                "error_message": e.error_message,
            }
            for e in self.entries
        ]

    def total_latency_ms(self) -> float:
        """Sum of all tool-call latencies."""
        return sum(e.latency_ms for e in self.entries)
