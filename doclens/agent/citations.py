"""
Citation builder — formats source references for every answer.

Every answer from DocLens must include citations pointing back to the
original document, page number, and the evidence used (SQL query, text
chunk, or calculation).

Interview notes:
- Citations make the system auditable: a user can verify any claim
  by looking at the original source.
- We support three citation types matching the three agent tools:
  SQL (shows the query and results), Text (shows the matching chunk),
  and Calculation (shows the expression).
"""

from dataclasses import dataclass
from enum import Enum


class CitationType(str, Enum):
    SQL = "sql"
    TEXT = "text"
    CALCULATION = "calculation"


@dataclass
class Citation:
    """A single citation backing part of an answer."""

    source_file: str
    page_number: int | None     # None for SQL citations spanning multiple pages
    citation_type: CitationType
    evidence: str               # The SQL query, text chunk, or expression
    relevance_score: float | None = None  # Vector search score, if applicable

    def format(self) -> str:
        """Human-readable citation string."""
        location = f"{self.source_file}"
        if self.page_number:
            location += f", page {self.page_number}"

        if self.citation_type == CitationType.SQL:
            return f"[Source: {location}] SQL: {self.evidence}"
        elif self.citation_type == CitationType.TEXT:
            snippet = self.evidence[:150] + "…" if len(self.evidence) > 150 else self.evidence
            return f"[Source: {location}] \"{snippet}\""
        else:
            return f"[Calculation] {self.evidence}"


def format_citations(citations: list[Citation]) -> str:
    """Format a list of citations as a numbered reference section."""
    if not citations:
        return ""

    lines = ["\n**Sources:**"]
    for i, c in enumerate(citations, 1):
        lines.append(f"{i}. {c.format()}")
    return "\n".join(lines)
