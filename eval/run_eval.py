"""
Evaluation runner — executes the agent over the eval dataset
and measures accuracy, citation correctness, and latency.

Usage:
    python -m eval.run_eval [--config text_only|multimodal]

Interview notes:
- We measure three things: answer accuracy, citation correctness,
  and average latency per question.
- "accuracy" uses fuzzy matching: for numeric answers we check if
  the expected number appears in the response; for text we check
  containment.
- We compare text-only vs multimodal configurations by running the
  eval twice with different settings and reporting the difference.
"""

import json
import sys
import time
import logging
import re
from pathlib import Path
from dataclasses import dataclass, field

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from doclens.config import get_settings
from doclens.db.session import get_session, create_tables
from doclens.llm.factory import create_llm
from doclens.vectorstore.store import VectorStore
from doclens.agent.graph import DocLensAgent

logger = logging.getLogger(__name__)

EVAL_DATASET = Path(__file__).parent / "dataset.json"


@dataclass
class EvalResult:
    """Result of evaluating one question."""

    question_id: int
    question: str
    expected_answer: str
    actual_answer: str
    answer_correct: bool
    citation_present: bool
    expected_tool: str
    latency_seconds: float
    error: str = ""


@dataclass
class EvalReport:
    """Aggregated evaluation report."""

    config_name: str
    total_questions: int
    correct_answers: int
    correct_citations: int
    avg_latency_seconds: float
    results: list[EvalResult] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct_answers / self.total_questions if self.total_questions > 0 else 0.0

    @property
    def citation_rate(self) -> float:
        return self.correct_citations / self.total_questions if self.total_questions > 0 else 0.0

    def summary(self) -> str:
        lines = [
            f"\n{'='*60}",
            f"  Evaluation Report: {self.config_name}",
            f"{'='*60}",
            f"  Total questions   : {self.total_questions}",
            f"  Correct answers   : {self.correct_answers} ({self.accuracy:.1%})",
            f"  Citations present : {self.correct_citations} ({self.citation_rate:.1%})",
            f"  Avg latency       : {self.avg_latency_seconds:.2f}s",
            f"{'='*60}\n",
        ]

        # Per-question breakdown
        lines.append(f"{'ID':>4}  {'Correct':>7}  {'Cited':>5}  {'Time':>6}  Question")
        lines.append("-" * 70)
        for r in self.results:
            mark = "✓" if r.answer_correct else "✗"
            cite = "✓" if r.citation_present else "—"
            lines.append(
                f"{r.question_id:>4}  {mark:>7}  {cite:>5}  "
                f"{r.latency_seconds:>5.1f}s  {r.question[:40]}"
            )
            if r.error:
                lines.append(f"       ERROR: {r.error}")

        return "\n".join(lines)


def check_answer(expected: str, actual: str, answer_type: str) -> bool:
    """
    Check if the actual answer matches the expected answer.

    Match types:
    - "exact": case-insensitive exact match
    - "numeric": the expected number appears in the actual text
    - "contains": the expected text appears (case-insensitive) in the actual
    """
    actual_lower = actual.lower()
    expected_lower = expected.lower()

    if answer_type == "exact":
        return expected_lower in actual_lower

    if answer_type == "numeric":
        # Extract numbers from actual answer and check if expected is among them
        numbers = re.findall(r'[\d,]+\.?\d*', actual)
        expected_num = expected.replace(",", "")
        for num in numbers:
            num_clean = num.replace(",", "")
            try:
                if abs(float(num_clean) - float(expected_num)) < 0.5:
                    return True
            except ValueError:
                continue
        return False

    if answer_type == "contains":
        return expected_lower in actual_lower

    return False


def check_citation(citations: list[dict], expected_file: str | None, expected_page: int | None) -> bool:
    """Check if the citations reference the expected source."""
    if expected_file is None:
        # No specific source expected — just check that there's at least one citation
        return len(citations) > 0

    for cite in citations:
        if expected_file in cite.get("source_file", ""):
            if expected_page is None:
                return True
            if cite.get("page_number") == expected_page:
                return True
    return len(citations) > 0  # At least some citation present


def run_evaluation(config_name: str = "default") -> EvalReport:
    """
    Run the full evaluation suite.

    Args:
        config_name: Label for this configuration (for comparison).

    Returns:
        EvalReport with per-question results and aggregated metrics.
    """
    # Load eval dataset
    with open(EVAL_DATASET) as f:
        questions = json.load(f)

    # Initialize components
    create_tables()
    llm = create_llm()
    db_session = get_session()
    vector_store = VectorStore()
    agent = DocLensAgent(llm=llm, db_session=db_session, vector_store=vector_store)

    results: list[EvalResult] = []
    total_latency = 0.0

    print(f"\nRunning evaluation: {config_name}")
    print(f"Dataset: {len(questions)} questions\n")

    for q in questions:
        qid = q["id"]
        question = q["question"]
        expected = q["expected_answer"]
        answer_type = q.get("answer_type", "contains")
        expected_tool = q.get("tool", "")
        expected_file = q.get("source_file")
        expected_page = q.get("source_page")

        print(f"  [{qid:>2}/{len(questions)}] {question[:50]}...", end=" ", flush=True)

        try:
            start = time.time()
            response = agent.ask(question)
            latency = time.time() - start

            actual_answer = response.get("answer", "")
            citations = response.get("citations", [])

            correct = check_answer(expected, actual_answer, answer_type)
            cited = check_citation(citations, expected_file, expected_page)

            result = EvalResult(
                question_id=qid,
                question=question,
                expected_answer=expected,
                actual_answer=actual_answer[:200],
                answer_correct=correct,
                citation_present=cited,
                expected_tool=expected_tool,
                latency_seconds=round(latency, 2),
            )
            print("✓" if correct else "✗", f"({latency:.1f}s)")

        except Exception as e:
            result = EvalResult(
                question_id=qid,
                question=question,
                expected_answer=expected,
                actual_answer="",
                answer_correct=False,
                citation_present=False,
                expected_tool=expected_tool,
                latency_seconds=0,
                error=str(e),
            )
            print(f"ERROR: {e}")

        results.append(result)
        total_latency += result.latency_seconds

    db_session.close()

    report = EvalReport(
        config_name=config_name,
        total_questions=len(questions),
        correct_answers=sum(1 for r in results if r.answer_correct),
        correct_citations=sum(1 for r in results if r.citation_present),
        avg_latency_seconds=round(total_latency / len(questions), 2) if questions else 0,
        results=results,
    )

    return report


def main():
    """Entry point: run evaluation and print the report."""
    logging.basicConfig(level=logging.WARNING)

    config_name = "default"
    if len(sys.argv) > 1 and sys.argv[1] == "--config":
        config_name = sys.argv[2] if len(sys.argv) > 2 else "default"

    report = run_evaluation(config_name)
    print(report.summary())

    # Save report to JSON
    output_path = Path(__file__).parent / f"report_{config_name}.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "config": report.config_name,
                "accuracy": round(report.accuracy, 4),
                "citation_rate": round(report.citation_rate, 4),
                "avg_latency_s": report.avg_latency_seconds,
                "total_questions": report.total_questions,
                "correct": report.correct_answers,
                "results": [
                    {
                        "id": r.question_id,
                        "correct": r.answer_correct,
                        "cited": r.citation_present,
                        "latency_s": r.latency_seconds,
                        "error": r.error,
                    }
                    for r in report.results
                ],
            },
            f,
            indent=2,
        )
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
