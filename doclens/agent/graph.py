"""
LangGraph QA agent — orchestrates tool selection and answer generation.

Architecture:
1. PLAN node — decides which tool(s) to use for the question.
2. TOOL node — executes the chosen tool (SQL, vector search, or calc).
3. SYNTHESISE node — combines tool results into a cited answer.
4. RETRY edge — if SQL fails, loops back to PLAN with error feedback.

Interview notes:
- LangGraph gives us EXPLICIT control over the execution flow. Each
  node is a plain Python function, the edges are conditionals.
- This is easier to debug and explain than a ReAct loop because
  you can see exactly which node ran and what it returned.
- The agent NEVER guesses when it can't find data — it says so.
"""

import json
import logging
import uuid
from typing import Any

from sqlalchemy.orm import Session

from doclens.agent.state import AgentState
from doclens.agent.citations import Citation, format_citations
from doclens.agent.logger import ToolLogger
from doclens.agent.tools.sql_tool import run_sql_query, get_db_schema_description
from doclens.agent.tools.vector_tool import run_vector_search
from doclens.agent.tools.calc_tool import run_calculation
from doclens.llm.base import BaseLLM
from doclens.vectorstore.store import VectorStore
from doclens.config import get_settings

logger = logging.getLogger(__name__)


# ── Prompts ─────────────────────────────────────

PLAN_PROMPT = """\
You are a document analysis assistant. Given a user question, decide which
tool to use. You have three tools:

1. **sql** — Query structured data (invoices, line items, report metrics).
   Use for questions about specific numbers, vendors, totals, dates, or
   comparisons between documents.
   {schema}

2. **vector** — Search narrative text from documents.
   Use for questions about qualitative information, descriptions, context,
   or when the answer is in prose rather than a table.

3. **calc** — Perform arithmetic calculations.
   Use when you need to compute a derived value (percentages, differences,
   averages) from data you already have.

4. **none** — Use when the question cannot be answered from the documents.

Respond with a JSON object:
{{"tool": "<sql|vector|calc|none>", "input": "<the query or expression>", "reasoning": "<why>"}}

If tool is "sql", write a valid SQLite SELECT query.
If tool is "vector", write a natural language search query.
If tool is "calc", write a Python math expression.
If tool is "none", set input to "".

{retry_context}

User question: {question}
"""

SYNTHESISE_PROMPT = """\
You are a document analysis assistant. Answer the user's question based
ONLY on the tool results below. Follow these rules:

1. If the tool returned data, synthesise a clear, accurate answer.
2. NEVER invent information that isn't in the results.
3. If the results don't contain the answer, say:
   "I could not find this in the documents."
4. Keep the answer concise and professional.

User question: {question}

Tool used: {tool_name}
Tool input: {tool_input}
Tool result:
{tool_result}
"""


# ── Agent class ─────────────────────────────────


class DocLensAgent:
    """
    The main QA agent. Call ``ask()`` with a question to get an answer.

    Args:
        llm: Configured LLM provider.
        db_session: SQLAlchemy session for SQL queries.
        vector_store: Initialised VectorStore for text search.
    """

    def __init__(
        self,
        llm: BaseLLM,
        db_session: Session,
        vector_store: VectorStore,
    ):
        self.llm = llm
        self.db_session = db_session
        self.vector_store = vector_store
        self.settings = get_settings()

    def ask(self, question: str) -> dict[str, Any]:
        """
        Answer a natural-language question about the ingested documents.

        Returns:
            dict with keys: answer, citations, tool_log, error.
        """
        session_id = str(uuid.uuid4())[:8]
        tool_logger = ToolLogger(session_id=session_id)

        state: AgentState = {
            "question": question,
            "tool_retries": 0,
            "citations": [],
            "tool_log": [],
            "answer": "",
            "error": "",
        }

        # ── 1. PLAN ──────────────────────────────
        state = self._plan(state, tool_logger)

        tool = state.get("tool_to_use", "none")

        if tool == "none":
            state["answer"] = "I could not find this in the documents."
            state["tool_log"] = tool_logger.get_log()
            return self._build_response(state)

        # ── 2. EXECUTE TOOL ──────────────────────
        max_retries = self.settings.sql_max_retries
        while True:
            state = self._execute_tool(state, tool_logger)

            # Check if we need to retry (SQL errors only)
            tool_result = state.get("tool_result", {})
            if (
                tool == "sql"
                and not tool_result.get("success", False)
                and state.get("tool_retries", 0) < max_retries
            ):
                state["tool_retries"] = state.get("tool_retries", 0) + 1
                logger.info("SQL retry %d/%d", state["tool_retries"], max_retries)
                # Re-plan with error feedback
                state = self._plan(state, tool_logger, retry=True)
                tool = state.get("tool_to_use", "none")
                if tool == "none":
                    break
                continue
            break

        # ── 3. SYNTHESISE ────────────────────────
        state = self._synthesise(state, tool_logger)

        state["tool_log"] = tool_logger.get_log()
        return self._build_response(state)

    # ── Node implementations ────────────────────

    def _plan(
        self, state: AgentState, tool_logger: ToolLogger, retry: bool = False
    ) -> AgentState:
        """Decide which tool to use."""
        retry_context = ""
        if retry:
            tool_result = state.get("tool_result", {})
            error = tool_result.get("error", "Unknown error")
            retry_context = (
                f"\nYour previous SQL query failed with this error:\n{error}\n"
                f"Please fix the query and try again."
            )

        schema = get_db_schema_description()
        prompt = PLAN_PROMPT.format(
            question=state["question"],
            schema=schema,
            retry_context=retry_context,
        )

        tool_logger.start("plan", {"question": state["question"]})

        response = self.llm.complete(
            prompt,
            system="You are a planning agent. Respond with valid JSON only.",
            temperature=0.0,
        )

        tool_logger.end(response.content[:200], success=True)

        # Parse the plan
        try:
            content = response.content.strip()
            # Strip markdown code fences
            if content.startswith("```"):
                lines = content.split("\n")
                if lines[-1].strip() == "```":
                    lines = lines[1:-1]
                else:
                    lines = lines[1:]
                content = "\n".join(lines)

            plan = json.loads(content)
            state["tool_to_use"] = plan.get("tool", "none")
            state["tool_input"] = plan.get("input", "")
            state["plan"] = plan.get("reasoning", "")
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to parse plan: %s", e)
            # Fallback: use vector search with the original question
            state["tool_to_use"] = "vector"
            state["tool_input"] = state["question"]
            state["plan"] = "Fallback to vector search due to plan parse error"

        return state

    def _execute_tool(self, state: AgentState, tool_logger: ToolLogger) -> AgentState:
        """Execute the chosen tool."""
        tool = state.get("tool_to_use", "none")
        tool_input = state.get("tool_input", "")

        if tool == "sql":
            result = run_sql_query(tool_input, self.db_session, tool_logger)
        elif tool == "vector":
            result = run_vector_search(tool_input, self.vector_store, tool_logger=tool_logger)
        elif tool == "calc":
            result = run_calculation(tool_input, tool_logger)
        else:
            result = {"success": False, "error": "No tool selected"}

        state["tool_result"] = result
        # Accumulate citations
        existing = state.get("citations", [])
        new_citations = result.get("citations", [])
        state["citations"] = existing + new_citations

        return state

    def _synthesise(self, state: AgentState, tool_logger: ToolLogger) -> AgentState:
        """Generate a natural-language answer from tool results."""
        tool_result = state.get("tool_result", {})
        tool = state.get("tool_to_use", "none")
        tool_input = state.get("tool_input", "")

        # Format tool results for the LLM
        if tool == "sql" and tool_result.get("success"):
            result_str = json.dumps(tool_result.get("rows", [])[:20], indent=2, default=str)
        elif tool == "vector" and tool_result.get("success"):
            chunks = tool_result.get("results", [])
            result_str = "\n\n".join(
                f"[{r['source_file']}, p.{r['page_number']}] {r['text']}"
                for r in chunks
            )
        elif tool == "calc" and tool_result.get("success"):
            result_str = f"{tool_input} = {tool_result.get('result', '')}"
        elif not tool_result.get("success"):
            state["answer"] = "I could not find this in the documents."
            return state
        else:
            result_str = json.dumps(tool_result, indent=2, default=str)

        prompt = SYNTHESISE_PROMPT.format(
            question=state["question"],
            tool_name=tool,
            tool_input=tool_input,
            tool_result=result_str,
        )

        tool_logger.start("synthesise", {"question": state["question"]})
        response = self.llm.complete(prompt, temperature=0.0)
        tool_logger.end(response.content[:200], success=True)

        # Append citation block
        citations = state.get("citations", [])
        answer = response.content.strip()
        if citations:
            answer += "\n" + format_citations(citations)

        state["answer"] = answer
        return state

    @staticmethod
    def _build_response(state: AgentState) -> dict[str, Any]:
        """Package the final response."""
        return {
            "answer": state.get("answer", ""),
            "citations": [
                {
                    "source_file": c.source_file,
                    "page_number": c.page_number,
                    "type": c.citation_type.value,
                    "evidence": c.evidence[:300],
                }
                for c in state.get("citations", [])
            ],
            "tool_log": state.get("tool_log", []),
            "error": state.get("error", ""),
        }
