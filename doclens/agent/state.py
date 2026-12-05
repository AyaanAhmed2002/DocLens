"""
Agent state — the data that flows through the LangGraph graph.

Interview notes:
- LangGraph is a state-machine framework. The "state" is a TypedDict
  that every node reads from and writes to.
- We track the user question, chat history, tool results, citations,
  and the tool log so we can pass them all to the UI.
- ``tool_retries`` prevents infinite retry loops on bad SQL.
"""

from typing import TypedDict, Any
from doclens.agent.citations import Citation


class AgentState(TypedDict, total=False):
    """State passed between nodes in the LangGraph agent."""

    # Input
    question: str

    # Agent internals
    plan: str                          # What the agent decided to do
    tool_to_use: str                   # "sql" | "vector" | "calc" | "none"
    tool_input: str                    # The query / expression for the tool
    tool_result: dict[str, Any]        # Result from the tool
    tool_retries: int                  # How many SQL retries so far

    # Output
    answer: str
    citations: list[Citation]
    tool_log: list[dict]               # From ToolLogger.get_log()
    error: str
