"""
Calculation tool — lets the agent perform arithmetic and simple
Python computations when it needs to derive a value.

SECURITY: We use a heavily restricted eval that only allows basic
math operations and built-in functions (abs, round, sum, min, max).
No imports, no attribute access, no arbitrary code execution.

Interview notes:
- We whitelist allowed names and operators rather than trying to
  blacklist dangerous ones — this is safer because we don't have to
  anticipate every attack vector.
- The result is always converted to a string for the agent to use.
- If the expression is invalid we return a clear error.
"""

import ast
import logging
import math
import operator
from doclens.agent.logger import ToolLogger
from doclens.agent.citations import Citation, CitationType

logger = logging.getLogger(__name__)

# Allowed operations for the safe evaluator
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Allowed built-in names
SAFE_NAMES = {
    "abs": abs,
    "round": round,
    "sum": sum,
    "min": min,
    "max": max,
    "len": len,
    "int": int,
    "float": float,
    "pi": math.pi,
    "e": math.e,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}

# Max expression length to prevent abuse
MAX_EXPR_LENGTH = 500


def _safe_eval(node):
    """Recursively evaluate an AST node with only safe operations."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return SAFE_OPERATORS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = _safe_eval(node.operand)
        return SAFE_OPERATORS[op_type](operand)
    elif isinstance(node, ast.Call):
        # Only allow calls to safe names
        if isinstance(node.func, ast.Name) and node.func.id in SAFE_NAMES:
            func = SAFE_NAMES[node.func.id]
            args = [_safe_eval(arg) for arg in node.args]
            return func(*args)
        raise ValueError(f"Function not allowed: {ast.dump(node.func)}")
    elif isinstance(node, ast.Name):
        if node.id in SAFE_NAMES:
            return SAFE_NAMES[node.id]
        raise ValueError(f"Name not allowed: {node.id}")
    elif isinstance(node, ast.List):
        return [_safe_eval(el) for el in node.elts]
    elif isinstance(node, ast.Tuple):
        return tuple(_safe_eval(el) for el in node.elts)
    else:
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_calculate(expression: str) -> tuple[str, bool]:
    """
    Safely evaluate a mathematical expression.

    Args:
        expression: A Python math expression string.

    Returns:
        Tuple of (result_string, success_bool).
    """
    if len(expression) > MAX_EXPR_LENGTH:
        return f"Expression too long (max {MAX_EXPR_LENGTH} chars)", False

    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree)
        return str(result), True
    except Exception as e:
        return f"Calculation error: {e}", False


def run_calculation(
    expression: str,
    tool_logger: ToolLogger | None = None,
) -> dict:
    """
    Execute a calculation and return the result with citation.

    Args:
        expression: Math expression to evaluate.
        tool_logger: Optional logger for recording the call.

    Returns:
        dict with keys: success, result, expression, citation, error.
    """
    if tool_logger:
        tool_logger.start("calc_tool", {"expression": expression})

    result_str, success = safe_calculate(expression)

    citation = Citation(
        source_file="calculation",
        page_number=None,
        citation_type=CitationType.CALCULATION,
        evidence=f"{expression} = {result_str}" if success else expression,
    )

    if tool_logger:
        tool_logger.end(
            result_str,
            success=success,
            error_message="" if success else result_str,
        )

    return {
        "success": success,
        "result": result_str,
        "expression": expression,
        "citations": [citation],
        "error": "" if success else result_str,
    }
