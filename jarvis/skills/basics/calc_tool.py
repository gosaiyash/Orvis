"""Safe arithmetic calculator tool using AST parsing.

Strictly rejects unrestricted eval, function calls, variables, and dangerous AST nodes.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from jarvis.core.registry import tool

# Supported binary and unary operators
_OPERATORS: dict[type, Any] = {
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

_MAX_POWER = 1000  # Prevent CPU denial-of-service via huge powers like 9**999999


def _eval_ast_node(node: ast.AST) -> int | float:
    """Recursively evaluate an AST node strictly restricted to math operations."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    elif isinstance(node, ast.UnaryOp):
        op_func = _OPERATORS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        operand = _eval_ast_node(node.operand)
        return op_func(operand)

    elif isinstance(node, ast.BinOp):
        op_func = _OPERATORS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)

        # Check for division by zero
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero is undefined.")

        # Check for exponential DOS attack
        if isinstance(node.op, ast.Pow):
            if right > _MAX_POWER or right < -_MAX_POWER:
                raise ValueError(f"Exponent magnitude {right} exceeds safe limit of {_MAX_POWER}.")

        return op_func(left, right)

    else:
        raise ValueError(
            f"Expression contains disallowed operation or syntax: {type(node).__name__}. "
            "Only numbers and basic arithmetic operators (+, -, *, /, //, %, **) are allowed."
        )


@tool(
    description="Calculate the result of a safe mathematical arithmetic expression.",
    risk="safe",
    triggers=[r"\bcalculate\b", r"\bcompute\b"],
)
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression and return the calculated result.

    Args:
        expression: A mathematical expression string, e.g. '25 * 14' or '100 / (4 + 1)'.
    """
    clean_expr = expression.strip()
    if not clean_expr:
        return "Error: Empty expression provided."

    # Replace unicode multiplication/division symbols if present
    clean_expr = clean_expr.replace("×", "*").replace("÷", "/").replace("^", "**")

    try:
        parsed = ast.parse(clean_expr, mode="eval")
        result = _eval_ast_node(parsed)

        # Format integer results cleanly without trailing '.0'
        if isinstance(result, float) and result.is_integer():
            result = int(result)

        return f"{expression.strip()} = {result}"
    except ZeroDivisionError:
        return "Error: Cannot divide by zero."
    except SyntaxError:
        return f"Error: Invalid mathematical syntax in expression '{expression}'."
    except Exception as exc:
        return f"Error: {exc}"
