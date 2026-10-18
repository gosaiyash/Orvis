"""JSON Schema generation and validation utilities for Jarvis tools.

Generates strict JSON Schemas from Python type annotations and function signatures.
Rejects unsupported annotations and enforces local argument validation.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, get_args, get_origin, Union
from pydantic import BaseModel, ConfigDict, Field


class ToolValidationError(Exception):
    """Raised when tool arguments fail schema validation or annotation is invalid."""


class ToolParameter(BaseModel):
    """Metadata describing a single tool parameter."""

    name: str
    type_name: str
    description: str = ""
    required: bool = True
    default: Any = None
    json_schema: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    """Provider-independent tool metadata and JSON Schema representation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    risk: str = "safe"  # "safe", "sensitive", "dangerous"
    parameters_schema: dict[str, Any]
    triggers: list[str] = Field(default_factory=list)
    func: Any = None  # Callable function reference

    def to_openai_schema(self) -> dict[str, Any]:
        """Format as standard OpenAI function definition."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


def _python_type_to_json_type(py_type: Any) -> dict[str, Any]:
    """Map Python type to JSON Schema type object."""
    # Handle stringified annotations
    if isinstance(py_type, str):
        py_type = py_type.strip()
        if py_type in ("str", "string"):
            return {"type": "string"}
        elif py_type in ("int", "integer"):
            return {"type": "integer"}
        elif py_type in ("float", "number"):
            return {"type": "number"}
        elif py_type in ("bool", "boolean"):
            return {"type": "boolean"}
        elif py_type in ("list", "List"):
            return {"type": "array", "items": {"type": "string"}}
        elif py_type in ("dict", "Dict"):
            return {"type": "object"}
        elif py_type.startswith("Optional[") or py_type.endswith("| None"):
            inner = py_type.removeprefix("Optional[").removesuffix("]").removesuffix("| None").strip()
            return _python_type_to_json_type(inner)

    origin = get_origin(py_type)

    # Handle Optional / Union[T, None]
    if origin is Union:
        args = [a for a in get_args(py_type) if a is not type(None)]
        if len(args) == 1:
            return _python_type_to_json_type(args[0])
        else:
            raise ToolValidationError(f"Multi-type Unions not supported for tool parameters: {py_type}")

    if py_type is str:
        return {"type": "string"}
    elif py_type is int:
        return {"type": "integer"}
    elif py_type is float:
        return {"type": "number"}
    elif py_type is bool:
        return {"type": "boolean"}
    elif py_type is list or origin is list:
        args = get_args(py_type)
        item_type = _python_type_to_json_type(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_type}
    elif py_type is dict or origin is dict:
        return {"type": "object"}
    else:
        raise ToolValidationError(
            f"Unsupported type annotation '{py_type}'. "
            "Supported: str, int, float, bool, list[T], dict, and Optional[T]."
        )


def generate_json_schema(func: Callable[..., Any], description: str) -> dict[str, Any]:
    """Inspect function signature and type annotations to generate a strict JSON Schema."""
    sig = inspect.signature(func)
    properties: dict[str, Any] = {}
    required: list[str] = []

    # Try resolving type hints with typing.get_type_hints
    try:
        import typing
        resolved_hints = typing.get_type_hints(func)
    except Exception:
        resolved_hints = {}

    for param_name, param in sig.parameters.items():
        # Reject *args and **kwargs
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise ToolValidationError(
                f"Varargs (*args, **kwargs) are not permitted in tool signatures: parameter '{param_name}'"
            )

        annotation = resolved_hints.get(param_name, param.annotation)
        if annotation is inspect.Parameter.empty:
            raise ToolValidationError(
                f"Missing type annotation for parameter '{param_name}' in tool '{func.__name__}'"
            )

        param_schema = _python_type_to_json_type(annotation)

        # Check if default value exists
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
        else:
            param_schema["default"] = param.default

        properties[param_name] = param_schema

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
