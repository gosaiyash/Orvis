"""Modular Tool Registry and @tool Decorator for Jarvis.

Enforces schema generation, local argument validation, trigger registration,
and strict risk-level categorization.
"""

from __future__ import annotations

import functools
import re
from typing import Any, Callable, Sequence

from jarvis.core.logger import get_logger
from jarvis.core.schemas import (
    ToolDefinition,
    ToolValidationError,
    generate_json_schema,
)

logger = get_logger("jarvis.registry")

VALID_RISK_LEVELS = {"safe", "sensitive", "dangerous"}


class ToolRegistry:
    """Central registry holding all registered tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool_def: ToolDefinition) -> None:
        """Register a tool definition."""
        name = tool_def.name
        if name in self._tools:
            logger.warning(f"Overwriting previously registered tool '{name}'.")
        self._tools[name] = tool_def
        logger.debug(f"Registered tool '{name}' (risk={tool_def.risk}, triggers={len(tool_def.triggers)})")

    def get(self, name: str) -> ToolDefinition | None:
        """Retrieve a tool definition by name."""
        return self._tools.get(name)

    def has(self, name: str) -> bool:
        """Check if a tool exists in the registry."""
        return name in self._tools

    def list_tools(self) -> list[ToolDefinition]:
        """List all registered tools."""
        return list(self._tools.values())

    def clear(self) -> None:
        """Clear all registered tools (used primarily for test isolation)."""
        self._tools.clear()

    def validate_arguments(self, tool_name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Validate argument dictionary locally against the tool's JSON Schema.

        Args:
            tool_name: Name of the tool.
            kwargs: Dict of provided arguments.

        Returns:
            Sanitized dictionary with defaults filled in.

        Raises:
            ToolValidationError: If unknown arguments are passed, required
                arguments are missing, or types do not match.
        """
        tool_def = self.get(tool_name)
        if not tool_def:
            raise ToolValidationError(f"Tool '{tool_name}' is not registered.")

        schema = tool_def.parameters_schema
        properties: dict[str, Any] = schema.get("properties", {})
        required: list[str] = schema.get("required", [])

        # 1. Reject unexpected extra arguments (additionalProperties: False)
        for k in kwargs:
            if k not in properties:
                raise ToolValidationError(
                    f"Unexpected argument '{k}' provided to tool '{tool_name}'. "
                    f"Allowed arguments: {sorted(properties.keys())}"
                )

        # 2. Check for missing required arguments
        for req in required:
            if req not in kwargs:
                raise ToolValidationError(
                    f"Missing required argument '{req}' for tool '{tool_name}'."
                )

        # 3. Validate types and populate defaults
        validated: dict[str, Any] = {}
        for prop_name, prop_schema in properties.items():
            if prop_name in kwargs and kwargs[prop_name] is None and "default" in prop_schema:
                # LLMs often send null for optional arguments: treat it as "not given" and use the default.
                validated[prop_name] = prop_schema["default"]
            elif prop_name in kwargs:
                val = kwargs[prop_name]
                expected_type = prop_schema.get("type")

                if val is not None:
                    if expected_type == "string" and not isinstance(val, str):
                        raise ToolValidationError(
                            f"Argument '{prop_name}' must be a string, got {type(val).__name__}."
                        )
                    elif expected_type == "integer":
                        if isinstance(val, bool) or not isinstance(val, int):
                            raise ToolValidationError(
                                f"Argument '{prop_name}' must be an integer, got {type(val).__name__}."
                            )
                    elif expected_type == "number":
                        if isinstance(val, bool) or not isinstance(val, (int, float)):
                            raise ToolValidationError(
                                f"Argument '{prop_name}' must be a number, got {type(val).__name__}."
                            )
                    elif expected_type == "boolean":
                        if not isinstance(val, bool):
                            raise ToolValidationError(
                                f"Argument '{prop_name}' must be a boolean, got {type(val).__name__}."
                            )
                    elif expected_type == "array":
                        if not isinstance(val, list):
                            raise ToolValidationError(
                                f"Argument '{prop_name}' must be a list, got {type(val).__name__}."
                            )
                    elif expected_type == "object":
                        if not isinstance(val, dict):
                            raise ToolValidationError(
                                f"Argument '{prop_name}' must be a dict/object, got {type(val).__name__}."
                            )

                validated[prop_name] = val
            elif "default" in prop_schema:
                validated[prop_name] = prop_schema["default"]

        return validated

    def execute(self, tool_name: str, kwargs: dict[str, Any]) -> Any:
        """Locally validate arguments and execute the tool."""
        tool_def = self.get(tool_name)
        if not tool_def:
            raise ToolValidationError(f"Tool '{tool_name}' is not registered.")

        validated_kwargs = self.validate_arguments(tool_name, kwargs)
        return tool_def.func(**validated_kwargs)


# Global default registry instance
default_registry = ToolRegistry()


def tool(
    description: str | None = None,
    risk: str = "safe",
    triggers: Sequence[str] | None = None,
    name: str | None = None,
    registry: ToolRegistry | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to declare, document, and automatically register a tool function.

    Args:
        description: Functional description of the tool. If None, docstring is used.
        risk: Risk classification: 'safe', 'sensitive', or 'dangerous'.
        triggers: Optional regex patterns or trigger phrases for the Rule Router.
        name: Custom tool name. Defaults to function.__name__.
        registry: Target registry. Defaults to default_registry.
    """
    if risk not in VALID_RISK_LEVELS:
        raise ValueError(
            f"Invalid risk level '{risk}'. Allowed: {sorted(VALID_RISK_LEVELS)}"
        )

    target_registry = registry or default_registry

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or func.__name__
        tool_desc = (description or func.__doc__ or "").strip()
        if not tool_desc:
            raise ToolValidationError(
                f"Tool '{tool_name}' must have a description or docstring."
            )

        # Generate JSON Schema
        schema = generate_json_schema(func, tool_desc)

        # Validate trigger patterns are valid regexes
        trigger_list = list(triggers or [])
        for t in trigger_list:
            try:
                re.compile(t, re.IGNORECASE)
            except re.error as exc:
                raise ToolValidationError(
                    f"Invalid regex trigger '{t}' in tool '{tool_name}': {exc}"
                ) from exc

        tool_def = ToolDefinition(
            name=tool_name,
            description=tool_desc,
            risk=risk,
            parameters_schema=schema,
            triggers=trigger_list,
            func=func,
        )

        target_registry.register(tool_def)

        # Attach definition to function object
        setattr(func, "tool_definition", tool_def)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        return wrapper

    return decorator
