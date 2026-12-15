"""Unit tests for ToolRegistry and @tool decorator."""

from __future__ import annotations

import pytest

from jarvis.core.registry import ToolRegistry, tool
from jarvis.core.schemas import ToolValidationError


def test_tool_registration_success() -> None:
    """Declaring a tool with @tool registers it with valid JSON Schema."""
    test_reg = ToolRegistry()

    @tool(
        description="Add two numbers together.",
        risk="safe",
        triggers=[r"^add\s+\d+\s+and\s+\d+$"],
        registry=test_reg,
    )
    def add_numbers(a: int, b: int) -> int:
        return a + b

    assert test_reg.has("add_numbers")
    tool_def = test_reg.get("add_numbers")
    assert tool_def is not None
    assert tool_def.name == "add_numbers"
    assert tool_def.risk == "safe"
    assert len(tool_def.triggers) == 1

    # Verify JSON Schema
    schema = tool_def.parameters_schema
    assert schema["type"] == "object"
    assert schema["required"] == ["a", "b"]
    assert schema["properties"]["a"]["type"] == "integer"
    assert schema["properties"]["b"]["type"] == "integer"
    assert schema["additionalProperties"] is False


def test_tool_missing_type_annotation_rejected() -> None:
    """Tool functions with missing type annotations are rejected."""
    test_reg = ToolRegistry()

    with pytest.raises(ToolValidationError, match="Missing type annotation for parameter 'x'"):
        @tool(description="Missing annotation", registry=test_reg)
        def untyped_func(x) -> str:  # type: ignore
            return str(x)


def test_tool_varargs_rejected() -> None:
    """Tool functions using *args or **kwargs are rejected."""
    test_reg = ToolRegistry()

    with pytest.raises(ToolValidationError, match="Varargs .* are not permitted"):
        @tool(description="Varargs func", registry=test_reg)
        def varargs_func(*args: int) -> int:
            return sum(args)


def test_tool_invalid_risk_rejected() -> None:
    """Registering with an invalid risk level raises ValueError."""
    test_reg = ToolRegistry()

    with pytest.raises(ValueError, match="Invalid risk level 'super_safe'"):
        @tool(description="Invalid risk", risk="super_safe", registry=test_reg)
        def bad_risk_func() -> str:
            return "ok"


def test_tool_invalid_regex_trigger_rejected() -> None:
    """Registering with an invalid regex pattern raises ToolValidationError."""
    test_reg = ToolRegistry()

    with pytest.raises(ToolValidationError, match="Invalid regex trigger"):
        @tool(
            description="Bad regex",
            triggers=["[unclosed regex"],
            registry=test_reg,
        )
        def bad_regex_func() -> str:
            return "ok"


def test_argument_validation_extra_param_rejected() -> None:
    """Passing extra unexpected parameters raises ToolValidationError."""
    test_reg = ToolRegistry()

    @tool(description="Simple test", registry=test_reg)
    def greet(name: str) -> str:
        return f"Hello, {name}!"

    with pytest.raises(ToolValidationError, match="Unexpected argument 'extra'"):
        test_reg.validate_arguments("greet", {"name": "Alice", "extra": 123})


def test_argument_validation_missing_required_param_rejected() -> None:
    """Missing a required argument raises ToolValidationError."""
    test_reg = ToolRegistry()

    @tool(description="Simple test", registry=test_reg)
    def greet(name: str) -> str:
        return f"Hello, {name}!"

    with pytest.raises(ToolValidationError, match="Missing required argument 'name'"):
        test_reg.validate_arguments("greet", {})


def test_argument_validation_wrong_type_rejected() -> None:
    """Passing an incorrect type raises ToolValidationError."""
    test_reg = ToolRegistry()

    @tool(description="Add int", registry=test_reg)
    def square(n: int) -> int:
        return n * n

    with pytest.raises(ToolValidationError, match="Argument 'n' must be an integer"):
        test_reg.validate_arguments("square", {"n": "not_an_int"})


def test_argument_validation_populates_defaults() -> None:
    """Missing optional parameters are populated with their defaults."""
    test_reg = ToolRegistry()

    @tool(description="Default test", registry=test_reg)
    def greet_with_title(name: str, title: str = "Friend") -> str:
        return f"Hello, {title} {name}!"

    validated = test_reg.validate_arguments("greet_with_title", {"name": "Bob"})
    assert validated["name"] == "Bob"
    assert validated["title"] == "Friend"


def test_tool_execution() -> None:
    """Executing through registry runs the function with validated args."""
    test_reg = ToolRegistry()

    @tool(description="Multiplier", registry=test_reg)
    def multiply(x: int, y: int = 10) -> int:
        return x * y

    result = test_reg.execute("multiply", {"x": 5})
    assert result == 50


def test_argument_validation_null_optional_uses_default() -> None:
    """LLMs send null for optional arguments; that must mean "use the default", not None."""
    reg = ToolRegistry()

    @tool(description="Read a file", risk="safe", registry=reg)
    def read(file_path: str, max_bytes: int = 1000) -> str:
        return f"{file_path}:{max_bytes}"

    assert reg.validate_arguments("read", {"file_path": "a.txt", "max_bytes": None}) == {"file_path": "a.txt", "max_bytes": 1000}
    assert reg.execute("read", {"file_path": "a.txt", "max_bytes": None}) == "a.txt:1000"
