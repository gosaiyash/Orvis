"""Orvis as an MCP server.

Only ``mcp.server.exposed_tools`` are exposed. Dangerous tools refuse to start the
server; sensitive tools need ``mcp.server.allow_sensitive`` and still go through the
SafetyGate with source="mcp". Each MCP tool has the registry tool's signature and JSON
schema and only forwards to ToolExecutor.

stdout is the protocol channel in stdio mode: nothing on this path may print().
"""

from __future__ import annotations

import inspect
import typing
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.tools.base import Tool

from jarvis.core.config import JarvisConfig
from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import CallbackConfirmationHandler
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry
from jarvis.core.schemas import ToolDefinition

logger = get_logger("jarvis.mcp.server")


class McpServerConfigError(ValueError):
    """The exposed-tools configuration is unsafe or invalid."""


def deny_all_confirmation_handler() -> CallbackConfirmationHandler:
    """Used in stdio mode, where a console prompt would corrupt the protocol stream."""
    return CallbackConfirmationHandler(lambda *_args: False)


def select_exposed_tools(config: JarvisConfig, registry: ToolRegistry) -> list[ToolDefinition]:
    """Apply the exposure policy. Raises McpServerConfigError for unknown or dangerous tools."""
    server_cfg = config.mcp.server
    selected: list[ToolDefinition] = []
    for name in server_cfg.exposed_tools:
        tool_def = registry.get(name)
        if tool_def is None:
            raise McpServerConfigError(f"mcp.server.exposed_tools lists '{name}', which is not a registered tool.")
        if tool_def.risk == "dangerous":
            raise McpServerConfigError(
                f"Refusing to start the MCP server: '{name}' is a dangerous tool and can never be exposed."
            )
        if tool_def.risk == "sensitive" and name not in server_cfg.allow_sensitive:
            logger.warning(f"[MCP] Not exposing sensitive tool '{name}': it is not in mcp.server.allow_sensitive.")
            continue
        if tool_def.risk not in ("safe", "sensitive"):
            raise McpServerConfigError(f"Tool '{name}' has unknown risk level '{tool_def.risk}'.")
        selected.append(tool_def)
    return selected


def make_mcp_wrapper(tool_def: ToolDefinition, executor: ToolExecutor):
    """An async function with the registry tool's signature that only calls the executor."""
    func = tool_def.func
    hints = typing.get_type_hints(func)
    original = inspect.signature(func)
    params = [p.replace(annotation=hints.get(p.name, p.annotation)) for p in original.parameters.values()]

    async def wrapper(**kwargs: Any) -> str:
        res = await executor.aexecute(tool_def.name, kwargs, source="mcp")
        if not res.success:
            raise ToolError(res.error or f"Tool '{tool_def.name}' failed.")
        return res.to_content_string()

    wrapper.__name__ = tool_def.name
    wrapper.__doc__ = tool_def.description
    wrapper.__signature__ = original.replace(parameters=params, return_annotation=str)  # type: ignore[attr-defined]
    wrapper.__annotations__ = {**{p.name: p.annotation for p in params}, "return": str}
    return wrapper


def build_server(
    config: JarvisConfig,
    registry: ToolRegistry,
    executor: ToolExecutor,
    *,
    host: str | None = None,
    port: int | None = None,
) -> FastMCP:
    tools: list[Tool] = []
    for tool_def in select_exposed_tools(config, registry):
        tool = Tool.from_function(
            make_mcp_wrapper(tool_def, executor),
            name=tool_def.name,
            description=tool_def.description,
            structured_output=False,
        )
        # Advertise exactly the registry's JSON schema (FastMCP's arguments model still validates input).
        tool.parameters = tool_def.parameters_schema
        tools.append(tool)

    server = FastMCP(
        "orvis",
        instructions="Orvis desktop assistant tools. Every call passes the Orvis safety gate.",
        tools=tools,
        host=host or config.mcp.server.host,
        port=port or config.mcp.server.port,
        log_level="WARNING",
    )
    logger.info(f"[MCP] Server ready with tools: {[t.name for t in tools]}")
    return server
