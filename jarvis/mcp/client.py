"""Load allowlisted tools from external MCP servers into the Orvis tool registry.

Each allowed tool becomes ``mcp_<server>_<tool>`` with the server's configured risk
(default sensitive) and an async ``func``. It is called only through ToolExecutor, so
validation, the SafetyGate, the timeout and the audit log apply. Results are wrapped as
``<mcp_result server=".." tool="..">...</mcp_result>`` (untrusted data) and truncated.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any, Callable

from jarvis.core.config import JarvisConfig, McpClientServerEntry
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry
from jarvis.core.schemas import ToolDefinition

logger = get_logger("jarvis.mcp.client")

TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def mcp_tool_name(server: str, tool: str) -> str:
    """Registry name for an MCP tool. Raises ValueError if it is not a valid tool name."""
    name = f"mcp_{server}_{tool}"
    if not TOOL_NAME_RE.match(name):
        raise ValueError(f"MCP tool name '{name}' must match {TOOL_NAME_RE.pattern}")
    return name


def connection_for(entry: McpClientServerEntry) -> dict[str, Any]:
    if entry.transport == "stdio":
        conn: dict[str, Any] = {"transport": "stdio", "command": entry.command, "args": list(entry.args)}
        if entry.env:
            conn["env"] = dict(entry.env)
        return conn
    return {"transport": "streamable_http", "url": entry.url}


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(json.dumps(block, default=str))
        return "\n".join(parts)
    return json.dumps(content, default=str)


def wrap_mcp_result(server: str, tool: str, text: str, max_chars: int) -> str:
    body = text if len(text) <= max_chars else text[:max_chars].rstrip() + " ...[truncated]"
    body = body.replace("</mcp_result", "&lt;/mcp_result")  # the content cannot close the tag early
    return (
        f'<mcp_result server="{html.escape(server, quote=True)}" tool="{html.escape(tool, quote=True)}">'
        f"{body}</mcp_result>"
    )


def _make_func(lc_tool: Any, server: str, tool: str, max_chars: int) -> Callable[..., Any]:
    async def call_mcp_tool(**kwargs: Any) -> str:
        output = await lc_tool.ainvoke(kwargs)
        return wrap_mcp_result(server, tool, _content_text(output), max_chars)

    call_mcp_tool.__name__ = f"mcp_{server}_{tool}"
    return call_mcp_tool


def _schema_of(lc_tool: Any) -> dict[str, Any]:
    schema = lc_tool.args_schema
    if not isinstance(schema, dict):
        schema = schema.model_json_schema()
    schema = dict(schema)
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


async def load_mcp_tools(
    config: JarvisConfig,
    registry: ToolRegistry,
    *,
    client_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> list[str]:
    """Register allowlisted tools from every enabled MCP server. Returns the registered names.

    A server that fails to start or list its tools is logged and skipped.
    """
    if client_factory is None:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        client_factory = MultiServerMCPClient

    client_cfg = config.mcp.client
    registered: list[str] = []
    for server, entry in client_cfg.servers.items():
        if not entry.enabled:
            continue
        try:
            client = client_factory({server: connection_for(entry)})
            tools = await client.get_tools(server_name=server)
        except Exception as exc:
            logger.error(f"[MCP] Could not load tools from server '{server}': {exc}. Continuing without them.")
            continue

        available = {t.name: t for t in tools}
        for tool in entry.allowed_tools:
            lc_tool = available.get(tool)
            if lc_tool is None:
                logger.warning(f"[MCP] Server '{server}' has no tool '{tool}' (listed in allowed_tools).")
                continue
            try:
                name = mcp_tool_name(server, tool)
            except ValueError as exc:
                logger.error(f"[MCP] Skipping tool: {exc}")
                continue
            registry.register(
                ToolDefinition(
                    name=name,
                    description=f"[MCP server '{server}'] {lc_tool.description or tool}",
                    risk=entry.risk,
                    parameters_schema=_schema_of(lc_tool),
                    func=_make_func(lc_tool, server, tool, client_cfg.result_max_chars),
                )
            )
            registered.append(name)
        ignored = sorted(set(available) - set(entry.allowed_tools))
        if ignored:
            logger.info(f"[MCP] Server '{server}': not loading unlisted tools {ignored}.")
    return registered
