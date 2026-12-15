"""Gated LangChain tools built from the Jarvis tool registry.

Each StructuredTool only forwards to ToolExecutor, so validation, the SafetyGate
(with the given source), the timeout and the audit log always apply. Errors and gate
refusals come back as "Error: ..." strings, never as exceptions.
"""

from __future__ import annotations

from typing import Any, Iterable

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from jarvis.core.executor import ExecutionSource, ToolExecutor
from jarvis.core.registry import ToolRegistry


def _interaction_id(config: RunnableConfig | None) -> str | None:
    if not config:
        return None
    value = (config.get("configurable") or {}).get("interaction_id")
    return str(value) if value else None


def _make_tool(name: str, description: str, schema: dict[str, Any], executor: ToolExecutor, source: ExecutionSource) -> StructuredTool:
    async def _arun(config: RunnableConfig, **kwargs: Any) -> str:
        res = await executor.aexecute(name, kwargs, source=source, interaction_id=_interaction_id(config))
        return res.to_content_string()

    def _run(config: RunnableConfig, **kwargs: Any) -> str:
        res = executor.execute(name, kwargs, source=source, interaction_id=_interaction_id(config))
        return res.to_content_string()

    return StructuredTool(
        name=name,
        description=description,
        args_schema=schema,
        func=_run,
        coroutine=_arun,
    )


def to_langchain_tools(
    registry: ToolRegistry,
    executor: ToolExecutor,
    *,
    source: ExecutionSource,
    names: Iterable[str] | None = None,
) -> list[StructuredTool]:
    """Build gated StructuredTools for every registered tool, or only for ``names``.

    Raises:
        KeyError: if a name in ``names`` is not registered.
    """
    if names is None:
        tool_defs = registry.list_tools()
    else:
        tool_defs = []
        for n in names:
            tool_def = registry.get(n)
            if tool_def is None:
                raise KeyError(f"Tool '{n}' is not registered.")
            tool_defs.append(tool_def)

    return [
        _make_tool(t.name, t.description, t.parameters_schema, executor, source)
        for t in tool_defs
    ]
