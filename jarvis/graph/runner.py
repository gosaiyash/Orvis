"""OrvisRunner: run one conversation turn through the Orvis graph."""

from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from jarvis.core.config import GraphConfig, JarvisConfig
from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import SafetyGate
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry, default_registry
from jarvis.graph.builder import build_orvis_graph, text_of
from jarvis.graph.state import new_turn_input

logger = get_logger("jarvis.graph.runner")

STEP_LIMIT_TEXT = "Agent reached maximum tool step limit without completing the task."
TIMEOUT_TEXT = "Agent exceeded total execution timeout."
INVALID_TOOL_CALL_TEXT = "The model produced a tool call with invalid arguments and no answer."


class TurnResult(BaseModel):
    """Outcome of one turn."""

    final_text: str
    layer_used: str
    tool_name: str | None = None
    tools_used: list[str] = Field(default_factory=list)
    steps: int = 0
    latency_ms: float = 0.0
    completed: bool = True


class OrvisRunner:
    """Runs turns through a compiled Orvis graph with step and time limits."""

    def __init__(self, graph: Any, graph_config: GraphConfig) -> None:
        self.graph = graph
        self.graph_config = graph_config

    @property
    def recursion_limit(self) -> int:
        return 2 * self.graph_config.max_steps + 4

    async def ask(self, text: str, thread_id: str, source: str = "user") -> TurnResult:
        interaction_id = str(uuid.uuid4())
        config = {
            "configurable": {"thread_id": thread_id, "interaction_id": interaction_id},
            "recursion_limit": self.recursion_limit,
        }
        start = time.perf_counter()
        failure_text: str | None = None
        try:
            state = await asyncio.wait_for(
                self.graph.ainvoke(new_turn_input(text, source=source, interaction_id=interaction_id), config),
                timeout=self.graph_config.total_timeout_seconds,
            )
        except GraphRecursionError:
            logger.warning(f"[GRAPH] Step limit reached on thread '{thread_id}'.")
            failure_text = STEP_LIMIT_TEXT
        except (asyncio.TimeoutError, TimeoutError):
            logger.warning(f"[GRAPH] Total timeout of {self.graph_config.total_timeout_seconds}s exceeded.")
            failure_text = TIMEOUT_TEXT
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if failure_text is not None:
            # Read what the checkpoint holds for this turn so the result still reports layer and tools.
            snapshot = await self.graph.aget_state(config)
            values = snapshot.values or {}
            return TurnResult(
                final_text=failure_text,
                layer_used=values.get("layer") or "llm_agent",
                tool_name=values.get("tool_name"),
                tools_used=list(values.get("tools_used") or []),
                steps=values.get("steps") or 0,
                latency_ms=latency_ms,
                completed=False,
            )

        last = state["messages"][-1]
        final_text = text_of(last)
        if isinstance(last, AIMessage) and not final_text and last.invalid_tool_calls:
            final_text = INVALID_TOOL_CALL_TEXT
        return TurnResult(
            final_text=final_text,
            layer_used=state.get("layer") or "fallback",
            tool_name=state.get("tool_name"),
            tools_used=list(state.get("tools_used") or []),
            steps=state.get("steps") or 0,
            latency_ms=latency_ms,
            completed=True,
        )


@asynccontextmanager
async def open_runner(
    cfg: JarvisConfig,
    *,
    gate: SafetyGate,
    llm: Any | None = None,
    registry: ToolRegistry | None = None,
    checkpointer: Any | None = None,
) -> AsyncIterator[OrvisRunner]:
    """Build an OrvisRunner for the app, with an AsyncSqliteSaver at graph.checkpoint_path.

    Pass ``checkpointer`` to use another saver (tests use InMemorySaver).
    """
    registry = registry or default_registry
    executor = ToolExecutor(registry=registry, gate=gate)

    def make(saver: Any) -> OrvisRunner:
        graph = build_orvis_graph(
            registry=registry, executor=executor, graph_config=cfg.graph, llm=llm, checkpointer=saver
        )
        return OrvisRunner(graph, cfg.graph)

    if checkpointer is not None:
        yield make(checkpointer)
        return

    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db_path = Path(cfg.graph.checkpoint_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
        yield make(saver)


class BackgroundRunner:
    """Owns one event loop in a daemon thread and an OrvisRunner opened on it.

    For sync callers such as the Qt worker threads. The AsyncSqliteSaver connection is
    bound to the loop that opened it, so every turn must run on that same loop.
    """

    def __init__(self, cfg: JarvisConfig, *, gate: SafetyGate, llm: Any | None = None,
                 registry: ToolRegistry | None = None, checkpointer: Any | None = None) -> None:
        import threading

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="orvis-graph-loop", daemon=True)
        self._thread.start()
        self._cm = open_runner(cfg, gate=gate, llm=llm, registry=registry, checkpointer=checkpointer)
        self.runner: OrvisRunner = asyncio.run_coroutine_threadsafe(self._cm.__aenter__(), self._loop).result()

    def ask(self, text: str, thread_id: str, source: str = "user") -> TurnResult:
        return asyncio.run_coroutine_threadsafe(self.runner.ask(text, thread_id, source), self._loop).result()

    def close(self) -> None:
        try:
            asyncio.run_coroutine_threadsafe(self._cm.__aexit__(None, None, None), self._loop).result(timeout=10)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5)
