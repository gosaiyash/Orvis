"""Central LLM Agent Loop for Jarvis.

Orchestrates multi-step reasoning, tool discovery, schema validation,
safety gate evaluation, tool execution with bounded timeouts, and neutral history tracking.
"""

from __future__ import annotations

import time

from pydantic import BaseModel, Field

from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import SafetyGate
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry, default_registry
from jarvis.llm.failover import FailoverLLM
from jarvis.llm.messages import (
    GenerationSettings,
    LLMMessage,
    Role,
)

logger = get_logger("jarvis.agent")

DEFAULT_SYSTEM_PROMPT = (
    "You are Jarvis, a secure, helpful desktop AI assistant. "
    "Execute real actions through your registered tools. "
    "Always rely on tools for accurate time, date, calculations, and application management. "
    "Answer concisely and informatively once tool outputs are received."
)


class AgentResult(BaseModel):
    """Normalized final result of an agent interaction."""

    final_text: str
    messages: list[LLMMessage]
    steps_taken: int
    completed: bool
    total_latency_ms: float = 0.0
    tool_calls_count: int = 0
    tools_used: list[str] = Field(default_factory=list)


class AgentLoop:
    """Core autonomous agent loop with multi-step tool chaining and safety controls."""

    def __init__(
        self,
        llm: FailoverLLM,
        registry: ToolRegistry | None = None,
        gate: SafetyGate | None = None,
        max_steps: int = 6,
        per_tool_timeout_seconds: float = 10.0,
        total_timeout_seconds: float = 60.0,
        executor: ToolExecutor | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry or default_registry
        self.gate = gate or SafetyGate(safe_only_mode=True)
        self.max_steps = max_steps
        self.per_tool_timeout_seconds = per_tool_timeout_seconds
        self.total_timeout_seconds = total_timeout_seconds
        # All tool runs (validation, gate, timeout, audit) go through the shared executor.
        self.executor = executor or ToolExecutor(
            registry=self.registry,
            gate=self.gate,
            per_tool_timeout_seconds=per_tool_timeout_seconds,
        )

    async def run(
        self,
        user_query: str,
        conversation_history: list[LLMMessage] | None = None,
        system_prompt: str | None = None,
        interaction_id: str | None = None,
    ) -> AgentResult:
        """Execute the agent loop for a user query."""
        import uuid
        session_id = interaction_id or str(uuid.uuid4())
        start_time = time.perf_counter()
        deadline = time.time() + self.total_timeout_seconds

        # Build initial conversation context
        messages: list[LLMMessage] = list(conversation_history or [])
        if not messages or messages[0].role != Role.SYSTEM:
            messages.insert(0, LLMMessage.system(system_prompt or DEFAULT_SYSTEM_PROMPT))

        messages.append(LLMMessage.user(user_query))

        tools_used: list[str] = []
        total_tool_calls = 0

        for step in range(self.max_steps):
            if time.time() > deadline:
                latency = (time.perf_counter() - start_time) * 1000.0
                logger.warning(f"[AGENT] Total agent deadline of {self.total_timeout_seconds}s exceeded.")
                return AgentResult(
                    final_text="Agent exceeded total execution timeout.",
                    messages=messages,
                    steps_taken=step,
                    completed=False,
                    total_latency_ms=round(latency, 2),
                    tool_calls_count=total_tool_calls,
                    tools_used=tools_used,
                )

            # Get available tools
            available_tools = self.registry.list_tools()

            # Request next action from the LLM provider
            response = await self.llm.generate(
                messages=messages,
                tools=available_tools,
            )

            # Record model response into conversation state
            messages.append(response.message)

            # If no tool calls were requested, the model provided its final response
            if not response.has_tool_calls():
                latency = (time.perf_counter() - start_time) * 1000.0
                return AgentResult(
                    final_text=response.message.content or "",
                    messages=messages,
                    steps_taken=step + 1,
                    completed=True,
                    total_latency_ms=round(latency, 2),
                    tool_calls_count=total_tool_calls,
                    tools_used=tools_used,
                )

            # Process requested tool calls
            assert response.message.tool_calls is not None
            for tc in response.message.tool_calls:
                total_tool_calls += 1
                tools_used.append(tc.name)
                logger.info(f"[AGENT Step {step+1}] Requested tool call '{tc.name}' (id={tc.id}).")

                # Validation, Safety Gate, bounded timeout and audit all happen in the executor.
                tool_res = await self.executor.aexecute(
                    tc.name,
                    tc.arguments,
                    source="agent",
                    interaction_id=session_id,
                    call_id=tc.id,
                )
                if not tool_res.success:
                    logger.warning(f"[AGENT] Tool '{tc.name}' did not run successfully: {tool_res.error}")

                # Append tool observation to conversation
                messages.append(LLMMessage.tool_result(tool_res))

        # Max steps reached
        latency = (time.perf_counter() - start_time) * 1000.0
        return AgentResult(
            final_text="Agent reached maximum tool step limit without completing the task.",
            messages=messages,
            steps_taken=self.max_steps,
            completed=False,
            total_latency_ms=round(latency, 2),
            tool_calls_count=total_tool_calls,
            tools_used=tools_used,
        )
