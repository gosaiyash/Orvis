"""LangChain chat model that wraps FailoverLLM.

FailoverLLM stays the only code that talks to LLM providers (failover order,
retries, circuit breaker, error classes). This adapter only converts messages and
tool schemas between LangChain and the neutral jarvis.llm.messages types.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
from typing import Any, Sequence

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.tool import invalid_tool_call, tool_call
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict

from jarvis.core.schemas import ToolDefinition
from jarvis.llm.messages import (
    GenerationSettings,
    LLMMessage,
    LLMResponse,
    Role,
    ToolCall,
)

RAW_ARGS_KEY = "__raw_unparsed__"


# --------------------------------------------------------------------------- message mapping
def _content_text(content: Any) -> str:
    """Flatten LangChain message content (str or list of blocks) into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def to_llm_message(message: BaseMessage) -> LLMMessage:
    """Convert one LangChain message to the neutral LLMMessage."""
    if isinstance(message, SystemMessage):
        return LLMMessage.system(_content_text(message.content))
    if isinstance(message, HumanMessage):
        return LLMMessage.user(_content_text(message.content))
    if isinstance(message, AIMessage):
        calls = [ToolCall(id=tc.get("id") or "", name=tc["name"], arguments=dict(tc.get("args") or {}))
                 for tc in message.tool_calls]
        # Keep unparseable calls in history in the same shape providers produced them.
        calls += [ToolCall(id=tc.get("id") or "", name=tc.get("name") or "", arguments={RAW_ARGS_KEY: tc.get("args") or ""})
                  for tc in message.invalid_tool_calls]
        text = _content_text(message.content)
        return LLMMessage.assistant(text or None, tool_calls=calls or None)
    if isinstance(message, ToolMessage):
        return LLMMessage(
            role=Role.TOOL,
            content=_content_text(message.content),
            tool_call_id=message.tool_call_id,
            name=message.name,
        )
    raise TypeError(f"Unsupported message type for JarvisChatModel: {type(message).__name__}")


def to_llm_messages(messages: Sequence[BaseMessage]) -> list[LLMMessage]:
    return [to_llm_message(m) for m in messages]


def to_lc_message(message: LLMMessage) -> BaseMessage:
    """Convert one neutral LLMMessage to a LangChain message."""
    role = message.role
    content = message.content or ""
    if role == Role.SYSTEM:
        return SystemMessage(content=content)
    if role == Role.USER:
        return HumanMessage(content=content)
    if role == Role.TOOL:
        return ToolMessage(content=content, tool_call_id=message.tool_call_id or "", name=message.name)
    if role == Role.ASSISTANT:
        valid, invalid = [], []
        for tc in message.tool_calls or []:
            if RAW_ARGS_KEY in tc.arguments:
                raw = tc.arguments[RAW_ARGS_KEY]
                invalid.append(
                    invalid_tool_call(
                        name=tc.name,
                        args=raw if isinstance(raw, str) else json.dumps(raw),
                        id=tc.id,
                        error="Tool call arguments are not valid JSON.",
                    )
                )
            else:
                valid.append(tool_call(name=tc.name, args=tc.arguments, id=tc.id))
        return AIMessage(content=content, tool_calls=valid, invalid_tool_calls=invalid)
    raise TypeError(f"Unsupported role: {role}")


def _schema_only_tools(tools: Sequence[dict[str, Any]] | None) -> list[ToolDefinition] | None:
    """Turn bound OpenAI-format tool dicts back into schema-only ToolDefinitions."""
    if not tools:
        return None
    defs: list[ToolDefinition] = []
    for t in tools:
        fn = t["function"]
        defs.append(
            ToolDefinition(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters_schema=fn.get("parameters") or {"type": "object", "properties": {}},
                func=None,
            )
        )
    return defs


def _to_ai_message(response: LLMResponse) -> AIMessage:
    ai = to_lc_message(response.message)
    assert isinstance(ai, AIMessage)
    ai.response_metadata = {
        "provider": response.provider,
        "model": response.model,
        "finish_reason": response.finish_reason,
    }
    if response.usage is not None:
        ai.usage_metadata = {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    return ai


# --------------------------------------------------------------------------- chat model
class JarvisChatModel(BaseChatModel):
    """LangChain chat model backed by FailoverLLM (or anything with the same ``generate``)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Object with ``async generate(messages, tools, settings) -> LLMResponse`` (normally FailoverLLM).
    llm: Any
    # Generation settings; None lets FailoverLLM use the configured defaults.
    settings: GenerationSettings | None = None

    @property
    def _llm_type(self) -> str:
        return "jarvis-failover"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"llm_type": self._llm_type, "execution_order": getattr(self.llm, "execution_order", None)}

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any],
        **kwargs: Any,
    ) -> Runnable:
        """Bind tools (LangChain tools, functions, pydantic models or OpenAI dicts) for tool calling.

        FailoverLLM has no tool_choice support, so a tool_choice kwarg is accepted but not used.
        """
        formatted = [convert_to_openai_tool(t) for t in tools]
        return self.bind(tools=formatted, **kwargs)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # stop sequences and tool_choice are not supported by FailoverLLM and are ignored.
        response: LLMResponse = await self.llm.generate(
            messages=to_llm_messages(messages),
            tools=_schema_only_tools(kwargs.get("tools")),
            settings=self.settings,
        )
        ai = _to_ai_message(response)
        return ChatResult(
            generations=[ChatGeneration(message=ai, generation_info={"finish_reason": response.finish_reason})],
            llm_output={"provider": response.provider, "model": response.model},
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Sync path: run _agenerate on a fresh event loop in a worker thread (never nests loops)."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis-lc") as pool:
            return pool.submit(asyncio.run, self._agenerate(messages, stop=stop, **kwargs)).result()
