"""Unit tests for JarvisChatModel (LangChain adapter over FailoverLLM). No network or providers."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool as lc_tool

from jarvis.core.config import load_config
from jarvis.core.registry import ToolRegistry, tool
from jarvis.core.schemas import ToolDefinition
from jarvis.lc.chat_model import JarvisChatModel, to_lc_message, to_llm_message, to_llm_messages
from jarvis.llm.errors import NonRetryableError, ProviderUnavailableError
from jarvis.llm.failover import FailoverLLM
from jarvis.llm.messages import LLMMessage, LLMResponse, Role, ToolCall, UsageMetrics


def _scripted(*responses: LLMResponse | Exception) -> MagicMock:
    """A stand-in for FailoverLLM that returns scripted responses in order."""
    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=list(responses))
    return llm


def _text(content: str, **kw) -> LLMResponse:
    return LLMResponse(message=LLMMessage.assistant(content), finish_reason="stop", **kw)


# --------------------------------------------------------------------------- message mapping
@pytest.mark.parametrize(
    "message",
    [
        SystemMessage(content="You are Jarvis."),
        HumanMessage(content="What time is it?"),
        AIMessage(content="It is noon."),
        AIMessage(
            content="",
            tool_calls=[{"name": "get_time", "args": {"timezone": "UTC"}, "id": "call_1", "type": "tool_call"}],
        ),
        ToolMessage(content="12:00 PM", tool_call_id="call_1", name="get_time"),
    ],
)
def test_message_round_trip(message) -> None:
    back = to_lc_message(to_llm_message(message))
    assert type(back) is type(message)
    assert back.content == message.content
    if isinstance(message, AIMessage):
        assert back.tool_calls == message.tool_calls
    if isinstance(message, ToolMessage):
        assert back.tool_call_id == message.tool_call_id
        assert back.name == message.name


def test_lc_to_llm_roles_and_tool_calls() -> None:
    msgs = to_llm_messages(
        [
            SystemMessage(content="sys"),
            HumanMessage(content="hi"),
            AIMessage(content="", tool_calls=[{"name": "add", "args": {"a": 1}, "id": "c9", "type": "tool_call"}]),
            ToolMessage(content="2", tool_call_id="c9", name="add"),
        ]
    )
    assert [m.role for m in msgs] == ["system", "user", "assistant", "tool"]
    assert msgs[2].content is None
    assert msgs[2].tool_calls == [ToolCall(id="c9", name="add", arguments={"a": 1})]
    assert msgs[3].tool_call_id == "c9"
    assert msgs[3].name == "add"


def test_llm_to_lc_from_neutral_messages() -> None:
    ai = to_lc_message(
        LLMMessage.assistant("ok", tool_calls=[ToolCall(id="t1", name="calculator", arguments={"expression": "2+2"})])
    )
    assert isinstance(ai, AIMessage)
    assert ai.tool_calls == [{"name": "calculator", "args": {"expression": "2+2"}, "id": "t1", "type": "tool_call"}]
    tool_msg = to_lc_message(LLMMessage(role=Role.TOOL, content="4", tool_call_id="t1", name="calculator"))
    assert isinstance(tool_msg, ToolMessage)
    assert (tool_msg.content, tool_msg.tool_call_id, tool_msg.name) == ("4", "t1", "calculator")


def test_list_content_blocks_are_joined_as_text() -> None:
    msg = HumanMessage(content=[{"type": "text", "text": "Hello "}, "there", {"type": "image_url", "image_url": {"url": "x"}}])
    assert to_llm_message(msg).content == "Hello there"


def test_unparsed_arguments_become_invalid_tool_calls() -> None:
    raw_call = ToolCall.from_raw("bad_1", "calculator", "{not json")
    ai = to_lc_message(LLMMessage.assistant(None, tool_calls=[raw_call]))
    assert ai.tool_calls == []
    assert len(ai.invalid_tool_calls) == 1
    inv = ai.invalid_tool_calls[0]
    assert inv["name"] == "calculator"
    assert inv["args"] == "{not json"
    assert inv["id"] == "bad_1"
    assert "not valid JSON" in inv["error"]
    # ...and survives the trip back into neutral history unchanged
    assert to_llm_message(ai).tool_calls == [raw_call]


# --------------------------------------------------------------------------- generation
@pytest.mark.asyncio
async def test_agenerate_text_response_with_metadata() -> None:
    llm = _scripted(
        _text("Hello!", provider="ollama", model="qwen2.5:3b",
              usage=UsageMetrics(prompt_tokens=11, completion_tokens=3, total_tokens=14))
    )
    model = JarvisChatModel(llm=llm)

    ai = await model.ainvoke([SystemMessage(content="sys"), HumanMessage(content="hi")])

    assert model._llm_type == "jarvis-failover"
    assert isinstance(ai, AIMessage)
    assert ai.content == "Hello!"
    assert ai.response_metadata["provider"] == "ollama"
    assert ai.response_metadata["model"] == "qwen2.5:3b"
    assert ai.response_metadata["finish_reason"] == "stop"
    assert ai.usage_metadata == {"input_tokens": 11, "output_tokens": 3, "total_tokens": 14}
    sent = llm.generate.call_args.kwargs["messages"]
    assert [m.role for m in sent] == ["system", "user"]
    assert llm.generate.call_args.kwargs["tools"] is None


@pytest.mark.asyncio
async def test_tool_call_response_becomes_ai_tool_calls() -> None:
    llm = _scripted(
        LLMResponse(
            message=LLMMessage.assistant(None, tool_calls=[ToolCall(id="call_7", name="get_time", arguments={})]),
            finish_reason="tool_calls",
        )
    )
    ai = await JarvisChatModel(llm=llm).ainvoke("what time is it")
    assert ai.tool_calls == [{"name": "get_time", "args": {}, "id": "call_7", "type": "tool_call"}]
    assert ai.response_metadata["finish_reason"] == "tool_calls"
    assert ai.usage_metadata is None


@pytest.mark.asyncio
async def test_bind_tools_sends_schema_only_tool_definitions() -> None:
    reg = ToolRegistry()

    @tool(description="Add two integers", risk="safe", registry=reg)
    def add(a: int, b: int = 2) -> int:
        return a + b

    @lc_tool
    def shout(text: str) -> str:
        """Upper-case some text."""
        return text.upper()

    llm = _scripted(_text("done"))
    model = JarvisChatModel(llm=llm)
    registry_schema = reg.get("add").to_openai_schema()

    await model.bind_tools([registry_schema, shout]).ainvoke("add 1 and 2")

    sent_tools = llm.generate.call_args.kwargs["tools"]
    assert [t.name for t in sent_tools] == ["add", "shout"]
    assert all(isinstance(t, ToolDefinition) and t.func is None for t in sent_tools)
    assert sent_tools[0].description == "Add two integers"
    assert sent_tools[0].parameters_schema == reg.get("add").parameters_schema
    assert sent_tools[1].parameters_schema["properties"]["text"]["type"] == "string"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [ProviderUnavailableError("all providers down", provider="failover"), NonRetryableError("bad request", provider="openai")],
)
async def test_provider_errors_propagate_unchanged(error) -> None:
    model = JarvisChatModel(llm=_scripted(error))
    with pytest.raises(type(error)) as info:
        await model.ainvoke("hi")
    assert info.value is error


def test_sync_invoke_uses_worker_loop() -> None:
    model = JarvisChatModel(llm=_scripted(_text("sync ok")))
    assert model.invoke("hi").content == "sync ok"


@pytest.mark.asyncio
async def test_sync_invoke_inside_running_loop() -> None:
    model = JarvisChatModel(llm=_scripted(_text("nested ok")))
    assert model.invoke("hi").content == "nested ok"


@pytest.mark.asyncio
async def test_wraps_real_failover_llm_order() -> None:
    """The adapter drives the real FailoverLLM: primary fails, cloud fallback answers."""
    cfg = load_config("jarvis/config/settings.yaml")
    openai = MagicMock()
    openai.generate = AsyncMock(side_effect=ProviderUnavailableError("down", provider="openai"))
    openrouter = MagicMock()
    openrouter.generate = AsyncMock(return_value=_text("from openrouter", provider="openrouter"))
    ollama = MagicMock()
    failover = FailoverLLM(cfg, providers={"openai": openai, "openrouter": openrouter, "ollama": ollama})

    ai = await JarvisChatModel(llm=failover).ainvoke("hi")

    assert ai.content == "from openrouter"
    assert ai.response_metadata["provider"] == "openrouter"
    openai.generate.assert_called_once()
    ollama.generate.assert_not_called()
