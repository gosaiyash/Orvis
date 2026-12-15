"""Tests for the Orvis LangGraph orchestration. The LLM is a scripted FailoverLLM stand-in
driven through the real JarvisChatModel; no network, providers or GPU."""

from __future__ import annotations

import asyncio
import itertools
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from jarvis.core.audit import AuditLogger
from jarvis.core.config import GraphConfig
from jarvis.core.executor import ToolExecutor
from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.registry import ToolRegistry, tool
from jarvis.core.semantic_router import SemanticRouter, SemanticToolRetriever
from jarvis.graph.builder import build_orvis_graph, build_prompt_messages, drop_unanswered_tool_calls
from jarvis.graph.runner import STEP_LIMIT_TEXT, TIMEOUT_TEXT, OrvisRunner
from jarvis.lc.prompts import SYSTEM_PROMPT
from jarvis.llm.messages import LLMMessage, LLMResponse, ToolCall

_ids = itertools.count(1)


def say(text: str) -> LLMResponse:
    return LLMResponse(message=LLMMessage.assistant(text), finish_reason="stop", provider="ollama", model="qwen2.5:3b")


def call(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(
        message=LLMMessage.assistant(None, tool_calls=[ToolCall(id=f"call_{next(_ids)}", name=name, arguments=args)]),
        finish_reason="tool_calls",
    )


def scripted_llm(*responses: LLMResponse) -> MagicMock:
    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=list(responses))
    return llm


@pytest.fixture
def ran() -> list[str]:
    return []


@pytest.fixture
def registry(ran: list[str]) -> ToolRegistry:
    reg = ToolRegistry()

    @tool(description="Get the current system clock time", risk="safe", registry=reg)
    def get_time() -> str:
        ran.append("get_time")
        return "The current time is 10:00 AM."

    @tool(description="Find files in the workspace matching a glob pattern", risk="safe", registry=reg)
    def find_file(pattern: str) -> list:
        ran.append("find_file")
        return ["workspace/plan.txt"]

    @tool(description="Read the text content of a workspace file", risk="safe", registry=reg)
    def read_file(path: str) -> str:
        ran.append("read_file")
        return f"<contents of {path}>: launch on Friday"

    @tool(description="Save a text note to the notes directory", risk="sensitive", registry=reg)
    def write_note(title: str, content: str) -> str:
        ran.append("write_note")
        return f"Note '{title}' saved."

    return reg


class Harness:
    def __init__(self, registry: ToolRegistry, tmp_path: Path, llm: Any, *, approve: bool = False,
                 semantic: bool = False, checkpointer: Any = None, **graph_kwargs: Any) -> None:
        self.callback = MagicMock(return_value=approve)
        gate = SafetyGate(
            confirmation_handler=CallbackConfirmationHandler(self.callback),
            audit_logger=AuditLogger(tmp_path / "audit.log"),
        )
        self.executor = ToolExecutor(registry=registry, gate=gate)
        self.graph_config = GraphConfig(**graph_kwargs)
        self.graph = build_orvis_graph(
            registry=registry,
            executor=self.executor,
            graph_config=self.graph_config,
            llm=llm,
            semantic_router=SemanticRouter(retriever=SemanticToolRetriever(registry=registry), enabled=semantic),
            checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
        )
        self.runner = OrvisRunner(self.graph, self.graph_config)


def sent_messages(llm: MagicMock, call_index: int) -> list[LLMMessage]:
    return llm.generate.call_args_list[call_index].kwargs["messages"]


def sent_tool_names(llm: MagicMock, call_index: int) -> list[str]:
    return [t.name for t in llm.generate.call_args_list[call_index].kwargs["tools"] or []]


# --------------------------------------------------------------------------- fast paths
@pytest.mark.asyncio
async def test_rule_hit_never_calls_llm(registry, tmp_path, ran) -> None:
    llm = scripted_llm()
    h = Harness(registry, tmp_path, llm)

    res = await h.runner.ask("What time is it?", thread_id="t1")

    assert res.layer_used == "rule_router"
    assert res.tool_name == "get_time"
    assert res.final_text == "The current time is 10:00 AM."
    assert res.completed is True
    llm.generate.assert_not_called()
    assert ran == ["get_time"]


@pytest.mark.asyncio
async def test_semantic_hit(registry, tmp_path, ran) -> None:
    llm = scripted_llm()
    h = Harness(registry, tmp_path, llm, semantic=True)

    res = await h.runner.ask("display current system clock", thread_id="t1")

    assert res.layer_used == "semantic_router"
    assert res.tool_name == "get_time"
    assert res.final_text == "The current time is 10:00 AM."
    llm.generate.assert_not_called()


@pytest.mark.asyncio
async def test_no_llm_gives_fallback(registry, tmp_path) -> None:
    h = Harness(registry, tmp_path, llm=None)
    res = await h.runner.ask("tell me a story about dragons", thread_id="t1")
    assert res.layer_used == "fallback"
    assert "Could not resolve query" in res.final_text


# --------------------------------------------------------------------------- agent path
@pytest.mark.asyncio
async def test_agent_with_one_tool(registry, tmp_path, ran) -> None:
    llm = scripted_llm(call("get_time"), say("It's 10 AM."))
    h = Harness(registry, tmp_path, llm)

    res = await h.runner.ask("is it morning yet in my timezone", thread_id="t1")

    assert res.layer_used == "llm_agent"
    assert res.final_text == "It's 10 AM."
    assert res.tools_used == ["get_time"]
    assert res.steps == 2
    assert ran == ["get_time"]
    first = sent_messages(llm, 0)
    assert first[0].role == "system" and first[0].content == SYSTEM_PROMPT
    assert first[-1].content == "is it morning yet in my timezone"
    assert "get_time" in sent_tool_names(llm, 0)  # always_tools
    second = sent_messages(llm, 1)
    assert second[-1].role == "tool"
    assert second[-1].content == "The current time is 10:00 AM."


@pytest.mark.asyncio
async def test_two_step_chain_find_then_read(registry, tmp_path, ran) -> None:
    llm = scripted_llm(
        call("find_file", pattern="plan*"),
        call("read_file", path="workspace/plan.txt"),
        say("The plan says launch on Friday."),
    )
    h = Harness(registry, tmp_path, llm)

    res = await h.runner.ask("what does my plan file say about the launch", thread_id="t1")

    assert res.final_text == "The plan says launch on Friday."
    assert res.tools_used == ["find_file", "read_file"]
    assert res.steps == 3
    assert ran == ["find_file", "read_file"]
    assert '["workspace/plan.txt"]' in sent_messages(llm, 1)[-1].content


@pytest.mark.asyncio
async def test_tool_selection_top_k_plus_always_tools(registry, tmp_path) -> None:
    llm = scripted_llm(say("ok"))
    h = Harness(registry, tmp_path, llm, max_tools=1, always_tools=["get_time", "not_registered"])

    await h.runner.ask("read the text content of a file please", thread_id="t1")

    names = sent_tool_names(llm, 0)
    assert names == ["read_file", "get_time"]


@pytest.mark.asyncio
@pytest.mark.parametrize("approve", [True, False])
async def test_sensitive_tool_in_agent_path_asks_handler(registry, tmp_path, ran, approve) -> None:
    llm = scripted_llm(call("write_note", title="groceries", content="milk"), say("Done."))
    h = Harness(registry, tmp_path, llm, approve=approve)

    res = await h.runner.ask("please jot down groceries: milk", thread_id="t1")

    h.callback.assert_called_once()
    assert h.callback.call_args.args[0] == "write_note"
    tool_reply = sent_messages(llm, 1)[-1].content
    if approve:
        assert ran == ["write_note"]
        assert tool_reply == "Note 'groceries' saved."
    else:
        assert ran == []
        assert tool_reply.startswith("Error: Safety Gate")
    assert res.final_text == "Done."


@pytest.mark.asyncio
async def test_unselected_but_registered_tool_still_gated(registry, tmp_path, ran) -> None:
    """The LLM sees a subset, but tools_node can run any registered tool - through the gate."""
    llm = scripted_llm(call("write_note", title="x", content="y"), say("ok"))
    h = Harness(registry, tmp_path, llm, max_tools=1, always_tools=[])
    await h.runner.ask("what's the clock showing now", thread_id="t1")
    assert "write_note" not in sent_tool_names(llm, 0)
    h.callback.assert_called_once()
    assert ran == []


# --------------------------------------------------------------------------- limits
@pytest.mark.asyncio
async def test_step_limit_is_graceful_and_thread_recovers(registry, tmp_path) -> None:
    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=lambda **_: call("get_time"))
    h = Harness(registry, tmp_path, llm, max_steps=2)

    res = await h.runner.ask("loop forever please", thread_id="t1")

    assert res.completed is False
    assert res.final_text == STEP_LIMIT_TEXT
    assert res.layer_used == "llm_agent"

    llm.generate = AsyncMock(return_value=say("recovered"))
    res2 = await h.runner.ask("and now just answer", thread_id="t1")
    assert res2.final_text == "recovered"
    history = sent_messages(llm, 0)
    # No assistant tool call is left without its tool result.
    answered = {m.tool_call_id for m in history if m.role == "tool"}
    for m in history:
        for tc in m.tool_calls or []:
            assert tc.id in answered


@pytest.mark.asyncio
async def test_total_timeout_is_graceful(registry, tmp_path) -> None:
    async def slow(**_: Any) -> LLMResponse:
        await asyncio.sleep(5)
        return say("too late")

    llm = MagicMock()
    llm.generate = AsyncMock(side_effect=slow)
    h = Harness(registry, tmp_path, llm, total_timeout_seconds=0.2)

    res = await h.runner.ask("think very hard about this", thread_id="t1")

    assert res.completed is False
    assert res.final_text == TIMEOUT_TEXT


# --------------------------------------------------------------------------- memory
@pytest.mark.asyncio
async def test_same_thread_remembers_other_thread_does_not(registry, tmp_path) -> None:
    llm = scripted_llm(say("Nice to meet you, Yash."), say("Your name is Yash."), say("I don't know."))
    h = Harness(registry, tmp_path, llm)

    await h.runner.ask("my name is Yash", thread_id="a")
    await h.runner.ask("what is my name", thread_id="a")
    await h.runner.ask("what is my name", thread_id="b")

    same_thread = [m.content for m in sent_messages(llm, 1)]
    assert "my name is Yash" in same_thread
    assert "Nice to meet you, Yash." in same_thread
    other_thread = [m.content for m in sent_messages(llm, 2)]
    assert "my name is Yash" not in other_thread


@pytest.mark.asyncio
async def test_per_turn_state_is_reset(registry, tmp_path) -> None:
    llm = scripted_llm(call("get_time"), say("10 AM"), say("hello"))
    h = Harness(registry, tmp_path, llm)
    await h.runner.ask("is it morning yet in my timezone", thread_id="a")
    res = await h.runner.ask("just say hello", thread_id="a")
    assert res.tools_used == []
    assert res.steps == 1
    assert res.tool_name is None


@pytest.mark.asyncio
async def test_sqlite_checkpoint_reloads(registry, tmp_path) -> None:
    db = tmp_path / "checkpoints.db"
    llm1 = scripted_llm(say("Noted: blue."))
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        h1 = Harness(registry, tmp_path, llm1, checkpointer=saver)
        await h1.runner.ask("my favourite colour is blue", thread_id="persist")

    llm2 = scripted_llm(say("Blue."))
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        h2 = Harness(registry, tmp_path, llm2, checkpointer=saver)
        res = await h2.runner.ask("what is my favourite colour", thread_id="persist")

    assert res.final_text == "Blue."
    contents = [m.content for m in sent_messages(llm2, 0)]
    assert "my favourite colour is blue" in contents
    assert "Noted: blue." in contents


# --------------------------------------------------------------------------- history helpers
def test_build_prompt_messages_trims_to_last_messages() -> None:
    history = []
    for i in range(10):
        history += [HumanMessage(content=f"q{i}"), AIMessage(content=f"a{i}")]
    history.append(HumanMessage(content="current"))

    prompt = build_prompt_messages(history, history_max_messages=4)

    assert isinstance(prompt[0], SystemMessage)
    assert isinstance(prompt[1], HumanMessage)  # starts on a human turn
    assert [m.content for m in prompt[1:]] == ["q9", "a9", "current"]


def test_build_prompt_messages_keeps_oversized_current_turn() -> None:
    turn = [HumanMessage(content="current")]
    for i in range(5):
        tc = {"name": "get_time", "args": {}, "id": f"c{i}", "type": "tool_call"}
        turn += [AIMessage(content="", tool_calls=[tc]), ToolMessage(content="t", tool_call_id=f"c{i}")]
    prompt = build_prompt_messages([HumanMessage(content="old"), AIMessage(content="x"), *turn], history_max_messages=3)
    assert prompt[1].content == "current"
    assert len(prompt) == 1 + len(turn)


def test_drop_unanswered_tool_calls() -> None:
    answered = AIMessage(content="", tool_calls=[{"name": "a", "args": {}, "id": "1", "type": "tool_call"}])
    dangling = AIMessage(content="", tool_calls=[{"name": "b", "args": {}, "id": "2", "type": "tool_call"}])
    msgs = [HumanMessage(content="hi"), answered, ToolMessage(content="ok", tool_call_id="1"), dangling]
    assert drop_unanswered_tool_calls(msgs) == msgs[:3]
