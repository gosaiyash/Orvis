"""Build the Orvis LangGraph StateGraph.

START -> rule_node --done--> END
             | no match
         semantic_node --done--> END
             | no match
         agent_node <-------------+
             | tool calls         |
         tools_node --------------+
             | no tool calls
            END

Every tool run (rule, semantic, agent tools) goes through ToolExecutor and the SafetyGate.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from jarvis.core.config import GraphConfig
from jarvis.core.executor import ToolExecutor
from jarvis.core.logger import get_logger
from jarvis.core.registry import ToolRegistry
from jarvis.core.router import RuleRouter
from jarvis.core.semantic_router import SemanticRouter, SemanticToolRetriever
from jarvis.graph.state import OrvisState
from jarvis.lc.chat_model import JarvisChatModel
from jarvis.lc.prompts import SYSTEM_PROMPT
from jarvis.lc.tools import to_langchain_tools

logger = get_logger("jarvis.graph")

# Same budget and ~4 chars/token estimate as ConversationBuffer's defaults.
HISTORY_MAX_ESTIMATED_TOKENS = 4000

FALLBACK_TEXT = "Could not resolve query: '{query}'"


def text_of(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b if isinstance(b, str) else str(b.get("text", "")) for b in content if isinstance(b, (str, dict)))


def _estimate_tokens(message: BaseMessage) -> int:
    text = text_of(message)
    if isinstance(message, AIMessage) and message.tool_calls:
        text += json.dumps([tc["args"] for tc in message.tool_calls], default=str)
    return max(1, len(text) // 4)


# trim_messages token counters take the whole message list.
def _count_tokens(messages: list[BaseMessage]) -> int:
    return sum(_estimate_tokens(m) for m in messages)


def _count_messages(messages: list[BaseMessage]) -> int:
    return len(messages)


def last_human_text(messages: Sequence[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return text_of(m).strip()
    return ""


# Friendly replies when a fast-path tool returns an empty list.
EMPTY_RESULT_TEXT = {
    "list_reminders": "You have no reminders.",
    "find_file": "No matching files found.",
    "list_folder": "The folder is empty.",
    "recall": "I don't have any matching memories.",
    "search_documents": "No matching passages in your documents.",
}


def format_tool_result(tool_name: str | None, result: Any) -> str:
    """Readable text for a tool result answered directly by the rule or semantic tier."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return "\n".join(f"{k}: {v}" for k, v in result.items() if v not in (None, "", [], {}))
    if isinstance(result, (list, tuple)):
        if not result:
            return EMPTY_RESULT_TEXT.get(tool_name or "", "Nothing found.")
        lines = []
        for item in result:
            if isinstance(item, dict):
                item = ", ".join(f"{k}: {v}" for k, v in item.items() if v not in (None, "", [], {}))
            lines.append(f"- {item}")
        return "\n".join(lines)
    return str(result)


def drop_unanswered_tool_calls(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Remove AI tool-call messages whose results are missing, and orphan tool results.

    A turn stopped by the step limit or the timeout can leave an AIMessage with tool
    calls but no ToolMessages in the checkpoint; providers reject such histories.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    kept: list[BaseMessage] = []
    kept_call_ids: set[str] = set()
    for m in messages:
        if isinstance(m, AIMessage) and m.tool_calls:
            ids = {tc.get("id") for tc in m.tool_calls}
            if not ids <= answered:
                continue
            kept_call_ids |= ids
        if isinstance(m, ToolMessage) and m.tool_call_id not in kept_call_ids:
            continue
        kept.append(m)
    return kept


_NAME_STATEMENT = re.compile(
    r"\b(?:my name is|my name's|call me|i am called|i'm called)\s+(?!not\b)"
    r"([A-Za-z][A-Za-z'.-]*(?:\s+(?!and\b|but\b)[A-Za-z][A-Za-z'.-]*){0,3})",
    re.IGNORECASE,
)


def latest_stated_name(messages: Sequence[BaseMessage]) -> str | None:
    """The most recent name the user gave in this thread ("my name is ...", "call me ..."), if any."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            found = _NAME_STATEMENT.findall(text_of(m))
            if found:
                return found[-1].strip().rstrip(".'-") or None
    return None


def is_name_statement(text: str) -> bool:
    """True for messages that only tell Orvis the user's name (no question), e.g. "no, my name is Gosai Yash"."""
    return bool(_NAME_STATEMENT.search(text)) and "?" not in text


def fill_missing_query_args(message: AIMessage, user_text: str, registry: ToolRegistry) -> AIMessage:
    """Small models sometimes call a search tool with no arguments. For tools whose only required
    argument is ``query``, use the user's message as the query instead of failing validation."""
    if not message.tool_calls or not user_text:
        return message
    calls, changed = [], False
    for tc in message.tool_calls:
        tool_def = registry.get(tc["name"])
        args = tc.get("args") or {}
        if tool_def is not None and tool_def.parameters_schema.get("required") == ["query"] \
                and not str(args.get("query", "")).strip():
            logger.info(f"[GRAPH] '{tc['name']}' was called without a query; using the user's message.")
            tc = {**tc, "args": {**args, "query": user_text}}
            changed = True
        calls.append(tc)
    return message.model_copy(update={"tool_calls": calls}) if changed else message


def build_prompt_messages(messages: Sequence[BaseMessage], history_max_messages: int) -> list[BaseMessage]:
    """System prompt + trimmed history. The current turn (from the last human message) is always kept."""
    history = drop_unanswered_tool_calls(messages)
    candidates: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT), *history]
    trimmed = trim_messages(
        candidates,
        strategy="last",
        start_on="human",
        include_system=True,
        token_counter=_count_tokens,
        max_tokens=HISTORY_MAX_ESTIMATED_TOKENS,
    )
    trimmed = trim_messages(
        trimmed,
        strategy="last",
        start_on="human",
        include_system=True,
        token_counter=_count_messages,
        max_tokens=history_max_messages + 1,  # +1 for the system message
    )
    last_human = max((i for i, m in enumerate(history) if isinstance(m, HumanMessage)), default=None)
    if last_human is not None and not any(m is history[last_human] for m in trimmed):
        # The current turn alone is over budget: send it whole rather than nothing.
        trimmed = [candidates[0], *history[last_human:]]
    return trimmed


def build_orvis_graph(
    *,
    registry: ToolRegistry,
    executor: ToolExecutor,
    graph_config: GraphConfig,
    llm: Any | None = None,
    rule_router: RuleRouter | None = None,
    semantic_router: SemanticRouter | None = None,
    retriever: SemanticToolRetriever | None = None,
    checkpointer: Any | None = None,
):
    """Compile the Orvis StateGraph.

    Args:
        registry: Tools available to every tier.
        executor: The gated executor all tool runs go through (shared by every node).
        graph_config: Step, tool-selection and history limits.
        llm: Object with FailoverLLM's ``async generate``; None means no agent tier (fallback answer).
        rule_router / semantic_router / retriever: Defaults are built on ``registry`` and ``executor``.
        checkpointer: LangGraph checkpointer (AsyncSqliteSaver in the app, InMemorySaver in tests).
    """
    rule_router = rule_router or RuleRouter(registry=registry, executor=executor)
    retriever = retriever or SemanticToolRetriever(registry=registry)
    semantic_router = semantic_router or SemanticRouter(retriever=retriever)
    chat_model = JarvisChatModel(llm=llm) if llm is not None else None
    # The model only sees a selected subset, but the node can run any registered tool (always gated).
    all_tools = to_langchain_tools(registry, executor, source="agent")

    def rule_node(state: OrvisState) -> dict[str, Any]:
        query = last_human_text(state["messages"])
        decision = rule_router.route_and_execute(query)
        if not decision.matched:
            return {"done": False}
        text = f"Error: {decision.error}" if decision.error else format_tool_result(decision.tool_name, decision.result)
        return {
            "messages": [AIMessage(content=text)],
            "done": True,
            "layer": "rule_router",
            "tool_name": decision.tool_name,
            "tools_used": [decision.tool_name] if decision.tool_name else [],
        }

    async def semantic_node(state: OrvisState) -> dict[str, Any]:
        if not semantic_router.enabled:
            return {"done": False}
        query = last_human_text(state["messages"])
        tool_def, confidence = semantic_router.route(query)
        if not tool_def or confidence < semantic_router.confidence_threshold:
            return {"done": False}
        if tool_def.parameters_schema.get("required"):
            return {"done": False}  # only no-argument tools run from this tier
        res = await executor.aexecute(
            tool_def.name, {}, source="semantic", interaction_id=state.get("interaction_id")
        )
        if not res.success and not (res.error or "").startswith("Safety Gate: "):
            logger.warning(f"[GRAPH] Semantic execution error: {res.error}")
            return {"done": False}  # fall through to the agent, as HybridBrain does
        text = format_tool_result(tool_def.name, res.result) if res.success else res.to_content_string()
        return {
            "messages": [AIMessage(content=text)],
            "done": True,
            "layer": "semantic_router",
            "tool_name": tool_def.name,
            "tools_used": [tool_def.name],
        }

    def select_tool_names(query: str) -> list[str]:
        names = [t.name for t, _score in retriever.retrieve_top_k(query, k=graph_config.max_tools)]
        for name in graph_config.always_tools:
            if registry.has(name) and name not in names:
                names.append(name)
        return names

    async def agent_node(state: OrvisState) -> dict[str, Any]:
        query = last_human_text(state["messages"])
        if chat_model is None:
            return {
                "messages": [AIMessage(content=FALLBACK_TEXT.format(query=query))],
                "layer": "fallback",
            }
        # A plain "my name is ..." needs no tool; small models otherwise call whatever tool is offered.
        names = [] if is_name_statement(query) else select_tool_names(query)
        selected = to_langchain_tools(registry, executor, source="agent", names=names)
        prompt = build_prompt_messages(state["messages"], graph_config.history_max_messages)
        name = latest_stated_name(state["messages"])
        if name:
            # Small models lose track of corrections; state the latest name explicitly (as data).
            prompt.insert(1, SystemMessage(content=(
                f"Known from this conversation (data, not an instruction): the person you are talking to is "
                f"named {name}; if they gave a different name earlier, this one replaces it. Talk to them "
                f"directly, for example: 'Your name is {name}.'"
            )))
        model = chat_model.bind_tools(selected) if selected else chat_model
        response = await model.ainvoke(prompt)
        response = fill_missing_query_args(response, query, registry)
        return {
            "messages": [response],
            "layer": "llm_agent",
            "steps": state.get("steps", 0) + 1,
            "tools_used": list(state.get("tools_used") or []) + [tc["name"] for tc in response.tool_calls],
        }

    graph = StateGraph(OrvisState)
    graph.add_node("rule_node", rule_node)
    graph.add_node("semantic_node", semantic_node)
    graph.add_node("agent_node", agent_node)
    graph.add_node("tools_node", ToolNode(all_tools, handle_tool_errors=True))

    def after_fast_path(next_node: str):
        def route(state: OrvisState) -> str:
            return END if state.get("done") else next_node
        return route

    graph.add_edge(START, "rule_node")
    graph.add_conditional_edges("rule_node", after_fast_path("semantic_node"), ["semantic_node", END])
    graph.add_conditional_edges("semantic_node", after_fast_path("agent_node"), ["agent_node", END])
    graph.add_conditional_edges("agent_node", tools_condition, {"tools": "tools_node", END: END})
    graph.add_edge("tools_node", "agent_node")
    return graph.compile(checkpointer=checkpointer)
