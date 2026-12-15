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
        text = f"Error: {decision.error}" if decision.error else str(decision.result)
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
        return {
            "messages": [AIMessage(content=res.to_content_string())],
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
        selected = to_langchain_tools(registry, executor, source="agent", names=select_tool_names(query))
        prompt = build_prompt_messages(state["messages"], graph_config.history_max_messages)
        response = await chat_model.bind_tools(selected).ainvoke(prompt)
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
