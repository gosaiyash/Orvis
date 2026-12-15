"""Graph state for one Orvis conversation thread."""

from __future__ import annotations

from typing import Any

from langgraph.graph import MessagesState


class OrvisState(MessagesState):
    """Messages (with the add_messages reducer) plus per-turn routing metadata.

    The checkpointer persists every key between turns, so OrvisRunner resets the
    per-turn keys (layer, tool_name, tools_used, done, steps) in each turn's input.
    """

    source: str             # who sent the input: "user", "ui", "mcp", ...
    interaction_id: str     # one id per turn; also passed to tools for the audit log
    layer: str | None       # "rule_router", "semantic_router", "llm_agent" or "fallback"
    tool_name: str | None   # tool chosen by the rule or semantic tier
    tools_used: list[str]   # tools requested during this turn
    done: bool              # set by the rule/semantic tier when the turn is answered
    steps: int              # LLM calls made during this turn


def new_turn_input(text: str, *, source: str, interaction_id: str) -> dict[str, Any]:
    """Input for one turn: the new human message plus reset per-turn keys."""
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=text)],
        "source": source,
        "interaction_id": interaction_id,
        "layer": None,
        "tool_name": None,
        "tools_used": [],
        "done": False,
        "steps": 0,
    }
