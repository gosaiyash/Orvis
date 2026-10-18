"""Integration tests for Phase 7 exit criteria: Semantic routing, bypass evaluation, and fallback."""

from __future__ import annotations

import pytest

from jarvis.core.brain import HybridBrain
from jarvis.core.router import RuleRouter
from jarvis.core.semantic_router import SemanticRouter, SemanticToolRetriever
from jarvis.skills import load_all_skills


@pytest.fixture(autouse=True)
def init_skills():
    load_all_skills()


@pytest.mark.asyncio
async def test_phase7_exit_criteria_semantic_routing_and_eval():
    """Exit criterion: Labeled examples evaluate semantic tool retrieval and deterministic bypass."""
    retriever = SemanticToolRetriever()
    retriever.index_tools()

    eval_examples = [
        ("what is today's date", "get_date"),
        ("calculate 25 * 14", "calculator"),
        ("what is the current time", "get_time"),
        ("search for files in workspace", "find_file"),
        ("adjust sound volume", "set_volume"),
    ]

    hits = 0
    for query, expected_tool in eval_examples:
        top_k = retriever.retrieve_top_k(query, k=3)
        top_names = [t[0].name for t in top_k]
        if expected_tool in top_names:
            hits += 1

    accuracy = hits / len(eval_examples)
    assert accuracy >= 0.8, f"Expected tool retrieval accuracy >= 80%, got {accuracy * 100}%"


@pytest.mark.asyncio
async def test_phase7_exit_criteria_disable_embedding_layer():
    """Exit criterion: Embedding layer can be disabled without breaking rule routing or brain."""
    rule_router = RuleRouter()
    semantic_router = SemanticRouter(enabled=False)
    brain = HybridBrain(rule_router=rule_router, semantic_router=semantic_router)

    # Rule router continues to function flawlessly
    decision = await brain.decide_and_execute("What time is it?")
    assert decision.layer_used == "rule_router"
    assert decision.tool_name == "get_time"
    assert "The current time is" in str(decision.result)
