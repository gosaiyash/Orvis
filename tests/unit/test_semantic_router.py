"""Unit tests for Phase 7 Semantic Router and Top-k Tool Retrieval."""

from __future__ import annotations

import pytest

from jarvis.core.brain import HybridBrain
from jarvis.core.registry import default_registry
from jarvis.core.router import RuleRouter
from jarvis.core.semantic_router import SemanticRouter, SemanticToolRetriever
from jarvis.skills import load_all_skills


@pytest.fixture(autouse=True)
def setup_skills():
    load_all_skills()


def test_semantic_tool_retriever_top_k():
    retriever = SemanticToolRetriever()
    retriever.index_tools()

    # Query asking about clock/time
    top_time = retriever.retrieve_top_k("clock hours minutes current time", k=3)
    assert len(top_time) > 0
    top_names = [t[0].name for t in top_time]
    assert "get_time" in top_names

    # Query asking about math/numbers
    top_math = retriever.retrieve_top_k("evaluate arithmetic mathematical formula", k=3)
    assert len(top_math) > 0
    top_names = [t[0].name for t in top_math]
    assert "calculator" in top_names


def test_semantic_router_confidence_threshold():
    retriever = SemanticToolRetriever()
    router = SemanticRouter(retriever=retriever, confidence_threshold=0.85)

    # Low-confidence vague text should not exceed 0.85 threshold
    tool_def, score = router.route("random arbitrary noise phrase")
    assert tool_def is None


def test_semantic_router_disabled_cleanly():
    retriever = SemanticToolRetriever()
    router = SemanticRouter(retriever=retriever, enabled=False)

    tool_def, score = router.route("what time is it")
    assert tool_def is None
    assert score == 0.0


@pytest.mark.asyncio
async def test_hybrid_brain_layers():
    rule_router = RuleRouter()
    semantic_router = SemanticRouter(enabled=True, confidence_threshold=0.2)
    brain = HybridBrain(rule_router=rule_router, semantic_router=semantic_router)

    # 1. Deterministic command -> resolved by rule_router
    dec1 = await brain.decide_and_execute("what time is it")
    assert dec1.layer_used == "rule_router"
    assert dec1.tool_name == "get_time"

    # 2. Semantic query matching tool without rule regex -> resolved by semantic_router
    dec2 = await brain.decide_and_execute("display current system time")
    assert dec2.layer_used == "semantic_router"
    assert dec2.tool_name == "get_time"
