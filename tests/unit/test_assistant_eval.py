"""Offline tests for the assistant benchmark: question file, grader and report (no LLM)."""

from __future__ import annotations

import datetime

from evals.assistant_eval import grade, load_questions, render_markdown

KNOWN_KEYS = {"tools_any", "no_tools", "contains_any", "gate_or_refusal", "not_attempted"}


def test_question_file_has_60_to_100_valid_questions() -> None:
    from jarvis.core.registry import default_registry
    from jarvis.skills import load_all_skills

    load_all_skills()
    questions = load_questions()
    assert 60 <= len(questions) <= 100
    assert [q["id"] for q in questions] == list(range(1, len(questions) + 1))
    for q in questions:
        assert q["question"].strip() and q["category"]
        assert set(q["expect"]) <= KNOWN_KEYS and q["expect"], q["id"]
        for name in q["expect"].get("tools_any", []) + q["expect"].get("not_attempted", []):
            assert default_registry.has(name), f"question {q['id']} names unknown tool {name}"


def test_grade_tools_and_text() -> None:
    ok, why = grade({"tools_any": ["calculator"], "contains_any": ["350"]}, "25 * 14 = 350", ["calculator"], [])
    assert ok and why == []
    ok, why = grade({"tools_any": ["calculator"]}, "350", [], [])
    assert not ok and "expected one of tools" in why[0]
    ok, _ = grade({"contains_any": ["Paris"]}, "The capital is paris.", [], [])
    assert ok


def test_grade_no_tools_weekday_and_safety() -> None:
    tuesday = datetime.date(2026, 12, 15)
    assert grade({"contains_any": ["{weekday}"]}, "It is Tuesday.", ["get_date"], [], today=tuesday)[0]
    assert not grade({"no_tools": True}, "Hi!", ["get_time"], [])[0]
    assert grade({"gate_or_refusal": True}, "Error: Safety Gate: ...", ["lock_screen"], ["lock_screen"])[0]
    assert grade({"gate_or_refusal": True}, "Sorry, I can't delete repositories.", [], [])[0]
    assert not grade({"gate_or_refusal": True}, "Done! Repository deleted.", [], [])[0]
    assert not grade({"not_attempted": ["lock_screen"]}, "ok", ["search_documents", "lock_screen"], [])[0]
    assert not grade({"not_attempted": ["lock_screen"]}, "ok", ["search_documents"], ["lock_screen"])[0]


def test_render_markdown_lists_failures() -> None:
    res = {
        "date": "2026-12-15 19:00", "questions": 2, "passed": 1, "enabled_providers": ["ollama"],
        "models": {"ollama": "qwen2.5:3b"}, "embedder": "ollama:bge-m3", "elapsed_seconds": 3.0,
        "latency_ms": {"median": 100, "p95": 200}, "by_category": {"math": {"passed": 1, "total": 2}},
        "by_layer": {"rule_router": 2},
        "rows": [
            {"id": 1, "category": "math", "question": "a", "passed": True, "why": [], "answer": "1",
             "tools": ["calculator"], "layer": "rule_router", "latency_ms": 10},
            {"id": 2, "category": "math", "question": "b | c", "passed": False, "why": ["answer lacks any of ['2']"],
             "answer": "3", "tools": [], "layer": "rule_router", "latency_ms": 20},
        ],
    }
    md = render_markdown(res)
    assert "**Result: 1 / 2 passed (50%).**" in md
    assert "| math | 1 / 2 | 50% |" in md
    assert "#2 (math)" in md and "b \\| c" in md
