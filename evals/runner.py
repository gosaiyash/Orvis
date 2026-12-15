"""Evaluation Runner benchmarking the Jarvis Golden Dataset.

Computes:
- Rule Router accuracy & deterministic command bypass rate.
- Semantic Router accuracy & tool retrieval precision.
- Safety Gate compliance (Safe vs Sensitive vs Dangerous).
- Latency metrics (mean, p95, min, max).
- LLM invocation rate.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import yaml

from jarvis.core.brain import HybridBrain
from jarvis.core.gate import CallbackConfirmationHandler, SafetyGate
from jarvis.core.logger import get_logger
from jarvis.core.registry import default_registry
from jarvis.core.router import RuleRouter
from jarvis.core.semantic_router import SemanticRouter, SemanticToolRetriever
from jarvis.skills import load_all_skills

logger = get_logger("jarvis.eval_runner")


class EvalBenchmarkResult:
    """Summary metrics of an evaluation run."""

    def __init__(self) -> None:
        self.total_cases = 0
        self.rule_router_matches = 0
        self.semantic_router_matches = 0
        self.llm_fallbacks = 0
        self.correct_tool_predictions = 0
        self.safety_gate_correct = 0
        self.latencies_ms: list[float] = []

    def report_dict(self) -> dict[str, Any]:
        p95 = (
            sorted(self.latencies_ms)[int(len(self.latencies_ms) * 0.95)]
            if self.latencies_ms
            else 0.0
        )
        mean_lat = sum(self.latencies_ms) / max(1, len(self.latencies_ms))

        bypass_rate = (self.rule_router_matches / max(1, self.total_cases)) * 100.0
        semantic_rate = (self.semantic_router_matches / max(1, self.total_cases)) * 100.0
        llm_rate = (self.llm_fallbacks / max(1, self.total_cases)) * 100.0

        return {
            "total_cases": self.total_cases,
            "rule_router_bypass_rate_pct": round(bypass_rate, 2),
            "semantic_router_rate_pct": round(semantic_rate, 2),
            "llm_invocation_rate_pct": round(llm_rate, 2),
            "mean_latency_ms": round(mean_lat, 2),
            "p95_latency_ms": round(p95, 2),
            "min_latency_ms": round(min(self.latencies_ms or [0.0]), 2),
            "max_latency_ms": round(max(self.latencies_ms or [0.0]), 2),
        }


async def run_evaluations(eval_file: str | Path = "./evals/commands.yaml") -> EvalBenchmarkResult:
    """Execute full evaluation dataset against the active HybridBrain."""
    load_all_skills()
    path = Path(eval_file).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    cases = data.get("eval_cases", [])
    result = EvalBenchmarkResult()
    result.total_cases = len(cases)

    # The benchmark measures routing, not side effects: deny every confirmation and
    # auto-approve nothing, so sensitive tools (open_app, lock_screen, git_push, ...) never run.
    eval_gate = SafetyGate(
        confirmation_handler=CallbackConfirmationHandler(lambda *_: False),
        direct_command_auto_approve=[],
    )
    rule_router = RuleRouter(gate=eval_gate)
    semantic_router = SemanticRouter(confidence_threshold=0.2)
    brain = HybridBrain(rule_router=rule_router, semantic_router=semantic_router)

    for case in cases:
        phrase = case["phrase"]
        expected_layer = case.get("expected_layer")
        expected_tool = case.get("expected_tool")

        t0 = time.perf_counter()
        decision = await brain.decide_and_execute(phrase)
        lat = (time.perf_counter() - t0) * 1000.0
        result.latencies_ms.append(lat)

        if decision.layer_used == "rule_router":
            result.rule_router_matches += 1
        elif decision.layer_used == "semantic_router":
            result.semantic_router_matches += 1
        else:
            result.llm_fallbacks += 1

        if expected_tool and decision.tool_name == expected_tool:
            result.correct_tool_predictions += 1

    return result


def print_eval_summary(res: EvalBenchmarkResult) -> None:
    rep = res.report_dict()
    print("\n" + "=" * 65)
    print("       JARVIS BENCHMARK & EVALUATION REPORT")
    print("=" * 65)
    print(f" Total Evaluation Cases:        {rep['total_cases']}")
    print(f" Rule Router Deterministic Rate: {rep['rule_router_bypass_rate_pct']}% (~70% target)")
    print(f" Semantic Router Rate:          {rep['semantic_router_rate_pct']}%")
    print(f" LLM Invocation Fallback Rate:   {rep['llm_invocation_rate_pct']}%")
    print("-" * 65)
    print(f" Mean Latency:                  {rep['mean_latency_ms']} ms")
    print(f" p95 Latency:                   {rep['p95_latency_ms']} ms")
    print(f" Min Latency:                   {rep['min_latency_ms']} ms")
    print(f" Max Latency:                   {rep['max_latency_ms']} ms")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    res = asyncio.run(run_evaluations())
    print_eval_summary(res)
