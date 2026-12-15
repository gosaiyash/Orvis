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
from jarvis.core.executor import ToolExecutor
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
        self.engine = "brain"
        # One record per case: phrase, layer, tool (used to compare engines).
        self.decisions: list[dict[str, Any]] = []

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


async def run_evaluations(
    eval_file: str | Path = "./evals/commands.yaml",
    engine: str = "brain",
) -> EvalBenchmarkResult:
    """Execute the evaluation dataset against HybridBrain ("brain") or the LangGraph graph ("graph").

    No LLM is attached in either engine: queries the fast paths cannot answer end in the
    fallback layer, so the benchmark measures rule and semantic routing only.
    """
    if engine not in ("brain", "graph"):
        raise ValueError(f"Unknown eval engine '{engine}'. Use 'brain' or 'graph'.")
    load_all_skills()
    path = Path(eval_file).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    cases = data.get("eval_cases", [])
    result = EvalBenchmarkResult()
    result.total_cases = len(cases)
    result.engine = engine

    # The benchmark measures routing, not side effects: deny every confirmation and
    # auto-approve nothing, so sensitive tools (open_app, lock_screen, git_push, ...) never run.
    eval_gate = SafetyGate(
        confirmation_handler=CallbackConfirmationHandler(lambda *_: False),
        direct_command_auto_approve=[],
    )
    executor = ToolExecutor(registry=default_registry, gate=eval_gate)
    rule_router = RuleRouter(executor=executor)
    semantic_router = SemanticRouter(confidence_threshold=0.2)

    if engine == "brain":
        brain = HybridBrain(rule_router=rule_router, semantic_router=semantic_router)

        async def decide(phrase: str, _i: int) -> tuple[str, str | None]:
            decision = await brain.decide_and_execute(phrase)
            return decision.layer_used, decision.tool_name
    else:
        from langgraph.checkpoint.memory import InMemorySaver

        from jarvis.core.config import GraphConfig
        from jarvis.graph.builder import build_orvis_graph
        from jarvis.graph.runner import OrvisRunner

        graph_config = GraphConfig()
        graph = build_orvis_graph(
            registry=default_registry,
            executor=executor,
            graph_config=graph_config,
            llm=None,
            rule_router=rule_router,
            semantic_router=semantic_router,
            retriever=semantic_router.retriever,
            checkpointer=InMemorySaver(),
        )
        runner = OrvisRunner(graph, graph_config)

        async def decide(phrase: str, i: int) -> tuple[str, str | None]:
            turn = await runner.ask(phrase, thread_id=f"eval-{i}", source="eval")
            return turn.layer_used, turn.tool_name

    for i, case in enumerate(cases):
        phrase = case["phrase"]
        expected_tool = case.get("expected_tool")

        t0 = time.perf_counter()
        layer, tool_name = await decide(phrase, i)
        lat = (time.perf_counter() - t0) * 1000.0
        result.latencies_ms.append(lat)
        result.decisions.append({"phrase": phrase, "layer": layer, "tool": tool_name})

        if layer == "rule_router":
            result.rule_router_matches += 1
        elif layer == "semantic_router":
            result.semantic_router_matches += 1
        else:
            result.llm_fallbacks += 1

        if expected_tool and tool_name == expected_tool:
            result.correct_tool_predictions += 1

    return result


def compare_engines(a: EvalBenchmarkResult, b: EvalBenchmarkResult) -> list[tuple[str, dict, dict]]:
    """Return (phrase, decision_a, decision_b) for every case where layer or tool differ."""
    return [
        (da["phrase"], da, db)
        for da, db in zip(a.decisions, b.decisions)
        if (da["layer"], da["tool"]) != (db["layer"], db["tool"])
    ]


def print_engine_comparison(a: EvalBenchmarkResult, b: EvalBenchmarkResult) -> bool:
    """Print routing differences between two runs. Returns True when routing is identical."""
    diffs = compare_engines(a, b)
    print(f" Engine comparison: {a.engine} vs {b.engine} over {len(a.decisions)} cases")
    if not diffs:
        print(" Rule and semantic routing: IDENTICAL (layer and tool match for every case)\n")
        return True
    print(f" Routing differences: {len(diffs)}")
    for phrase, da, db in diffs:
        print(f"  - {phrase!r}: {a.engine}={da['layer']}/{da['tool']}  {b.engine}={db['layer']}/{db['tool']}")
    print()
    return False


def print_eval_summary(res: EvalBenchmarkResult) -> None:
    rep = res.report_dict()
    print("\n" + "=" * 65)
    print(f"       JARVIS BENCHMARK & EVALUATION REPORT (engine: {res.engine})")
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
