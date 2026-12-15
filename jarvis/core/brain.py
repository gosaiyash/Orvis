"""Hybrid Brain decision pipeline coordinating RuleRouter, SemanticRouter, and AgentLoop.

Decision Pipeline:
1. RuleRouter: Evaluates deterministic commands, aliases, and explicit patterns (<1ms).
2. SemanticRouter: Evaluates ambiguous intents via local semantic similarity and top-k tool retrieval.
3. AgentLoop: Invokes LLM failover reasoning only when previous layers cannot confidently resolve.

Every tool run goes through ToolExecutor and the SafetyGate (rule tier: source="user_direct",
semantic tier: source="semantic", agent tier: source="agent").
"""

from __future__ import annotations

from typing import Any

from jarvis.core.agent import AgentLoop
from jarvis.core.executor import ToolExecutor
from jarvis.core.logger import get_logger
from jarvis.core.router import RouteDecision, RuleRouter
from jarvis.core.semantic_router import SemanticRouter, SemanticToolRetriever
from jarvis.llm.messages import LLMMessage

logger = get_logger("jarvis.brain")


class BrainDecision:
    """Outcome of a query routed through the Hybrid Brain."""

    def __init__(
        self,
        query: str,
        layer_used: str,  # 'rule_router', 'semantic_router', or 'llm_agent'
        result: Any,
        tool_name: str | None = None,
        confidence: float = 1.0,
    ) -> None:
        self.query = query
        self.layer_used = layer_used
        self.result = result
        self.tool_name = tool_name
        self.confidence = confidence

    def __repr__(self) -> str:
        return f"<BrainDecision layer={self.layer_used} tool={self.tool_name} confidence={self.confidence}>"


class HybridBrain:
    """Legacy 3-tier decision pipeline, superseded by the LangGraph graph (jarvis/graph).

    Kept for the eval runner (``--engine brain``) and existing tests.
    """

    def __init__(
        self,
        rule_router: RuleRouter | None = None,
        semantic_router: SemanticRouter | None = None,
        agent_loop: AgentLoop | None = None,
        executor: ToolExecutor | None = None,
    ) -> None:
        self.rule_router = rule_router or RuleRouter(executor=executor)
        self.semantic_router = semantic_router or SemanticRouter()
        self.agent_loop = agent_loop
        # Semantic-tier runs share the rule router's executor (and so its gate) unless one is given.
        self.executor = executor or self.rule_router.executor

    async def decide_and_execute(self, query: str) -> BrainDecision:
        """Route and execute user query through the 3-tier hybrid decision pipeline."""
        clean_query = query.strip()

        # Tier 1: Rule Router (<1ms, no LLM, deterministic regex/alias matching)
        rule_decision: RouteDecision = self.rule_router.route_and_execute(clean_query)
        if rule_decision.matched:
            logger.info(f"[BRAIN] Resolved by RuleRouter: tool='{rule_decision.tool_name}'")
            return BrainDecision(
                query=clean_query,
                layer_used="rule_router",
                result=rule_decision.result,
                tool_name=rule_decision.tool_name,
                confidence=1.0,
            )

        # Tier 2: Semantic Router (local semantic similarity matching)
        if self.semantic_router.enabled:
            tool_def, confidence = self.semantic_router.route(clean_query)
            if tool_def and confidence >= self.semantic_router.confidence_threshold:
                # If tool has no required arguments, execute directly
                required = tool_def.parameters_schema.get("required", [])
                if not required:
                    tool_res = await self.executor.aexecute(tool_def.name, {}, source="semantic")
                    if tool_res.success:
                        logger.info(f"[BRAIN] Resolved by SemanticRouter: tool='{tool_def.name}' (score={confidence})")
                        return BrainDecision(
                            query=clean_query,
                            layer_used="semantic_router",
                            result=tool_res.result,
                            tool_name=tool_def.name,
                            confidence=confidence,
                        )
                    if tool_res.error and tool_res.error.startswith("Safety Gate: "):
                        # The gate refused (e.g. confirmation declined): report it, don't escalate to the LLM.
                        logger.info(f"[BRAIN] SemanticRouter tool '{tool_def.name}' refused by Safety Gate.")
                        return BrainDecision(
                            query=clean_query,
                            layer_used="semantic_router",
                            result=f"Error: {tool_res.error}",
                            tool_name=tool_def.name,
                            confidence=confidence,
                        )
                    logger.warning(f"Semantic execution error: {tool_res.error}")

        # Tier 3: LLM Agent Loop (complex/multi-step reasoning)
        if self.agent_loop:
            logger.info(f"[BRAIN] Routing query to AgentLoop: '{clean_query}'")
            agent_res = await self.agent_loop.run(clean_query)
            return BrainDecision(
                query=clean_query,
                layer_used="llm_agent",
                result=agent_res.final_text,
                confidence=0.8,
            )

        return BrainDecision(
            query=clean_query,
            layer_used="fallback",
            result=f"Could not resolve query: '{clean_query}'",
            confidence=0.0,
        )
