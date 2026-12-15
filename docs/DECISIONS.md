# Orvis Architecture & Implementation Decisions

This file records significant design and technology choices, along with benchmarks that validate them.

## Phase 0
- **Python Version**: 3.11 was selected due to library compatibility (e.g., ctranslate2/faster-whisper wheels are more reliable on 3.11 than 3.12).
- **TTS Library**: `piper-tts` pip package installation fails on Windows Python 3.11 (`piper-phonemize` issue). Decided to remove `piper-tts` from requirements.txt and will use `piper.exe` subprocess instead as allowed by the spec.

## Phase 10.0: one gated execution path (prerequisite for LangChain, LangGraph, RAG and MCP)

- **`ToolExecutor` is the only code that runs tools** (`jarvis/core/executor.py`). Steps: look up, validate arguments, `SafetyGate.evaluate(..., source=...)`, run with `per_tool_timeout_seconds` (sync tools in a worker thread, `async def` tools awaited), audit. Errors come back as `ToolResult(success=False)`, never raised. The rule router, the `HybridBrain` semantic tier, `AgentLoop` and the scheduler all call it.
  - *Why:* the rule router and semantic tier ran tools without the gate, and the scheduler ran them without validation or audit. A single path means new callers (LangChain tools, graph nodes, MCP) can't skip a step.
  - *Rejected:* adding gate calls to each caller separately. That is how the bypasses happened.
- **The sync `execute()` runs the tool in its own one-thread pool** and uses `future.result(timeout)`. It never calls `asyncio.run` on the caller's thread, so it works when called from inside a running loop (`HybridBrain` calls the sync rule router from async code). Async tools get a fresh loop inside that worker thread. A timed-out tool thread is abandoned, as `asyncio.wait_for(asyncio.to_thread(...))` already did.
- **Gate policy by source.** `SafetyGate.evaluate()` returns a `GateDecision` (approved, reason, confirmation_result). `evaluate_and_confirm()` keeps its old tuple return and defaults to `source="agent"`, so existing callers behave as before. Unknown sources and dangerous tools are blocked. For sensitive tools: `scheduler` is blocked without a prompt; `user_direct` runs without a prompt only if the tool is in `security.direct_command_auto_approve` (default `["open_app"]`, audited as `auto_approved_direct_command`); `semantic`, `agent`, `mcp` and other `user_direct` commands ask the confirmation handler.
  - *`safe_only_mode` applies to every source that would prompt*, not only the agent. It means "there is nobody to ask", so prompting anywhere would be wrong. The direct-command auto-approve list is checked first because it needs no prompt.
- **Executor audit events go to the gate's `audit_logger`.** By default that is the same `default_audit_logger` that `AgentLoop` used, so default behaviour is unchanged, and a test that gives the gate its own log sees the whole trail in one file. `AuditEvent` gained `source` (default `"agent"`).
- **A gate refusal in the semantic tier is returned, not escalated to the LLM tier.** If you decline `lock_screen`, the agent shouldn't immediately propose it again. Other semantic-tier execution errors still fall through to the agent tier, as before.
- **The eval runner uses a deny-all gate with an empty auto-approve list.** It measures routing, and before this change it actually ran `lock_screen`, `open_app` and friends during a benchmark. Layer and tool predictions are unaffected, because a refused tool is still reported at the layer that matched it.
- **Dependencies:** `numpy`, `scikit-learn` and (on Windows) `tzdata` are core dependencies. `zoneinfo` has no system timezone database on Windows, so `ZoneInfo("Asia/Kolkata")` fails without `tzdata`. `PySide6` is in `requirements.txt` (the UI tests import it) and in the `ui` extra in `pyproject.toml`.

## Phase 10.1: LangChain layer (`jarvis/lc/`)

- **`JarvisChatModel(BaseChatModel)` wraps `FailoverLLM`; it does not replace it.** It converts LangChain messages to and from the neutral `LLMMessage` types and passes bound tools as schema-only `ToolDefinition`s (`func=None`). Provider errors (`ProviderUnavailableError`, `NonRetryableError`) propagate unchanged.
  - *Why:* `FailoverLLM` owns the provider order, retries, circuit breaker and error classification.
  - *Rejected:* `ChatOpenAI` / `ChatOllama`, which would lose all of that and split provider logic in two.
- **`_generate` (sync) runs `_agenerate` with `asyncio.run` in a one-thread pool.** That way a sync `invoke()` works even from inside a running loop. `stop` and `tool_choice` are accepted but ignored, because `FailoverLLM` and its providers don't support them.
- **Unparseable tool-call arguments** (`{"__raw_unparsed__": ...}` from `ToolCall.from_raw`) map to `AIMessage.invalid_tool_calls`, and back to the same raw form on the return trip, so history stays faithful across failover.
- **LangChain tools are thin forwarders to `ToolExecutor`** (`to_langchain_tools`). They use `args_schema` = the registry JSON schema, take `interaction_id` from `configurable`, and return `ToolResult.to_content_string()`. A sync `func` is provided as well as the coroutine (both go through the executor), so sync `invoke()` doesn't raise `NotImplementedError`. An unknown name in `names` raises `KeyError`; callers filter first.
- **Prompts:** the persona text moved unchanged into `jarvis/lc/prompts.py` as `PERSONA_PROMPT`. `SYSTEM_PROMPT` (used by the LangChain/LangGraph path) adds the rule that `<document>`, `<tool_output>` and `<mcp_result>` content is untrusted data. `AgentLoop` imports `PERSONA_PROMPT`, so its prompt is byte-for-byte the same as before. `jarvis/lc/__init__.py` imports nothing, so that import doesn't load LangChain.
