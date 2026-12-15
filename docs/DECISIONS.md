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

## Phase 10.2: LangGraph orchestration (`jarvis/graph/`)

- **A custom `StateGraph`** (`rule_node -> semantic_node -> agent_node <-> tools_node`) **instead of the prebuilt `create_agent`.**
  - *Why:* the regex and semantic fast paths must answer before any LLM call. The model must only see a small top-k tool set. Each tier needs its own gate source.
  - *Rejected:* `create_agent`. It assumes every turn starts at the model and binds one fixed tool list.
- **Tool selection:** `agent_node` binds `SemanticToolRetriever.retrieve_top_k(query, max_tools)` plus the registered `always_tools`. `tools_node` is a `ToolNode` over the whole registry (`source="agent"`), so a tool the model names outside the subset still runs, but only through `ToolExecutor` and the gate.
- **Per-turn state:** `layer`, `tool_name`, `tools_used`, `done` and `steps` (an extra key, so `TurnResult.steps` can be reported) are reset in every turn's input, because the checkpointer persists them.
- **History sent to the LLM:** system prompt plus history. It is trimmed twice with `trim_messages(strategy="last", start_on="human", include_system=True)`: first to the 4,000-token budget at ~4 chars per token (the same estimate and default as `ConversationBuffer`), then to `history_max_messages`. If the current turn alone is over budget it is sent whole, never dropped. AI tool calls without matching tool results (left by a step-limit or timeout stop) are removed first, because providers reject them.
- **Limits:** `recursion_limit = 2 * max_steps + 4` and `asyncio.wait_for(total_timeout_seconds)`. `GraphRecursionError` and timeouts become the same graceful texts `AgentLoop` used, with `completed=False`.
- **Semantic tier parity with `HybridBrain`:** it runs no-argument tools only. A gate refusal is returned as the answer; any other tool error falls through to the agent.
- **No LLM configured (`llm=None`)** gives a `fallback` answer. The eval runner uses this, so `--engine graph` and `--engine brain` measure only rule and semantic routing. `python main.py eval --compare` runs both and lists any case where layer or tool differ.
- **Checkpoints:** `AsyncSqliteSaver` at `graph.checkpoint_path` (gitignored `./workspace/`). `cli` uses one new thread per session; `ask` uses a fresh thread unless `--thread NAME` is given.
- **UI threading (deviation from "run on the worker thread's own loop"):** an `aiosqlite` connection is bound to the event loop that opened it, so a new loop per Qt worker can't share the checkpointer. `BackgroundRunner` owns one loop in a daemon thread, and the Qt worker threads submit turns to it with `run_coroutine_threadsafe`. The UI gate is `safe_only_mode=True` because there is no GUI confirmation dialog yet.
- **`AgentLoop` and `HybridBrain`** stay working and are marked legacy in their docstrings. The eval runner (`--engine brain`) and existing tests use them.

## Phase 10.3: RAG over local files (`jarvis/rag/`)

- **sqlite-vec (`vec0`, cosine) + SQLite FTS5 + reciprocal rank fusion, not Chroma.**
  - *Why:* Chroma depends on `onnxruntime`, which has no Python 3.15 wheel. One SQLite file (`./workspace/rag.db`) matches the project's existing storage.
  - *Approach:* vector top `candidate_k` and BM25 top `candidate_k` are fused with `1 / (rrf_k + rank)`. RRF needs no score calibration between cosine and BM25.
- **Vectors are also stored as float32 blobs in `chunks`.** If `sqlite3` can't load extensions, search falls back to numpy cosine over the blobs, with one warning per process. When sqlite-vec becomes available later, the `vec0` table is rebuilt from the blobs on open.
- **Default embedder: Ollama `bge-m3`** over `POST /api/embed`.
  - *Why:* it is multilingual (the notes mix Hindi and English), and Ollama manages GPU memory next to `qwen2.5:3b`, so nothing large loads inside the Orvis process. `sentence-transformers` is an optional `rag-local` extra (CPU, e5 prefixes). `HashEmbedder` is for tests and offline evals only.
- **Embedder identity:** the embedder name (e.g. `ollama:bge-m3`) and dimension are stored in `meta`. A mismatch refuses both search and incremental indexing with "Run: python main.py index --rebuild".
- **If the query embedding fails** (e.g. Ollama is down), search logs a warning and returns keyword-only (BM25) results instead of failing. Indexing still needs the embedder.
- **FTS5 safety:** every whitespace-separated term with a word character is double-quoted (internal quotes doubled) and the terms are joined with `OR`, so operators, quotes and brackets in user text are plain search terms.
- **Indexing is incremental by sha256:** unchanged files are skipped, changed files have their chunks replaced, and files gone from a scanned folder are deleted. `--path DIR` must be inside a configured source, and paths stay relative to that source root.
- **Sources:** an explicit `rag.sources` entry must resolve inside `security.allowed_fs_roots` (checked at config load with `PathValidator`). When `rag.sources` isn't set, it defaults to `allowed_fs_roots`, so older settings files with narrower roots still validate. Prohibited names and extensions now live in `jarvis/core/security.py` and are shared by `read_file` and the loaders. Symlinks or junctions that resolve outside the roots are skipped.
- **`search_documents` output:** each passage is wrapped as `<document source="...">...</document>`. The body is capped at 1,500 characters, `</document` inside it is escaped, and the source attribute is HTML-escaped, so retrieved text can't close the tag and pose as instructions. Together with the system-prompt rule and the gate, this is the prompt-injection defence. It is tested with a scripted model that obeys an injected "call lock_screen".
- **`RagStore` is shared across threads** (`check_same_thread=False` plus an `RLock` on every public method), because `ToolExecutor` runs tools in worker threads.

## Phase 10.4: MCP (`jarvis/mcp/`)

- **`mcp>=1.30,<2`.** `langchain-mcp-adapters` 0.3.x requires `mcp<2`, and in `mcp` 2.x `FastMCP` was renamed `MCPServer`. The server uses `from mcp.server.fastmcp import FastMCP`.
- **Server exposure policy:**
  - Only `mcp.server.exposed_tools` are exposed.
  - An unknown or dangerous name stops the server from starting with a clear error.
  - A sensitive tool is exposed only if it is also in `allow_sensitive`.
  - Every call runs `ToolExecutor.aexecute(..., source="mcp")`. A refusal or error becomes an MCP tool error (`isError`), and the server keeps running.
- **Wrapper shape:** each MCP tool is an async wrapper with the registry function's signature, type hints resolved with `typing.get_type_hints`. FastMCP builds its argument model from that signature, and the advertised `inputSchema` is replaced with the registry's exact `parameters_schema`. `structured_output=False`, so results are text (`ToolResult.to_content_string()`).
- **Deny-all confirmation in stdio mode.** stdout is the protocol channel, so a console prompt would corrupt it. Sensitive calls over stdio are always denied. Over streamable-http the console handler is used, because the terminal is free there. Direct-command auto-approve is empty for MCP.
- **Runs from any folder:** `mcp-server` resolves `--config` against the caller's folder, then changes to the repo root before loading config and skills. `AuditLogger` now creates its folder on first write instead of at construction, because the global default logger was creating `logs/` in the caller's folder at import time.
- **HTTP binds to loopback only.** `mcp.server.host` and `--host` must be `127.0.0.1`, `localhost` or `::1`; `0.0.0.0` is refused.
- **Client:** for each enabled server, `MultiServerMCPClient({server: conn}).get_tools(server_name=...)` runs. Only `allowed_tools` (required, non-empty) are registered, as `mcp_<server>_<tool>` (validated against `^[a-zA-Z0-9_-]{1,64}$`) with the configured risk (default `sensitive`; `dangerous` is rejected by the config schema). `func` is async, which is why `ToolExecutor` supports `async def` tools. A server that fails to start is logged and skipped.
  - *Trade-off:* the adapter's tools open a new MCP session per call. For stdio servers that means a process start per call. That's simple and stateless, and acceptable for occasional tool calls.
- **MCP results are untrusted:** they are wrapped as `<mcp_result server=".." tool="..">...</mcp_result>`, `</mcp_result` inside them is escaped, and they are truncated to `mcp.client.result_max_chars`. MCP tools are rejected in `graph.always_tools`.

## Fixes found by the capability tour (15 Dec 2026)

- **`web_search` needed `beautifulsoup4`.** The parser imports `bs4`, but it was never a dependency, so every search fell back to a fake "could not reach external service" result. Added `beautifulsoup4>=4.12`. Result text now uses `get_text(" ")`, so highlighted words no longer run together. `test_web_search` now parses a fixed DuckDuckGo HTML page through a mocked HTTP response, instead of calling the network.
- **`set_volume` never changed the volume on Windows;** it only logged. It now sets the default playback device through the Windows Core Audio API (`pycaw`, Windows-only dependency), unmutes for levels above 0, and reports the level it reads back from the device.
  - *Rejected:* sending `VK_VOLUME_UP` / `VK_VOLUME_DOWN` key presses with `ctypes`. No dependency, but it only moves in 2% steps, shows the volume overlay 50+ times, and can't read the level back.
  - COM is initialised per call, because tools run in executor worker threads. The volume tests patch `_set_windows_master_volume`, so the suite never touches the real audio device.
- **HTTP 404 from OpenAI-style providers is `ModelNotFoundError`.** `OpenAIProvider` (`openai.NotFoundError`), `OpenAICompatibleProvider` and `OpenRouterProvider` used to raise `TransientError` for an unknown model, so `FailoverLLM` retried the same provider with backoff before failing over. They now raise `ModelNotFoundError`, as `LocalProvider` already did, and `FailoverLLM` moves to the next provider at once. `FailoverLLM` itself is unchanged.

## Local-first default and conversation fixes (15 Dec 2026)

Found in a real UI session: "My name is Yash" was answered with "I couldn't find any documents...", a name correction was lost, and fast-path answers showed raw `[]` and Python lists.

- **Local-first default:** `openai` and `openrouter` are `enabled: false` in `settings.yaml`, so only Ollama is created and no request is wasted on providers with no key. The config now requires at least one enabled provider. Re-enabling a cloud model is one `enabled: true` plus `set-key`.
- **Why the prompt alone wasn't enough:** with `qwen2.5:3b`, the prompt rule (`TOOL_USE_RULE`: call tools only when needed; search documents only when asked about notes/files; use the user's latest correction) fixed the document search but not the rest. I replayed the conversation three times per change. These fixes are deterministic:
  - **Plain name statements get no tools.** For a message like "My name is ..." with no question in it, the agent binds no tools. Otherwise the model calls whatever tool is offered (it opened with `get_time` or `search_documents`).
  - **The latest stated name is given to the model as a fact.** `latest_stated_name()` takes the most recent "my name is / call me ..." from the thread's own history (letters only, up to four words, never "my name is not ..."). It goes to the model as a system note marked as data, so a correction always wins.
  - *Rejected:* dropping `get_time` from `always_tools`. The model then grabbed `search_documents` instead, and invented a time for "is it already evening?" because top-k didn't offer `get_time`.
- **Empty search arguments are filled in.** The model sometimes called `search_documents` with no arguments and gave up when validation failed. For tools whose only required argument is `query`, the agent node now uses the user's message as the query. Validation and the gate still run.
- **`get_time` / `get_date` accept `auto`, `local` and UTC offsets** (`+05:30`, `UTC-4`), which small models send. Unknown zone names are still an error.
- **Readable fast-path answers:** rule and semantic results are formatted as text (bulleted lists, `key: value`, friendly empty messages such as "You have no reminders."). The desktop UI escapes HTML and keeps line breaks, so tool text such as `<document ...>` is shown literally.
- **"open youtube and play ..." (later the same day):**
  - The rule router's `open <app>` pattern took the whole sentence as an app name. It now only claims names of up to three words without connector words (`and`, `then`, `play`, `search`, `for`, ...); longer requests go to the later tiers.
  - New safe tool `play_youtube(query, autoplay=True)` fetches the YouTube results page, opens the first `videoId` as a watch URL (with its title in the reply), and falls back to the results page if no video can be picked. URLs pass the same `UrlValidator` as `open_url`.
  - The rule router sends "play X", "... youtube ... play X" and "search youtube for X" to it, and "open youtube" opens the site.
  - *Rejected:* asking the LLM to build YouTube URLs with `open_url`. The 3B model doesn't do it reliably.
- **Assistant benchmark (`evals/assistant_eval.py`, 80 questions).** It grades real end-to-end answers on the configured LLM, unlike the golden eval, which grades routing only. Side effects are contained: deny-all gate with no auto-approve, recorded browser opens, fake volume device, temporary memory/productivity/RAG stores, and a demo folder that is removed afterwards. Results go to `docs/verification/assistant-eval.md` and `.json`.
- **An explicit `null` for an optional argument now means "use the default".** The benchmark found `read_file` failing because qwen2.5:3b sent `"max_bytes": null`, which validation passed through as `None`.
