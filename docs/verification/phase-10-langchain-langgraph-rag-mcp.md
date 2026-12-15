# Verification: Phase 10 (LangChain, LangGraph, RAG, MCP)

Every output below is real, copied (trimmed only where marked `...`) from commands run on
**15 Dec 2026, 17:08–17:12 IST**, on Windows 11 Home, Python 3.15.2 (`.venv`), GTX 1060 6 GB,
with Ollama 0.40.22 serving `qwen2.5:3b` and `bge-m3`. No OpenAI or OpenRouter key was configured,
so every LLM answer came from the local Ollama fallback. Anything not run is marked **NOT RUN**
with the reason.

Branch `feat/langchain-langgraph-rag-mcp`, commits under test:

```
a86a36d feat: expose Orvis tools over MCP and load allowlisted MCP client tools behind the safety gate
479ee7a feat: add hybrid RAG (sqlite-vec + FTS5 + RRF) with search_documents tool
f075d19 feat: orchestrate rule, semantic and agent tiers with a LangGraph StateGraph and SQLite checkpoints
916ea99 feat: add LangChain chat model adapter over FailoverLLM and gated LangChain tools
cb0937f fix: route every tool execution through ToolExecutor and the safety gate
36b7170 feat: replace legacy code with modular Jarvis assistant; preserve docx and docs   (baseline)
```

## Summary

| # | Check | Result |
|---|---|---|
| 1 | Baseline before any change: `python -m pytest -q` | PASS (`187 passed in 19.00s`, after adding the missing numpy, scikit-learn, PySide6 and tzdata) |
| 2 | Full test suite, final | PASS (`328 passed, 1 skipped in 42.54s`) |
| 3 | Fresh venv from `requirements.txt` only, full suite | PASS (`328 passed, 1 skipped in 45.47s`, run during Phase 4) |
| 4 | `requirements.txt` and `pyproject.toml` list the same dependencies | PASS |
| 5 | No tool runs outside `ToolExecutor` (grep) | PASS |
| 6 | `check-config` with the new `graph`, `rag` and `mcp` sections | PASS |
| 7 | `health` (Ollama with `qwen2.5:3b`) | PASS (OpenAI and OpenRouter NOT_CONFIGURED: no keys) |
| 8 | `ask "What time is it?"` | PASS |
| 9 | `ask "open notepad"` | **FAIL once, then PASS on 6 of 6 reruns** (see the note under §5) |
| 10 | Declined sensitive direct command (`write note ...`, answered `n`) is not run | PASS |
| 11 | Golden eval: rule and semantic routing identical between `graph` and `brain` | PASS (58 of 58 identical) |
| 12 | RAG eval, `hash` embedder | PASS (hit@1 0.8, hit@4 1.0, MRR 0.872) |
| 13 | RAG eval, Ollama `bge-m3` | PASS (hit@1 1.0, hit@4 1.0, MRR 1.0) |
| 14 | `cli` remembers context across turns (live LLM) | PASS |
| 15 | `ask` answers from an indexed note and names the file (live LLM) | PASS |
| 16 | MCP stdio round trip from another folder | PASS |
| 17 | MCP streamable-http round trip, bound to 127.0.0.1 only | PASS |
| 18 | `mcp-server --host 0.0.0.0` is refused | PASS |
| 19 | MCP Inspector or Claude Desktop check | **NOT RUN**: needs an npm download (Inspector) or an edit to the Claude Desktop config; not approved |
| 20 | `python main.py ui` opened by hand | **NOT RUN**: a GUI session needs a person at the screen; its runner path is covered by `test_background_runner_keeps_memory_across_worker_threads` |
| 21 | File-symlink escape test | **SKIPPED** in the suite: creating file symlinks needs Developer Mode or admin rights here. The directory-junction test covers the same check and PASSES. |

## 1. Test suite

```
> .venv\Scripts\python.exe -m pytest -q -p no:cacheprovider -rs
...
=========================== short test summary info ===========================
SKIPPED [1] tests\unit\test_rag.py:151: creating symlinks needs Developer Mode or admin rights on this machine
328 passed, 1 skipped in 42.54s
```

Baseline on the untouched repo (Phase 0), after `pip install -r requirements.txt` plus numpy,
scikit-learn, PySide6 and tzdata: `187 passed in 19.00s`. With `requirements.txt` alone, collection
failed: `Interrupted: 5 errors during collection`.

No existing test was deleted, skipped or weakened. One test written in Phase 2,
`test_old_yaml_without_graph_section_gets_defaults`, had its expected `always_tools` default updated
to `["get_time", "search_documents"]` in Phase 3, as the spec requires.

## 2. Dependencies match

```
requirements.txt: 19 | pyproject core: 16 | extras: {'ui': ['PySide6>=6.6'], 'rag-local': ['sentence-transformers>=3.0'], 'dev': ['pytest-asyncio>=0.23.0', 'pytest>=8.0.0']}
in requirements, not in core/ui/dev: []
in core, not in requirements: []
ui+dev not in requirements: []
```

`rag-local` (sentence-transformers) is optional on purpose and is not in `requirements.txt`.

## 3. Single execution path (grep)

```
--- registry.execute( outside ToolExecutor:
jarvis/core/executor.py:154:                    self.registry.execute(name, prepared.arguments),
jarvis/core/executor.py:189:                return asyncio.run(self.registry.execute(name, prepared.arguments))
jarvis/core/executor.py:192:                return self.registry.execute(name, prepared.arguments)
--- .func( calls:
jarvis/core/registry.py:143:        return tool_def.func(**validated_kwargs)
main.py:569:        return args.func(args)
```

`registry.py:143` is `ToolRegistry.execute` itself, which only `ToolExecutor` calls. `main.py:569` is argparse dispatch, not a tool.

## 4. Configuration and health

```
> python main.py check-config
[SUCCESS] Configuration valid! (Path: C:\Users\Yash\Downloads\Orvis\jarvis\config\settings.yaml)
  Version: 1.0
  Primary Provider: openai
  Cloud Fallbacks: ['openrouter']
  Local Fallback: ollama
  ...

> python main.py health
[PASS] Service: CONFIGURATION
[UNMET] Service: OPENAI        Details: OpenAI credential missing. ...
[UNMET] Service: OPENROUTER    Details: OpenRouter credential missing. ...
[PASS] Service: OLLAMA (136.0ms)
       Details: Ollama is online at http://127.0.0.1:11434; model 'qwen2.5:3b' is available.
```

## 5. `ask` smoke checks

```
> python main.py ask "What time is it?"
Query:     What time is it?
Layer:     rule_router
LLM Used:  False
Latency:   51.70ms
Tool:      get_time
Result:    The current time is 05:09:17 PM (India Standard Time).
exit=0

> python main.py ask "open notepad"            (first run, output redirected to a file)
Layer:     rule_router
Latency:   10035.70ms
Tool:      open_app
Result:    Error: Tool 'open_app' timed out after 10.0s.
exit=1

> python main.py ask "open notepad"            (the 3 recorded reruns, two minutes later)
Latency:   55.04ms   Result:    Application 'notepad' launched successfully.
Latency:   57.34ms   Result:    Application 'notepad' launched successfully.
Latency:   73.83ms   Result:    Application 'notepad' launched successfully.

> echo n | python main.py ask "write note phase five check"
  [CONFIRMATION REQUIRED] SENSITIVE ACTION PROPOSED
  Tool Name:   write_note
  ...
  Authorize this action? [y/N]:
Result:    Error: Safety Gate: Execution rejected: Human confirmation declined for sensitive tool 'write_note'.
exit=1
```

**Note on the `open notepad` failure.** It happened once. In that run `subprocess.Popen` for
`C:\Windows\System32\notepad.exe` didn't return within the executor's 10 s per-tool timeout, and the
executor returned a graceful error, as designed. I couldn't reproduce it: all 6 reruns after it
(3 while investigating, then the 3 recorded above) and the Phase 0 run (284 ms) succeeded. Executable resolution
takes about 0 s. **Cause not determined.** The audit log for the successful reruns shows
`"confirmation_result": "auto_approved_direct_command", "execution_status": "success", "source": "user_direct"`.

## 6. Golden eval: graph vs brain

```
> python main.py eval --compare
       JARVIS BENCHMARK & EVALUATION REPORT (engine: brain)
 Total Evaluation Cases:        58
 Rule Router Deterministic Rate: 44.83% (~70% target)
 Semantic Router Rate:          8.62%
 LLM Invocation Fallback Rate:   46.55%
 Mean Latency:                  29.87 ms
 p95 Latency:                   40.22 ms
       JARVIS BENCHMARK & EVALUATION REPORT (engine: graph)
 Total Evaluation Cases:        58
 Rule Router Deterministic Rate: 44.83% (~70% target)
 Semantic Router Rate:          8.62%
 LLM Invocation Fallback Rate:   46.55%
 Mean Latency:                  20.99 ms
 p95 Latency:                   25.13 ms

 Engine comparison: brain vs graph over 58 cases
 Rule and semantic routing: IDENTICAL (layer and tool match for every case)
eval exit=0
```

Both engines run without an LLM and with a deny-all gate, so no sensitive tool ran. Safe tools did
run for real (a github.com tab, weather and GitHub read-only API calls). The rule-router rate is
44.83%, below the "~70% target" printed by the eval and below the 70.69% the old README claimed.
That earlier number was not reproducible.

## 7. RAG retrieval eval

```
> python main.py eval-rag
 Embedder:        hash:256  (vector search: sqlite-vec)
 Indexed:         8 files, 8 chunks
 Questions:       15
 hit@1:           0.8
 hit@4:           1.0
 MRR:             0.872
 [~  ] rank=3  tadka ke liye kaunsa masala lagta hai  -> expected dal_tadka_recipe.md
 [~  ] rank=2  When is the MCP server demo deadline?  -> expected orvis_meeting_notes.md
 [~  ] rank=4  Raat ko internet band ho jaye toh kya restart karna hai?  -> expected wifi_router_notes.md
 (the other 12 at rank 1)

> python main.py eval-rag --embedder ollama
 Embedder:        ollama:bge-m3  (vector search: sqlite-vec)
 Indexed:         8 files, 8 chunks
 Questions:       15
 hit@1:           1.0
 hit@4:           1.0
 MRR:             1.0
 (all 15 at rank 1, including the 4 Hinglish questions)
```

The fixtures are short, so each file is one chunk: these numbers measure file-level retrieval.
Chunk boundaries and overlap are covered by `test_chunk_boundaries_and_overlap`.

## 8. Live LLM checks (qwen2.5:3b via Ollama)

`cli` with three piped turns, one session thread:

```
jarvis> (my name is Yash and my exam is DBMS on 12 January)
It seems like you need help with your exam preparation for DBMS. Given that your exam is on 12 January, how can I assist you further? ...
  (layer=llm_agent in 17317.6ms, LLM=True, steps=2, tools=['get_time'])

jarvis> (which exam do I have and when? and what is my name?)
You mentioned that your exam is for DBMS on 12 January. Your name is Yash. Please let me know if you need resources or notes for your exam.
  (layer=llm_agent in 4183.7ms, LLM=True, steps=1, tools=[])

jarvis> (calculate 25 * 14)
25 * 14 = 350
  (layer=rule_router in 26.2ms, LLM=False, steps=0, tools=['calculator'])
```

`ask` from indexed notes. A scratch notes folder held 4 of the eval fixtures plus a planted `.env`,
which the indexer skipped as prohibited. It was indexed with `bge-m3` through a scratch `--config`:

```
> python main.py --config <scratch>\settings.yaml ask "From my notes: what is the Wi-Fi channel for the 5 GHz network? Name the file."
Layer:     llm_agent
Latency:   8471.13ms
Steps:     2
Tools Used:['search_documents']
Result:    The Wi-Fi channel for the 5 GHz network named "Orvis-5G" is 36. This information is found in the file `wifi_router_notes.md`.
```

Before the rebuild, the same index (built earlier with the `hash` embedder) was refused:
`[ERROR] Indexing failed: The document index was built with embedder 'hash:256', but 'ollama:bge-m3' is configured. Run: python main.py index --rebuild`.

## 9. MCP

stdio. The client used `langchain-mcp-adapters` / the MCP Python SDK and started the server from
a different folder (`...\scratchpad`):

```
[stdio] tools: ['get_time', 'get_date', 'calculator', 'find_file', 'list_folder', 'search_documents', 'recall', 'list_reminders']
[stdio] get_time{} -> isError=False: The current time is 05:10:41 PM (India Standard Time).
[stdio] calculator{'expression': '25 * 14'} -> isError=False: 25 * 14 = 350
[stdio] write_note{'title': 'x', 'content': 'y'} -> isError=True: Unknown tool: write_note
```

streamable-http (`python main.py mcp-server --transport streamable-http --port 8765`):

```
[http] tools: ['get_time', 'get_date', 'calculator', 'find_file', 'list_folder', 'search_documents', 'recall', 'list_reminders']
[http] get_time{} -> isError=False: The current time is 05:11:44 PM (India Standard Time).
[http] calculator{'expression': '25 * 14'} -> isError=False: 25 * 14 = 350
[http] write_note{'title': 'x', 'content': 'y'} -> isError=True: Unknown tool: write_note
  TCP    127.0.0.1:8765         0.0.0.0:0              LISTENING       5936

> python main.py mcp-server --transport streamable-http --host 0.0.0.0
[ERROR] Refusing to bind MCP server to '0.0.0.0'. Only loopback hosts are allowed: ['127.0.0.1', '::1', 'localhost'].
exit=2
```

Covered by tests (in the suite above, not repeated by hand):
- A sensitive tool that is exposed via `allow_sensitive` is refused over stdio (deny-all handler), with `isError=True` and "Safety Gate" in the text.
- The same session keeps working afterwards.
- A dangerous tool in `exposed_tools` stops the server from starting.
- MCP client tools run only through the gate; a denied call never reaches the server.

**MCP Inspector / Claude Desktop: NOT RUN.** The Inspector is fetched from npm with `npx`, which
downloads and runs a package; adding Orvis to Claude Desktop means editing
`%APPDATA%\Claude\claude_desktop_config.json`. Neither was approved during this work. The README
documents both setups.
