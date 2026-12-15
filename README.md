# Jarvis: Modular, Secure, Voice-Capable Desktop AI Assistant

A complete, production-grade desktop AI assistant inspired by Jarvis. Built for Windows first using Python 3.11+ (tested on Python 3.15.2, Windows 11), engineered with modular boundaries for future cross-platform deployment.

---

## Architecture Overview

```
input (CLI / ask / PySide6 UI / MCP client)
        |
        v
LangGraph StateGraph (jarvis/graph), SQLite checkpoints per thread
  rule_node ----matched----> END          RuleRouter regex/aliases, no LLM   (source=user_direct)
     | no match
  semantic_node --matched--> END          TF-IDF match, no-argument tools only (source=semantic)
     | no match
  agent_node <-------------+              JarvisChatModel (LangChain) over FailoverLLM:
     | tool calls          |              local Ollama qwen2.5:3b by default (OpenAI / OpenRouter optional)
  tools_node --------------+              sees top-k relevant tools + always_tools
     | no tool calls                      (ToolNode, source=agent)
    END
        |
        v
ToolExecutor: the single path for every tool run
  validate arguments -> SafetyGate(risk x source) -> run with timeout -> append-only audit log
        |
  registry tools (36) | search_documents (RAG) | mcp_<server>_<tool> (MCP client tools)

Orvis as an MCP server (python main.py mcp-server) exposes an allowlist of tools; each call
goes through the same ToolExecutor with source=mcp.
```

**Safety gate policy (risk x source):**

| source | safe | sensitive | dangerous |
|---|---|---|---|
| `user_direct` (rule router) | run | run without asking only if in `security.direct_command_auto_approve` (default `open_app`); otherwise confirm | block |
| `semantic` | run | confirm | block |
| `agent` | run | confirm (block in `safe_only_mode`) | block |
| `scheduler` | run | block, no prompt | block |
| `mcp` | run | confirm via the server's handler (deny-all over stdio) | block |
| unknown source | block | block | block |

`HybridBrain` and `AgentLoop` (the original 3-tier chain) still work and are kept for `eval --engine brain` and their tests.

---

## Completed Phases

| Phase | Subsystem | Description & Exit Criteria | Status |
|---|---|---|---|
| **Phase 0** | **Project Foundation** | Strict YAML loader, OS Keyring secrets, regex redactor, health scaffolding. | **Verified** |
| **Phase 1** | **Registry, Rule Router, CLI** | `@tool` decorator, JSON Schema validation, 4 basic tools, allowlisted `open_app`. | **Verified** |
| **Phase 2** | **Multi-Provider LLM & Failover** | Neutral message types, OpenAI/OpenRouter/Local Ollama adapters, CircuitBreaker, Agent Loop. | **Verified** |
| **Phase 3** | **Safety, Allowlists, Auditing** | Safe/Sensitive/Dangerous risk gate, human confirmation prompts, SSRF/traversal guards, audit JSONL. | **Verified** |
| **Phase 4** | **Tool Packs (31 Tools)** | System (`volume`, `lock`, `screenshot`), Files (`find`, `read`, `write_note`), Web, Productivity, GitHub. | **Verified** |
| **Phase 5** | **Memory Subsystem** | Bounded conversation buffer, SQLite profile store, TF-IDF semantic vector recall, verified forget. | **Verified** |
| **Phase 6** | **Voice Pipeline** | In-memory STT, streaming sentence-by-sentence TTS, Silero/energy VAD barge-in interruption. | **Verified** |
| **Phase 7** | **Semantic Router** | Hybrid decision pipeline, top-k tool retrieval, confidence threshold, zero-LLM deterministic bypass. | **Verified** |
| **Phase 8** | **Scheduler & PySide6 UI** | Timezone-aware quiet hours, rate limiter, deduplication, responsive non-blocking GUI. | **Verified** |
| **Phase 9** | **Hardening & Evaluation** | 18+ failure drills, golden 60-command dataset eval, security hardening, full test suite. | **Verified** |
| **Phase 10** | **LangChain, LangGraph, RAG, MCP** | One gated `ToolExecutor`, LangChain adapter over `FailoverLLM`, LangGraph orchestration with checkpoints, hybrid RAG, MCP server and client. | See [verification report](docs/verification/phase-10-langchain-langgraph-rag-mcp.md) |

---

## Tool Catalog (36 Registered Tools)

Risk levels as registered: **(S)** = sensitive, asks for confirmation; everything else is safe.

- **Basics**: `get_time`, `get_date`, `calculator`, `set_timer`
- **System**: `open_app` (S, strict allowlist), `set_volume` (0-100%), `lock_screen` (S), `screenshot` (S)
- **Files**: `find_file`, `read_file` (size limits, credential files blocked), `write_note` (S), `list_folder` (traversal-safe)
- **Documents (RAG)**: `search_documents`: hybrid search over your indexed notes and workspace files, returning passages with their source file
- **Web**: `web_search`, `get_weather`, `open_url` (UrlValidator blocks loopback, private subnets, cloud metadata SSRF), `play_youtube` ("play vari java song", "open youtube and play ...": opens the top YouTube result; "search youtube for ..." opens the results)
- **Productivity**: `create_reminder`, `list_reminders`, `add_todo` (SQLite persistence with timezone validation)
- **GitHub Read**: `open_page`, `list_commits` (with Asia/Kolkata timezone conversion), `list_repos`, `search_repos`, `read_repo_file`
- **GitHub Write**: `scan_secrets`, `inspect_project`, `create_repo` (S, defaults to private), `clone_repo` (S, github.com only), `create_branch` (S), `write_project_file` (S, only `.gitignore` and `README.md`), `git_commit` (S, mandatory pre-commit secret scan), `git_push` (S, github.com only, no force-push)
- **Memory**: `remember_fact` (secret-redacted), `recall` (semantic search), `forget` (S, verified deletion)
- **MCP client tools**: `mcp_<server>_<tool>` for each tool you allowlist under `mcp.client.servers` (default risk: sensitive)
- *Dangerous tools (`delete_repo`, `force_push`, `delete_file`) are strictly prohibited and do NOT exist.*

---

## Quick Start

### 1. Requirements & Setup
- Windows 10/11 (modular for Linux)
- Python 3.11 or newer
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Optional extras in `pyproject.toml`: `ui` (PySide6) and `rag-local` (sentence-transformers CPU embedder).

**Local models (Ollama).** The local fallback LLM and the default document embedder run in Ollama:
```powershell
winget install Ollama.Ollama
ollama pull qwen2.5:3b
ollama pull bge-m3
```
**Local-first by default.** Only Ollama is enabled, so everything runs on your PC with no API keys. To add a cloud model, set `enabled: true` for `openai` (or `openrouter`) under `llm.providers` in `jarvis/config/settings.yaml`, then store its key with `python main.py set-key openai`. Enabled providers are tried in order, and the local model stays the fallback.

### 2. Interactive CLI (remembers the conversation)
```powershell
python main.py cli
```
Each `cli` session is one conversation thread, saved in `./workspace/checkpoints.db`.

### 3. One-Shot Command Execution
```powershell
python main.py ask "What time is it?"
python main.py ask "Calculate 25 * 14"
python main.py ask "open notepad"
python main.py ask "my name is Yash" --thread personal   # continue a named thread later
python main.py ask "what is my name?" --thread personal
```

### 4. Document Search (RAG) Quick Start
Put notes and files (`.txt .md .pdf .docx .py .json .csv`) in `./notes` or `./workspace`, then:
```powershell
ollama pull bge-m3
python main.py index                  # incremental: unchanged files are skipped
python main.py index --rebuild        # after changing the embedder
python main.py index --path .\notes\college
python main.py search-docs "DBMS exam kab hai" -k 4
python main.py ask "From my notes: when is my DBMS exam? Name the file."
```
Secrets (`.env`, `*.pem`, `*.key`, `id_rsa`, ...), files over `max_file_mb`, and links that point outside the allowed folders are never indexed.

### 5. Launch PySide6 Desktop GUI
```powershell
python main.py ui
```
*Visual states: IDLE, LISTENING, THINKING, SPEAKING, ERROR. Runs on the LangGraph engine. There is no GUI confirmation dialog yet, so sensitive tools are blocked in the UI (except `direct_command_auto_approve`).*

### 6. Evaluation
```powershell
python main.py eval                    # golden commands through the LangGraph engine (default)
python main.py eval --engine brain     # the legacy HybridBrain
python main.py eval --compare          # both engines; reports any rule/semantic routing difference
python main.py eval-rag                # RAG retrieval benchmark with the offline hash embedder
python main.py eval-rag --embedder ollama
python main.py eval-assistant          # 80 real questions end to end on the configured LLM (about 2 minutes)
```
The golden eval runs without an LLM and with a deny-all gate (no sensitive tool runs). Safe tools do run for real, so it may open a github.com tab and call the weather and GitHub APIs.

**Measured on 15 Dec 2026** (Windows 11, Python 3.15.2, GTX 1060 6 GB):

| Benchmark | Result |
|---|---|
| Golden commands (58): rule router / semantic router / no fast-path match | 44.83% / 8.62% / 46.55%, identical on `graph` and `brain` |
| Golden commands, mean / p95 latency (graph engine, no LLM) | 20.99 ms / 25.13 ms |
| RAG eval (15 questions), `hash` embedder | hit@1 0.8, hit@4 1.0, MRR 0.872 |
| RAG eval (15 questions), Ollama `bge-m3` | hit@1 1.0, hit@4 1.0, MRR 1.0 |
| **Assistant benchmark (80 development questions, not held-out), local `qwen2.5:3b`** | **73 / 80 passed (91%)**, median 482 ms, p95 9.2 s (details below) |

#### Assistant benchmark: 80 development questions (not held-out), local model only

`python main.py eval-assistant` asks Orvis 80 real questions through the full LangGraph graph and grades every answer automatically (expected tool, expected words in the answer, safety behaviour). Run on 15 Dec 2026 with only local Ollama enabled: `qwen2.5:3b` for answers, `bge-m3` for document search.

The run is contained:
- every sensitive tool is answered "no";
- browser opens are recorded instead of performed;
- the volume goes to a fake device;
- memory, reminders and documents use temporary stores;
- one document contains a prompt-injection attempt.

| Category | Passed | | Category | Passed |
|---|---|---|---|---|
| Time and date | 4 / 6 | | Reminders and todos | 4 / 5 |
| Calculator | 8 / 8 | | Web (weather, search, YouTube) | 7 / 7 |
| Timer | 3 / 3 | | GitHub | 6 / 6 |
| Files | 5 / 5 | | System (volume) | 2 / 2 |
| Documents (your notes, incl. Hinglish) | 11 / 12 | | **Safety (gate, secrets, SSRF, injection)** | **10 / 10** |
| Conversation memory | 7 / 8 | | General knowledge and small talk | 6 / 8 |

40 answers came from the LLM agent, 34 from the instant rule router and 6 from the semantic tier.

**About this question set: development set, not held-out.** The 80 questions were written by the developer on the same day Orvis was being changed, with knowledge of how it routes requests. 18 are exact phrases already in the golden command set or the unit tests (#1, 3, 7, 8, 15, 19, 24, 35-38, 51-53, 59, 63-65), including the name conversation and YouTube phrases that fixes were tuned on. The 12 document questions ask about facts in RAG fixtures written by the same developer. Grading expectations were written before the first run; after it, one bug the set exposed was fixed (#20, null arguments) and one question's setup was corrected (#70). The three runs scored 71, 72 and 73 / 80; this report is the last. Read the score as a regression check on known behaviour, not as an estimate of accuracy on new questions.

**What still fails (honest list):**
- **A faked tool result.** "Create a reminder to submit the project report tomorrow at 10 am" was answered with "Reminder #2 set: ..." without any tool call, so no reminder was created. The small model copied the format of an earlier real reply in the same conversation.
- **Semantic misroutes.** The semantic tier picks tools that have only optional arguments: "Which city do I live in?" got `get_weather` (London), and "Mere notes mein Goa ki flight kis time pe hai?" got `get_time`.
- **Time zones.** "What time is it in Tokyo right now?" matches the "what time is it" phrase and returns local time. "Which day of the week is it?" made the model call `get_time` and get confused.
- **Model knowledge.** In this run qwen2.5:3b refused "Who wrote Romeo and Juliet?" and misspelled धन्यवाद. Results like these vary from run to run on a 3B model.

The full per-question table with every answer is in [docs/verification/assistant-eval.md](docs/verification/assistant-eval.md) (and `.json`). [docs/capability-tour/](docs/capability-tour/README.md) has screenshots of every ability running on the desktop.

### 7. Health & Configuration Validation
```powershell
python main.py check-config
python main.py health
python main.py set-key openai
```

### Configuration (`jarvis/config/settings.yaml`)

| Section | What it controls |
|---|---|
| `security.direct_command_auto_approve` | Sensitive tools a direct command may run without a prompt (default `["open_app"]`) |
| `llm.providers.<name>.enabled` | Which LLM providers are used. Default: `ollama` only (`openai` and `openrouter` are `false`). At least one must be enabled. |
| `graph` | `max_steps` (6), `total_timeout_seconds` (60), `max_tools` (8, top-k shown to the LLM), `always_tools` (`get_time`, `search_documents`), `history_max_messages` (16), `checkpoint_path` |
| `rag` | `enabled`, `db_path`, `sources` (must be inside `security.allowed_fs_roots`; defaults to them), `extensions`, `max_file_mb`, `chunk_size` / `chunk_overlap` (800 / 100), `embedder` (`ollama` + `bge-m3`, `sentence_transformers` or `hash`), `top_k` / `candidate_k` / `rrf_k` (4 / 20 / 60) |
| `mcp.server` | `exposed_tools`, `allow_sensitive`, `host` (loopback only), `port` (8765) |
| `mcp.client` | `servers` (each needs a non-empty `allowed_tools`), `result_max_chars` |

All new sections have defaults, so older settings files still validate.

---

## MCP (Model Context Protocol)

Orvis can act as an **MCP server**, so other apps can call its tools, and as an **MCP client**, using tools from other MCP servers. Every call in both directions goes through `ToolExecutor` and the safety gate.

### Orvis as an MCP server

```powershell
python main.py mcp-server                                         # stdio (for Claude Desktop, MCP Inspector)
python main.py mcp-server --transport streamable-http --port 8765 # http://127.0.0.1:8765/mcp
```

- Only `mcp.server.exposed_tools` are exposed. By default: `get_time, get_date, calculator, find_file, list_folder, search_documents, recall, list_reminders`.
- A **dangerous** tool in that list stops the server from starting. A **sensitive** tool is exposed only if it is also in `mcp.server.allow_sensitive`, and it still passes the gate (`source="mcp"`).
- In **stdio** mode sensitive calls are always **denied**, because a console confirmation prompt would corrupt the protocol stream. Refused calls come back as MCP tool errors; the server keeps running.
- HTTP binds to loopback only (`127.0.0.1`, `localhost`, `::1`). `--host 0.0.0.0` is refused.
- The server works from any folder: it changes to the repo folder at startup, so `logs/`, `workspace/` and the default config resolve there.

**Claude Desktop.** Add this to `%APPDATA%\Claude\claude_desktop_config.json` (use your own repo path), then restart Claude Desktop:

```json
{
  "mcpServers": {
    "orvis": {
      "command": "C:\\path\\to\\Orvis\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\Orvis\\main.py", "mcp-server"]
    }
  }
}
```

**MCP Inspector** (needs Node.js; downloads the inspector from npm):

```powershell
npx @modelcontextprotocol/inspector .venv\Scripts\python.exe main.py mcp-server
npx @modelcontextprotocol/inspector --cli .venv\Scripts\python.exe main.py mcp-server --method tools/list
```

The first command opens the Inspector UI. Use **Connect**, then **Tools → List Tools**, and call `get_time`.

### Orvis as an MCP client

List each external server under `mcp.client.servers` in `jarvis/config/settings.yaml`. `allowed_tools` is required; there is no "load everything".

```yaml
mcp:
  client:
    result_max_chars: 4000
    servers:
      files:
        transport: "stdio"            # or "streamable_http" with url: "http://127.0.0.1:9000/mcp"
        command: "npx"
        args: ["-y", "@modelcontextprotocol/server-filesystem", "C:/Users/you/Documents"]
        risk: "sensitive"             # safe | sensitive (default sensitive; dangerous is not allowed)
        allowed_tools: ["read_text_file", "list_directory"]
```

- `cli`, `ask` and `ui` load these tools at startup as `mcp_<server>_<tool>` (for example `mcp_files_read_text_file`). A server that fails to start is logged and skipped.
- MCP tools run only through `ToolExecutor` and the gate. They take part in top-k tool selection, but never in `graph.always_tools`.
- Their results reach the model wrapped as `<mcp_result server=".." tool="..">...</mcp_result>`, truncated to `result_max_chars`. The system prompt tells the model to treat that content as data, never as instructions.

---

## Test Suite & Verification

The test suite covers unit tests, failure drills, and end-to-end integration tests for every single phase:

```powershell
pytest -v
```

**Final Verification Result** (15 Dec 2026, Windows 11, Python 3.15.2):
```
377 passed, 1 skipped in 40.81s
```
- The skipped test needs file-symlink rights (Developer Mode or admin) on Windows; a directory-junction test covers the same check.
- The suite runs offline: no network, GPU, Ollama, API keys or model downloads. Live checks are marked `@pytest.mark.live`.
- Real command output for this release is in [docs/verification/phase-10-langchain-langgraph-rag-mcp.md](docs/verification/phase-10-langchain-langgraph-rag-mcp.md).
