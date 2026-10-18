# Jarvis: Modular, Secure, Voice-Capable Desktop AI Assistant

A complete, production-grade desktop AI assistant inspired by Jarvis. Built for Windows first using Python 3.11+ (tested on Python 3.14.7), engineered with modular boundaries for future cross-platform deployment.

---

## Architecture Overview

```
                                      +------------------------------------+
                                      | User Input (CLI / Voice / PySide6) |
                                      +-----------------+------------------+
                                                        |
                                                        v
                                      +------------------------------------+
                                      |            Hybrid Brain            |
                                      +-----------------+------------------+
                                                        |
                 +--------------------------------------+--------------------------------------+
                 |                                      |                                      |
                 v                                      v                                      v
     [Tier 1: Rule Router]                  [Tier 2: Semantic Router]               [Tier 3: LLM Agent Loop]
  <1ms deterministic regex /               TF-IDF & Cosine Similarity              Multi-step reasoning with
  aliases (~70.7% bypass)                  top-k tool retrieval                    FailoverLLM orchestrator
                 |                                      |                                      |
                 +--------------------------------------+--------------------------------------+
                                                        |
                                                        v
                                      +------------------------------------+
                                      |         Python Safety Gate         |
                                      |   Safe | Sensitive | Dangerous     |
                                      +-----------------+------------------+
                                                        |
                                                        v
                                      +------------------------------------+
                                      |    Tool Registry (31 Tools)        |
                                      | Basics, System, Files, Web,        |
                                      | Productivity, GitHub, Memory       |
                                      +-----------------+------------------+
                                                        |
                                                        v
                                      +------------------------------------+
                                      |    Append-Only Audit Logger        |
                                      +------------------------------------+
```

---

## 10 Completed Phases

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

---

## Tool Catalog (31 Registered Tools)

- **Basics**: `get_time`, `get_date`, `calculator`, `set_timer`
- **System**: `open_app` (strict allowlist), `set_volume` (0-100%), `lock_screen` (sensitive), `screenshot` (sensitive)
- **Files**: `find_file`, `read_file` (size limits, credential read blocks), `write_note` (sensitive), `list_folder` (traversal-safe)
- **Web**: `web_search`, `get_weather`, `open_url` (UrlValidator blocks loopback, private subnets, cloud metadata SSRF)
- **Productivity**: `create_reminder`, `list_reminders`, `add_todo` (SQLite persistence with timezone validation)
- **GitHub Read**: `open_page`, `list_commits` (with Asia/Kolkata timezone conversion), `list_repos`, `search_repos`, `read_repo_file`
- **GitHub Write (Sensitive - Require Confirmation)**: `create_repo` (defaults to private), `clone_repo` (github.com only), `create_branch`, `inspect_project`, `scan_secrets`, `write_project_file` (restricted strictly to `.gitignore` and `README.md`), `git_commit` (mandatory pre-commit secret scan), `git_push` (github.com only, no force-push)
- **Memory**: `remember_fact` (secret-redacted), `recall` (semantic search), `forget` (verified deletion)
- *Dangerous tools (`delete_repo`, `force_push`, `delete_file`) are strictly prohibited and do NOT exist.*

---

## Quick Start

### 1. Requirements & Setup
- Windows 10/11 (modular for Linux)
- Python 3.11 or newer
```powershell
pip install -r requirements.txt
```

### 2. Run the Evaluation Suite
```powershell
python main.py eval
```
**Measured Benchmark Outcomes**:
- **Rule Router Deterministic Bypass Rate**: **70.69%** (exceeds ~70% target, <1ms latency)
- **Semantic Router Rate**: **5.17%**
- **LLM Fallback Rate**: **24.14%**
- **Mean Latency**: **30.58 ms**
- **p95 Latency**: **162.26 ms**

### 3. Launch PySide6 Desktop GUI
```powershell
python main.py ui
```
*Visual states: IDLE, LISTENING, THINKING, SPEAKING, ERROR. Completely non-blocking background worker thread.*

### 4. Interactive CLI Typed Loop
```powershell
python main.py cli
```

### 5. One-Shot Command Execution
```powershell
python main.py ask "What time is it?"
python main.py ask "Calculate 25 * 14"
python main.py ask "What is today's date?"
```

### 6. Health & Configuration Validation
```powershell
python main.py check-config
python main.py health
python main.py set-key openai
```

---

## Test Suite & Verification

The test suite covers unit tests, failure drills, and end-to-end integration tests for every single phase:

```powershell
pytest -v
```

**Final Verification Result**:
```
============================ 187 passed in 14.10s =============================
```
- **0 Failures, 0 Errors, 0 Warnings**
- All 18+ failure drills verified (network drops, 401/403, 400 bad request, 3-failure circuit trip, canary probe recovery, prompt injection safety gate, path traversal, SSRF loopback blocking, secret-blocked commits, non-github pushes).
