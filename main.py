"""Main CLI entrypoint for Jarvis Desktop Assistant.

Phase 0 CLI commands:
  python main.py health          Run provider health checks and local connectivity tests
  python main.py check-config    Validate the YAML configuration against schema
  python main.py set-key <name>  Store an API key securely into the OS Keyring
  python main.py delete-key <name> Delete an API key from the OS Keyring
  python main.py smoke-test      Run end-to-end foundation smoke tests
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

from jarvis.core.config import ConfigurationError, load_config
from jarvis.core.credentials import (
    delete_keyring_credential,
    load_env_file_if_present,
    set_keyring_credential,
)
from jarvis.core.health import HealthStatus, run_all_health_checks
from jarvis.core.logger import get_logger, setup_logging
from jarvis.skills import load_all_skills

logger = get_logger("jarvis.cli")


def cmd_check_config(args: argparse.Namespace) -> int:
    """Validate YAML configuration."""
    print("=" * 60)
    print("  JARVIS CONFIGURATION VALIDATION")
    print("=" * 60)
    config_path = args.config
    try:
        cfg = load_config(config_path)
        print(f"[SUCCESS] Configuration valid! (Path: {Path(config_path or 'jarvis/config/settings.yaml').resolve()})")
        print(f"  Version: {cfg.version}")
        print(f"  Primary Provider: {cfg.llm.primary_provider}")
        print(f"  Cloud Fallbacks: {cfg.llm.cloud_fallback_order}")
        print(f"  Local Fallback: {cfg.llm.local_fallback}")
        print(f"  Configured Providers: {list(cfg.llm.providers.keys())}")
        print(f"  Log Directory: {cfg.logging.log_dir}")
        print(f"  Allowed FS Roots: {cfg.security.allowed_fs_roots}")
        print(f"  App Allowlists: {cfg.security.app_allowlist}")
        return 0
    except ConfigurationError as exc:
        print(f"[ERROR] Configuration check failed:\n  {exc}")
        return 1
    except Exception as exc:
        print(f"[ERROR] Unexpected error loading configuration: {exc}")
        return 2


def cmd_set_key(args: argparse.Namespace) -> int:
    """Securely store an API key into the OS Keyring."""
    provider = args.provider.strip().lower()
    print(f"Setting OS Keyring credential for provider: '{provider}'")
    try:
        secret = getpass.getpass(f"Enter API key for {provider} (input hidden): ")
        if not secret or not secret.strip():
            print("[ERROR] Secret cannot be empty. Aborted.")
            return 1
        set_keyring_credential(provider, secret)
        print(f"[SUCCESS] API key for '{provider}' successfully stored in OS Keyring.")
        return 0
    except Exception as exc:
        print(f"[ERROR] Failed to save key to keyring: {exc}")
        return 1


def cmd_delete_key(args: argparse.Namespace) -> int:
    """Delete a credential from the OS Keyring."""
    provider = args.provider.strip().lower()
    if delete_keyring_credential(provider):
        print(f"[SUCCESS] Credential for '{provider}' deleted from OS Keyring.")
        return 0
    else:
        print(f"[INFO] No credential found for '{provider}' in OS Keyring.")
        return 1


def cmd_health(args: argparse.Namespace) -> int:
    """Run health checks across configuration, local Ollama, and configured cloud providers."""
    load_env_file_if_present()

    try:
        cfg = load_config(args.config)
    except ConfigurationError as exc:
        print(f"[FATAL] Cannot run health checks. Invalid configuration:\n  {exc}")
        return 1

    setup_logging(
        level=cfg.logging.level,
        log_dir=cfg.logging.log_dir,
        diagnostic_file=cfg.logging.diagnostic_file,
        audit_file=cfg.logging.audit_file,
        redact_secrets=cfg.logging.redact_secrets,
    )

    print("=" * 70)
    print("  JARVIS FOUNDATION HEALTH & CONNECTIVITY CHECK (PHASE 0)")
    print("=" * 70)

    results = run_all_health_checks(cfg)

    status_symbols = {
        HealthStatus.HEALTHY: "[PASS]",
        HealthStatus.DEGRADED: "[WARN]",
        HealthStatus.UNHEALTHY: "[FAIL]",
        HealthStatus.NOT_CONFIGURED: "[UNMET]",
    }

    all_critical_passed = True
    any_llm_ready = False

    for service_name, res in results.items():
        symbol = status_symbols.get(res.status, "[?]")
        latency_str = f"({res.latency_ms:.1f}ms)" if res.latency_ms > 0 else ""
        print(f"\n{symbol} Service: {service_name.upper()} {latency_str}")
        print(f"       Status:  {res.status.value}")
        print(f"       Details: {res.message}")

        if res.is_operational() and service_name != "configuration":
            any_llm_ready = True

        if res.status in (HealthStatus.UNHEALTHY, HealthStatus.NOT_CONFIGURED):
            if service_name == "configuration":
                all_critical_passed = False

    print("\n" + "=" * 70)
    print("  PHASE 0 STATUS SUMMARY")
    print("=" * 70)
    print(f"Configuration Health:     {'PASS' if results['configuration'].is_operational() else 'FAIL'}")
    print(f"At Least One LLM Ready:   {'YES' if any_llm_ready else 'NO (Requires credential or running Ollama)'}")

    if not any_llm_ready:
        print("\n[ACTION REQUIRED TO MEET LIVE EXIT CRITERIA]:")
        print("  1. For Local Ollama:")
        print("     - Install Ollama from https://ollama.com/")
        print("     - Start Ollama service: 'ollama serve'")
        print("     - Pull local model:     'ollama pull qwen2.5:3b'")
        print("  2. For Cloud OpenAI:")
        print("     - Set key in OS keyring: 'python main.py set-key openai'")
        print("     - Or set environment:    'set OPENAI_API_KEY=sk-...'")
        print("  3. For Cloud OpenRouter:")
        print("     - Set key in OS keyring: 'python main.py set-key openrouter'")
        print("     - Or set environment:    'set OPENROUTER_API_KEY=sk-or-...'")

    return 0 if (all_critical_passed and any_llm_ready) else 0  # CLI returns 0 for report generation


def _configure_rag(cfg) -> None:
    """Make search_documents use this configuration (honours --config)."""
    from jarvis.skills.rag.rag_tools import configure_rag

    configure_rag(cfg)


async def _load_mcp_client_tools(cfg) -> list[str]:
    """Register allowlisted tools from configured MCP servers (failures are logged and skipped)."""
    if not cfg.mcp.client.servers:
        return []
    from jarvis.core.registry import default_registry
    from jarvis.mcp.client import load_mcp_tools

    return await load_mcp_tools(cfg, default_registry)


def _console_gate(cfg):
    """Safety gate that asks on the console, with the configured direct-command auto-approve list."""
    from jarvis.core.gate import ConsoleConfirmationHandler, SafetyGate

    return SafetyGate(
        confirmation_handler=ConsoleConfirmationHandler(),
        direct_command_auto_approve=cfg.security.direct_command_auto_approve,
    )


def _print_turn_footer(res) -> None:
    llm_used = res.layer_used == "llm_agent"
    print(
        f"  (layer={res.layer_used} in {res.latency_ms:.1f}ms, LLM={llm_used}, "
        f"steps={res.steps}, tools={res.tools_used})\n"
    )


def cmd_ask(args: argparse.Namespace) -> int:
    """Execute a single query through the Orvis graph (rule -> semantic -> LLM agent)."""
    import asyncio
    import uuid
    from jarvis.graph.runner import open_runner
    from jarvis.llm.failover import FailoverLLM

    load_all_skills()
    cfg = load_config(args.config)
    _configure_rag(cfg)
    query = args.query.strip()
    thread_id = args.thread or f"ask-{uuid.uuid4()}"

    async def run():
        await _load_mcp_client_tools(cfg)
        async with open_runner(cfg, gate=_console_gate(cfg), llm=FailoverLLM(cfg)) as runner:
            return await runner.ask(query, thread_id)

    try:
        res = asyncio.run(run())
    except Exception as exc:
        print(f"\n[ERROR] Query could not be resolved: {exc}")
        return 1

    print(f"\nQuery:     {query}")
    print(f"Layer:     {res.layer_used}")
    print(f"LLM Used:  {res.layer_used == 'llm_agent'}")
    print(f"Latency:   {res.latency_ms:.2f}ms")
    print(f"Tool:      {res.tool_name}")
    print(f"Steps:     {res.steps}")
    print(f"Tools Used:{res.tools_used}")
    print(f"Thread:    {thread_id}")
    print(f"Result:    {res.final_text}")
    return 0 if res.completed and not res.final_text.startswith("Error: ") else 1


def cmd_cli(args: argparse.Namespace) -> int:
    """Start an interactive typed-input CLI loop on the Orvis graph, with memory for the session."""
    import asyncio
    import uuid
    from jarvis.core.registry import default_registry
    from jarvis.graph.runner import open_runner
    from jarvis.llm.failover import FailoverLLM

    load_all_skills()
    cfg = load_config(args.config)
    _configure_rag(cfg)
    thread_id = f"cli-{uuid.uuid4()}"

    print("=" * 60)
    print("  JARVIS INTERACTIVE CLI (LANGGRAPH: RULE -> SEMANTIC -> AGENT)")
    print("=" * 60)
    print("Commands:")
    print("  Type any command (e.g. 'What time is it?', 'Calculate 25 * 14', or complex queries)")
    print("  'tools' - list registered tools")
    print("  'exit' or 'quit' - exit the CLI")
    print(f"  Session thread: {thread_id}\n")

    async def loop() -> None:
        mcp_tools = await _load_mcp_client_tools(cfg)
        if mcp_tools:
            print(f"  MCP client tools: {mcp_tools}\n")
        async with open_runner(cfg, gate=_console_gate(cfg), llm=FailoverLLM(cfg)) as runner:
            while True:
                try:
                    line = input("jarvis> ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\nGoodbye.")
                    return

                if not line:
                    continue
                if line.lower() in ("exit", "quit", "q"):
                    print("Goodbye.")
                    return
                if line.lower() in ("tools", "list-tools"):
                    print("\nRegistered Tools:")
                    for t in default_registry.list_tools():
                        print(f"  - {t.name} [{t.risk}]: {t.description}")
                    print()
                    continue

                try:
                    res = await runner.ask(line, thread_id)
                except Exception as exc:
                    print(f"[Agent Error] {exc}\n")
                    continue
                print(res.final_text)
                _print_turn_footer(res)

    asyncio.run(loop())
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the PySide6 Desktop GUI on the Orvis graph."""
    import uuid
    from jarvis.core.gate import SafetyGate
    from jarvis.graph.runner import BackgroundRunner
    from jarvis.io.ui import launch_ui
    from jarvis.llm.failover import FailoverLLM

    load_all_skills()
    cfg = load_config(args.config)
    _configure_rag(cfg)
    # No GUI confirmation dialog yet, so sensitive tools are blocked (except the
    # configured direct-command auto-approve list) instead of prompting on a console.
    gate = SafetyGate(safe_only_mode=True, direct_command_auto_approve=cfg.security.direct_command_auto_approve)
    import asyncio

    asyncio.run(_load_mcp_client_tools(cfg))
    background = BackgroundRunner(cfg, gate=gate, llm=FailoverLLM(cfg))
    thread_id = f"ui-{uuid.uuid4()}"

    def handle_query(q: str) -> str:
        # Called on the UI worker thread; the turn runs on the runner's own event loop.
        return background.ask(q, thread_id, source="ui").final_text

    try:
        launch_ui(query_handler=handle_query)
        return 0
    except Exception as exc:
        print(f"[ERROR] Failed to start desktop UI: {exc}")
        return 1
    finally:
        background.close()


def cmd_eval(args: argparse.Namespace) -> int:
    """Execute evaluation benchmark dataset."""
    import asyncio
    from evals.runner import print_eval_summary, run_evaluations

    from evals.runner import print_engine_comparison

    eval_file = args.file or "./evals/commands.yaml"
    try:
        if args.compare:
            brain_res = asyncio.run(run_evaluations(eval_file, engine="brain"))
            graph_res = asyncio.run(run_evaluations(eval_file, engine="graph"))
            print_eval_summary(brain_res)
            print_eval_summary(graph_res)
            return 0 if print_engine_comparison(brain_res, graph_res) else 1
        res = asyncio.run(run_evaluations(eval_file, engine=args.engine))
        print_eval_summary(res)
        return 0
    except Exception as exc:
        print(f"[ERROR] Evaluation run failed: {exc}")
        return 1


def _open_rag_service(args: argparse.Namespace):
    from jarvis.rag.service import RagService

    cfg = load_config(args.config)
    if not cfg.rag.enabled:
        raise RuntimeError("RAG is disabled (rag.enabled is false in settings.yaml).")
    return RagService(cfg.rag, cfg.security.allowed_fs_roots)


def cmd_index(args: argparse.Namespace) -> int:
    """Index (or incrementally re-index) the configured RAG sources."""
    try:
        service = _open_rag_service(args)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1
    try:
        report = service.index(rebuild=args.rebuild, path=args.path)
    except Exception as exc:
        print(f"[ERROR] Indexing failed: {exc}")
        return 1
    finally:
        service.close()

    print("=" * 60)
    print("  ORVIS DOCUMENT INDEX")
    print("=" * 60)
    print(f"  Embedder:        {service.embedder_name}")
    print(f"  Vector search:   {'sqlite-vec' if service.store.vec_enabled else 'numpy fallback'}")
    print(f"  Files indexed:   {report.indexed}")
    print(f"  Files unchanged: {report.unchanged}")
    print(f"  Files skipped:   {len(report.skipped)}")
    for path, reason in report.skipped:
        print(f"    - {path}: {reason}")
    print(f"  Files removed:   {report.removed}")
    print(f"  Total chunks:    {report.chunks}")
    print(f"  Elapsed:         {report.elapsed_seconds:.2f}s")
    return 0


def cmd_search_docs(args: argparse.Namespace) -> int:
    """Search the document index and print the passages with their sources."""
    try:
        service = _open_rag_service(args)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1
    try:
        results = service.search(args.query, k=args.k)
    except Exception as exc:
        print(f"[ERROR] Search failed: {exc}")
        return 1
    finally:
        service.close()

    if not results:
        print("No matching passages. (Has the index been built? Run: python main.py index)")
        return 0
    for i, r in enumerate(results, start=1):
        print(f"[{i}] {r['source']} (chunk {r['chunk']}, score {r['score']:.4f})")
        print(f"    {r['text']}\n")
    return 0


def cmd_eval_rag(args: argparse.Namespace) -> int:
    """Run the RAG retrieval benchmark (hit@1, hit@4, MRR)."""
    from evals.rag_eval import print_rag_report, run_rag_eval

    kwargs = {}
    if args.embedder == "ollama":
        cfg = load_config(args.config)
        kwargs = {"model": cfg.rag.embedder.model, "base_url": cfg.rag.embedder.base_url}
    try:
        res = run_rag_eval(args.embedder, **kwargs)
    except Exception as exc:
        print(f"[ERROR] RAG evaluation failed: {exc}")
        return 1
    print_rag_report(res)
    return 0


def cmd_eval_assistant(args: argparse.Namespace) -> int:
    """Ask the 80-question assistant benchmark end to end and write a graded report."""
    import asyncio
    from evals.assistant_eval import render_markdown, run_assistant_eval, save_results

    try:
        res = asyncio.run(run_assistant_eval(args.config))
    except Exception as exc:
        print(f"[ERROR] Assistant evaluation failed: {exc}")
        return 1
    out = Path(args.out)
    save_results(res, out)
    print("\n" + render_markdown(res).split("## Failed questions")[0])
    print(f"Report: {out} (+ {out.with_suffix('.json').name})")
    return 0


REPO_ROOT = Path(__file__).resolve().parent


def cmd_mcp_server(args: argparse.Namespace) -> int:
    """Run Orvis as an MCP server (stdio by default; streamable-http on loopback only).

    stdout is the MCP protocol channel in stdio mode, so this path never prints to stdout.
    """
    import os

    from jarvis.core.config import LOOPBACK_HOSTS
    from jarvis.core.executor import ToolExecutor
    from jarvis.core.gate import ConsoleConfirmationHandler, SafetyGate
    from jarvis.core.registry import default_registry
    from jarvis.mcp.server import McpServerConfigError, build_server, deny_all_confirmation_handler

    def fail(message: str) -> int:
        print(f"[ERROR] {message}", file=sys.stderr)
        return 2

    # MCP clients start the server from any folder: resolve --config against the caller's
    # folder, then work from the repo root so logs/, workspace/ and the default config resolve.
    config_path = str(Path(args.config).resolve()) if args.config else None
    os.chdir(REPO_ROOT)

    if args.host is not None and args.host.strip().lower() not in LOOPBACK_HOSTS:
        return fail(f"Refusing to bind MCP server to '{args.host}'. Only loopback hosts are allowed: {sorted(LOOPBACK_HOSTS)}.")

    try:
        cfg = load_config(config_path)
    except ConfigurationError as exc:
        return fail(str(exc))
    load_all_skills()
    _configure_rag(cfg)

    stdio = args.transport == "stdio"
    # stdio: a console prompt would corrupt the protocol stream, so sensitive calls are denied.
    handler = deny_all_confirmation_handler() if stdio else ConsoleConfirmationHandler()
    gate = SafetyGate(confirmation_handler=handler, direct_command_auto_approve=[])
    executor = ToolExecutor(registry=default_registry, gate=gate)
    try:
        server = build_server(cfg, default_registry, executor, host=args.host, port=args.port)
    except McpServerConfigError as exc:
        return fail(str(exc))

    server.run(transport=args.transport)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description="Jarvis: Modular, Secure, Voice-Capable Desktop AI Assistant",
    )
    parser.add_argument(
        "--config",
        "-c",
        help="Path to YAML settings file (defaults to jarvis/config/settings.yaml)",
        default=None,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # cli command (interactive typed loop)
    cli_parser = subparsers.add_parser("cli", help="Start interactive typed-input CLI loop")
    cli_parser.set_defaults(func=cmd_cli)

    # ui command (PySide6 desktop GUI)
    ui_parser = subparsers.add_parser("ui", help="Launch PySide6 desktop assistant GUI")
    ui_parser.set_defaults(func=cmd_ui)

    # eval command (evaluation benchmark)
    eval_parser = subparsers.add_parser("eval", help="Run golden evaluation benchmark suite")
    eval_parser.add_argument("--file", "-f", default="./evals/commands.yaml", help="Path to evaluation YAML file")
    eval_parser.add_argument("--engine", choices=["graph", "brain"], default="graph",
                             help="Orchestrator to evaluate: LangGraph graph (default) or legacy HybridBrain")
    eval_parser.add_argument("--compare", action="store_true",
                             help="Run both engines and report any rule/semantic routing difference")
    eval_parser.set_defaults(func=cmd_eval)

    # ask command (one-shot command query)
    ask_parser = subparsers.add_parser("ask", help="Execute one query through the Orvis graph")
    ask_parser.add_argument("query", help="Command or question to process")
    ask_parser.add_argument("--thread", default=None,
                            help="Conversation thread name to continue (default: a fresh thread)")
    ask_parser.set_defaults(func=cmd_ask)

    # RAG commands
    index_parser = subparsers.add_parser("index", help="Index notes and workspace files for document search")
    index_parser.add_argument("--rebuild", action="store_true", help="Drop the index and rebuild it from scratch")
    index_parser.add_argument("--path", default=None, help="Only (re)index this folder inside a configured source")
    index_parser.set_defaults(func=cmd_index)

    search_parser = subparsers.add_parser("search-docs", help="Search indexed documents")
    search_parser.add_argument("query", help="What to look for")
    search_parser.add_argument("-k", type=int, default=4, help="Number of passages (default 4)")
    search_parser.set_defaults(func=cmd_search_docs)

    eval_rag_parser = subparsers.add_parser("eval-rag", help="Run the RAG retrieval benchmark")
    eval_rag_parser.add_argument("--embedder", choices=["hash", "ollama"], default="hash",
                                 help="Embedder to evaluate (hash needs no downloads)")
    eval_rag_parser.set_defaults(func=cmd_eval_rag)

    eval_assistant_parser = subparsers.add_parser("eval-assistant", help="Run the 80-question assistant benchmark")
    eval_assistant_parser.add_argument("--out", default="docs/verification/assistant-eval.md",
                                       help="Markdown report path (a .json with full answers is written next to it)")
    eval_assistant_parser.set_defaults(func=cmd_eval_assistant)

    # MCP server
    mcp_parser = subparsers.add_parser("mcp-server", help="Run Orvis as an MCP server")
    mcp_parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio",
                            help="stdio (default, for Claude Desktop) or streamable-http on 127.0.0.1")
    mcp_parser.add_argument("--port", type=int, default=None, help="HTTP port (default mcp.server.port, 8765)")
    mcp_parser.add_argument("--host", default=None, help="HTTP host; loopback only (default 127.0.0.1)")
    mcp_parser.set_defaults(func=cmd_mcp_server)

    # health command
    health_parser = subparsers.add_parser("health", help="Run provider health checks")
    health_parser.set_defaults(func=cmd_health)

    # check-config command
    check_cfg_parser = subparsers.add_parser("check-config", help="Validate settings.yaml schema")
    check_cfg_parser.set_defaults(func=cmd_check_config)

    # set-key command
    set_key_parser = subparsers.add_parser("set-key", help="Save provider key to OS Keyring")
    set_key_parser.add_argument("provider", help="Provider name (e.g. openai, openrouter)")
    set_key_parser.set_defaults(func=cmd_set_key)

    # delete-key command
    del_key_parser = subparsers.add_parser("delete-key", help="Delete provider key from OS Keyring")
    del_key_parser.add_argument("provider", help="Provider name (e.g. openai, openrouter)")
    del_key_parser.set_defaults(func=cmd_delete_key)

    # smoke-test alias
    smoke_parser = subparsers.add_parser("smoke-test", help="Run live smoke tests")
    smoke_parser.set_defaults(func=cmd_health)

    return parser


def main() -> int:
    """Application CLI entrypoint."""
    parser = build_parser()
    if len(sys.argv) == 1:
        # Default action when run with no arguments is to show health
        args = parser.parse_args(["health"])
        return cmd_health(args)

    args = parser.parse_args()
    if hasattr(args, "func"):
        return args.func(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
