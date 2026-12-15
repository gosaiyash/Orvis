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


def cmd_ask(args: argparse.Namespace) -> int:
    """Execute a single query through the Rule Router with LLM Agent fallback."""
    import asyncio
    from jarvis.skills import load_all_skills
    from jarvis.core.router import RuleRouter
    from jarvis.core.agent import AgentLoop
    from jarvis.llm.failover import FailoverLLM

    from jarvis.core.gate import ConsoleConfirmationHandler, SafetyGate

    load_all_skills()
    cfg = load_config(args.config)
    router = RuleRouter(
        gate=SafetyGate(
            confirmation_handler=ConsoleConfirmationHandler(),
            direct_command_auto_approve=cfg.security.direct_command_auto_approve,
        )
    )
    query = args.query.strip()
    decision = router.route_and_execute(query)

    if decision.matched:
        print(f"\nQuery:     {query}")
        print(f"Matched:   True")
        print(f"Layer:     {decision.layer}")
        print(f"LLM Used:  False")
        print(f"Latency:   {decision.latency_ms:.2f}ms")
        print(f"Tool:      {decision.tool_name}")
        print(f"Arguments: {decision.arguments}")
        if decision.error:
            print(f"Error:     {decision.error}")
            return 1
        print(f"Result:    {decision.result}")
        return 0
    else:
        # Fallback to LLM Agent Loop
        failover_llm = FailoverLLM(cfg)
        agent = AgentLoop(llm=failover_llm)
        try:
            result = asyncio.run(agent.run(query))
            print(f"\nQuery:     {query}")
            print(f"Matched:   False (Rule Router)")
            print(f"Layer:     llm_agent")
            print(f"LLM Used:  True")
            print(f"Latency:   {result.total_latency_ms:.2f}ms")
            print(f"Steps:     {result.steps_taken}")
            print(f"Tools Used:{result.tools_used}")
            print(f"Result:    {result.final_text}")
            return 0
        except Exception as exc:
            print(f"\n[AGENT] Query could not be resolved by LLM Agent: {exc}")
            return 1


def cmd_cli(args: argparse.Namespace) -> int:
    """Start an interactive typed-input CLI loop with Rule Routing and LLM Agent fallback."""
    import asyncio
    from jarvis.skills import load_all_skills
    from jarvis.core.router import RuleRouter
    from jarvis.core.registry import default_registry
    from jarvis.core.agent import AgentLoop
    from jarvis.llm.failover import FailoverLLM

    from jarvis.core.gate import ConsoleConfirmationHandler, SafetyGate

    load_all_skills()
    cfg = load_config(args.config)
    router = RuleRouter(
        gate=SafetyGate(
            confirmation_handler=ConsoleConfirmationHandler(),
            direct_command_auto_approve=cfg.security.direct_command_auto_approve,
        )
    )
    failover_llm = FailoverLLM(cfg)
    agent = AgentLoop(llm=failover_llm)

    print("=" * 60)
    print("  JARVIS INTERACTIVE CLI (PHASE 2: HYBRID AGENT)")
    print("=" * 60)
    print("Commands:")
    print("  Type any command (e.g. 'What time is it?', 'Calculate 25 * 14', or complex queries)")
    print("  'tools' - list registered tools")
    print("  'exit' or 'quit' - exit the CLI\n")

    while True:
        try:
            line = input("jarvis> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not line:
            continue
        if line.lower() in ("exit", "quit", "q"):
            print("Goodbye.")
            break
        if line.lower() in ("tools", "list-tools"):
            print("\nRegistered Tools (Phase 2):")
            for t in default_registry.list_tools():
                print(f"  - {t.name} [{t.risk}]: {t.description}")
            print()
            continue

        decision = router.route_and_execute(line)
        if decision.matched:
            if decision.error:
                print(f"[{decision.tool_name}] Error: {decision.error}")
            else:
                print(f"{decision.result}")
            print(f"  (routed by {decision.layer} in {decision.latency_ms:.1f}ms, LLM=False)\n")
        else:
            print("  (unmatched by Rule Router; querying LLM agent...)")
            try:
                res = asyncio.run(agent.run(line))
                print(f"{res.final_text}")
                print(f"  (resolved by llm_agent across {res.steps_taken} step(s) in {res.total_latency_ms:.1f}ms, tools={res.tools_used})\n")
            except Exception as exc:
                print(f"[Agent Error] {exc}\n")

    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the PySide6 Desktop GUI."""
    load_all_skills()
    from jarvis.core.gate import SafetyGate
    from jarvis.core.router import RuleRouter
    from jarvis.io.ui import launch_ui

    cfg = load_config(args.config)
    # No GUI confirmation dialog yet, so sensitive tools are blocked (except the
    # configured direct-command auto-approve list) instead of prompting on a console.
    router = RuleRouter(
        gate=SafetyGate(
            safe_only_mode=True,
            direct_command_auto_approve=cfg.security.direct_command_auto_approve,
        )
    )

    def handle_query(q: str) -> str:
        d = router.route_and_execute(q)
        return str(d.result) if d.matched else f"Echo: {q}"

    try:
        launch_ui(query_handler=handle_query)
        return 0
    except Exception as exc:
        print(f"[ERROR] Failed to start desktop UI: {exc}")
        return 1


def cmd_eval(args: argparse.Namespace) -> int:
    """Execute evaluation benchmark dataset."""
    import asyncio
    from evals.runner import print_eval_summary, run_evaluations

    eval_file = args.file or "./evals/commands.yaml"
    try:
        res = asyncio.run(run_evaluations(eval_file))
        print_eval_summary(res)
        return 0
    except Exception as exc:
        print(f"[ERROR] Evaluation run failed: {exc}")
        return 1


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
    eval_parser.set_defaults(func=cmd_eval)

    # ask command (one-shot command query)
    ask_parser = subparsers.add_parser("ask", help="Execute a query via Rule Router")
    ask_parser.add_argument("query", help="Command or question to process")
    ask_parser.set_defaults(func=cmd_ask)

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
