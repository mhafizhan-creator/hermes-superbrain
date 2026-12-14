# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Rich CLI for superbrain.

Displays decomposition, solving, and synthesis with a progress spinner,
confidence bars per sub-task, and a summary panel. Falls back to plain JSON
output when --json is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .cache import ResultCache
from .config import load_config, merge_config
from .llm import LLMClient
from .orchestrator import Orchestrator
from .license_service import (
    create_license_store,
    create_organization,
    add_member,
    hash_api_key,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="superbrain",
        description="Resolve a complex issue with a small local model via decomposition.",
    )
    sub = ap.add_subparsers(dest="command")

    # --- resolve command ---
    resolve_ap = sub.add_parser("resolve", help="Resolve a complex issue via decomposition")
    resolve_ap.add_argument("--issue", required=False,
                            help="The complex issue to resolve (required unless --self-test).")
    resolve_ap.add_argument("--model", default="local-model",
                            help="Model key served by the local server (default: local-model).")
    resolve_ap.add_argument("--base-url", default="http://127.0.0.1:1234",
                            help="Local OpenAI-compatible server base URL (default 1234).")
    resolve_ap.add_argument("--config", default=None,
                            help="Path to config YAML file (default ~/.config/superbrain/config.yaml).")
    resolve_ap.add_argument("--max-depth", type=int, default=None,
                            help="Max re-decomposition rounds for unresolved gaps.")
    resolve_ap.add_argument("--threshold", type=float, default=None,
                            help="Minimum confidence to consider the issue resolved.")
    resolve_ap.add_argument("--retries", type=int, default=None,
                            help="Retry count for transient model failures.")
    resolve_ap.add_argument("--backoff", type=float, default=None,
                            help="Base backoff seconds between retries.")
    resolve_ap.add_argument("--cache-dir", default=None,
                            help="Disk cache directory for decompose/solve/synthesize results.")
    resolve_ap.add_argument("--max-tokens-per-subtask", type=int, default=None,
                            help="Max tokens per sub-task solution (default: no limit).")
    resolve_ap.add_argument("--json", action="store_true",
                            help="Emit raw JSON instead of Rich-formatted output.")
    resolve_ap.add_argument("--quiet", action="store_true",
                            help="Suppress Rich progress output.")
    resolve_ap.add_argument("--self-test", action="store_true",
                            help="Run a stubbed end-to-end test (no model needed).")

    # --- org create command ---
    org_create = sub.add_parser("org-create", help="Create a new organization")
    org_create.add_argument("org_id", help="Organization ID (unique identifier)")
    org_create.add_argument("name", help="Organization display name")
    org_create.add_argument("--tier", default="free",
                            choices=["free", "silver", "gold", "platinum", "unlimited"],
                            help="Org tier (default: free)")

    # --- org list command ---
    sub.add_parser("org-list", help="List all organizations")

    # --- member add command ---
    member_add = sub.add_parser("member-add", help="Add a member to an organization")
    member_add.add_argument("org_id", help="Organization ID")
    member_add.add_argument("member_id", help="Member ID (e.g., API key hash or email)")
    member_add.add_argument("--role", default="member",
                            choices=["admin", "member", "viewer"],
                            help="Member role (default: member)")

    return ap


def _print_rich_summary(console: Any, out: dict[str, Any]) -> None:
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    status = "[green]RESOLVED[/green]" if out.get("resolved") else "[red]UNRESOLVED[/red]"
    console.print(f"\n[bold]Result:[/bold] {status}  "
                  f"[bold]Confidence:[/bold] {out.get('confidence', 0):.0%}  "
                  f"[bold]Tokens:[/bold] {out.get('tokens_used', 0)}  "
                  f"[bold]Depth:[/bold] {out.get('depth', 0)}\n")

    subtasks = out.get("subtasks", [])
    if subtasks:
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold magenta")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Title")
        table.add_column("Depends On", style="dim")
        table.add_column("Confidence", justify="right")
        table.add_column("Tokens", justify="right")
        solutions = out.get("solutions", {})
        for st in subtasks:
            sid = st["id"]
            sol = solutions.get(sid, {})
            conf = sol.get("confidence", st.get("confidence", 0))
            conf_bar = "█" * int(conf * 10) + "░" * (10 - int(conf * 10))
            table.add_row(
                sid,
                st.get("title", ""),
                ", ".join(st.get("depends_on", [])) or "—",
                f"{conf:.0%} {conf_bar}",
                str(sol.get("tokens_used", 0)),
            )
        console.print(table)

    if out.get("final_answer"):
        console.print(Panel(out["final_answer"], title="Final Answer",
                            border_style="green" if out.get("resolved") else "red"))

    if out.get("gaps"):
        console.print(f"\n[bold red]Unresolved gaps:[/bold red] {', '.join(out['gaps'])}")


def _print_json(out: dict[str, Any]) -> None:
    print(json.dumps(out, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    # --- Subcommand: org-create ---
    if args.command == "org-create":
        ok, info = create_organization(args.org_id, args.name, args.tier)
        if ok:
            print(f"Organization created: {info['org_id']} ({info['name']}) tier={info['tier']}")
            return 0
        else:
            print(f"Error: {info.get('error')}", file=sys.stderr)
            return 1

    # --- Subcommand: org-list ---
    if args.command == "org-list":
        conn = create_license_store()
        try:
            cur = conn.cursor()
            rows = cur.execute(
                "SELECT org_id, name, tier, created_at, is_active FROM organizations ORDER BY created_at DESC"
            ).fetchall()
            if not rows:
                print("No organizations found.")
            else:
                print(f"{'Org ID':<20} {'Name':<30} {'Tier':<12} {'Active':<8} {'Created'}")
                print("-" * 80)
                for org_id, name, tier, created, active in rows:
                    status = "yes" if active else "no"
                    print(f"{org_id:<20} {name:<30} {tier:<12} {status:<8} {created:.0f}")
        finally:
            conn.close()
        return 0

    # --- Subcommand: member-add ---
    if args.command == "member-add":
        ok, info = add_member(args.org_id, args.member_id, args.role)
        if ok:
            print(f"Member added: {info['member_id']} → org {info['org_id']} (role: {info['role']})")
            return 0
        else:
            print(f"Error: {info.get('error')}", file=sys.stderr)
            return 1

    # --- Default: resolve command ---
    if not args.self_test and not args.issue:
        ap.error("--issue is required unless --self-test is given.")

    config = load_config(args.config)
    cli_args = {k: v for k, v in vars(args).items()
                if k in ("model", "base_url", "max_depth", "threshold",
                         "retries", "backoff", "cache_dir",
                         "max_tokens_per_subtask")}
    merged = merge_config(config, cli_args)

    orch = Orchestrator(
        base_url=merged.get("base_url", "http://127.0.0.1:1234"),
        model=merged.get("model", "local-model"),
        max_depth=int(merged.get("max_depth", 3)),
        confidence_threshold=float(merged.get("threshold", 0.7)),
        retries=int(merged.get("retries", 3)),
        backoff=float(merged.get("backoff", 1.0)),
        cache_dir=merged.get("cache_dir"),
        max_tokens_per_subtask=merged.get("max_tokens_per_subtask"),
    )

    if args.json:
        if args.self_test:
            from tool.orchestrator import LLMClient as _ToolLLMClient
            orig = _ToolLLMClient.chat
            try:
                from .orchestrator import _stub_chat
                _ToolLLMClient.chat = _stub_chat
                out = orch.resolve("Plan a small product launch end-to-end.")
            finally:
                _ToolLLMClient.chat = orig
        else:
            out = orch.resolve(args.issue)
        _print_json(out)
        return 0 if out.get("resolved") else 1

    from rich.console import Console
    console = Console()

    if args.self_test:
        from tool.orchestrator import LLMClient as _ToolLLMClient
        orig = _ToolLLMClient.chat
        try:
            from .orchestrator import _stub_chat
            _ToolLLMClient.chat = _stub_chat
            out = orch.resolve("Plan a small product launch end-to-end.")
        finally:
            _ToolLLMClient.chat = orig
        _print_rich_summary(console, out)
        console.print("[green]SELF_TEST_PASS[/green]")
        return 0 if out.get("resolved") else 1

    from rich.live import Live
    from rich.progress import Progress, SpinnerColumn, TextColumn

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
    )
    with Live(progress, console=console, refresh_per_second=10):
        task = progress.add_task(
            "[cyan]Decomposing → solving → synthesizing...[/cyan]", total=None
        )
        out = orch.resolve(args.issue)
        progress.update(task, description="[green]Complete[/green]")

    _print_rich_summary(console, out)
    return 0 if out.get("resolved") else 1


if __name__ == "__main__":
    raise SystemExit(main())
