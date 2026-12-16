# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Structured output formatter for FreeReasoningBrain results.

Converts a ReasoningResult into well-structured markdown with:
- Answer section (the final answer the user sees)
- Reasoning trace (Fable thinking blocks, collapsed by default)
- Confidence scoring (from RLVR scores per gate)
- Tool calls and results (if any)
- Neon metrics (token budget, prefix cache hits, lean savings, decode hops)
- IPI events (injection attempts blocked)

Usage:
    from superbrain.output_formatter import format_result
    markdown = format_result(reasoning_result)
"""

from __future__ import annotations

from typing import Any

from superbrain.reasoning import ReasoningResult


def _confidence_badge(score: float) -> str:
    if score >= 0.85:
        return "🟢 High"
    if score >= 0.70:
        return "🟡 Medium"
    if score >= 0.50:
        return "🟠 Low"
    return "🔴 Very Low"


def format_result(result: ReasoningResult, include_trace: bool = True) -> str:
    """Format a ReasoningResult into structured markdown.

    Args:
        result: The ReasoningResult from the engine.
        include_trace: Whether to include the full reasoning trace (gates).

    Returns:
        Markdown-formatted string ready for display.
    """
    lines: list[str] = []

    # ------------------------------------------------------------------ header
    lines.append("## Answer")
    lines.append("")
    lines.append(result.answer)
    lines.append("")

    # ------------------------------------------------------------------ confidence
    avg_rlvr = 0.0
    if result.rlvr_scores:
        avg_rlvr = sum(result.rlvr_scores.values()) / len(result.rlvr_scores)
    lines.append(f"**Confidence:** {_confidence_badge(avg_rlvr)} ({avg_rlvr:.2f})")
    lines.append(f"**Model:** {result.model} ({result.provider})")
    lines.append(f"**Effort:** {result.effort}")
    lines.append(f"**Gates:** {' → '.join(result.gates)}")
    lines.append("")

    # ------------------------------------------------------------------ reasoning trace
    if include_trace and result.thinking:
        lines.append("## Reasoning Trace")
        lines.append("")
        lines.append("<details><summary>Show thinking blocks (click to expand)</summary>")
        lines.append("")
        for block in result.thinking:
            gate = block.get("gate", "?")
            thinking = block.get("thinking", "")
            rlvr = block.get("rlvr_score", 0.0)
            passes = block.get("latent_passes", 1)
            lines.append(f"### {gate.upper()} (RLVR: {rlvr:.2f}, passes: {passes})")
            lines.append("")
            lines.append(thinking)
            lines.append("")
        lines.append("</details>")
        lines.append("")

    # ------------------------------------------------------------------ tool calls
    if result.tool_calls:
        lines.append("## Tool Calls")
        lines.append("")
        for call in result.tool_calls:
            lines.append(f"- **{call.get('name', '?')}** (gate: {call.get('gate', '?')})")
            args = call.get("args", {})
            if args:
                lines.append(f"  - Args: {args}")
            result_val = result.tool_results.get(call.get("id", ""), "")
            if result_val:
                lines.append(f"  - Result: {result_val[:300]}{'...' if len(result_val) > 300 else ''}")
        lines.append("")

    # ------------------------------------------------------------------ Neon metrics
    lines.append("## Engine Metrics (Neon)")
    lines.append("")
    tb = result.token_budget or {}
    lines.append(f"- **Token budget used:** {tb.get('used', 0):,} / {tb.get('total', 0):,}")
    lines.append(f"- **Thinking tokens:** {tb.get('thinking_tokens', 0):,}")
    lines.append(f"- **Output tokens:** {tb.get('output_tokens', 0):,}")
    lines.append(f"- **Prefix cache hits:** {result.prefix_cache_hits}")
    lines.append(f"- **Lean token savings:** {result.lean_savings:,}")
    lines.append(f"- **Decode hops:** {result.decode_hops}")
    lines.append(f"- **Latent passes total:** {result.latent_passes_total}")
    lines.append("")

    # ------------------------------------------------------------------ RLVR per gate
    if result.rlvr_scores:
        lines.append("## RLVR Scores by Gate")
        lines.append("")
        for gate, score in result.rlvr_scores.items():
            lines.append(f"- **{gate}:** {score:.2f}")
        lines.append("")

    # ------------------------------------------------------------------ IPI events
    if result.ipi_events:
        lines.append("## Security (IPI Hardening)")
        lines.append("")
        lines.append(f"Indirect prompt injection attempts blocked: {len(result.ipi_events)}")
        for ev in result.ipi_events:
            lines.append(f"- Gate: {ev.get('gate', '?')}, Tool: {ev.get('tool', '?')}, Call: {ev.get('call_id', '?')}")
        lines.append("")

    # ------------------------------------------------------------------ planner/executor
    if result.planner_mode and result.executor_results:
        lines.append("## Planner-Executor (Antigravity)")
        lines.append("")
        lines.append(f"Sub-tasks executed: {len(result.executor_results)}")
        for er in result.executor_results:
            lines.append(f"- Task {er.get('task_id', '?')}: {er.get('summary', '')[:100]}")
        lines.append("")

    # ------------------------------------------------------------------ ultra mode
    if result.ultra_mode and result.subagent_results:
        lines.append("## Ultra Mode (Astra Subagents)")
        lines.append("")
        lines.append(f"Subagents: {len(result.subagent_results)}")
        for sa in result.subagent_results:
            lines.append(f"- {sa.get('id', '?')}: {sa.get('summary', '')[:100]}")
        lines.append("")

    return "\n".join(lines)


def format_summary(result: ReasoningResult) -> str:
    """Short one-line summary for quick display."""
    avg_rlvr = 0.0
    if result.rlvr_scores:
        avg_rlvr = sum(result.rlvr_scores.values()) / len(result.rlvr_scores)
    return (
        f"[{result.provider}/{result.model}] "
        f"effort={result.effort} | gates={' → '.join(result.gates)} | "
        f"RLVR={avg_rlvr:.2f} | tokens={result.reasoning_tokens:,} | "
        f"cache_hits={result.prefix_cache_hits} | answer_len={len(result.answer)}"
    )


__all__ = ["format_result", "format_summary"]
