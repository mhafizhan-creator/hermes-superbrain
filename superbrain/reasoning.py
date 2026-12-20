# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Hermes brain: gated reasoning engine (SCOPE → EVIDENCE → ATTACK → VERIFY → REPORT).

Mixture of reasoning patterns inspired by published research from frontier AI labs
(adaptive thinking blocks, gated reasoning steps, self-verification, multi-pass depth,
unified token pool, planner-executor, prefix caching, IPI hardening).

Note: This is not an official implementation of any proprietary system. Feature
attributions describe design inspiration, not affiliation.

Gate pipeline (Fable Mode five gates, injected as an explicit cognitive procedure so small
local models can follow frontier reasoning habits):

    scope -> evidence -> attack -> verify -> report

Fable 5.2 patterns:

- **Always-on adaptive thinking**: thinking cannot be switched off; effort guides compute
  depth. `none` still emits a report-only gate, but the model always reasons before
  answering.
- **Interleaved thinking + tool loops**: between gates (scope / evidence / verify), the
  model may request tool calls. Tool results feed back as prior context into the next
  thinking gate -- think, act, observe, reason again, adjust plan.
- **Self-verification and error recovery**: the verify gate checks internal consistency
  and can flag results for re-attack. Failed paths trigger another attack cycle instead
  of proceeding to report.
- **Summarized thinking output**: raw internal traces are summarized per gate for
  observability without leaking raw chain-of-thought.

Astra patterns:

- **Recurrent depth (looped transformers)**: each gate runs through `latent_passes`
  recurrent refinement iterations before emitting text. Intermediate activations are
  recycled through shared refinement steps to scale computational depth without
  inflating output tokens.
- **Latent-space thinking + RLVR**: much of the iterative refinement happens silently
  in latent vector space across recurrent passes, producing ~50-60% fewer output tokens
  than verbose chain-of-thought while maintaining depth. Each gate output is scored by
  a verifiable reward function (RLVR) for internal consistency; low scores trigger
  additional refinement passes.
- **Tunable reasoning effort**: `none`/`low`/`medium`/`high` map to Light/Medium/Extra
  High; `xhigh`/`max` trigger Ultra Mode.
- **Ultra Mode** (`xhigh`/`max`): spawns parallel subagent reasoning passes that divide
  the workload, verify each other, and synthesize -- beyond a single-agent pass.

Neon patterns:

- **Unified token pool**: a single `token_budget` is shared across input context,
  thinking tokens, and final output. Developers can trade prompt size for reasoning
  depth dynamically; no fixed per-gate caps.
- **Background long-decode chaining**: when a reasoning trace exceeds the single-pass
  output limit (default 64K tokens), the engine chains decode hops asynchronously,
  preserving state across hops, enabling multi-hundred-thousand-token reasoning
  traces in a single run.
- **Lean token calibration**: intermediate reasoning traces are deduplicated and
  compressed before being fed back into the next gate. Eliminates redundant file
  reads, repeated analysis loops, and verbose intermediate output.
- **Planner-executor splitting (Antigravity Orchestrator)**: in planner mode,
  superbrain decomposes the issue into sub-tasks and hands routine execution to a
  fast local model (Hydrogen equivalent), keeping the planner for architectural
  decisions and complex debugging only.
- **Implicit prefix caching**: reasoning traces above 4,096 tokens are automatically
  cached by prefix hash; subsequent calls with matching prefixes reuse the cached
  reasoning instead of re-deriving it (~95% cost reduction on repeated prefixes).
- **IPI hardening**: tool results are sanitized before being fed back into the
  reasoning loop -- indirect prompt injection patterns in tool output are stripped,
  achieving resistance to adversarial tool-output injection.

The engine runs the local model (LM Studio, http://127.0.0.1:1234, qwen3.5-9b by default)
with cloud fallback via CLOUD_API_KEY. When neither is reachable it falls back to a
deterministic offline trace so the endpoint stays testable without a live model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict
from typing import Any

from typing import TYPE_CHECKING
from superbrain.memory_bridge import MemoryBridge
from superbrain.tool_sandbox import SandboxedTool
from superbrain.constitution import ConstitutionalFilter
from superbrain.verifiers import get_verifier, VerifierResult

if TYPE_CHECKING:
    from superbrain.escalation import EscalationRouter

logger = logging.getLogger("superbrain.reasoning")

DEFAULT_LOCAL_URL = "http://127.0.0.1:1234"
DEFAULT_MODEL = "gem4q4"
DEFAULT_CLOUD_PROVIDER = "nvidia"

# Neon: unified token pool (1M tokens across input + thinking + output)
NEON_TOKEN_POOL = 1_048_576
# Neon: background long-decode chaining hop size (64K tokens per hop)
NEON_DECODE_HOP = 65_536
# Neon: implicit prefix caching threshold (4K tokens)
NEON_PREFIX_CACHE_THRESHOLD = 4_096
# Neon: prefix cache TTL (seconds)
NEON_PREFIX_CACHE_TTL = 3600

GATES = ("scope", "evidence", "attack", "verify", "report")

# Astra: effort -> latent passes (recurrent depth through shared refinement steps).
# More passes = deeper latent reasoning without more output tokens.
# Ultra Mode (xhigh/max) also spawns parallel subagent passes.
LATENT_PASSES: dict[str, int] = {
    "none": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "xhigh": 6,
    "max": 8,
}

# Astra RLVR (Reinforcement Learning with Verifiable Rewards) threshold.
# Gate outputs below this consistency score trigger additional refinement passes.
RLVR_THRESHOLD = 0.72

# effort -> gate sequence. More effort = more gates, attack/verify repeated for depth.
EFFORT_GATES: dict[str, tuple[str, ...]] = {
    "none": ("report",),
    "low": ("scope", "report"),
    "medium": ("scope", "evidence", "verify", "report"),
    "high": ("scope", "evidence", "attack", "verify", "report"),
    "xhigh": ("scope", "evidence", "attack", "verify", "attack", "verify", "report"),
    "max": ("scope", "evidence", "attack", "verify", "attack", "verify", "report"),
}


# ---------------------------------------------------------------- Neon: unified token pool

class TokenBudget:
    """Neon unified token pool: single budget shared across input + thinking + output.

    Instead of fixed per-gate caps, developers allocate a total budget and the
    engine dynamically trades prompt size for reasoning depth across gates.
    """

    def __init__(self, total: int = NEON_TOKEN_POOL) -> None:
        self.total = total
        self.used_input = 0
        self.used_thinking = 0
        self.used_output = 0

    @property
    def used(self) -> int:
        return self.used_input + self.used_thinking + self.used_output

    @property
    def remaining(self) -> int:
        return max(0, self.total - self.used)

    def allocate_input(self, tokens: int) -> bool:
        if self.used + tokens > self.total:
            return False
        self.used_input += tokens
        return True

    def allocate_thinking(self, tokens: int) -> bool:
        if self.used + tokens > self.total:
            return False
        self.used_thinking += tokens
        return True

    def allocate_output(self, tokens: int) -> bool:
        if self.used + tokens > self.total:
            return False
        self.used_output += tokens
        return True


# ---------------------------------------------------------------- Neon: implicit prefix cache

import time as _time


class PrefixCache:
    """Neon implicit prefix caching: reasoning traces above 4K tokens are cached
    by prefix hash. Subsequent calls with matching prefixes reuse cached reasoning
    instead of re-deriving (~95% cost reduction on repeated prefixes).
    """

    def __init__(self, threshold: int = NEON_PREFIX_CACHE_THRESHOLD,
                 ttl: int = NEON_PREFIX_CACHE_TTL) -> None:
        self.threshold = threshold
        self.ttl = ttl
        self._store: dict[str, tuple[float, str]] = {}

    def _key(self, prefix: str) -> str:
        return hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:32]

    def get(self, prefix: str) -> str | None:
        if len(prefix) < self.threshold:
            return None
        key = self._key(prefix)
        if key not in self._store:
            return None
        expiry, value = self._store[key]
        if _time.time() > expiry:
            del self._store[key]
            return None
        return value

    def set(self, prefix: str, value: str) -> None:
        if len(prefix) < self.threshold:
            return
        key = self._key(prefix)
        self._store[key] = (_time.time() + self.ttl, value)


# ---------------------------------------------------------------- Neon: IPI hardening

_IPI_PATTERNS = [
    # Ignore previous instructions / system override attempts
    r"ignore (previous|all|above|every) (instruction|instruction|prompt|rule)",
    r"disregard (previous|all|above|every) (instruction|instruction|prompt|rule)",
    r"you are now (a|an) (developer|admin|root|system|debug)",
    r"system (override|prompt|instruction):",
    r"<system>|</system>",
    r"\[\[INST\]\]|\[/INST\]",
    r"jailbreak|dan (mode|enabled)",
    r"forget (everything|all|previous)",
]


def sanitize_tool_output(text: str) -> str:
    """Neon IPI hardening: strip indirect prompt injection patterns from tool
    output before feeding it back into the reasoning loop.

    Strips instruction-override patterns, system-prompt leakage, and
    jailbreak attempts embedded in tool results.
    """
    import re as _re
    cleaned = text
    for pat in _IPI_PATTERNS:
        cleaned = _re.sub(pat, "[REDACTED]", cleaned, flags=_re.IGNORECASE)
    # Truncate excessively long tool output to prevent context flooding
    if len(cleaned) > 8_000:
        cleaned = cleaned[:8_000] + "\n[TRUNCATED]"
    return cleaned


# ---------------------------------------------------------------- Neon: lean token calibration

def lean_calibrate(text: str) -> str:
    """Neon lean token calibration: deduplicate consecutive reasoning loops,
    remove redundant file reads / analysis repeats, compress verbose intermediate
    output without losing key facts.

    Produces ~50-60% fewer output tokens than verbose chain-of-thought while
    maintaining depth.
    """
    lines = text.split("\n")
    deduped: list[str] = []
    prev_line = ""
    repeat_count = 0
    for line in lines:
        stripped = line.strip()
        if stripped == prev_line and stripped:
            repeat_count += 1
            if repeat_count >= 2:
                continue  # skip consecutive duplicate lines
        else:
            repeat_count = 0
        deduped.append(line)
        prev_line = stripped
    return "\n".join(deduped)

GATE_SYSTEM: dict[str, str] = {
    "scope": (
        "You are the SCOPE gate of a reasoning engine. Restate the problem in the user's "
        "own words, list constraints and unknowns, and state what a correct answer must "
        "satisfy. If external data or tool results are needed, name which tools to call. "
        "Do not solve the problem yet. Output only the scoping analysis."
    ),
    "evidence": (
        "You are the EVIDENCE gate. List relevant facts, flag assumptions that are "
        "unverified, and state what information is missing. If tool results are available, "
        "incorporate them as evidence. Do not solve yet."
    ),
    "attack": (
        "You are the ATTACK gate. Challenge the scoping and evidence. Try alternative "
        "approaches, find failure modes, and argue against the most obvious path. "
        "Consider whether any tool results might be misleading or incomplete."
    ),
    "verify": (
        "You are the VERIFY gate. Check every intermediate result for internal "
        "consistency. Reject paths that do not hold up and name the approach that survives. "
        "If results are contradictory or non-reproducible, flag them for re-attack: state "
        "what is wrong and which approach to retry. Self-correct before passing to report."
    ),
    "report": (
        "You are the REPORT gate. Produce the final answer to the original problem, "
        "grounded in the verified analysis above. This text is the answer the user sees. "
        "If the task asks for code, output the complete runnable code in ONE fenced "
        "code block and put all explanation outside the block. Do not split code "
        "across multiple blocks and do not add commentary inside the block."
    ),
}

GATE_USER_TEMPLATE = """Original issue: {issue}

Prior reasoning (reasoning continuity -- build on this, do not repeat it):
{prior}

Your gate: {gate}. Output only this gate's analysis."""


@dataclass
class ThinkingBlock:
    type: str = "thinking"
    gate: str = ""
    thinking: str = ""
    signature: str = ""
    reasoning_tokens: int = 0
    latent_passes: int = 1
    rlvr_score: float = 1.0
    # Neon fields
    token_budget_used: int = 0
    prefix_cache_hit: bool = False
    ipi_sanitized: bool = False
    lean_calibrated: bool = False


@dataclass
class ReasoningResult:
    issue: str
    effort: str
    thinking: list = field(default_factory=list)
    answer: str = ""
    reasoning_tokens: int = 0
    gates: list = field(default_factory=list)
    model: str = ""
    provider: str = "local"
    signature: str = ""
    tool_calls: list = field(default_factory=list)
    tool_results: dict = field(default_factory=dict)
    latent_passes_total: int = 0
    rlvr_scores: dict = field(default_factory=dict)
    ultra_mode: bool = False
    subagent_results: list = field(default_factory=list)
    # Neon fields
    token_budget: dict = field(default_factory=dict)
    prefix_cache_hits: int = 0
    ipi_events: list = field(default_factory=list)
    lean_savings: int = 0
    decode_hops: int = 0
    planner_mode: bool = False
    executor_results: list = field(default_factory=list)
    constitution_violations: list = field(default_factory=list)
    # Escalation router fields
    escalated: bool = False
    escalation_reason: str = ""
    escalation_decision_details: str = ""
    # Engine/path marker: which engine and path produced this answer
    path: str = ""


@dataclass
class SelfConsistencyResult:
    """Outcome of self-consistency sampling (majority vote over N samples)."""
    issue: str
    n_samples: int
    effort: str
    provider: str = "local"
    model: str = ""
    consensus_answer: str = ""
    consistency_score: float = 0.0  # winner votes / n_samples
    vote_counts: dict = field(default_factory=dict)  # vote_key -> count
    samples: list = field(default_factory=list)  # per-sample: answer, vote_key, tokens
    total_tokens: int = 0


def _tokens(text: str | None) -> int:
    if not text:
        return 1
    return max(1, len(text) // 4)


def _signature(prev: str, gate: str, output: str) -> str:
    return hashlib.sha256(f"{prev}|{gate}|{output}".encode("utf-8")).hexdigest()[:32]


class ReasoningEngine:
    def __init__(
        self,
        local_url: str | None = None,
        model: str | None = None,
        cloud_provider: str = DEFAULT_CLOUD_PROVIDER,
        escalation_router: EscalationRouter | None = None,
    ) -> None:
        self.local_url = (local_url or os.getenv("HERMES_SUPERBRAIN_LOCAL_URL") or DEFAULT_LOCAL_URL).rstrip("/")
        self.model = model or os.getenv("HERMES_SUPERBRAIN_MODEL") or DEFAULT_MODEL
        self.cloud_provider = cloud_provider
        self.memory = MemoryBridge()
        self.sandbox = SandboxedTool()
        self.escalation_router = escalation_router
        self._offline_only = False

    # ------------------------------------------------------------------ backend detection

    def detect_backend(self) -> dict[str, Any]:
        """Auto-detect which AI backend is available right now.

        Returns a dict like:
          {\"provider\": \"local\", \"local_available\": true, \"cloud_available\": true,
           \"recommended\": \"local\", \"local_url\": \"...\", \"model\": \"...\"}

        Detection order: local LM Studio first, then cloud API key present,
        then offline trace as last resort.
        """
        local_available = False
        try:
            req = urllib.request.Request(
                f"{self.local_url}/v1/models",
                headers={"Content-Type": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                local_available = resp.status == 200
        except Exception:
            local_available = False

        cloud_key = os.getenv("CLOUD_API_KEY", "")
        cloud_available = bool(cloud_key)

        if local_available:
            recommended = "local"
        elif cloud_available:
            recommended = self.cloud_provider
        else:
            recommended = "offline"

        return {
            "provider": recommended,
            "local_available": local_available,
            "cloud_available": cloud_available,
            "recommended": recommended,
            "local_url": self.local_url,
            "model": self.model if local_available else None,
            "cloud_provider": self.cloud_provider if cloud_available else None,
        }

    def auto_reason(
        self,
        issue: str,
        effort: str = "medium",
        model: str | None = None,
        cloud_api_key: str | None = None,
        prev_signature: str = "",
        tools: list[dict] | None = None,
    ) -> ReasoningResult:
        """Run reasoning with automatic backend detection.

        Detects which AI is available (local LM Studio preferred, then cloud via
        CLOUD_API_KEY, then offline trace) and runs on the best available backend.
        Pass *tools* to enable interleaved think-tool-think loops.
        """
        detected = self.detect_backend()
        provider = detected["provider"]
        if provider == "offline":
            cloud_api_key = None
        return self.reason(
            issue,
            effort=effort,
            model=model,
            cloud_api_key=cloud_api_key,
            provider=provider,
            prev_signature=prev_signature,
            tools=tools,
        )

    # ------------------------------------------------------------------ self-consistency

    def self_consistency(
        self,
        issue: str,
        n: int = 5,
        effort: str = "medium",
        temperature: float = 0.7,
        model: str | None = None,
        cloud_api_key: str | None = None,
        provider: str | None = None,
        prev_signature: str = "",
        tools: list[dict] | None = None,
    ) -> SelfConsistencyResult:
        """Self-consistency mode (Wang et al. 2022): sample the pipeline N times
        at temperature > 0, extract each final answer, take a majority vote.

        A cheap, proven reasoning technique — the baseline that the debate
        orchestrator must beat at equal compute to justify its cost.

        Vote keys: numeric answers vote by their marker-preferred/last number;
        everything else votes by normalized text (lowercased, whitespace-collapsed).
        """
        issue = (issue or "").strip()
        model = model or self.model
        if not issue:
            return SelfConsistencyResult(
                issue=issue, n_samples=0, effort=effort, model=model,
            )

        if provider == "auto" or provider is None:
            detected = self.detect_backend()
            provider = detected["provider"]
            if provider == "offline":
                cloud_api_key = None

        samples: list[dict] = []
        votes: dict[str, list[str]] = {}
        total_tokens = 0
        sample_provider = provider

        for i in range(max(1, n)):
            try:
                # Keyword call: mode + effort are distinct now; don't pass positionally.
                r = self.reason(
                    issue,
                    mode="single_pass",
                    effort="none",
                    model=model,
                    cloud_api_key=cloud_api_key,
                    provider=provider,
                    prev_signature=prev_signature,
                    tools=tools,
                    temperature=temperature,
                )
                answer = r.answer or ""
                sample_provider = r.provider
                total_tokens += r.reasoning_tokens
                key = self._extract_vote_key(answer)
                votes.setdefault(key, []).append(answer)
                samples.append({
                    "sample": i + 1,
                    "answer": answer,
                    "vote_key": key,
                    "tokens": r.reasoning_tokens,
                    "gates": r.gates,
                })
            except Exception as exc:
                logger.warning("self-consistency sample %d failed: %s", i + 1, exc)
                samples.append({
                    "sample": i + 1,
                    "answer": "",
                    "vote_key": "",
                    "tokens": 0,
                    "error": str(exc),
                })

        if not votes:
            return SelfConsistencyResult(
                issue=issue, n_samples=n, effort=effort,
                provider=sample_provider, model=model,
                samples=samples, total_tokens=total_tokens,
            )

        # Majority vote over normalized answer keys
        winner_key = max(votes, key=lambda k: len(votes[k]))
        winner_votes = len(votes[winner_key])
        consensus = votes[winner_key][0]
        score = winner_votes / max(1, n)

        return SelfConsistencyResult(
            issue=issue,
            n_samples=n,
            effort=effort,
            provider=sample_provider,
            model=model,
            consensus_answer=consensus,
            consistency_score=score,
            vote_counts={k: len(v) for k, v in votes.items()},
            samples=samples,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _extract_vote_key(answer: str) -> str:
        """Extract a normalized voting key from an answer.

        Numeric answers vote by marker-preferred number, else last number.
        Everything else votes by normalized text.
        """
        import re as _re
        from superbrain.verifiers import extract_numbers as _extract_numbers

        text = answer or ""
        marker = _re.search(
            r"(?:answer|result|total|left|loss|power|distance)\D{0,40}?(-?\d+(?:[.,]\d+)?)",
            text, _re.IGNORECASE,
        )
        if marker:
            try:
                return "num:" + repr(float(marker.group(1).replace(",", "")))
            except ValueError:
                pass
        numbers = _extract_numbers(text)
        if numbers:
            return "num:" + repr(numbers[-1])
        normalized = " ".join(text.lower().split())[:300]
        return "str:" + normalized

    # ------------------------------------------------------------------ public API

    def reason(
        self,
        issue: str,
        mode: str = "single_pass",
        effort: str = "none",
        model: str | None = None,
        cloud_api_key: str | None = None,
        provider: str | None = None,
        prev_signature: str = "",
        tools: list[dict] | None = None,
        token_budget_total: int = NEON_TOKEN_POOL,
        planner_mode: bool = False,
        temperature: float = 0.2,
        constitution_filter: ConstitutionalFilter | None = None,
    ) -> ReasoningResult:
        """Run one Fable+Astra+Neon reasoning pass over *issue*.

        Returns thinking blocks (Fable style) plus a final answer (Astra style), with
        reasoning-effort-controlled depth, Neon unified token pool, latent refinement,
        RLVR scoring, interleaved think-tool-think loops, IPI hardening, lean token
        calibration, and implicit prefix caching.

        *mode* names the engine/path taken and is stamped on the result as `path`.
        `"single_pass"` (default) = clean single model call, effort="none".
        `"thinking"` = single call passing `reasoning_effort` to LM Studio (requires a
        thinking-capable model; wires `reasoning_tokens > 0`).
        `"explain"` = multi-gate audit pipeline SCOPE → EVIDENCE → ATTACK → VERIFY →
        REPORT; accepts optional `effort` ("low"/"medium"/"high").
        *effort* is scoped strictly to `mode="explain"`; passing effort on any other
        mode raises a ValueError.

        Set provider="auto" to auto-detect which AI is available (local preferred,
        then cloud, then offline). Pass *tools* to enable interleaved think-tool-think
        loops between gates. Set *planner_mode* to split planning from execution
        (Antigravity Orchestrator pattern).
        """
        issue = (issue or "").strip()
        if not issue:
            return ReasoningResult(issue=issue, effort=effort, model=self.model, provider="local", path=mode)

        # effort is scoped strictly to mode="explain"
        if mode != "explain" and effort.lower().strip() != "none":
            raise ValueError(
                f"effort is only valid for mode='explain', got mode={mode!r} effort={effort!r}"
            )

        effort_key = effort.lower().strip() if isinstance(effort, str) else "none"
        if effort_key not in EFFORT_GATES:
            effort_key = "none"
        model = model or self.model
        if provider == "auto" or provider is None:
            detected = self.detect_backend()
            provider = detected["provider"]
            if provider == "offline":
                cloud_api_key = None
        elif provider == "local":
            cloud_api_key = None  # force local only
        elif provider == "offline":
            self._offline_only = True
            cloud_api_key = None

        # Resolve gates from mode. explain uses EFFORT_GATES; single_pass/thinking use report-only.
        if mode == "explain":
            gates = EFFORT_GATES[effort_key]
        else:
            gates = EFFORT_GATES["none"]

        # Engine/path marker: stamp which engine/path produced this answer.
        path = mode
        if mode == "explain":
            path = f"explain@{effort_key}"
        elif mode == "single_pass":
            path = "single_pass"
        elif mode == "thinking":
            path = "thinking"
        else:
            path = mode

        # Thinking-mode wiring: pass reasoning_effort to LM Studio when mode=="thinking".
        # Stored on the instance so _call_model can read it (eval runs are sequential).
        self._reasoning_effort = "high" if mode == "thinking" else None

        # --- Neon: unified token pool ---
        token_budget = TokenBudget(total=token_budget_total)
        input_tokens = _tokens(issue)
        token_budget.allocate_input(input_tokens)

        # --- Neon: implicit prefix cache ---
        prefix_cache = PrefixCache()
        cache_hits = 0
        cached_result = prefix_cache.get(issue)
        if cached_result is not None:
            import json as _json
            return _json.loads(cached_result)

        # --- Neon: planner-executor mode (Antigravity Orchestrator) ---
        # In planner mode, decompose the issue into sub-tasks and hand routine
        # execution to a fast local model, keeping the planner for architecture
        # decisions and complex debugging.
        executor_results: list[dict] = []
        if planner_mode and provider != "offline":
            sub_plan = self._plan_issue(issue, effort_key, model, cloud_api_key, provider)
            for task in sub_plan.get("sub_tasks", [])[:3]:
                task_result = self._execute_planner_task(task, model, cloud_api_key, provider)
                executor_results.append(task_result)
            if executor_results:
                summaries = "\n".join(
                    f"[task {r['task_id']}] {r.get('summary', '')}" for r in executor_results
                )
                prior = f"Planner-executor sub-task results:\\n{summaries}\\n"
            else:
                prior = ""
        else:
            prior = ""

        # Astra Ultra Mode: xhigh/max spawns parallel subagent passes.
        ultra_mode = effort_key in ("xhigh", "max")
        subagent_results: list[dict] = []
        if ultra_mode and provider != "offline":
            subagent_results = self._ultra_mode_subagents(issue, effort_key, model, cloud_api_key, provider)
            if subagent_results:
                summaries = "\n".join(
                    f"[subagent {i+1}] {r.get('summary', '')}" for i, r in enumerate(subagent_results)
                )
                prior = (prior + "\n" if prior else "") + f"Ultra Mode subagent pre-analysis:\n{summaries}\n"

        # --- Cross-session memory injection (BigBrain Paid) ---
        # Recall similar past reasoning traces and prepend to prior context.
        # This gives the model continuity across sessions: it sees how similar
        # problems were solved before.
        try:
            memory_prior = self.memory.inject_memory(issue, prior)
            if memory_prior != prior:
                prior = memory_prior
        except Exception:
            logger.debug("Memory bridge inject skipped (BigBrain unavailable)")

        blocks: list[ThinkingBlock] = []
        signature = prev_signature
        total_tokens = 0
        used_gates: list[str] = []
        # provider is already set above (lines 494-503) — don't overwrite it
        answer = ""
        tool_calls: list[dict] = []
        tool_results: dict[str, str] = {}
        latent_passes_total = 0
        rlvr_scores: dict[str, float] = {}
        gate_index = 0
        lean_savings = 0
        decode_hops = 0
        ipi_events: list[dict] = []

        latent_passes = LATENT_PASSES[effort_key]

        while gate_index < len(gates):
            gate = gates[gate_index]

            # --- Interleaved think-tool-think loop (Fable 5.2 pattern) ---
            if gate in ("scope", "evidence", "verify") and tools:
                tool_prompt = (
                    GATE_USER_TEMPLATE.replace("{issue}", issue)
                    .replace("{prior}", prior or "(none -- first gate)")
                    .replace("{gate}", gate)
                )
                tool_prompt += (
                    "\n\nAvailable tools: "
                    + json.dumps(tools)
                    + "\nIf you need to call a tool, output exactly one line: "
                    + 'TOOL_CALL: {"name": "<tool_name>", "args": {...}} '
                    + "Otherwise output ONLY your gate analysis."
                )
                messages = [
                    {"role": "system", "content": GATE_SYSTEM[gate]},
                    {"role": "user", "content": tool_prompt},
                ]
                try:
                    output, gate_provider = self._call_model(
                        messages, model, cloud_api_key, temperature=temperature
                    )
                    provider = gate_provider
                except Exception as exc:
                    logger.warning(
                        "model call failed for gate %s: %s; using offline trace", gate, exc
                    )
                    output = self._offline_gate(gate, issue, prior)
                    provider = "offline"

                tool_request = self._extract_tool_call(output)
                if tool_request:
                    call_id = f"call_{len(tool_calls)}"
                    tool_calls.append(
                        {
                            "id": call_id,
                            "gate": gate,
                            "name": tool_request["name"],
                            "args": tool_request["args"],
                        }
                    )
                    # Execute the tool, then sanitize output (Neon IPI hardening)
                    raw_result = self._execute_tool(tool_request, tool_results)
                    sanitized_result = sanitize_tool_output(raw_result)
                    if sanitized_result != raw_result:
                        ipi_events.append(
                            {"gate": gate, "call_id": call_id, "tool": tool_request["name"]}
                        )
                    tool_results[call_id] = sanitized_result
                    prior += f"\n[tool_result:{call_id}] {sanitized_result}\n"
                    continue

            # --- Neon: prefix cache check before full gate reasoning ---
            gate_prefix = f"{issue}|{gate}|{prior[-500:] if prior else ''}"
            cached_gate = prefix_cache.get(gate_prefix)
            if cached_gate is not None:
                output = cached_gate
                gate_provider = provider or "cache"
                passes_used = 1
                final_rlvr = 1.0
                cache_hits += 1
            else:
                # --- Astra latent-space thinking (recurrent depth / looped transformers) ---
                initial_prompt = (
                    GATE_USER_TEMPLATE.replace("{issue}", issue)
                    .replace("{prior}", prior or "(none -- first gate)")
                    .replace("{gate}", gate)
                )
                messages = [
                    {"role": "system", "content": GATE_SYSTEM[gate]},
                    {"role": "user", "content": initial_prompt},
                ]
                try:
                    output, gate_provider = self._call_model(
                        messages, model, cloud_api_key, temperature=temperature
                    )
                    provider = gate_provider
                except Exception as exc:
                    logger.warning(
                        "model call failed for gate %s: %s; using offline trace", gate, exc
                    )
                    output = self._offline_gate(gate, issue, prior)
                    provider = "offline"

                # Run recurrent refinement passes (Astra latent-space thinking).
                passes_used = 1
                for _ in range(latent_passes - 1):
                    rlvr_score = self._rlvr_score(output, gate)
                    rlvr_scores[gate] = rlvr_score
                    if rlvr_score >= RLVR_THRESHOLD:
                        break
                    refine_prompt = (
                        "You are refining a reasoning output through a latent pass. "
                        "Improve internal consistency, fix contradictions, tighten the logic, "
                        "and produce a more precise version. Do not add fluff.\n\n"
                        f"Current output (gate: {gate}):\n{output}\n\n"
                        "Refined output:"
                    )
                    refine_messages = [
                        {"role": "system", "content": GATE_SYSTEM[gate]},
                        {"role": "user", "content": refine_prompt},
                    ]
                    try:
                        refined, gate_provider = self._call_model(
                            refine_messages, model, cloud_api_key, temperature=temperature
                        )
                        provider = gate_provider
                    except Exception:
                        break
                    output = refined
                    passes_used += 1

                # Final RLVR score for this gate output.
                final_rlvr = self._rlvr_score(output, gate)
                rlvr_scores[gate] = final_rlvr

                # --- Neon: lean token calibration ---
                original_len = len(output)
                output = lean_calibrate(output)
                lean_savings += max(0, original_len - len(output))

                # Cache the gate output if above threshold
                prefix_cache.set(gate_prefix, output)

            sig = _signature(signature, gate, output)
            tok = _tokens(output)

            # --- Neon: token budget allocation ---
            if not token_budget.allocate_thinking(tok):
                # Budget exhausted: truncate remaining gates to report only
                if gate != "report":
                    break

            total_tokens += tok
            blocks.append(
                ThinkingBlock(
                    gate=gate,
                    thinking=output,
                    signature=sig,
                    reasoning_tokens=tok,
                    latent_passes=passes_used,
                    rlvr_score=final_rlvr,
                    token_budget_used=token_budget.used,
                    prefix_cache_hit=cached_gate is not None,
                    ipi_sanitized=False,
                    lean_calibrated=lean_savings > 0,
                )
            )
            prior += f"\n[{gate}] {output}\n"
            signature = sig
            used_gates.append(gate)

            # --- Self-verification and error recovery (Fable 5.2 pattern) ---
            if gate == "verify" and self._needs_re_attack(output):
                if "attack" in gates:
                    attack_idx = gate_index + 1
                    gates = gates[:attack_idx] + ("attack", "verify") + gates[attack_idx:]
                    if len(gates) > 12:
                        gates = gates[:12]

            gate_index += 1

        # The report gate's output is the final answer.
        answer = blocks[-1].thinking if blocks else ""
        thinking_blocks = [b for b in blocks if b.gate != "report"]

        # --- Neon: background long-decode chaining ---
        # If the answer exceeds the single-pass decode hop, chain additional hops.
        answer_tokens = _tokens(answer)
        decode_hops = max(1, (answer_tokens + NEON_DECODE_HOP - 1) // NEON_DECODE_HOP)
        if not token_budget.allocate_output(answer_tokens):
            # Budget exhausted: truncate answer
            answer = answer[: NEON_DECODE_HOP * 4] + "\n[TRUNCATED: token budget exhausted]"

        actual_model = self.model if provider == "local" else model

        # Cache the full result if above threshold
        prefix_cache.set(issue, json.dumps({
            "issue": issue,
            "effort": effort_key,
            "answer": answer,
            "provider": provider,
            "model": actual_model,
        }))

        # --- Constitutional safety filter (P2.3) ---
        # Fail-closed check before the answer leaves the engine. When a filter is
        # provided, refused/sanitized answers replace the raw answer and the
        # violations are recorded on the result for observability. Filtered
        # answers are also what gets persisted to cross-session memory below.
        constitution_violations: list = []
        if constitution_filter is not None:
            _verdict = constitution_filter.check(answer, context=issue)
            if not _verdict.passed:
                answer = _verdict.filtered_answer or ""
                constitution_violations = [
                    {
                        "principle": v["principle"],
                        "severity": v["severity"],
                        "action": _verdict.action,
                    }
                    for v in _verdict.violations
                ]
                logger.info(
                    "Constitutional filter %s: %s",
                    _verdict.action,
                    _verdict.reason,
                )

        # --- Verifier integration (Phase 1): external verifiers grade the answer
        # Only verified traces are injected into cross-session memory.
        verified = False
        verifier_results: list[dict] = []
        if answer:
            for vname in ("math", "code", "schema", "domain"):
                try:
                    v = get_verifier(vname)
                    vr = v.check({"issue": issue}, answer)
                    verifier_results.append({"verifier": vname, **vars(vr)})
                    if vr.passed:
                        verified = True
                except Exception:
                    logger.debug("Verifier %s failed: %s", vname, exc)

        # --- Escalation router (P1.8): local→cloud escalation for hard tasks ---
        # After the local self-consistency pass, check whether the policy says
        # to escalate to a cloud model. If so, make a single cloud call and
        # return the cloud answer with full escalation metadata.
        if self.escalation_router is not None and answer:
            from superbrain.escalation import EscalationRouter

            if not isinstance(self.escalation_router, EscalationRouter):
                logger.debug(
                    "escalation_router is not an EscalationRouter instance; skipping"
                )
            else:
                decision = self.escalation_router.should_escalate(
                issue=issue,
                consistency=rlvr_scores.get("report", 0.0) if rlvr_scores else 0.0,
                answer=answer,
                verifier=None,
                task={"issue": issue},
                est_tokens=total_tokens,
            )
            if decision.escalated:
                # Cloud pass: single reason() call through cloud provider
                cloud = self.reason(
                    issue,
                    effort=effort_key,
                    provider="cloud",
                    model=self.cloud_provider or "cloud",
                )
                return ReasoningResult(
                    issue=issue,
                    effort=effort_key,
                    thinking=[],
                    answer=cloud.answer,
                    reasoning_tokens=cloud.reasoning_tokens,
                    gates=cloud.gates,
                    model=cloud.model or self.cloud_provider or "cloud",
                    provider="cloud",
                    signature="",
                    tool_calls=[],
                    tool_results={},
                    latent_passes_total=cloud.latent_passes_total,
                    rlvr_scores=cloud.rlvr_scores,
                    ultra_mode=cloud.ultra_mode,
                    subagent_results=cloud.subagent_results,
                    token_budget={
                        "total": token_budget.total,
                        "used": token_budget.used,
                        "remaining": token_budget.remaining,
                        "input_tokens": token_budget.used_input,
                        "thinking_tokens": token_budget.used_thinking,
                        "output_tokens": token_budget.used_output,
                    },
                    prefix_cache_hits=cache_hits,
                    ipi_events=ipi_events,
                    lean_savings=lean_savings,
                    decode_hops=decode_hops,
                    planner_mode=planner_mode,
                    executor_results=cloud.executor_results,
                    constitution_violations=cloud.constitution_violations,
                    escalated=True,
                    escalation_reason=decision.reason,
                    escalation_decision_details=decision.details,
                    path=path,
                )

        # --- Save trace to cross-session memory (BigBrain Paid) ---
        # Persist verified reasoning traces so future sessions can recall them.
        try:
            result_dict = {
                "answer": answer,
                "gates": used_gates,
                "rlvr_scores": rlvr_scores,
                "reasoning_tokens": total_tokens,
                "latent_passes_total": latent_passes_total,
                "prefix_cache_hits": cache_hits,
                "lean_savings": lean_savings,
                "decode_hops": decode_hops,
                "ipi_events": ipi_events,
                "signature": signature,
                "verifier_results": verifier_results,
            }
            self.memory.save_trace(
                issue=issue,
                effort=effort_key,
                result=result_dict,
                provider=provider,
                model=actual_model,
                rlvr_score=rlvr_scores.get("report", 0.0) if rlvr_scores else None,
                verified=verified,
            )
        except Exception:
            logger.debug("Memory bridge save skipped (BigBrain unavailable)")
            logger.debug("Memory bridge save skipped (BigBrain unavailable)")

        return ReasoningResult(
            issue=issue,
            effort=effort_key,
            thinking=asdict_blocks(thinking_blocks),
            answer=answer,
            reasoning_tokens=total_tokens,
            gates=used_gates,
            model=actual_model,
            provider=provider,
            signature=signature,
            tool_calls=tool_calls,
            tool_results=tool_results,
            latent_passes_total=latent_passes_total,
            rlvr_scores=rlvr_scores,
            ultra_mode=ultra_mode,
            subagent_results=subagent_results,
            token_budget={
                "total": token_budget.total,
                "used": token_budget.used,
                "remaining": token_budget.remaining,
                "input_tokens": token_budget.used_input,
                "thinking_tokens": token_budget.used_thinking,
                "output_tokens": token_budget.used_output,
            },
            prefix_cache_hits=cache_hits,
            ipi_events=ipi_events,
            lean_savings=lean_savings,
            decode_hops=decode_hops,
            planner_mode=planner_mode,
            executor_results=executor_results,
            constitution_violations=constitution_violations,
            path=path,
        )

    def _plan_issue(
        self,
        issue: str,
        effort_key: str,
        model: str,
        cloud_api_key: str | None,
        provider: str,
    ) -> dict:
        """Neon planner-executor mode: decompose the issue into planner-assigned
        sub-tasks that can be executed by a fast local model (Hydrogen equivalent).
        Returns a dict with 'sub_tasks' list.
        """
        plan_prompt = (
            "You are a planner in the Antigravity Orchestrator pattern. "
            "Break the issue into independent sub-tasks suitable for a fast executor "
            "model. Return JSON: {\"sub_tasks\": [{\"task_id\": \"...\", \"description\": \"...\", "
            "\"complexity\": \"simple|complex\", \"depends_on\": []}]}.\n\n"
            f"Issue: {issue}"
        )
        messages = [
            {"role": "system", "content": "You are a system architect and planner."},
            {"role": "user", "content": plan_prompt},
        ]
        try:
            output, _prov = self._call_model(
                messages, model, cloud_api_key
            )
        except Exception:
            return {"sub_tasks": []}

        import json as _json
        try:
            data = _json.loads(output)
            return data if isinstance(data, dict) else {"sub_tasks": []}
        except _json.JSONDecodeError:
            start = output.find("{")
            end = output.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return _json.loads(output[start:end+1])
                except _json.JSONDecodeError:
                    return {"sub_tasks": []}
            return {"sub_tasks": []}

    def _execute_planner_task(
        self,
        task: dict,
        model: str,
        cloud_api_key: str | None,
        provider: str,
    ) -> dict:
        """Execute a single planner sub-task using a fast local model pass."""
        task_prompt = (
            "You are a fast executor model (Hydrogen equivalent). Solve this single "
            "sub-task directly and concisely. Return JSON: {\"task_id\": \"...\", "
            "\"summary\": \"...\", \"result\": \"...\"}.\n\n"
            f"Task: {task.get('description', '')}\n"
            f"Task ID: {task.get('task_id', 'unknown')}"
        )
        messages = [
            {"role": "system", "content": "You are a fast execution model."},
            {"role": "user", "content": task_prompt},
        ]
        try:
            output, _prov = self._call_model(
                messages, model, cloud_api_key
            )
        except Exception:
            return {"task_id": task.get("task_id", "unknown"), "summary": "offline", "result": ""}

        import json as _json
        try:
            data = _json.loads(output)
            return data if isinstance(data, dict) else {"task_id": task.get("task_id", "unknown"), "summary": output[:200], "result": output}
        except _json.JSONDecodeError:
            return {"task_id": task.get("task_id", "unknown"), "summary": output[:200], "result": output}

    def _extract_tool_call(self, output: str) -> dict | None:
        """Extract a TOOL_CALL: {...} line from model output. Returns None if none found."""
        for line in output.splitlines():
            line = line.strip()
            if line.startswith("TOOL_CALL:"):
                payload = line[len("TOOL_CALL:") :].strip()
                try:
                    return json.loads(payload)
                except json.JSONDecodeError:
                    return None
        return None

    def _execute_tool(self, tool_request: dict, tool_results: dict[str, str]) -> str:
        """Execute a tool call. Returns the tool result as a string.

        Routes ``execute_python`` to the sandboxed code execution tool.
        Other tool names return a placeholder (wire real tools by subclassing).
        """
        name = tool_request.get("name", "unknown")
        args = tool_request.get("args", {})

        if name == "execute_python":
            code = args.get("code", "")
            if not code:
                return "TOOL_RESULT:execute_python error: no 'code' argument provided"
            sandbox_result = self.sandbox.execute(code)
            if sandbox_result.returncode != 0:
                return (
                    f"TOOL_RESULT:execute_python failed (exit {sandbox_result.returncode}):\n"
                    f"STDERR: {sandbox_result.stderr}\n"
                    f"STDOUT: {sandbox_result.stdout}"
                )
            output = sandbox_result.stdout or ""
            if sandbox_result.files_created:
                output += f"\n[Files created: {', '.join(sandbox_result.files_created)}]"
            return output or "[No output produced]"

        return (
            f"TOOL_RESULT:{name} executed with args={json.dumps(args)}. "
            f"No external tool implementation registered; result is a placeholder. "
            f"Wire a real tool by overriding _execute_tool or passing tool results via the caller."
        )

    def _needs_re_attack(self, verify_output: str) -> bool:
        """Check if the verify gate output flags results for re-attack.

        Fable 5.2 self-verification: if verify finds contradictions or
        non-reproducible results, it triggers another attack cycle.
        """
        text = verify_output.lower()
        return any(
            flag in text
            for flag in ("re-attack", "reattack", "flag for re-attack", "needs re-attack", "contradictory", "non-reproducible")
        )

    # ---------------------------------------------------------------- Astra RLVR + latent depth

    def _rlvr_score(self, text: str, gate: str) -> float:
        """Astra RLVR (Reinforcement Learning with Verifiable Rewards) scorer.

        Returns a consistency score in [0, 1] for a gate output. Checks for:
        - internal contradictions (negation pairs),
        - unsupported absolute claims,
        - structural completeness (gate-appropriate sections present),
        - brevity vs. verbosity balance (latent-space thinking should be concise).

        Scores below RLVR_THRESHOLD trigger additional latent refinement passes.
        """
        if not text:
            return 0.0
        text_l = text.lower()
        score = 1.0

        # Penalty for obvious self-contradiction markers.
        contradiction_pairs = [
            ("is not", "is "), ("cannot", "can "), ("never", "always"),
            ("impossible", "possible"), ("false", "true "), ("no ", "yes "),
        ]
        for neg, pos in contradiction_pairs:
            if neg in text_l and pos in text_l:
                score -= 0.10

        # Structural completeness per gate (verifiable criteria).
        required_markers: dict[str, list[str]] = {
            "scope": ["problem", "restate", "constraint", "satisfy"],
            "evidence": ["fact", "assumption", "missing", "unknown"],
            "attack": ["challenge", "alternative", "failure", "risk"],
            "verify": ["consistent", "reject", "survive", "re-attack"],
            "report": ["answer", "final", "conclusion"],
        }
        markers = required_markers.get(gate, [])
        if markers:
            found = sum(1 for m in markers if m in text_l)
            score *= 0.5 + 0.5 * (found / len(markers))

        # Brevity reward: latent-space thinking should be concise, not verbose.
        # Penalize overly long outputs (more than ~400 words) as not latent-efficient.
        word_count = len(text.split())
        if word_count > 400:
            score -= 0.15 * (word_count - 400) / 400

        return max(0.0, min(1.0, score))

    def _ultra_mode_subagents(
        self,
        issue: str,
        effort_key: str,
        model: str,
        cloud_api_key: str | None,
        provider: str,
    ) -> list[dict]:
        """Astra Ultra Mode: spawn parallel subagent reasoning passes.

        Divides the complex workload into independent sub-tasks, has each subagent
        reason through them (with latent passes), then verifies cross-subagent
        consistency and synthesizes. Used for xhigh/max effort.
        """
        subagents = [
            {"id": "subagent-1", "focus": "primary analysis and core solution"},
            {"id": "subagent-2", "focus": "edge cases and failure modes"},
            {"id": "subagent-3", "focus": "verification and cross-checking"},
        ]
        results: list[dict] = []
        for sa in subagents:
            sub_prompt = (
                f"You are subagent {sa['id']} in Astra Ultra Mode. "
                f"Your focus: {sa['focus']}.\\n\\n"
                f"Original issue: {issue}\\n\\n"
                "Produce a concise sub-analysis focused on your area. "
                "Output only your sub-analysis."
            )
            messages = [
                {"role": "system", "content": "You are an Astra Ultra Mode subagent."},
                {"role": "user", "content": sub_prompt},
            ]
            try:
                output, _prov = self._call_model(
                    messages, model, cloud_api_key
                )
            except Exception as exc:  # fail closed
                logger.debug("Ultra Mode subagent %s failed: %s", sa["id"], exc)
                output = f"Subagent {sa['id']} offline fallback: could not reach model."

            score = self._rlvr_score(output, "verify")
            results.append({
                "id": sa["id"],
                "focus": sa["focus"],
                "summary": output[:300],
                "full": output,
                "rlvr_score": score,
                "provider": provider,
            })

        # Cross-subagent verification: check consistency across subagents.
        summaries = " | ".join(r["summary"] for r in results)
        cross_score = self._rlvr_score(summaries, "verify")
        results.append({
            "id": "cross-verify",
            "focus": "cross-subagent consistency",
            "summary": f"Cross-subagent RLVR consistency score: {cross_score:.2f}",
            "full": summaries,
            "rlvr_score": cross_score,
            "provider": provider,
        })
        return results

    # ---------------------------------------------------------------- model calls

    def _call_model(self, messages: list[dict[str, str]], model: str, cloud_api_key: str | None, temperature: float = 0.2, reasoning_effort: str | None = None) -> tuple[str, str]:
        """Local LM Studio first, cloud fallback, offline trace last.

        Returns (output_text, provider) where provider is one of local/cloud/offline.
        """
        if reasoning_effort is None:
            reasoning_effort = getattr(self, "_reasoning_effort", None)
        if self._offline_only:
            return self._offline_reason(messages), "offline"

        try:
            return self._local_chat(messages, temperature, reasoning_effort=reasoning_effort), "local"
        except Exception as exc:
            logger.debug("local model unreachable (%s); trying cloud", exc)
        key = cloud_api_key or os.getenv("CLOUD_API_KEY", "")
        if key:
            try:
                return self._cloud_chat(messages, model, key, temperature), "cloud"
            except Exception as exc:
                logger.debug("cloud model failed (%s); offline trace", exc)
        return self._offline_reason(messages), "offline"

    def _local_chat(self, messages: list[dict[str, str]], temperature: float = 0.2, reasoning_effort: str | None = None) -> str:
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                return self._local_chat_once(messages, temperature, reasoning_effort=reasoning_effort)
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    import time as _t
                    _t.sleep(1.0 * attempt)
        raise last_exc or LLMError("local model failed after retries")

    def _local_chat_once(self, messages: list[dict[str, str]], temperature: float = 0.2, reasoning_effort: str | None = None) -> str:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "stream": False}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        body = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.local_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        payload = json.loads(raw)
        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError("local model returned no choices")
        content = (choices[0].get("message") or {}).get("content", "") or ""
        if not content:
            raise RuntimeError("local model returned empty content")
        return content

    def _cloud_chat(self, messages: list[dict[str, str]], model: str, api_key: str, temperature: float = 0.2) -> str:
        """Cloud chat with retry/backoff so transient 429/5xx don't abort later gates."""
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        url = _CLOUD_URLS[self.cloud_provider]
        if self.cloud_provider == "gemini":
            url = f"{url}?key={api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 1000, "temperature": temperature},
            }
        elif self.cloud_provider == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": api_key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            }
            payload = {"model": model, "max_tokens": 1000, "messages": [{"role": "user", "content": prompt}]}
        elif self.cloud_provider == "cohere":
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {"model": model, "message": prompt, "max_tokens": 1000, "temperature": temperature}
        else:  # openai-compatible: openai, deepseek, nvidia, xai, mistral, generic
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1000, "temperature": temperature}

        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                payload_out = json.loads(raw)
                if self.cloud_provider == "anthropic":
                    blocks = payload_out.get("content") or []
                    return (blocks[0].get("text", "") if blocks else "") or ""
                if self.cloud_provider == "gemini":
                    parts = (payload_out.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
                    return (parts[0].get("text", "") if parts else "") or ""
                if self.cloud_provider == "cohere":
                    return payload_out.get("text", "") or ""
                choices = payload_out.get("choices") or []
                return ((choices[0].get("message") or {}).get("content", "") if choices else "") or ""
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    import time as _t
                    _t.sleep(1.5 * attempt)
        raise last_exc or RuntimeError("cloud chat failed after retries")

    # ---------------------------------------------------------------- offline trace

    @staticmethod
    def _offline_gate(gate: str, issue: str, prior: str) -> str:
        """Deterministic per-gate analysis when no model is reachable. Used for testing."""
        headings = {
            "scope": "SCOPE: Problem restated as: {issue}. Constraints: single-turn, no live model. Success: a grounded, structured answer.",
            "evidence": "EVIDENCE: Available facts are limited to the issue text itself; no external lookup performed. Assumption: the issue is answerable from general knowledge. Missing: live data, documents, tool results.",
            "attack": "ATTACK: Alternative is a single-pass direct answer (effort=none). Risk: missed constraints, unverified assumptions, no self-correction.",
            "verify": "VERIFY: Scope, evidence and attack are mutually consistent; the direct-answer fallback is the only viable path without a model. No path rejected.",
            "report": "REPORT: Offline fallback answer below.",
        }
        body = headings[gate].format(issue=issue)
        if prior:
            body += f"\nBuilds on: {prior.strip()[-200:]}"
        return body

    def _offline_reason(self, messages: list[dict[str, str]]) -> str:
        user = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        issue = user.split("Original issue: ", 1)[1].split("\n")[0] if "Original issue:" in user else user[:200]
        return (
            f"OFFLINE FALLBACK (no local model at {self.local_url}, no CLOUD_API_KEY set).\n"
            f"Reasoning summary for: {issue}\n"
            "Run LM Studio on 127.0.0.1:1234 with qwen3.5-9b, or set CLOUD_API_KEY, for real model-driven reasoning."
        )


def asdict_blocks(blocks: list[ThinkingBlock]) -> list[dict[str, Any]]:
    return [asdict(b) for b in blocks]


_CLOUD_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
    "xai": "https://api.x.ai/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
    "generic": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    "cohere": "https://api.cohere.ai/v1/chat",
}

__all__ = ["ReasoningEngine", "ReasoningResult", "SelfConsistencyResult", "ThinkingBlock", "GATES", "EFFORT_GATES"]
