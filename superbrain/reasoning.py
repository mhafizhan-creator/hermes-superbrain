"""Hermes brain: Claude Fable adaptive thinking + ChatGPT Astra reasoning effort.

Mixture of two frontier reasoning styles:

- Claude Fable (Anthropic): adaptive thinking is always on. The model works through the
  problem in its own words before answering; each reasoning step arrives as a `thinking`
  block ahead of the final `text` answer. Thinking carries a `signature` so it can be
  passed back unchanged across turns (reasoning continuity), and thinking can appear again
  between steps. Raw chain of thought is never returned -- only a summary per step.
- ChatGPT Astra / o-family (OpenAI): `reasoning.effort` (none..max) guides how much the
  model thinks before responding. Reasoning tokens are internal and counted; planning and
  tool-like checking are woven into the reasoning pass.

Gate pipeline (Fable Mode five gates, injected as an explicit cognitive procedure so small
local models can follow frontier reasoning habits):

    scope -> evidence -> attack -> verify -> report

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

logger = logging.getLogger("superbrain.reasoning")

DEFAULT_LOCAL_URL = "http://127.0.0.1:1234"
DEFAULT_MODEL = "qwen3.5-9b-the-defiant-fable-uncensored-heretic-neo-imatrix-max-mtp"
DEFAULT_CLOUD_PROVIDER = "nvidia"

GATES = ("scope", "evidence", "attack", "verify", "report")

# effort -> gate sequence. More effort = more gates, attack/verify repeated for depth.
EFFORT_GATES: dict[str, tuple[str, ...]] = {
    "none": ("report",),
    "low": ("scope", "report"),
    "medium": ("scope", "evidence", "verify", "report"),
    "high": ("scope", "evidence", "attack", "verify", "report"),
    "xhigh": ("scope", "evidence", "attack", "verify", "attack", "verify", "report"),
    "max": ("scope", "evidence", "attack", "verify", "attack", "verify", "report"),
}

GATE_SYSTEM: dict[str, str] = {
    "scope": (
        "You are the SCOPE gate of a reasoning engine. Restate the problem in the user's "
        "own words, list constraints and unknowns, and state what a correct answer must "
        "satisfy. Do not solve the problem yet. Output only the scoping analysis."
    ),
    "evidence": (
        "You are the EVIDENCE gate. List relevant facts, flag assumptions that are "
        "unverified, and state what information is missing. Do not solve yet."
    ),
    "attack": (
        "You are the ATTACK gate. Challenge the scoping and evidence. Try alternative "
        "approaches, find failure modes, and argue against the most obvious path."
    ),
    "verify": (
        "You are the VERIFY gate. Check every intermediate result for internal "
        "consistency. Reject paths that do not hold up and name the approach that survives."
    ),
    "report": (
        "You are the REPORT gate. Produce the final answer to the original problem, "
        "grounded in the verified analysis above. This text is the answer the user sees."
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
    ) -> None:
        self.local_url = (local_url or os.getenv("HERMES_SUPERBRAIN_LOCAL_URL") or DEFAULT_LOCAL_URL).rstrip("/")
        self.model = model or os.getenv("HERMES_SUPERBRAIN_MODEL") or DEFAULT_MODEL
        self.cloud_provider = cloud_provider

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
    ) -> ReasoningResult:
        """Run reasoning with automatic backend detection.

        Detects which AI is available (local LM Studio preferred, then cloud via
        CLOUD_API_KEY, then offline trace) and runs on the best available backend.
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
        )

    # ------------------------------------------------------------------ public API

    def reason(
        self,
        issue: str,
        effort: str = "medium",
        model: str | None = None,
        cloud_api_key: str | None = None,
        provider: str | None = None,
        prev_signature: str = "",
    ) -> ReasoningResult:
        """Run one Fable+Astra reasoning pass over *issue*.

        Returns thinking blocks (Fable style) plus a final answer (Astra style), with
        reasoning-effort-controlled depth and a chained signature for continuity.
        Set provider=\"auto\" to auto-detect which AI is available (local preferred,
        then cloud, then offline).
        """
        issue = (issue or "").strip()
        if not issue:
            return ReasoningResult(issue=issue, effort=effort, model=self.model, provider="local")

        effort_key = effort.lower().strip() if isinstance(effort, str) else "medium"
        if effort_key not in EFFORT_GATES:
            effort_key = "medium"
        model = model or self.model
        if provider == "auto" or provider is None:
            detected = self.detect_backend()
            provider = detected["provider"]
            if provider == "offline":
                cloud_api_key = None
        elif provider == "local":
            cloud_api_key = None  # force local only
        gates = EFFORT_GATES[effort_key]

        blocks: list[ThinkingBlock] = []
        prior = ""
        signature = prev_signature
        total_tokens = 0
        used_gates: list[str] = []
        provider = "offline"
        answer = ""

        for gate in gates:
            prompt = (
                GATE_USER_TEMPLATE.replace("{issue}", issue)
                .replace("{prior}", prior or "(none -- first gate)")
                .replace("{gate}", gate)
            )
            messages = [
                {"role": "system", "content": GATE_SYSTEM[gate]},
                {"role": "user", "content": prompt},
            ]
            try:
                output, gate_provider = self._call_model(messages, model=model, cloud_api_key=cloud_api_key)
                provider = gate_provider
            except Exception as exc:  # fail closed: offline deterministic trace
                logger.warning("model call failed for gate %s: %s; using offline trace", gate, exc)
                output = self._offline_gate(gate, issue, prior)
                provider = "offline"

            sig = _signature(signature, gate, output)
            tok = _tokens(output)
            total_tokens += tok
            blocks.append(
                ThinkingBlock(
                    gate=gate,
                    thinking=output,
                    signature=sig,
                    reasoning_tokens=tok,
                )
            )
            prior += f"\n[{gate}] {output}\n"
            signature = sig
            used_gates.append(gate)

        # The report gate's output is the final answer (text block); everything before it
        # is thinking. If effort=none there is only report, which is still the answer.
        answer = blocks[-1].thinking if blocks else ""
        thinking_blocks = [b for b in blocks if b.gate != "report"]

        # Reflect the model actually used: local uses self.model; cloud uses the requested model.
        actual_model = self.model if provider == "local" else model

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
        )

    # ---------------------------------------------------------------- model calls

    def _call_model(self, messages: list[dict[str, str]], model: str, cloud_api_key: str | None) -> tuple[str, str]:
        """Local LM Studio first, cloud fallback, offline trace last.

        Returns (output_text, provider) where provider is one of local/cloud/offline.
        """
        try:
            return self._local_chat(messages), "local"
        except Exception as exc:
            logger.debug("local model unreachable (%s); trying cloud", exc)
        key = cloud_api_key or os.getenv("CLOUD_API_KEY", "")
        if key:
            try:
                return self._cloud_chat(messages, model, key), "cloud"
            except Exception as exc:
                logger.debug("cloud model failed (%s); offline trace", exc)
        return self._offline_reason(messages), "offline"

    def _local_chat(self, messages: list[dict[str, str]]) -> str:
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                return self._local_chat_once(messages)
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    import time as _t
                    _t.sleep(1.0 * attempt)
        raise last_exc or LLMError("local model failed after retries")

    def _local_chat_once(self, messages: list[dict[str, str]]) -> str:
        body = json.dumps(
            {"model": self.model, "messages": messages, "temperature": 0.2, "stream": False}
        ).encode("utf-8")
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

    def _cloud_chat(self, messages: list[dict[str, str]], model: str, api_key: str) -> str:
        """Cloud chat with retry/backoff so transient 429/5xx don't abort later gates."""
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        url = _CLOUD_URLS[self.cloud_provider]
        if self.cloud_provider == "gemini":
            url = f"{url}?key={api_key}"
            headers = {"Content-Type": "application/json"}
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 1000, "temperature": 0.2},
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
            payload = {"model": model, "message": prompt, "max_tokens": 1000, "temperature": 0.2}
        else:  # openai-compatible: openai, deepseek, nvidia, xai, mistral, generic
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1000, "temperature": 0.2}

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

__all__ = ["ReasoningEngine", "ReasoningResult", "ThinkingBlock", "GATES", "EFFORT_GATES"]
