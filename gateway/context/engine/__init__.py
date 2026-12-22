# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Gateway plugin loader for reasoning engine."""

import os, sys
from typing import Any


class ContextBase: pass  # noqa: F811


class FreeReasoningBrain(ContextBase):
    """Autoloaded Reasoning Brain — Mixture-of-Reasoning Gates."""

    def __init__(self):
        super().__init__()
        self.provider = os.getenv("HERMES_REASONING_PROVIDER", "lmstudio").lower()
        self.tone = os.getenv("HERMES_REASONING_TONE", "direct").lower()
        self.model = os.getenv("HERMES_SUPERBRAIN_MODEL") or "qwen3.8-4b-distill"

    def process(self, message: str) -> tuple[str, str]:
        """Called by Hermes gateway on every user prompt."""
        scope = f"[SCOPE] Restate so we know what to solve: {message}"
        scope_resp = self._fast_call(scope, "scope")

        decompose = f"[DECONSTRUCT] Steps + data: {message} \n{scope_resp}"
        decomp_resp = self._fast_call(decompose, "deconstruct")

        think1 = f"[THINK_1] Fast pass → {decomp_resp}"
        think1_resp = self._fast_call(think1, "reason_pass_1")

        think2 = f"[THINK_2] Slow pass (trade-offs/edge cases) → {think1_resp}"
        think2_resp = self._fast_call(think2, "reason_pass_2")

        depth = os.getenv("HERMES_REASONING_DEPTH", "").lower() in ("deep", "high")
        think3_resp = ""
        if depth:
            think3 = f"[THINK_3] Deep pass (risk-assessment + fallbacks) → {think2_resp}"
            think3_resp = self._fast_call(think3, "reason_pass_3")

        gate = f"[GATEKEEPER] Evidence traceability: {think2_resp if not depth else think3_resp}"
        gate_resp = self._fast_call(gate, "gatekeeper")

        final = f"[SYNTHESIZE] Plain-claims answer only: {gate_resp}"
        final_resp = self._fast_call(final, "synthesize")

        blocks_raw = [scope_resp, decomp_resp, think1_resp, think2_resp]
        if depth:
            blocks_raw.append(think3_resp)
        blocks_raw.extend([gate_resp, final_resp])

        labels = ["SCOPE", "DECONSTRUCT", "THINK_1", "THINK_2"] + ("THINK_3" if depth else []) + ["GATEKEEPER", "FINAL"]
        thinking_md = "\n\n".join(f"{label.upper()}: {part}" for label, part in zip(labels, blocks_raw))

        return thinking_md, final_resp

    def _fast_call(self, prompt: str, gate_label: str) -> str:
        """Delegate to actual model via LM Studio endpoint."""
        import json, urllib.request
        provider = self.provider or "lmstudio"
        if any(x in provider for x in ("deepseek",)):
            model = "deepseek/v3"
        elif any(x in provider for x in ("lmstudio",)):
            model = os.getenv("HERMES_SUPERBRAIN_MODEL") or "qwen3.8-4b-distill"
        else:
            model = "nvidia/nemotron-3.5-lightning"

        try:
            body = json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1000,
                "temperature": 0.2,
                "reasoning_effort": "none",
            }).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:1234/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choices = data.get("choices") or []
                if not choices:
                    return ""
                return choices[0].get("message", {}).get("content", "").strip()
        except Exception as exc:
            return f"[{gate_label}] Error: {exc}"

    def reason(self, issue: str, effort: str = "medium", model: str | None = None,
               cloud_api_key: str | None = None, provider: str | None = None,
               tools: list[dict] | None = None, token_budget_total: int = 1048576,
               planner_mode: bool = False, prev_signature: str = "") -> Any:
        """Reasoning interface compatible with SuperBrain's reason() contract."""
        from types import SimpleNamespace
        thinking_md, final_resp = self.process(issue)
        return SimpleNamespace(
            issue=issue,
            effort=effort,
            thinking=[],
            answer=final_resp,
            reasoning_tokens=len(thinking_md) // 4,
            gates=["scope", "evidence", "verify", "report"],
            model=self.model if hasattr(self, 'model') else model or os.getenv("HERMES_SUPERBRAIN_MODEL") or "qwen3.8-4b-distill",
            provider="local",
            signature="",
            tool_calls=[],
            tool_results={},
            latent_passes_total=0,
            rlvr_scores={},
            ultra_mode=False,
            subagent_results=[],
            token_budget={"total": token_budget_total, "used": 0, "remaining": token_budget_total, "input_tokens": 0, "thinking_tokens": 0, "output_tokens": 0},
            prefix_cache_hits=0,
            ipi_events=[],
            lean_savings=0,
            decode_hops=1,
            planner_mode=False,
            executor_results=[],
        )


def register_plugin(name: str = "reasoning-engine") -> None:
    """Register a free-tier reasoning brain that autoloads at Hermes startup."""
    # Stub — actual registration lives in Hermes' ContextEngine registry, not this stub.
    pass  # noqa: F401


# Demo self-test (runs only when executed directly)

if __name__ == "__main__":
    print("\n=== FreeReasoningBrain Self-Test ===\n")
    test_prompt = "Explain why Hermes needs its own reasoning brain instead of always routing to cloud AI."
    thinking, final = FreeReasoningBrain().process(test_prompt)

    print("Thinking Blocks:\n" + thinking)
    print("\nFinal Answer:")
    print(final)
