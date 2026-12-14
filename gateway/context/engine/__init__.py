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
        """Delegate to actual model; placeholder for production wiring."""
        provider = self.provider or "lmstudio"  # fallback
        if any(x in provider for x in ("deepseek",)):
            model = "deepseek/v3"
        elif any(x in provider for x in ("lmstudio",)):
            model = "qwen3.5-9b-the-defiant-fable"
        else:
            model = "nvidia/nemotron-3.5-lightning"

        # Production wiring would hit Hermes superbrain API or LM Studio endpoint here.
        return f"[{gate_label}] Model={model} Prompt={prompt[:120]}..."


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
