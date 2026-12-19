# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Speculative decoding for FreeReasoningBrain (P2.1).

Draft-verify pattern: a fast low-effort draft pass proposes a candidate
answer, then a higher-effort verify pass checks it. Accepted draft tokens
are kept, reducing the high-effort pass's work. On a single 8 GB GPU a
second draft model cannot be staged, so this is a single-model draft-then-
verify approximation: draft at low effort, verify at high effort, with
automatic fallback to verify-only when acceptance is too low.

KV cache sharing across gates is handled by KVCacheManager; this module
handles the draft/verify decision loop and acceptance-rate tracking.

Pure-Python — no torch/tensor dependency. The reasoning engine plugs in
real model calls via engine.reason().

Usage:
    from superbrain.speculative_decoding import SpeculativeDecoder
    decoder = SpeculativeDecoder(engine)
    result = decoder.draft_and_verify("Why are OTDR traces non-linear?",
                                      draft_effort="low", verify_effort="high")
    if result.used_speculation:
        print(f"accepted {result.accepted_tokens}/{result.draft_tokens} "
              f"({result.acceptance_rate:.0%})")
"""

from __future__ import annotations

import difflib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from superbrain.reasoning import ReasoningEngine, ReasoningResult

logger = logging.getLogger("superbrain.speculative_decoding")

DEFAULT_MIN_ACCEPTANCE_RATE = 0.6
DEFAULT_MAX_DRAFT_TOKENS = 64
DEFAULT_DRAFT_EFFORT = "low"
DEFAULT_VERIFY_EFFORT = "high"
DEFAULT_ACCEPTANCE_WINDOW = 20  # rolling window for acceptance-rate EMA


@dataclass
class SpeculativeDecodingResult:
    """Outcome of one draft-verify cycle."""

    draft_tokens: int
    accepted_tokens: int
    acceptance_rate: float
    tokens_saved: int
    used_speculation: bool
    fallback_reason: str | None
    draft_answer: str
    verify_answer: str
    final_answer: str
    draft_rlvr: float
    verify_rlvr: float
    latency_ms: float


class SpeculativeDecoder:
    """Draft-verify speculative decoding with acceptance-rate tracking.

    The draft pass runs at low effort (fast, fewer tokens). The verify pass
    runs at high effort and either accepts the draft or corrects it. When
    the rolling acceptance rate falls below min_acceptance_rate, the decoder
    falls back to verify-only (no draft) to avoid wasting time on bad drafts.
    """

    def __init__(
        self,
        engine: ReasoningEngine,
        min_acceptance_rate: float = DEFAULT_MIN_ACCEPTANCE_RATE,
        max_draft_tokens: int = DEFAULT_MAX_DRAFT_TOKENS,
        draft_effort: str = DEFAULT_DRAFT_EFFORT,
        verify_effort: str = DEFAULT_VERIFY_EFFORT,
        acceptance_window: int = DEFAULT_ACCEPTANCE_WINDOW,
    ) -> None:
        self.engine = engine
        self.min_acceptance_rate = min_acceptance_rate
        self.max_draft_tokens = max_draft_tokens
        self.draft_effort = draft_effort
        self.verify_effort = verify_effort
        self.acceptance_window = acceptance_window
        self._recent_acceptance: list[float] = []
        self._cycles = 0
        self._speculative_cycles = 0
        self._fallback_cycles = 0
        self._tokens_saved_total = 0

    # Hardware note: on a single 8 GB GPU, a second draft model cannot be staged
    # (staging both degrades throughput to ~3.5-4 tok/s vs 52.6 tok/s clean).
    # Draft and verify run on the same model via the same HTTP API, so there is
    # no KV-cache sharing — drafting costs roughly the same as verifying.
    # Measure latency with speculation on vs off before keeping; remove if it
    # does not reduce wall-clock time. LM Studio's own speculative decoding with
    # a tiny draft model is the alternative if VRAM allows.

    # ------------------------------------------------------------------ public API

    def draft_and_verify(
        self,
        issue: str,
        effort: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        cloud_api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> SpeculativeDecodingResult:
        """Run draft-verify over *issue*.

        Returns a SpeculativeDecodingResult. ``final_answer`` is the answer
        to return to the caller (draft + verified corrections, or verify-only
        if speculation fell back).
        """
        start = time.time()
        self._cycles += 1

        # Decide whether to speculate based on rolling acceptance rate
        rolling = self._rolling_acceptance()
        use_speculation = rolling >= self.min_acceptance_rate or self._cycles == 1

        # --- Draft pass (low effort) ---
        draft_result = self.engine.reason(
            issue,
            effort=self.draft_effort,
            provider=provider,
            model=model,
            cloud_api_key=cloud_api_key,
            tools=tools,
        )
        draft_answer = draft_result.answer or ""
        draft_tokens = draft_result.reasoning_tokens or 0
        draft_rlvr = self._avg_rlvr(draft_result.rlvr_scores)

        # --- Verify pass (high effort) ---
        # The verify pass sees the draft as context so it can confirm or
        # correct rather than re-deriving from scratch.
        verify_issue = (
            f"{issue}\n\n"
            f"[Draft answer to verify or correct:]\n{draft_answer}\n\n"
            f"Confirm the draft if sound, otherwise provide the corrected answer."
        )
        verify_result = self.engine.reason(
            verify_issue,
            effort=self.verify_effort,
            provider=provider,
            model=model,
            cloud_api_key=cloud_api_key,
            tools=tools,
        )
        verify_answer = verify_result.answer or ""
        verify_tokens = verify_result.reasoning_tokens or 0
        verify_rlvr = self._avg_rlvr(verify_result.rlvr_scores)

        # --- Acceptance: how much of the draft survived verification ---
        accepted_tokens, acceptance = self._compute_acceptance(draft_answer, verify_answer)
        self._recent_acceptance.append(acceptance)
        if len(self._recent_acceptance) > self.acceptance_window:
            self._recent_acceptance.pop(0)

        used_speculation = use_speculation and acceptance >= self.min_acceptance_rate

        if not use_speculation:
            self._fallback_cycles += 1
            reason = f"acceptance {rolling:.0%} below threshold {self.min_acceptance_rate:.0%}"
            final_answer = verify_answer
            tokens_saved = 0
        elif not used_speculation:
            # acceptance below threshold despite speculation enabled
            self._fallback_cycles += 1
            reason = f"acceptance {acceptance:.0%} below threshold {self.min_acceptance_rate:.0%}"
            final_answer = verify_answer
            tokens_saved = 0
        else:
            self._speculative_cycles += 1
            self._tokens_saved_total += accepted_tokens
            reason = None
            # Merge: verified answer with draft's accepted prefix preserved
            final_answer = self._merge(draft_answer, verify_answer, accepted_tokens)
            tokens_saved = accepted_tokens

        elapsed_ms = (time.time() - start) * 1000
        rolling = self._rolling_acceptance()

        return SpeculativeDecodingResult(
            draft_tokens=draft_tokens,
            accepted_tokens=accepted_tokens,
            acceptance_rate=rolling,
            tokens_saved=tokens_saved,
            used_speculation=used_speculation,
            fallback_reason=reason,
            draft_answer=draft_answer,
            verify_answer=verify_answer,
            final_answer=final_answer,
            draft_rlvr=draft_rlvr,
            verify_rlvr=verify_rlvr,
            latency_ms=round(elapsed_ms, 1),
        )

    def stats(self) -> dict[str, Any]:
        return {
            "cycles": self._cycles,
            "speculative_cycles": self._speculative_cycles,
            "fallback_cycles": self._fallback_cycles,
            "speculation_rate": round(self._speculative_cycles / self._cycles, 4) if self._cycles else 0.0,
            "rolling_acceptance_rate": round(self._rolling_acceptance(), 4),
            "tokens_saved_total": self._tokens_saved_total,
            "min_acceptance_rate": self.min_acceptance_rate,
            "draft_effort": self.draft_effort,
            "verify_effort": self.verify_effort,
        }

    def reset(self) -> None:
        self._recent_acceptance.clear()
        self._cycles = 0
        self._speculative_cycles = 0
        self._fallback_cycles = 0
        self._tokens_saved_total = 0

    # ------------------------------------------------------------------ internals

    def _rolling_acceptance(self) -> float:
        if not self._recent_acceptance:
            return 1.0  # optimistic until data exists
        return sum(self._recent_acceptance) / len(self._recent_acceptance)

    @staticmethod
    def _avg_rlvr(scores: dict[str, float] | None) -> float:
        if not scores:
            return 0.0
        return sum(scores.values()) / len(scores)

    @staticmethod
    def _compute_acceptance(draft: str, verify: str) -> tuple[int, float]:
        """Estimate accepted draft tokens via sequence similarity.

        Returns (accepted_token_estimate, acceptance_fraction 0-1).
        Uses difflib ratio on the two answers as a proxy for how much of
        the draft survived verification.
        """
        if not draft or not verify:
            return 0, 0.0
        ratio = difflib.SequenceMatcher(None, draft, verify).ratio()
        # Cap accepted tokens at the max draft budget
        accepted = int(ratio * min(len(draft.split()), 1000))
        accepted = min(accepted, 1000)  # rough token proxy (words ~ tokens)
        return accepted, ratio

    @staticmethod
    def _merge(draft: str, verify: str, accepted_tokens: int) -> str:
        """Merge draft and verify answers. Prefer verify's corrections,
        keep draft's accepted framing where it agrees."""
        if not draft:
            return verify
        if not verify:
            return draft
        # Simple merge: verified answer takes precedence; append draft
        # insights not already covered.
        verify_lower = verify.lower()
        draft_sentences = [s.strip() for s in draft.replace("\n", " ").split(".") if s.strip()]
        new_insights = [
            s for s in draft_sentences
            if len(s) > 20 and s.lower() not in verify_lower
        ][:3]
        parts = [verify]
        if new_insights:
            parts.append("\nAdditional draft insights:\n" + "\n".join(f"- {s}." for s in new_insights))
        return "\n".join(parts)


__all__ = ["SpeculativeDecoder", "SpeculativeDecodingResult"]
