# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""LLM client: stdlib-only OpenAI-compatible chat with retries and backoff."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any

logger = logging.getLogger("superbrain")


class LLMError(RuntimeError):
    """Raised when the local model cannot be reached or returns unusable output."""


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout: int = 120,
                 retries: int = 3, backoff: float = 1.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff

    def chat(self, messages, temperature: float = 0.2, max_tokens: int | None = None) -> str:
        last_exc: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                return self._chat_once(messages, temperature, max_tokens)
            except LLMError as exc:
                last_exc = exc
                if attempt < self.retries:
                    delay = self.backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "model call failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt, self.retries, delay, exc,
                    )
                    time.sleep(delay)
                else:
                    logger.error("model call failed after %d attempts: %s", self.retries, exc)
        raise last_exc or LLMError("model call failed with no attempts")

    def _chat_once(self, messages, temperature: float = 0.2,
                   max_tokens: int | None = None) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.URLError as exc:
            raise LLMError(f"cannot reach model at {self.base_url}: {exc}") from exc
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(f"model returned non-JSON: {raw[:200]!r}") from exc
        choices = payload.get("choices") or []
        if not choices:
            raise LLMError(f"model returned no choices: {raw[:300]!r}")
        content = (choices[0].get("message") or {}).get("content", "") or ""
        if not content:
            raise LLMError("model returned empty content")
        return content
