# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Disk-backed result cache and token estimation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any

logger = logging.getLogger("superbrain")


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text.

    Zero-dependency approximation — good enough for budgeting without
    pulling in a tokenizer library.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


class ResultCache:
    """Disk-backed JSON cache keyed on a sha256 of the cache key string.

    Fail-closed: any read/write error is silently ignored so a missing or
    corrupt cache never breaks a run.
    """

    def __init__(self, cache_dir=None, ttl_seconds=60):
        self.cache_dir = cache_dir
        self.ttl_seconds = ttl_seconds
        if not cache_dir:
            return
        if self.enabled:
            try:
                os.makedirs(cache_dir, exist_ok=True)
            except OSError:
                self.enabled = False

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> str:
        return os.path.join(self.cache_dir, f"{self._hash(key)}.json")  # type: ignore[arg-type]

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        try:
            with open(self._path(key), encoding="utf-8") as fh:
                data = json.load(fh)
            return data.get("value")
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        try:
            with open(self._path(key), "w", encoding="utf-8") as fh:
                json.dump({"key": key, "value": value, "ts": time.time()}, fh)
        except OSError:
            pass
