# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Cross-gate KV cache manager for FreeReasoningBrain (P2.1).

Shares key/value cache entries across the 5 reasoning gates (scope → evidence
→ attack → verify → report) so each gate reuses the previous gate's encoded
context instead of re-deriving the shared prefix. This is the single-model
equivalent of speculative decoding's KV-cache reuse on an 8 GB GPU where a
second draft model cannot be staged.

Pure-Python metadata tracking — no torch/tensor dependency. The reasoning
engine plugs in real tensor storage later; this layer tracks gate boundaries,
prefix hashes, hit/miss stats, and the token budget.

Usage:
    from superbrain.kv_cache_manager import KVCacheManager
    cache = KVCacheManager()
    hit = cache.lookup("evidence", prefix_hash)
    if hit is None:
        # ... run gate, encode context ...
        cache.store("evidence", prefix_hash, token_count=4096)
    stats = cache.stats()  # hits, misses, hit_rate, tokens_saved
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("superbrain.kv_cache_manager")

# Default memory budget: 1M-token pool (matches NEON_TOKEN_POOL in reasoning.py)
DEFAULT_MAX_TOKENS = 1_048_576
DEFAULT_MAX_ENTRIES = 1000
DEFAULT_TTL_SECONDS = 3600


@dataclass
class KVCacheEntry:
    """One cached gate computation."""

    gate: str
    prefix_hash: str
    token_count: int
    cached_at: float
    ttl_seconds: int
    hit_count: int = 0

    @property
    def expired(self) -> bool:
        return time.time() > self.cached_at + self.ttl_seconds

    def touch(self) -> None:
        self.hit_count += 1


class KVCacheManager:
    """Cross-gate KV cache with prefix sharing, hit/miss stats, and a token
    budget. Gates share a namespace keyed by prefix hash; gate N can reuse
    gate N-1's cache when their input prefixes match."""

    def __init__(
        self,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self.max_tokens = max_tokens
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, KVCacheEntry] = {}
        self._token_total = 0
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------ public API

    def lookup(self, gate: str, prefix_hash: str) -> KVCacheEntry | None:
        """Look up a cached gate result by prefix hash. Returns None on miss."""
        key = self._entry_key(gate, prefix_hash)
        entry = self._store.get(key)
        if entry is None or entry.expired:
            if entry is not None and entry.expired:
                self._evict(key)
            self._misses += 1
            logger.debug("KV cache miss: gate=%s prefix=%s", gate, prefix_hash[:8])
            return None
        entry.touch()
        self._hits += 1
        logger.debug("KV cache hit: gate=%s prefix=%s tokens=%d", gate, prefix_hash[:8], entry.token_count)
        return entry

    def store(
        self,
        gate: str,
        prefix_hash: str,
        token_count: int,
        ttl_seconds: int | None = None,
    ) -> str:
        """Store a gate's KV cache entry. Returns the entry key."""
        key = self._entry_key(gate, prefix_hash)
        now = time.time()
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds

        # Evict to make room before inserting
        self._maybe_evict(token_count)

        entry = KVCacheEntry(
            gate=gate,
            prefix_hash=prefix_hash,
            token_count=token_count,
            cached_at=now,
            ttl_seconds=ttl,
        )
        self._store[key] = entry
        self._token_total += token_count
        return key

    def cross_gate_lookup(self, current_gate: str, prefix_hash: str) -> KVCacheEntry | None:
        """Look up any earlier gate's cache matching the same prefix hash.

        This is the cross-gate sharing point: gate N probes gate N-1's (and
        earlier) cached prefixes. A hit means the shared input prefix was
        already encoded and can be reused.
        """
        hits = [
            entry
            for entry in self._store.values()
            if entry.prefix_hash == prefix_hash and not entry.expired
        ]
        if not hits:
            self._misses += 1
            return None
        # Prefer the most recent non-expired entry from a different gate
        hits.sort(key=lambda e: e.cached_at, reverse=True)
        entry = hits[0]
        entry.touch()
        self._hits += 1
        return entry

    def invalidate_gate(self, gate: str) -> int:
        """Drop all cache entries for a gate. Returns count removed."""
        keys = [k for k, e in self._store.items() if e.gate == gate]
        for k in keys:
            self._evict(k)
        return len(keys)

    def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        hit_rate = self._hits / total if total else 0.0
        tokens_saved = sum(e.token_count for e in self._store.values() if e.hit_count > 0)
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "entries": len(self._store),
            "tokens_cached": self._token_total,
            "tokens_saved_estimate": tokens_saved,
            "max_tokens": self.max_tokens,
            "max_entries": self.max_entries,
        }

    def reset(self) -> None:
        self._store.clear()
        self._token_total = 0
        self._hits = 0
        self._misses = 0

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _entry_key(gate: str, prefix_hash: str) -> str:
        return f"{gate}:{prefix_hash}"

    def _evict(self, key: str) -> None:
        entry = self._store.pop(key, None)
        if entry is not None:
            self._token_total = max(0, self._token_total - entry.token_count)

    def _maybe_evict(self, needed_tokens: int) -> None:
        while (
            len(self._store) >= self.max_entries
            or self._token_total + needed_tokens > self.max_tokens
        ):
            if not self._store:
                break
            # Evict the least-recently-hit, oldest entry
            oldest_key = min(
                self._store,
                key=lambda k: (self._store[k].hit_count, self._store[k].cached_at),
            )
            self._evict(oldest_key)


__all__ = ["KVCacheEntry", "KVCacheManager"]
