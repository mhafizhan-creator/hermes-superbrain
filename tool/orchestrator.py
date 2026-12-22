# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""decompose_tool/orchestrator.py

Orchestrator that makes a SMALL local model behave like a much larger one by
decomposing complex issues into small-model-solvable sub-tasks, solving each one,
and synthesizing a complete answer that resolves the whole issue.

Works against any OpenAI-compatible local server (LM Studio default:
http://127.0.0.1:1234/v1/chat/completions). Zero dependencies (stdlib only).

The "intelligence" is not parameter count; it is:
  1. Decomposition  - split a complex issue into independently solvable pieces
  2. Dependency-aware solving - solve pieces in order, feeding prior results forward
  3. Synthesis + verification - merge solutions into one answer; if unresolved,
     re-decompose the gaps and repeat (bounded recursion).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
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


class LLMError(RuntimeError):
    """Raised when the local model cannot be reached or returns unusable output."""


class ResultCache:
    """Disk-backed JSON cache keyed on a sha256 of the cache key string.

    Fail-closed: any read/write error is silently ignored so a missing or
    corrupt cache never breaks a run.
    """

    def __init__(self, cache_dir: str | None = None):
        self.cache_dir = cache_dir
        self.enabled = bool(cache_dir)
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


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout: int = 120,
                 retries: int = 3, backoff: float = 1.0,
                 provider: str | None = None, cloud_api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.provider = provider or "cloud"
        self.cloud_api_key = cloud_api_key or os.getenv("CLOUD_API_KEY", "")

    def chat(self, messages, temperature: float = 0.2, max_tokens: int = 1500) -> str:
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
                   max_tokens: int = 1500) -> str:
        # Rate limit cloud calls (respect NVIDIA 40 RPM etc.)
        from superbrain.ratelimit import cloud_rate_limiter, RateLimitedError
        if not cloud_rate_limiter.wait_for_token(self.provider, tokens=1, timeout=30.0):
            raise LLMError(f"rate limit exhausted for {self.provider}; falling back")
        headers = {"Content-Type": "application/json"}
        if self.cloud_api_key:
            headers["Authorization"] = f"Bearer {self.cloud_api_key}"
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers=headers,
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


def _extract_json(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of model output (tolerates markdown fences)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = "\n".join(cleaned.splitlines()[1:]) if "\n" in cleaned else cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise LLMError(f"no JSON object in model output: {cleaned[:200]!r}")
    return json.loads(cleaned[start : end + 1])


DECOMPOSE_SYSTEM = (
    "You are a decomposition engine. Break a complex issue into the smallest set of "
    "independently solvable sub-tasks that a small local model can actually solve. "
    "Return ONLY a JSON object with keys: subtasks (list), overall_plan (string). "
    "Each subtask: {id, title, description, acceptance_criteria, depends_on (list of ids), confidence}. "
    "Every subtask must have a concrete acceptance_criteria. Order so dependencies come first. "
    "If the issue cannot be resolved by solving sub-tasks, return {\"subtasks\": [], \"overall_plan\": \"unresolvable\"}."
)

SOLVE_SYSTEM = (
    "You are a small local model solving ONE sub-task. Use ONLY the provided dependency results. "
    "Return ONLY JSON: {solution, confidence (0-1), resolved (bool), missing_info}. "
    "If the given information is insufficient, set resolved:false and list missing_info."
)

SYNTHESIZE_SYSTEM = (
    "Given the original issue and the solved sub-task solutions, produce one final answer that "
    "resolves the entire issue. Return ONLY JSON: {final_answer, confidence (0-1), resolved (bool), gaps}. "
    "If any part of the issue remains unresolved, set resolved:false and list the gaps."
)


def decompose_issue(client: LLMClient, issue: str, max_subtasks: int = 8,
                    cache: ResultCache | None = None,
                    max_tokens_per_subtask: int | None = None) -> list[dict[str, Any]]:
    cache_key = f"decompose:{client.model}:{issue}:{max_subtasks}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("cache hit: decompose %s", cache_key[:16])
            return cached
    messages = [
        {"role": "system", "content": DECOMPOSE_SYSTEM},
        {"role": "user", "content": f"Issue: {issue}\\nMax sub-tasks: {max_subtasks}"},
    ]
    text = client.chat(messages, temperature=0.2, max_tokens=max_tokens_per_subtask)
    data = _extract_json(text)
    subtasks = data.get("subtasks", [])
    if not isinstance(subtasks, list):
        raise LLMError("decompose returned non-list subtasks")
    clean = []
    for st in subtasks:
        clean.append({
            "id": str(st.get("id") or ""),
            "title": str(st.get("title") or ""),
            "description": str(st.get("description") or ""),
            "acceptance_criteria": str(st.get("acceptance_criteria") or ""),
            "depends_on": list(st.get("depends_on") or []),
            "confidence": float(st.get("confidence") or 0.5),
        })
    clean = [st for st in clean if st["id"]]
    ordered = _topological_sort(clean)
    if cache is not None:
        cache.set(cache_key, ordered)
    return ordered


def _topological_sort(subtasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {st["id"]: st for st in subtasks}
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    visiting: set[str] = set()  # cycle detection

    def visit(node: str) -> None:
        if node in seen or node not in by_id:
            return
        if node in visiting:
            return  # circular dependency — break the cycle
        visiting.add(node)
        for dep in by_id[node]["depends_on"]:
            visit(dep)
        visiting.discard(node)
        seen.add(node)
        ordered.append(by_id[node])

    for st in subtasks:
        visit(st["id"])
    return ordered


def solve_subtask(client: LLMClient, subtask: dict[str, Any], dep_results: dict,
                  cache: ResultCache | None = None,
                  max_tokens_per_subtask: int | None = None) -> dict[str, Any]:
    context = "\n".join(
        f"[{dep}] {dep_results[dep]}" for dep in subtask["depends_on"] if dep in dep_results
    ) or "(no dependencies)"
    messages = [
        {"role": "system", "content": SOLVE_SYSTEM},
        {"role": "user", "content": (
            f"Sub-task id: {subtask['id']}\n"
            f"Title: {subtask['title']}\n"
            f"Description: {subtask['description']}\n"
            f"Acceptance criteria: {subtask['acceptance_criteria']}\n"
            f"Dependency results:\n{context}"
        )},
    ]
    dep_hash = ResultCache._hash("|".join(
        f"{dep}:{dep_results.get(dep, '')}" for dep in sorted(subtask["depends_on"])
    ))
    cache_key = f"solve:{client.model}:{subtask['id']}:{subtask['description']}:{dep_hash}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("cache hit: solve %s", cache_key[:16])
            return cached
    text = client.chat(messages, temperature=0.2, max_tokens=max_tokens_per_subtask)
    result = _extract_json(text)
    result["tokens_used"] = estimate_tokens(json.dumps(result))
    if cache is not None:
        cache.set(cache_key, result)
    return result


def synthesize(client: LLMClient, issue: str, solutions: dict,
               cache: ResultCache | None = None,
               max_tokens_per_subtask: int | None = None) -> dict[str, Any]:
    combined = "\n".join(f"## {sid}\n{solutions[sid].get('solution', '')}" for sid in solutions)
    messages = [
        {"role": "system", "content": SYNTHESIZE_SYSTEM},
        {"role": "user", "content": f"Original issue: {issue}\n\nSub-task solutions:\n{combined}"},
    ]
    cache_key = f"synthesize:{client.model}:{issue}:{ResultCache._hash(json.dumps(solutions, sort_keys=True))}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("cache hit: synthesize %s", cache_key[:16])
            return cached
    text = client.chat(messages, temperature=0.2, max_tokens=max_tokens_per_subtask)
    result = _extract_json(text)
    result["tokens_used"] = estimate_tokens(json.dumps(result))
    if cache is not None:
        cache.set(cache_key, result)
    return result


class Orchestrator:
    def __init__(self, base_url: str = "http://127.0.0.1:1234", model: str = "local-model",
                 timeout: int = 120, max_depth: int = 3,
                 confidence_threshold: float = 0.7, max_subtasks: int = 8,
                 retries: int = 3, backoff: float = 1.0, cache_dir: str | None = None,
                 max_tokens_per_subtask: int | None = None,
                 cloud_api_key: str | None = None):
        self.client = LLMClient(base_url, model, timeout, retries, backoff,
                                provider=None, cloud_api_key=cloud_api_key)
        self.cloud_api_key = cloud_api_key or os.getenv("CLOUD_API_KEY", "")
        self.cache = ResultCache(cache_dir)
        self.max_depth = max_depth
        self.confidence_threshold = confidence_threshold
        self.max_subtasks = max_subtasks
        self.max_tokens_per_subtask = max_tokens_per_subtask

    def resolve(self, issue: str, depth: int = 0) -> dict[str, Any]:
        """Return {final_answer, resolved, confidence, subtasks, solutions, gaps, depth}."""
        if depth > self.max_depth:
            return {
                "final_answer": "", "resolved": False, "confidence": 0.0,
                "subtasks": [], "solutions": {},
                "gaps": ["max recursion depth reached"], "depth": depth,
                "tokens_used": 0,
            }
        subtasks = decompose_issue(self.client, issue, self.max_subtasks, cache=self.cache,
                                   max_tokens_per_subtask=self.max_tokens_per_subtask)
        if not subtasks:
            return {
                "final_answer": "", "resolved": False, "confidence": 0.0,
                "subtasks": [], "solutions": {},
                "gaps": ["issue could not be decomposed"], "depth": depth,
                "tokens_used": 0,
            }
        solutions: dict[str, Any] = {}
        for st in subtasks:
            solutions[st["id"]] = solve_subtask(self.client, st, solutions, cache=self.cache,
                                                max_tokens_per_subtask=self.max_tokens_per_subtask)
        synthesis = synthesize(self.client, issue, solutions, cache=self.cache,
                               max_tokens_per_subtask=self.max_tokens_per_subtask)
        resolved = bool(synthesis.get("resolved")) and float(synthesis.get("confidence") or 0) >= self.confidence_threshold
        gaps = list(synthesis.get("gaps") or [])
        tokens_used = sum(s.get("tokens_used", 0) for s in solutions.values()) + synthesis.get("tokens_used", 0)
        if resolved:
            return {
                "final_answer": synthesis.get("final_answer", ""), "resolved": True,
                "confidence": float(synthesis.get("confidence") or 0),
                "subtasks": subtasks, "solutions": solutions, "gaps": [], "depth": depth,
                "tokens_used": tokens_used,
            }
        if depth < self.max_depth and gaps:
            gap_issue = (
                "Original issue: " + issue +
                "\nUnresolved gaps that still need answers: " + "; ".join(gaps)
            )
            return self.resolve(gap_issue, depth + 1)
        return {
            "final_answer": synthesis.get("final_answer", ""), "resolved": False,
            "confidence": float(synthesis.get("confidence") or 0),
            "subtasks": subtasks, "solutions": solutions, "gaps": gaps, "depth": depth,
            "tokens_used": tokens_used,
        }


# ---------------------------------------------------------------------------
# Self-test with a deterministic stub (no live model required).
# ---------------------------------------------------------------------------

def _stub_chat(self, messages, temperature: float = 0.2, max_tokens: int = 1500) -> str:
    user = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
    lu = user.lower()
    if "decomposition engine" in lu or "max sub-tasks" in lu:
        return json.dumps({
            "overall_plan": "split into two solvable parts",
            "subtasks": [
                {"id": "a", "title": "Part A", "description": "solve first half",
                 "acceptance_criteria": "A is answered", "depends_on": [], "confidence": 0.9},
                {"id": "b", "title": "Part B", "description": "solve second half using A",
                 "acceptance_criteria": "B is answered", "depends_on": ["a"], "confidence": 0.9},
            ],
        })
    if "Acceptance criteria" in user:
        sid = "a" if "Sub-task id: a" in user else "b"
        return json.dumps({"solution": f"solution for {sid}", "confidence": 0.95,
                           "resolved": True, "missing_info": []})
    return json.dumps({"final_answer": "final synthesized answer", "confidence": 0.95,
                       "resolved": True, "gaps": []})


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Resolve a complex issue with a small local model via decomposition.")
    ap.add_argument("--issue", required=False, help="The complex issue to resolve (required unless --self-test).")
    ap.add_argument("--model", default="local-model", help="Model key served by the local server.")
    ap.add_argument("--base-url", default="http://127.0.0.1:1234",
                    help="Local OpenAI-compatible server base URL (LM Studio default 1234).")
    ap.add_argument("--max-depth", type=int, default=3,
                    help="Max re-decomposition rounds for unresolved gaps.")
    ap.add_argument("--threshold", type=float, default=0.7,
                    help="Minimum confidence to consider the issue resolved.")
    ap.add_argument("--retries", type=int, default=3,
                    help="Retry count for transient model failures (default 3).")
    ap.add_argument("--backoff", type=float, default=1.0,
                    help="Base backoff seconds between retries (default 1.0).")
    ap.add_argument("--cache-dir", default=None,
                    help="Disk cache directory for decompose/solve/synthesize results (default: no cache).")
    ap.add_argument("--max-tokens-per-subtask", type=int, default=None,
                    help="Max tokens per sub-task solution (default: no limit).")
    ap.add_argument("--self-test", action="store_true",
                    help="Run a stubbed end-to-end test (no model needed).")
    args = ap.parse_args()
    if not args.self_test and not args.issue:
        ap.error("--issue is required unless --self-test is given.")

    if args.self_test:
        orig = LLMClient.chat
        LLMClient.chat = _stub_chat
        try:
            orch = Orchestrator(max_depth=2, confidence_threshold=0.7)
            out = orch.resolve("Plan a small product launch end-to-end.")
            print(json.dumps(out, indent=2))
            assert out["resolved"] is True, "self-test: expected resolved"
            assert out["final_answer"], "self-test: expected a final answer"
            assert len(out["subtasks"]) == 2, "self-test: expected two sub-tasks"
            print("SELF_TEST_PASS")
        finally:
            LLMClient.chat = orig
        return

    orch = Orchestrator(base_url=args.base_url, model=args.model,
                        max_depth=args.max_depth,
                        confidence_threshold=args.threshold,
                        retries=args.retries, backoff=args.backoff,
                        cache_dir=args.cache_dir,
                        max_tokens_per_subtask=args.max_tokens_per_subtask)
    out = orch.resolve(args.issue)
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if out.get("resolved") else 1)


if __name__ == "__main__":
    main()
