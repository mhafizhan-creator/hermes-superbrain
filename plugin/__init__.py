# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""superbrain context-engine plugin: decompose.

Exposes the ``decompose_issue`` tool: breaks a complex issue into small-model-solvable
sub-tasks, solves each one against a local OpenAI-compatible server (LM Studio default
http://127.0.0.1:1234/v1/chat/completions), and synthesizes one answer that resolves
the whole issue.

The "smartness" is decomposition + dependency-aware solving + synthesis + bounded
re-decomposition of gaps, NOT parameter count.

This engine is a NO-OP context compressor (should_compress -> False; compress returns
messages unchanged). Its only job is to expose the decompose_issue tool. Do not run it
as the active context engine on long sessions unless compression is handled elsewhere.

Activate:
    superbrain config set context.engine decompose
    superbrain gateway restart
Then invoke the decompose_issue tool from a chat.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Any

from agent.context_engine import ContextEngine

logger = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "http://127.0.0.1:1234"
_DEFAULT_MODEL = "local-model"
_MAX_SUBTASKS = 8
_MAX_DEPTH = 3
_CONFIDENCE_THRESHOLD = 0.7
_DEFAULT_RETRIES = 3
_DEFAULT_BACKOFF = 1.0
_DEFAULT_CACHE_DIR = None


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


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text.

    Zero-dependency approximation — good enough for budgeting without
    pulling in a tokenizer library.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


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


def _call_model(base_url: str, model: str, messages, temperature: float = 0.2,
                max_tokens: int = 1500, timeout: int = 120,
                retries: int = _DEFAULT_RETRIES, backoff: float = _DEFAULT_BACKOFF) -> str:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return _call_model_once(base_url, model, messages, temperature,
                                    max_tokens, timeout)
        except RuntimeError as exc:
            last_exc = exc
            if attempt < retries:
                delay = backoff * (2 ** (attempt - 1))
                logger.warning(
                    "model call failed (attempt %d/%d), retrying in %.1fs: %s",
                    attempt, retries, delay, exc,
                )
                time.sleep(delay)
            else:
                logger.error("model call failed after %d attempts: %s", retries, exc)
    raise last_exc or RuntimeError("model call failed with no attempts")


def _call_model_once(base_url: str, model: str, messages,
                     temperature: float = 0.2, max_tokens: int = 1500,
                     timeout: int = 120) -> str:
    body = {
        "model": model, "messages": messages, "temperature": temperature,
        "max_tokens": max_tokens, "stream": False,
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"cannot reach model at {base_url}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"model returned non-JSON: {raw[:200]!r}") from exc
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"model returned no choices: {raw[:300]!r}")
    content = (choices[0].get("message") or {}).get("content", "") or ""
    if not content:
        raise RuntimeError("model returned empty content")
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
        raise RuntimeError(f"no JSON object in model output: {cleaned[:200]!r}")
    return json.loads(cleaned[start : end + 1])


def decompose_issue(base_url: str, model: str, issue: str,
                    max_subtasks: int = _MAX_SUBTASKS,
                    cache: ResultCache | None = None,
                    max_tokens_per_subtask: int | None = None) -> list[dict[str, Any]]:
    cache_key = f"decompose:{model}:{issue}:{max_subtasks}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("cache hit: decompose %s", cache_key[:16])
            return cached
    messages = [
        {"role": "system", "content": DECOMPOSE_SYSTEM},
        {"role": "user", "content": f"Issue: {issue}\\nMax sub-tasks: {max_subtasks}"},
    ]
    text = _call_model(base_url, model, messages, temperature=0.2,
                       max_tokens=max_tokens_per_subtask)
    data = _extract_json(text)
    subtasks = data.get("subtasks", [])
    if not isinstance(subtasks, list):
        raise RuntimeError("decompose returned non-list subtasks")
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


def solve_subtask(base_url: str, model: str, subtask: dict[str, Any],
                  dep_results: dict, cache: ResultCache | None = None,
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
    cache_key = f"solve:{model}:{subtask['id']}:{subtask['description']}:{dep_hash}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("cache hit: solve %s", cache_key[:16])
            return cached
    text = _call_model(base_url, model, messages, temperature=0.2,
                       max_tokens=max_tokens_per_subtask)
    result = _extract_json(text)
    result["tokens_used"] = estimate_tokens(json.dumps(result))
    if cache is not None:
        cache.set(cache_key, result)
    return result


def synthesize(base_url: str, model: str, issue: str, solutions: dict,
               cache: ResultCache | None = None,
               max_tokens_per_subtask: int | None = None) -> dict[str, Any]:
    combined = "\n".join(f"## {sid}\n{solutions[sid].get('solution', '')}" for sid in solutions)
    messages = [
        {"role": "system", "content": SYNTHESIZE_SYSTEM},
        {"role": "user", "content": f"Original issue: {issue}\n\nSub-task solutions:\n{combined}"},
    ]
    cache_key = f"synthesize:{model}:{issue}:{ResultCache._hash(json.dumps(solutions, sort_keys=True))}"
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            logger.debug("cache hit: synthesize %s", cache_key[:16])
            return cached
    text = _call_model(base_url, model, messages, temperature=0.2,
                       max_tokens=max_tokens_per_subtask)
    result = _extract_json(text)
    result["tokens_used"] = estimate_tokens(json.dumps(result))
    if cache is not None:
        cache.set(cache_key, result)
    return result


def resolve_issue(base_url: str, model: str, issue: str, max_depth: int = _MAX_DEPTH,
                  threshold: float = _CONFIDENCE_THRESHOLD,
                  max_subtasks: int = _MAX_SUBTASKS, depth: int = 0,
                  cache_dir: str | None = None,
                  max_tokens_per_subtask: int | None = None) -> dict[str, Any]:
    """Decompose -> solve each sub-task -> synthesize; re-decompose gaps up to max_depth."""
    cache = ResultCache(cache_dir)
    if depth > max_depth:
        return {
            "final_answer": "", "resolved": False, "confidence": 0.0,
            "subtasks": [], "solutions": {},
            "gaps": ["max recursion depth reached"], "depth": depth,
            "tokens_used": 0,
        }
    subtasks = decompose_issue(base_url, model, issue, max_subtasks, cache=cache,
                               max_tokens_per_subtask=max_tokens_per_subtask)
    if not subtasks:
        return {
            "final_answer": "", "resolved": False, "confidence": 0.0,
            "subtasks": [], "solutions": {},
            "gaps": ["issue could not be decomposed"], "depth": depth,
            "tokens_used": 0,
        }
    solutions: dict[str, Any] = {}
    for st in subtasks:
        solutions[st["id"]] = solve_subtask(base_url, model, st, solutions, cache=cache,
                                            max_tokens_per_subtask=max_tokens_per_subtask)
    synthesis = synthesize(base_url, model, issue, solutions, cache=cache,
                           max_tokens_per_subtask=max_tokens_per_subtask)
    resolved = bool(synthesis.get("resolved")) and float(synthesis.get("confidence") or 0) >= threshold
    gaps = list(synthesis.get("gaps") or [])
    tokens_used = sum(s.get("tokens_used", 0) for s in solutions.values()) + synthesis.get("tokens_used", 0)
    if resolved:
        return {
            "final_answer": synthesis.get("final_answer", ""), "resolved": True,
            "confidence": float(synthesis.get("confidence") or 0),
            "subtasks": subtasks, "solutions": solutions, "gaps": [], "depth": depth,
            "tokens_used": tokens_used,
        }
    if depth < max_depth and gaps:
        gap_issue = (
            "Original issue: " + issue +
            "\nUnresolved gaps that still need answers: " + "; ".join(gaps)
        )
        return resolve_issue(base_url, model, gap_issue, max_depth, threshold,
                             max_subtasks, depth + 1, cache_dir=cache_dir,
                             max_tokens_per_subtask=max_tokens_per_subtask)
    return {
        "final_answer": synthesis.get("final_answer", ""), "resolved": False,
        "confidence": float(synthesis.get("confidence") or 0),
        "subtasks": subtasks, "solutions": solutions, "gaps": gaps, "depth": depth,
        "tokens_used": tokens_used,
    }


class DecomposeEngine(ContextEngine):
    """Context engine that exposes the decompose_issue tool; no-op compressor."""

    name = "decompose"
    last_prompt_tokens = 0
    last_completion_tokens = 0
    last_total_tokens = 0
    threshold_tokens = 0
    context_length = 0
    compression_count = 0

    def update_from_response(self, usage: dict) -> None:
        self.last_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        self.last_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        self.last_total_tokens = int(usage.get("total_tokens", 0) or 0)

    def should_compress(self, prompt_tokens: int = None) -> bool:
        return False  # no-op compressor by design

    def compress(self, messages, current_tokens=None, focus_topic=None):
        return list(messages or [])

    def system_prompt_block(self) -> str:
        return (
            "Tools: decompose_issue — breaks a complex issue into small-model-solvable sub-tasks, "
            "solves each one, and synthesizes one answer that resolves the whole issue. "
            "Requires a local OpenAI-compatible server (LM Studio default http://127.0.0.1:1234)."
        )

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [{
            "name": "decompose_issue",
            "description": "Resolve a complex issue by decomposing it into small-model-solvable sub-tasks, solving each, and synthesizing a full answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "issue": {"type": "string", "description": "The complex issue to resolve."},
                    "model": {"type": "string", "description": "Model key served by the local server (default: local-model)."},
                    "base_url": {"type": "string", "description": "Local OpenAI-compatible server base URL (default http://127.0.0.1:1234)."},
                    "max_depth": {"type": "integer", "description": "Max re-decomposition rounds for unresolved gaps (default 3)."},
                    "confidence_threshold": {"type": "number", "description": "Minimum confidence to consider the issue resolved (default 0.7)."},
                    "cache_dir": {"type": "string", "description": "Disk cache directory for decompose/solve/synthesize results (default: no cache)."},
                    "max_tokens_per_subtask": {"type": "integer", "description": "Max tokens per sub-task solution (default: no limit)."},
                },
                "required": ["issue"],
            },
        }]

    def get_config_schema(self) -> list[dict[str, Any]]:
        """Setup fields for ``superbrain memory setup`` — configure the local model server."""
        return [{
            "key": "model",
            "description": "Model key served by the local OpenAI-compatible server (LM Studio).",
            "type": "text",
            "default": "local-model",
        }, {
            "key": "base_url",
            "description": "Base URL of the local OpenAI-compatible server (LM Studio default http://127.0.0.1:1234).",
            "type": "text",
            "default": "http://127.0.0.1:1234",
        }, {
            "key": "cache_dir",
            "description": "Disk cache directory for decompose/solve/synthesize results (default: no cache).",
            "type": "text",
            "default": "",
        }, {
            "key": "max_depth",
            "description": "Max re-decomposition rounds for unresolved gaps.",
            "type": "integer",
            "default": 3,
            "minimum": 0,
        }, {
            "key": "confidence_threshold",
            "description": "Minimum confidence (0-1) to consider the issue resolved.",
            "type": "number",
            "default": 0.7,
            "minimum": 0,
            "maximum": 1,
        }, {
            "key": "max_tokens_per_subtask",
            "description": "Max tokens per sub-task solution (default: no limit).",
            "type": "integer",
            "default": 0,
            "minimum": 0,
        }]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        if tool_name != "decompose_issue":
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        issue = (args or {}).get("issue")
        if not issue or not str(issue).strip():
            return json.dumps({"error": "decompose_issue requires a non-empty 'issue'"})
        model = str((args or {}).get("model") or _DEFAULT_MODEL)
        base_url = str((args or {}).get("base_url") or _DEFAULT_BASE_URL)
        max_depth_val = (args or {}).get("max_depth")
        try:
            max_depth = int(max_depth_val) if max_depth_val is not None else _MAX_DEPTH
        except (TypeError, ValueError):
            max_depth = _MAX_DEPTH
        try:
            threshold = float((args or {}).get("confidence_threshold") or _CONFIDENCE_THRESHOLD)
        except (TypeError, ValueError):
            threshold = _CONFIDENCE_THRESHOLD
        cache_dir = (args or {}).get("cache_dir") or None
        try:
            max_tokens_per_subtask = int((args or {}).get("max_tokens_per_subtask") or 0) or None
        except (TypeError, ValueError):
            max_tokens_per_subtask = None
        try:
            result = resolve_issue(base_url, model, issue, max_depth, threshold,
                                   _MAX_SUBTASKS, 0, cache_dir=cache_dir,
                                   max_tokens_per_subtask=max_tokens_per_subtask)
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:  # fail closed — structured error, never a fabricated answer
            logger.exception("decompose_issue failed")
            return json.dumps({"error": str(exc), "resolved": False}, ensure_ascii=False)
