"""Core orchestrator: decompose → solve → synthesize → verify.

Zero dependencies (stdlib only). Works against any OpenAI-compatible local
server (LM Studio default http://127.0.0.1:1234/v1/chat/completions).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from .cache import ResultCache, estimate_tokens
from .llm import LLMClient, LLMError

logger = logging.getLogger("hermes-superbrain")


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
        {"role": "user", "content": f"Issue: {issue}\nMax sub-tasks: {max_subtasks}"},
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

    def visit(node: str) -> None:
        if node in seen or node not in by_id:
            return
        seen.add(node)
        for dep in by_id[node]["depends_on"]:
            visit(dep)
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
                 max_tokens_per_subtask: int | None = None):
        self.client = LLMClient(base_url, model, timeout, retries, backoff)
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
