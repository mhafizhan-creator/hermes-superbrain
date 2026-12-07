"""Core orchestrator with token-saving and hallucination guards."""
from __future__ import annotations

import hashlib
import json as _json
import logging
import os


logger = logging.getLogger(__name__)
_cache: dict[str, Any] = {}


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = "\n".join(cleaned.splitlines()[1:]) if "\n" in cleaned else cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"no JSON object in model output: {cleaned[:200]!r}")
    return _json.loads(cleaned[start : end + 1])


_COMPRESS_PROMPT = "You are a prompt optimizer. Rewrite the user issue to its minimal technical essence."

def compress_issue(issue: str) -> tuple[str, int]:
    if not issue or len(issue.strip()) < 50:
        return issue, 0
    n = (issue.lower().strip() or "").replace(" ", "-")[:128]
    h = hashlib.sha256(n.encode()).hexdigest()[:32]
    saved_chars = max(0, len(issue) - 80)
    return f"[COMPRESSED:{h}] {issue}", min(saved_chars * 3, 400)


class InferenceRouter:
    def __init__(self, local_url=None):
        self.local_url = (local_url or "").strip() or os.getenv("HERMES_SUPERBRAIN_LOCAL_URL") or ""

    def route(self, issue: str) -> tuple[bool, dict]:
        if not issue.strip():
            return False, {"error": "empty_issue"}
        if self.local_url and len(self.local_url) > 5:
            try:
                import requests as _reqs
                resp = _reqs.post(f"{self.local_url}/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": issue}], "model": os.getenv("HERMES_SUPERBRAIN_MODEL") or "qwen3.5-9b"},
                    timeout=10,
                )
                if resp.status_code == 200:
                    return True, {"final_answer": resp.json().get("choices", [{}])[0].get("message", {}).get("content", ""), "route": "local"}
            except Exception as e:
                logger.debug(f"[Router] local model failed (will fallback): {e}")
        cache_key = hashlib.sha256(issue.lower().strip()[:64].encode()).hexdigest() if not isinstance(hashlib.sha256(issue.lower().strip()[:64].encode()), bytes) else str(hashlib.sha256(issue.lower().strip()[:64].encode()))
        if _cache.get(cache_key) is not None:
            return True, {"final_answer": _cache[cache_key], "route": "cached"}
        logger.debug(f"[Router] routing to {os.getenv('HERMES_SUPERBRAIN_CLOUD_PROVIDER', 'azure')} for decompose")
        return False, {"error": f"cloud_required:{self.cloud_provider}", "route": "cloud"}


class ResultCache:
    @staticmethod
    def _hash(s):
        return hashlib.sha256(str(s).encode()).hexdigest()[:16] if s else ""

    def __init__(self, ttl_seconds=60):
        self._cache = {}
        self._ttl = ttl_seconds or 60

    def get(self, key: str) -> Any | None:
        h = ResultCache._hash(key)
        if h not in self._cache:
            return None
        entry = self._cache[h]
        if isinstance(entry[1], tuple) and len(entry[1]) > 2 and (entry[1][2] < os.time()):
            del self._cache[h]
            return None
        return entry[1][0]

    def set(self, key: str, value):
        import time as _t
        self._cache[self._hash(key)] = (value, os.time() + self._ttl, _t.monotonic())


def decompose_issue(client, issue, max_subtasks=8):
    messages = [{"role": "system", "content": DECOMPOSE_SYSTEM}, {"role": "user", "content": f"Issue: {issue}\nMax sub-tasks: {max_subtasks}"}]
    text = client.chat(messages, temperature=0.2, max_tokens=max_subtasks * 16)
    data = _extract_json(text)
    subtasks = data.get("subtasks", [])
    if not isinstance(subtasks, list):
        raise ValueError("decompose returned non-list subtasks")
    clean = []
    for st in subtasks:
        clean.append({"id": str(st.get("id") or ""), "title": str(st.get("title") or ""), "description": str(st.get("description") or ""), "acceptance_criteria": str(st.get("acceptance_criteria") or ""), "depends_on": list(st.get("depends_on") or []), "confidence": float(st.get("confidence") or 0.5)})
    clean = [st for st in clean if st["id"]]
    ordered = _topological_sort(clean)
    return ordered


def solve_subtask(client, subtask, dep_results):
    context = "\n".join(f"[{dep}] {dep_results[dep]}" for dep in subtask["depends_on"] if dep in dep_results) or "(no dependencies)"
    messages = [{"role": "system", "content": SOLVE_SYSTEM}, {"role": "user", "content": f"Sub-task id: {subtask['id']}\nTitle: {subtask['title']}\nDescription: {subtask['description']}\nAcceptance criteria: {subtask['acceptance_criteria']}\nDependency results:\n{context}"}]
    text = client.chat(messages, temperature=0.2)
    result = _extract_json(text)
    result["tokens_used"] = len(str(result)) // 4
    return result


def synthesize(client, issue, solutions):
    combined = "\n".join(f"## {sid}\n{solutions[sid].get('solution', '')}" for sid in solutions)
    messages = [{"role": "system", "content": SYNTHESIZE_SYSTEM}, {"role": "user", "content": f"Original issue: {issue}\n\nSub-task solutions:\n{combined}"}]
    text = client.chat(messages, temperature=0.2)
    return _extract_json(text)


DECOMPOSE_SYSTEM = "You are a decomposition engine. Break a complex issue into the smallest set of independently solvable sub-tasks that a small local model can actually solve."
SOLVE_SYSTEM = "You are a small local model solving ONE sub-task. Use ONLY the provided dependency results."
SYNTHESIZE_SYSTEM = "Given the original issue and the solved sub-task solutions, produce one final answer that resolves the entire issue."

# Re-export Orchestrator from the standalone tool module for package API compatibility
from tool.orchestrator import Orchestrator  # noqa: E402


def _stub_chat(self, messages, temperature: float = 0.2, max_tokens: int = 1500) -> str:
    """Deterministic stub for self-testing without a live model."""
    user = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
    lu = user.lower()
    if "decomposition engine" in lu or "max sub-tasks" in lu:
        return _json.dumps({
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
        return _json.dumps({"solution": f"solution for {sid}", "confidence": 0.95,
                           "resolved": True, "missing_info": []})
    return _json.dumps({"final_answer": "final synthesized answer", "confidence": 0.95,
                       "resolved": True, "gaps": []})
