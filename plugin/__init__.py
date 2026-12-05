"""Hermes context-engine plugin: decompose.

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
    hermes config set context.engine decompose
    hermes gateway restart
Then invoke the decompose_issue tool from a chat.
"""

from __future__ import annotations

import json
import logging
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
                max_tokens: int = 1500, timeout: int = 120) -> str:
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
                    max_subtasks: int = _MAX_SUBTASKS) -> list[dict[str, Any]]:
    messages = [
        {"role": "system", "content": DECOMPOSE_SYSTEM},
        {"role": "user", "content": f"Issue: {issue}\nMax sub-tasks: {max_subtasks}"},
    ]
    text = _call_model(base_url, model, messages, temperature=0.2)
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
    return _topological_sort(clean)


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


def solve_subtask(base_url: str, model: str, subtask: dict[str, Any],
                  dep_results: dict) -> dict[str, Any]:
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
    text = _call_model(base_url, model, messages, temperature=0.2)
    return _extract_json(text)


def synthesize(base_url: str, model: str, issue: str, solutions: dict) -> dict[str, Any]:
    combined = "\n".join(f"## {sid}\n{solutions[sid].get('solution', '')}" for sid in solutions)
    messages = [
        {"role": "system", "content": SYNTHESIZE_SYSTEM},
        {"role": "user", "content": f"Original issue: {issue}\n\nSub-task solutions:\n{combined}"},
    ]
    text = _call_model(base_url, model, messages, temperature=0.2)
    return _extract_json(text)


def resolve_issue(base_url: str, model: str, issue: str, max_depth: int = _MAX_DEPTH,
                  threshold: float = _CONFIDENCE_THRESHOLD,
                  max_subtasks: int = _MAX_SUBTASKS, depth: int = 0) -> dict[str, Any]:
    """Decompose -> solve each sub-task -> synthesize; re-decompose gaps up to max_depth."""
    if depth > max_depth:
        return {
            "final_answer": "", "resolved": False, "confidence": 0.0,
            "subtasks": [], "solutions": {},
            "gaps": ["max recursion depth reached"], "depth": depth,
        }
    subtasks = decompose_issue(base_url, model, issue, max_subtasks)
    if not subtasks:
        return {
            "final_answer": "", "resolved": False, "confidence": 0.0,
            "subtasks": [], "solutions": {},
            "gaps": ["issue could not be decomposed"], "depth": depth,
        }
    solutions: dict[str, Any] = {}
    for st in subtasks:
        solutions[st["id"]] = solve_subtask(base_url, model, st, solutions)
    synthesis = synthesize(base_url, model, issue, solutions)
    resolved = bool(synthesis.get("resolved")) and float(synthesis.get("confidence") or 0) >= threshold
    gaps = list(synthesis.get("gaps") or [])
    if resolved:
        return {
            "final_answer": synthesis.get("final_answer", ""), "resolved": True,
            "confidence": float(synthesis.get("confidence") or 0),
            "subtasks": subtasks, "solutions": solutions, "gaps": [], "depth": depth,
        }
    if depth < max_depth and gaps:
        gap_issue = (
            "Original issue: " + issue +
            "\nUnresolved gaps that still need answers: " + "; ".join(gaps)
        )
        return resolve_issue(base_url, model, gap_issue, max_depth, threshold,
                             max_subtasks, depth + 1)
    return {
        "final_answer": synthesis.get("final_answer", ""), "resolved": False,
        "confidence": float(synthesis.get("confidence") or 0),
        "subtasks": subtasks, "solutions": solutions, "gaps": gaps, "depth": depth,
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
                },
                "required": ["issue"],
            },
        }]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs) -> str:
        if tool_name != "decompose_issue":
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
        issue = (args or {}).get("issue")
        if not issue or not str(issue).strip():
            return json.dumps({"error": "decompose_issue requires a non-empty 'issue'"})
        model = str((args or {}).get("model") or _DEFAULT_MODEL)
        base_url = str((args or {}).get("base_url") or _DEFAULT_BASE_URL)
        try:
            max_depth = int((args or {}).get("max_depth") or _MAX_DEPTH)
        except (TypeError, ValueError):
            max_depth = _MAX_DEPTH
        try:
            threshold = float((args or {}).get("confidence_threshold") or _CONFIDENCE_THRESHOLD)
        except (TypeError, ValueError):
            threshold = _CONFIDENCE_THRESHOLD
        try:
            result = resolve_issue(base_url, model, issue, max_depth, threshold)
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:  # fail closed — structured error, never a fabricated answer
            logger.exception("decompose_issue failed")
            return json.dumps({"error": str(exc), "resolved": False}, ensure_ascii=False)
