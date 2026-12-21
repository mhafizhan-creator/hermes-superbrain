"""Mock server for orchestrator tests.

Provides a minimal HTTP server that mimics LM Studio's chat/completions endpoint,
and a SCENARIO dict for controlling test behavior.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any


SCENARIO: dict[str, Any] = {
    "mode": "resolved",
    "first_synthesize_unresolved": False,
    "decompose_payload": None,
    "solve_payload": None,
    "synthesize_payload": None,
}


def _completion_response(content: str) -> dict:
    """Wrap content in OpenAI-compatible chat/completions response format."""
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ]
    }


def _all_content(messages: list[dict]) -> str:
    """Join all message contents into one lowercase string for keyword matching."""
    parts: list[str] = []
    for m in messages:
        c = (m or {}).get("content", "")
        if c:
            parts.append(c.lower())
    return " ".join(parts)


def _synthesize_payload() -> dict:
    """Build the synthesize response, honoring scenario modes."""
    mode = SCENARIO.get("mode", "resolved")
    if mode == "max_depth":
        return {
            "final_answer": "incomplete answer",
            "confidence": 0.5,
            "resolved": False,
            "gaps": ["still unresolved"],
        }
    if mode == "unresolved_then_resolved" and SCENARIO.get("first_synthesize_unresolved"):
        SCENARIO["first_synthesize_unresolved"] = False
        return {
            "final_answer": "partial answer",
            "confidence": 0.95,
            "resolved": False,
            "gaps": ["gap 1"],
        }
    payload = SCENARIO.get("synthesize_payload") or {
        "final_answer": "final synthesized answer",
        "confidence": 0.95,
        "resolved": True,
        "gaps": [],
    }
    return dict(payload)


class _Handler(BaseHTTPRequestHandler):
    """Handle POST /v1/chat/completions with canned responses."""

    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json({"error": "not found"}, 404)
            return

        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({"error": "invalid JSON"}, 400)
            return

        messages = data.get("messages", [{}])
        all_text = _all_content(messages)

        if "decompose" in all_text or "decomposition" in all_text:
            payload = SCENARIO.get("decompose_payload") or {
                "overall_plan": "split into two solvable parts",
                "subtasks": [
                    {"id": "a", "title": "Part A", "description": "solve first half",
                     "acceptance_criteria": "A is answered", "depends_on": [], "confidence": 0.9},
                    {"id": "b", "title": "Part B", "description": "solve second half using A",
                     "acceptance_criteria": "B is answered", "depends_on": ["a"], "confidence": 0.9},
                ],
            }
            self._send_json(_completion_response(json.dumps(payload)))
        elif "synthesize" in all_text or "final_answer" in all_text:
            self._send_json(_completion_response(json.dumps(_synthesize_payload())))
        else:
            # Solve sub-task: extract subtask id from "Sub-task id: X"
            m = re.search(r"sub-task id:\s*([a-z0-9_-]+)", all_text)
            subtask_id = m.group(1) if m else "task"
            payload = SCENARIO.get("solve_payload") or {
                "solution": f"solution for {subtask_id}",
                "confidence": 0.95,
                "resolved": True,
                "missing_info": [],
            }
            self._send_json(_completion_response(json.dumps(payload)))

    def log_message(self, format: str, *args) -> None:
        pass


class MockServer:
    """A minimal HTTP server that mimics LM Studio's chat/completions endpoint."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self._server = HTTPServer((host, port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}"

    def __enter__(self) -> "MockServer":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._server.shutdown()
        self._server.server_close()
