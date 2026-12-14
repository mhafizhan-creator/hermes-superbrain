# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Mock OpenAI-compatible server for integration tests.

Listens on a free localhost port, handles POST /v1/chat/completions, and returns
canned JSON based on the system prompt / user content so tests exercise the real
urllib-based LLMClient against a real HTTP socket without needing a live model.

Mutable module state ``SCENARIO`` lets tests switch responses between calls
(to exercise re-decomposition of unresolved gaps).
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any


SCENARIO: dict[str, Any] = {
    "mode": "resolved",      # "resolved" | "unresolved_then_resolved" | "max_depth"
    "decompose_payload": None,
    "solve_payload": None,
    "synthesize_payload": None,
}


def _find(messages, role: str) -> str:
    for m in messages or []:
        if m.get("role") == role:
            return m.get("content", "") or ""
    return ""


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            data = json.loads(raw)
        except Exception:
            self.send_response(400)
            self.end_headers()
            return
        messages = data.get("messages", [])
        system = _find(messages, "system")
        user = _find(messages, "user")
        lu = (system + " " + user).lower()

        mode = SCENARIO["mode"]

        if "decomposition engine" in lu or "max sub-tasks" in lu:
            if mode == "max_depth":
                # Return valid sub-tasks so the recursion loop runs; synthesize stays unresolved.
                payload = {
                    "overall_plan": "split into two parts",
                    "subtasks": [
                        {"id": "a", "title": "Part A", "description": "first half",
                         "acceptance_criteria": "A answered", "depends_on": [], "confidence": 0.9},
                        {"id": "b", "title": "Part B", "description": "second half",
                         "acceptance_criteria": "B answered", "depends_on": ["a"], "confidence": 0.9},
                    ],
                }
            else:
                payload = SCENARIO.get("decompose_payload") or {
                    "overall_plan": "split into two parts",
                    "subtasks": [
                        {"id": "a", "title": "Part A", "description": "first half",
                         "acceptance_criteria": "A answered", "depends_on": [], "confidence": 0.9},
                        {"id": "b", "title": "Part B", "description": "second half",
                         "acceptance_criteria": "B answered", "depends_on": ["a"], "confidence": 0.9},
                    ],
                }
        elif "solving one sub-task" in lu or "acceptance criteria" in lu:
            sid = "a" if "sub-task id: a" in lu else "b"
            payload = SCENARIO.get("solve_payload") or {
                "solution": f"solution for {sid}",
                "confidence": 0.95,
                "resolved": True,
                "missing_info": [],
            }
        elif "produce one final answer" in lu:
            if mode == "max_depth":
                # Always unresolved -> forces re-decomposition until max_depth.
                payload = {"final_answer": "partial", "confidence": 0.4, "resolved": False, "gaps": ["always missing"]}
            elif mode == "unresolved_then_resolved" and SCENARIO.get("first_synthesize_unresolved"):
                SCENARIO["first_synthesize_unresolved"] = False  # next synthesize resolves
                payload = {"final_answer": "partial", "confidence": 0.4, "resolved": False, "gaps": ["missing piece c"]}
            else:
                payload = SCENARIO.get("synthesize_payload") or {
                    "final_answer": "final synthesized answer",
                    "confidence": 0.95,
                    "resolved": True,
                    "gaps": [],
                }
        else:
            payload = {"final_answer": "default", "confidence": 0.5, "resolved": True, "gaps": []}

        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # silence
        pass


class MockServer:
    """Context manager: start on a free port, yield base_url, stop on exit."""

    def __init__(self) -> None:
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> "MockServer":
        srv = HTTPServer(("127.0.0.1", 0), _Handler)
        self._server = srv
        port = srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=srv.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        if self._thread:
            self._thread.join(timeout=5)
