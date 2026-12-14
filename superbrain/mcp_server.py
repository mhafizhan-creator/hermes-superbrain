# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""MCP server (stdio) exposing ``decompose_issue`` for any MCP client.

Zero dependencies (stdlib only). Speaks JSON-RPC 2.0 over stdin/stdout.

Methods:
  - initialize
  - tools/list
  - tools/call  (name: decompose_issue)

Usage:
  python -m superbrain.mcp_server

Configure in your MCP client (e.g. Cursor / Cline / VS Code):

{
  "mcpServers": {
    "superbrain": {
      "command": "python",
      "args": ["-m", "superbrain.mcp_server"],
      "cwd": "/path/to/superbrain"
    }
  }
}
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from .orchestrator import Orchestrator

logger = logging.getLogger("superbrain.mcp")


def _send(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _error(code: int, message: str, id: Any = None) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "error": {"code": code, "message": message}, "id": id}


def _result(id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "result": result, "id": id}


TOOLS = [
    {
        "name": "decompose_issue",
        "description": (
            "Resolve a complex issue by decomposing it into small-model-solvable "
            "sub-tasks, solving each one, and synthesizing one answer that "
            "resolves the whole issue."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "issue": {
                    "type": "string",
                    "description": "The complex issue to resolve.",
                },
                "model": {
                    "type": "string",
                    "description": "Model key served by the local server.",
                    "default": "local-model",
                },
                "base_url": {
                    "type": "string",
                    "description": "Local OpenAI-compatible server base URL.",
                    "default": "http://127.0.0.1:1234",
                },
                "max_depth": {
                    "type": "integer",
                    "description": "Max re-decomposition rounds for gaps.",
                    "default": 3,
                },
                "confidence_threshold": {
                    "type": "number",
                    "description": "Minimum confidence (0-1) to resolve.",
                    "default": 0.7,
                },
                "cache_dir": {
                    "type": "string",
                    "description": "Disk cache directory (default: no cache).",
                },
                "max_tokens_per_subtask": {
                    "type": "integer",
                    "description": "Max tokens per sub-task (default: no limit).",
                },
            },
            "required": ["issue"],
            "additionalProperties": False,
        },
    }
]


def handle_call(params: dict[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    arguments = params.get("arguments") or {}
    if name != "decompose_issue":
        raise ValueError(f"Unknown tool: {name}")

    issue = arguments.get("issue")
    if not issue or not str(issue).strip():
        raise ValueError("decompose_issue requires a non-empty 'issue'")

    orch = Orchestrator(
        base_url=str(arguments.get("base_url", "http://127.0.0.1:1234")),
        model=str(arguments.get("model", "local-model")),
        max_depth=int(arguments.get("max_depth", 3)),
        confidence_threshold=float(arguments.get("confidence_threshold", 0.7)),
        cache_dir=arguments.get("cache_dir") or None,
        max_tokens_per_subtask=arguments.get("max_tokens_per_subtask") or None,
    )
    return orch.resolve(str(issue))


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            _send(_error(-32700, "Parse error"))
            continue

        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            _send(
                _result(
                    req_id,
                    {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "name": "superbrain", "version": "1.0.0"
                    },
                )
            )
        elif method == "tools/list":
            _send(_result(req_id, {"tools": TOOLS}))
        elif method == "tools/call":
            try:
                result = handle_call(params)
                _send(_result(req_id, {"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]}))
            except Exception as exc:  # fail closed — structured error
                logger.exception("MCP tool call failed")
                _send(
                    _result(
                        req_id,
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {"error": str(exc), "resolved": False},
                                        ensure_ascii=False,
                                    ),
                                }
                            ],
                            "isError": True,
                        },
                    )
                )
        else:
            _send(_error(-32601, f"Method not found: {method}", req_id))


if __name__ == "__main__":
    main()
