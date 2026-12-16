"""Hermes context-engine plugin: reasoning.

Extends Hermes' built-in ContextCompressor — the ContextEngine lifecycle
(compression, thresholds, model updates) is fully inherited and stays ENABLED;
this plugin adds two tools on top:

* ``reason`` — Claude Fable + ChatGPT Astra mixture reasoning against local
  LM Studio (preferred) or cloud AI (CLOUD_API_KEY fallback), with automatic
  backend detection per call, interleaved think-tool-think loops,
  self-verification with re-attack recovery, and Astra latent-space refinement.
* ``execute_python`` — restricted sandbox code execution (AST-validated,
  allowlisted stdlib imports, subprocess isolation, audit-logged, 30s default
  timeout). Isolation overridable via HERMES_SANDBOX_ISOLATION env
  (default: subprocess; "container" when Docker/WSL2 is available).

The host configures the model/window via update_model(); compression behaves
exactly like the built-in engine. Tool schemas are injected into the agent
toolset when the "context_engine" toolset is enabled for the platform.

Activate (the config value MUST match this directory name):
    hermes config set context.engine reasoning
    hermes gateway restart
Then invoke reason / execute_python from a chat.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import sys
from typing import Any

logger = logging.getLogger("plugins.reasoning")

# ---------------------------------------------------------------------------
# Make the superbrain package importable from the gateway process. The package
# is installed editable (pip install -e) from hermes-superbrain-work; the path
# is inserted explicitly so the plugin also works when the gateway runs under
# a different interpreter than the one pip installed into.
# ---------------------------------------------------------------------------
_SUPERBRAIN_ROOT = r"C:\Users\User\hermes-superbrain-work"
if _SUPERBRAIN_ROOT not in sys.path:
    sys.path.insert(0, _SUPERBRAIN_ROOT)

try:
    from superbrain.reasoning import ReasoningEngine, LATENT_PASSES, RLVR_THRESHOLD
    _REASONING_ENGINE_AVAILABLE = True
except Exception as _exc:  # pragma: no cover - depends on environment
    logger.warning("Could not import superbrain.reasoning: %s", _exc)
    _REASONING_ENGINE_AVAILABLE = False

try:
    from superbrain.tool_sandbox import SandboxedTool
    _SANDBOX_AVAILABLE = True
except Exception as _exc:  # pragma: no cover - depends on environment
    logger.warning("Could not import superbrain.tool_sandbox: %s", _exc)
    _SANDBOX_AVAILABLE = False

from agent.context_compressor import ContextCompressor

_DEFAULT_EFFORT = "medium"
_DEFAULT_PROVIDER = "auto"

_SANDBOX_DEFAULT_TIMEOUT = 30
_SANDBOX_MAX_TIMEOUT = 120
# subprocess is the default boundary on machines without Docker/WSL2;
# set HERMES_SANDBOX_ISOLATION=container once one is available.
_SANDBOX_ISOLATION = os.environ.get("HERMES_SANDBOX_ISOLATION", "subprocess")


class ReasoningEnginePlugin(ContextCompressor):
    """Built-in compressor + reason/execute_python tools.

    Compression lifecycle (should_compress/compress/update_from_response/
    update_model) is inherited unchanged from ContextCompressor — activating
    this engine does NOT disable compression. The reason/execute_python tools
    are exposed through the standard ContextEngine tool hooks and injected
    into the agent toolset by _inject_context_engine_tools().
    """

    def __init__(self, model: str = "", **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self._engine: ReasoningEngine | None = None
        self._sandbox: SandboxedTool | None = None
        self.last_signature: str = ""
        self._init_lock = None  # set lazily

    @property
    def name(self) -> str:
        return "reasoning"

    def clone_for_agent(self) -> "ReasoningEnginePlugin":
        """Per-agent copy: deepcopy the compressor state; the reasoning engine
        and sandbox are lazily recreated per instance (they may hold locks or
        subprocess state that must not be shared across agents)."""
        engine, sandbox = self._engine, self._sandbox
        self._engine = self._sandbox = None
        try:
            fresh = copy.deepcopy(self)
        finally:
            self._engine, self._sandbox = engine, sandbox
        return fresh

    # ------------------------------------------------------------------ engine (lazy)

    def _ensure_engine(self) -> ReasoningEngine | None:
        if not _REASONING_ENGINE_AVAILABLE:
            return None
        if self._engine is None:
            try:
                self._engine = ReasoningEngine()
            except Exception as exc:  # pragma: no cover
                logger.warning("Failed to create ReasoningEngine: %s", exc)
                return None
        return self._engine

    def _ensure_sandbox(self) -> SandboxedTool | None:
        """Lazy-create the shared sandbox (default timeout; per-call timeouts
        get a one-off instance in _handle_execute_python)."""
        if not _SANDBOX_AVAILABLE:
            return None
        if self._sandbox is None:
            try:
                self._sandbox = SandboxedTool(
                    timeout=_SANDBOX_DEFAULT_TIMEOUT, isolation=_SANDBOX_ISOLATION,
                )
            except Exception as exc:  # pragma: no cover
                logger.warning("Failed to create SandboxedTool: %s", exc)
                return None
        return self._sandbox

    # ------------------------------------------------------------------ tools

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "execute_python",
                "description": (
                    "Run Python code in a restricted sandbox (AST-validated, allowlisted "
                    "stdlib imports only — math, statistics, json, re, datetime, etc.; no "
                    "network, subprocess, os, or file-system escape; audit-logged). Use for "
                    "calculations, data transformation, and verifying reasoning results "
                    "instead of mental arithmetic. Returns stdout/stderr/returncode/timed_out."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python code to execute (must be self-contained).",
                        },
                        "timeout": {
                            "type": "integer",
                            "description": (
                                "Max execution seconds (1-120, default 30)."
                            ),
                        },
                    },
                    "required": ["code"],
                },
            },
            {
                "name": "reason",
                "description": (
                    "Run Claude Fable + ChatGPT Astra mixture reasoning on a problem. "
                    "Auto-detects backend: local LM Studio preferred, then cloud via "
                    "CLOUD_API_KEY, then offline trace. Returns thinking blocks, final "
                    "answer, reasoning tokens, gates, and chained signature."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "issue": {
                            "type": "string",
                            "description": "The problem or question to reason about.",
                        },
                        "effort": {
                            "type": "string",
                            "description": (
                                "Reasoning effort: none, low, medium, high, xhigh, max "
                                "(default: medium). xhigh/max trigger Ultra Mode with "
                                "parallel subagents."
                            ),
                        },
                        "provider": {
                            "type": "string",
                            "description": (
                                "Backend: auto (default), local, nvidia, openai, deepseek, "
                                "xai, mistral, anthropic, gemini, cohere, generic."
                            ),
                        },
                        "model": {
                            "type": "string",
                            "description": (
                                "Model name (e.g. qwen3.5-9b-the-defiant-... for local, "
                                "nvidia/nemotron-... for cloud)."
                            ),
                        },
                        "cloud_api_key": {
                            "type": "string",
                            "description": "Cloud API key (or set CLOUD_API_KEY env var).",
                        },
                        "tools": {
                            "type": "array",
                            "description": (
                                "Optional tool definitions for interleaved think-tool-think "
                                "loops between gates."
                            ),
                            "items": {"type": "object"},
                        },
                        "prev_signature": {
                            "type": "string",
                            "description": (
                                "Previous turn's signature for reasoning continuity across "
                                "turns. Omit on first turn; pass the prior response's "
                                "signature on subsequent turns."
                            ),
                        },
                    },
                    "required": ["issue"],
                },
            },
        ]

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs) -> str:
        if name == "execute_python":
            return self._handle_execute_python(args or {})
        if name != "reason":
            return json.dumps({"error": f"Unknown context engine tool: {name}"})
        return self._handle_reason(args or {})

    def _handle_reason(self, args: dict[str, Any]) -> str:
        engine = self._ensure_engine()
        if engine is None:
            return json.dumps({
                "error": "reasoning engine unavailable: superbrain.reasoning could not be imported",
                "attempted": True,
            })

        issue = str(args.get("issue", "")).strip()
        if not issue:
            return json.dumps({"error": "reason requires non-empty 'issue'"})

        effort = str(args.get("effort") or _DEFAULT_EFFORT)
        provider = str(args.get("provider") or _DEFAULT_PROVIDER)
        model = args.get("model")
        cloud_api_key = args.get("cloud_api_key")
        tools = args.get("tools")
        prev_signature = args.get("prev_signature")

        try:
            result = engine.reason(
                issue=issue,
                effort=effort,
                provider=provider,
                model=model,
                cloud_api_key=args.get("cloud_api_key"),
                tools=tools if isinstance(tools, list) else None,
                prev_signature=prev_signature,
            )
        except TypeError:
            # Older/newer ReasoningEngine signatures — degrade gracefully.
            try:
                result = engine.reason(issue=issue)
            except Exception as exc:  # fail closed — structured error, never fabricated
                logger.exception("reason tool failed")
                return json.dumps({"error": str(exc), "attempted": True})
        except Exception as exc:  # fail closed — structured error, never fabricated
            logger.exception("reason tool failed")
            return json.dumps({"error": str(exc), "attempted": True})

        # Store signature for cross-turn continuity
        sig = getattr(result, "signature", "") or (result.get("signature", "") if isinstance(result, dict) else "")
        self.last_signature = sig or self.last_signature

        # Serialize dataclass or dict result
        if hasattr(result, "__dict__"):
            payload = {k: v for k, v in vars(result).items() if not k.startswith("_")}
        elif isinstance(result, dict):
            payload = result
        else:
            payload = {"result": str(result)}

        payload["attempted"] = True
        return json.dumps(payload, default=str, ensure_ascii=False)

    # ------------------------------------------------------------------ execute_python tool

    def _handle_execute_python(self, args: dict[str, Any]) -> str:
        """Run code in the restricted sandbox. Fail closed: structured JSON
        errors, never fabricated output. Audit-logged by the sandbox itself."""
        sandbox = self._ensure_sandbox()
        if sandbox is None:
            return json.dumps({
                "error": "sandbox unavailable: superbrain.tool_sandbox could not be imported",
                "executed": False,
            })

        code = str(args.get("code", ""))
        if not code.strip():
            return json.dumps({"error": "execute_python requires non-empty 'code'", "executed": False})

        try:
            timeout = int(args.get("timeout") or _SANDBOX_DEFAULT_TIMEOUT)
        except (TypeError, ValueError):
            timeout = _SANDBOX_DEFAULT_TIMEOUT
        timeout = max(1, min(timeout, _SANDBOX_MAX_TIMEOUT))

        if timeout != _SANDBOX_DEFAULT_TIMEOUT:
            try:
                sandbox = SandboxedTool(timeout=timeout, isolation=_SANDBOX_ISOLATION)
            except Exception as exc:  # pragma: no cover
                return json.dumps({"error": f"sandbox init failed: {exc}", "executed": False})

        try:
            result = sandbox.execute(code)
        except Exception as exc:  # fail closed — structured error, never fabricated
            logger.exception("execute_python failed")
            return json.dumps({"error": str(exc), "executed": False})

        return json.dumps({
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "files_created": result.files_created,
            "isolation_level": result.isolation_level,
            "duration_ms": round(result.duration_ms, 1),
            "executed": result.returncode == 0 and not result.timed_out,
        }, ensure_ascii=False)

    # ------------------------------------------------------------------ backend status (optional, for diagnostics)

    def get_status(self) -> dict[str, Any]:
        status = super().get_status()
        try:
            engine = self._ensure_engine()
            if engine is not None:
                status["backend"] = engine.detect_backend()
        except Exception:
            pass
        return status


# ---------------------------------------------------------------------------
# Plugin registration entry point
# ---------------------------------------------------------------------------

def register(ctx) -> None:  # type: ignore[no-untyped-def]
    """Called by the Hermes plugin system with a PluginContext."""
    ctx.register_context_engine(ReasoningEnginePlugin())
