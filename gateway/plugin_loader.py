# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
#
# This file is part of the Superbrain Hybrid AI Load Balancer project.
# See LICENSE file for full license text.

"""Plugin loader for Hermes SuperBrain.

Autoloads the decompose context engine and starts the superbrain API server
when the Hermes gateway restarts.
"""
from __future__ import annotations
import logging
import os
import socket
import subprocess
import sys

logger = logging.getLogger(__name__)

_SERVER_PROCESS = None
_SERVER_PORT = int(os.getenv("SUPERBRAIN_PORT", "8765"))
_SERVER_HOST = os.getenv("SUPERBRAIN_HOST", "127.0.0.1")


def _server_already_running() -> bool:
    """Check if superbrain API server is already listening on the port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((_SERVER_HOST, _SERVER_PORT)) == 0


def _start_api_server() -> None:
    """Launch superbrain API server as a background subprocess."""
    global _SERVER_PROCESS
    if _server_already_running():
        logger.info("superbrain API server already running on %s:%d", _SERVER_HOST, _SERVER_PORT)
        return

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env["HERMES_SUPERBRAIN_DEV_MODE"] = "1"

    # NOTE: Do NOT capture stdout/stderr into PIPE without reading —
    # if the server writes enough output to fill the OS pipe buffer,
    # the subprocess will deadlock. Use DEVNULL so output is discarded.
    _SERVER_PROCESS = subprocess.Popen(
        [sys.executable, "-m", "superbrain.api_server", "--port", str(_SERVER_PORT), "--host", _SERVER_HOST],
        cwd=repo_root,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    logger.info(
        "Started superbrain API server (PID %d) on %s:%d",
        _SERVER_PROCESS.pid, _SERVER_HOST, _SERVER_PORT,
    )


def _stop_api_server() -> None:
    """Stop the background API server process if it was started by this module."""
    global _SERVER_PROCESS
    if _SERVER_PROCESS is not None:
        try:
            _SERVER_PROCESS.terminate()
            _SERVER_PROCESS.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _SERVER_PROCESS.kill()
            _SERVER_PROCESS.wait(timeout=5)
        except Exception:
            pass
        _SERVER_PROCESS = None


def register_plugin(plugin_id, entry_point=None):
    if not plugin_id.strip(): return {"status": "error", "message": "empty_or_invalid"}
    service_entry = f"license_service:{plugin_id}" if entry_point is None else f"{entry_point}:{plugin_id}"
    return {"status": "ok", "service_entry": service_entry}


def _detect_backend() -> str:
    """Auto-detect which AI backend is available at gateway startup.

    Local LM Studio (port 1234) preferred, then CLOUD_API_KEY env var,
    then offline trace as last resort. Logs the recommendation.
    """
    local_available = False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            local_available = s.connect_ex(("127.0.0.1", 1234)) == 0
    except OSError:
        local_available = False

    cloud_key = os.getenv("CLOUD_API_KEY", "")
    cloud_available = bool(cloud_key)

    if local_available:
        backend = "local (LM Studio on 127.0.0.1:1234)"
    elif cloud_available:
        backend = f"cloud ({os.getenv('HERMES_SUPERBRAIN_CLOUD_PROVIDER', 'nvidia')})"
    else:
        backend = "offline (deterministic trace only)"

    logger.info("superbrain reasoning backend auto-detected: %s", backend)
    return backend


def _configure_ai_env_vars() -> None:
    """Set environment variables so AI SDKs automatically route through superbrain.

    SDKs read these env vars for custom base URLs:
      - openai: OPENAI_BASE_URL / OPENAI_API_BASE
      - anthropic: ANTHROPIC_BASE_URL
      - deepseek: DEEPSEEK_API_BASE
      - etc.

    Only sets if not already defined, so user config takes precedence.
    """
    base_url = f"http://{_SERVER_HOST}:{_SERVER_PORT}/v1/chat/completions"

    env_defaults = {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_BASE": base_url,
        "ANTHROPIC_BASE_URL": base_url,
        "DEEPSEEK_API_BASE": base_url,
        "XAI_BASE_URL": base_url,
        "MISTRAL_API_BASE": base_url,
        "GEMINI_API_BASE": base_url,
        "COHERE_API_BASE": base_url,
        "SUPERBRAIN_URL": f"http://{_SERVER_HOST}:{_SERVER_PORT}",
    }

    for key, value in env_defaults.items():
        if not os.getenv(key):
            os.environ[key] = value
            logger.info("Set %s=%s", key, value)


# --- Free tier: autoload decompose context engine at gateway startup ---
register_plugin("decompose", entry_point="context.engine")
register_plugin("reasoning-engine", entry_point="context.engine")

# --- Auto-detect which AI backend is available at gateway startup ---
_detect_backend()

# --- Start superbrain API server automatically at gateway restart ---
_start_api_server()

# --- Auto-configure AI SDK env vars to route through superbrain ---
_configure_ai_env_vars()

# --- Paid tier (future): license service placeholder, not yet enforced ---
register_plugin("superbrain-license-service")
