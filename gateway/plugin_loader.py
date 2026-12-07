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

    _SERVER_PROCESS = subprocess.Popen(
        [sys.executable, "-m", "superbrain.api_server", "--port", str(_SERVER_PORT), "--host", _SERVER_HOST],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    logger.info(
        "Started superbrain API server (PID %d) on %s:%d",
        _SERVER_PROCESS.pid, _SERVER_HOST, _SERVER_PORT,
    )


def register_plugin(plugin_id, entry_point=None):
    if not plugin_id.strip(): return {"status": "error", "message": "empty_or_invalid"}
    service_entry = f"license_service:{plugin_id}" if entry_point is None else f"{entry_point}:{plugin_id}"
    return {"status": "ok", "service_entry": service_entry}


# --- Free tier: autoload decompose context engine at gateway startup ---
register_plugin("decompose", entry_point="context.engine")

# --- Start superbrain API server automatically at gateway restart ---
_start_api_server()

# --- Paid tier (future): license service placeholder, not yet enforced ---
register_plugin("superbrain-license-service")
