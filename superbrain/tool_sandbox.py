# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Execution sandbox for FreeReasoningBrain tool-use loops.

Provides safe code execution with multiple isolation levels:
1. AST validation (first filter, fast rejection)
2. Container isolation (Docker/WSL2) for strong security boundary
3. Audit logging for all executions

Security model:
- AST check is a FIRST FILTER, not a security boundary
- Container isolation provides the real security boundary
- All execution logged for audit
- Output treated as untrusted data

Usage:
    from superbrain.tool_sandbox import SandboxedTool
    sandbox = SandboxedTool(isolation="container")  # or "subprocess" for dev
    result = sandbox.execute("print(2+2)")
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger("superbrain.tool_sandbox")

# ---------------------------------------------------------------------------
# Import allowlist — only these stdlib modules may be imported inside sandbox
# ---------------------------------------------------------------------------
_ALLOWED_IMPORTS = {
    "math", "statistics", "random", "datetime", "json", "re", "collections",
    "itertools", "functools", "operator", "string", "textwrap", "uuid",
    "hashlib", "base64", "heapq", "bisect", "array", "copy", "pprint",
    "decimal", "fractions", "cmath", "enum", "types", "typing",
}

_BLOCKED_MODULES = {
    "subprocess", "os", "sys", "socket", "urllib", "requests", "http",
    "ftplib", "telnetlib", "smtplib", "poplib", "imaplib", "xmlrpc",
    "ctypes", "multiprocessing", "threading", "asyncio", "concurrent",
    "shutil", "glob", "pathlib", "tempfile", "pickle", "shelve",
    "marshal", "imp", "importlib", "pkgutil", "site", "distutils",
}


class SandboxError(Exception):
    pass


# Read-only dunders that are safe to allow (plain strings, no traversal risk).
# Dangerous dunders (__class__, __import__, __globals__, __subclasses__,
# __bases__, __dict__, __mro__, ...) remain blocked — they enable object
# traversal and sandbox escape.
_ALLOWED_DUNDERS = {"__name__", "__doc__"}


class SandboxAuditLog:
    """Audit log for all sandbox executions."""
    
    def __init__(self, log_path: str | None = None):
        self.log_path = log_path or os.path.join(
            os.getenv("HERMES_SUPERBRAIN_DATA", tempfile.gettempdir()),
            "sandbox_audit.jsonl"
        )
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
    
    def log_execution(
        self,
        code_hash: str,
        isolation_level: str,
        duration_ms: float,
        exit_code: int,
        stdout_bytes: int,
        stderr_bytes: int,
        files_created: list[str],
        success: bool,
    ) -> None:
        """Log execution for audit."""
        entry = {
            "timestamp": time.time(),
            "code_hash": code_hash,
            "isolation_level": isolation_level,
            "duration_ms": round(duration_ms, 2),
            "exit_code": exit_code,
            "stdout_bytes": stdout_bytes,
            "stderr_bytes": stderr_bytes,
            "files_created": files_created,
            "success": success,
        }
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as exc:
            logger.warning("Failed to write audit log: %s", exc)


def _check_ast(tree: ast.AST) -> None:
    """Static AST scan: reject blocked imports, attribute access on dunder, etc.
    
    NOTE: This is a FIRST FILTER for clear error messages, not a security boundary.
    Python has many indirect routes to blocked functionality. Container isolation
    provides the real security boundary.
    """
    for node in ast.walk(tree):
        # Reject import of blocked modules
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _BLOCKED_MODULES:
                    raise SandboxError(f"Blocked import: {alias.name}")
                if alias.name.split(".")[0] not in _ALLOWED_IMPORTS:
                    raise SandboxError(f"Import not in allowlist: {alias.name}")
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in _BLOCKED_MODULES:
                raise SandboxError(f"Blocked from-import: {node.module}")
            if node.module and node.module.split(".")[0] not in _ALLOWED_IMPORTS:
                raise SandboxError(f"From-import not in allowlist: {node.module}")
        # Reject attribute access on dunder names (__import__, __class__, etc.)
        # Safe read-only dunders (__name__, __doc__) are allowlisted.
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                if node.attr not in _ALLOWED_DUNDERS:
                    raise SandboxError(f"Blocked dunder attribute: {node.attr}")
        # Reject calls to __import__, exec, eval, compile
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in ("__import__", "exec", "eval", "compile", "open"):
                    raise SandboxError(f"Blocked call: {node.func.id}")


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    files_created: list[str] = field(default_factory=list)
    isolation_level: str = "unknown"
    duration_ms: float = 0.0


class SandboxedTool:
    """Safe Python execution sandbox with AST pre-validation and container isolation.
    
    Security levels:
    - "ast_only": AST validation only (development, fast, NOT secure)
    - "subprocess": subprocess with timeout (development, limited security)
    - "container": Docker/WSL2 container (production, strong isolation)
    """

    def __init__(
        self,
        scratch_dir: str | None = None,
        timeout: int = 30,
        max_output_chars: int = 8000,
        isolation: Literal["ast_only", "subprocess", "container"] = "container",
        container_image: str = "python:3.14-slim",
        audit_log_path: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.isolation = isolation
        self.container_image = container_image
        self.audit = SandboxAuditLog(audit_log_path)
        self._unsafe_no_container = os.environ.get("SUPERBRAIN_UNSAFE_NO_CONTAINER", "0") == "1"
        if self._unsafe_no_container:
            logger.warning(
                "SUPERBRAIN_UNSAFE_NO_CONTAINER=1 set — sandbox will run without "
                "container isolation. This is UNSAFE and only for development."
            )

        if scratch_dir:
            self.scratch_dir = os.path.abspath(scratch_dir)
            os.makedirs(self.scratch_dir, exist_ok=True)
        else:
            self.scratch_dir = tempfile.mkdtemp(prefix="superbrain_sandbox_")
        # Check if Docker/WSL2 available for container isolation
        self._container_available = self._check_container_support()
        if self.isolation == "container" and not self._container_available:
            logger.warning(
                "Container isolation requested but Docker/WSL2 not available. "
                "execute_python will refuse to run without a container boundary. "
                "Set SUPERBRAIN_UNSAFE_NO_CONTAINER=1 to allow subprocess fallback (unsafe)."
            )
        if self.isolation in ("subprocess", "ast_only") and not self._unsafe_no_container:
            logger.warning(
                f"Sandbox isolation='{self.isolation}' without container boundary. "
                "This is UNSAFE. Set SUPERBRAIN_UNSAFE_NO_CONTAINER=1 to allow."
            )

    def _check_container_support(self) -> bool:
        """Check if Docker/WSL2 is available for container isolation."""
        if self.isolation != "container":
            return False
        # Check for Docker
        try:
            result = subprocess.run(
                ["docker", "--version"],
                capture_output=True,
                timeout=2,
            )
            if result.returncode == 0:
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
        # Check for WSL2 (Windows)
        if os.name == "nt":
            try:
                result = subprocess.run(
                    ["wsl", "--version"],
                    capture_output=True,
                    timeout=2,
                )
                if result.returncode == 0:
                    return True
            except (subprocess.TimeoutExpired, FileNotFoundError):
                pass
        return False

    # ------------------------------------------------------------------ tool definition

    def tool_definition(self) -> dict[str, Any]:
        """Return an OpenAI-compatible tool definition for this sandbox."""
        return {
            "type": "function",
            "function": {
                "name": "execute_python",
                "description": "Execute Python code in a safe sandbox. Use for calculations, data transformation, file analysis, or verification. Only stdlib allowlisted modules are available. No network, no subprocess, no file system outside scratch dir.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Python code to execute. Must be a complete program; print results to stdout.",
                        },
                    },
                    "required": ["code"],
                },
            },
        }

    # ------------------------------------------------------------------ execution

    def execute(self, code: str) -> SandboxResult:
        """Execute Python code in the sandbox. Returns SandboxResult."""
        start_time = time.time()
        
        # Compute code hash for audit
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        
        # Static AST validation (first filter)
        try:
            tree = ast.parse(code)
            _check_ast(tree)
        except SyntaxError as exc:
            return SandboxResult("", f"SyntaxError: {exc}", 1, False, [], "ast_reject", (time.time() - start_time) * 1000)
        except SandboxError as exc:
            return SandboxResult("", f"SandboxError: {exc}", 1, False, [], "ast_reject", (time.time() - start_time) * 1000)
        
        # Dispatch to isolation level
        if self.isolation == "container" and self._container_available:
            result = self._execute_container(code)
        elif self.isolation == "container" and not self._container_available:
            # Fail closed: container requested but Docker/WSL2 unavailable.
            # Refuse to execute rather than fall back to subprocess.
            return SandboxResult(
                "", "Container isolation requested but Docker/WSL2 not available. "
                "Refusing to execute without container boundary.",
                1, False, [], "container_unavailable", (time.time() - start_time) * 1000,
            )
        elif self.isolation in ("subprocess", "ast_only") and not self._unsafe_no_container:
            return SandboxResult(
                "", f"Sandbox isolation='{self.isolation}' requires "
                "SUPERBRAIN_UNSAFE_NO_CONTAINER=1 to bypass container boundary. "
                "Refusing to execute without container isolation.",
                1, False, [], "container_required", (time.time() - start_time) * 1000,
            )
        else:
            result = self._execute_subprocess(code)
        
        # Update duration
        result.duration_ms = (time.time() - start_time) * 1000
        
        # Audit log
        self.audit.log_execution(
            code_hash=code_hash,
            isolation_level=result.isolation_level,
            duration_ms=result.duration_ms,
            exit_code=result.returncode,
            stdout_bytes=len(result.stdout.encode("utf-8")),
            stderr_bytes=len(result.stderr.encode("utf-8")),
            files_created=result.files_created,
            success=result.returncode == 0,
        )
        
        return result

    def _execute_subprocess(self, code: str) -> SandboxResult:
        """Execute in subprocess (development mode, limited security)."""
        # Wrap user code so we capture stdout and track file creation
        wrapped = (
            "import sys, os\n"
            "_before = set(os.listdir(%r))\n"
            "_results = []\n"
            "_print = print\n"
            "def _capture(*args, **kwargs):\n"
            "    _results.append(' '.join(str(a) for a in args))\n"
            "print = _capture\n"
            "%s\n"
            "print = _print\n"
            "for _r in _results:\n"
            "    sys.stdout.write(_r + '\\n')\n"
            "_after = set(os.listdir(%r))\n"
            "new_files = sorted(_after - _before)\n"
            "print('__SANDBOX_FILES__:' + ','.join(new_files))\n"
        ) % (self.scratch_dir, code, self.scratch_dir)

        # Write to a temp file to avoid shell injection via -c
        tmp_path = os.path.join(self.scratch_dir, "_sandbox_run.py")
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(wrapped)

        proc = None
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self.scratch_dir,
                env={"PYTHONPATH": "", "PATH": os.environ.get("PATH", "")},
            )
            timed_out = False
        except subprocess.TimeoutExpired:
            return SandboxResult(
                "", f"TimeoutExpired: sandbox exceeded {self.timeout}s", 124, True, [], "subprocess"
            )
        except Exception as exc:
            return SandboxResult("", f"Execution error: {exc}", 1, False, [], "subprocess")

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""

        # Parse out file creation marker
        files_created: list[str] = []
        marker = "__SANDBOX_FILES__:"
        if marker in stdout:
            parts = stdout.split(marker, 1)
            stdout = parts[0]
            file_list = parts[1].strip().split("\n")[0]
            if file_list:
                files_created = [f for f in file_list.split(",") if f]

        # Truncate output
        if len(stdout) > self.max_output_chars:
            stdout = stdout[: self.max_output_chars] + "\n[TRUNCATED]"
        if len(stderr) > self.max_output_chars:
            stderr = stderr[: self.max_output_chars] + "\n[TRUNCATED]"

        return SandboxResult(
            stdout=stdout,
            stderr=stderr,
            returncode=proc.returncode,
            timed_out=timed_out if proc else False,
            files_created=files_created,
            isolation_level="subprocess",
        )

    def _execute_container(self, code: str) -> SandboxResult:
        """Execute in Docker/WSL2 container (production, strong isolation)."""
        # Write code to temp file
        tmp_path = os.path.join(self.scratch_dir, "_container_run.py")
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(code)
        
        # Build Docker command with strict security
        # Note: Using --network none, --read-only, tmpfs for work dir
        docker_cmd = [
            "docker", "run", "--rm",
            "--network", "none",
            "--read-only",
            "--tmpfs", "/work:size=64m",
            "--memory", "256m",
            "--cpus", "1",
            "--pids-limit", "64",
            "--user", "65534",  # nobody
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "-v", f"{self.scratch_dir}:/work:ro",
            self.container_image,
            "python", "/work/_container_run.py"
        ]
        
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            timed_out = False
        except subprocess.TimeoutExpired:
            return SandboxResult(
                "", f"TimeoutExpired: container execution exceeded {self.timeout}s", 124, True, [], "container"
            )
        except Exception as exc:
            return SandboxResult("", f"Container execution error: {exc}", 1, False, [], "container")
        
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        
        # Truncate output
        if len(stdout) > self.max_output_chars:
            stdout = stdout[: self.max_output_chars] + "\n[TRUNCATED]"
        if len(stderr) > self.max_output_chars:
            stderr = stderr[: self.max_output_chars] + "\n[TRUNCATED]"
        
        return SandboxResult(
            stdout=stdout,
            stderr=stderr,
            returncode=proc.returncode,
            timed_out=timed_out,
            files_created=[],  # Container is read-only, no files created
            isolation_level="container",
        )


# Convenience singleton for quick use
default_sandbox = SandboxedTool(isolation="container")


def execute_python(code: str, timeout: int = 30) -> dict[str, Any]:
    """Module-level convenience: run code in default sandbox, return dict."""
    result = default_sandbox.execute(code)
    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "files_created": result.files_created,
        "isolation_level": result.isolation_level,
        "duration_ms": result.duration_ms,
    }


__all__ = ["SandboxedTool", "SandboxResult", "SandboxError", "SandboxAuditLog", "execute_python", "default_sandbox"]
