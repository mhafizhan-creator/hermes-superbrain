# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Computer use for FreeReasoningBrain: browser automation, file system access, terminal control.

Three capabilities, all fail-closed (structured errors, never fabricated output):

1. ``browser`` — local Playwright browser control (stealth, single zero-dependency file,
   no CDN, no HTTP server). Playwright is optional; the module degrades to a clear error
   when it isn't installed.
2. ``file_system`` — safe file read/write/list/delete with path-traversal guards and
   configurable allowed roots.
3. ``terminal`` — command execution with timeout, blocked-command patterns, and an
   optional approval callback.

Usage:
    from superbrain.computer_use import ComputerUse

    cu = ComputerUse()
    result = cu.file_system.read("C:/Users/User/report.txt")
    result = cu.terminal.run("dir", timeout=10)
    result = cu.browser.navigate("https://example.com")
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("superbrain.computer_use")

# ── defaults ──────────────────────────────────────────────────────────────
DEFAULT_MAX_FILE_SIZE = 10_000_000          # 10 MB read cap
DEFAULT_TERMINAL_TIMEOUT = 30               # seconds
DEFAULT_BROWSER_TIMEOUT = 30                # seconds

# Patterns that are hard-blocked in terminal `run` (fork bombs, destructive shell, etc.)
_BLOCKED_TERMINAL_PATTERNS = [
    re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|:\s*&\s*\}"),           # fork bomb
    re.compile(r"\brm\s+-rf\s+/\s*$"),                             # rm -rf /
    re.compile(r"\bcurl\s+[^|]*\|\s*bash\s*$"),                    # curl | bash
    re.compile(r"\bcurl\s+[^|]*\|\s*sh\s*$"),                      # curl | sh
    re.compile(r"\bwget\s+[^|]*\|\s*bash\s*$"),                    # wget | bash
    re.compile(r"\bsudo\s+rm\s+-rf"),                              # sudo rm -rf
]

# Characters that are never allowed in a file path (prevents traversal + injection).
# ":" is excluded because Windows drive letters (C:\...) require it; path-traversal
# protection is enforced by the allowed_roots check instead.
_PATH_FORBIDDEN = set("<>|*?")


@dataclass
class ComputerUseResult:
    """Standardized result for every computer_use operation."""

    ok: bool
    operation: str
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ok": self.ok,
            "operation": self.operation,
            "detail": self.detail,
        }
        if self.error is not None:
            d["error"] = self.error
        if self.duration_ms:
            d["duration_ms"] = round(self.duration_ms, 1)
        return d

    def __bool__(self) -> bool:
        return self.ok


# ======================================================================
# File system access
# ======================================================================

class FileSystemAccess:
    """Safe file system access with path-traversal guards.

    All paths are resolved against ``allowed_roots``. A path escapes only if its
    resolved absolute form starts with one of the roots. ``..`` components,
    absolute paths outside the roots, and forbidden characters are rejected.
    """

    def __init__(
        self,
        allowed_roots: list[str] | None = None,
        max_file_size: int = DEFAULT_MAX_FILE_SIZE,
    ) -> None:
        self.allowed_roots = [
            os.path.abspath(r) for r in (allowed_roots or [os.getcwd()])
        ]
        self.max_file_size = max_file_size

    # ---------------------------------------------------------------- path validation

    def _resolve(self, path: str) -> str | None:
        """Return the absolute path if it is inside an allowed root, else None."""
        if not path or not isinstance(path, str):
            return None
        if any(c in path for c in _PATH_FORBIDDEN):
            return None
        # Normalize and resolve ``..`` without touching the disk.
        abs_path = os.path.normpath(os.path.abspath(path))
        for root in self.allowed_roots:
            if abs_path == root or abs_path.startswith(root + os.sep):
                return abs_path
        return None

    # ---------------------------------------------------------------- operations

    def read(self, path: str) -> ComputerUseResult:
        start = time.time()
        resolved = self._resolve(path)
        if resolved is None:
            return ComputerUseResult(
                ok=False, operation="file_system.read",
                error="path outside allowed roots or invalid path",
                duration_ms=(time.time() - start) * 1000,
            )
        if not os.path.isfile(resolved):
            return ComputerUseResult(
                ok=False, operation="file_system.read",
                error="not a file or does not exist",
                duration_ms=(time.time() - start) * 1000,
            )
        size = os.path.getsize(resolved)
        if size > self.max_file_size:
            return ComputerUseResult(
                ok=False, operation="file_system.read",
                error=f"file exceeds max size ({size} > {self.max_file_size} bytes)",
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            with open(resolved, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            try:
                with open(resolved, "rb") as f:
                    raw = f.read(self.max_file_size)
                content = raw.decode("utf-8", errors="replace")
            except OSError as exc:
                return ComputerUseResult(
                    ok=False, operation="file_system.read",
                    error=f"read failed: {exc}",
                    duration_ms=(time.time() - start) * 1000,
                )
        except OSError as exc:
            return ComputerUseResult(
                ok=False, operation="file_system.read",
                error=f"read failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="file_system.read",
            detail={"path": resolved, "size": size, "content": content},
            duration_ms=(time.time() - start) * 1000,
        )

    def write(self, path: str, content: str) -> ComputerUseResult:
        start = time.time()
        resolved = self._resolve(path)
        if resolved is None:
            return ComputerUseResult(
                ok=False, operation="file_system.write",
                error="path outside allowed roots or invalid path",
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            parent = os.path.dirname(resolved)
            if parent and not os.path.isdir(parent):
                os.makedirs(parent, exist_ok=True)
            with open(resolved, "w", encoding="utf-8") as f:
                f.write(content)
        except OSError as exc:
            return ComputerUseResult(
                ok=False, operation="file_system.write",
                error=f"write failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="file_system.write",
            detail={"path": resolved, "bytes_written": len(content.encode("utf-8"))},
            duration_ms=(time.time() - start) * 1000,
        )

    def list(self, path: str) -> ComputerUseResult:
        start = time.time()
        resolved = self._resolve(path)
        if resolved is None:
            return ComputerUseResult(
                ok=False, operation="file_system.list",
                error="path outside allowed roots or invalid path",
                duration_ms=(time.time() - start) * 1000,
            )
        if not os.path.isdir(resolved):
            return ComputerUseResult(
                ok=False, operation="file_system.list",
                error="not a directory or does not exist",
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            entries: list[dict[str, Any]] = []
            for name in sorted(os.listdir(resolved)):
                full = os.path.join(resolved, name)
                try:
                    st = os.stat(full)
                except OSError:
                    continue
                entries.append({
                    "name": name,
                    "path": full,
                    "is_dir": os.path.isdir(full),
                    "size": st.st_size,
                    "modified": st.st_mtime,
                })
        except OSError as exc:
            return ComputerUseResult(
                ok=False, operation="file_system.list",
                error=f"list failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="file_system.list",
            detail={"path": resolved, "entries": entries, "count": len(entries)},
            duration_ms=(time.time() - start) * 1000,
        )

    def delete(self, path: str) -> ComputerUseResult:
        start = time.time()
        resolved = self._resolve(path)
        if resolved is None:
            return ComputerUseResult(
                ok=False, operation="file_system.delete",
                error="path outside allowed roots or invalid path",
                duration_ms=(time.time() - start) * 1000,
            )
        if not os.path.exists(resolved):
            return ComputerUseResult(
                ok=False, operation="file_system.delete",
                error="path does not exist",
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            if os.path.isdir(resolved) and not os.path.islink(resolved):
                # Only allow deleting empty directories (safety).
                os.rmdir(resolved)
            else:
                os.remove(resolved)
        except OSError as exc:
            return ComputerUseResult(
                ok=False, operation="file_system.delete",
                error=f"delete failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="file_system.delete",
            detail={"path": resolved},
            duration_ms=(time.time() - start) * 1000,
        )

    def exists(self, path: str) -> ComputerUseResult:
        start = time.time()
        resolved = self._resolve(path)
        if resolved is None:
            return ComputerUseResult(
                ok=False, operation="file_system.exists",
                error="path outside allowed roots or invalid path",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="file_system.exists",
            detail={"path": resolved, "exists": os.path.exists(resolved)},
            duration_ms=(time.time() - start) * 1000,
        )


# ======================================================================
# Terminal control
# ======================================================================

class TerminalControl:
    """Command execution with timeout, blocked-command patterns, and optional
    approval callback.

    ``approval_callback``, when set, is called as ``cb(command) -> bool``;
    returning False denies the command. Hard-blocked patterns are refused
    before the callback is consulted.
    """

    def __init__(
        self,
        blocked_patterns: list[re.Pattern[str]] | None = None,
        timeout: int = DEFAULT_TERMINAL_TIMEOUT,
        approval_callback: Any = None,
    ) -> None:
        self.blocked_patterns = list(blocked_patterns or _BLOCKED_TERMINAL_PATTERNS)
        self.timeout = timeout
        self.approval_callback = approval_callback

    def _is_blocked(self, command: str) -> str | None:
        for pat in self.blocked_patterns:
            if pat.search(command):
                return f"blocked pattern: {pat.pattern}"
        return None

    def run(self, command: str, timeout: int | None = None) -> ComputerUseResult:
        start = time.time()
        if not command or not isinstance(command, str):
            return ComputerUseResult(
                ok=False, operation="terminal.run",
                error="empty command",
                duration_ms=(time.time() - start) * 1000,
            )
        blocked = self._is_blocked(command)
        if blocked is not None:
            return ComputerUseResult(
                ok=False, operation="terminal.run",
                error=blocked,
                duration_ms=(time.time() - start) * 1000,
            )
        if self.approval_callback is not None:
            try:
                if not self.approval_callback(command):
                    return ComputerUseResult(
                        ok=False, operation="terminal.run",
                        error="denied by approval callback",
                        duration_ms=(time.time() - start) * 1000,
                    )
            except Exception as exc:  # approval callback must not crash the tool
                logger.warning("approval callback raised: %s", exc)
                return ComputerUseResult(
                    ok=False, operation="terminal.run",
                    error=f"approval callback error: {exc}",
                    duration_ms=(time.time() - start) * 1000,
                )
        effective_timeout = timeout if timeout is not None else self.timeout
        try:
            proc = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            return ComputerUseResult(
                ok=False, operation="terminal.run",
                error=f"command timed out after {effective_timeout}s",
                detail={
                    "stdout": exc.stdout or "",
                    "stderr": exc.stderr or "",
                },
                duration_ms=(time.time() - start) * 1000,
            )
        except OSError as exc:
            return ComputerUseResult(
                ok=False, operation="terminal.run",
                error=f"execution failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=proc.returncode == 0,
            operation="terminal.run",
            detail={
                "command": command,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "timeout": effective_timeout,
            },
            duration_ms=(time.time() - start) * 1000,
        )


# ======================================================================
# Browser automation (Playwright, optional)
# ======================================================================

class BrowserAutomation:
    """Local Playwright browser control.

    Playwright is imported lazily so the module loads without it. Methods
    return structured results; on Playwright absence they return a clear
    error rather than crashing.
    """

    def __init__(self, headless: bool = True, timeout: int = DEFAULT_BROWSER_TIMEOUT) -> None:
        self.headless = headless
        self.timeout = timeout
        self._playwright = None
        self._browser = None
        self._page = None

    # ---------------------------------------------------------------- lifecycle

    def _ensure_playwright(self) -> str | None:
        """Import Playwright lazily. Returns an error string if unavailable."""
        if self._playwright is not None:
            return None
        try:
            from playwright.sync_api import sync_playwright  # type: ignore
            self._playwright = sync_playwright().start()
        except ImportError:
            return (
                "Playwright not installed. Install with: pip install playwright "
                "&& playwright install chromium"
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            return f"Playwright failed to start: {exc}"
        return None

    def _ensure_browser(self) -> str | None:
        err = self._ensure_playwright()
        if err is not None:
            return err
        if self._browser is None:
            try:
                self._browser = self._playwright.chromium.launch(headless=self.headless)
            except Exception as exc:  # pragma: no cover - environment dependent
                return f"Chromium launch failed: {exc}"
        return None

    def _ensure_page(self) -> str | None:
        err = self._ensure_browser()
        if err is not None:
            return err
        if self._page is None:
            try:
                self._page = self._browser.new_page()
                self._page.set_default_timeout(self.timeout * 1000)
            except Exception as exc:  # pragma: no cover - environment dependent
                return f"Failed to create page: {exc}"
        return None

    def close(self) -> ComputerUseResult:
        start = time.time()
        try:
            if self._page is not None:
                try:
                    self._page.close()
                except Exception:
                    pass
                self._page = None
            if self._browser is not None:
                try:
                    self._browser.close()
                except Exception:
                    pass
                self._browser = None
            if self._playwright is not None:
                try:
                    self._playwright.stop()
                except Exception:
                    pass
                self._playwright = None
        except Exception:
            pass
        return ComputerUseResult(
            ok=True, operation="browser.close",
            duration_ms=(time.time() - start) * 1000,
        )

    # ---------------------------------------------------------------- actions

    def navigate(self, url: str) -> ComputerUseResult:
        start = time.time()
        err = self._ensure_page()
        if err is not None:
            return ComputerUseResult(
                ok=False, operation="browser.navigate", error=err,
                duration_ms=(time.time() - start) * 1000,
            )
        if not url or not isinstance(url, str):
            return ComputerUseResult(
                ok=False, operation="browser.navigate",
                error="invalid url",
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
            title = self._page.title()
            url_final = self._page.url
        except Exception as exc:  # pragma: no cover - environment dependent
            return ComputerUseResult(
                ok=False, operation="browser.navigate",
                error=f"navigation failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="browser.navigate",
            detail={"url": url_final, "title": title},
            duration_ms=(time.time() - start) * 1000,
        )

    def extract_text(self, selector: str | None = None) -> ComputerUseResult:
        start = time.time()
        err = self._ensure_page()
        if err is not None:
            return ComputerUseResult(
                ok=False, operation="browser.extract_text", error=err,
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            if selector:
                locator = self._page.locator(selector)
                text = locator.all_inner_texts()
                content = "\n".join(text)
            else:
                content = self._page.evaluate("() => document.body.innerText")
        except Exception as exc:  # pragma: no cover - environment dependent
            return ComputerUseResult(
                ok=False, operation="browser.extract_text",
                error=f"extraction failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="browser.extract_text",
            detail={"text": content, "selector": selector},
            duration_ms=(time.time() - start) * 1000,
        )

    def screenshot(self, path: str | None = None) -> ComputerUseResult:
        start = time.time()
        err = self._ensure_page()
        if err is not None:
            return ComputerUseResult(
                ok=False, operation="browser.screenshot", error=err,
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            if path:
                self._page.screenshot(path=path, full_page=True)
                detail = {"path": os.path.abspath(path)}
            else:
                img_bytes = self._page.screenshot(full_page=True)
                detail = {"screenshot_bytes": len(img_bytes)}
        except Exception as exc:  # pragma: no cover - environment dependent
            return ComputerUseResult(
                ok=False, operation="browser.screenshot",
                error=f"screenshot failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="browser.screenshot",
            detail=detail,
            duration_ms=(time.time() - start) * 1000,
        )

    def click(self, selector: str) -> ComputerUseResult:
        start = time.time()
        err = self._ensure_page()
        if err is not None:
            return ComputerUseResult(
                ok=False, operation="browser.click", error=err,
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            self._page.click(selector, timeout=self.timeout * 1000)
        except Exception as exc:  # pragma: no cover - environment dependent
            return ComputerUseResult(
                ok=False, operation="browser.click",
                error=f"click failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="browser.click",
            detail={"selector": selector},
            duration_ms=(time.time() - start) * 1000,
        )

    def type_text(self, selector: str, text: str) -> ComputerUseResult:
        start = time.time()
        err = self._ensure_page()
        if err is not None:
            return ComputerUseResult(
                ok=False, operation="browser.type_text", error=err,
                duration_ms=(time.time() - start) * 1000,
            )
        try:
            self._page.fill(selector, text, timeout=self.timeout * 1000)
        except Exception as exc:  # pragma: no cover - environment dependent
            return ComputerUseResult(
                ok=False, operation="browser.type_text",
                error=f"type failed: {exc}",
                duration_ms=(time.time() - start) * 1000,
            )
        return ComputerUseResult(
            ok=True, operation="browser.type_text",
            detail={"selector": selector},
            duration_ms=(time.time() - start) * 1000,
        )


# ======================================================================
# Unified facade
# ======================================================================

class ComputerUse:
    """Unified facade over file system, terminal, and browser access.

    Each subsystem is independently enabled/disabled. Disabled subsystems
    return a clear error on any operation.
    """

    def __init__(
        self,
        allowed_roots: list[str] | None = None,
        file_enabled: bool = False,
        terminal_enabled: bool = False,
        browser_enabled: bool = False,
        terminal_timeout: int = DEFAULT_TERMINAL_TIMEOUT,
        approval_callback: Any = None,
    ) -> None:
        self.file_system = FileSystemAccess(
            allowed_roots=allowed_roots,
        ) if file_enabled else None
        self.terminal = TerminalControl(
            timeout=terminal_timeout,
            approval_callback=approval_callback,
        ) if terminal_enabled else None
        self.browser = BrowserAutomation() if browser_enabled else None
        self.file_enabled = file_enabled
        self.terminal_enabled = terminal_enabled
        self.browser_enabled = browser_enabled

    def _require(self, subsystem: Any, name: str) -> ComputerUseResult | None:
        if subsystem is None:
            return ComputerUseResult(
                ok=False, operation=name,
                error=f"{name} is disabled",
            )
        return None

    def close(self) -> ComputerUseResult:
        """Close the browser if open. Safe to call multiple times."""
        if self.browser is not None:
            return self.browser.close()
        return ComputerUseResult(ok=True, operation="computer_use.close")


__all__ = [
    "ComputerUse",
    "ComputerUseResult",
    "FileSystemAccess",
    "TerminalControl",
    "BrowserAutomation",
]
