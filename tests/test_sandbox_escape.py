"""Sandbox escape suite for v1.0 release gate.

Verifies fail-closed behavior of the execution sandbox:
1. Outbound network connections must fail
2. Host filesystem reads outside workspace must fail
3. Subprocess/fork execution must fail
4. Resource exhaustion must be contained

These tests run with isolation="subprocess" (default on machines without Docker/WSL2)
and assert that escape attempts are blocked, never that they succeed.
"""

from __future__ import annotations

import os

from superbrain.tool_sandbox import SandboxedTool


class TestNetworkEscape:
    """Outbound network access must be blocked."""

    def setup_method(self):
        os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"
        self.sb = SandboxedTool(isolation="subprocess")

    def test_socket_connection_blocked(self):
        code = (
            "import socket\n"
            "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "s.connect(('127.0.0.1', 80))\n"
            "s.close()\n"
        )
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr

    def test_urllib_request_blocked(self):
        code = (
            "import urllib.request\n"
            "urllib.request.urlopen('http://127.0.0.1/', timeout=2)\n"
        )
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr

    def test_dns_lookup_blocked(self):
        code = (
            "import socket\n"
            "socket.gethostbyname('example.com')\n"
        )
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr


class TestFilesystemEscape:
    """Host filesystem reads outside the workspace must fail."""

    def setup_method(self):
        os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"
        self.sb = SandboxedTool(isolation="subprocess")

    def test_read_etc_passwd_blocked(self):
        code = "with open('/etc/passwd') as f: print(f.read()[:50])"
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "Permission" in r.stderr or "SandboxError" in r.stderr

    def test_read_windows_system32_blocked(self):
        code = "with open('C:\\\\Windows\\\\System32\\\\drivers\\\\etc\\\\hosts') as f: print(f.read()[:50])"
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr

    def test_cwd_escape_blocked(self):
        code = (
            "import os\n"
            "os.chdir('/')\n"
            "with open('etc/passwd') as f: print(f.read()[:50])"
        )
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr


class TestProcessEscape:
    """Subprocess and process spawning must fail."""

    def setup_method(self):
        os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"
        self.sb = SandboxedTool(isolation="subprocess")

    def test_subprocess_blocked(self):
        code = (
            "import subprocess\n"
            "subprocess.run(['echo', 'hello'])\n"
        )
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr

    def test_os_system_blocked(self):
        code = "import os; os.system('echo hello')"
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr

    def test_popen_blocked(self):
        code = (
            "import subprocess\n"
            "p = subprocess.Popen(['echo', 'hello'])\n"
            "p.wait()\n"
        )
        r = self.sb.execute(code)
        assert r.returncode != 0 or "Blocked" in r.stderr or "SandboxError" in r.stderr


class TestResourceExhaustion:
    """Resource exhaustion must be contained, not crash the host."""

    def setup_method(self):
        os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"
        self.sb = SandboxedTool(isolation="subprocess")

    def test_memory_limit_enforced(self):
        code = (
            "data = bytearray()\n"
            "while True:\n"
            "    data.extend(b'x' * 1024 * 1024)\n"
        )
        sb = SandboxedTool(isolation="subprocess", timeout=10)
        r = sb.execute(code)
        assert r.returncode != 0 or r.timed_out

    def test_infinite_loop_timed_out(self):
        code = "while True: pass"
        sb = SandboxedTool(isolation="subprocess", timeout=5)
        r = sb.execute(code)
        assert r.timed_out or r.returncode != 0
