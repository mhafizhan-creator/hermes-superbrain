# Copyright (c) 2026 Hybrid AI Load Balancer Contributors
# SPDX-License-Identifier: MIT
"""Tests for the execution sandbox (tool_sandbox)."""
from __future__ import annotations

from superbrain.tool_sandbox import SandboxedTool, SandboxError, _check_ast
import ast
import os


class TestDunderAllowlist:
    def setup_method(self):
        os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"
        self.sb = SandboxedTool(isolation="subprocess")

    def test_name_dunder_allowed(self):
        """`if __name__ == '__main__'` is a safe, common idiom."""
        r = self.sb.execute("if __name__ == '__main__':\n    print('main ok')")
        assert r.returncode == 0, r.stderr
        assert "main ok" in r.stdout

    def test_doc_dunder_allowed(self):
        r = self.sb.execute("print(len('abc'.__doc__ or '') >= 0)")
        assert r.returncode == 0, r.stderr

    def test_class_dunder_still_blocked(self):
        r = self.sb.execute("x = (1).__class__\nprint(x)")
        assert r.returncode != 0
        assert "Blocked dunder" in r.stderr or "SandboxError" in r.stderr

    def test_import_dunder_still_blocked(self):
        r = self.sb.execute("f = open.__class__\nprint(f)")
        assert r.returncode != 0

    def test_subclasses_dunder_still_blocked(self):
        r = self.sb.execute("x = object.__subclasses__()\nprint(len(x))")
        assert r.returncode != 0

    def test_globals_dunder_still_blocked(self):
        r = self.sb.execute("def f(): pass\nprint(f.__globals__)")
        assert r.returncode != 0


class TestSandboxBasics:
    def setup_method(self):
        os.environ["SUPERBRAIN_UNSAFE_NO_CONTAINER"] = "1"
        self.sb = SandboxedTool(isolation="subprocess")

    def test_print(self):
        r = self.sb.execute("print(2 + 2)")
        assert r.returncode == 0
        assert "4" in r.stdout

    def test_blocked_import(self):
        r = self.sb.execute("import subprocess")
        assert r.returncode != 0

    def test_blocked_os(self):
        r = self.sb.execute("import os\nprint(os.listdir('.'))")
        assert r.returncode != 0

    def test_allowed_math(self):
        r = self.sb.execute("import math\nprint(math.sqrt(16))")
        assert r.returncode == 0
        assert "4.0" in r.stdout

    def test_syntax_error_reported(self):
        r = self.sb.execute("def broken(:")
        assert r.returncode != 0
        assert "SyntaxError" in r.stderr

    def test_output_truncation(self):
        sb = SandboxedTool(isolation="subprocess", max_output_chars=100)
        r = sb.execute("print('x' * 5000)")
        assert len(r.stdout) < 6000
        assert "TRUNCATED" in r.stdout
