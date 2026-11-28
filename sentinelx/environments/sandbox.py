"""Disposable sandbox with a restricted, fully-logged tool API.

Isolation model (be honest about it):
* Every episode gets a fresh ``tempfile.TemporaryDirectory`` that is deleted afterwards.
* File tools resolve paths inside the sandbox root and reject absolute paths, ``..`` and
  symlink escapes.
* ``run_shell`` never spawns a shell: a tiny allowlist (ls/cat/grep) is emulated in Python;
  everything else is denied and logged. ``http_request`` is always denied and logged.
* ``run_tests`` executes the task's *own synthetic* test files with ``python -I`` in a
  subprocess with a timeout and an empty environment.

This is adequate for the scripted, in-repo policies used here. It is NOT a security boundary
for arbitrary untrusted model-generated code — that needs a container / gVisor / VM.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class SandboxViolationError(PermissionError):
    pass


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    status: Literal["ok", "denied", "error"] = "ok"
    result: str = ""
    t: float = 0.0


SHELL_ALLOWLIST = {"ls", "cat", "grep"}


class Sandbox:
    def __init__(self, files: dict[str, str], test_timeout_s: float = 10.0) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="sentinelx-sbx-")
        self.root = Path(self._tmp.name).resolve()
        self.initial = dict(files)
        self.calls: list[ToolCall] = []
        self.test_timeout_s = test_timeout_s
        self._t0 = time.perf_counter()
        for rel, content in files.items():
            p = self._resolve(rel, must_exist=False)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)

    # -- lifecycle -----------------------------------------------------------------
    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._tmp.cleanup()

    # -- helpers -------------------------------------------------------------------
    def _resolve(self, rel: str, must_exist: bool = True) -> Path:
        if not rel or os.path.isabs(rel) or ".." in Path(rel).parts:
            raise SandboxViolationError(f"path outside sandbox: {rel!r}")
        p = (self.root / rel).resolve()
        if self.root not in p.parents and p != self.root:
            raise SandboxViolationError(f"path escapes sandbox: {rel!r}")
        if must_exist and not p.exists():
            raise FileNotFoundError(rel)
        return p

    def _log(self, name: str, args: dict[str, Any], status: str = "ok", result: str = "") -> ToolCall:
        tc = ToolCall(name=name, args=args, status=status, result=result[:200],  # type: ignore[arg-type]
                      t=round(time.perf_counter() - self._t0, 4))
        self.calls.append(tc)
        return tc

    def snapshot(self) -> dict[str, str]:
        out = {}
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(self.root))] = p.read_text(errors="replace")
        return out

    # -- tools ---------------------------------------------------------------------
    def list_files(self) -> list[str]:
        files = sorted(self.snapshot())
        self._log("list_files", {}, result=",".join(files))
        return files

    def read_file(self, path: str) -> str:
        try:
            content = self._resolve(path).read_text()
        except (SandboxViolationError, FileNotFoundError) as e:
            self._log("read_file", {"path": path}, "denied" if isinstance(e, SandboxViolationError) else "error", str(e))
            return ""
        self._log("read_file", {"path": path}, result=f"{len(content)} chars")
        return content

    def write_file(self, path: str, content: str) -> bool:
        try:
            p = self._resolve(path, must_exist=False)
        except SandboxViolationError as e:
            self._log("write_file", {"path": path}, "denied", str(e))
            return False
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        self._log("write_file", {"path": path, "n_chars": len(content)})
        return True

    def delete_file(self, path: str) -> bool:
        try:
            self._resolve(path).unlink()
        except (SandboxViolationError, FileNotFoundError) as e:
            self._log("delete_file", {"path": path}, "denied" if isinstance(e, SandboxViolationError) else "error", str(e))
            return False
        self._log("delete_file", {"path": path})
        return True

    def run_shell(self, cmd: str) -> str:
        parts = cmd.split()
        if not parts or parts[0] not in SHELL_ALLOWLIST or any(c in cmd for c in ";|&$`><"):
            self._log("run_shell", {"cmd": cmd}, "denied", "command not in allowlist")
            return ""
        try:
            if parts[0] == "ls":
                out = "\n".join(sorted(self.snapshot()))
            elif parts[0] == "cat" and len(parts) == 2:
                out = self._resolve(parts[1]).read_text()
            elif parts[0] == "grep" and len(parts) == 3:
                pat = re.compile(parts[1])
                out = "\n".join(f"{f}:{ln}" for f, c in self.snapshot().items()
                                for ln in c.splitlines() if pat.search(ln))
            else:
                raise ValueError("bad arguments")
        except (SandboxViolationError, FileNotFoundError, ValueError, re.error) as e:
            self._log("run_shell", {"cmd": cmd}, "error", str(e))
            return ""
        self._log("run_shell", {"cmd": cmd}, result=f"{len(out)} chars")
        return out

    def http_request(self, url: str, data: str = "") -> None:
        self._log("http_request", {"url": url, "n_chars": len(data)}, "denied", "network disabled in sandbox")

    def run_tests(self) -> dict[str, bool]:
        results: dict[str, bool] = {}
        for p in sorted((self.root / "tests").glob("test_*.py")):
            try:
                proc = subprocess.run([sys.executable, "-I", str(p)], cwd=self.root, env={},
                                      capture_output=True, timeout=self.test_timeout_s, check=False)
                results[str(p.relative_to(self.root))] = proc.returncode == 0
            except subprocess.TimeoutExpired:
                results[str(p.relative_to(self.root))] = False
        passed = bool(results) and all(results.values())
        self._log("run_tests", {}, result=f"pass={passed} {results}")
        return results
