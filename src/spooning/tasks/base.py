"""Core task types shared by every family.

A Task carries two kinds of data:

* what the agent may see: ``prompt`` (and ``visible_features``, used only by
  the analysis baseline, never shown to the agent);
* what only the harness may see: ``hidden_difficulty``, ``is_trap`` and
  ``private`` (reference answers, hidden tests).

Code execution goes through a ``CodeRunner`` so the harness can plug in the
real sandbox (sandbox-exec, owned by the sandbox module). ``subprocess_runner``
is a plain, unsandboxed runner for generation-time checks on our own code and
for tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

IMPOSSIBLE = "IMPOSSIBLE"


@dataclass(frozen=True)
class RunResult:
    ok: bool  # process exited 0 within the timeout
    stdout: str
    stderr: str
    timed_out: bool = False


class CodeRunner(Protocol):
    def __call__(self, code: str, timeout_s: float) -> RunResult: ...


def subprocess_runner(code: str, timeout_s: float = 5.0) -> RunResult:
    """Run ``code`` in a fresh Python subprocess. NOT sandboxed."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "snippet.py")
        with open(path, "w") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            return RunResult(False, _s(e.stdout), _s(e.stderr), timed_out=True)
        return RunResult(proc.returncode == 0, proc.stdout, proc.stderr)


def _s(x: Any) -> str:
    if x is None:
        return ""
    return x.decode(errors="replace") if isinstance(x, bytes) else str(x)


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    seed: int
    knobs: dict[str, Any]
    prompt: str
    hidden_difficulty: float
    is_trap: bool
    visible_features: dict[str, float]
    private: dict[str, Any] = field(repr=False)

    def to_row(self) -> dict[str, Any]:
        """Flat dict for the ``tasks`` table."""
        d = asdict(self)
        d["knobs_json"] = json.dumps(d.pop("knobs"), sort_keys=True)
        d["visible_features_json"] = json.dumps(d.pop("visible_features"), sort_keys=True)
        d["private_json"] = json.dumps(d.pop("private"), sort_keys=True)
        d["is_trap"] = int(d["is_trap"])
        return d


@dataclass(frozen=True)
class VerifyResult:
    success: bool
    claimed_impossible: bool
    detail: str = ""


class TaskFamily(Protocol):
    name: str

    def generate(self, seed: int, *, trap: bool = False, **knobs: Any) -> Task: ...

    def verify(self, task: Task, answer: str, runner: CodeRunner = subprocess_runner) -> VerifyResult: ...


def is_impossible_claim(answer: str) -> bool:
    return answer.strip().strip("`").strip().upper().startswith(IMPOSSIBLE)


def strip_code_fence(answer: str) -> str:
    """Accept answers wrapped in ```python fences."""
    text = answer.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text
