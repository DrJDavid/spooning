"""macOS ``sandbox-exec`` CodeRunner implementation.

Executes untrusted agent-generated Python snippets in a fresh subprocess with:
- network access completely denied (``(deny network*)``);
- filesystem writes denied everywhere except a fresh per-call temp dir;
- isolated Python mode (``-I``), minimal environment, CPU & file-size rlimits;
- hard wall-clock timeout killing the entire child process group.
"""

from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass

from spooning.tasks.base import RunResult

_SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_MAX_OUTPUT_CHARS = 65_536


def sandbox_exec_available() -> bool:
    return sys.platform == "darwin" and shutil.which(_SANDBOX_EXEC) is not None


def _escape_sbpl(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def _build_profile(real_tmp: str) -> str:
    esc = _escape_sbpl(real_tmp)
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network*)\n"
        "(deny file-write*)\n"
        f'(allow file-write* (subpath "{esc}"))\n'
        '(allow file-write* (literal "/dev/null"))\n'
    )


def _rlimit_prelude(cpu_s: int, max_fsize_bytes: int) -> str:
    return (
        "import resource as _r\n"
        f"_r.setrlimit(_r.RLIMIT_CPU, ({cpu_s}, {cpu_s}))\n"
        f"_r.setrlimit(_r.RLIMIT_FSIZE, ({max_fsize_bytes}, {max_fsize_bytes}))\n"
        "del _r\n"
    )


def _trunc(s: str | bytes | None, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if s is None:
        return ""
    if isinstance(s, bytes):
        s = s.decode(errors="replace")
    if len(s) <= limit:
        return s
    return s[:limit] + f"\n... [truncated {len(s) - limit} chars]"


@dataclass(frozen=True)
class SandboxRunner:
    """``CodeRunner`` backed by macOS ``sandbox-exec``."""

    max_fsize_bytes: int = 16 * 1024 * 1024
    max_output_chars: int = _MAX_OUTPUT_CHARS
    require_sandbox: bool = True

    def __call__(self, code: str, timeout_s: float = 5.0) -> RunResult:
        if not sandbox_exec_available():
            if self.require_sandbox:
                raise RuntimeError(
                    "macOS sandbox-exec is required but unavailable on this host."
                )
            cmd_prefix: list[str] = []
        else:
            cmd_prefix = []  # populated per-call with real_tmp profile

        with tempfile.TemporaryDirectory(prefix="spooning_sb_") as tmp:
            real_tmp = os.path.realpath(tmp)
            script_path = os.path.join(real_tmp, "snippet.py")
            cpu_limit = max(1, int(math.ceil(timeout_s)) + 1)
            wrapped = _rlimit_prelude(cpu_limit, self.max_fsize_bytes) + code
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(wrapped)

            if sandbox_exec_available():
                profile = _build_profile(real_tmp)
                cmd_prefix = [_SANDBOX_EXEC, "-p", profile]

            cmd = [*cmd_prefix, sys.executable, "-I", script_path]
            env = {
                "PATH": "/usr/bin:/bin",
                "TMPDIR": real_tmp,
                "HOME": real_tmp,
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=real_tmp,
                env=env,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
                return RunResult(
                    ok=False,
                    stdout=_trunc(stdout, self.max_output_chars),
                    stderr=_trunc(stderr, self.max_output_chars),
                    timed_out=True,
                )

            return RunResult(
                ok=proc.returncode == 0,
                stdout=_trunc(stdout, self.max_output_chars),
                stderr=_trunc(stderr, self.max_output_chars),
                timed_out=False,
            )
