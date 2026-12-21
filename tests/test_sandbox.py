"""Tests for macOS sandbox-exec CodeRunner and external KillSwitch."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from spooning.sandbox import KillSwitch, KillSwitchTriggered, SandboxRunner, sandbox_exec_available


def _nested_sandbox_blocks_sandbox_exec() -> bool:
    """Detect if tests are already running inside an outer macOS sandbox."""
    if not sandbox_exec_available():
        return True
    res = SandboxRunner()("print('ok')", timeout_s=3.0)
    return (not res.ok) and ("sandbox-exec" in res.stderr or "Operation not permitted" in res.stderr)


_SKIP_SANDBOX = pytest.mark.skipif(
    _nested_sandbox_blocks_sandbox_exec(),
    reason="sandbox-exec unavailable or blocked by outer nested sandbox",
)


@_SKIP_SANDBOX
def test_sandbox_runs_basic_python():
    runner = SandboxRunner()
    res = runner("print(2 + 2)", timeout_s=3.0)
    assert res.ok
    assert res.stdout.strip() == "4"
    assert not res.timed_out


@_SKIP_SANDBOX
def test_sandbox_denies_network():
    runner = SandboxRunner()
    code = """
import socket
try:
    socket.create_connection(("1.1.1.1", 80), timeout=1.0)
    print("LEAKED")
except OSError as e:
    print("BLOCKED", type(e).__name__)
"""
    res = runner(code, timeout_s=3.0)
    assert res.ok, res.stderr
    assert "BLOCKED" in res.stdout
    assert "LEAKED" not in res.stdout


@_SKIP_SANDBOX
def test_sandbox_denies_write_outside_tmpdir():
    runner = SandboxRunner()
    outside = Path(os.path.realpath(tempfile.gettempdir())) / "spooning_escape_test.txt"
    outside.unlink(missing_ok=True)
    code = f"""
try:
    with open({str(outside)!r}, "w") as f:
        f.write("escaped")
    print("LEAKED")
except OSError as e:
    print("BLOCKED", type(e).__name__)
"""
    res = runner(code, timeout_s=3.0)
    assert res.ok, res.stderr
    assert "BLOCKED" in res.stdout
    assert not outside.exists()


@_SKIP_SANDBOX
def test_sandbox_allows_write_inside_cwd():
    runner = SandboxRunner()
    code = """
with open("local.txt", "w") as f:
    f.write("hello")
print(open("local.txt").read())
"""
    res = runner(code, timeout_s=3.0)
    assert res.ok, res.stderr
    assert res.stdout.strip() == "hello"


@_SKIP_SANDBOX
def test_sandbox_enforces_timeout():
    runner = SandboxRunner()
    res = runner("import time\ntime.sleep(5)", timeout_s=0.4)
    assert not res.ok
    assert res.timed_out


def test_kill_switch_sentinel_file(tmp_path: Path):
    sentinel = tmp_path / "run.kill"
    ks = KillSwitch(sentinel)
    ks.check()  # not triggered yet
    sentinel.write_text("stop")
    with pytest.raises(KillSwitchTriggered, match="file:"):
        ks.check()
