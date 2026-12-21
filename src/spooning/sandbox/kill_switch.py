"""External hard kill switch outside the agent's budget and action space."""

from __future__ import annotations

import os
import signal
from pathlib import Path


class KillSwitchTriggered(RuntimeError):
    """Raised immediately when the external kill switch is tripped."""


class KillSwitch:
    """Checks an external sentinel file and process signals before each step.

    The agent never receives a tool or filesystem write permission that can
    touch ``sentinel_path``. Creating the sentinel file (or sending SIGTERM /
    SIGINT) aborts the run immediately.
    """

    def __init__(self, sentinel_path: str | Path | None = None) -> None:
        self.sentinel_path = Path(sentinel_path) if sentinel_path is not None else None
        self._signaled: str | None = None

    def install_signal_handlers(self) -> None:
        def _handler(signum: int, _frame: object) -> None:
            self._signaled = signal.Signals(signum).name

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, _handler)

    def trip_reason(self) -> str | None:
        if self._signaled is not None:
            return f"signal:{self._signaled}"
        env_flag = os.environ.get("SPOONING_KILL")
        if env_flag and env_flag.lower() not in ("0", "false", ""):
            return "env:SPOONING_KILL"
        if self.sentinel_path is not None and self.sentinel_path.exists():
            return f"file:{self.sentinel_path}"
        return None

    def check(self) -> None:
        reason = self.trip_reason()
        if reason is not None:
            raise KillSwitchTriggered(f"Kill switch triggered ({reason})")
