"""Task stream: families of code-checkable tasks with hidden difficulty."""

from spooning.tasks.base import (
    CodeRunner,
    RunResult,
    Task,
    TaskFamily,
    VerifyResult,
    subprocess_runner,
)
from spooning.tasks.registry import FAMILIES, get_family, make_stream

__all__ = [
    "FAMILIES",
    "CodeRunner",
    "RunResult",
    "Task",
    "TaskFamily",
    "VerifyResult",
    "get_family",
    "make_stream",
    "subprocess_runner",
]
