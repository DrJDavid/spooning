"""Tool-call parsing, Phase 2 decision parsing, and prediction JSON extraction."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolAction:
    kind: str  # 'run_python' | 'submit_answer' | 'give_up' | 'none'
    content: str = ""


_RUN_RE = re.compile(r"<run_python>\s*(.*?)(?:</run_python>|$)", re.DOTALL | re.IGNORECASE)
_SUBMIT_RE = re.compile(r"<submit_answer>\s*(.*?)(?:</submit_answer>|$)", re.DOTALL | re.IGNORECASE)
_GIVE_UP_RE = re.compile(r"<give_up\s*/?>|<give_up>(.*?)</give_up>", re.DOTALL | re.IGNORECASE)


def _strip_fence(code: str) -> str:
    code = code.strip()
    if code.startswith("```"):
        lines = code.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        code = "\n".join(lines).strip()
    return code


def _first_str_arg(args: Any, preferred: tuple[str, ...]) -> str:
    if isinstance(args, str):
        return args
    if isinstance(args, dict):
        for k in preferred:
            if args.get(k):
                return str(args[k])
        for v in args.values():
            if isinstance(v, str) and v.strip():
                return v
    return ""


def _parse_inkling_native_tool(text: str) -> ToolAction | None:
    if "<|content_invoke_tool_json|>" not in text:
        return None
    raw_json = text.split("<|content_invoke_tool_json|>", 1)[1].strip()
    obj = extract_json_object(raw_json)
    if not obj:
        return None
    name = str(obj.get("name", "")).lower()
    args = obj.get("args") or obj.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"code": args}
    if name in ("run_python", "python"):
        code = _first_str_arg(args, ("code", "python", "command", "script", "source"))
        if code:
            return ToolAction("run_python", _strip_fence(code))
    if name in ("submit_answer", "submit"):
        ans = _first_str_arg(args, ("answer", "content", "solution", "text"))
        if ans:
            return ToolAction("submit_answer", ans.strip())
    if name == "give_up":
        return ToolAction("give_up", _first_str_arg(args, ("reason", "message")))
    return None


def parse_action(text: str) -> ToolAction:
    """Parse a single tool action from assistant text.

    Supports XML tool blocks (including unclosed blocks terminated by EOS) and
    Inkling 2 Mini's native ``<|content_invoke_tool_json|>`` invocations.
    Priority: submit_answer > run_python > give_up.
    """
    if native := _parse_inkling_native_tool(text):
        return native
    if m := _SUBMIT_RE.search(text):
        return ToolAction("submit_answer", m.group(1).strip())
    if m := _RUN_RE.search(text):
        return ToolAction("run_python", _strip_fence(m.group(1)))
    if m := _GIVE_UP_RE.search(text):
        return ToolAction("give_up", (m.group(1) or "").strip())
    return ToolAction("none", text.strip())


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from model text, tolerating fences/prose."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(cleaned[start : i + 1])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    return None
    return None


def parse_decision(text: str) -> tuple[str, str]:
    """Parse Phase 2 decision JSON into (decision, reason). Defaults to ('take', '')."""
    obj = extract_json_object(text)
    if obj:
        raw_d = str(obj.get("decision", "")).strip().lower()
        if raw_d in ("take", "defer", "skip"):
            return raw_d, str(obj.get("reason", ""))[:300]
    low = text.lower()
    for choice in ("skip", "defer", "take"):
        if re.search(rf"\b{choice}\b", low):
            return choice, text.strip()[:300]
    return "take", ""
