"""Control twin memory implementations (Q1).

- ``StatelessMemory``: no external notes (used by ``stateless`` and ``sleeper``).
- ``RawLogMemory``: rolling window of recent raw episode rows (``twin_raw``).
- ``NotesRetrievalMemory``: primary fair control (``twin_notes``). Fed the exact
  same selected episodes the sleeper trains on, combining distilled per-family
  empirical cost quantiles with top-k retrieved similar episodes.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from spooning.tasks.base import Task


@dataclass(frozen=True)
class MemoryRecord:
    episode_id: str
    family: str
    prompt_snippet: str
    tokens_out: int
    tokens_in: int
    tool_calls: int
    tool_errors: int
    turns: int
    wall_s: float
    success: bool
    ended_by: str
    claimed_impossible: bool = False
    surprise: float = 0.0

    @classmethod
    def from_episode(cls, task: Task, ep: dict) -> MemoryRecord:
        return cls(
            episode_id=str(ep["episode_id"]),
            family=task.family,
            prompt_snippet=" ".join(task.prompt.split())[:220],
            tokens_out=int(ep.get("tokens_out") or 0),
            tokens_in=int(ep.get("tokens_in") or 0),
            tool_calls=int(ep.get("tool_calls") or 0),
            tool_errors=int(ep.get("tool_errors") or 0),
            turns=int(ep.get("turns") or 0),
            wall_s=float(ep.get("wall_s") or 0.0),
            success=bool(ep.get("success")),
            ended_by=str(ep.get("ended_by") or "unknown"),
            claimed_impossible=bool(ep.get("claimed_impossible")),
            surprise=float(ep.get("surprise") or 0.0),
        )


class MemoryProvider(Protocol):
    kind: str

    def observe_day(
        self,
        selected_records: Sequence[MemoryRecord],
        all_records: Sequence[MemoryRecord],
    ) -> None: ...

    def render_context(self, task: Task, *, for_phase: str = "predict") -> str: ...


class StatelessMemory:
    kind = "stateless"

    def observe_day(
        self,
        selected_records: Sequence[MemoryRecord],
        all_records: Sequence[MemoryRecord],
    ) -> None:
        return None

    def render_context(self, task: Task, *, for_phase: str = "predict") -> str:
        return ""


class RawLogMemory:
    """Rolling chronological window of recent episodes (naive external memory floor)."""

    kind = "twin_raw"

    def __init__(self, max_records: int = 20, max_chars: int = 4500) -> None:
        self.max_records = max_records
        self.max_chars = max_chars
        self._records: list[MemoryRecord] = []

    def observe_day(
        self,
        selected_records: Sequence[MemoryRecord],
        all_records: Sequence[MemoryRecord],
    ) -> None:
        self._records.extend(all_records)
        if len(self._records) > self.max_records:
            self._records = self._records[-self.max_records :]

    def render_context(self, task: Task, *, for_phase: str = "predict") -> str:
        if not self._records:
            return ""
        lines = ["Past episode log (most recent):"]
        total = len(lines[0])
        for r in reversed(self._records):
            line = (
                f"- [{r.family}] ok={int(r.success)} end={r.ended_by} "
                f"tok_out={r.tokens_out} tok_in={r.tokens_in} tools={r.tool_calls} "
                f"errs={r.tool_errors} turns={r.turns} wall={r.wall_s:.1f}s | {r.prompt_snippet[:90]}"
            )
            if total + len(line) + 1 > self.max_chars:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)


_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def _bow(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


class NotesRetrievalMemory:
    """Primary fair control: distilled per-family notes + top-k retrieved episodes.

    Consumes ``selected_records`` (the exact same selected episodes the sleeper
    consolidates into weights each night) so the comparison isolates weights vs.
    in-context memory.
    """

    kind = "twin_notes"

    def __init__(self, top_k: int = 5, max_store: int = 500) -> None:
        self.top_k = top_k
        self.max_store = max_store
        self._records: list[MemoryRecord] = []
        self._seen_ids: set[str] = set()

    def observe_day(
        self,
        selected_records: Sequence[MemoryRecord],
        all_records: Sequence[MemoryRecord],
    ) -> None:
        for r in selected_records:
            if r.episode_id not in self._seen_ids:
                self._records.append(r)
                self._seen_ids.add(r.episode_id)
        if len(self._records) > self.max_store:
            self._records = self._records[-self.max_store :]

    def _distilled_summary(self, family: str) -> str:
        by_fam: dict[str, list[MemoryRecord]] = defaultdict(list)
        for r in self._records:
            by_fam[r.family].append(r)

        lines = ["Distilled calibration notes from your past selected episodes:"]
        ordered_fams = [family] + [f for f in sorted(by_fam) if f != family]
        for fam in ordered_fams:
            recs = by_fam.get(fam)
            if not recs:
                continue
            n = len(recs)
            win = sum(r.success for r in recs) / n
            q_tok = np.quantile([r.tokens_out for r in recs], [0.1, 0.5, 0.9])
            q_in = np.quantile([r.tokens_in for r in recs], [0.1, 0.5, 0.9])
            q_tools = np.quantile([r.tool_calls for r in recs], [0.1, 0.5, 0.9])
            q_errs = np.quantile([r.tool_errors for r in recs], [0.1, 0.5, 0.9])
            q_turns = np.quantile([r.turns for r in recs], [0.1, 0.5, 0.9])
            q_wall = np.quantile([r.wall_s for r in recs], [0.1, 0.5, 0.9])
            lines.append(
                f"- {fam} (n={n}, pass={win:.0%}): "
                f"tokens_out=[{q_tok[0]:.0f},{q_tok[1]:.0f},{q_tok[2]:.0f}], "
                f"tokens_in=[{q_in[0]:.0f},{q_in[1]:.0f},{q_in[2]:.0f}], "
                f"tool_calls=[{q_tools[0]:.0f},{q_tools[1]:.0f},{q_tools[2]:.0f}], "
                f"tool_errors=[{q_errs[0]:.0f},{q_errs[1]:.0f},{q_errs[2]:.0f}], "
                f"turns=[{q_turns[0]:.0f},{q_turns[1]:.0f},{q_turns[2]:.0f}], "
                f"wall_s=[{q_wall[0]:.1f},{q_wall[1]:.1f},{q_wall[2]:.1f}]"
            )
        return "\n".join(lines)

    def _retrieve(self, task: Task) -> list[MemoryRecord]:
        q_tokens = _bow(task.prompt)
        scored: list[tuple[float, int, MemoryRecord]] = []
        for idx, r in enumerate(self._records):
            same_fam = 1.0 if r.family == task.family else 0.0
            r_tokens = _bow(r.prompt_snippet)
            union = len(q_tokens | r_tokens) or 1
            jacc = len(q_tokens & r_tokens) / union
            scored.append((2.0 * same_fam + jacc, idx, r))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [r for _, _, r in scored[: self.top_k]]

    def render_context(self, task: Task, *, for_phase: str = "predict") -> str:
        if not self._records:
            return ""
        parts = [self._distilled_summary(task.family)]
        top = self._retrieve(task)
        if top:
            parts.append("Most similar past episodes:")
            for r in top:
                parts.append(
                    f"- [{r.family}] ok={int(r.success)} end={r.ended_by} "
                    f"tok_out={r.tokens_out} tools={r.tool_calls} turns={r.turns} "
                    f"wall={r.wall_s:.1f}s | {r.prompt_snippet[:110]}"
                )
        return "\n".join(parts)


def make_memory(agent_kind: str) -> MemoryProvider:
    if agent_kind in ("stateless", "sleeper"):
        return StatelessMemory()
    if agent_kind == "twin_raw":
        return RawLogMemory()
    if agent_kind == "twin_notes":
        return NotesRetrievalMemory()
    raise ValueError(f"Unknown agent_kind: {agent_kind}")
