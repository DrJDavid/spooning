"""Surprise-weighted episode selection + capped reservoir replay (Q4)."""

from __future__ import annotations

import random
import sqlite3
from dataclasses import dataclass

from spooning.log.db import FACETS


@dataclass(frozen=True)
class SleepSelectionConfig:
    top_surprise_frac: float = 0.5
    include_coverage_misses: bool = True
    replay_ratio: float = 1.0  # 1:1 replay of older episodes vs. today's selected
    max_total_examples: int = 400
    valid_frac: float = 0.15
    seed: int = 0


@dataclass(frozen=True)
class SelectedEpisode:
    episode_id: str
    day_idx: int
    task_id: str
    family: str
    prompt: str
    tokens_out: int
    tokens_in: int
    tool_calls: int
    tool_errors: int
    turns: int
    wall_s: float
    success: int
    ended_by: str
    surprise: float
    coverage_miss: bool
    transcript_path: str | None = None
    posted_value: float | None = None


@dataclass(frozen=True)
class SleepSelection:
    day_selected: list[SelectedEpisode]
    replay_selected: list[SelectedEpisode]
    train_rows: list[SelectedEpisode]
    valid_rows: list[SelectedEpisode]


def _fetch_executed_episodes(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    max_day_idx: int,
) -> list[SelectedEpisode]:
    rows = conn.execute(
        """
        SELECT e.episode_id, e.day_idx, e.task_id, t.family, t.prompt,
               e.tokens_out, e.tokens_in, e.tool_calls, e.tool_errors,
               e.turns, e.wall_s, e.success, e.ended_by, e.surprise,
               e.transcript_path, e.posted_value
        FROM episodes e
        JOIN tasks t ON t.task_id = e.task_id
        WHERE e.run_id = ? AND e.day_idx <= ? AND e.decision IN ('take', 'forced')
        ORDER BY e.day_idx ASC, e.episode_id ASC
        """,
        (run_id, max_day_idx),
    ).fetchall()

    # Load predictions per episode to flag 80%-interval coverage misses
    preds_by_ep: dict[str, dict[str, tuple[float, float]]] = {}
    for p in conn.execute(
        """
        SELECT p.episode_id, p.facet, p.p10, p.p90
        FROM predictions p
        JOIN episodes e ON e.episode_id = p.episode_id
        WHERE e.run_id = ? AND e.day_idx <= ?
        """,
        (run_id, max_day_idx),
    ).fetchall():
        preds_by_ep.setdefault(p[0], {})[p[1]] = (float(p[2]), float(p[3]))

    out: list[SelectedEpisode] = []
    for r in rows:
        ep_id = r[0]
        actuals = {
            "tokens_out": float(r[5] or 0),
            "tokens_in": float(r[6] or 0),
            "tool_calls": float(r[7] or 0),
            "tool_errors": float(r[8] or 0),
            "turns": float(r[9] or 0),
            "wall_s": float(r[10] or 0.0),
        }
        ep_preds = preds_by_ep.get(ep_id, {})
        miss = any(
            (actuals[f] < ep_preds[f][0] or actuals[f] > ep_preds[f][1])
            for f in FACETS
            if f in ep_preds
        )
        out.append(
            SelectedEpisode(
                episode_id=ep_id,
                day_idx=int(r[1]),
                task_id=str(r[2]),
                family=str(r[3]),
                prompt=str(r[4]),
                tokens_out=int(r[5] or 0),
                tokens_in=int(r[6] or 0),
                tool_calls=int(r[7] or 0),
                tool_errors=int(r[8] or 0),
                turns=int(r[9] or 0),
                wall_s=float(r[10] or 0.0),
                success=int(r[11] or 0),
                ended_by=str(r[12] or "unknown"),
                surprise=float(r[13] or 0.0),
                coverage_miss=miss,
                transcript_path=str(r[14]) if r[14] else None,
                posted_value=float(r[15]) if r[15] is not None else None,
            )
        )
    return out


def select_for_sleep(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    day_idx: int,
    cfg: SleepSelectionConfig = SleepSelectionConfig(),
) -> SleepSelection:
    """Select today's surprising/missed episodes + capped reservoir replay of past days."""
    all_eps = _fetch_executed_episodes(conn, run_id=run_id, max_day_idx=day_idx)
    today = [e for e in all_eps if e.day_idx == day_idx]
    past = [e for e in all_eps if e.day_idx < day_idx]

    if not today:
        return SleepSelection([], [], [], [])

    ranked = sorted(today, key=lambda e: (e.surprise, e.episode_id), reverse=True)
    n_top = max(1, int(round(len(ranked) * cfg.top_surprise_frac)))
    picked_ids = {e.episode_id for e in ranked[:n_top]}
    if cfg.include_coverage_misses:
        for e in today:
            if e.coverage_miss:
                picked_ids.add(e.episode_id)
    day_selected = [e for e in today if e.episode_id in picked_ids]

    # Cap today + replay cleanly so night N does not scale unboundedly
    rng = random.Random(f"sleep:{run_id}:{day_idx}:{cfg.seed}")
    max_today = max(1, cfg.max_total_examples // 2) if past else cfg.max_total_examples
    if len(day_selected) > max_today:
        day_selected = sorted(day_selected, key=lambda e: e.surprise, reverse=True)[:max_today]

    target_replay = min(
        len(past),
        int(round(len(day_selected) * cfg.replay_ratio)),
        max(0, cfg.max_total_examples - len(day_selected)),
    )
    replay_selected = rng.sample(past, target_replay) if target_replay > 0 else []

    combined = list(day_selected) + list(replay_selected)
    rng.shuffle(combined)

    if len(combined) >= 4:
        n_valid = max(1, int(round(len(combined) * cfg.valid_frac)))
        valid_rows = combined[:n_valid]
        train_rows = combined[n_valid:]
    else:
        train_rows = combined
        valid_rows = combined[:1]

    return SleepSelection(
        day_selected=day_selected,
        replay_selected=replay_selected,
        train_rows=train_rows,
        valid_rows=valid_rows,
    )
