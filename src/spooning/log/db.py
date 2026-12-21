"""Thin helpers over the SQLite episode log."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from spooning.tasks.base import Task

SCHEMA = Path(__file__).with_name("schema.sql")
FACETS = ("tokens_out", "tokens_in", "tool_calls", "tool_errors", "turns", "wall_s")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA.read_text())
    return conn


def insert_run(conn: sqlite3.Connection, run_id: str, agent_kind: str, base_model: str,
               config: Mapping[str, Any], base_model_hash: str | None = None) -> None:
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, now(), agent_kind, base_model, base_model_hash, json.dumps(config, sort_keys=True)),
    )
    conn.commit()


def insert_tasks(conn: sqlite3.Connection, tasks: Iterable[Task], split: str = "stream") -> None:
    rows = []
    for t in tasks:
        r = t.to_row()
        rows.append((r["task_id"], r["family"], r["seed"], split, r["knobs_json"], r["prompt"],
                     r["hidden_difficulty"], r["is_trap"], r["visible_features_json"], r["private_json"]))
    conn.executemany("INSERT OR IGNORE INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()


def parse_prediction(raw: Mapping[str, Any]) -> tuple[dict[str, tuple[float, float, float]], float | None]:
    """Validate nested-array predictions: {"tokens_out": [p10, p50, p90], ..., "p_success": 0.7}.

    Quantiles are sorted, so a model that swaps p10/p90 is not punished for
    formatting, and missing facets are dropped. Raises ValueError if nothing
    usable is present.
    """
    facets: dict[str, tuple[float, float, float]] = {}
    for f in FACETS:
        v = raw.get(f)
        if isinstance(v, (list, tuple)) and len(v) == 3:
            try:
                q = sorted(float(x) for x in v)
            except (TypeError, ValueError):
                continue
            if all(x >= 0 for x in q):
                facets[f] = (q[0], q[1], q[2])
    p = raw.get("p_success")
    p_success = None
    if isinstance(p, (int, float)) and 0 <= p <= 1:
        p_success = float(p)
    if not facets and p_success is None:
        raise ValueError("no usable prediction")
    return facets, p_success


def insert_episode(conn: sqlite3.Connection, episode: Mapping[str, Any],
                   predictions: Mapping[str, tuple[float, float, float]] | None = None) -> None:
    """Insert one episode row plus its per-facet predictions.

    ``episode`` uses column names from the ``episodes`` table; ``created_at``
    defaults to now.
    """
    row = dict(episode)
    row.setdefault("created_at", now())
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    with conn:
        conn.execute(f"INSERT INTO episodes ({cols}) VALUES ({marks})", tuple(row.values()))
        for facet, (p10, p50, p90) in (predictions or {}).items():
            conn.execute(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
                (row["episode_id"], facet, p10, p50, p90),
            )
