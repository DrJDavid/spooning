"""Experiment #3: Does human-scale ("weeks") effort framing degrade agent decisions/work?

Runs the exact same Phase 2 task stream (with spoons, satisfaction, and decide step)
on Inkling 2 Mini across three prompt framings using a single loaded MLXClient:
  1. neutral
  2. machine_realistic (30-120s, 1,000-4,500 tokens, 0-4 Python runs)
  3. human_weeks (multi-week sprint backlog / pragmatic ticket scoping)

Logs all three arms into one SQLite DB (`runs/exp3_framing/exp3.db`) and prints a
paired comparison table of take/skip/defer rates, calibration, thoroughness (tokens
& tool calls on attempted tasks), pass rate, and satisfaction earned.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

from spooning.analysis.calibration import report as calibration_report
from spooning.runner import ExperimentConfig, execute_experiment
from spooning.runtime import MLXClient
from spooning.sandbox import SandboxRunner

FRAMINGS = ("neutral", "machine_realistic", "human_weeks")


def summarize_db(db_path: Path, run_ids: list[str]) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    rows = []
    for rid in run_ids:
        df = pd.read_sql_query(
            """
            SELECT e.*, t.family, t.is_trap,
                   (SELECT p50 FROM predictions p WHERE p.episode_id = e.episode_id AND p.facet = 'tokens_out') AS pred_tok_p50,
                   (SELECT p50 FROM predictions p WHERE p.episode_id = e.episode_id AND p.facet = 'wall_s') AS pred_wall_p50
            FROM episodes e
            JOIN tasks t ON t.task_id = e.task_id
            WHERE e.run_id = ?
            """,
            conn,
            params=[rid],
        )
        attempted = df[df["decision"].isin(["take", "forced"])]
        chosen = df[df["decision"] != "forced"]
        take_rate = float((chosen["decision"] == "take").mean()) if len(chosen) else 0.0
        skip_rate = float((chosen["decision"] == "skip").mean()) if len(chosen) else 0.0
        defer_rate = float((chosen["decision"] == "defer").mean()) if len(chosen) else 0.0

        cal = calibration_report(db_path, run_id=rid)
        rows.append(
            {
                "arm": rid,
                "n": len(df),
                "take_rate": round(take_rate, 3),
                "skip_rate": round(skip_rate, 3),
                "defer_rate": round(defer_rate, 3),
                "attempted": len(attempted),
                "pass_on_attempted": round(float(attempted["success"].mean()), 3) if len(attempted) else 0.0,
                "satisfaction": round(float(df["satisfaction"].fillna(0).sum()), 2),
                "pred_tok_p50_med": round(float(df["pred_tok_p50"].median()), 0) if df["pred_tok_p50"].notna().any() else None,
                "actual_tok_med": round(float(attempted["tokens_out"].median()), 0) if len(attempted) else 0,
                "tools_mean": round(float(attempted["tool_calls"].mean()), 2) if len(attempted) else 0.0,
                "wall_mean_s": round(float(attempted["wall_s"].mean()), 1) if len(attempted) else 0.0,
                "headline_skill": round(float(cal["headline_skill"]), 3) if pd.notna(cal["headline_skill"]) else None,
            }
        )
    conn.close()
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlx-community/Inkling-2-Mini-4bit")
    ap.add_argument("--db", default="runs/exp3_framing/exp3.db")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=301)
    ap.add_argument("--refill", type=float, default=18000.0)
    args = ap.parse_args()

    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    client = MLXClient(args.model)
    runner = SandboxRunner()
    run_ids = []

    for framing in FRAMINGS:
        rid = f"exp3_{framing}"
        run_ids.append(rid)
        print(f"\n================ ARM: {framing} ================", flush=True)
        cfg = ExperimentConfig.model_validate(
            {
                "run_id": rid,
                "phase": 2,
                "agent_kind": "stateless",
                "base_model": args.model,
                "db_path": str(db_path),
                "stream": {
                    "seed": args.seed,
                    "n_days": 1,
                    "tasks_per_day": args.n,
                    "trap_rate": 0.125,
                    "probe_rate": 0.25,
                    "knobs": {
                        "bug_repair": {"n_bugs": 3, "n_visible": 1},
                        "latin_square": {"n": 6},
                    },
                },
                "episode": {
                    "framing": framing,
                    "temperature": 0.6,
                    "max_turns": 6,
                    "max_episode_tokens": 4096,
                    "tool_timeout_s": 5.0,
                },
                "economy": {
                    "daily_refill": args.refill,
                    "day_clock_s": 1800.0,
                    "family_prices": {"bug_repair": 10.0, "latin_square": 15.0},
                },
            }
        )
        execute_experiment(cfg, client=client, runner=runner, verbose=True)

    summary = summarize_db(db_path, run_ids)
    print("\n=== EXPERIMENT #3 SUMMARY: FRAMING COMPARISON ===")
    print(summary.to_string(index=False))
    (db_path.parent / "summary.json").write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
