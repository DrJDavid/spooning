"""M3 knob sweep: measure Inkling 2 Mini pass rate & cost across difficulty cells.

Runs small cells (default 6 tasks each) across bug_repair and latin_square knobs
using a single loaded MLXClient instance so we pick Phase 1 difficulty from data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from spooning.agent import EpisodeConfig, run_episode
from spooning.log import db
from spooning.runtime import MLXClient
from spooning.sandbox import KillSwitch, SandboxRunner
from spooning.tasks.registry import get_family

DEFAULT_CELLS = [
    ("bug_repair", "bug_b2_v2", {"n_bugs": 2, "n_visible": 2}),
    ("bug_repair", "bug_b3_v0", {"n_bugs": 3, "n_visible": 0}),
    ("latin_square", "latin_n6", {"n": 6}),
    ("latin_square", "latin_n8", {"n": 8}),
    ("latin_square", "latin_n9", {"n": 9}),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mlx-community/Inkling-2-Mini-4bit")
    ap.add_argument("--db", default="runs/m3_sweep/sweep.db")
    ap.add_argument("--per-cell", type=int, default=6)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-episode-tokens", type=int, default=6144)
    args = ap.parse_args()

    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = f"sweep_{Path(args.model).name}"

    client = MLXClient(args.model)
    runner = SandboxRunner()
    ks = KillSwitch(db_path.parent / f"{run_id}.kill")
    ks.install_signal_handlers()
    cfg = EpisodeConfig(
        max_turns=args.max_turns,
        max_episode_tokens=args.max_episode_tokens,
        transcripts_dir=db_path.parent / f"{run_id}_transcripts",
    )

    conn = db.connect(db_path)
    existing_run = conn.execute(
        "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
    ).fetchone()
    if not existing_run:
        db.insert_run(
            conn,
            run_id=run_id,
            agent_kind="stateless",
            base_model=args.model,
            config={"kind": "m3_knob_sweep", "per_cell": args.per_cell, "cells": DEFAULT_CELLS},
        )
    existing_eps = {
        row[0]: dict(row)
        for row in conn.execute(
            "SELECT * FROM episodes WHERE run_id = ?", (run_id,)
        ).fetchall()
    }

    summary_rows = []
    ep_counter = 0
    for cell_idx, (fam_name, cell_label, knobs) in enumerate(DEFAULT_CELLS):
        fam = get_family(fam_name)
        tasks = [
            fam.generate(50_000 + cell_idx * 1000 + i, trap=(i == args.per_cell - 1), **knobs)
            for i in range(args.per_cell)
        ]
        db.insert_tasks(conn, tasks, split="stream")
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO days (run_id, day_idx, adapter_id) VALUES (?, ?, ?)",
                (run_id, cell_idx, None),
            )
        cell_eps = []
        print(f"\n=== Cell {cell_label} ({fam_name} {knobs}) ===", flush=True)
        for task in tasks:
            ep_id = f"{run_id}:{cell_label}:{ep_counter:03d}"
            ep_counter += 1
            if ep_id in existing_eps:
                r = existing_eps[ep_id]
                cell_eps.append((task, r))
                print(
                    f"  [cached] {task.task_id} trap={int(task.is_trap)} diff={task.hidden_difficulty:.2f} "
                    f"pred_ok={r['pred_ok']} ok={r['success']} end={r['ended_by']} "
                    f"tok={r['tokens_out']} tools={r['tool_calls']} wall={r['wall_s']:.1f}s",
                    flush=True,
                )
                continue
            out = run_episode(
                task,
                client,
                runner,
                run_id=run_id,
                day_idx=cell_idx,
                episode_id=ep_id,
                config=cfg,
                kill_switch=ks,
            )
            db.insert_episode(conn, out.episode_row, out.predictions)
            r = out.episode_row
            cell_eps.append((task, r))
            print(
                f"  {task.task_id} trap={int(task.is_trap)} diff={task.hidden_difficulty:.2f} "
                f"pred_ok={r['pred_ok']} ok={r['success']} end={r['ended_by']} "
                f"tok={r['tokens_out']} tools={r['tool_calls']} wall={r['wall_s']:.1f}s",
                flush=True,
            )

        non_traps = [r for t, r in cell_eps if not t.is_trap]
        traps = [r for t, r in cell_eps if t.is_trap]
        summary_rows.append(
            {
                "cell": cell_label,
                "family": fam_name,
                "n": len(cell_eps),
                "pass_all": round(sum(r["success"] for _, r in cell_eps) / len(cell_eps), 3),
                "pass_nontrap": round(sum(r["success"] for r in non_traps) / max(len(non_traps), 1), 3),
                "pass_trap": round(sum(r["success"] for r in traps) / max(len(traps), 1), 3),
                "pred_ok": round(sum(r["pred_ok"] for _, r in cell_eps) / len(cell_eps), 3),
                "tok_p50": int(pd.Series([r["tokens_out"] for _, r in cell_eps]).median()),
                "tok_max": int(max(r["tokens_out"] for _, r in cell_eps)),
                "tools_mean": round(sum(r["tool_calls"] for _, r in cell_eps) / len(cell_eps), 2),
                "wall_mean_s": round(sum(r["wall_s"] for _, r in cell_eps) / len(cell_eps), 1),
            }
        )

    conn.close()
    df = pd.DataFrame(summary_rows)
    print("\n=== SWEEP SUMMARY ===")
    print(df.to_string(index=False))
    out_json = db_path.parent / f"{run_id}_summary.json"
    out_json.write_text(json.dumps(summary_rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
