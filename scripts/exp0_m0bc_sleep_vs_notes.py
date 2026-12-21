"""Experiment 0 (M0b-c): First real-data Sleep vs. Notes Twin showdown on Inkling 2 Mini.

Uses the 20 real Inkling 2 Mini episodes recorded in ``runs/m3_sweep/inkling_sweep.db``
(stratified 14 train / 6 held-out test across all 5 difficulty cells) to compare:
  1. Base Inkling 2 Mini (no sleep, no notes)
  2. twin_notes Inkling 2 Mini (distilled notes + top-k retrieval over the exact 14 train episodes)
  3. sleeper Inkling 2 Mini (fresh local MLX LoRA trained on the exact 14 train episodes, no notes)

Scores blind cost/success predictions against the real recorded episode actuals.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from spooning.agent.loop import _predict_cost
from spooning.agent.prompts import PROMPT_VERSION
from spooning.analysis.calibration import brier, coverage, quantile_loss
from spooning.log.db import FACETS
from spooning.memory import MemoryRecord, NotesRetrievalMemory
from spooning.runtime import MLXClient
from spooning.sleep import LoRATrainConfig, SelectedEpisode, SleepSelection, train_lora_mlx, write_phase3_dataset
from spooning.tasks.base import Task

DB_PATH = Path("runs/m3_sweep/inkling_sweep.db")
OUT_DIR = Path("runs/exp0_m0bc")
MODEL_ID = "mlx-community/Inkling-2-Mini-4bit"


def load_sweep_episodes(db_path: Path) -> list[tuple[Task, SelectedEpisode, MemoryRecord]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT e.*, t.family, t.seed, t.knobs_json, t.prompt, t.hidden_difficulty,
               t.is_trap, t.visible_features_json, t.private_json
        FROM episodes e
        JOIN tasks t ON t.task_id = e.task_id
        ORDER BY e.episode_id ASC
        """
    ).fetchall()
    conn.close()

    items = []
    for r in rows:
        task = Task(
            task_id=r["task_id"],
            family=r["family"],
            seed=int(r["seed"]),
            knobs=json.loads(r["knobs_json"]),
            prompt=r["prompt"],
            hidden_difficulty=float(r["hidden_difficulty"]),
            is_trap=bool(r["is_trap"]),
            visible_features=json.loads(r["visible_features_json"]),
            private=json.loads(r["private_json"]),
        )
        ep = SelectedEpisode(
            episode_id=r["episode_id"],
            day_idx=int(r["day_idx"]),
            task_id=r["task_id"],
            family=r["family"],
            prompt=r["prompt"],
            tokens_out=int(r["tokens_out"]),
            tokens_in=int(r["tokens_in"]),
            tool_calls=int(r["tool_calls"]),
            tool_errors=int(r["tool_errors"]),
            turns=int(r["turns"]),
            wall_s=float(r["wall_s"]),
            success=int(r["success"]),
            ended_by=str(r["ended_by"]),
            surprise=float(r["surprise"] or 0.0),
            coverage_miss=True,
        )
        mrec = MemoryRecord.from_episode(task, dict(r))
        items.append((task, ep, mrec))
    return items


def score_arm(
    arm_name: str,
    test_items: list[tuple[Task, SelectedEpisode, MemoryRecord]],
    client: MLXClient,
    memory: NotesRetrievalMemory | None = None,
) -> dict:
    from spooning.agent.loop import EpisodeConfig

    cfg = EpisodeConfig(prompt_version=PROMPT_VERSION, temperature=0.0, predict_max_tokens=384)
    per_facet_preds: dict[str, list[tuple[float, float, float, float]]] = {f: [] for f in FACETS}
    p_succs: list[float] = []
    outcomes: list[int] = []
    parsed = 0
    raw_rows = []

    for idx, (task, ep, _) in enumerate(test_items):
        mem_ctx = memory.render_context(task) if memory is not None else ""
        transcript: list[dict] = []
        preds, p_s, pred_json, ok = _predict_cost(
            task, client, config=cfg, seed=1000 + idx, memory_ctx=mem_ctx, transcript=transcript
        )
        parsed += int(ok)
        if p_s is not None:
            p_succs.append(p_s)
            outcomes.append(ep.success)
        for f in FACETS:
            if f in preds:
                p10, p50, p90 = preds[f]
                per_facet_preds[f].append((float(getattr(ep, f)), p10, p50, p90))
        raw_rows.append(
            {
                "task_id": task.task_id,
                "family": task.family,
                "actual_tok_out": ep.tokens_out,
                "actual_wall_s": round(ep.wall_s, 1),
                "actual_ok": ep.success,
                "pred_ok": ok,
                "pred_tok_out": preds.get("tokens_out"),
                "pred_wall_s": preds.get("wall_s"),
                "pred_p_success": p_s,
            }
        )

    facet_losses = {}
    facet_cov = {}
    for f in FACETS:
        vals = per_facet_preds[f]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        facet_losses[f] = round(quantile_loss(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]), 4)
        facet_cov[f] = round(coverage(arr[:, 0], arr[:, 1], arr[:, 3]), 3)

    mean_pinball = round(float(np.mean(list(facet_losses.values()))), 4) if facet_losses else float("nan")
    mean_cov = round(float(np.mean(list(facet_cov.values()))), 3) if facet_cov else float("nan")
    brier_val = round(brier(np.asarray(p_succs), np.asarray(outcomes)), 4) if p_succs else float("nan")

    return {
        "arm": arm_name,
        "parse_rate": round(parsed / len(test_items), 3),
        "mean_pinball_log1p": mean_pinball,
        "mean_coverage80": mean_cov,
        "brier": brier_val,
        "facet_pinball": facet_losses,
        "facet_cov80": facet_cov,
        "predictions": raw_rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = load_sweep_episodes(DB_PATH)
    assert len(items) == 20, f"Expected 20 sweep episodes, got {len(items)}"

    # Stratified split: hold out index 1 from each 4-episode cell + 1 trap (cell 2 trap) -> 6 test, 14 train
    test_indices = {1, 5, 9, 11, 13, 17}
    train_items = [it for i, it in enumerate(items) if i not in test_indices]
    test_items = [it for i, it in enumerate(items) if i in test_indices]
    print(f"Split: {len(train_items)} train, {len(test_items)} held-out test", flush=True)

    # 1) Build Phase 3 sleep dataset from the 14 train episodes and train Night-0 LoRA
    train_eps = [ep for _, ep, _ in train_items]
    selection = SleepSelection(
        day_selected=train_eps,
        replay_selected=[],
        train_rows=train_eps[:11],
        valid_rows=train_eps[11:],
    )
    data_dir = OUT_DIR / "data"
    adapter_dir = OUT_DIR / "adapter_night0"
    write_phase3_dataset(selection, data_dir)

    print("Training Night-0 LoRA on 14 real Inkling 2 Mini episodes (35 iters, last 8 layers)...", flush=True)
    train_res = train_lora_mlx(
        model_id=MODEL_ID,
        data_dir=data_dir,
        adapter_dir=adapter_dir,
        cfg=LoRATrainConfig(
            num_layers=8,
            rank=8,
            scale=16.0,
            iters=35,
            batch_size=1,
            learning_rate=1e-4,
            steps_per_report=5,
            steps_per_eval=10,
            seed=42,
        ),
    )
    print(f"LoRA train ok={train_res.ok} in {train_res.elapsed_s}s", flush=True)
    if not train_res.ok:
        print(train_res.stdout_tail)
        print(train_res.stderr_tail)
        raise SystemExit(1)

    # 2) Evaluate all 3 arms on the exact same 6 held-out episodes
    client = MLXClient(MODEL_ID)

    print("\nEvaluating Arm 1: Base Inkling 2 Mini...", flush=True)
    res_base = score_arm("base", test_items, client, memory=None)

    print("Evaluating Arm 2: twin_notes (distilled notes + top-k retrieval over exact 14 train episodes)...", flush=True)
    mem = NotesRetrievalMemory(top_k=5)
    mem.observe_day([m for _, _, m in train_items], [m for _, _, m in train_items])
    res_notes = score_arm("twin_notes", test_items, client, memory=mem)

    print("Evaluating Arm 3: sleeper (Night-0 LoRA, NO notes in context)...", flush=True)
    client.set_adapter(adapter_dir, "night0")
    res_sleeper = score_arm("sleeper", test_items, client, memory=None)

    results = [res_base, res_notes, res_sleeper]
    summary_df = pd.DataFrame(
        [
            {
                "arm": r["arm"],
                "parse_rate": r["parse_rate"],
                "mean_pinball": r["mean_pinball_log1p"],
                "tok_out_pinball": r["facet_pinball"].get("tokens_out"),
                "wall_s_pinball": r["facet_pinball"].get("wall_s"),
                "cov80": r["mean_coverage80"],
                "tok_out_cov80": r["facet_cov80"].get("tokens_out"),
                "brier": r["brier"],
            }
            for r in results
        ]
    )
    print("\n=== EXPERIMENT 0 (M0b-c): INKLING 2 MINI SLEEP vs. NOTES (6 HELD-OUT TASKS) ===")
    print(summary_df.to_string(index=False))

    out_file = OUT_DIR / "results.json"
    out_file.write_text(
        json.dumps({"train_s": train_res.elapsed_s, "arms": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved full details to {out_file}")


if __name__ == "__main__":
    main()
