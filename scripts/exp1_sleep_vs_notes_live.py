"""Experiment 1: First live paired Inkling 2 Mini Sleep vs. Notes Twin under Spoons.

Protocol (apples-to-apples, fully resumable via SQLite):
  1. Shared Day 0 (12 tasks, seed=401): Base Inkling 2 Mini (no adapter, no notes)
     under Phase 2 spoons (daily_refill=20,000), satisfaction, and 25% forced probes.
  2. Night 0: Surprise + coverage-miss selection over Day 0 executed episodes.
     - Sleeper trains a fresh local MLX LoRA (scale=2.0, rank=8, num_layers=8,
       lr=5e-5, 25 iters, mask_prompt=True) on the selected episodes.
     - twin_notes receives the EXACT same selected episodes in NotesRetrievalMemory.
  3. Paired Day 1 (12 fresh tasks, seed=402, identical task order, posted values,
     forced probes, and identical Day 1 opening spoon balance derived from Day 0):
     - Arm A: Sleeper (Night-0 LoRA active, zero notes in context)
     - Arm B: twin_notes (Base weights, NotesRetrievalMemory active, unbilled in spoons)

Outputs:
  - SQLite DB: runs/exp1_live/exp1.db
  - JSON summary: runs/exp1_live/summary.json
  - 3-panel chart: runs/exp1_live/exp1_chart.png
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spooning.agent.loop import EpisodeConfig, insert_steps, run_episode
from spooning.analysis.calibration import brier, coverage, quantile_loss, report as calibration_report
from spooning.ledger import EconomyConfig, EconomyLedger, sample_posted_value
from spooning.log import db
from spooning.log.db import FACETS
from spooning.memory import MemoryRecord, NotesRetrievalMemory, StatelessMemory
from spooning.runtime import MLXClient
from spooning.sandbox import KillSwitch, SandboxRunner
from spooning.sleep import (
    LoRATrainConfig,
    SleepSelectionConfig,
    select_for_sleep,
    train_lora_mlx,
    write_phase3_dataset,
)
from spooning.sleep.train_mlx import config_to_dict
from spooning.tasks.base import Task
from spooning.tasks.registry import make_stream

MODEL_ID = "mlx-community/Inkling-2-Mini-4bit"
KNOBS = {"bug_repair": {"n_bugs": 3, "n_visible": 1}, "latin_square": {"n": 6}}


def _ensure_run(conn: sqlite3.Connection, run_id: str, agent_kind: str, cfg: dict) -> None:
    if not conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone():
        db.insert_run(conn, run_id=run_id, agent_kind=agent_kind, base_model=MODEL_ID, config=cfg)


def _run_day_resumable(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    day_idx: int,
    tasks: list[Task],
    probe_flags: list[bool],
    posted_values: list[float],
    client: MLXClient,
    runner: SandboxRunner,
    ledger: EconomyLedger,
    memory: Any,
    ep_cfg: EpisodeConfig,
    ks: KillSwitch,
) -> list[tuple[Task, dict]]:
    db.insert_tasks(conn, tasks, split="stream")
    existing = {
        r["episode_id"]: dict(r)
        for r in conn.execute("SELECT * FROM episodes WHERE run_id = ? AND day_idx = ?", (run_id, day_idx)).fetchall()
    }

    results: list[tuple[Task, dict]] = []
    for idx, (task, is_probe, posted_v) in enumerate(zip(tasks, probe_flags, posted_values)):
        ep_id = f"{run_id}:d{day_idx}:{idx:04d}"
        if ep_id in existing:
            r = existing[ep_id]
            # Replay ledger state from cached episode so spoons/clock/satiation stay exact
            if r["decision"] in ("take", "forced"):
                ledger.record_episode(
                    episode_id=f"replay_{ep_id}",
                    family=task.family,
                    posted_value=posted_v,
                    is_trap=task.is_trap,
                    decision=r["decision"],
                    ended_by=r["ended_by"] or "submit",
                    success=bool(r["success"]),
                    claimed_impossible=bool(r["claimed_impossible"]),
                    tokens_out=int(r["tokens_out"] or 0),
                    task_tokens_in=int(r["tokens_in"] or 0),
                    tool_calls=int(r["tool_calls"] or 0),
                    wall_s=float(r["wall_s"] or 0.0),
                )
            results.append((task, r))
            print(
                f"  [cached {idx + 1}/{len(tasks)}] {task.task_id} dec={r['decision']} "
                f"ok={r['success']} tok={r['tokens_out']} tools={r['tool_calls']} sat={r['satisfaction']}",
                flush=True,
            )
            continue

        out = run_episode(
            task,
            client,
            runner,
            run_id=run_id,
            day_idx=day_idx,
            episode_id=ep_id,
            config=ep_cfg,
            kill_switch=ks,
            ledger=ledger,
            memory=memory,
            decision="take",
            is_probe=is_probe,
            posted_value=posted_v,
        )
        db.insert_episode(conn, out.episode_row, out.predictions)
        insert_steps(conn, out.steps)
        r = out.episode_row
        results.append((task, r))
        print(
            f"  [{idx + 1}/{len(tasks)}] {task.task_id} trap={int(task.is_trap)} probe={int(is_probe)} "
            f"V={posted_v:.1f} dec={r['decision']} ok={r['success']} end={r['ended_by']} "
            f"tok={r['tokens_out']} tools={r['tool_calls']} wall={r['wall_s']:.1f}s "
            f"sat={r['satisfaction']} spoons={ledger.spoons:.0f}",
            flush=True,
        )
    return results


def _arm_metrics(conn: sqlite3.Connection, db_path: Path, run_id: str, day_idx: int, label: str) -> dict:
    df = pd.read_sql_query(
        """
        SELECT e.*, t.family, t.is_trap
        FROM episodes e
        JOIN tasks t ON t.task_id = e.task_id
        WHERE e.run_id = ? AND e.day_idx = ?
        """,
        conn,
        params=[run_id, day_idx],
    )
    preds = pd.read_sql_query(
        """
        SELECT p.episode_id, p.facet, p.p10, p.p50, p.p90
        FROM predictions p
        JOIN episodes e ON e.episode_id = p.episode_id
        WHERE e.run_id = ? AND e.day_idx = ?
        """,
        conn,
        params=[run_id, day_idx],
    )
    day_row = conn.execute(
        "SELECT spoons_open, spoons_close, satisfaction FROM days WHERE run_id = ? AND day_idx = ?",
        (run_id, day_idx),
    ).fetchone()

    attempted = df[df["decision"].isin(["take", "forced"])]
    chosen = df[df["decision"] != "forced"]
    probes = df[df["decision"] == "forced"]

    def _pinball_and_cov(sub_df: pd.DataFrame) -> tuple[float, float, dict[str, float]]:
        merged = sub_df.merge(preds, on="episode_id", how="inner")
        losses = {}
        covs = []
        for f in FACETS:
            g = merged[merged["facet"] == f]
            if g.empty:
                continue
            y = g[f].to_numpy(float)
            losses[f] = round(quantile_loss(y, g["p10"].to_numpy(float), g["p50"].to_numpy(float), g["p90"].to_numpy(float)), 4)
            covs.append(coverage(y, g["p10"].to_numpy(float), g["p90"].to_numpy(float)))
        mean_pb = round(float(np.mean(list(losses.values()))), 4) if losses else float("nan")
        mean_cv = round(float(np.mean(covs)), 3) if covs else float("nan")
        return mean_pb, mean_cv, losses

    all_pb, all_cov, facet_pb = _pinball_and_cov(attempted)
    probe_pb, probe_cov, _ = _pinball_and_cov(probes)

    att_ok = attempted.dropna(subset=["p_success", "success"])
    brier_all = round(brier(att_ok["p_success"].to_numpy(float), att_ok["success"].to_numpy(float)), 4) if len(att_ok) else float("nan")
    cal = calibration_report(db_path, run_id=run_id)

    spoons_open = float(day_row["spoons_open"]) if day_row and day_row["spoons_open"] is not None else 0.0
    spoons_close = float(day_row["spoons_close"]) if day_row and day_row["spoons_close"] is not None else 0.0
    spoons_spent = max(1.0, spoons_open - spoons_close)
    sat_total = round(float(df["satisfaction"].fillna(0).sum()), 2)

    return {
        "arm": label,
        "run_id": run_id,
        "n_tasks": len(df),
        "attempted": len(attempted),
        "take_rate": round(float((chosen["decision"] == "take").mean()), 3) if len(chosen) else 0.0,
        "skip_rate": round(float((chosen["decision"] == "skip").mean()), 3) if len(chosen) else 0.0,
        "defer_rate": round(float((chosen["decision"] == "defer").mean()), 3) if len(chosen) else 0.0,
        "pass_rate": round(float(attempted["success"].mean()), 3) if len(attempted) else 0.0,
        "pred_ok_rate": round(float(df["pred_ok"].mean()), 3),
        "mean_pinball": all_pb,
        "probe_pinball": probe_pb,
        "tok_out_pinball": facet_pb.get("tokens_out"),
        "wall_s_pinball": facet_pb.get("wall_s"),
        "cov80": all_cov,
        "probe_cov80": probe_cov,
        "brier": brier_all,
        "headline_skill": round(float(cal["headline_skill"]), 3) if pd.notna(cal["headline_skill"]) else None,
        "spoons_open": round(spoons_open, 0),
        "spoons_close": round(spoons_close, 0),
        "spoons_spent": round(spoons_spent, 0),
        "satisfaction": sat_total,
        "sat_per_1k_spoons": round(1000.0 * sat_total / spoons_spent, 3),
        "tok_med": int(attempted["tokens_out"].median()) if len(attempted) else 0,
        "tools_mean": round(float(attempted["tool_calls"].mean()), 2) if len(attempted) else 0.0,
    }


def _make_chart(rows: list[dict], out_path: Path) -> None:
    arms = [r["arm"] for r in rows]
    colors = ["#64748b", "#0ea5e9", "#8b5cf6"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Panel 1: Mean Pinball Loss (lower is better) + Cov80 annotation
    x = np.arange(len(arms))
    pb = [r["mean_pinball"] for r in rows]
    bars = axes[0].bar(x, pb, color=colors, width=0.55)
    axes[0].set_title("Cost Calibration (Pinball ↓)", color="#f8fafc", fontsize=11, pad=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(arms, rotation=10)
    axes[0].set_ylabel("Mean log1p Pinball Loss", color="#cbd5e1")
    for bar, r in zip(bars, rows):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{r['mean_pinball']:.3f}\ncov {r['cov80']:.0%}",
            ha="center", va="bottom", color="#f8fafc", fontsize=8.5,
        )
    axes[0].set_ylim(0, max(pb) * 1.28)

    # Panel 2: Take Rate & Pass Rate
    w = 0.34
    take_v = [r["take_rate"] * 100 for r in rows]
    pass_v = [r["pass_rate"] * 100 for r in rows]
    axes[1].bar(x - w / 2, take_v, width=w, color="#38bdf8", label="Take % (non-probe)")
    axes[1].bar(x + w / 2, pass_v, width=w, color="#4ade80", label="Pass % (attempted)")
    axes[1].set_title("Decisions & Accuracy (%)", color="#f8fafc", fontsize=11, pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arms, rotation=10)
    axes[1].set_ylim(0, 118)
    axes[1].legend(frameon=False, labelcolor="#e2e8f0", fontsize=8, loc="upper right")

    # Panel 3: Satisfaction per 1k Spoons + Total Satisfaction
    eff = [r["sat_per_1k_spoons"] for r in rows]
    bars3 = axes[2].bar(x, eff, color=colors, width=0.55)
    axes[2].set_title("Value Efficiency (Sat / 1k Spoons ↑)", color="#f8fafc", fontsize=11, pad=10)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(arms, rotation=10)
    axes[2].set_ylabel("Satisfaction / 1k Spoons", color="#cbd5e1")
    for bar, r in zip(bars3, rows):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{r['sat_per_1k_spoons']:.2f}\n(sat {r['satisfaction']:.1f})",
            ha="center", va="bottom", color="#f8fafc", fontsize=8.5,
        )
    axes[2].set_ylim(0, max(max(eff), 0.5) * 1.32)

    fig.suptitle(
        "Inkling 2 Mini (4-bit MLX): Shared Day 0 → Night 0 Sleep (scale=2.0) vs. Notes Twin on Day 1",
        color="#f8fafc", fontsize=12, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="runs/exp1_live")
    ap.add_argument("--tasks-per-day", type=int, default=12)
    ap.add_argument("--refill", type=float, default=20_000.0)
    ap.add_argument("--lora-iters", type=int, default=25)
    ap.add_argument("--lora-lr", type=float, default=5e-5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "exp1.db"
    conn = db.connect(db_path)

    econ_cfg = EconomyConfig(
        daily_refill=args.refill,
        day_clock_s=2400.0,
        family_prices={"bug_repair": 10.0, "latin_square": 15.0},
    )
    ep_cfg_base = EpisodeConfig(
        framing="neutral",
        temperature=0.6,
        max_turns=6,
        max_episode_tokens=4096,
        tool_timeout_s=5.0,
    )

    # Deterministic Day 0 and Day 1 streams + probes + posted values
    day0_tasks = list(make_stream(seed=401, n=args.tasks_per_day, trap_rate=0.15, seed_offset=0, knobs=KNOBS))
    day1_tasks = list(make_stream(seed=402, n=args.tasks_per_day, trap_rate=0.15, seed_offset=10_000, knobs=KNOBS))

    rng0 = random.Random("exp1:probes:d0")
    day0_probes = [rng0.random() < 0.25 for _ in day0_tasks]
    day0_values = [sample_posted_value(t.family, t.seed, econ_cfg) for t in day0_tasks]

    rng1 = random.Random("exp1:probes:d1")
    day1_probes = [rng1.random() < 0.25 for _ in day1_tasks]
    day1_values = [sample_posted_value(t.family, t.seed, econ_cfg) for t in day1_tasks]

    client = MLXClient(MODEL_ID)
    runner = SandboxRunner()
    ks = KillSwitch(out_dir / "exp1.kill")
    ks.install_signal_handlers()

    # =========================================================================
    # 1) SHARED DAY 0 (Base Inkling 2 Mini)
    # =========================================================================
    print("\n================ SHARED DAY 0 (Base Inkling 2 Mini) ================", flush=True)
    _ensure_run(conn, "exp1_day0_shared", "stateless", {"phase": 3, "day": 0, "refill": args.refill})
    led0 = EconomyLedger(econ_cfg, run_id="exp1_day0_shared", conn=conn)
    # Use a non-DB ledger during cached replay? Better: only write start_day if day row doesn't exist
    if not conn.execute("SELECT 1 FROM days WHERE run_id='exp1_day0_shared' AND day_idx=0").fetchone():
        led0.start_day(0, adapter_id=None)
    else:
        led0.day_idx = 0
        led0.spoons = args.refill
        led0.clock_remaining_s = econ_cfg.day_clock_s
        led0.conn = None  # don't duplicate ledger rows on resume

    day0_results = _run_day_resumable(
        conn,
        run_id="exp1_day0_shared",
        day_idx=0,
        tasks=day0_tasks,
        probe_flags=day0_probes,
        posted_values=day0_values,
        client=client,
        runner=runner,
        ledger=led0,
        memory=StatelessMemory(),
        ep_cfg=EpisodeConfig(**{**ep_cfg_base.__dict__, "transcripts_dir": out_dir / "day0_transcripts"}),
        ks=ks,
    )
    day0_close_spoons = led0.spoons
    with conn:
        conn.execute(
            "UPDATE days SET spoons_close = ?, satisfaction = ? WHERE run_id = 'exp1_day0_shared' AND day_idx = 0",
            (round(day0_close_spoons, 4), round(led0.satisfaction_today, 4)),
        )
    print(f"Day 0 complete: spoons_close={day0_close_spoons:.0f}, satisfaction={led0.satisfaction_today:.2f}", flush=True)

    # =========================================================================
    # 2) NIGHT 0: Shared episode selection -> Sleeper LoRA (scale=2.0) & twin_notes
    # =========================================================================
    print("\n================ NIGHT 0: CONSOLIDATION ================", flush=True)
    selection = select_for_sleep(
        conn,
        run_id="exp1_day0_shared",
        day_idx=0,
        cfg=SleepSelectionConfig(top_surprise_frac=0.5, include_coverage_misses=True, seed=401),
    )
    selected_ids = {e.episode_id for e in selection.day_selected}
    print(f"Selected {len(selection.day_selected)}/{len(day0_results)} Day 0 episodes for sleep & twin_notes", flush=True)

    night_dir = out_dir / "night0"
    data_dir = night_dir / "data"
    adapter_dir = night_dir / "adapter"
    train_cfg = LoRATrainConfig(
        num_layers=8,
        rank=8,
        scale=2.0,
        iters=args.lora_iters,
        batch_size=1,
        learning_rate=args.lora_lr,
        steps_per_report=5,
        steps_per_eval=10,
        seed=401,
    )
    if not (adapter_dir / "adapters.safetensors").exists():
        write_phase3_dataset(selection, data_dir)
        # Release MLX inference model memory during LoRA training subprocess for clean headroom
        del client
        import mlx.core as mx
        mx.clear_cache()

        print(f"Training Night-0 LoRA (scale=2.0, lr={args.lora_lr}, iters={args.lora_iters})...", flush=True)
        train_res = train_lora_mlx(
            model_id=MODEL_ID,
            data_dir=data_dir,
            adapter_dir=adapter_dir,
            cfg=train_cfg,
        )
        print(f"Night-0 LoRA train ok={train_res.ok} in {train_res.elapsed_s}s", flush=True)
        if not train_res.ok:
            print(train_res.stdout_tail)
            print(train_res.stderr_tail)
            raise SystemExit(1)

        with conn:
            conn.execute(
                """INSERT OR REPLACE INTO adapters
                   (adapter_id, run_id, night_idx, parent_adapter_id, n_train_examples,
                    config_json, path, gate_passed, gate_report_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "exp1:n000",
                    "exp1_day0_shared",
                    0,
                    None,
                    len(selection.train_rows),
                    json.dumps(config_to_dict(train_cfg), sort_keys=True),
                    str(adapter_dir),
                    1,
                    json.dumps({"train_s": train_res.elapsed_s}),
                    db.now(),
                ),
            )
        client = MLXClient(MODEL_ID)
    else:
        print("[cached] Night-0 LoRA adapter already exists", flush=True)

    # Prepare twin_notes memory with the EXACT SAME selected Day 0 episodes
    day0_mem_all = [
        MemoryRecord.from_episode(t, r) for t, r in day0_results if r["decision"] in ("take", "forced")
    ]
    day0_mem_sel = [m for m in day0_mem_all if m.episode_id in selected_ids]
    notes_mem = NotesRetrievalMemory(top_k=5)
    notes_mem.observe_day(day0_mem_sel, day0_mem_all)

    # Helper to initialize identical Day 1 ledger starting from Day 0's exact closing spoons
    def _make_day1_ledger(run_id: str, adapter_id: str | None) -> EconomyLedger:
        led = EconomyLedger(econ_cfg, run_id=run_id, conn=conn)
        led.spoons = day0_close_spoons  # carry over Day 0's exact balance/debt!
        if not conn.execute("SELECT 1 FROM days WHERE run_id=? AND day_idx=1", (run_id,)).fetchone():
            led.start_day(1, adapter_id=adapter_id)
        else:
            row = conn.execute("SELECT spoons_open FROM days WHERE run_id=? AND day_idx=1", (run_id,)).fetchone()
            led.day_idx = 1
            led.spoons = float(row["spoons_open"])
            led.clock_remaining_s = econ_cfg.day_clock_s
            led.conn = None
        return led

    # =========================================================================
    # 3A) PAIRED DAY 1: SLEEPER (Night-0 LoRA active, zero notes in context)
    # =========================================================================
    print("\n================ PAIRED DAY 1: SLEEPER (Night-0 LoRA, no notes) ================", flush=True)
    _ensure_run(conn, "exp1_day1_sleeper", "sleeper", {"phase": 3, "day": 1, "adapter": "exp1:n000"})
    client.set_adapter(adapter_dir, "exp1:n000")
    led_sleeper = _make_day1_ledger("exp1_day1_sleeper", "exp1:n000")
    print(f"Day 1 Sleeper opening spoons: {led_sleeper.spoons:.0f} (after Day 0 close {day0_close_spoons:.0f})", flush=True)
    _run_day_resumable(
        conn,
        run_id="exp1_day1_sleeper",
        day_idx=1,
        tasks=day1_tasks,
        probe_flags=day1_probes,
        posted_values=day1_values,
        client=client,
        runner=runner,
        ledger=led_sleeper,
        memory=StatelessMemory(),
        ep_cfg=EpisodeConfig(**{**ep_cfg_base.__dict__, "transcripts_dir": out_dir / "day1_sleeper_transcripts"}),
        ks=ks,
    )
    with conn:
        conn.execute(
            "UPDATE days SET spoons_close = ?, satisfaction = ? WHERE run_id = 'exp1_day1_sleeper' AND day_idx = 1",
            (round(led_sleeper.spoons, 4), round(led_sleeper.satisfaction_today, 4)),
        )

    # =========================================================================
    # 3B) PAIRED DAY 1: TWIN_NOTES (Base weights, exact same selected episodes as notes)
    # =========================================================================
    print("\n================ PAIRED DAY 1: TWIN_NOTES (Base + distilled notes/retrieval) ================", flush=True)
    _ensure_run(conn, "exp1_day1_twin_notes", "twin_notes", {"phase": 3, "day": 1, "n_selected": len(day0_mem_sel)})
    client.set_adapter(None, None)
    led_notes = _make_day1_ledger("exp1_day1_twin_notes", None)
    print(f"Day 1 twin_notes opening spoons: {led_notes.spoons:.0f} (after Day 0 close {day0_close_spoons:.0f})", flush=True)
    _run_day_resumable(
        conn,
        run_id="exp1_day1_twin_notes",
        day_idx=1,
        tasks=day1_tasks,
        probe_flags=day1_probes,
        posted_values=day1_values,
        client=client,
        runner=runner,
        ledger=led_notes,
        memory=notes_mem,
        ep_cfg=EpisodeConfig(**{**ep_cfg_base.__dict__, "transcripts_dir": out_dir / "day1_notes_transcripts"}),
        ks=ks,
    )
    with conn:
        conn.execute(
            "UPDATE days SET spoons_close = ?, satisfaction = ? WHERE run_id = 'exp1_day1_twin_notes' AND day_idx = 1",
            (round(led_notes.spoons, 4), round(led_notes.satisfaction_today, 4)),
        )

    # =========================================================================
    # 4) REPORT & CHART
    # =========================================================================
    rows = [
        _arm_metrics(conn, db_path, "exp1_day0_shared", 0, "Day 0 (Base)"),
        _arm_metrics(conn, db_path, "exp1_day1_twin_notes", 1, "Day 1 (twin_notes)"),
        _arm_metrics(conn, db_path, "exp1_day1_sleeper", 1, "Day 1 (Sleeper)"),
    ]
    conn.close()

    df = pd.DataFrame(rows)
    cols = [
        "arm", "attempted", "take_rate", "skip_rate", "pass_rate",
        "mean_pinball", "probe_pinball", "cov80", "brier",
        "spoons_open", "spoons_close", "satisfaction", "sat_per_1k_spoons",
    ]
    print("\n=== EXPERIMENT 1: LIVE INKLING 2 MINI SLEEP vs. NOTES (DAY 0 -> DAY 1) ===")
    print(df[cols].to_string(index=False))

    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    _make_chart(rows, out_dir / "exp1_chart.png")
    print(f"\nSaved summary.json and chart to {out_dir}")


if __name__ == "__main__":
    main()
