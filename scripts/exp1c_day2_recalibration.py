"""Experiment 1c: Night 1 recalibration + paired held-out regression gate + Paired Day 2.

Tests the Q9 "moving target" hypothesis directly on top of ``runs/exp1_live/exp1.db``:
1. Night 1 trains a fresh LoRA from base (``exp1:n001_replay``) using:
   - Cost-prediction targets from Day 1's faster Sleeper episodes (``exp1_day1_sleeper_replay``)
     so the self-model recalibrates to its new ~987-token speed.
   - 2:1 concise behavioral replay from cumulative Day 0 + Day 1 successful episodes.
2. Runs a 10-item balanced held-out regression gate (5 bug_repair + 5 latin_square,
   including 2 traps, from ``data/heldout/gate_fast.jsonl``) comparing Base vs. Night 1.
   Base gate results are cached to ``runs/exp1_live/gate_base_10.json``.
3. Runs Paired Day 2 (12 fresh tasks, seed=403) for both:
   - ``exp1_day2_twin_notes`` (NotesRetrievalMemory updated with Day 0 + Day 1 selected episodes)
   - ``exp1_day2_sleeper_replay`` (StatelessMemory + Night 1 adapter if gate passes, else Night 0b)
4. Generates a 3-day trajectory chart (Day 0 -> Day 1 -> Day 2) and ``summary_1c.json``.
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spooning.agent.loop import EpisodeConfig, run_episode
from spooning.gate import GateConfig, GateItemResult, evaluate_gate_scores, load_gate_manifest
from spooning.ledger import EconomyConfig, EconomyLedger, sample_posted_value
from spooning.log import db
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
from spooning.sleep.select import _fetch_executed_episodes
from spooning.sleep.train_mlx import config_to_dict
from spooning.tasks.base import Task
from spooning.tasks.registry import make_stream

from exp1_sleep_vs_notes_live import (
    KNOBS,
    MODEL_ID,
    _arm_metrics,
    _ensure_run,
    _run_day_resumable,
)


def _select_balanced_gate_tasks(manifest_path: Path, per_family: int = 5) -> list[Task]:
    all_tasks = load_gate_manifest(manifest_path)
    bugs = [t for t in all_tasks if t.family == "bug_repair"][:per_family]
    latins = [t for t in all_tasks if t.family == "latin_square"][:per_family]
    return bugs + latins


def _eval_gate_slice(
    tasks: list[Task],
    *,
    client: MLXClient,
    runner: SandboxRunner,
    cache_path: Path,
    label: str,
) -> list[GateItemResult]:
    results: list[GateItemResult] = []
    done_ids: set[str] = set()
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        results = [GateItemResult(**r) for r in raw]
        done_ids = {r.task_id for r in results}
        if len(done_ids) >= len(tasks):
            print(f"[cached] Gate slice '{label}': {len(results)} items from {cache_path.name}", flush=True)
            return results

    ep_cfg = EpisodeConfig(
        framing="neutral",
        temperature=0.6,
        max_turns=6,
        max_episode_tokens=4096,
        tool_timeout_s=5.0,
    )
    print(f"\n--- Running held-out gate slice ({label}, n={len(tasks)}, cached={len(done_ids)}) ---", flush=True)
    for i, task in enumerate(tasks):
        if task.task_id in done_ids:
            continue
        t0 = time.perf_counter()
        res = run_episode(
            task,
            client,
            runner,
            episode_id=f"gate:{label}:{i:02d}",
            run_id=f"gate_{label}",
            day_idx=0,
            ledger=None,
            memory=StatelessMemory(),
            is_probe=True,  # always attempt on held-out gate
            config=ep_cfg,
        )
        ok = bool(res.episode_row["success"])
        pred_ok = bool(res.episode_row["pred_ok"])
        tok = int(res.episode_row["tokens_out"] or 0)
        dt = time.perf_counter() - t0
        results.append(GateItemResult(task_id=task.task_id, success=ok, pred_ok=pred_ok, is_general=False))
        cache_path.write_text(
            json.dumps([r.__dict__ for r in results], indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"  [gate:{label} {i+1:02d}/{len(tasks)}] {task.task_id:28s} trap={int(task.is_trap)} "
            f"ok={int(ok)} pred_ok={int(pred_ok)} tok={tok:4d} wall={dt:.1f}s",
            flush=True,
        )

    return results


def _records_for_run_day(conn: sqlite3.Connection, run_id: str, day_idx: int) -> list[MemoryRecord]:
    sel = select_for_sleep(
        conn,
        run_id=run_id,
        day_idx=day_idx,
        cfg=SleepSelectionConfig(top_surprise_frac=0.5, include_coverage_misses=True, seed=401 + day_idx),
    )
    return [
        MemoryRecord(
            episode_id=e.episode_id,
            family=e.family,
            prompt_snippet=" ".join(e.prompt.split())[:220],
            tokens_out=e.tokens_out,
            tokens_in=e.tokens_in,
            tool_calls=e.tool_calls,
            tool_errors=e.tool_errors,
            turns=e.turns,
            wall_s=e.wall_s,
            success=bool(e.success),
            ended_by=e.ended_by,
            surprise=e.surprise,
        )
        for e in sel.day_selected
    ]


def _make_3day_chart(
    day0: dict,
    d1_notes: dict,
    d1_sleep: dict,
    d2_notes: dict,
    d2_sleep: dict,
    gate_summary: dict,
    out_path: Path,
) -> None:
    days = [0, 1, 2]
    notes_pb = [day0["mean_pinball"], d1_notes["mean_pinball"], d2_notes["mean_pinball"]]
    sleep_pb = [day0["mean_pinball"], d1_sleep["mean_pinball"], d2_sleep["mean_pinball"]]

    notes_eff = [day0["sat_per_1k_spoons"], d1_notes["sat_per_1k_spoons"], d2_notes["sat_per_1k_spoons"]]
    sleep_eff = [day0["sat_per_1k_spoons"], d1_sleep["sat_per_1k_spoons"], d2_sleep["sat_per_1k_spoons"]]

    notes_tok = [day0["tok_med"], d1_notes["tok_med"], d2_notes["tok_med"]]
    sleep_tok = [day0["tok_med"], d1_sleep["tok_med"], d2_sleep["tok_med"]]

    notes_pass = [day0["pass_rate"] * 100, d1_notes["pass_rate"] * 100, d2_notes["pass_rate"] * 100]
    sleep_pass = [day0["pass_rate"] * 100, d1_sleep["pass_rate"] * 100, d2_sleep["pass_rate"] * 100]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        ax.set_xticks(days)
        ax.set_xticklabels(["Day 0\n(Shared Base)", "Day 1\n(After Night 0)", "Day 2\n(After Night 1)"])
        ax.grid(axis="y", color="#334155", alpha=0.5, linestyle="--")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    c_notes = "#38bdf8"
    c_sleep = "#22c55e"

    # Panel 1: Cost Calibration (Pinball ↓)
    axes[0].plot(days, notes_pb, "-o", color=c_notes, linewidth=2.4, markersize=8, label="twin_notes")
    axes[0].plot(days, sleep_pb, "-s", color=c_sleep, linewidth=2.4, markersize=8, label="Sleeper (+ 2:1 replay)")
    for d, nv, sv in zip(days, notes_pb, sleep_pb):
        if d == 0:
            axes[0].annotate(f"{nv:.3f}", (d, nv), textcoords="offset points", xytext=(0, 10), ha="center", color="#f8fafc", fontsize=8.5)
        else:
            axes[0].annotate(f"{nv:.3f}", (d, nv), textcoords="offset points", xytext=(0, -15), ha="center", color=c_notes, fontsize=8.5, fontweight="bold")
            axes[0].annotate(f"{sv:.3f}", (d, sv), textcoords="offset points", xytext=(0, 10), ha="center", color=c_sleep, fontsize=8.5, fontweight="bold")
    axes[0].set_title("Cost Calibration (Pinball Loss ↓)", color="#f8fafc", fontsize=11, pad=10)
    axes[0].set_ylabel("Mean log1p Pinball Loss", color="#cbd5e1")
    axes[0].set_ylim(0, max(notes_pb + sleep_pb) * 1.28)
    axes[0].legend(frameon=False, labelcolor="#e2e8f0", fontsize=8.5, loc="upper right")

    # Panel 2: Value Efficiency (Sat / 1k Spoons ↑)
    axes[1].plot(days, notes_eff, "-o", color=c_notes, linewidth=2.4, markersize=8, label="twin_notes")
    axes[1].plot(days, sleep_eff, "-s", color=c_sleep, linewidth=2.4, markersize=8, label="Sleeper (+ 2:1 replay)")
    for d, nv, sv in zip(days, notes_eff, sleep_eff):
        if d == 0:
            axes[1].annotate(f"{nv:.2f}", (d, nv), textcoords="offset points", xytext=(0, 10), ha="center", color="#f8fafc", fontsize=8.5)
        else:
            off_n = -15 if nv <= sv else 10
            off_s = 10 if sv >= nv else -15
            axes[1].annotate(f"{nv:.2f}", (d, nv), textcoords="offset points", xytext=(0, off_n), ha="center", color=c_notes, fontsize=8.5, fontweight="bold")
            axes[1].annotate(f"{sv:.2f}", (d, sv), textcoords="offset points", xytext=(0, off_s), ha="center", color=c_sleep, fontsize=8.5, fontweight="bold")
    axes[1].set_title("Value Efficiency (Sat / 1k Spoons ↑)", color="#f8fafc", fontsize=11, pad=10)
    axes[1].set_ylabel("Satisfaction / 1k Spoons", color="#cbd5e1")
    axes[1].set_ylim(0, max(notes_eff + sleep_eff) * 1.32)
    axes[1].legend(frameon=False, labelcolor="#e2e8f0", fontsize=8.5, loc="lower right")

    # Panel 3: Median Output Tokens (↓) + Pass Rate labels
    axes[2].plot(days, notes_tok, "-o", color=c_notes, linewidth=2.4, markersize=8, label="twin_notes")
    axes[2].plot(days, sleep_tok, "-s", color=c_sleep, linewidth=2.4, markersize=8, label="Sleeper (+ 2:1 replay)")
    for d, nt, st, npass, spass in zip(days, notes_tok, sleep_tok, notes_pass, sleep_pass):
        if d == 0:
            axes[2].annotate(f"{nt:.0f}t ({npass:.0f}%)", (d, nt), textcoords="offset points", xytext=(0, 10), ha="center", color="#f8fafc", fontsize=8)
        else:
            axes[2].annotate(f"{nt:.0f}t ({npass:.0f}%)", (d, nt), textcoords="offset points", xytext=(0, 10), ha="center", color=c_notes, fontsize=8, fontweight="bold")
            axes[2].annotate(f"{st:.0f}t ({spass:.0f}%)", (d, st), textcoords="offset points", xytext=(0, -16), ha="center", color=c_sleep, fontsize=8, fontweight="bold")
    axes[2].set_title("Solve Conciseness (Med Tokens ↓) & Pass %", color="#f8fafc", fontsize=11, pad=10)
    axes[2].set_ylabel("Median Output Tokens / Task", color="#cbd5e1")
    axes[2].set_ylim(0, max(notes_tok + sleep_tok) * 1.30)
    axes[2].legend(frameon=False, labelcolor="#e2e8f0", fontsize=8.5, loc="upper right")

    g_str = (
        f"Held-out Gate (n={gate_summary['n_items']}): "
        f"Base {gate_summary['base_pass_rate']:.0%} → Night-1 {gate_summary['cand_pass_rate']:.0%} "
        f"(PASS={gate_summary['passed']})"
    )
    fig.suptitle(
        f"Exp 1c — Inkling 2 Mini 3-Day Arc: twin_notes vs. Sleeper (+ 2:1 Replay)\n{g_str}",
        color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    out_dir = Path("runs/exp1_live")
    db_path = out_dir / "exp1.db"
    conn = db.connect(db_path)

    # Verify Day 1 runs exist
    d1_notes_row = conn.execute(
        "SELECT spoons_close FROM days WHERE run_id='exp1_day1_twin_notes' AND day_idx=1"
    ).fetchone()
    d1_sleep_row = conn.execute(
        "SELECT spoons_close FROM days WHERE run_id='exp1_day1_sleeper_replay' AND day_idx=1"
    ).fetchone()
    assert d1_notes_row and d1_sleep_row, "Run exp1 and exp1b first!"
    d1_notes_close = float(d1_notes_row["spoons_close"])
    d1_sleep_close = float(d1_sleep_row["spoons_close"])

    econ_cfg = EconomyConfig(
        daily_refill=20_000.0,
        day_clock_s=2400.0,
        family_prices={"bug_repair": 10.0, "latin_square": 15.0},
    )

    # ------------------------------------------------------------------
    # 1) NIGHT 1 TRAINING (fresh from base on Day 1 predict + Day 0+1 behavioral replay)
    # ------------------------------------------------------------------
    night1_dir = out_dir / "night1"
    data_dir = night1_dir / "data"
    adapter_dir = night1_dir / "adapter"
    train_cfg = LoRATrainConfig(
        num_layers=8,
        rank=8,
        scale=2.0,
        iters=45,
        batch_size=1,
        learning_rate=3e-5,
        max_seq_length=2048,
        steps_per_report=5,
        steps_per_eval=15,
        seed=402,
    )

    if not (adapter_dir / "adapters.safetensors").exists():
        day0_eps = _fetch_executed_episodes(conn, run_id="exp1_day0_shared", max_day_idx=0)
        day1_eps = _fetch_executed_episodes(conn, run_id="exp1_day1_sleeper_replay", max_day_idx=1)
        # Use ALL Day 1 episodes for predict recalibration (top_surprise_frac=1.0) so Night 1
        # calibrates cleanly to the Sleeper's new faster Day 1 speed!
        sel1 = select_for_sleep(
            conn,
            run_id="exp1_day1_sleeper_replay",
            day_idx=1,
            cfg=SleepSelectionConfig(
                top_surprise_frac=1.0,
                include_coverage_misses=True,
                replay_ratio=0.0,  # don't mix slow Day 0 predict targets into fast Day 1 self-model
                valid_frac=0.20,
                seed=402,
            ),
        )
        # Behavioral replay draws from BOTH Day 0 and Day 1 successful episodes (2:1 vs predict rows)
        write_phase3_dataset(
            sel1,
            data_dir,
            include_behavior_replay=True,
            replay_source_episodes=day1_eps + day0_eps,
            uses_native_tools=True,
            behavior_replay_ratio=2.0,
            seed=402,
        )
        n_train = len((data_dir / "train.jsonl").read_text().splitlines())
        n_valid = len((data_dir / "valid.jsonl").read_text().splitlines())
        print(
            f"Training Night-1 LoRA (n_train={n_train}, n_valid={n_valid}, "
            f"scale=2.0, lr=3e-5, iters=45, Day 1 predict + Day 0+1 2:1 replay)...",
            flush=True,
        )
        train_res = train_lora_mlx(
            model_id=MODEL_ID,
            data_dir=data_dir,
            adapter_dir=adapter_dir,
            cfg=train_cfg,
        )
        print(f"Night-1 LoRA train ok={train_res.ok} in {train_res.elapsed_s}s", flush=True)
        if not train_res.ok:
            print(train_res.stdout_tail)
            print(train_res.stderr_tail)
            raise SystemExit(1)
    else:
        print("[cached] Night-1 LoRA adapter already exists", flush=True)

    # ------------------------------------------------------------------
    # 2) HELD-OUT REGRESSION GATE (10 balanced items from data/heldout/gate_fast.jsonl)
    # ------------------------------------------------------------------
    runner = SandboxRunner()
    ks = KillSwitch(out_dir / "exp1c.kill")
    ks.install_signal_handlers()

    gate_tasks = _select_balanced_gate_tasks(Path("data/heldout/gate_fast.jsonl"), per_family=5)
    client = MLXClient(MODEL_ID)

    base_gate = _eval_gate_slice(
        gate_tasks,
        client=client,
        runner=runner,
        cache_path=out_dir / "gate_base_10.json",
        label="base",
    )

    client.set_adapter(adapter_dir, adapter_id="exp1:n001_replay")
    cand_gate = _eval_gate_slice(
        gate_tasks,
        client=client,
        runner=runner,
        cache_path=out_dir / "gate_night1_10.json",
        label="night1",
    )

    gate_dec = evaluate_gate_scores(base_gate, cand_gate, GateConfig())
    print("\n=== NIGHT-1 HELD-OUT REGRESSION GATE ===", flush=True)
    print(json.dumps(gate_dec.to_dict(), indent=2), flush=True)

    with conn:
        conn.execute(
            """INSERT OR REPLACE INTO adapters
               (adapter_id, run_id, night_idx, parent_adapter_id, n_train_examples,
                config_json, path, gate_passed, gate_report_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "exp1:n001_replay",
                "exp1_day1_sleeper_replay",
                2,
                "exp1:n000_replay",
                len((data_dir / "train.jsonl").read_text().splitlines()),
                json.dumps(config_to_dict(train_cfg), sort_keys=True),
                str(adapter_dir),
                int(gate_dec.passed),
                json.dumps(gate_dec.to_dict(), sort_keys=True),
                db.now(),
            ),
        )

    # Decide which adapter Sleeper runs on Day 2 (honor the gate!)
    if gate_dec.passed:
        active_adapter_dir = adapter_dir
        active_adapter_id = "exp1:n001_replay"
    else:
        print("GATE REJECTED Night-1 adapter! Rolling Sleeper back to Night-0b adapter.", flush=True)
        active_adapter_dir = out_dir / "night0b" / "adapter"
        active_adapter_id = "exp1:n000_replay"

    # ------------------------------------------------------------------
    # 3) PAIRED DAY 2 TASKS (12 fresh tasks, seed=403, seed_offset=20_000)
    # ------------------------------------------------------------------
    day2_tasks = list(make_stream(seed=403, n=12, trap_rate=0.15, seed_offset=20_000, knobs=KNOBS))
    rng2 = random.Random("exp1:probes:d2")
    day2_probes = [rng2.random() < 0.25 for _ in day2_tasks]
    day2_values = [sample_posted_value(t.family, t.seed, econ_cfg) for t in day2_tasks]

    # ------------------------------------------------------------------
    # 4) PAIRED DAY 2A: SLEEPER (+ 2:1 REPLAY) — already has adapter loaded if gate passed
    # ------------------------------------------------------------------
    if active_adapter_dir != adapter_dir:
        client.set_adapter(active_adapter_dir, adapter_id=active_adapter_id)
    run_sleep_d2 = "exp1_day2_sleeper_replay"
    _ensure_run(
        conn,
        run_sleep_d2,
        "sleeper",
        {"phase": 3, "day": 2, "adapter": active_adapter_id, "gate_passed": gate_dec.passed},
    )
    led_s = EconomyLedger(econ_cfg, run_id=run_sleep_d2, conn=conn)
    led_s.spoons = d1_sleep_close
    if not conn.execute("SELECT 1 FROM days WHERE run_id=? AND day_idx=2", (run_sleep_d2,)).fetchone():
        led_s.start_day(2, adapter_id=active_adapter_id)
    else:
        row = conn.execute("SELECT spoons_open FROM days WHERE run_id=? AND day_idx=2", (run_sleep_d2,)).fetchone()
        led_s.day_idx = 2
        led_s.spoons = float(row["spoons_open"])
        led_s.clock_remaining_s = econ_cfg.day_clock_s
        led_s.conn = None

    print(
        f"\n================ PAIRED DAY 2: SLEEPER ({active_adapter_id}, open={led_s.spoons:.0f}) ================",
        flush=True,
    )
    _run_day_resumable(
        conn,
        run_id=run_sleep_d2,
        day_idx=2,
        tasks=day2_tasks,
        probe_flags=day2_probes,
        posted_values=day2_values,
        client=client,
        runner=runner,
        ledger=led_s,
        memory=StatelessMemory(),
        ep_cfg=EpisodeConfig(
            framing="neutral",
            temperature=0.6,
            max_turns=6,
            max_episode_tokens=4096,
            tool_timeout_s=5.0,
            transcripts_dir=out_dir / "day2_sleeper_replay_transcripts",
        ),
        ks=ks,
    )
    with conn:
        conn.execute(
            "UPDATE days SET spoons_close = ?, satisfaction = ? WHERE run_id = ? AND day_idx = 2",
            (round(led_s.spoons, 4), round(led_s.satisfaction_today, 4), run_sleep_d2),
        )

    # ------------------------------------------------------------------
    # 5) PAIRED DAY 2B: twin_notes (base weights + cumulative Day 0 & Day 1 notes)
    # ------------------------------------------------------------------
    client.set_adapter(None)
    run_notes_d2 = "exp1_day2_twin_notes"
    _ensure_run(conn, run_notes_d2, "twin_notes", {"phase": 3, "day": 2, "notes_from": ["day0", "day1"]})
    notes_mem = NotesRetrievalMemory(top_k=5)
    d0_recs = _records_for_run_day(conn, "exp1_day0_shared", 0)
    d1_notes_recs = _records_for_run_day(conn, "exp1_day1_twin_notes", 1)
    notes_mem.observe_day(d0_recs, d0_recs)
    notes_mem.observe_day(d1_notes_recs, d1_notes_recs)

    led_n = EconomyLedger(econ_cfg, run_id=run_notes_d2, conn=conn)
    led_n.spoons = d1_notes_close
    if not conn.execute("SELECT 1 FROM days WHERE run_id=? AND day_idx=2", (run_notes_d2,)).fetchone():
        led_n.start_day(2, adapter_id=None)
    else:
        row = conn.execute("SELECT spoons_open FROM days WHERE run_id=? AND day_idx=2", (run_notes_d2,)).fetchone()
        led_n.day_idx = 2
        led_n.spoons = float(row["spoons_open"])
        led_n.clock_remaining_s = econ_cfg.day_clock_s
        led_n.conn = None

    print(
        f"\n================ PAIRED DAY 2: twin_notes (n_notes={len(d0_recs)+len(d1_notes_recs)}, open={led_n.spoons:.0f}) ================",
        flush=True,
    )
    _run_day_resumable(
        conn,
        run_id=run_notes_d2,
        day_idx=2,
        tasks=day2_tasks,
        probe_flags=day2_probes,
        posted_values=day2_values,
        client=client,
        runner=runner,
        ledger=led_n,
        memory=notes_mem,
        ep_cfg=EpisodeConfig(
            framing="neutral",
            temperature=0.6,
            max_turns=6,
            max_episode_tokens=4096,
            tool_timeout_s=5.0,
            transcripts_dir=out_dir / "day2_twin_notes_transcripts",
        ),
        ks=ks,
    )
    with conn:
        conn.execute(
            "UPDATE days SET spoons_close = ?, satisfaction = ? WHERE run_id = ? AND day_idx = 2",
            (round(led_n.spoons, 4), round(led_n.satisfaction_today, 4), run_notes_d2),
        )

    # ------------------------------------------------------------------
    # 6) SUMMARIZE & PLOT FULL 3-DAY ARC
    # ------------------------------------------------------------------
    day0_m = _arm_metrics(conn, db_path, "exp1_day0_shared", 0, "Day 0 (Base)")
    d1_notes_m = _arm_metrics(conn, db_path, "exp1_day1_twin_notes", 1, "Day 1 (twin_notes)")
    d1_sleep_m = _arm_metrics(conn, db_path, "exp1_day1_sleeper_replay", 1, "Day 1 (Sleeper + replay)")
    d2_notes_m = _arm_metrics(conn, db_path, run_notes_d2, 2, "Day 2 (twin_notes)")
    d2_sleep_m = _arm_metrics(conn, db_path, run_sleep_d2, 2, "Day 2 (Sleeper + replay)")
    conn.close()

    rows = [day0_m, d1_notes_m, d1_sleep_m, d2_notes_m, d2_sleep_m]
    df = pd.DataFrame(rows)
    cols = [
        "arm", "attempted", "take_rate", "pass_rate",
        "mean_pinball", "probe_pinball", "cov80", "brier",
        "tok_med", "spoons_open", "spoons_close", "satisfaction", "sat_per_1k_spoons",
    ]
    print("\n=== EXPERIMENT 1c: 3-DAY ARC (DAY 0 -> DAY 1 -> DAY 2) ===")
    print(df[cols].to_string(index=False))

    payload = {
        "gate": gate_dec.to_dict(),
        "active_adapter_day2": active_adapter_id,
        "arms": rows,
    }
    (out_dir / "summary_1c.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _make_3day_chart(
        day0_m,
        d1_notes_m,
        d1_sleep_m,
        d2_notes_m,
        d2_sleep_m,
        gate_dec.to_dict(),
        out_dir / "exp1c_3day_arc.png",
    )
    print(f"\nSaved summary_1c.json and exp1c_3day_arc.png to {out_dir}")


if __name__ == "__main__":
    main()
