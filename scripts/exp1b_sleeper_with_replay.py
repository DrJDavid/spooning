"""Experiment 1b: Test whether adding 2:1 solve/decide behavioral replay to Night 0
cures Exp 1's catastrophic forgetting while preserving self-prediction gains.

Reuses the cached Day 0, Day 1 (twin_notes), and Day 1 (Sleeper no-replay) runs in
``runs/exp1_live/exp1.db`` and adds a 4th paired arm: ``exp1_day1_sleeper_replay``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spooning.agent.loop import EpisodeConfig
from spooning.ledger import EconomyConfig, EconomyLedger, sample_posted_value
from spooning.log import db
from spooning.memory import StatelessMemory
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
from spooning.tasks.registry import make_stream

from exp1_sleep_vs_notes_live import (
    KNOBS,
    MODEL_ID,
    _arm_metrics,
    _ensure_run,
    _run_day_resumable,
)


def _make_4arm_chart(rows: list[dict], out_path: Path) -> None:
    arms = [r["arm"] for r in rows]
    colors = ["#64748b", "#0ea5e9", "#ef4444", "#22c55e"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    x = np.arange(len(arms))

    # Panel 1: Mean Pinball Loss (lower is better)
    pb = [r["mean_pinball"] for r in rows]
    bars = axes[0].bar(x, pb, color=colors, width=0.58)
    axes[0].set_title("Cost Calibration (Pinball ↓)", color="#f8fafc", fontsize=11, pad=10)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(arms, rotation=14, ha="right")
    axes[0].set_ylabel("Mean log1p Pinball Loss", color="#cbd5e1")
    for bar, r in zip(bars, rows):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.012,
            f"{r['mean_pinball']:.3f}\ncov {r['cov80']:.0%}",
            ha="center", va="bottom", color="#f8fafc", fontsize=8,
        )
    axes[0].set_ylim(0, max(pb) * 1.32)

    # Panel 2: Pass Rate & Take Rate
    w = 0.35
    take_v = [r["take_rate"] * 100 for r in rows]
    pass_v = [r["pass_rate"] * 100 for r in rows]
    axes[1].bar(x - w / 2, take_v, width=w, color="#38bdf8", label="Take % (non-probe)")
    axes[1].bar(x + w / 2, pass_v, width=w, color="#4ade80", label="Pass % (attempted)")
    axes[1].set_title("Decisions & Solve Survival (%)", color="#f8fafc", fontsize=11, pad=10)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arms, rotation=14, ha="right")
    axes[1].set_ylim(0, 122)
    axes[1].legend(frameon=False, labelcolor="#e2e8f0", fontsize=8, loc="upper right")

    # Panel 3: Value Efficiency (Sat / 1k Spoons)
    eff = [r["sat_per_1k_spoons"] for r in rows]
    bars3 = axes[2].bar(x, eff, color=colors, width=0.58)
    axes[2].set_title("Value Efficiency (Sat / 1k Spoons ↑)", color="#f8fafc", fontsize=11, pad=10)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(arms, rotation=14, ha="right")
    axes[2].set_ylabel("Satisfaction / 1k Spoons", color="#cbd5e1")
    for bar, r in zip(bars3, rows):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.06,
            f"{r['sat_per_1k_spoons']:.2f}\n(sat {r['satisfaction']:.1f})",
            ha="center", va="bottom", color="#f8fafc", fontsize=8,
        )
    axes[2].set_ylim(0, max(max(eff), 0.5) * 1.32)

    fig.suptitle(
        "Exp 1b — Inkling 2 Mini: Does Behavioral Replay Cure Night-0 Catastrophic Forgetting?",
        color="#f8fafc", fontsize=12, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    out_dir = Path("runs/exp1_live")
    db_path = out_dir / "exp1.db"
    conn = db.connect(db_path)

    day0_row = conn.execute(
        "SELECT spoons_close FROM days WHERE run_id='exp1_day0_shared' AND day_idx=0"
    ).fetchone()
    assert day0_row is not None, "Run exp1_sleep_vs_notes_live.py first!"
    day0_close_spoons = float(day0_row["spoons_close"])

    econ_cfg = EconomyConfig(
        daily_refill=20_000.0,
        day_clock_s=2400.0,
        family_prices={"bug_repair": 10.0, "latin_square": 15.0},
    )
    day1_tasks = list(make_stream(seed=402, n=12, trap_rate=0.15, seed_offset=10_000, knobs=KNOBS))
    rng1 = random.Random("exp1:probes:d1")
    day1_probes = [rng1.random() < 0.25 for _ in day1_tasks]
    day1_values = [sample_posted_value(t.family, t.seed, econ_cfg) for t in day1_tasks]

    # 1) Train Night 0b LoRA with 2:1 solve/decide behavioral replay
    night_dir = out_dir / "night0b"
    data_dir = night_dir / "data"
    adapter_dir = night_dir / "adapter"
    train_cfg = LoRATrainConfig(
        num_layers=8,
        rank=8,
        scale=2.0,
        iters=40,
        batch_size=1,
        learning_rate=3e-5,
        max_seq_length=2048,
        steps_per_report=5,
        steps_per_eval=10,
        seed=401,
    )
    if not (adapter_dir / "adapters.safetensors").exists():
        all_day0 = _fetch_executed_episodes(conn, run_id="exp1_day0_shared", max_day_idx=0)
        sel = select_for_sleep(
            conn,
            run_id="exp1_day0_shared",
            day_idx=0,
            cfg=SleepSelectionConfig(top_surprise_frac=0.5, include_coverage_misses=True, seed=401),
        )
        write_phase3_dataset(
            sel,
            data_dir,
            include_behavior_replay=True,
            replay_source_episodes=all_day0,
            uses_native_tools=True,
            behavior_replay_ratio=2.0,
            seed=401,
        )
        print("Training Night-0b LoRA (scale=2.0, lr=3e-5, iters=40, 2:1 solve/decide replay)...", flush=True)
        train_res = train_lora_mlx(
            model_id=MODEL_ID,
            data_dir=data_dir,
            adapter_dir=adapter_dir,
            cfg=train_cfg,
        )
        print(f"Night-0b LoRA train ok={train_res.ok} in {train_res.elapsed_s}s", flush=True)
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
                    "exp1:n000_replay",
                    "exp1_day0_shared",
                    1,
                    None,
                    len((data_dir / "train.jsonl").read_text().splitlines()),
                    json.dumps(config_to_dict(train_cfg), sort_keys=True),
                    str(adapter_dir),
                    1,
                    json.dumps({"train_s": train_res.elapsed_s, "behavior_replay_ratio": 2.0}),
                    db.now(),
                ),
            )
    else:
        print("[cached] Night-0b LoRA adapter already exists", flush=True)

    # 2) Run Paired Day 1 with Night-0b adapter active (zero notes in context)
    run_id = "exp1_day1_sleeper_replay"
    _ensure_run(conn, run_id, "sleeper", {"phase": 3, "day": 1, "adapter": "exp1:n000_replay", "replay": True})
    client = MLXClient(MODEL_ID, adapter_path=adapter_dir, adapter_id="exp1:n000_replay")
    runner = SandboxRunner()
    ks = KillSwitch(out_dir / "exp1b.kill")
    ks.install_signal_handlers()

    led = EconomyLedger(econ_cfg, run_id=run_id, conn=conn)
    led.spoons = day0_close_spoons
    if not conn.execute("SELECT 1 FROM days WHERE run_id=? AND day_idx=1", (run_id,)).fetchone():
        led.start_day(1, adapter_id="exp1:n000_replay")
    else:
        row = conn.execute("SELECT spoons_open FROM days WHERE run_id=? AND day_idx=1", (run_id,)).fetchone()
        led.day_idx = 1
        led.spoons = float(row["spoons_open"])
        led.clock_remaining_s = econ_cfg.day_clock_s
        led.conn = None

    print(f"\n================ PAIRED DAY 1: SLEEPER + REPLAY (opening spoons={led.spoons:.0f}) ================", flush=True)
    ep_cfg = EpisodeConfig(
        framing="neutral",
        temperature=0.6,
        max_turns=6,
        max_episode_tokens=4096,
        tool_timeout_s=5.0,
        transcripts_dir=out_dir / "day1_sleeper_replay_transcripts",
    )
    _run_day_resumable(
        conn,
        run_id=run_id,
        day_idx=1,
        tasks=day1_tasks,
        probe_flags=day1_probes,
        posted_values=day1_values,
        client=client,
        runner=runner,
        ledger=led,
        memory=StatelessMemory(),
        ep_cfg=ep_cfg,
        ks=ks,
    )
    with conn:
        conn.execute(
            "UPDATE days SET spoons_close = ?, satisfaction = ? WHERE run_id = ? AND day_idx = 1",
            (round(led.spoons, 4), round(led.satisfaction_today, 4), run_id),
        )

    rows = [
        _arm_metrics(conn, db_path, "exp1_day0_shared", 0, "Day 0 (Base)"),
        _arm_metrics(conn, db_path, "exp1_day1_twin_notes", 1, "Day 1 (twin_notes)"),
        _arm_metrics(conn, db_path, "exp1_day1_sleeper", 1, "Day 1 (Sleeper\nno replay)"),
        _arm_metrics(conn, db_path, "exp1_day1_sleeper_replay", 1, "Day 1 (Sleeper\n+ replay)"),
    ]
    conn.close()

    df = pd.DataFrame(rows)
    cols = [
        "arm", "attempted", "take_rate", "pass_rate",
        "mean_pinball", "probe_pinball", "cov80", "brier",
        "spoons_open", "spoons_close", "satisfaction", "sat_per_1k_spoons",
    ]
    print("\n=== EXPERIMENT 1b: 4-ARM COMPARISON (DAY 0 -> DAY 1) ===")
    print(df[cols].to_string(index=False))

    (out_dir / "summary_1b.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    _make_4arm_chart(rows, out_dir / "exp1b_chart.png")
    print(f"\nSaved summary_1b.json and exp1b_chart.png to {out_dir}")


if __name__ == "__main__":
    main()
