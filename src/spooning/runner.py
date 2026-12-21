"""Multi-day experiment orchestrator (Phases 1-3: day loop, twins, sleep, regression gate)."""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from spooning.agent.loop import EpisodeConfig, insert_steps, run_episode
from spooning.gate import GateConfig, GateItemResult, evaluate_gate_scores, load_gate_manifest
from spooning.ledger import EconomyConfig, EconomyLedger, sample_posted_value
from spooning.log import db
from spooning.memory import MemoryRecord, make_memory
from spooning.runtime import ModelClient
from spooning.sandbox import KillSwitch
from spooning.sleep import (
    LoRATrainConfig,
    SleepSelectionConfig,
    TrainResult,
    select_for_sleep,
    train_lora_mlx,
    write_phase3_dataset,
)
from spooning.sleep.train_mlx import config_to_dict
from spooning.tasks.base import CodeRunner, Task
from spooning.tasks.registry import make_stream


class StreamSettings(BaseModel):
    seed: int = 1
    n_days: int = 1
    tasks_per_day: int = 40
    trap_rate: float = 0.10
    probe_rate: float = 0.20
    mix: dict[str, float] | None = None
    knobs: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "bug_repair": {"n_bugs": 3, "n_visible": 1},
            "latin_square": {"n": 6},
        }
    )


class EpisodeSettings(BaseModel):
    framing: str = "neutral"
    temperature: float = 0.6
    predict_max_tokens: int = 384
    decide_max_tokens: int = 160
    max_turns: int = 6
    max_tokens_per_turn: int = 2048
    max_episode_tokens: int = 6144
    tool_timeout_s: float = 5.0
    thinking_on_solve: bool = True


class EconomySettings(BaseModel):
    daily_refill: float = 35_000.0
    day_clock_s: float = 2400.0
    balance_cap_mult: float = 2.0
    overdraw_limit_mult: float = 0.5
    debt_penalty_mult: float = 1.5
    refill_floor_mult: float = 0.35
    family_prices: dict[str, float] = Field(
        default_factory=lambda: {"bug_repair": 10.0, "latin_square": 15.0}
    )


class SleepSettings(BaseModel):
    enabled: bool = False
    top_surprise_frac: float = 0.5
    replay_ratio: float = 1.0
    max_total_examples: int = 400
    num_layers: int = 8
    rank: int = 8
    scale: float = 2.0  # alpha / rank = 16 / 8
    iters: int = 120
    learning_rate: float = 1e-4


class GateSettings(BaseModel):
    enabled: bool = False
    fast_manifest: str = "data/heldout/gate_fast.jsonl"
    full_manifest: str = "data/heldout/manifest.jsonl"
    full_every_n_nights: int = 5
    max_items: int | None = None
    max_paired_drop: float = 0.03
    mcnemar_alpha: float = 0.10
    min_parse_rate: float = 0.99


class ExperimentConfig(BaseModel):
    run_id: str
    phase: Literal[1, 2, 3] = 1
    agent_kind: Literal["sleeper", "twin_notes", "twin_raw", "stateless"] = "stateless"
    base_model: str = "mlx-community/Inkling-2-Mini-4bit"
    db_path: str = "runs/experiment.db"
    stream: StreamSettings = Field(default_factory=StreamSettings)
    episode: EpisodeSettings = Field(default_factory=EpisodeSettings)
    economy: EconomySettings = Field(default_factory=EconomySettings)
    sleep: SleepSettings = Field(default_factory=SleepSettings)
    gate: GateSettings = Field(default_factory=GateSettings)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


TrainerFn = Callable[..., TrainResult]


def _eval_gate_slice(
    tasks: Sequence[Task],
    *,
    client: ModelClient,
    runner: CodeRunner,
    run_id: str,
    day_idx: int,
    label: str,
    ep_cfg: EpisodeConfig,
    kill_switch: KillSwitch,
) -> list[GateItemResult]:
    items: list[GateItemResult] = []
    for i, task in enumerate(tasks):
        out = run_episode(
            task,
            client,
            runner,
            run_id=run_id,
            day_idx=day_idx,
            episode_id=f"{run_id}:gate:{label}:n{day_idx}:{i:03d}",
            config=ep_cfg,
            kill_switch=kill_switch,
            decision="forced",
        )
        r = out.episode_row
        items.append(
            GateItemResult(
                task_id=task.task_id,
                success=bool(r["success"]),
                pred_ok=bool(r["pred_ok"]),
                is_general=False,
            )
        )
    return items


def execute_experiment(
    cfg: ExperimentConfig,
    *,
    client: ModelClient,
    runner: CodeRunner,
    trainer: TrainerFn = train_lora_mlx,
    kill_switch: KillSwitch | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run a full Phase 1, 2, or 3 multi-day experiment and log everything to SQLite."""
    db_path = Path(cfg.db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    run_dir = db_path.parent / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    ks = kill_switch or KillSwitch(run_dir / "run.kill")
    ep_cfg = EpisodeConfig(
        framing=cfg.episode.framing,
        temperature=cfg.episode.temperature,
        predict_max_tokens=cfg.episode.predict_max_tokens,
        decide_max_tokens=cfg.episode.decide_max_tokens,
        max_turns=cfg.episode.max_turns,
        max_tokens_per_turn=cfg.episode.max_tokens_per_turn,
        max_episode_tokens=cfg.episode.max_episode_tokens,
        tool_timeout_s=cfg.episode.tool_timeout_s,
        thinking_on_solve=cfg.episode.thinking_on_solve,
        transcripts_dir=run_dir / "transcripts",
    )

    conn = db.connect(db_path)
    db.insert_run(
        conn,
        run_id=cfg.run_id,
        agent_kind=cfg.agent_kind,
        base_model=cfg.base_model,
        config=cfg.model_dump(),
    )

    econ_cfg = EconomyConfig(
        daily_refill=cfg.economy.daily_refill,
        day_clock_s=cfg.economy.day_clock_s,
        balance_cap_mult=cfg.economy.balance_cap_mult,
        overdraw_limit_mult=cfg.economy.overdraw_limit_mult,
        debt_penalty_mult=cfg.economy.debt_penalty_mult,
        refill_floor_mult=cfg.economy.refill_floor_mult,
        family_prices=dict(cfg.economy.family_prices),
    )
    ledger = EconomyLedger(econ_cfg, run_id=cfg.run_id, conn=conn) if cfg.phase >= 2 else None
    memory = make_memory(cfg.agent_kind)

    active_adapter_path: Path | None = None
    active_adapter_id: str | None = None
    base_gate_cache: dict[str, list[GateItemResult]] = {}
    summary: dict[str, Any] = {"run_id": cfg.run_id, "days": [], "nights": []}

    try:
        for day_idx in range(cfg.stream.n_days):
            ks.check()
            day_tasks = list(
                make_stream(
                    seed=cfg.stream.seed + day_idx,
                    n=cfg.stream.tasks_per_day,
                    mix=cfg.stream.mix,
                    trap_rate=cfg.stream.trap_rate,
                    seed_offset=day_idx * 10_000,
                    knobs=cfg.stream.knobs,
                )
            )
            db.insert_tasks(conn, day_tasks, split="stream")

            if ledger is not None:
                ledger.start_day(day_idx, adapter_id=active_adapter_id)
            else:
                with conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO days (run_id, day_idx, adapter_id) VALUES (?, ?, ?)",
                        (cfg.run_id, day_idx, active_adapter_id),
                    )

            probe_rng = random.Random(f"probes:{cfg.stream.seed}:{day_idx}")
            day_records: list[MemoryRecord] = []
            task_by_ep: dict[str, Task] = {}

            for idx, task in enumerate(day_tasks):
                ep_id = f"{cfg.run_id}:d{day_idx}:{idx:04d}"
                is_probe = (cfg.phase >= 2) and (probe_rng.random() < cfg.stream.probe_rate)
                posted_v = sample_posted_value(task.family, task.seed, econ_cfg) if cfg.phase >= 2 else None

                out = run_episode(
                    task,
                    client,
                    runner,
                    run_id=cfg.run_id,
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
                task_by_ep[ep_id] = task
                if r["decision"] in ("take", "forced"):
                    day_records.append(MemoryRecord.from_episode(task, r))
                if verbose:
                    print(
                        f"[d{day_idx} {idx + 1}/{len(day_tasks)}] {task.task_id} dec={r['decision']} "
                        f"ok={r['success']} tok={r['tokens_out']} sat={r['satisfaction']}",
                        flush=True,
                    )

            if ledger is not None:
                ledger.close_day()

            summary["days"].append(
                {
                    "day_idx": day_idx,
                    "adapter_id": active_adapter_id,
                    "executed": len(day_records),
                    "spoons_close": round(ledger.spoons, 2) if ledger else None,
                    "satisfaction_today": round(ledger.satisfaction_today, 2) if ledger else None,
                }
            )

            # Night step (between days)
            if day_idx >= cfg.stream.n_days - 1:
                continue

            sel_cfg = SleepSelectionConfig(
                top_surprise_frac=cfg.sleep.top_surprise_frac,
                replay_ratio=cfg.sleep.replay_ratio,
                max_total_examples=cfg.sleep.max_total_examples,
                seed=cfg.stream.seed,
            )
            selection = select_for_sleep(conn, run_id=cfg.run_id, day_idx=day_idx, cfg=sel_cfg)
            selected_ids = {e.episode_id for e in selection.day_selected}
            selected_mem_recs = [r for r in day_records if r.episode_id in selected_ids]
            memory.observe_day(selected_mem_recs, day_records)

            if cfg.agent_kind != "sleeper" or cfg.phase < 3 or not cfg.sleep.enabled or not selection.train_rows:
                continue

            night_dir = run_dir / f"night_{day_idx:03d}"
            data_dir = night_dir / "data"
            adapter_dir = night_dir / "adapter"
            write_phase3_dataset(selection, data_dir)

            train_cfg = LoRATrainConfig(
                num_layers=cfg.sleep.num_layers,
                rank=cfg.sleep.rank,
                scale=cfg.sleep.scale,
                iters=cfg.sleep.iters,
                learning_rate=cfg.sleep.learning_rate,
                seed=cfg.stream.seed + day_idx,
            )
            train_res = trainer(
                model_id=cfg.base_model,
                data_dir=data_dir,
                adapter_dir=adapter_dir,
                cfg=train_cfg,
            )

            adapter_id = f"{cfg.run_id}:n{day_idx:03d}"
            gate_passed = int(train_res.ok)
            gate_report: dict[str, Any] = {"train_ok": train_res.ok, "train_s": train_res.elapsed_s}

            if train_res.ok and cfg.gate.enabled:
                use_full = ((day_idx + 1) % cfg.gate.full_every_n_nights == 0)
                manifest_path = Path(cfg.gate.full_manifest if use_full else cfg.gate.fast_manifest)
                gate_tasks = load_gate_manifest(manifest_path, max_items=cfg.gate.max_items)
                manifest_key = f"{manifest_path}:{len(gate_tasks)}"

                if manifest_key not in base_gate_cache:
                    client.set_adapter(None, None)
                    base_gate_cache[manifest_key] = _eval_gate_slice(
                        gate_tasks,
                        client=client,
                        runner=runner,
                        run_id=cfg.run_id,
                        day_idx=day_idx,
                        label="base",
                        ep_cfg=ep_cfg,
                        kill_switch=ks,
                    )

                client.set_adapter(adapter_dir, adapter_id)
                cand_items = _eval_gate_slice(
                    gate_tasks,
                    client=client,
                    runner=runner,
                    run_id=cfg.run_id,
                    day_idx=day_idx,
                    label="cand",
                    ep_cfg=ep_cfg,
                    kill_switch=ks,
                )
                decision = evaluate_gate_scores(
                    base_gate_cache[manifest_key],
                    cand_items,
                    GateConfig(
                        max_paired_drop=cfg.gate.max_paired_drop,
                        mcnemar_alpha=cfg.gate.mcnemar_alpha,
                        min_parse_rate=cfg.gate.min_parse_rate,
                    ),
                )
                gate_passed = int(decision.passed)
                gate_report["gate"] = decision.to_dict()

            with conn:
                conn.execute(
                    """INSERT INTO adapters
                       (adapter_id, run_id, night_idx, parent_adapter_id, n_train_examples,
                        config_json, path, gate_passed, gate_report_json, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        adapter_id,
                        cfg.run_id,
                        day_idx,
                        active_adapter_id,
                        len(selection.train_rows),
                        json.dumps(config_to_dict(train_cfg), sort_keys=True),
                        str(adapter_dir),
                        gate_passed,
                        json.dumps(gate_report, sort_keys=True),
                        db.now(),
                    ),
                )

            if gate_passed:
                active_adapter_path = adapter_dir
                active_adapter_id = adapter_id
                client.set_adapter(active_adapter_path, active_adapter_id)
            else:
                # Roll back to yesterday's self
                client.set_adapter(active_adapter_path, active_adapter_id)

            summary["nights"].append(
                {
                    "night_idx": day_idx,
                    "adapter_id": adapter_id,
                    "n_train": len(selection.train_rows),
                    "gate_passed": bool(gate_passed),
                    "active_after": active_adapter_id,
                }
            )
    finally:
        conn.close()

    return summary
