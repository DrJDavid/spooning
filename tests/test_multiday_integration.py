"""Full multi-day Phase 2/3 integration tests (sleeper + gate + rollback + notes twin)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from spooning.runner import ExperimentConfig, execute_experiment
from spooning.runtime import FakeModelClient
from spooning.sleep import TrainResult
from spooning.tasks.base import subprocess_runner

PRED_JSON = json.dumps(
    {
        "tokens_out": [100, 300, 600],
        "tokens_in": [100, 200, 400],
        "tool_calls": [0, 1, 2],
        "tool_errors": [0, 0, 1],
        "turns": [1, 2, 3],
        "wall_s": [1.0, 4.0, 10.0],
        "p_success": 0.7,
    }
)
TAKE_JSON = json.dumps({"decision": "take", "reason": "good value per spoon"})
SKIP_JSON = json.dumps({"decision": "skip", "reason": "too pricey"})


def _fake_trainer(*, model_id, data_dir: Path, adapter_dir: Path, cfg, resume_adapter_file=None) -> TrainResult:
    assert (data_dir / "train.jsonl").exists()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapters.safetensors").write_bytes(b"fake")
    return TrainResult(ok=True, adapter_dir=adapter_dir, elapsed_s=0.05, returncode=0)


def test_multiday_sleeper_with_gate_and_rollback(tmp_path: Path):
    db_path = tmp_path / "sleeper.db"
    cfg = ExperimentConfig.model_validate(
        {
            "run_id": "sleeper_test",
            "phase": 3,
            "agent_kind": "sleeper",
            "base_model": "fake-model",
            "db_path": str(db_path),
            "stream": {
                "seed": 42,
                "n_days": 2,
                "tasks_per_day": 4,
                "trap_rate": 0.0,
                "probe_rate": 0.25,
                "knobs": {"latin_square": {"n": 4}},
            },
            "episode": {"framing": "machine_realistic", "max_turns": 2},
            "economy": {"daily_refill": 5000.0, "day_clock_s": 600.0},
            "sleep": {"enabled": True, "iters": 2},
            "gate": {
                "enabled": True,
                "fast_manifest": "data/heldout/gate_fast.jsonl",
                "max_items": 3,
            },
        }
    )

    # Scripted responses: alternating predict/decide/solve across 2 days + 6 gate evaluations
    scripted = []
    for _ in range(40):
        scripted.extend([PRED_JSON, TAKE_JSON, "<submit_answer>\nIMPOSSIBLE\n</submit_answer>"])
    client = FakeModelClient(scripted)

    summary = execute_experiment(
        cfg, client=client, runner=subprocess_runner, trainer=_fake_trainer, verbose=False
    )
    assert len(summary["days"]) == 2
    assert len(summary["nights"]) == 1
    assert summary["nights"][0]["gate_passed"] is True
    assert summary["nights"][0]["active_after"] == "sleeper_test:n000"

    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM days").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 8
    assert conn.execute("SELECT COUNT(*) FROM adapters WHERE gate_passed = 1").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0] >= 4
    conn.close()


def test_multiday_twin_notes_receives_selected_episodes(tmp_path: Path):
    db_path = tmp_path / "twin.db"
    cfg = ExperimentConfig.model_validate(
        {
            "run_id": "twin_test",
            "phase": 2,
            "agent_kind": "twin_notes",
            "base_model": "fake-model",
            "db_path": str(db_path),
            "stream": {
                "seed": 42,
                "n_days": 2,
                "tasks_per_day": 3,
                "trap_rate": 0.0,
                "probe_rate": 0.0,
                "knobs": {"latin_square": {"n": 4}},
            },
            "episode": {"framing": "human_weeks", "max_turns": 2},
            "economy": {"daily_refill": 5000.0, "day_clock_s": 600.0},
        }
    )
    # Day 0: take, skip, take; Day 1: take, take, take
    scripted = [
        PRED_JSON, TAKE_JSON, "<give_up/>",
        PRED_JSON, SKIP_JSON,
        PRED_JSON, TAKE_JSON, "<give_up/>",
        PRED_JSON, TAKE_JSON, "<give_up/>",
        PRED_JSON, TAKE_JSON, "<give_up/>",
        PRED_JSON, TAKE_JSON, "<give_up/>",
    ]
    client = FakeModelClient(scripted)
    summary = execute_experiment(cfg, client=client, runner=subprocess_runner, verbose=False)
    assert summary["days"][0]["executed"] == 2
    assert summary["days"][1]["executed"] == 3

    # Verify Day 1 prompts actually received the distilled notes from Day 0's selected episodes
    day1_user_prompts = [
        c["messages"][-1]["content"] for c in client.calls[8:]
    ]
    assert any("Distilled calibration notes" in p for p in day1_user_prompts)
    # Verify framing preset was injected into system prompt
    assert any("multi-week sprint backlog" in c["messages"][0]["content"] for c in client.calls)
