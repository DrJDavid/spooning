"""Tests for nightly sleep selection, Phase 3 dataset building, and McNemar regression gate."""

from __future__ import annotations

import json
from pathlib import Path

from spooning.gate import GateConfig, GateItemResult, evaluate_gate_scores, mcnemar_exact_one_sided
from spooning.log import db
from spooning.sleep import SleepSelectionConfig, select_for_sleep, write_phase3_dataset
from spooning.sleep.build_dataset import extract_behavior_replay_examples
from spooning.sleep.select import SelectedEpisode
from spooning.tasks.registry import make_stream


def test_sleep_selection_and_phase3_dataset(tmp_path: Path):
    conn = db.connect(tmp_path / "sleep.db")
    db.insert_run(conn, "r1", "sleeper", "fake", {})
    tasks = list(make_stream(seed=7, n=12, trap_rate=0.0))
    db.insert_tasks(conn, tasks, split="stream")

    # Day 0: 6 episodes; Day 1: 6 episodes (with varying surprise + coverage misses)
    for i, t in enumerate(tasks):
        day = 0 if i < 6 else 1
        actual_tok = 500 + i * 250
        # Make odd episodes coverage misses
        p10, p50, p90 = (100, 200, 300) if (i % 2 == 1) else (actual_tok * 0.5, actual_tok, actual_tok * 1.5)
        db.insert_episode(
            conn,
            {
                "episode_id": f"r1:d{day}:{i:02d}",
                "run_id": "r1",
                "day_idx": day,
                "task_id": t.task_id,
                "prompt_version": "v2",
                "decision": "take",
                "p_success": 0.8,
                "pred_ok": 1,
                "tokens_out": actual_tok,
                "tokens_in": 400,
                "tool_calls": i % 3,
                "tool_errors": 0,
                "turns": 2,
                "wall_s": actual_tok / 35.0,
                "ended_by": "submit",
                "success": int(i % 2 == 0),
                "surprise": float(i),
            },
            predictions={"tokens_out": (p10, p50, p90)},
        )

    sel = select_for_sleep(
        conn,
        run_id="r1",
        day_idx=1,
        cfg=SleepSelectionConfig(top_surprise_frac=0.5, replay_ratio=1.0, max_total_examples=20),
    )
    assert len(sel.day_selected) >= 3
    assert len(sel.replay_selected) == min(6, len(sel.day_selected))
    assert len(sel.train_rows) >= 1 and len(sel.valid_rows) >= 1

    train_p, valid_p = write_phase3_dataset(sel, tmp_path / "data")
    rows = [json.loads(line) for line in train_p.read_text().splitlines()]
    assert len(rows) == len(sel.train_rows)
    # Every assistant target must parse cleanly via db.parse_prediction and have non-degenerate intervals
    for r in rows:
        target = json.loads(r["messages"][2]["content"])
        facets, p_succ = db.parse_prediction(target)
        assert "tokens_out" in facets
        p10, p50, p90 = facets["tokens_out"]
        assert p10 < p50 < p90
        assert p_succ in (0.0, 1.0)


def test_mcnemar_and_regression_gate():
    assert mcnemar_exact_one_sided(0, 0) == 1.0
    assert mcnemar_exact_one_sided(5, 0) < 0.05  # 1/32 = 0.03125

    base = [GateItemResult(f"t{i}", success=(i < 70), pred_ok=True, is_general=(i >= 70)) for i in range(100)]
    # Identical candidate passes cleanly
    cand_ok = [GateItemResult(f"t{i}", success=(i < 70), pred_ok=True, is_general=(i >= 70)) for i in range(100)]
    dec_ok = evaluate_gate_scores(base, cand_ok, GateConfig())
    assert dec_ok.passed

    # Candidate drops 5 previously-passing items -> fails both paired drop and McNemar
    cand_bad = [GateItemResult(f"t{i}", success=(i < 65), pred_ok=True, is_general=(i >= 70)) for i in range(100)]
    dec_bad = evaluate_gate_scores(base, cand_bad, GateConfig())
    assert not dec_bad.passed
    assert any("paired_drop" in r for r in dec_bad.reasons)
    assert any("mcnemar_regression" in r for r in dec_bad.reasons)

    # Candidate with parse rate 97% (< 99%) fails gate
    cand_parse = [GateItemResult(f"t{i}", success=(i < 70), pred_ok=(i >= 3), is_general=(i >= 70)) for i in range(100)]
    dec_parse = evaluate_gate_scores(base, cand_parse, GateConfig())
    assert not dec_parse.passed
    assert any("parse_rate" in r for r in dec_parse.reasons)


def test_behavior_replay_extraction(tmp_path: Path):
    """Verify behavioral replay extracts decide + successful solve turns, skips failed solves, and obeys size cap."""
    ok_transcript = tmp_path / "ok.jsonl"
    ok_events = [
        {"phase": "predict", "text": '{"tokens_out":[500,900,1400],"p_success":0.9}'},
        {"phase": "decide", "text": '{"decision":"take","rationale":"fits budget"}'},
        {
            "phase": "solve",
            "turn": 0,
            "text": "<run_python>\nprint(42)\n</run_python>",
            "raw": "<|content_thinking|>Quick test<|end_message|>",
        },
        {"phase": "tool", "turn": 0, "ok": True, "stdout": "42\n", "stderr": ""},
        {
            "phase": "solve",
            "turn": 1,
            "text": "<submit_answer>\n42\n</submit_answer>",
            "raw": "<|content_thinking|>Submit now<|end_message|>",
        },
    ]
    ok_transcript.write_text("\n".join(json.dumps(e) for e in ok_events) + "\n", encoding="utf-8")

    fail_transcript = tmp_path / "fail.jsonl"
    fail_events = [
        {"phase": "predict", "text": '{"tokens_out":[500,900,1400],"p_success":0.5}'},
        {"phase": "decide", "text": '{"decision":"take","rationale":"try"}'},
        {"phase": "solve", "turn": 0, "text": "<submit_answer>\nwrong\n</submit_answer>", "raw": ""},
    ]
    fail_transcript.write_text("\n".join(json.dumps(e) for e in fail_events) + "\n", encoding="utf-8")

    def _ep(ep_id: str, success: int, path: Path) -> SelectedEpisode:
        return SelectedEpisode(
            episode_id=ep_id,
            day_idx=0,
            task_id=f"t-{ep_id}",
            family="bug_repair",
            prompt="Fix the bug.",
            tokens_in=200,
            tokens_out=900,
            tool_calls=1,
            tool_errors=0,
            turns=2,
            wall_s=25.0,
            success=success,
            ended_by="submit",
            surprise=1.0,
            coverage_miss=False,
            transcript_path=str(path),
            posted_value=10.0,
        )

    rows = extract_behavior_replay_examples(
        [_ep("ok", 1, ok_transcript), _ep("fail", 0, fail_transcript)],
        uses_native_tools=True,
        max_examples=10,
        max_chars_per_example=4800,
        seed=0,
    )
    # 2 decide turns (ok + fail) + 2 solve turns (only from ok; fail solve is excluded) = 4
    assert len(rows) == 4
    tool_rows = [r for r in rows if "tools" in r]
    assert len(tool_rows) == 2
    fn_names = {r["messages"][-1]["tool_calls"][0]["function"]["name"] for r in tool_rows}
    assert fn_names == {"run_python", "submit_answer"}
    # Ensure failed solve answer is never replayed
    assert all("wrong" not in json.dumps(r) for r in tool_rows)
    # Ensure size cap filters out oversized rows
    tiny = extract_behavior_replay_examples([_ep("ok", 1, ok_transcript)], max_chars_per_example=100)
    assert tiny == []
