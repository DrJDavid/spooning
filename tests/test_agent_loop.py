"""End-to-end tests for the Phase 1 agent loop, tool parsing, and SQLite logging."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spooning.agent import EpisodeConfig, parse_action, run_phase1
from spooning.analysis.calibration import report as calibration_report
from spooning.log import db
from spooning.runtime import FakeModelClient
from spooning.sandbox import KillSwitch, KillSwitchTriggered
from spooning.tasks.base import subprocess_runner
from spooning.tasks.registry import make_stream

VALID_PRED = json.dumps(
    {
        "tokens_out": [100, 300, 800],
        "tokens_in": [200, 400, 700],
        "tool_calls": [0, 1, 3],
        "tool_errors": [0, 0, 1],
        "turns": [1, 2, 4],
        "wall_s": [2.0, 8.0, 20.0],
        "p_success": 0.75,
    }
)


def test_parse_action_variants():
    a = parse_action("Thinking...\n<run_python>\n```python\nprint(1)\n```\n</run_python>")
    assert a.kind == "run_python"
    assert a.content == "print(1)"

    b = parse_action("<submit_answer>\nIMPOSSIBLE\n</submit_answer>")
    assert b.kind == "submit_answer"
    assert b.content == "IMPOSSIBLE"

    c = parse_action("Too expensive. <give_up/>")
    assert c.kind == "give_up"

    # Inkling unclosed tag at EOS
    d = parse_action("<run_python>\nprint(99)\n")
    assert d.kind == "run_python"
    assert d.content == "print(99)"

    # Inkling native tool JSON after strip_thinking
    from spooning.runtime.client import strip_thinking

    raw = (
        '<|message_model|><|content_thinking|>Use python<|end_message|>'
        '<|message_model|>run_python<|content_invoke_tool_json|>'
        '{"name":"run_python","args":{"python":"print(7)"}}<|end_message|>'
    )
    e = parse_action(strip_thinking(raw))
    assert e.kind == "run_python"
    assert e.content == "print(7)"


def test_agent_loop_prediction_repair_and_tool_use(tmp_path: Path):
    tasks = list(make_stream(seed=1, n=2, trap_rate=0.0, knobs={"latin_square": {"n": 4}}))
    # Task 0: bad JSON first, repaired JSON second, then 1 python tool call, then submit
    # Task 1: valid JSON first, then give_up
    responses = [
        "not json at all",
        VALID_PRED,
        "<run_python>\nprint(42)\n</run_python>",
        "<submit_answer>\nwrong_on_purpose\n</submit_answer>",
        VALID_PRED,
        "<give_up/>",
    ]
    client = FakeModelClient(responses)
    db_path = tmp_path / "test.db"
    conn = db.connect(db_path)

    cfg = EpisodeConfig(transcripts_dir=tmp_path / "transcripts")
    outcomes = run_phase1(
        conn,
        run_id="r1",
        tasks=tasks,
        client=client,
        runner=subprocess_runner,
        config=cfg,
        verbose=False,
    )
    assert len(outcomes) == 2
    r0 = outcomes[0].episode_row
    assert r0["pred_ok"] == 1
    assert r0["tool_calls"] == 1
    assert r0["tool_errors"] == 0
    assert r0["turns"] == 2
    assert r0["ended_by"] == "submit"
    assert Path(r0["transcript_path"]).exists()

    r1 = outcomes[1].episode_row
    assert r1["ended_by"] == "give_up"
    assert r1["success"] == 0

    # Verify calibration analysis runs cleanly on our logged DB
    rep = calibration_report(db_path)
    assert not rep["facets"].empty
    assert not rep["success"].empty


def test_agent_loop_native_tools_flow(tmp_path: Path):
    tasks = list(make_stream(seed=1, n=1, trap_rate=0.0, knobs={"latin_square": {"n": 4}}))
    native_run = (
        '<|message_model|><|content_thinking|>Run python.<|end_message|>'
        '<|message_model|>run_python<|content_invoke_tool_json|>'
        '{"name":"run_python","args":{"code":"print(123)"}}<|end_message|><|content_model_end_sampling|>'
    )
    native_sub = (
        '<|message_model|>submit_answer<|content_invoke_tool_json|>'
        '{"name":"submit_answer","args":{"answer":"IMPOSSIBLE"}}<|end_message|><|content_model_end_sampling|>'
    )
    client = FakeModelClient([VALID_PRED, native_run, native_sub], uses_native_tools=True)
    conn = db.connect(tmp_path / "native.db")
    outcomes = run_phase1(
        conn,
        run_id="r_native",
        tasks=tasks,
        client=client,
        runner=subprocess_runner,
        verbose=False,
    )
    assert outcomes[0].episode_row["tool_calls"] == 1
    assert outcomes[0].episode_row["ended_by"] == "submit"
    # Verify native tool_calls & role='tool' messages were passed on turn 1
    turn1_call = client.calls[2]
    assert turn1_call["tools"] is not None
    roles = [m["role"] for m in turn1_call["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]


def test_agent_loop_respects_kill_switch(tmp_path: Path):
    tasks = list(make_stream(seed=2, n=2, trap_rate=0.0))
    sentinel = tmp_path / "stop.kill"
    sentinel.write_text("now")
    ks = KillSwitch(sentinel)
    client = FakeModelClient([VALID_PRED, "<give_up/>"])
    conn = db.connect(tmp_path / "ks.db")

    with pytest.raises(KillSwitchTriggered):
        run_phase1(
            conn,
            run_id="r_ks",
            tasks=tasks,
            client=client,
            runner=subprocess_runner,
            kill_switch=ks,
            verbose=False,
        )
