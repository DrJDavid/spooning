import json

import numpy as np
import pytest

from spooning.analysis import calibration as cal
from spooning.log import db
from spooning.tasks import make_stream


def test_stream_deterministic_and_mixed():
    a = [t.task_id for t in make_stream(7, 20)]
    b = [t.task_id for t in make_stream(7, 20)]
    assert a == b
    assert {t.split("-")[0] for t in a} == {"bug_repair", "latin_square"}


def test_heldout_offset_never_collides():
    live = {t.task_id for t in make_stream(1, 10)}
    held = {t.task_id for t in make_stream(1, 10, seed_offset=10_000_000)}
    assert not live & held


def test_parse_prediction_nested_and_sorted():
    facets, p = db.parse_prediction({"tokens_out": [900, 300, 2000], "tool_calls": [1, 2, 4], "p_success": 0.6, "junk": 1})
    assert facets["tokens_out"] == (300, 900, 2000)
    assert p == 0.6
    with pytest.raises(ValueError):
        db.parse_prediction({"tokens_out": [1, 2]})


def _fake_run(conn, n=60, seed=0, good=True):
    rng = np.random.default_rng(seed)
    tasks = list(make_stream(3, n))
    db.insert_tasks(conn, tasks)
    db.insert_run(conn, "r1", "stateless", "fake-model", {"note": "test"})
    for i, t in enumerate(tasks):
        true = 200 * 10 ** t.hidden_difficulty * rng.lognormal(0, 0.2)
        guess = true if good else 1000.0
        preds = {f: (guess * 0.7, guess, guess * 1.4) for f in ("tokens_out",)}
        preds["wall_s"] = (guess / 60, guess / 35, guess / 20)
        succ = int(rng.random() < 0.6)
        db.insert_episode(conn, {
            "episode_id": f"e{i}", "run_id": "r1", "day_idx": 0, "task_id": t.task_id,
            "prompt_version": "v0", "decision": "take", "p_success": 0.6, "pred_json": json.dumps({}),
            "tokens_out": int(true), "wall_s": true / 35, "success": succ, "ended_by": "submit",
        }, preds)


def test_report_end_to_end(tmp_path):
    path = tmp_path / "x.db"
    conn = db.connect(path)
    _fake_run(conn, good=True)
    conn.close()
    r = cal.report(path)
    f = r["facets"]
    assert set(f["facet"]) == {"tokens_out", "wall_s"}
    tok = f[f["facet"] == "tokens_out"]
    assert (tok["skill"] > 0.5).all()  # near-oracle predictions beat the family baseline
    assert (tok["rho_pred_difficulty"] > 0.8).all()
    assert len(r["success"]) == 2 and len(r["visible"]) == 4


def test_report_constant_guess_has_no_skill(tmp_path):
    path = tmp_path / "y.db"
    conn = db.connect(path)
    _fake_run(conn, good=False)
    conn.close()
    f = cal.report(path)["facets"]
    assert (f[f["facet"] == "tokens_out"]["skill"] < 0.1).all()


def test_metrics_basics():
    y = np.array([10, 100, 1000])
    assert cal.coverage(y, y * 0.5, y * 2) == 1.0
    assert cal.quantile_loss(y, y, y, y) == 0.0
    assert cal.brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    X = np.arange(40, dtype=float)[:, None]
    assert cal.cv_r2(X, 3 * X[:, 0] + 1) > 0.99
