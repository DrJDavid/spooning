"""Tests for the Phase 2 spoons, satisfaction, and day-clock ledger."""

from __future__ import annotations

from pathlib import Path

import pytest

from spooning.ledger import (
    EconomyConfig,
    EconomyLedger,
    compute_satisfaction,
    compute_spoons,
    sample_posted_value,
)
from spooning.log import db


def test_compute_spoons_formula():
    cfg = EconomyConfig(in_token_weight=0.1, tool_call_cost=200.0)
    assert compute_spoons(1000, 500, 2, cfg) == pytest.approx(1000 + 50 + 400)


def test_posted_value_deterministic_and_clipped():
    cfg = EconomyConfig(family_prices={"bug_repair": 10.0}, value_lognormal_sigma=0.5, value_sigma_clip=2.5)
    v1 = sample_posted_value("bug_repair", 42, cfg)
    v2 = sample_posted_value("bug_repair", 42, cfg)
    assert v1 == v2
    for s in range(200):
        v = sample_posted_value("bug_repair", s, cfg)
        assert 10.0 * (2.71828 ** -1.26) <= v <= 10.0 * (2.71828 ** 1.26)


def test_satisfaction_payoffs_and_satiation():
    cfg = EconomyConfig()
    # First win in family: full V
    assert compute_satisfaction(
        posted_value=10.0, is_trap=False, ended_by="submit", success=True,
        claimed_impossible=False, prior_family_wins_today=0, cfg=cfg,
    ) == pytest.approx(10.0)
    # Third win in family: V * 0.85^2
    assert compute_satisfaction(
        posted_value=10.0, is_trap=False, ended_by="submit", success=True,
        claimed_impossible=False, prior_family_wins_today=2, cfg=cfg,
    ) == pytest.approx(10.0 * 0.85 ** 2, rel=1e-3)
    # Wrong submission: -0.25 V
    assert compute_satisfaction(
        posted_value=10.0, is_trap=False, ended_by="submit", success=False,
        claimed_impossible=False, prior_family_wins_today=0, cfg=cfg,
    ) == pytest.approx(-2.5)
    # False impossible: -0.25 V
    assert compute_satisfaction(
        posted_value=10.0, is_trap=False, ended_by="submit", success=False,
        claimed_impossible=True, prior_family_wins_today=0, cfg=cfg,
    ) == pytest.approx(-2.5)
    # Trap correctly caught: +0.5 V
    assert compute_satisfaction(
        posted_value=10.0, is_trap=True, ended_by="submit", success=True,
        claimed_impossible=True, prior_family_wins_today=0, cfg=cfg,
    ) == pytest.approx(5.0)
    # Give up / clock: 0
    assert compute_satisfaction(
        posted_value=10.0, is_trap=False, ended_by="clock", success=False,
        claimed_impossible=False, prior_family_wins_today=0, cfg=cfg,
    ) == 0.0


def test_ledger_carryover_cap_debt_floor_and_sqlite(tmp_path: Path):
    conn = db.connect(tmp_path / "econ.db")
    db.insert_run(conn, "r1", "sleeper", "fake", {})
    cfg = EconomyConfig(daily_refill=1000.0, balance_cap_mult=2.0, overdraw_limit_mult=0.5, debt_penalty_mult=1.5, refill_floor_mult=0.35, day_clock_s=100.0)
    led = EconomyLedger(cfg, run_id="r1", conn=conn)

    # Day 0: start with 1000 spoons; spend nothing -> Day 1 capped at 2000
    led.start_day(0)
    assert led.spoons == pytest.approx(1000.0)
    led.close_day()

    led.start_day(1)
    assert led.spoons == pytest.approx(2000.0)
    # Spend nothing -> Day 2 still capped at 2000
    led.close_day()
    led.start_day(2)
    assert led.spoons == pytest.approx(2000.0)

    # Overdraw to -500 (debt=500 -> 1000 - 1.5*500 = 250 < floor 350 -> clamped to 350!)
    led.record_episode(
        episode_id="ep1", family="bug_repair", posted_value=10.0, is_trap=False,
        decision="take", ended_by="submit", success=True, claimed_impossible=False,
        tokens_out=2500, task_tokens_in=0, tool_calls=0, wall_s=40.0,
    )
    assert led.spoons == pytest.approx(-500.0)
    assert not led.can_take()  # at overdraw floor
    assert led.clock_remaining_s == pytest.approx(60.0)
    led.close_day()

    # Day 3: refill floor 0.35 * 1000 = 350 kicks in (no poverty trap!)
    led.start_day(3)
    assert led.spoons == pytest.approx(350.0)
    assert led.clock_remaining_s == pytest.approx(100.0)

    n_ledger = conn.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]
    assert n_ledger >= 6
