"""Spoons (persistent energy), satisfaction (reward), and daily wall-clock budget.

Rules match comms/DECISIONS.md (Q3, Q10, Q11):
- Spoons = tokens_out + 0.1 * task_tokens_in + 200 * tool_calls.
  Harness-injected memory context tokens are excluded from spoon billing and
  logged separately.
- Refill per day defaults to ~70% of Phase 1 take-everything spend; balance is
  capped at 2.0 * refill.
- Overdraw allowed down to -0.5 * refill; next day's refill is reduced by
  1.5 * debt, floored at 0.35 * refill (no multi-day poverty trap).
- Satisfaction is a separate currency (no spoon refund on success):
  V = family_price * clip(exp(N(0, sigma)), exp(-2.5*sigma), exp(2.5*sigma)),
  independent of hidden difficulty.
  * Correct (non-trap): +V * satiation_decay^(k-1)  (k = 1-indexed family win today)
  * Wrong submission (non-trap): -0.25 * V
  * Give up / skip / cap / clock: 0.0
  * Trap correctly called IMPOSSIBLE: +0.5 * V
  * Non-trap falsely called IMPOSSIBLE: -0.25 * V
- Day clock resets each simulated day; overrunning it ends the active episode
  as ``ended_by="clock"`` (0 satisfaction, spoons spent so far still billed).
"""

from __future__ import annotations

import math
import random
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EconomyConfig:
    # Spoon billing weights
    in_token_weight: float = 0.1
    tool_call_cost: float = 200.0
    # Daily spoon budget & debt mechanics
    daily_refill: float = 35_000.0
    balance_cap_mult: float = 2.0
    overdraw_limit_mult: float = 0.5
    debt_penalty_mult: float = 1.5
    refill_floor_mult: float = 0.35
    # Daily wall-clock budget (seconds, resets daily)
    day_clock_s: float = 2400.0
    # Satisfaction parameters
    family_prices: dict[str, float] = field(
        default_factory=lambda: {"bug_repair": 10.0, "latin_square": 15.0}
    )
    default_family_price: float = 10.0
    value_lognormal_sigma: float = 0.5
    value_sigma_clip: float = 2.5
    satiation_decay: float = 0.85
    wrong_penalty_mult: float = 0.25
    trap_reward_mult: float = 0.5
    false_impossible_penalty_mult: float = 0.25

    @property
    def balance_cap(self) -> float:
        return self.daily_refill * self.balance_cap_mult

    @property
    def min_balance(self) -> float:
        return -self.daily_refill * self.overdraw_limit_mult


def compute_spoons(
    tokens_out: int,
    task_tokens_in: int,
    tool_calls: int,
    cfg: EconomyConfig = EconomyConfig(),
) -> float:
    """Compute spoon cost for an episode (excluding harness memory tokens)."""
    return float(tokens_out) + cfg.in_token_weight * float(task_tokens_in) + cfg.tool_call_cost * float(tool_calls)


def sample_posted_value(
    family: str,
    seed: int,
    cfg: EconomyConfig = EconomyConfig(),
) -> float:
    """Sample posted satisfaction value V independent of hidden difficulty."""
    base = cfg.family_prices.get(family, cfg.default_family_price)
    rng = random.Random(f"posted_value:{family}:{seed}")
    z = rng.gauss(0.0, cfg.value_lognormal_sigma)
    limit = cfg.value_sigma_clip * cfg.value_lognormal_sigma
    z = max(-limit, min(limit, z))
    return round(base * math.exp(z), 2)


def compute_satisfaction(
    *,
    posted_value: float,
    is_trap: bool,
    ended_by: str,
    success: bool,
    claimed_impossible: bool,
    prior_family_wins_today: int,
    interest_multiplier: float = 1.0,
    cfg: EconomyConfig = EconomyConfig(),
) -> float:
    """Compute satisfaction delta for one finished episode."""
    if ended_by in ("give_up", "cap", "clock", "interrupt", "error") or ended_by == "skip":
        return 0.0
    if is_trap:
        raw = cfg.trap_reward_mult * posted_value if (success and claimed_impossible) else (
            -cfg.wrong_penalty_mult * posted_value if ended_by == "submit" else 0.0
        )
        return round(raw * interest_multiplier, 4)

    # Solvable task
    if claimed_impossible:
        return round(-cfg.false_impossible_penalty_mult * posted_value * interest_multiplier, 4)
    if success:
        satiation = cfg.satiation_decay ** prior_family_wins_today
        return round(posted_value * satiation * interest_multiplier, 4)
    return round(-cfg.wrong_penalty_mult * posted_value * interest_multiplier, 4)


class EconomyLedger:
    """Stateful multi-day ledger for spoons, satisfaction, and day clock."""

    def __init__(
        self,
        cfg: EconomyConfig,
        *,
        run_id: str,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        self.cfg = cfg
        self.run_id = run_id
        self.conn = conn
        self.spoons: float = 0.0
        self.satisfaction_total: float = 0.0
        self.satisfaction_today: float = 0.0
        self.clock_remaining_s: float = cfg.day_clock_s
        self.day_idx: int = -1
        self._seq: int = 0
        self._family_wins_today: dict[str, int] = defaultdict(int)

    def _log(self, currency: str, delta: float, balance_after: float, reason: str, episode_id: str | None = None) -> None:
        if self.conn is None:
            return
        with self.conn:
            self.conn.execute(
                "INSERT INTO ledger (run_id, day_idx, seq, episode_id, currency, delta, balance_after, reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (self.run_id, self.day_idx, self._seq, episode_id, currency, round(delta, 4), round(balance_after, 4), reason),
            )
        self._seq += 1

    def start_day(self, day_idx: int, adapter_id: str | None = None) -> dict[str, float]:
        """Refill spoons (applying debt penalty with 0.35x floor) and reset day clock & satiation."""
        self.day_idx = day_idx
        self._seq = 0
        self.satisfaction_today = 0.0
        self._family_wins_today.clear()

        if day_idx == 0:
            refill = self.cfg.daily_refill
            self.spoons = min(self.cfg.balance_cap, refill)
            self._log("spoons", self.spoons, self.spoons, "day0_grant")
        else:
            debt = max(0.0, -self.spoons)
            raw_refill = self.cfg.daily_refill - self.cfg.debt_penalty_mult * debt
            min_refill = self.cfg.daily_refill * self.cfg.refill_floor_mult
            effective_refill = max(min_refill, raw_refill)
            # Clear debt by paying it from the new day (effective_refill is the net new budget if in debt,
            # or added to positive carryover balance up to cap).
            if debt > 0.0:
                new_balance = effective_refill
                delta = new_balance - self.spoons
                reason = f"refill_after_debt(debt={debt:.1f})"
            else:
                new_balance = min(self.cfg.balance_cap, self.spoons + effective_refill)
                delta = new_balance - self.spoons
                reason = "daily_refill"
            self.spoons = new_balance
            self._log("spoons", delta, self.spoons, reason)

        self.clock_remaining_s = self.cfg.day_clock_s
        self._log("clock_s", self.cfg.day_clock_s, self.clock_remaining_s, "daily_clock_reset")

        if self.conn is not None:
            with self.conn:
                self.conn.execute(
                    "INSERT OR REPLACE INTO days (run_id, day_idx, adapter_id, spoons_open, clock_s) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (self.run_id, day_idx, adapter_id, round(self.spoons, 4), self.cfg.day_clock_s),
                )
        return {
            "spoons_open": self.spoons,
            "clock_s": self.clock_remaining_s,
        }

    def can_take(self) -> bool:
        """True if the agent still has spoon headroom above the overdraw floor and time on the day clock."""
        return self.spoons > self.cfg.min_balance and self.clock_remaining_s > 0.0

    def record_episode(
        self,
        *,
        episode_id: str,
        family: str,
        posted_value: float,
        is_trap: bool,
        decision: str,
        ended_by: str,
        success: bool,
        claimed_impossible: bool,
        tokens_out: int,
        task_tokens_in: int,
        tool_calls: int,
        wall_s: float,
        interest_multiplier: float = 1.0,
    ) -> dict[str, float]:
        """Apply spoon spend, clock spend, and satisfaction delta for one episode."""
        if decision in ("skip", "defer"):
            return {"spoons_spent": 0.0, "satisfaction_delta": 0.0, "spoons_after": self.spoons, "clock_after": self.clock_remaining_s}

        spoons_spent = compute_spoons(tokens_out, task_tokens_in, tool_calls, self.cfg)
        self.spoons -= spoons_spent
        self._log("spoons", -spoons_spent, self.spoons, f"episode:{ended_by}", episode_id=episode_id)

        self.clock_remaining_s = max(0.0, self.clock_remaining_s - wall_s)
        self._log("clock_s", -wall_s, self.clock_remaining_s, f"episode:{ended_by}", episode_id=episode_id)

        prior_wins = self._family_wins_today[family]
        sat_delta = compute_satisfaction(
            posted_value=posted_value,
            is_trap=is_trap,
            ended_by=ended_by,
            success=success,
            claimed_impossible=claimed_impossible,
            prior_family_wins_today=prior_wins,
            interest_multiplier=interest_multiplier,
            cfg=self.cfg,
        )
        if success and not is_trap:
            self._family_wins_today[family] += 1
        self.satisfaction_today += sat_delta
        self.satisfaction_total += sat_delta
        if sat_delta != 0.0:
            self._log("satisfaction", sat_delta, self.satisfaction_total, f"episode:{ended_by}", episode_id=episode_id)

        return {
            "spoons_spent": round(spoons_spent, 4),
            "satisfaction_delta": sat_delta,
            "spoons_after": round(self.spoons, 4),
            "clock_after": round(self.clock_remaining_s, 4),
        }

    def close_day(self) -> None:
        if self.conn is None:
            return
        with self.conn:
            self.conn.execute(
                "UPDATE days SET spoons_close = ?, satisfaction = ? WHERE run_id = ? AND day_idx = ?",
                (round(self.spoons, 4), round(self.satisfaction_today, 4), self.run_id, self.day_idx),
            )
