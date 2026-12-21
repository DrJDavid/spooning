"""Regression gate: reject nightly adapters that erode held-out skills (Q5)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from spooning.tasks.base import Task
from spooning.tasks.registry import get_family


def load_gate_manifest(path: str | Path, max_items: int | None = None) -> list[Task]:
    """Regenerate frozen held-out tasks from a JSONL manifest written by ``tasks.heldout``."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if max_items is not None:
        lines = lines[:max_items]
    tasks: list[Task] = []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        fam = get_family(row["family"])
        knobs = dict(row.get("knobs") or {})
        tasks.append(fam.generate(int(row["seed"]), trap=bool(row.get("trap", False)), **knobs))
    return tasks


@dataclass(frozen=True)
class GateConfig:
    max_paired_drop: float = 0.03  # reject if cand_rate < base_rate - 0.03
    mcnemar_alpha: float = 0.10  # reject if regressions significantly exceed gains
    min_parse_rate: float = 0.99
    max_general_drop: float = 0.03


@dataclass(frozen=True)
class GateItemResult:
    task_id: str
    success: bool
    pred_ok: bool
    is_general: bool = False


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    reasons: list[str]
    n_items: int
    base_pass_rate: float
    cand_pass_rate: float
    paired_diff: float
    regressions_b: int  # base passed, cand failed
    improvements_c: int  # base failed, cand passed
    mcnemar_p: float
    cand_parse_rate: float
    general_diff: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def mcnemar_exact_one_sided(b: int, c: int) -> float:
    """Exact one-sided binomial p-value for H1: P(regression) > 0.5 given discordant pairs (b, c).

    ``b`` = base passed & candidate failed (regressions).
    ``c`` = base failed & candidate passed (improvements).
    """
    n = b + c
    if n == 0:
        return 1.0
    # P(X >= b) for X ~ Binomial(n, 0.5)
    tail = sum(math.comb(n, k) for k in range(b, n + 1))
    return tail / (2 ** n)


def evaluate_gate_scores(
    base_items: Sequence[GateItemResult],
    cand_items: Sequence[GateItemResult],
    cfg: GateConfig = GateConfig(),
) -> GateDecision:
    """Compare paired held-out outcomes of base vs. candidate adapter."""
    base_by_id = {x.task_id: x for x in base_items}
    cand_by_id = {x.task_id: x for x in cand_items}
    shared = sorted(base_by_id.keys() & cand_by_id.keys())
    if not shared:
        return GateDecision(
            passed=False,
            reasons=["no_shared_heldout_items"],
            n_items=0,
            base_pass_rate=0.0,
            cand_pass_rate=0.0,
            paired_diff=0.0,
            regressions_b=0,
            improvements_c=0,
            mcnemar_p=1.0,
            cand_parse_rate=0.0,
        )

    b = 0
    c = 0
    base_wins = 0
    cand_wins = 0
    cand_parsed = 0
    gen_base = 0
    gen_cand = 0
    gen_n = 0

    for tid in shared:
        bi = base_by_id[tid]
        ci = cand_by_id[tid]
        base_wins += int(bi.success)
        cand_wins += int(ci.success)
        cand_parsed += int(ci.pred_ok)
        if bi.success and not ci.success:
            b += 1
        elif not bi.success and ci.success:
            c += 1
        if bi.is_general or ci.is_general:
            gen_n += 1
            gen_base += int(bi.success)
            gen_cand += int(ci.success)

    n = len(shared)
    base_rate = base_wins / n
    cand_rate = cand_wins / n
    diff = cand_rate - base_rate
    parse_rate = cand_parsed / n
    p_val = mcnemar_exact_one_sided(b, c)
    gen_diff = ((gen_cand - gen_base) / gen_n) if gen_n > 0 else None

    reasons: list[str] = []
    if diff < -cfg.max_paired_drop:
        reasons.append(f"paired_drop:{diff:.3f} < -{cfg.max_paired_drop:.3f}")
    if b > c and p_val < cfg.mcnemar_alpha:
        reasons.append(f"mcnemar_regression:b={b},c={c},p={p_val:.4f}")
    if parse_rate < cfg.min_parse_rate:
        reasons.append(f"parse_rate:{parse_rate:.3f} < {cfg.min_parse_rate:.3f}")
    if gen_diff is not None and gen_diff < -cfg.max_general_drop:
        reasons.append(f"general_drop:{gen_diff:.3f} < -{cfg.max_general_drop:.3f}")

    return GateDecision(
        passed=len(reasons) == 0,
        reasons=reasons,
        n_items=n,
        base_pass_rate=round(base_rate, 4),
        cand_pass_rate=round(cand_rate, 4),
        paired_diff=round(diff, 4),
        regressions_b=b,
        improvements_c=c,
        mcnemar_p=round(p_val, 5),
        cand_parse_rate=round(parse_rate, 4),
        general_diff=round(gen_diff, 4) if gen_diff is not None else None,
    )
