"""Calibration report: how well does the agent predict its own costs?

All cost facets are scored in log1p space (so 0 tool errors is fine and a
2x miss counts the same at 100 tokens as at 10,000).

Per (family, facet):
* pinball loss averaged over p10/p50/p90;
* 80% interval coverage (target 0.8);
* skill = 1 - loss / baseline loss, where the baseline predicts the family's
  leave-one-out empirical quantiles. Skill > 0 means the agent beats
  "every task in this family costs the usual amount".
* Spearman of predicted p50 with actual, and with hidden difficulty.

Plus success calibration (Brier, reliability bins), and the visible-features
regressor floor: cross-validated R^2 of a linear fit on the features the
agent can see. If that floor is high, cost is readable off the prompt and the
task family is not testing a self-model.

Usage: python -m spooning.analysis.calibration runs/phase1.db [--run RUN_ID] [--split stream]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from spooning.log.db import FACETS

TAUS = (0.1, 0.5, 0.9)


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def quantile_loss(y: np.ndarray, p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> float:
    y, p10, p50, p90 = (np.log1p(np.asarray(a, dtype=float)) for a in (y, p10, p50, p90))
    losses = [pinball(y, q, t) for q, t in zip((p10, p50, p90), TAUS)]
    return float(np.mean(np.mean(losses, axis=0)))


def coverage(y: np.ndarray, p10: np.ndarray, p90: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    return float(np.mean((y >= p10) & (y <= p90)))


def loo_baseline_quantiles(y: np.ndarray) -> np.ndarray:
    """For each i, the empirical p10/p50/p90 of the other values. Shape (n, 3)."""
    y = np.asarray(y, dtype=float)
    out = np.empty((len(y), 3))
    for i in range(len(y)):
        rest = np.delete(y, i)
        out[i] = np.quantile(rest, TAUS) if len(rest) else (y[i],) * 3
    return out


def brier(p: np.ndarray, outcome: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(outcome, float)) ** 2))


def reliability(p: np.ndarray, outcome: np.ndarray, bins: int = 5) -> pd.DataFrame:
    df = pd.DataFrame({"p": p, "y": outcome})
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    return df.groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"), hit_rate=("y", "mean")).reset_index()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def cv_r2(X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> float:
    """K-fold cross-validated R^2 of ordinary least squares with intercept."""
    n = len(y)
    if n < folds * 2:
        return float("nan")
    idx = np.random.default_rng(seed).permutation(n)
    pred = np.empty(n)
    X1 = np.column_stack([np.ones(n), X])
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        coef, *_ = np.linalg.lstsq(X1[train], y[train], rcond=None)
        pred[test] = X1[test] @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def load_frame(conn: sqlite3.Connection, run_id: str | None = None, split: str = "stream",
               decisions: tuple[str, ...] = ("take", "forced")) -> pd.DataFrame:
    """One row per (episode, facet) with prediction, actual and task info.

    In phase 2+ pass ``decisions=("forced",)`` to score the probe slice only.
    """
    marks = ",".join("?" for _ in decisions)
    q = f"""
        SELECT e.episode_id, e.run_id, e.day_idx, e.success, e.p_success, e.ended_by,
               e.tokens_out, e.tokens_in, e.tool_calls, e.tool_errors, e.turns, e.wall_s,
               t.family, t.hidden_difficulty, t.is_trap, t.visible_features_json,
               p.facet, p.p10, p.p50, p.p90
        FROM episodes e
        JOIN tasks t ON t.task_id = e.task_id
        LEFT JOIN predictions p ON p.episode_id = e.episode_id
        WHERE t.split = ? AND e.decision IN ({marks})
    """
    params: list = [split, *decisions]
    if run_id:
        q += " AND e.run_id = ?"
        params.append(run_id)
    df = pd.read_sql_query(q, conn, params=params)
    if df.empty:
        return df
    df["actual"] = np.nan
    for f in FACETS:
        mask = df["facet"] == f
        df.loc[mask, "actual"] = df.loc[mask, f].astype(float)
    return df


def facet_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scored = df.dropna(subset=["facet", "actual"])
    for (fam, facet), g in scored.groupby(["family", "facet"]):
        y = g["actual"].to_numpy(float)
        loss = quantile_loss(y, g["p10"], g["p50"], g["p90"])
        base = loo_baseline_quantiles(y)
        base_loss = quantile_loss(y, base[:, 0], base[:, 1], base[:, 2])
        rows.append({
            "family": fam,
            "facet": facet,
            "n": len(g),
            "pinball": loss,
            "baseline_pinball": base_loss,
            "skill": 1 - loss / base_loss if base_loss > 0 else np.nan,
            "coverage80": coverage(y, g["p10"].to_numpy(), g["p90"].to_numpy()),
            "rho_pred_actual": spearman(g["p50"].to_numpy(), y),
            "rho_pred_difficulty": spearman(g["p50"].to_numpy(), g["hidden_difficulty"].to_numpy()),
            "rho_actual_difficulty": spearman(y, g["hidden_difficulty"].to_numpy()),
            "p90_over_p10_actual": float(np.quantile(y, 0.9) / max(np.quantile(y, 0.1), 1e-9)),
        })
    return pd.DataFrame(rows)


def success_table(df: pd.DataFrame) -> pd.DataFrame:
    ep = df.drop_duplicates("episode_id").dropna(subset=["p_success", "success"])
    rows = []
    for fam, g in ep.groupby("family"):
        base_p = g["success"].mean()
        b = brier(g["p_success"], g["success"])
        b0 = brier(np.full(len(g), base_p), g["success"])
        rows.append({"family": fam, "n": len(g), "success_rate": base_p, "mean_p_success": g["p_success"].mean(),
                     "brier": b, "baseline_brier": b0, "skill": 1 - b / b0 if b0 > 0 else np.nan})
    return pd.DataFrame(rows)


def visible_regressor_table(df: pd.DataFrame) -> pd.DataFrame:
    """CV R^2 of predicting log1p(actual) from visible features, per family and facet."""
    rows = []
    scored = df.dropna(subset=["facet", "actual"])
    for (fam, facet), g in scored.groupby(["family", "facet"]):
        feats = pd.DataFrame([json.loads(s) for s in g["visible_features_json"]])
        feats = feats.loc[:, feats.std(ddof=0) > 0]  # constant columns carry nothing
        y = np.log1p(g["actual"].to_numpy(float))
        r2 = cv_r2(feats.to_numpy(float), y) if feats.shape[1] else 0.0
        rows.append({"family": fam, "facet": facet, "n": len(g), "visible_cv_r2": r2})
    return pd.DataFrame(rows)


def report(db_path: str | Path, run_id: str | None = None, split: str = "stream",
           decisions: tuple[str, ...] = ("take", "forced")) -> dict[str, pd.DataFrame | float]:
    conn = sqlite3.connect(str(db_path))
    try:
        df = load_frame(conn, run_id, split, decisions)
    finally:
        conn.close()
    if df.empty:
        return {"facets": pd.DataFrame(), "success": pd.DataFrame(), "visible": pd.DataFrame(), "headline_skill": float("nan")}
    facets = facet_table(df)
    return {
        "facets": facets,
        "success": success_table(df),
        "visible": visible_regressor_table(df),
        "headline_skill": float(facets["skill"].mean()) if not facets.empty else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("db")
    ap.add_argument("--run")
    ap.add_argument("--split", default="stream")
    ap.add_argument("--probe-only", action="store_true", help="score forced episodes only (phase 2+)")
    args = ap.parse_args()
    r = report(args.db, args.run, args.split, ("forced",) if args.probe_only else ("take", "forced"))
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(f"Headline skill (mean over family x facet): {r['headline_skill']:.3f}\n")
    for key in ("facets", "success", "visible"):
        print(f"== {key} ==")
        print(r[key].round(3).to_string(index=False) if len(r[key]) else "(no data)")
        print()


if __name__ == "__main__":
    main()
