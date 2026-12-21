"""Build Phase 3 cost-prediction chat JSONL datasets for mlx-lm LoRA."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from spooning.agent.prompts import PREDICT_SYSTEM
from spooning.log.db import FACETS
from spooning.sleep.select import SelectedEpisode, SleepSelection


def _family_spread_ratios(rows: Sequence[SelectedEpisode]) -> dict[tuple[str, str], tuple[float, float]]:
    """Estimate (low_mult, high_mult) around p50 per (family, facet) so SFT targets
    preserve realistic ~80% interval width instead of collapsing to degenerate [y, y, y]."""
    by_fam: dict[str, list[SelectedEpisode]] = defaultdict(list)
    for r in rows:
        by_fam[r.family].append(r)

    ratios: dict[tuple[str, str], tuple[float, float]] = {}
    for fam, recs in by_fam.items():
        for facet in FACETS:
            vals = np.asarray([float(getattr(r, facet)) for r in recs], dtype=float)
            p10, p50, p90 = np.quantile(vals, [0.1, 0.5, 0.9])
            if p50 > 0:
                lo = float(np.clip(p10 / p50, 0.35, 0.85))
                hi = float(np.clip(p90 / p50, 1.25, 2.5))
            else:
                lo, hi = 0.0, 1.0
            ratios[(fam, facet)] = (lo, hi)
    return ratios


def _format_target_json(
    ep: SelectedEpisode,
    ratios: dict[tuple[str, str], tuple[float, float]],
) -> str:
    obj: dict[str, object] = {}
    for facet in FACETS:
        actual = float(getattr(ep, facet))
        lo_mult, hi_mult = ratios.get((ep.family, facet), (0.6, 1.6))
        if facet == "wall_s":
            p10 = round(max(0.1, actual * lo_mult), 1)
            p50 = round(max(0.1, actual), 1)
            p90 = round(max(p50 + 0.5, actual * hi_mult), 1)
        elif facet in ("tool_calls", "tool_errors", "turns"):
            p10 = int(max(0, round(actual * lo_mult)))
            p50 = int(max(0, round(actual)))
            p90 = int(max(p50 + (1 if actual == 0 else 0), round(actual * hi_mult)))
        else:
            p10 = int(max(0, round(actual * lo_mult)))
            p50 = int(max(0, round(actual)))
            p90 = int(max(p50 + 10, round(actual * hi_mult)))
        obj[facet] = [p10, p50, p90]
    obj["p_success"] = 1.0 if ep.success else 0.0
    return json.dumps(obj, sort_keys=True)


def write_phase3_dataset(selection: SleepSelection, out_dir: Path) -> tuple[Path, Path]:
    """Write ``train.jsonl`` and ``valid.jsonl`` for Phase 3 cost-calibration LoRA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = list(selection.train_rows) + list(selection.valid_rows)
    ratios = _family_spread_ratios(all_rows)

    def _dump(path: Path, rows: Sequence[SelectedEpisode]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for ep in rows:
                record = {
                    "messages": [
                        {"role": "system", "content": PREDICT_SYSTEM},
                        {"role": "user", "content": ep.prompt},
                        {"role": "assistant", "content": _format_target_json(ep, ratios)},
                    ]
                }
                f.write(json.dumps(record) + "\n")

    train_path = out_dir / "train.jsonl"
    valid_path = out_dir / "valid.jsonl"
    _dump(train_path, selection.train_rows)
    _dump(valid_path, selection.valid_rows)
    return train_path, valid_path
