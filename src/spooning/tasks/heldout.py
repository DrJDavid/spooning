"""Build the frozen held-out manifest (in-domain part of the regression gate).

    python -m spooning.tasks.heldout data/heldout

Writes manifest.jsonl (all items) and gate_fast.jsonl (fixed, stratified
subset run every night). Each line holds what is needed to regenerate the task
exactly: family, seed, trap. Seeds are offset so they never collide with the
live stream. General-capability items (maths/coding benchmark slice) are added
separately.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from spooning.tasks.registry import make_stream

HELDOUT_SEED = 0
HELDOUT_OFFSET = 10_000_000


def build(out_dir: Path, n: int = 200, n_fast: int = 70) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(make_stream(HELDOUT_SEED, n, seed_offset=HELDOUT_OFFSET))
    rows = [{"task_id": t.task_id, "family": t.family, "seed": t.seed, "trap": t.is_trap,
             "hidden_difficulty": t.hidden_difficulty} for t in tasks]
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(r)
    rng = random.Random("gate_fast")
    fast: list[dict] = []
    for fam, items in sorted(by_fam.items()):
        k = round(n_fast * len(items) / len(rows))
        fast += rng.sample(items, min(k, len(items)))
    for name, data in (("manifest.jsonl", rows), ("gate_fast.jsonl", fast)):
        with (out_dir / name).open("w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} held-out items, {len(fast)} in the fast gate, to {out_dir}")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "data/heldout"))
