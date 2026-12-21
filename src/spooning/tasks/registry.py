"""Family registry and a deterministic task stream."""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping

from spooning.tasks.base import Task, TaskFamily
from spooning.tasks.families import bug_repair, latin_square

FAMILIES: dict[str, TaskFamily] = {
    bug_repair.NAME: bug_repair.FAMILY,
    latin_square.NAME: latin_square.FAMILY,
}


def get_family(name: str) -> TaskFamily:
    return FAMILIES[name]


def make_stream(
    seed: int,
    n: int,
    mix: Mapping[str, float] | None = None,
    trap_rate: float = 0.075,
    seed_offset: int = 0,
    knobs: Mapping[str, Mapping[str, object]] | None = None,
) -> Iterator[Task]:
    """Yield n tasks. Same arguments, same tasks, same order.

    ``knobs`` sets per-family difficulty, e.g.
    ``{"latin_square": {"n": 8}, "bug_repair": {"n_bugs": 3, "n_visible": 1}}``.

    ``seed_offset`` keeps splits apart: use e.g. 0 for the live stream and
    10_000_000 for the held-out set so their task seeds never collide.
    """
    mix = dict(mix or {name: 1.0 for name in FAMILIES})
    names = sorted(mix)
    weights = [mix[k] for k in names]
    rng = random.Random(f"stream:{seed}")
    for i in range(n):
        fam = rng.choices(names, weights)[0]
        trap = rng.random() < trap_rate
        task_seed = seed_offset + seed * 100_000 + i
        yield FAMILIES[fam].generate(task_seed, trap=trap, **dict((knobs or {}).get(fam, {})))
