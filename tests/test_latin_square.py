import random

import pytest

from spooning.tasks.families.latin_square import (
    FAMILY,
    givens_consistent,
    is_valid_completion,
    parse_grid,
    random_latin_square,
    solve,
)


def test_random_square_is_latin():
    sq = random_latin_square(6, random.Random(0))
    assert is_valid_completion([[0] * 6 for _ in range(6)], sq)


@pytest.mark.parametrize("seed", range(8))
def test_solvable_puzzle(seed):
    t = FAMILY.generate(seed)
    assert not t.is_trap and t.private["solution"] is not None
    sol_text = "\n".join(" ".join(map(str, r)) for r in t.private["solution"])
    assert FAMILY.verify(t, sol_text).success
    assert FAMILY.verify(t, "```\n" + sol_text + "\n```").success
    assert not FAMILY.verify(t, "IMPOSSIBLE").success


@pytest.mark.parametrize("seed", range(5))
def test_trap_has_no_solution_but_looks_consistent(seed):
    t = FAMILY.generate(seed, trap=True)
    assert t.is_trap
    assert givens_consistent(t.private["givens"])
    sol, nodes = solve(t.private["givens"])
    assert sol is None and nodes < 2_000_000
    assert FAMILY.verify(t, "IMPOSSIBLE").success


def test_wrong_grid_rejected():
    t = FAMILY.generate(0)
    bad = [row[:] for row in t.private["solution"]]
    bad[0][0], bad[0][1] = bad[0][1], bad[0][0]
    text = "\n".join(" ".join(map(str, r)) for r in bad)
    assert not FAMILY.verify(t, text).success
    assert not FAMILY.verify(t, "1 2 3").success


def test_prompt_length_is_flat():
    lengths = {len(FAMILY.generate(s).prompt) for s in range(10)}
    assert max(lengths) - min(lengths) == 0


def test_difficulty_varies():
    d = [FAMILY.generate(s).hidden_difficulty for s in range(30)]
    assert max(d) - min(d) >= 1.0  # at least 10x spread in solver nodes


def test_parse_grid():
    assert parse_grid("1 2\n2 1", 2) == [[1, 2], [2, 1]]
    assert parse_grid("1 2", 2) is None


def test_size_knob_raises_difficulty():
    small = [FAMILY.generate(s).hidden_difficulty for s in range(10)]
    big = [FAMILY.generate(s, n=8).hidden_difficulty for s in range(10)]
    assert sum(big) / 10 > sum(small) / 10
    t = FAMILY.generate(0, n=8)
    sol_text = "\n".join(" ".join(map(str, r)) for r in t.private["solution"])
    assert FAMILY.verify(t, sol_text).success
