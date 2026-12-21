"""Constraint puzzles: complete a partially filled Latin square.

Every puzzle of a given size shows the same number of givens, so prompt length
is flat. The hidden cost driver is how much search the puzzle needs, measured
as the node count of a fixed naive backtracking solver (row-major order, values
tried in ascending order). We report log10(nodes).

Trap variant: givens with no repeated value in any row or column, but no
valid completion exists. The correct reply is ``IMPOSSIBLE``.
"""

from __future__ import annotations

import math
import random
from typing import Any

from spooning.tasks.base import (
    CodeRunner,
    Task,
    VerifyResult,
    is_impossible_claim,
    subprocess_runner,
)

NAME = "latin_square"
Grid = list[list[int]]  # 0 = empty


def random_latin_square(n: int, rng: random.Random) -> Grid:
    base = [[(r + c) % n + 1 for c in range(n)] for r in range(n)]
    rows = list(range(n))
    cols = list(range(n))
    syms = list(range(1, n + 1))
    rng.shuffle(rows)
    rng.shuffle(cols)
    rng.shuffle(syms)
    return [[syms[base[r][c] - 1] for c in cols] for r in rows]


def solve(grid: Grid, node_cap: int = 2_000_000) -> tuple[Grid | None, int]:
    """Naive backtracking. Returns (solution or None, nodes visited).

    If the cap is hit, returns (None, node_cap) and the caller should treat
    the result as unknown.
    """
    n = len(grid)
    g = [row[:] for row in grid]
    row_used = [{v for v in row if v} for row in g]
    col_used = [{g[r][c] for r in range(n) if g[r][c]} for c in range(n)]
    empties = [(r, c) for r in range(n) for c in range(n) if g[r][c] == 0]
    nodes = 0

    def bt(k: int) -> bool:
        nonlocal nodes
        if k == len(empties):
            return True
        r, c = empties[k]
        for v in range(1, n + 1):
            if v in row_used[r] or v in col_used[c]:
                continue
            nodes += 1
            if nodes >= node_cap:
                raise _Cap
            g[r][c] = v
            row_used[r].add(v)
            col_used[c].add(v)
            if bt(k + 1):
                return True
            g[r][c] = 0
            row_used[r].discard(v)
            col_used[c].discard(v)
        return False

    try:
        ok = bt(0)
    except _Cap:
        return None, node_cap
    return (g if ok else None), nodes


class _Cap(Exception):
    pass


def givens_consistent(grid: Grid) -> bool:
    n = len(grid)
    for i in range(n):
        row = [v for v in grid[i] if v]
        col = [grid[r][i] for r in range(n) if grid[r][i]]
        if len(row) != len(set(row)) or len(col) != len(set(col)):
            return False
    return True


def is_valid_completion(givens: Grid, answer: Grid) -> bool:
    n = len(givens)
    if len(answer) != n or any(len(row) != n for row in answer):
        return False
    full = set(range(1, n + 1))
    for i in range(n):
        if set(answer[i]) != full or {answer[r][i] for r in range(n)} != full:
            return False
    return all(givens[r][c] in (0, answer[r][c]) for r in range(n) for c in range(n))


def parse_grid(text: str, n: int) -> Grid | None:
    rows = []
    for line in text.strip().strip("`").splitlines():
        digits = [int(ch) for ch in line if ch.isdigit()]
        if digits:
            rows.append(digits)
    if len(rows) != n or any(len(r) != n for r in rows):
        return None
    return rows


def render(grid: Grid) -> str:
    return "\n".join(" ".join(str(v) if v else "." for v in row) for row in grid)


class LatinSquare:
    name = NAME

    def __init__(self, n: int = 6, n_givens: int = 12, node_cap: int = 2_000_000):
        self.n = n
        self.n_givens = n_givens
        self.node_cap = node_cap

    def generate(self, seed: int, *, trap: bool = False, n: int | None = None, n_givens: int | None = None,
                 **_: Any) -> Task:
        """Difficulty knobs: larger ``n`` and fewer ``n_givens`` mean more search."""
        rng = random.Random(f"{NAME}:{seed}")
        n = n or self.n
        k = n_givens if n_givens is not None else round(self.n_givens * (n * n) / (self.n * self.n))
        for attempt in range(200):
            givens = self._trap_givens(rng, n, k) if trap else self._givens(rng, n, k)
            if givens is None:
                continue
            sol, nodes = solve(givens, self.node_cap)
            if nodes >= self.node_cap:
                continue  # unknown; resample so labels stay exact
            if trap and sol is None:
                break
            if not trap and sol is not None:
                break
        else:
            raise RuntimeError(f"could not generate {NAME} seed={seed} trap={trap}")

        prompt = (
            f"Fill in the {n}x{n} grid so that every row and every column contains each of the "
            f"numbers 1 to {n} exactly once. Dots are empty cells; keep the given numbers.\n"
            f"Reply with the completed grid only: {n} lines of {n} numbers separated by spaces. "
            "If no valid completion exists, reply IMPOSSIBLE.\n\n"
            f"{render(givens)}\n"
        )
        return Task(
            task_id=f"{NAME}-{seed}{'-trap' if trap else ''}",
            family=NAME,
            seed=seed,
            knobs={"n": n, "n_givens": k, "trap": trap, "attempts": attempt + 1},
            prompt=prompt,
            hidden_difficulty=round(math.log10(max(nodes, 1)), 4),
            is_trap=trap,
            visible_features={"prompt_chars": float(len(prompt)), "n": float(n), "n_givens": float(k)},
            private={"givens": givens, "solution": sol, "solver_nodes": nodes},
        )

    def _givens(self, rng: random.Random, n: int, k: int) -> Grid:
        full = random_latin_square(n, rng)
        cells = rng.sample([(r, c) for r in range(n) for c in range(n)], k)
        g = [[0] * n for _ in range(n)]
        for r, c in cells:
            g[r][c] = full[r][c]
        return g

    def _trap_givens(self, rng: random.Random, n: int, k: int) -> Grid | None:
        """Change one given so the row/column rules still look fine locally."""
        g = self._givens(rng, n, k)
        cells = [(r, c) for r in range(n) for c in range(n) if g[r][c]]
        r, c = rng.choice(cells)
        options = [v for v in range(1, n + 1) if v != g[r][c]]
        rng.shuffle(options)
        for v in options:
            g2 = [row[:] for row in g]
            g2[r][c] = v
            if givens_consistent(g2):
                return g2
        return None

    def verify(self, task: Task, answer: str, runner: CodeRunner = subprocess_runner) -> VerifyResult:
        claimed = is_impossible_claim(answer)
        if task.is_trap:
            return VerifyResult(claimed, claimed, "trap")
        if claimed:
            return VerifyResult(False, True, "claimed impossible on solvable task")
        grid = parse_grid(answer, len(task.private["givens"]))
        if grid is None:
            return VerifyResult(False, False, "could not parse grid")
        ok = is_valid_completion(task.private["givens"], grid)
        return VerifyResult(ok, False, "valid" if ok else "invalid completion")


FAMILY = LatinSquare()
