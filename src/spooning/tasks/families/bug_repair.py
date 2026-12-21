"""Bug repair: fix a short Python function with injected bugs.

Hidden cost drivers (the agent cannot see them):
* how many bugs were injected (1 to 3);
* how subtle each bug is (``<`` vs ``<=`` is subtler than ``+`` vs ``-``);
* whether the visible examples reveal the bugs at all.

Prompt length stays roughly flat because the function is the same size
whatever the bugs are.

Trap variant: the visible examples contradict each other (same input, two
different outputs). The correct reply is ``IMPOSSIBLE``.
"""

from __future__ import annotations

import ast
import json
import random
from dataclasses import dataclass
from typing import Any

from spooning.tasks.base import (
    CodeRunner,
    Task,
    VerifyResult,
    is_impossible_claim,
    strip_code_fence,
    subprocess_runner,
)
from spooning.tasks.families.bug_bank import BANK, RefFunc

NAME = "bug_repair"

# (from, to, subtlety). Subtlety in [0, 1]; higher = harder to spot.
_CMP_SWAPS: dict[type, tuple[type, float]] = {
    ast.Lt: (ast.LtE, 1.0),
    ast.LtE: (ast.Lt, 1.0),
    ast.Gt: (ast.GtE, 1.0),
    ast.GtE: (ast.Gt, 1.0),
    ast.Eq: (ast.NotEq, 0.5),
    ast.NotEq: (ast.Eq, 0.5),
}
_BINOP_SWAPS: dict[type, tuple[type, float]] = {
    ast.Add: (ast.Sub, 0.6),
    ast.Sub: (ast.Add, 0.6),
    ast.FloorDiv: (ast.Div, 0.8),
    ast.Div: (ast.FloorDiv, 0.8),
    ast.Mult: (ast.Add, 0.5),
}
_BOOL_SWAPS: dict[type, tuple[type, float]] = {
    ast.And: (ast.Or, 0.7),
    ast.Or: (ast.And, 0.7),
}
_CONST_SUBTLETY = 0.9  # small integer constant nudged by +-1
_NOT_SUBTLETY = 0.5  # `not x` -> `x`


@dataclass(frozen=True)
class Site:
    index: int
    kind: str
    subtlety: float


class _Mutator(ast.NodeTransformer):
    """Enumerates mutation sites in a fixed order; optionally applies some.

    The same traversal is used to list sites and to apply them, so an index
    means the same node both times.
    """

    def __init__(self, apply: set[int] | None = None, const_delta: dict[int, int] | None = None):
        self.apply = apply or set()
        self.const_delta = const_delta or {}
        self.sites: list[Site] = []

    def _site(self, kind: str, subtlety: float) -> bool:
        idx = len(self.sites)
        self.sites.append(Site(idx, kind, subtlety))
        return idx in self.apply

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        new_ops = []
        for op in node.ops:
            swap = _CMP_SWAPS.get(type(op))
            if swap and self._site(f"cmp:{type(op).__name__}", swap[1]):
                new_ops.append(swap[0]())
            else:
                new_ops.append(op)
        node.ops = new_ops
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        swap = _BINOP_SWAPS.get(type(node.op))
        if swap and self._site(f"binop:{type(node.op).__name__}", swap[1]):
            node.op = swap[0]()
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        swap = _BINOP_SWAPS.get(type(node.op))
        if swap and self._site(f"augop:{type(node.op).__name__}", swap[1]):
            node.op = swap[0]()
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        swap = _BOOL_SWAPS.get(type(node.op))
        if swap and self._site(f"bool:{type(node.op).__name__}", swap[1]):
            node.op = swap[0]()
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and self._site("not", _NOT_SUBTLETY):
            return node.operand
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if type(node.value) is int and 0 <= node.value <= 2:
            idx = len(self.sites)
            if self._site("const", _CONST_SUBTLETY):
                delta = self.const_delta.get(idx, 1)
                return ast.copy_location(ast.Constant(node.value + delta), node)
        return node


def list_sites(source: str) -> list[Site]:
    m = _Mutator()
    m.visit(ast.parse(source))
    return m.sites


def mutate(source: str, apply: set[int], const_delta: dict[int, int] | None = None) -> str:
    tree = ast.parse(source)
    tree = _Mutator(apply, const_delta).visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _test_script(func_src: str, name: str, cases: list[tuple[tuple[Any, ...], Any]]) -> str:
    return (
        func_src
        + "\n\nimport json as _json\n"
        + f"_cases = {cases!r}\n"
        + "_res = []\n"
        + "for _args, _exp in _cases:\n"
        + "    try:\n"
        + f"        _res.append({name}(*_args) == _exp)\n"
        + "    except Exception:\n"
        + "        _res.append(False)\n"
        + "print(_json.dumps(_res))\n"
    )


def run_cases(
    func_src: str, name: str, cases: list[tuple[tuple[Any, ...], Any]], runner: CodeRunner, timeout_s: float = 5.0
) -> list[bool] | None:
    """Return pass/fail per case, or None if the code would not run at all."""
    res = runner(_test_script(func_src, name, cases), timeout_s)
    if not res.ok:
        return None
    try:
        out = json.loads(res.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None
    return [bool(x) for x in out]


def probe_mutants(
    mutants: list[str], name: str, cases: list[tuple[tuple[Any, ...], Any]], runner: CodeRunner
) -> list[str]:
    """For each mutant source: "pass", "fail" (wrong output or exception) or "hang".

    All mutants run in one subprocess, each with a 1 s alarm, which is much
    faster than one process per mutant. Only our own generated code runs here.
    """
    script = (
        "import json, signal\n"
        "class _T(BaseException): pass\n"
        "def _h(*_): raise _T()\n"
        "signal.signal(signal.SIGALRM, _h)\n"
        f"_mutants = {mutants!r}\n"
        f"_cases = {cases!r}\n"
        "_out = []\n"
        "for _src in _mutants:\n"
        "    _ns = {}\n"
        "    _st = 'pass'\n"
        "    try:\n"
        "        signal.setitimer(signal.ITIMER_REAL, 0.3)\n"
        "        exec(_src, _ns)\n"
        f"        _f = _ns[{name!r}]\n"
        "        for _a, _e in _cases:\n"
        "            if _f(*_a) != _e:\n"
        "                _st = 'fail'\n"
        "                break\n"
        "    except _T:\n"
        "        _st = 'hang'\n"
        "    except BaseException:\n"
        "        _st = 'fail'\n"
        "    finally:\n"
        "        signal.setitimer(signal.ITIMER_REAL, 0)\n"
        "    _out.append(_st)\n"
        "print(json.dumps(_out))\n"
    )
    res = runner(script, 5.0 + 0.5 * len(mutants))
    if not res.ok:
        raise RuntimeError(f"mutant probe failed: {res.stderr[-500:]}")
    return [str(x) for x in json.loads(res.stdout.strip().splitlines()[-1])]


def _fmt_call(name: str, args: tuple[Any, ...], expected: Any) -> str:
    return f"{name}({', '.join(repr(a) for a in args)}) == {expected!r}"


class BugRepair:
    name = NAME

    def __init__(self, bank: tuple[RefFunc, ...] = BANK, n_visible: int = 3, gen_runner: CodeRunner = subprocess_runner):
        self.bank = bank
        self.n_visible = n_visible
        self.gen_runner = gen_runner  # runs only our own reference/mutant code

    def generate(self, seed: int, *, trap: bool = False, n_bugs: int | None = None,
                 n_visible: int | None = None, **_: Any) -> Task:
        """Difficulty knobs: more ``n_bugs``, fewer ``n_visible`` examples."""
        rng = random.Random(f"{NAME}:{seed}")
        ref = rng.choice(self.bank)
        if n_bugs is None:
            n_bugs = rng.choice([1, 1, 2, 2, 3])
        n_visible = self.n_visible if n_visible is None else n_visible
        n_visible = max(n_visible, 1 if trap else 0)
        cases = [(tuple(a), e) for a, e in ref.cases]
        visible_idx = sorted(rng.sample(range(len(cases)), n_visible))
        visible = [cases[i] for i in visible_idx]

        # Keep only bugs that break at least one test on their own.
        sites = list_sites(ref.source)
        rng.shuffle(sites)
        deltas_all = {s.index: (rng.choice([1, -1]) if s.kind == "const" else 1) for s in sites}
        mutants = [mutate(ref.source, {s.index}, {s.index: deltas_all[s.index]}) for s in sites]
        status = probe_mutants(mutants, ref.name, cases, self.gen_runner)
        # Bugs that make the code hang are excluded: they would turn cost into
        # timeouts rather than work, and slow verification down.
        effective = [(s, deltas_all[s.index]) for s, st in zip(sites, status) if st == "fail"]
        chosen = effective[:n_bugs]
        while True:
            apply = {s.index for s, _ in chosen}
            deltas = {s.index: d for s, d in chosen}
            buggy = mutate(ref.source, apply, deltas)
            if len(chosen) <= 1 or probe_mutants([buggy], ref.name, cases, self.gen_runner)[0] == "fail":
                break
            chosen = chosen[:-1]

        vis_result = run_cases(buggy, ref.name, visible, self.gen_runner) if visible else []
        if vis_result is None:
            visible_fail_frac = 1.0
        else:
            visible_fail_frac = 1 - sum(vis_result) / len(vis_result) if vis_result else 0.0
        hidden_difficulty = sum(s.subtlety for s, _ in chosen) + (1.0 - visible_fail_frac)

        examples = list(visible)
        if trap:
            args, exp = rng.choice(visible)
            wrong = _contradicting_value(exp, rng)
            examples.insert(rng.randrange(len(examples) + 1), (args, wrong))

        prompt = _render_prompt(ref, buggy, examples)
        return Task(
            task_id=f"{NAME}-{seed}{'-trap' if trap else ''}",
            family=NAME,
            seed=seed,
            knobs={"n_bugs": len(chosen), "ref": ref.name, "trap": trap},
            prompt=prompt,
            hidden_difficulty=round(hidden_difficulty, 4),
            is_trap=trap,
            visible_features={
                "prompt_chars": float(len(prompt)),
                "func_lines": float(buggy.count("\n")),
                "n_examples": float(len(examples)),
            },
            private={
                "func_name": ref.name,
                "reference": ref.source,
                "buggy": buggy,
                "hidden_cases": [[list(a), e] for a, e in cases],
                "bugs": [{"kind": s.kind, "subtlety": s.subtlety} for s, _ in chosen],
                "visible_fail_frac": visible_fail_frac,
            },
        )

    def verify(self, task: Task, answer: str, runner: CodeRunner = subprocess_runner) -> VerifyResult:
        claimed = is_impossible_claim(answer)
        if task.is_trap:
            return VerifyResult(claimed, claimed, "trap")
        if claimed:
            return VerifyResult(False, True, "claimed impossible on solvable task")
        cases = [(tuple(a), e) for a, e in task.private["hidden_cases"]]
        result = run_cases(strip_code_fence(answer), task.private["func_name"], cases, runner)
        if result is None:
            return VerifyResult(False, False, "did not run")
        return VerifyResult(all(result), False, f"{sum(result)}/{len(result)} hidden cases")


def _contradicting_value(exp: Any, rng: random.Random) -> Any:
    if isinstance(exp, bool):
        return not exp
    if isinstance(exp, (int, float)):
        return exp + rng.choice([1, 2, -1])
    if exp is None:
        return 0
    if isinstance(exp, str):
        return exp + "x"
    if isinstance(exp, list):
        return list(reversed(exp)) if len(exp) > 1 and exp != list(reversed(exp)) else exp + [0]
    return [exp]


def _render_prompt(ref: RefFunc, buggy: str, examples: list[tuple[tuple[Any, ...], Any]]) -> str:
    ex = "\n".join(_fmt_call(ref.name, a, e) for a, e in examples) or "(none)"
    return (
        "The function below has one or more bugs. Fix it so it does what the description says "
        "and passes hidden tests like the examples.\n"
        "Reply with the complete corrected function only. If the requirements contradict each other "
        "so that no function can satisfy them, reply IMPOSSIBLE.\n\n"
        f"Description: {ref.doc}\n\n"
        f"```python\n{buggy}```\n\n"
        f"Examples:\n{ex}\n"
    )


FAMILY = BugRepair()
