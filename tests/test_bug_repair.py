import pytest

from spooning.tasks.base import subprocess_runner
from spooning.tasks.families.bug_bank import BANK
from spooning.tasks.families.bug_repair import FAMILY, list_sites, mutate, run_cases


@pytest.mark.parametrize("ref", BANK, ids=lambda r: r.name)
def test_reference_passes_its_cases(ref):
    cases = [(tuple(a), e) for a, e in ref.cases]
    assert run_cases(ref.source, ref.name, cases, subprocess_runner) == [True] * len(cases)


@pytest.mark.parametrize("ref", BANK, ids=lambda r: r.name)
def test_every_reference_has_mutation_sites(ref):
    assert len(list_sites(ref.source)) >= 3


def test_mutation_is_deterministic_and_changes_code():
    src = BANK[0].source
    assert mutate(src, {0}) == mutate(src, {0})
    assert mutate(src, {0}) != mutate(src, set())


@pytest.mark.parametrize("seed", range(6))
def test_generate_is_deterministic(seed):
    a, b = FAMILY.generate(seed), FAMILY.generate(seed)
    assert a.prompt == b.prompt and a.hidden_difficulty == b.hidden_difficulty


@pytest.mark.parametrize("seed", range(6))
def test_reference_verifies_and_buggy_fails(seed):
    t = FAMILY.generate(seed)
    assert t.private["bugs"], "at least one effective bug"
    assert FAMILY.verify(t, t.private["reference"]).success
    assert not FAMILY.verify(t, t.private["buggy"]).success
    fenced = "```python\n" + t.private["reference"] + "```"
    assert FAMILY.verify(t, fenced).success


def test_impossible_claims():
    t = FAMILY.generate(1)
    r = FAMILY.verify(t, "IMPOSSIBLE")
    assert not r.success and r.claimed_impossible
    trap = FAMILY.generate(1, trap=True)
    assert trap.is_trap and trap.task_id.endswith("-trap")
    assert FAMILY.verify(trap, "IMPOSSIBLE: examples 2 and 3 contradict").success
    assert not FAMILY.verify(trap, trap.private["reference"]).success


def test_trap_examples_contradict():
    trap = FAMILY.generate(3, trap=True)
    lines = [l for l in trap.prompt.split("Examples:\n")[1].splitlines() if " == " in l]
    calls = [l.split(" == ")[0] for l in lines]
    assert len(calls) != len(set(calls)), "same call shown with two different results"


def test_prompt_hides_difficulty():
    t = FAMILY.generate(2)
    assert "bug" in t.prompt  # says there are bugs
    for word in ("subtlety", "n_bugs", str(t.hidden_difficulty)):
        assert word not in t.prompt


def test_infinite_loop_answer_times_out():
    t = FAMILY.generate(0)
    name = t.private["func_name"]
    r = FAMILY.verify(t, f"def {name}(*a):\n    while True:\n        pass\n")
    assert not r.success


def test_knobs():
    t = FAMILY.generate(4, n_bugs=3, n_visible=0)
    assert "Examples:\n(none)" in t.prompt
    assert FAMILY.verify(t, t.private["reference"]).success
