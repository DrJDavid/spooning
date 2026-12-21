"""Tests for external memory control twins."""

from __future__ import annotations

from spooning.memory import MemoryRecord, NotesRetrievalMemory, RawLogMemory, StatelessMemory, make_memory
from spooning.tasks.registry import make_stream


def _rec(ep_id: str, fam: str, snippet: str, tok: int, ok: bool) -> MemoryRecord:
    return MemoryRecord(
        episode_id=ep_id,
        family=fam,
        prompt_snippet=snippet,
        tokens_out=tok,
        tokens_in=500,
        tool_calls=1,
        tool_errors=0,
        turns=2,
        wall_s=tok / 35.0,
        success=ok,
        ended_by="submit",
    )


def test_stateless_and_factory():
    task = next(make_stream(seed=1, n=1))
    mem = make_memory("sleeper")
    assert isinstance(mem, StatelessMemory)
    mem.observe_day([_rec("e1", task.family, task.prompt[:50], 1000, True)], [])
    assert mem.render_context(task) == ""


def test_raw_log_respects_window_and_char_cap():
    task = next(make_stream(seed=1, n=1))
    mem = RawLogMemory(max_records=3, max_chars=400)
    recs = [_rec(f"e{i}", "bug_repair", f"fix func {i}", 1000 + i * 100, True) for i in range(5)]
    mem.observe_day([], recs)
    ctx = mem.render_context(task)
    assert "fix func 4" in ctx
    assert "fix func 0" not in ctx
    assert len(ctx) <= 400


def test_notes_retrieval_distills_and_deduplicates():
    tasks = list(make_stream(seed=3, n=2, trap_rate=0.0))
    mem = NotesRetrievalMemory(top_k=2)
    r1 = _rec("e1", "bug_repair", "fix binary search off by one", 1200, True)
    r2 = _rec("e2", "latin_square", "complete 6x6 latin square grid", 3500, False)
    r3 = _rec("e3", "bug_repair", "fix merge intervals edge case", 1800, True)
    mem.observe_day([r1, r2, r3], [r1, r2, r3])
    mem.observe_day([r1], [r1])  # duplicate ignored

    ctx = mem.render_context(tasks[0])
    assert "Distilled calibration notes" in ctx
    assert "bug_repair (n=2, pass=100%)" in ctx
    assert "latin_square (n=1, pass=0%)" in ctx
    assert "Most similar past episodes:" in ctx
