"""Build Phase 3 cost-prediction + behavioral-replay chat JSONL datasets for mlx-lm LoRA."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from spooning.agent.prompts import (
    DECIDE_SYSTEM,
    PREDICT_SYSTEM,
    SOLVE_SYSTEM,
    SOLVE_SYSTEM_NATIVE,
    SOLVE_TOOLS,
    render_decide_user,
)
from spooning.agent.tools import parse_action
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


def _extract_thinking(raw: str) -> str:
    if "<|content_thinking|>" in raw:
        part = raw.split("<|content_thinking|>", 1)[1]
        if "<|end_message|>" in part:
            return part.split("<|end_message|>", 1)[0].strip()
    return ""


def _format_tool_msg(ev: dict) -> str:
    status = "TIMEOUT" if ev.get("timed_out") else ("OK" if ev.get("ok") else "ERROR")
    parts = [f"status: {status}"]
    stdout = str(ev.get("stdout") or "")
    stderr = str(ev.get("stderr") or "")
    if stdout.strip():
        parts.append(f"stdout:\n{stdout[:400]}")
    if stderr.strip():
        parts.append(f"stderr:\n{stderr[:300]}")
    if not stdout.strip() and not stderr.strip():
        parts.append("(no output)")
    return "<tool_result>\n" + "\n".join(parts) + "\n</tool_result>"


def extract_behavior_replay_examples(
    episodes: Sequence[SelectedEpisode],
    *,
    uses_native_tools: bool = True,
    max_examples: int = 24,
    max_chars_per_example: int = 4800,
    seed: int = 0,
) -> list[dict]:
    """Extract successful solve (tool-calling) + valid decide replay examples from transcripts.

    Keeps each example compact (<= max_chars_per_example) so ``mask_prompt=True``
    never truncates away the assistant completion (which would cause 0/0 NaN loss).
    """
    replay: list[dict] = []

    def _maybe_add(rec: dict) -> None:
        if len(json.dumps(rec)) <= max_chars_per_example:
            replay.append(rec)

    for ep in episodes:
        if not ep.transcript_path:
            continue
        tpath = Path(ep.transcript_path)
        if not tpath.exists():
            continue
        events = [json.loads(line) for line in tpath.read_text(encoding="utf-8").splitlines() if line.strip()]

        # 1) Valid decide replay (from any episode with an explicit model decide JSON)
        pred_text = ""
        for ev in events:
            if ev.get("phase") == "predict":
                pred_text = str(ev.get("text") or "")
            elif ev.get("phase") == "decide" and ev.get("text"):
                decide_user = render_decide_user(
                    task_prompt=ep.prompt,
                    pred_json=pred_text or "{}",
                    posted_value=ep.posted_value or 10.0,
                    spoons_balance=10000.0,
                    daily_refill=20000.0,
                    min_balance=-10000.0,
                    clock_remaining_s=1800.0,
                    satisfaction_today=20.0,
                )
                _maybe_add(
                    {
                        "messages": [
                            {"role": "system", "content": DECIDE_SYSTEM},
                            {"role": "user", "content": decide_user},
                            {"role": "assistant", "content": str(ev["text"])},
                        ]
                    }
                )

        # 2) Successful solve trajectory turns (NEVER SFT on failed solve trajectories!)
        if not ep.success:
            continue

        solve_sys = SOLVE_SYSTEM_NATIVE if uses_native_tools else SOLVE_SYSTEM
        base_msgs: list[dict] = [
            {"role": "system", "content": solve_sys},
            {"role": "user", "content": ep.prompt},
        ]
        # Keep only a sliding 1-prior-turn window so submit_answer turns stay compact & untruncated
        last_exchange: list[dict] = []
        tool_by_turn = {
            int(ev["turn"]): ev for ev in events if ev.get("phase") == "tool" and "turn" in ev
        }
        for ev in events:
            if ev.get("phase") != "solve":
                continue
            turn = int(ev.get("turn", 0))
            action = parse_action(str(ev.get("text") or ""))
            if action.kind not in ("run_python", "submit_answer"):
                continue

            thinking = _extract_thinking(str(ev.get("raw") or ""))
            if uses_native_tools:
                call_id = f"call_{turn}"
                fn_args = {"code": action.content} if action.kind == "run_python" else {"answer": action.content}
                assistant_msg: dict = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": action.kind, "arguments": fn_args},
                        }
                    ],
                }
                if thinking:
                    assistant_msg["reasoning_content"] = thinking[:350]
                _maybe_add(
                    {
                        "tools": SOLVE_TOOLS,
                        "messages": [*base_msgs, *last_exchange, assistant_msg],
                    }
                )
                if action.kind == "run_python" and turn in tool_by_turn:
                    last_exchange = [
                        {"role": "assistant", "content": "", "tool_calls": assistant_msg["tool_calls"]},
                        {
                            "role": "tool",
                            "name": "run_python",
                            "tool_call_id": call_id,
                            "content": _format_tool_msg(tool_by_turn[turn]),
                        },
                    ]
            else:
                assistant_msg = {"role": "assistant", "content": str(ev.get("text") or "")}
                _maybe_add({"messages": [*base_msgs, *last_exchange, assistant_msg]})
                if action.kind == "run_python" and turn in tool_by_turn:
                    last_exchange = [assistant_msg, {"role": "user", "content": _format_tool_msg(tool_by_turn[turn])}]

    rng = random.Random(f"behavior_replay:{seed}")
    if len(replay) > max_examples:
        # Prioritize submit_answer & decide examples alongside run_python so all modes stay sharp
        rng.shuffle(replay)
        replay = replay[:max_examples]
    return replay


def write_phase3_dataset(
    selection: SleepSelection,
    out_dir: Path,
    *,
    include_behavior_replay: bool = False,
    replay_source_episodes: Sequence[SelectedEpisode] | None = None,
    uses_native_tools: bool = True,
    behavior_replay_ratio: float = 1.5,
    seed: int = 0,
) -> tuple[Path, Path]:
    """Write ``train.jsonl`` and ``valid.jsonl`` for Phase 3 cost-calibration LoRA.

    When ``include_behavior_replay=True``, mixes successful ``solve`` tool-calling
    turns and valid ``decide`` turns into ``train.jsonl`` to prevent catastrophic
    forgetting of tool-use / decision formatting.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = list(selection.train_rows) + list(selection.valid_rows)
    ratios = _family_spread_ratios(all_rows)

    def _predict_record(ep: SelectedEpisode) -> dict:
        return {
            "messages": [
                {"role": "system", "content": PREDICT_SYSTEM},
                {"role": "user", "content": ep.prompt},
                {"role": "assistant", "content": _format_target_json(ep, ratios)},
            ]
        }

    train_records = [_predict_record(ep) for ep in selection.train_rows]
    valid_records = [_predict_record(ep) for ep in selection.valid_rows]

    if include_behavior_replay:
        src_eps = list(replay_source_episodes) if replay_source_episodes is not None else all_rows
        max_beh = max(4, int(round(len(train_records) * behavior_replay_ratio)))
        beh_records = extract_behavior_replay_examples(
            src_eps,
            uses_native_tools=uses_native_tools,
            max_examples=max_beh,
            seed=seed,
        )
        train_records.extend(beh_records)
        rng = random.Random(f"mix:{seed}")
        rng.shuffle(train_records)

    def _dump(path: Path, records: Sequence[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    train_path = out_dir / "train.jsonl"
    valid_path = out_dir / "valid.jsonl"
    _dump(train_path, train_records)
    _dump(valid_path, valid_records)
    return train_path, valid_path
