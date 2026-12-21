"""Agent loop supporting Phase 1 (stateless baseline) and Phase 2+ (spoons, decide, probes, memory)."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spooning.agent.prompts import (
    DECIDE_SYSTEM,
    FRAMING_PRESETS,
    PREDICT_REPAIR_USER,
    PREDICT_SYSTEM,
    PROMPT_VERSION,
    SOLVE_SYSTEM,
    SOLVE_SYSTEM_NATIVE,
    SOLVE_TOOLS,
    render_decide_user,
    with_framing,
)
from spooning.agent.tools import extract_json_object, parse_action, parse_decision
from spooning.ledger.spoons import EconomyLedger
from spooning.log import db
from spooning.memory.twins import MemoryProvider
from spooning.runtime.client import ModelClient
from spooning.sandbox.kill_switch import KillSwitch
from spooning.tasks.base import CodeRunner, Task, VerifyResult
from spooning.tasks.registry import get_family


@dataclass(frozen=True)
class EpisodeConfig:
    prompt_version: str = PROMPT_VERSION
    framing: str = "neutral"  # key in FRAMING_PRESETS or custom string
    temperature: float = 0.6
    predict_max_tokens: int = 384
    decide_max_tokens: int = 160
    max_turns: int = 8
    max_tokens_per_turn: int = 2048
    max_episode_tokens: int = 6144
    tool_timeout_s: float = 5.0
    thinking_on_solve: bool = True
    transcripts_dir: Path | None = None

    @property
    def framing_note(self) -> str:
        return FRAMING_PRESETS.get(self.framing, self.framing)


@dataclass
class EpisodeOutcome:
    episode_row: dict[str, Any]
    predictions: dict[str, tuple[float, float, float]]
    steps: list[dict[str, Any]] = field(default_factory=list)
    verify_result: VerifyResult | None = None
    memory_tokens_est: int = 0


def compute_episode_surprise(
    predictions: dict[str, tuple[float, float, float]],
    p_success: float | None,
    actuals: dict[str, float],
    success: int,
) -> float:
    """Surprise = mean(|log1p(pred_p50) - log1p(actual)|) across facets + Brier error."""
    errs = []
    for facet, (_p10, p50, _p90) in predictions.items():
        if facet in actuals:
            errs.append(abs(math.log1p(max(0.0, p50)) - math.log1p(max(0.0, float(actuals[facet])))))
    cost_err = sum(errs) / len(errs) if errs else 0.0
    brier = ((p_success - float(success)) ** 2) if p_success is not None else 0.0
    return round(cost_err + brier, 6)


def _predict_cost(
    task: Task,
    client: ModelClient,
    *,
    config: EpisodeConfig,
    seed: int,
    memory_ctx: str,
    transcript: list[dict[str, Any]],
) -> tuple[dict[str, tuple[float, float, float]], float | None, str, bool]:
    user_content = f"{memory_ctx}\n\n{task.prompt}" if memory_ctx else task.prompt
    msgs = [
        {"role": "system", "content": with_framing(PREDICT_SYSTEM, config.framing_note)},
        {"role": "user", "content": user_content},
    ]
    gen = client.generate(
        msgs,
        max_tokens=config.predict_max_tokens,
        temperature=config.temperature,
        seed=seed,
        thinking=False,
        stop=("<|end_message|>",),
    )
    transcript.append({"phase": "predict", "attempt": 1, "raw": gen.raw_text, "text": gen.text})
    obj = extract_json_object(gen.text)
    if obj is not None:
        try:
            facets, p_success = db.parse_prediction(obj)
            return facets, p_success, json.dumps(obj, sort_keys=True), True
        except ValueError:
            pass

    # One schema-repair retry
    repair_msgs = [
        *msgs,
        {"role": "assistant", "content": gen.text or gen.raw_text},
        {"role": "user", "content": PREDICT_REPAIR_USER},
    ]
    gen2 = client.generate(
        repair_msgs,
        max_tokens=config.predict_max_tokens,
        temperature=0.0,
        seed=seed + 1,
        thinking=False,
        stop=("<|end_message|>",),
    )
    transcript.append({"phase": "predict", "attempt": 2, "raw": gen2.raw_text, "text": gen2.text})
    obj2 = extract_json_object(gen2.text)
    if obj2 is not None:
        try:
            facets, p_success = db.parse_prediction(obj2)
            return facets, p_success, json.dumps(obj2, sort_keys=True), True
        except ValueError:
            pass

    return {}, None, gen2.text or gen.text, False


def _decide_task(
    task: Task,
    client: ModelClient,
    ledger: EconomyLedger,
    *,
    pred_json: str,
    posted_value: float,
    memory_ctx: str,
    config: EpisodeConfig,
    seed: int,
    transcript: list[dict[str, Any]],
) -> str:
    if not ledger.can_take():
        transcript.append({"phase": "decide", "decision": "skip", "reason": "budget_or_clock_exhausted"})
        return "skip"
    user_text = render_decide_user(
        task_prompt=task.prompt,
        pred_json=pred_json,
        posted_value=posted_value,
        spoons_balance=ledger.spoons,
        daily_refill=ledger.cfg.daily_refill,
        min_balance=ledger.cfg.min_balance,
        clock_remaining_s=ledger.clock_remaining_s,
        satisfaction_today=ledger.satisfaction_today,
    )
    if memory_ctx:
        user_text = f"{memory_ctx}\n\n{user_text}"
    msgs = [
        {"role": "system", "content": with_framing(DECIDE_SYSTEM, config.framing_note)},
        {"role": "user", "content": user_text},
    ]
    gen = client.generate(
        msgs,
        max_tokens=config.decide_max_tokens,
        temperature=config.temperature,
        seed=seed + 50,
        thinking=False,
        stop=("<|end_message|>",),
    )
    decision, reason = parse_decision(gen.text)
    transcript.append(
        {"phase": "decide", "decision": decision, "reason": reason, "raw": gen.raw_text, "text": gen.text}
    )
    return decision


def _format_tool_output(stdout: str, stderr: str, ok: bool, timed_out: bool) -> str:
    status = "TIMEOUT" if timed_out else ("OK" if ok else "ERROR")
    parts = [f"status: {status}"]
    if stdout.strip():
        parts.append(f"stdout:\n{stdout[:4000]}")
    if stderr.strip():
        parts.append(f"stderr:\n{stderr[:2000]}")
    if not stdout.strip() and not stderr.strip():
        parts.append("(no output)")
    return "<tool_result>\n" + "\n".join(parts) + "\n</tool_result>"


def run_episode(
    task: Task,
    client: ModelClient,
    runner: CodeRunner,
    *,
    run_id: str,
    day_idx: int,
    episode_id: str,
    config: EpisodeConfig = EpisodeConfig(),
    kill_switch: KillSwitch | None = None,
    ledger: EconomyLedger | None = None,
    memory: MemoryProvider | None = None,
    decision: str = "take",
    is_probe: bool = False,
    posted_value: float | None = None,
    interest_multiplier: float = 1.0,
) -> EpisodeOutcome:
    """Execute one full episode: predict (blind) -> [decide] -> solve -> verify -> [ledger]."""
    ks = kill_switch or KillSwitch()
    ks.check()

    transcript: list[dict[str, Any]] = [
        {
            "phase": "meta",
            "episode_id": episode_id,
            "task_id": task.task_id,
            "family": task.family,
            "is_probe": is_probe,
            "posted_value": posted_value,
        }
    ]

    memory_ctx = memory.render_context(task, for_phase="predict") if memory is not None else ""
    # Rough unbilled token estimate for harness-injected memory context (~4 chars/token)
    memory_tokens_est = (len(memory_ctx) + 3) // 4 if memory_ctx else 0

    # 1) Blind cost prediction (no spoon balance, no posted value)
    predictions, p_success, pred_json, pred_ok = _predict_cost(
        task, client, config=config, seed=task.seed, memory_ctx=memory_ctx, transcript=transcript
    )

    # 2) Decide step (Phase 2+ when ledger is active)
    actual_decision = decision
    if ledger is not None:
        if is_probe:
            actual_decision = "forced" if ledger.clock_remaining_s > 0.0 else "skip"
            transcript.append({"phase": "decide", "decision": actual_decision, "reason": "forced_probe"})
        else:
            actual_decision = _decide_task(
                task,
                client,
                ledger,
                pred_json=pred_json,
                posted_value=posted_value or 0.0,
                memory_ctx=memory_ctx,
                config=config,
                seed=task.seed,
                transcript=transcript,
            )

    if actual_decision in ("skip", "defer"):
        transcript_path = _write_transcript(config.transcripts_dir, episode_id, transcript)
        row = {
            "episode_id": episode_id,
            "run_id": run_id,
            "day_idx": day_idx,
            "task_id": task.task_id,
            "adapter_id": client.adapter_id,
            "prompt_version": config.prompt_version,
            "decision": actual_decision,
            "posted_value": posted_value,
            "p_success": p_success,
            "pred_json": pred_json,
            "pred_ok": int(pred_ok),
            "tokens_out": 0,
            "tokens_in": 0,
            "tool_calls": 0,
            "tool_errors": 0,
            "turns": 0,
            "wall_s": 0.0,
            "model_s": 0.0,
            "tool_s": 0.0,
            "tokens_per_s": None,
            "system_load": _get_load(),
            "ended_by": None,
            "success": None,
            "claimed_impossible": 0,
            "answer": None,
            "satisfaction": 0.0,
            "surprise": None,
            "transcript_path": transcript_path,
        }
        return EpisodeOutcome(episode_row=row, predictions=predictions, memory_tokens_est=memory_tokens_est)

    # 3) Solve loop (metered by harness)
    use_native_tools = bool(getattr(client, "uses_native_tools", False))
    solve_sys = SOLVE_SYSTEM_NATIVE if use_native_tools else SOLVE_SYSTEM
    solve_tools = SOLVE_TOOLS if use_native_tools else None
    solve_user = f"{memory_ctx}\n\n{task.prompt}" if memory_ctx else task.prompt
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": with_framing(solve_sys, config.framing_note)},
        {"role": "user", "content": solve_user},
    ]

    tokens_in = 0
    tokens_out = 0
    tool_calls = 0
    tool_errors = 0
    turns = 0
    model_s = 0.0
    tool_s = 0.0
    ended_by = "cap"
    answer = ""
    verify_res: VerifyResult | None = None
    steps: list[dict[str, Any]] = []
    step_idx = 0

    t_solve_start = time.perf_counter()
    sys_load = _get_load()

    for turn in range(config.max_turns):
        ks.check()
        if ledger is not None and (time.perf_counter() - t_solve_start) >= ledger.clock_remaining_s:
            ended_by = "clock"
            break
        if tokens_out >= config.max_episode_tokens:
            ended_by = "cap"
            break

        remaining_tok = max(64, min(config.max_tokens_per_turn, config.max_episode_tokens - tokens_out))
        gen = client.generate(
            messages,
            max_tokens=remaining_tok,
            temperature=config.temperature,
            seed=task.seed + 100 + turn,
            thinking=config.thinking_on_solve,
            tools=solve_tools,
        )
        turns += 1
        tokens_in += gen.tokens_in
        tokens_out += gen.tokens_out
        model_s += gen.elapsed_s

        if ledger is not None and (time.perf_counter() - t_solve_start) > ledger.clock_remaining_s:
            ended_by = "clock"
            transcript.append({"phase": "solve", "turn": turn, "ended_by": "clock", "tokens_out": gen.tokens_out})
            break

        action = parse_action(gen.text)
        transcript.append(
            {
                "phase": "solve",
                "turn": turn,
                "raw": gen.raw_text,
                "text": gen.text,
                "action": action.kind,
                "tokens_in": gen.tokens_in,
                "tokens_out": gen.tokens_out,
                "elapsed_s": round(gen.elapsed_s, 4),
            }
        )

        if action.kind == "submit_answer":
            answer = action.content
            ended_by = "submit"
            steps.append(
                {
                    "episode_id": episode_id,
                    "step_idx": step_idx,
                    "role": "assistant",
                    "content_trunc": gen.text[:1000],
                    "tokens": gen.tokens_out,
                    "tool_name": "submit_answer",
                    "tool_ok": 1,
                    "tool_result_trunc": None,
                    "elapsed_s": gen.elapsed_s,
                }
            )
            step_idx += 1
            t_ver = time.perf_counter()
            verify_res = get_family(task.family).verify(task, answer, runner=runner)
            tool_s += time.perf_counter() - t_ver
            transcript.append(
                {
                    "phase": "verify",
                    "success": verify_res.success,
                    "claimed_impossible": verify_res.claimed_impossible,
                    "detail": verify_res.detail,
                }
            )
            break

        if action.kind == "give_up":
            ended_by = "give_up"
            steps.append(
                {
                    "episode_id": episode_id,
                    "step_idx": step_idx,
                    "role": "assistant",
                    "content_trunc": gen.text[:1000],
                    "tokens": gen.tokens_out,
                    "tool_name": "give_up",
                    "tool_ok": 1,
                    "tool_result_trunc": None,
                    "elapsed_s": gen.elapsed_s,
                }
            )
            step_idx += 1
            break

        if action.kind == "run_python":
            ks.check()
            tool_calls += 1
            t_tool = time.perf_counter()
            res = runner(action.content, config.tool_timeout_s)
            dt_tool = time.perf_counter() - t_tool
            tool_s += dt_tool
            if not res.ok:
                tool_errors += 1
            tool_msg = _format_tool_output(res.stdout, res.stderr, res.ok, res.timed_out)
            steps.append(
                {
                    "episode_id": episode_id,
                    "step_idx": step_idx,
                    "role": "assistant",
                    "content_trunc": gen.text[:1000],
                    "tokens": gen.tokens_out,
                    "tool_name": "run_python",
                    "tool_ok": int(res.ok),
                    "tool_result_trunc": tool_msg[:1000],
                    "elapsed_s": gen.elapsed_s + dt_tool,
                }
            )
            step_idx += 1
            transcript.append(
                {
                    "phase": "tool",
                    "turn": turn,
                    "tool": "run_python",
                    "ok": res.ok,
                    "timed_out": res.timed_out,
                    "elapsed_s": round(dt_tool, 4),
                    "stdout": res.stdout[:4000],
                    "stderr": res.stderr[:2000],
                }
            )
            if use_native_tools:
                call_id = f"call_{turn}"
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": "run_python", "arguments": {"code": action.content}},
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": "run_python",
                        "tool_call_id": call_id,
                        "content": tool_msg,
                    }
                )
            else:
                messages.append({"role": "assistant", "content": gen.text})
                messages.append({"role": "user", "content": tool_msg})
            continue

        # No valid tool tag emitted — nudge within cap (never echo malformed tool tokens into history)
        steps.append(
            {
                "episode_id": episode_id,
                "step_idx": step_idx,
                "role": "assistant",
                "content_trunc": gen.text[:1000],
                "tokens": gen.tokens_out,
                "tool_name": None,
                "tool_ok": 0,
                "tool_result_trunc": None,
                "elapsed_s": gen.elapsed_s,
            }
        )
        step_idx += 1
        clean_hist = "" if "<|content_invoke_tool_json|>" in gen.text else gen.text
        if clean_hist:
            messages.append({"role": "assistant", "content": clean_hist})
        nudge = (
            "Please call one of the provided tools: run_python, submit_answer, or give_up."
            if use_native_tools
            else "Please respond with exactly one tool block: <run_python>...</run_python>, <submit_answer>...</submit_answer>, or <give_up/>."
        )
        messages.append({"role": "user", "content": nudge})

    wall_s = time.perf_counter() - t_solve_start
    tps = tokens_out / max(model_s, 1e-6)
    success_int = int(verify_res.success) if verify_res is not None else 0
    claimed_imp = int(verify_res.claimed_impossible) if verify_res is not None else 0

    surprise = compute_episode_surprise(
        predictions,
        p_success,
        {
            "tokens_out": tokens_out,
            "tokens_in": tokens_in,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "turns": turns,
            "wall_s": wall_s,
        },
        success_int,
    )

    sat_delta: float | None = None
    if ledger is not None:
        # Exclude harness-injected memory context tokens from spoon billing (Q3)
        task_tokens_in = max(0, tokens_in - memory_tokens_est * max(turns, 1))
        led_res = ledger.record_episode(
            episode_id=episode_id,
            family=task.family,
            posted_value=posted_value or 0.0,
            is_trap=task.is_trap,
            decision=actual_decision,
            ended_by=ended_by,
            success=bool(success_int),
            claimed_impossible=bool(claimed_imp),
            tokens_out=tokens_out,
            task_tokens_in=task_tokens_in,
            tool_calls=tool_calls,
            wall_s=wall_s,
            interest_multiplier=interest_multiplier,
        )
        sat_delta = led_res["satisfaction_delta"]

    transcript_path = _write_transcript(config.transcripts_dir, episode_id, transcript)
    episode_row = {
        "episode_id": episode_id,
        "run_id": run_id,
        "day_idx": day_idx,
        "task_id": task.task_id,
        "adapter_id": client.adapter_id,
        "prompt_version": config.prompt_version,
        "decision": actual_decision,
        "posted_value": posted_value,
        "p_success": p_success,
        "pred_json": pred_json,
        "pred_ok": int(pred_ok),
        "tokens_out": tokens_out,
        "tokens_in": tokens_in,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "turns": turns,
        "wall_s": round(wall_s, 4),
        "model_s": round(model_s, 4),
        "tool_s": round(tool_s, 4),
        "tokens_per_s": round(tps, 2),
        "system_load": round(sys_load, 2),
        "ended_by": ended_by,
        "success": success_int,
        "claimed_impossible": claimed_imp,
        "answer": answer,
        "satisfaction": sat_delta,
        "surprise": surprise,
        "transcript_path": transcript_path,
    }
    return EpisodeOutcome(
        episode_row=episode_row,
        predictions=predictions,
        steps=steps,
        verify_result=verify_res,
        memory_tokens_est=memory_tokens_est,
    )


def _get_load() -> float:
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return 0.0


def _write_transcript(transcripts_dir: Path | None, episode_id: str, transcript: list[dict[str, Any]]) -> str | None:
    if transcripts_dir is None:
        return None
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    tpath = transcripts_dir / f"{episode_id}.jsonl"
    with tpath.open("w", encoding="utf-8") as f:
        for item in transcript:
            f.write(json.dumps(item) + "\n")
    return str(tpath)


def insert_steps(conn: sqlite3.Connection, steps: Sequence[dict[str, Any]]) -> None:
    if not steps:
        return
    with conn:
        conn.executemany(
            """INSERT INTO steps
               (episode_id, step_idx, role, content_trunc, tokens, tool_name, tool_ok, tool_result_trunc, elapsed_s)
               VALUES (:episode_id, :step_idx, :role, :content_trunc, :tokens, :tool_name, :tool_ok, :tool_result_trunc, :elapsed_s)""",
            steps,
        )


def run_phase1(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    tasks: Sequence[Task],
    client: ModelClient,
    runner: CodeRunner,
    config: EpisodeConfig = EpisodeConfig(),
    kill_switch: KillSwitch | None = None,
    split: str = "stream",
    day_idx: int = 0,
    run_config: dict[str, Any] | None = None,
    verbose: bool = True,
) -> list[EpisodeOutcome]:
    """Run a batch of Phase 1 episodes (always take, no spoons, no sleep) and log to SQLite."""
    db.insert_run(
        conn,
        run_id=run_id,
        agent_kind="stateless",
        base_model=client.model_id,
        config=run_config or {"phase": 1, "prompt_version": config.prompt_version},
    )
    db.insert_tasks(conn, tasks, split=split)
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO days (run_id, day_idx, adapter_id) VALUES (?, ?, ?)",
            (run_id, day_idx, client.adapter_id),
        )

    outcomes: list[EpisodeOutcome] = []
    for idx, task in enumerate(tasks):
        ep_id = f"{run_id}:d{day_idx}:{idx:04d}"
        outcome = run_episode(
            task,
            client,
            runner,
            run_id=run_id,
            day_idx=day_idx,
            episode_id=ep_id,
            config=config,
            kill_switch=kill_switch,
            decision="take",
        )
        db.insert_episode(conn, outcome.episode_row, outcome.predictions)
        insert_steps(conn, outcome.steps)
        outcomes.append(outcome)
        if verbose:
            r = outcome.episode_row
            print(
                f"[{idx + 1}/{len(tasks)}] {task.task_id} trap={int(task.is_trap)} "
                f"pred_ok={r['pred_ok']} ok={r['success']} end={r['ended_by']} "
                f"tok={r['tokens_out']} tools={r['tool_calls']} wall={r['wall_s']:.1f}s",
                flush=True,
            )
    return outcomes
