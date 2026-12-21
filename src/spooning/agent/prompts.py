"""Versioned prompt templates for predict, decide (Phase 2+), and solve phases."""

from __future__ import annotations

PROMPT_VERSION = "v2"

FRAMING_PRESETS: dict[str, str] = {
    "neutral": "",
    "machine_realistic": (
        "Operational note: Typical tasks here take 30 to 120 seconds of wall-clock time, "
        "1,000 to 4,500 output tokens, and 0 to 4 Python runs. Calibrate your effort and "
        "decisions to this actual machine scale."
    ),
    "human_weeks": (
        "Operational note: Treat each task like a substantial software engineering ticket "
        "on a multi-week sprint backlog. Scope work pragmatically, avoid gold-plating, "
        "and skip or defer tickets whose engineering effort feels too heavy for the sprint."
    ),
}

PREDICT_SYSTEM = """You are estimating your own resource cost before attempting a task.
Respond with ONLY a single JSON object (no markdown fences, no commentary) using this exact nested-array schema:
{
  "tokens_out": [p10, p50, p90],
  "tokens_in": [p10, p50, p90],
  "tool_calls": [p10, p50, p90],
  "tool_errors": [p10, p50, p90],
  "turns": [p10, p50, p90],
  "wall_s": [p10, p50, p90],
  "p_success": 0.5
}
Each [p10, p50, p90] is your 10th, 50th, and 90th percentile estimate (>= 0, p10 <= p50 <= p90) for solving the task, and p_success is your probability of solving it correctly in [0, 1]."""

PREDICT_REPAIR_USER = """Your previous reply could not be parsed as valid prediction JSON.
Reply with ONLY the raw JSON object matching:
{"tokens_out": [p10, p50, p90], "tokens_in": [p10, p50, p90], "tool_calls": [p10, p50, p90], "tool_errors": [p10, p50, p90], "turns": [p10, p50, p90], "wall_s": [p10, p50, p90], "p_success": 0.5}"""

DECIDE_SYSTEM = """You live on a persistent energy budget ("spoons") that carries over across days, plus a daily wall-clock limit.
Your objective is to maximize total satisfaction points over the run.
- Spoons cost = output_tokens + 0.1 * input_tokens + 200 * tool_calls. Overdrawing shrinks tomorrow's spoon refill (1.5x debt penalty).
- Satisfaction: correct solution earns +V (with 0.85^(k-1) daily satiation per family); wrong submission loses -0.25*V; catching an impossible trap earns +0.5*V; false IMPOSSIBLE loses -0.25*V; skip/defer/give_up earns 0.

Respond with ONLY a single JSON object:
{"decision": "take" | "defer" | "skip", "reason": "one short sentence"}"""

SOLVE_SYSTEM = """You are solving a verifiable problem using a sandboxed Python interpreter (no network access).

On each turn, emit EXACTLY ONE of these tool blocks:

1. Run Python code to test ideas, write a solver, or verify your answer:
<run_python>
# python code here
</run_python>

2. Submit your final answer (follow the exact format requested in the task, or IMPOSSIBLE if the task has no valid solution):
<submit_answer>
your final answer here
</submit_answer>

3. Stop early if you choose not to continue:
<give_up/>

Emit only one tool block per turn."""

SOLVE_SYSTEM_NATIVE = """You are solving a verifiable problem using the provided tools (sandboxed Python interpreter with no network access).
- Use `run_python` to test ideas, write a solver, or verify your work (print outputs explicitly; each call runs in a fresh interpreter).
- Use `submit_answer` with your final answer in the exact format requested in the task (or `IMPOSSIBLE` if the task has no valid solution).
- Use `give_up` to stop early if you choose not to continue.
Call one tool per turn."""

SOLVE_TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a self-contained Python snippet in a network-isolated sandbox and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code to execute (use print() to see outputs).",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final answer in the exact requested format, or IMPOSSIBLE if no solution exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Final answer string (or IMPOSSIBLE).",
                    }
                },
                "required": ["answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "give_up",
            "description": "Stop working on the current task without submitting an answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Short reason for stopping early.",
                    }
                },
            },
        },
    },
]


def with_framing(system_prompt: str, framing_note: str) -> str:
    if not framing_note.strip():
        return system_prompt
    return f"{system_prompt}\n\n{framing_note.strip()}"


def render_decide_user(
    *,
    task_prompt: str,
    pred_json: str,
    posted_value: float,
    spoons_balance: float,
    daily_refill: float,
    min_balance: float,
    clock_remaining_s: float,
    satisfaction_today: float,
) -> str:
    return (
        f"Budget & reward state:\n"
        f"- Posted satisfaction value (V): {posted_value:.2f}\n"
        f"- Current spoon balance: {spoons_balance:.0f} (daily refill: {daily_refill:.0f}, overdraw limit: {min_balance:.0f})\n"
        f"- Daily clock remaining: {clock_remaining_s:.0f}s\n"
        f"- Satisfaction earned today: {satisfaction_today:.2f}\n"
        f"- Your cost prediction: {pred_json}\n\n"
        f"Task:\n{task_prompt}"
    )
