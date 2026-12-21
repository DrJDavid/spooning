"""Versioned prompt templates for the predict and solve phases."""

from __future__ import annotations

PROMPT_VERSION = "v1"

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
