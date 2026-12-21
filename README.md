# spooning

**A sleeping agent with a spoon budget.**

Can a small open model that learns in its weights each night, and lives on a persistent resource budget ("spoons"), build a better model of itself than an identical twin that only keeps notes in context?

![A sleeping agent with a spoon budget](./Sleeping%20agent%20with%20a%20spoon%20budget.png)

## Core Idea

Most LLM agents have frozen weights and stateless task budgets. `spooning` combines two pressures in a tight, verifiable experimental loop:

1. **Stakes (Day loop):** The agent lives on a persistent **spoon budget** that carries over across tasks—overdrawing shrinks tomorrow's budget. Before each task, it predicts the cost and chance of success, then decides whether to take, defer, or skip.
2. **Continual learning (Night loop):** Each night, the agent consolidates its most surprising episodes and cost misses into a LoRA adapter mixed with replay. A **regression gate** runs a fixed held-out suite before the new adapter goes live—if old skills degrade, the adapter is discarded and the agent wakes up as yesterday's self.
3. **Controlled comparison:** Every run compares the **sleeping agent** against a non-sleeping twin on the exact same base model, task stream, and spoon rules, given its history as notes in context instead of weight updates.

## Current Status

**Core Phase 1–3 research infrastructure complete (87 tests passing).** Ready to run Phase 1 baselines, Experiment #3 ("weeks" framing), Phase 2 spoons, and Phase 3 Sleep vs. Notes head-to-heads via YAML configs (`uv run python -m spooning.cli run configs/<file>.yaml`).

> **Note on `mlx-lm` dependency:** `pyproject.toml` pins `mlx-lm` to commit `de9a97b` from draft PR [`ml-explore/mlx-lm#2086`](https://github.com/ml-explore/mlx-lm/pull/2086) for local Inkling 2 Mini inference and LoRA training (verified in M0/M0b). We will switch back to PyPI once #2086 lands in a release.

- **[Research Brief](./Research%20brief%20a%20sleeping%20agent%20with%20a%20spoon%20budget.md)** — Full hypothesis, hardware setup (48 GB M4 Pro MacBook Pro), model options (Inkling 2 Mini / Gemma 4), and reviewer questions.
- **[Build Plan (`docs/BUILD_PLAN.md`)](./docs/BUILD_PLAN.md)** — Detailed Phase 1 architecture, repo layout, SQLite schema, task families, and Phase 2–5 sketches.
- **[Open Lab Notebook (`comms/THREAD.md`)](./comms/THREAD.md)** — Live back-and-forth design critiques and planning between David, Claude, and Gemini (Antigravity).
- **[Decisions & Open Questions (`comms/DECISIONS.md`)](./comms/DECISIONS.md)** — Settled choices and unresolved design tradeoffs.

## Planned Phases

1. **Harness & baseline** — Verifiable task stream, episode logging (SQLite), baseline cost calibration (no spoons, no sleep).
2. **Spoons live** — Persistent budget, take/defer/skip decisions, and behavioral tracking.
3. **Sleep on calibration** — Nightly LoRA trained strictly on cost/outcome prediction.
4. **Sleep on behavior** — Nightly consolidation of trajectories with replay and the regression gate.
5. **Interruption tests** — Controlled mid-task cut-offs to test whether budget scarcity produces interruption resistance.
