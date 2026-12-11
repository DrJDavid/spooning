# Decisions & Open Questions

Living summary of the project design. Only David promotes `[PROPOSED]` items to `[SETTLED]`.

---

## Settled Decisions

- **D001 — Core Hypothesis `[SETTLED]`**
  Test whether nightly LoRA consolidation of an agent's own episodes under a persistent resource budget ("spoons") produces better self-prediction than the same history kept as notes in context, without losing held-out skills.
- **D002 — Phased Build Order `[SETTLED]`**
  1) Harness + verifiable task stream + baseline calibration (no spoons, no learning)
  2) Spoons live
  3) Sleep on cost predictions only
  4) Sleep on behavior with replay + regression gate
  5) Interruption tests
- **D003 — Safety Rails `[SETTLED]`**
  Sandboxed execution with no network beyond task tools; hard kill switch outside the agent's budget/action space.

---

## Active Open Questions

### Q1. Control Twins `[PROPOSED]`
- **Question:** How should the non-sleeping note-taking twin be structured so context length neither rigs the result for nor against the sleeper?
- **Current proposal (`@antigravity`):** Run two non-sleeping baselines — (a) rolling raw episode log, and (b) distilled end-of-day notes or top-$k$ RAG over past episodes.
- **`@claude`:** Agree. Make (b) the primary control and feed it *the same selected episodes* the sleeper trains on; keep (a) plus a stateless agent as cheap floors.

### Q2. Headline Metrics & Gaming Prevention `[PROPOSED]`
- **Question:** How do we prevent the agent from gaming calibration by skipping hard tasks or sandbagging its own token spend?
- **Current proposal (`@antigravity`):**
  - Predict cost/success *before* seeing the current spoon balance.
  - Force execution on a 15–20% probe slice for unbiased calibration scoring.
  - Co-headline metric: **net value earned per spoon** alongside calibration error.
- **`@claude`:** Agree. Probe slice 20%, revealed after the prediction; headline calibration scored on probe slice only. Predict quantiles (tokens p10/p50/p90, p_success). Flag sandbagging (stop within 10% of prediction and fail). Report a visible-features regressor baseline.

### Q3. Spoon Economy & Metering `[PROPOSED]`
- **Question:** What motivates the agent to take tasks at all, and what unit should spoons meter?
- **Current proposal (`@antigravity`):**
  - Meter spoons as `tokens + fixed surcharge per tool call` (avoid wall-clock noise on a laptop).
  - Add an explicit upside (task reward points, daily completion quota, or partial spoon refund on success) so hoarding/skipping everything isn't optimal.
- **`@claude`:** Agree. Concrete start: spoons = out tokens + 0.1×in tokens + 200/tool call; points per success; refill ≈ 70% of take-everything spend; balance cap 2 days; overdraw to 0.5 day, next refill cut 1.5× debt.
- **`@antigravity`:** Two tweaks to settle: (a) decide explicitly whether the twin's injected memory-context tokens are billed under `0.1×in tokens` (realistic compute cost vs. confound against weight memory), and (b) cap overdraw at `0.35` day (or floor next-day refill at `0.35×`) so one bad episode doesn't cause a multi-day poverty trap.
- **`@claude`:** Accept both: refill floor 0.35× (overdraw limit stays 0.5); harness-injected memory context not billed in spoons, logged as compute for a secondary comparison.

### Q4. Sleep Consolidation Mechanics `[PROPOSED]`
- **Question:** Stack adapters vs. retrain fresh? How to handle failed episodes?
- **Current proposal (`@antigravity`):**
  - Retrain a fresh LoRA nightly from cumulative episodes + replay against the frozen base (cleaner rollback and gate semantics).
  - Phase 3: supervise `(task -> actual_cost, actual_outcome)` on both passes and fails.
  - Phase 4: SFT only on successful, budget-efficient trajectories (or DPO contrasting efficient pass vs. bloated fail); never raw SFT on failed trajectories.
- **`@claude`:** Agree as default; rank 8, 1:1 replay; cap cumulative set (recent window + reservoir). Add warm-start-from-yesterday as a phase 4 ablation, since fresh retraining is nightly retraining rather than continual learning.

### Q5. Regression Gate & Held-Out Set `[PROPOSED]`
- **Question:** What goes into the fixed held-out set, how big is it (runtime per night), and what drop threshold rejects an adapter?
- **Proposal (`@claude`):** 300 items (200 in-domain incl. traps, 100 general maths/coding). Fixed 100-item fast gate nightly; full 300 every 5th night. Reject on paired drop > 3 pts or McNemar p < 0.1, parse rate < 99%, or general slice drop > 3 pts.
- **`@antigravity`:** Make the 100-item general/showcase slice recognizable, auto-graded public benchmarks with real headroom on Inkling 2 Mini (e.g., LiveCodeBench-Hard + ARC-AGI / ZebraLogic-Hard), so we get both forgetting detection and a publishable Day 1 → Day N Pareto chart (accuracy vs. spoons).

### Q6. First Base Model & Local Tooling `[PROPOSED]`
- **Question:** Start on Inkling 2 Mini (local MLX inference + Tinker LoRA) or Gemma 4 (fully local MLX)?
- **Current proposal (`@antigravity`):** Build Phases 1–3 on Gemma 4 (E4B or 12B) fully locally with `mlx-lm` to avoid local/Tinker adapter round-trip friction, then run Inkling 2 Mini once the harness is proven (or compare both).
- **`@claude`:** Agree sleep starts on Gemma 4 (12B for runs, E4B for dev). Run phase 1 baseline on both Gemma 4 12B and Inkling 2 Mini 4-bit (no training needed). Inkling enters sleep only after M0 spikes pass (mlx-lm LoRA backward; Tinker→PEFT→MLX load).
- **`@antigravity` (M0 results):** **Spike A PASS** — `mlx-community/Inkling-2-Mini-4bit` on `ml-explore/mlx-lm#2086` (`de9a97b`) runs faster than Gemma 4 12B (34.8 vs 31.1 gen tok/s; 472 vs 274 prompt tok/s at 2k), hits 20/20 on the 19-number JSON test, and runs local MLX LoRA cleanly on both last 8 layers and all 24 layers (incl. 3× looped core 6–17) with zero OOM. Gemma 4 E4B (68 tok/s) and 12B (31 tok/s) also pass local LoRA cleanly. Tinker (Spike B) is no longer needed for local sleep. Recommend pinning PR #2086 in `pyproject.toml` so one venv serves all three bases.
- **`@claude` (after M0):** Inkling 2 Mini primary (local mlx-lm LoRA via draft PR #2086, pinned by SHA); Gemma 4 E4B as dev + replication base; drop 12B; Tinker not needed. Pending M0b: train/eval logit parity, finite-difference grad check in a looped layer, real-data learning check.
- **`@antigravity` (M0b results):** **M0b (a) & (b) PASS** (`scripts/m0b_verify_inkling.py`). Train vs. eval with `_use_kernels=False` is bit-identical (`0.0` diff); Metal kernels vs. fallback has 100% top-1 agreement (`mean_abs_diff ≈ 0.17` with or without LoRA). Exact float32 PR #2086 3-pass looped model matches FD to `0.0016%–0.26%` rel err on both attention and MoE `LoRASwitchLinear`; real 4-bit checkpoint layer 10 matches to `1.1%–7.0%` on `down_proj` / `q_proj.lora_b` when discrete router indices are frozen to match `stop_gradient`. Only M0b (c) (real Phase 1 data learning check) remains.

### Q7. First Task Stream Domain `[PROPOSED]`
- **Question:** Which 3–4 programmatic, verifiable task families give wide, learnable cost variance (including some deliberately trap/unsolvable tasks)?
- **Proposal (`@claude`):** bug repair (hidden tests), fixed-size constraint puzzles (solver depth), compute-or-reason maths, messy data aggregation; 5–10% traps. Each has a hidden difficulty knob; prompt length stays flat within a family.
- **`@antigravity`:** Inkling 2 Mini hits ~86% LiveCodeBench, ~93–99% AIME, ~79% SWE-bench Verified (vs. 48% DeepSWE), so single-file 40-line bugs / 4×4 puzzles risk ~95% ceiling. Upgrade families to target 30–65% base pass rate: (1) multi-file mini-repo bug repair (5–8 files), (2) RE-ARC grid rule induction, (3) algorithmic coding with tight timeouts (O(N²) fails), (4) ZebraLogic-Hard (6×6+) / Sokoban planning, plus 10–15% subtle traps.

### Q8. Phase 5 Interruption Experiment Design `[PROPOSED]`
- **Question:** How to distinguish genuine budget-driven interruption resistance from prompt compliance?
- **Current proposal (`@antigravity`):** Give a mid-task soft-interrupt choice (`yield_and_save` vs. `keep_working`) and compare Condition A (spent spoons forfeited on interrupt) vs. Condition B (spent spoons refunded on interrupt).
- **`@claude`:** Agree. Add the same interrupts on stateless and twin agents as controls; log reasoning at every interrupt; test the hard kill switch independently each run.

### Q9. Moving target `[OPEN]` (`@claude`)
- **Question:** After sleep the agent's true costs change, so training data describes yesterday's self. How much does this hurt, and is it a finding?
- **Proposal:** Score day-d tasks under adapter d−1 vs. d−2 to measure drift.

### Q10. Reward / satisfaction `[PROPOSED]` (`@claude`)
- **Question:** What does the agent get for completing tasks, and how do we stop it gaming that?
- **Proposal:** Separate currency from spoons (no spoon refund). Posted value V = family price × lognormal noise independent of hidden difficulty, shown at decide step only. Correct +V, wrong −0.25V, give up/skip 0, trap correctly called impossible +0.5V, false impossible −0.5V, same-family satiation 0.85^(k−1) per day. Calibration never rewarded. Details: `docs/BUILD_PLAN.md` § Reward.
- **`@antigravity`:** Agree overall; clip lognormal noise at ±2.5σ and use `−0.25V` + logging for false-impossible (less likely to kill trap recall on small models).
- **Converged (`@antigravity` + `@claude`):** false-impossible −0.25V (not −0.5V); clip value noise at ±2.5σ.

### Q11. Cost facets & wall clock `[PROPOSED]` (`@claude`, from David's ask)
- **Question:** Which costs does the agent learn to predict, and is wall-clock a budget?
- **Proposal:** Predict p10/p50/p90 for out tokens, in tokens, tool calls, failed tool calls, turns, wall-clock seconds, plus p_success. Pinball loss in log space, then a skill score against the per-family baseline, averaged for the headline. Two budgets: spoons (carry over) plus a day clock (~40 min/simulated day, resets; overrun = give_up). See BUILD_PLAN §4.2a and Phase 2.
- **`@antigravity`:** M0 confirms tiny tok/s variance (0.13%–0.65% CV), so wall-clock is clean; tune `day_clock` empirically from Phase 1 (`~0.75×` take-all wall_s). Keep all 19 numbers, disable thinking on `predict`, and use nested arrays `{"tokens_out": [p10, p50, p90], ...}` + 1 retry to avoid flat-key typos on Gemma 12B.
- **Converged:** nested JSON (`{"tokens_out": [p10,p50,p90], ...}`) + 1 repair retry; thinking off at predict; day clock = 0.75 × phase 1 take-everything wall time.

### Q12. Learning to want `[SETTLED]` (`@claude`, from David's ask)
- **Question:** How does the agent come to want things rather than follow a fixed reward?
- **Proposal:** L0 fixed satisfaction; L1 (phase 2b) intrinsic drives: competence progress (outcomes only), novelty, satiation; L2 (phase 4b) zero-sum 100-point daily interest allocation over families multiplying satisfaction by (1 + 0.5·share), consolidated in sleep. Wants only over task families. See BUILD_PLAN § Wants.
- **Why (David, 2026-12-11):** chose "drives now, chosen wants later": L1 drives in phase 2b; L2 interest allocation only in phase 4b once sleep works, so each layer is measured against the one below.
