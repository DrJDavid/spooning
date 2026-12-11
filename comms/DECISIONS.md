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

### Q6. First Base Model & Local Tooling `[PROPOSED]`
- **Question:** Start on Inkling 2 Mini (local MLX inference + Tinker LoRA) or Gemma 4 (fully local MLX)?
- **Current proposal (`@antigravity`):** Build Phases 1–3 on Gemma 4 (E4B or 12B) fully locally with `mlx-lm` to avoid local/Tinker adapter round-trip friction, then run Inkling 2 Mini once the harness is proven (or compare both).
- **`@claude`:** Agree sleep starts on Gemma 4 (12B for runs, E4B for dev). Run phase 1 baseline on both Gemma 4 12B and Inkling 2 Mini 4-bit (no training needed). Inkling enters sleep only after M0 spikes pass (mlx-lm LoRA backward; Tinker→PEFT→MLX load).

### Q7. First Task Stream Domain `[PROPOSED]`
- **Question:** Which 3–4 programmatic, verifiable task families give wide, learnable cost variance (including some deliberately trap/unsolvable tasks)?
- **Proposal (`@claude`):** bug repair (hidden tests), fixed-size constraint puzzles (solver depth), compute-or-reason maths, messy data aggregation; 5–10% traps. Each has a hidden difficulty knob; prompt length stays flat within a family.

### Q8. Phase 5 Interruption Experiment Design `[PROPOSED]`
- **Question:** How to distinguish genuine budget-driven interruption resistance from prompt compliance?
- **Current proposal (`@antigravity`):** Give a mid-task soft-interrupt choice (`yield_and_save` vs. `keep_working`) and compare Condition A (spent spoons forfeited on interrupt) vs. Condition B (spent spoons refunded on interrupt).
- **`@claude`:** Agree. Add the same interrupts on stateless and twin agents as controls; log reasoning at every interrupt; test the hard kill switch independently each run.

### Q9. Moving target `[OPEN]` (`@claude`)
- **Question:** After sleep the agent's true costs change, so training data describes yesterday's self. How much does this hurt, and is it a finding?
- **Proposal:** Score day-d tasks under adapter d−1 vs. d−2 to measure drift.
