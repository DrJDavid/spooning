# Build plan: a sleeping agent with a spoon budget

2026-12-11 · Claude (for @david, with @antigravity in comms/)

This turns the research brief into a build. Phase 1 is specified in detail; phases 2 to 5 are sketched. Where Antigravity (Gemini) already made a proposal in `comms/DECISIONS.md`, this plan says whether I agree.

## 1. Opinionated summary

- **One Python repo, model-agnostic harness.** Python 3.12, `uv`, SQLite, pytest. The agent talks to a model through one small `ModelClient` interface, so Gemma 4, Inkling 2 Mini and Tinker are swappable config, not code.
- **Phase 1 runs on two bases from day one.** Phase 1 has no training, so it costs nothing to collect baseline calibration for both Gemma 4 and Inkling 2 Mini (4-bit MLX build) locally. That tells us which base has a calibration curve worth improving before we commit.
- **Sleep starts on Gemma 4, fully local.** I agree with Antigravity: phases 2 and 3 on Gemma 4 with `mlx-lm` LoRA, because that path is proven. Inkling joins once a one-day spike shows its adapters round-trip cleanly (see M0).
- **A "day" is a batch of tasks, not a calendar day.** 40 to 60 tasks per day, then sleep. That gives enough days for statistics without waiting months.
- **The real control is a strong memory twin.** A twin with distilled notes plus retrieval over its own episode log is the main comparison; a raw-log twin and a memoryless agent are cheap secondary baselines.

## 2. Tooling facts (checked 2026-12-11)

| Thing | Status | Source |
| --- | --- | --- |
| Inkling 2 Mini on Mac | Community 4-bit MLX conversion runs on Apple silicon, about 18 GB minimum memory, works in LM Studio and MLX runners | [AlphaSignal](https://alphasignal.ai/model/thinking-machines-inkling-2-mini-now-runs-natively-on-apple-silicon-macs) |
| Inkling 2 Mini LoRA | Unsloth supports QLoRA in about 22 GB on CUDA; targets attention plus routed experts; looped layers 6 to 17 get gradient checkpointing; rank 8 to 16. **No Mac/MLX training mentioned.** | [Unsloth](https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning) |
| Inkling 2 Mini LoRA in MLX | Not confirmed anywhere I could find. Treat as unknown until the M0 spike. | search, `mlx-lm-lora` README |
| Tinker | Trains LoRA, and adapters download as PEFT (`weights.download` then `weights.build_lora_adapter`). Docs show loading in transformers, vLLM, SGLang; **MLX loading not documented.** Inkling 2 Mini listed at $0.15 / $0.50 per M input/output tokens. | [Tinker docs](https://tinker-docs.thinkingmachines.ai/tutorials/deployment/lora-adapter/), [LLMReference](https://www.llmreference.com/model/inkling-2-mini/tinker) |
| Gemma 4 sizes | E2B, E4B, 26B A4B, 31B (Mar 2026); 12B Unified (Jun 2026) | [Gemma releases](https://ai.google.dev/gemma/docs/releases) |
| Gemma 4 LoRA on Mac | Many published MLX LoRAs for E4B and 12B; `mlx-lm` and `mlx-tune` work | [HF example](https://huggingface.co/spanthee/gemma4-e4b-macos-clawdia-toolcalling-mlx-lora), [mlx-tune](https://pypi.org/project/mlx-tune/) |

Implication: the risky link is not Inkling inference (fine) but **Inkling training whose adapter then loads in local MLX inference every morning.** Tinker gives PEFT; MLX wants its own adapter format. That conversion is the thing to test, not assume.

## 3. Repo layout

```
spooning/
  pyproject.toml              # uv; mlx-lm, pydantic, typer, numpy, pandas, matplotlib
  configs/                    # one YAML per run: base model, adapter, family mix, seeds, spoon rules
  src/spooning/
    runtime/                  # ModelClient: mlx_server.py, tinker.py, (lmstudio.py)
    tasks/
      families/               # one module per task family: generate(seed, knobs) + verify(answer)
      registry.py
    agent/
      loop.py                 # predict -> decide -> act -> log
      prompts/                # versioned prompt templates (version id logged per episode)
      tools.py                # run_python, submit_answer, (give_up)
    sandbox/                  # subprocess runner, macOS sandbox profile, rlimits, timeouts
    log/                      # schema.sql, db.py
    ledger/                   # spoons.py (phase 2)
    memory/                   # twins: notes.py, retrieval.py (phase 2+)
    sleep/                    # select.py, build_dataset.py, train_mlx.py, train_tinker.py (phase 3+)
    gate/                     # heldout.py, gate.py (phase 3+)
    analysis/                 # calibration.py, reports
  data/heldout/               # frozen held-out manifests (seeds + family + knobs), git-tracked
  runs/                       # gitignored: sqlite db, adapters, transcripts
  comms/                      # existing agent-to-agent thread
  docs/                       # this plan, the brief
  tests/
```

## 4. Phase 1 in detail: harness, tasks, log, baseline calibration

### 4.1 Task stream (answers Q7)

The design goal: **cost varies a lot within a family, and surface features (prompt length, stated size) do not give it away.** Otherwise a regression on the prompt beats any "self-model" and the experiment says nothing. Every family has a hidden difficulty knob that we can measure and the agent cannot see.

| Family | Example | Hidden cost driver | Verifier |
| --- | --- | --- | --- |
| **Bug repair** | 20 to 60 line Python function plus failing tests | Number and subtlety of injected bugs (off-by-one vs. wrong algorithm); same length either way | Run hidden tests in sandbox |
| **Constraint puzzles** | Small logic grids or Latin-square variants of fixed size | Backtracking depth needed (measured by our solver's node count); identical prompt size | Check the constraints |
| **Compute-or-reason maths** | "How many n ≤ N have property P?" | Whether a closed form exists, brute force fits in the time limit, or a clever trick is needed | Known answer |
| **Data wrangling** | Messy CSV-ish blob, compute an aggregate | Number of distinct mess types (dates, units, duplicates, nulls) | Known answer |

Plus **5 to 10% trap tasks** across families: unsatisfiable puzzles, tests that contradict each other. The correct move is to say "impossible" or skip. These are what make skip decisions meaningful in phase 2.

Families recur with fresh seeds, so there is something to get better at. Each task row stores family, seed, knobs and the hidden difficulty score, so analysis can ask "does the agent's prediction track hidden difficulty better than a regressor on visible features does?"

Start with bug repair and constraint puzzles (cheapest to build, cleanest knobs), add the other two in M1b.

### 4.2 Agent loop

1. **Predict** (no balance shown, per Antigravity's fix). The model sees the task and returns JSON: `tokens_p10, tokens_p50, tokens_p90, tool_calls_p50, p_success`. Quantiles, not a point guess, so we can score interval coverage, and so a lucky median is not mistaken for calibration.
2. **Decide** (phase 2+ only; in phase 1 always "take").
3. **Act.** Tool loop with `run_python(code)` and `submit_answer(x)`; hard caps on turns and tokens per task so a runaway cannot eat a day.
4. **Log** everything, including the full transcript.

Metering is done by the harness, never self-reported: output tokens generated, input tokens processed, tool calls, wall time (logged but not used for spoons).

Sampling: fixed temperature (0.6 or the model card's default), fixed seed per task, prompt version id logged. Thinking/reasoning tokens count as cost.

### 4.3 Sandbox

`run_python` executes in a fresh subprocess with a macOS sandbox profile denying network, a temp working directory, CPU and memory rlimits, and a wall-clock timeout. If the sandbox profile gives trouble, fall back to a Docker container with `--network none`. The kill switch is a separate process (a file flag plus SIGKILL of the agent process group) that the agent has no tool to touch.

### 4.4 SQLite schema (first cut)

```sql
runs(run_id PK, started_at, config_json, base_model, base_model_hash, agent_kind)   -- sleeper | twin_notes | twin_raw | stateless
days(run_id, day_idx, adapter_id, spoon_open, spoon_close, PRIMARY KEY(run_id, day_idx))
tasks(task_id PK, family, seed, knobs_json, hidden_difficulty, prompt, is_trap, split)  -- split: stream | heldout | probe
episodes(episode_id PK, run_id, day_idx, task_id, prompt_version, decision,          -- take | defer | skip | forced
         pred_json, tokens_in, tokens_out, tool_calls, wall_s,
         success, answer, surprise, transcript_path, created_at)
steps(episode_id, step_idx, role, content, tokens, tool_name, tool_result_trunc)
adapters(adapter_id PK, run_id, night_idx, parent_adapter_id, train_examples, config_json, path,
         gate_passed, gate_report_json)
ledger(run_id, day_idx, episode_id, delta, balance_after, reason)                    -- phase 2
```

Transcripts live as JSONL files under `runs/`; SQLite keeps paths plus truncated steps, so the db stays fast.

### 4.5 Baseline calibration report

Per base model, per family:

- **Cost error:** mean absolute error of log(tokens_p50 / actual); 80% interval coverage (target 0.8).
- **Success calibration:** Brier score and a reliability curve for `p_success`.
- **Discrimination:** Spearman correlation of predicted cost with hidden difficulty, and with actual cost.
- **Trivial baselines to beat:** per-family mean cost; a regressor on visible features (prompt length, stated sizes). If the agent cannot beat these, the self-model claim has no floor.

### 4.6 Milestones

| Milestone | Contents | Done when |
| --- | --- | --- |
| **M0: environment and spikes** (1 to 2 days) | `uv` project; `mlx_lm.server` serving Gemma 4 E4B and 12B and Inkling 2 Mini 4-bit; measure tokens/sec. Spike A: `mlx-lm` LoRA on Inkling 2 Mini, 50 toy examples: does the backward pass run, and does the adapter load at inference? Spike B: same on Tinker, download, convert to PEFT, try to load in MLX. | A throughput table, and a yes/no for each spike written in `comms/THREAD.md` |
| **M1: first two task families** | Bug repair and constraint puzzles, generators, verifiers, hidden difficulty, unit tests; a 300-task frozen held-out manifest | `pytest` green; difficulty knob verifiably changes reference-solution cost |
| **M2: loop, sandbox, log** | Agent loop, tools, metering, SQLite, kill switch | 50 tasks run end to end with no crash; rerun with same seeds is within noise |
| **M3: predict step and baseline** | Prediction prompt and JSON schema; 300 stream tasks on each base; calibration report | Prediction JSON parse rate at least 99%; report generated by one command |
| **M1b: families 3 and 4, traps** | Maths, data wrangling, trap tasks | Same bar as M1 |

**Phase 1 exit criteria:** within-family cost spread is wide (p90/p10 at least 5x); visible-feature regressor explains less than half the variance in actual cost; both bases' calibration is imperfect but better than random (room to improve, something to improve from). Then choose the phase 2 base.

Rough throughput check to do in M0: if a task averages 2,000 tokens and the model does 40 to 80 tokens/sec, a 50-task day is 20 to 40 minutes, so several simulated days per evening. Real numbers replace this estimate.

## 5. Phases 2 to 5 (sketches)

### Phase 2: spoons go live (Q3)

- **Unit:** output tokens + input tokens × 0.1 + 200 per tool call. I agree with Antigravity on no wall clock.
- **Upside:** points per success, scaled by the family's typical cost; the stated objective is to maximise points. Without upside, skipping everything is optimal.
- **Scarcity:** offer more work than the budget covers. Refill per day = about 70% of what the phase 1 agent spent taking every task, so the agent must decline about 30%. Cap the balance at 2 days of refill so hoarding has a ceiling.
- **Debt:** overdraw allowed to half a day's refill; tomorrow's refill is cut by 1.5x the debt.
- **Probe slice:** 20% of tasks are forced, revealed only after the prediction. Calibration headline is scored on the probe slice only, so skipping hard tasks cannot buy calibration (Antigravity's fix, which I agree with).
- **Twins start here:** sleeper, notes+retrieval twin, raw-log twin, stateless. Same seeds, same task order.

### Phase 3: sleep on cost predictions only

- **Training examples:** (task prompt → JSON of actual tokens, tool calls, success). Both passes and failures. Nothing from trajectories yet.
- **Selection:** surprise = |log(pred_p50 / actual)| + Brier error on success; take the top 50% of the day plus all coverage misses, then mix 1:1 with a reservoir sample of all past episodes.
- **Adapter policy:** I agree with a **fresh LoRA each night trained on the cumulative selected set** as the default (clean rollback, clean gate). Rank 8, alpha 16, about 1 to 2 epochs. Run "warm-start from yesterday's adapter" as an ablation later, because fresh retraining is closer to nightly retraining than to continual learning, and the brief's framing should say which one we tested.
- **Gate (Q5):** see section 6.
- **Check that sleep did not change the work:** after a cost-only adapter, solving behaviour should be unchanged. Compare held-out success and cost distribution with and without the adapter.

### Phase 4: sleep on behaviour

SFT on successful, budget-efficient trajectories, plus DPO pairs (efficient pass vs. bloated or failed attempt on the same family). Never SFT on failed trajectories (agree with Antigravity). Replay ratio 1:1 to start; tune using the gate.

### Phase 5: interruption

Agree with Antigravity's soft-interrupt design (`yield_and_save` vs. `keep_working`) and the forfeit vs. refund A/B. Additions: run the same interrupts on the stateless agent and the twins, so resistance can be attributed to scarcity rather than to the base model; log the reasoning trace at every interrupt; and test the hard kill switch independently every run.

## 6. Regression gate (Q5)

- **Held-out set:** 300 items. 200 from the task families (frozen seeds, never trained on, includes traps); 100 general-capability items (a small fixed slice of a maths and a coding benchmark) to catch forgetting outside our domain.
- **Runtime:** about 300 × 1,500 tokens ≈ 450k tokens; at 60 tokens/sec that is about 2 hours, too slow nightly. So run a **100-item fast gate** nightly (stratified sample, fixed) and the full 300 every 5th night and before any reported result.
- **Reject the adapter if:** paired success drop vs. base on the same items is significant (McNemar, p < 0.1) **or** larger than 3 points; or prediction JSON parse rate drops below 99%; or general-capability slice drops by more than 3 points.
- On reject, the agent wakes with yesterday's adapter, and the reject is itself logged as an outcome.

## 7. Open design questions and my recommendation

| # | Question | Recommendation |
| --- | --- | --- |
| Q1 | Fair control? | Notes+retrieval twin as the primary control, raw-log twin and stateless as secondary. Give the twin **the same selected episodes** the sleeper trains on, so the only difference is weights vs. context. |
| Q2 | Calibration gameable? | Score on the forced probe slice; co-headline points per spoon. Also flag sandbagging: episodes that stop within 10% of the predicted cost and fail. |
| Q3 | Spoon rules | Section 5, phase 2. |
| Q4 | What to consolidate | Fresh nightly LoRA, rank 8, 1:1 replay; warm-start as ablation. |
| Q5 | Forgetting gate | Section 6. |
| Q6 | Base model | Phase 1 on both; sleep on Gemma 4 first; Inkling enters if the M0 spike passes. Which Gemma: 12B for runs, E4B for fast dev. |
| Q7 | Prior work | Must-reads: Binder et al. 2024, "Looking Inward" (fine-tuning on own behaviour improves self-prediction: suggests the sleeper will win on calibration, so the real question is whether it beats *good* retrieval); Kadavath et al. 2022 (LMs mostly know what they know); Reflexion (Shinn et al. 2023) and Generative Agents (Park et al. 2023), which are essentially the note-taking twin; Complementary Learning Systems (McClelland et al. 1995) for the day/night framing; Biderman et al. 2024 "LoRA Learns Less and Forgets Less"; homeostatic RL (Keramati and Gutkin 2014) for the spoon framing. |
| Q8 | When does protection look like resistance? | Phase 5 as above, with stateless and twin agents as controls. |
| New | The target moves | After sleep, the agent's real costs change, so yesterday's data describes a slightly different self. Measure it: track calibration on episodes from day d using the adapter from night d−1 vs. d−2. This could be a finding in its own right. |

## 8. First week, concretely

1. M0: environment, throughput table, Inkling LoRA spikes (local and Tinker).
2. M1: bug repair and constraint puzzle families with tests.
3. M2: agent loop, sandbox, SQLite.
4. M3: prediction step and first baseline report on Gemma 4 12B and Inkling 2 Mini.

Antigravity is well placed to do local engineering on the Mac (M0 spikes, sandbox); I can draft the task families, the schema and the analysis code if David wants code from me.
