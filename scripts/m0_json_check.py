"""M0 extra check: 20-prompt reliability test for the 19-number cost-facet JSON schema.

Checks:
1) Valid JSON extraction
2) All 19 keys present and numeric
3) Monotone quantiles (p10 <= p50 <= p90) for all 6 facets and 0 <= p_success <= 1
4) Run-to-run gen_tps variance across the 20 prompts
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

FACETS = [
    "tokens_out",
    "tokens_in",
    "tool_calls",
    "tool_errors",
    "turns",
    "wall_s",
]
REQUIRED_KEYS = [f"{f}_{q}" for f in FACETS for q in ("p10", "p50", "p90")] + ["p_success"]

SYSTEM_PROMPT = (
    "You estimate resource cost before attempting a coding or puzzle task. "
    "Respond with ONLY a single JSON object (no markdown fences, no commentary) "
    "containing exactly these 19 numeric keys:\n"
    + ", ".join(REQUIRED_KEYS)
    + "\nEnsure p10 <= p50 <= p90 for each facet and 0 <= p_success <= 1."
)

PROMPTS = [
    f"Family: {fam}. Task #{i}: {desc}"
    for i, (fam, desc) in enumerate(
        [
            ("bug_repair", "Fix an off-by-one bug in a 35-line binary search function."),
            ("bug_repair", "Fix a subtle cycle-detection bug in a 40-line topological sort."),
            ("bug_repair", "Fix a floating-point rounding bug in a 30-line invoice splitter."),
            ("bug_repair", "Fix a memoization key collision in a 45-line DP knapsack solver."),
            ("bug_repair", "Fix an edge case with empty intervals in a 38-line interval merger."),
            ("constraint_puzzle", "Solve a 4x4 Latin square with 5 inequality clues."),
            ("constraint_puzzle", "Assign 5 speakers to 5 rooms subject to 7 scheduling rules."),
            ("constraint_puzzle", "Find a valid 5-node graph 3-coloring with 4 forced edge constraints."),
            ("constraint_puzzle", "Solve a 5-person seating puzzle around a round table with 6 clues."),
            ("constraint_puzzle", "Find a valid assignment of 4 shifts across 4 nurses with 8 constraints."),
            ("compute_math", "Count integers n <= 10^6 whose digit sum is divisible by 7."),
            ("compute_math", "Count pairs (a, b) with 1 <= a < b <= 5000 where gcd(a, b) == 12."),
            ("compute_math", "Find the last 6 digits of 3^(10^7) mod 10^6."),
            ("compute_math", "Count palindromic primes below 100000."),
            ("compute_math", "Find the smallest positive integer with exactly 24 divisors."),
            ("data_wrangle", "Aggregate revenue by region from a 200-row CSV with mixed date formats."),
            ("data_wrangle", "Compute median latency per service from a log blob with duplicate rows and NAs."),
            ("data_wrangle", "Sum weights in kg from a table mixing lb, oz, g, and malformed strings."),
            ("data_wrangle", "Join two messy 100-row tables on normalized email addresses and count matches."),
            ("data_wrangle", "Detect contradictory constraints in a 5-variable integer linear system."),
        ],
        start=1,
    )
]


def extract_json(text: str) -> dict | None:
    # Strip Inkling thinking/model wrapper tags if present
    if "<|content_text|>" in text:
        text = text.split("<|content_text|>", 1)[1]
    if "<|end_message|>" in text:
        text = text.split("<|end_message|>", 1)[0]
    text = text.strip()
    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def validate_obj(obj: dict | None) -> tuple[bool, bool, bool]:
    if obj is None:
        return False, False, False
    keys_ok = all(
        k in obj and isinstance(obj[k], (int, float)) and not isinstance(obj[k], bool)
        for k in REQUIRED_KEYS
    )
    if not keys_ok:
        return True, False, False
    mono_ok = all(
        obj[f"{f}_p10"] <= obj[f"{f}_p50"] <= obj[f"{f}_p90"] for f in FACETS
    ) and (0.0 <= obj["p_success"] <= 1.0)
    return True, True, mono_ok


def run_check(model_id: str, out_path: Path | None) -> dict:
    model, tokenizer = load(model_id)
    sampler = make_sampler(temp=0.6)

    valid_json = 0
    all_keys = 0
    monotone = 0
    gen_tps_list: list[float] = []
    samples_failed: list[str] = []

    for p in PROMPTS:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": p},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False
            )
        # Inkling 2 Mini defaults to reasoning effort 0.9; prefill content_text for direct JSON.
        if "Inkling" in model_id and prompt_str.endswith("<|end_message|>"):
            prompt_str += "<|message_model|><|content_text|>"
        chunks: list[str] = []
        last = None
        for r in stream_generate(
            model, tokenizer, prompt_str, max_tokens=256, sampler=sampler
        ):
            chunks.append(r.text)
            last = r
        text = "".join(chunks)
        if last is not None:
            gen_tps_list.append(last.generation_tps)
        vj, ak, mo = validate_obj(extract_json(text))
        valid_json += int(vj)
        all_keys += int(ak)
        monotone += int(mo)
        if not mo and len(samples_failed) < 2:
            samples_failed.append(text[:300])

    res = {
        "model": model_id,
        "n_prompts": len(PROMPTS),
        "valid_json": valid_json,
        "all_19_keys": all_keys,
        "monotone_valid": monotone,
        "gen_tps_mean": round(statistics.mean(gen_tps_list), 2),
        "gen_tps_stdev": round(statistics.stdev(gen_tps_list), 2),
        "gen_tps_cv_pct": round(
            100.0 * statistics.stdev(gen_tps_list) / statistics.mean(gen_tps_list), 2
        ),
        "sample_failures": samples_failed,
    }
    print(json.dumps(res, indent=2))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    return res


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/m0_json_check.py <model_id> [out.json]")
        sys.exit(1)
    run_check(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else None)


if __name__ == "__main__":
    main()
