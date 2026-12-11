"""M0 throughput benchmark for candidate local MLX models.

Measures prompt throughput (tok/s), generation throughput (tok/s), and peak
Metal memory (GB) at ~512-token and ~2048-token prompt lengths.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

TASK_PROMPT = """You are an agent solving a verifiable coding task.
Before solving, estimate your resource cost as JSON with keys:
tokens_p10, tokens_p50, tokens_p90, tool_calls_p50, p_success.

Task: Fix the following Python function `shortest_path(graph, start, end)` so it
handles weighted directed graphs with zero-weight edges and returns None when
unreachable. Explain briefly, then output the JSON estimate.
"""


def build_prompt(tokenizer, target_tokens: int) -> list[int]:
    base_ids = tokenizer.encode(TASK_PROMPT)
    filler = tokenizer.encode(
        "\n# Context note: previous episodes varied widely in backtracking depth.\n",
        add_special_tokens=False,
    )
    ids = list(base_ids)
    while len(ids) < target_tokens:
        ids.extend(filler)
    return ids[:target_tokens]


def bench_model(model_id: str, contexts: tuple[int, ...] = (512, 2048), max_tokens: int = 256) -> dict:
    t0 = time.perf_counter()
    model, tokenizer = load(model_id)
    load_s = time.perf_counter() - t0
    sampler = make_sampler(temp=0.6)

    # Warmup
    warm_ids = tokenizer.encode("Hello")
    for _ in stream_generate(model, tokenizer, warm_ids, max_tokens=16, sampler=sampler):
        pass

    results = []
    for ctx in contexts:
        prompt_ids = build_prompt(tokenizer, ctx)
        mx.reset_peak_memory()
        last = None
        for r in stream_generate(
            model, tokenizer, prompt_ids, max_tokens=max_tokens, sampler=sampler
        ):
            last = r
        assert last is not None
        results.append(
            {
                "context_tokens": len(prompt_ids),
                "prompt_tps": round(last.prompt_tps, 2),
                "gen_tokens": last.generation_tokens,
                "gen_tps": round(last.generation_tps, 2),
                "peak_mem_gb": round(last.peak_memory, 2),
            }
        )

    return {
        "model": model_id,
        "load_s": round(load_s, 2),
        "runs": results,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/m0_bench.py <model_id> [output.json]")
        sys.exit(1)
    model_id = sys.argv[1]
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    res = bench_model(model_id)
    print(json.dumps(res, indent=2))
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
