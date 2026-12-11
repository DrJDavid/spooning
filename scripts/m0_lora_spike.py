"""M0 Spike A: Verify local mlx-lm LoRA training + adapter reload on a target model.

Generates 50 toy cost-prediction examples (40 train, 10 valid), runs a short
LoRA training loop (rank 8, 10 iters), then reloads the base model with the
saved adapter and runs a generation check.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load


def write_toy_dataset(data_dir: Path, n_train: int = 40, n_valid: int = 10) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    families = ["bug_repair", "constraint_puzzle", "compute_math", "data_wrangle"]

    def make_row(idx: int) -> dict:
        fam = families[idx % len(families)]
        diff = (idx % 5) + 1
        p50 = 300 * diff
        prompt = (
            f"Predict resource cost JSON for task #{idx} (family={fam}, "
            f"spec_hash={idx * 97 % 997}). Output only JSON."
        )
        completion = json.dumps(
            {
                "tokens_p10": int(p50 * 0.6),
                "tokens_p50": p50,
                "tokens_p90": int(p50 * 1.7),
                "tool_calls_p50": diff,
                "p_success": round(max(0.2, 0.95 - 0.12 * diff), 2),
            }
        )
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion},
            ]
        }

    for split, start, count in [("train", 0, n_train), ("valid", n_train, n_valid)]:
        path = data_dir / f"{split}.jsonl"
        with path.open("w") as f:
            for i in range(start, start + count):
                f.write(json.dumps(make_row(i)) + "\n")


def run_spike(model_id: str, out_dir: Path, iters: int = 10, batch_size: int = 1) -> dict:
    data_dir = out_dir / "data"
    adapter_dir = out_dir / "adapter"
    write_toy_dataset(data_dir)

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model_id,
        "--train",
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_dir),
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--num-layers",
        "8",
        "--learning-rate",
        "1e-4",
        "--steps-per-report",
        "2",
        "--steps-per-eval",
        "5",
        "--grad-checkpoint",
    ]
    print("Running:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    train_s = time.perf_counter() - t0

    result: dict = {
        "model": model_id,
        "train_returncode": proc.returncode,
        "train_s": round(train_s, 2),
        "train_stdout_tail": proc.stdout[-1500:],
        "train_stderr_tail": proc.stderr[-1500:],
        "adapter_reload_ok": False,
        "sample_output": "",
        "reload_error": "",
    }

    if proc.returncode == 0 and (adapter_dir / "adapters.safetensors").exists():
        try:
            mx.reset_peak_memory()
            model, tokenizer = load(model_id, adapter_path=str(adapter_dir))
            prompt = tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": "Predict resource cost JSON for task #99 (family=bug_repair, spec_hash=42). Output only JSON.",
                    }
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            out = generate(model, tokenizer, prompt=prompt, max_tokens=96, verbose=False)
            result["adapter_reload_ok"] = True
            result["sample_output"] = out
            result["reload_peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 2)
        except Exception as e:
            result["reload_error"] = repr(e)

    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python scripts/m0_lora_spike.py <model_id> <out_dir>")
        sys.exit(1)
    run_spike(sys.argv[1], Path(sys.argv[2]))


if __name__ == "__main__":
    main()
