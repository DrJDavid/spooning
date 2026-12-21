"""Nightly mlx-lm LoRA training wrapper (fresh adapter per night by default)."""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class LoRATrainConfig:
    num_layers: int = 8  # last 8 layers by default (~97 tok/s on Inkling 2 Mini)
    rank: int = 8
    scale: float = 16.0  # alpha=16, r=8 -> scale=2.0 or mlx default 16/20; explicit in YAML
    dropout: float = 0.0
    iters: int = 120
    batch_size: int = 1
    learning_rate: float = 1e-4
    grad_checkpoint: bool = True
    mask_prompt: bool = True
    max_seq_length: int = 2048
    steps_per_report: int = 10
    steps_per_eval: int = 30
    seed: int = 0


@dataclass(frozen=True)
class TrainResult:
    ok: bool
    adapter_dir: Path
    elapsed_s: float
    returncode: int
    stdout_tail: str = ""
    stderr_tail: str = ""


def train_lora_mlx(
    *,
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    cfg: LoRATrainConfig = LoRATrainConfig(),
    resume_adapter_file: Path | None = None,
) -> TrainResult:
    """Train a LoRA adapter locally with ``python -m mlx_lm lora --config ...``."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    yaml_cfg = {
        "model": model_id,
        "train": True,
        "fine_tune_type": "lora",
        "data": str(data_dir),
        "adapter_path": str(adapter_dir),
        "iters": cfg.iters,
        "batch_size": cfg.batch_size,
        "num_layers": cfg.num_layers,
        "learning_rate": cfg.learning_rate,
        "grad_checkpoint": cfg.grad_checkpoint,
        "mask_prompt": cfg.mask_prompt,
        "max_seq_length": cfg.max_seq_length,
        "steps_per_report": cfg.steps_per_report,
        "steps_per_eval": cfg.steps_per_eval,
        "seed": cfg.seed,
        "lora_parameters": {
            "rank": cfg.rank,
            "scale": cfg.scale,
            "dropout": cfg.dropout,
        },
    }
    if resume_adapter_file is not None:
        yaml_cfg["resume_adapter_file"] = str(resume_adapter_file)

    cfg_path = adapter_dir / "train_config.yaml"
    cfg_path.write_text(yaml.safe_dump(yaml_cfg, sort_keys=False), encoding="utf-8")

    cmd = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(cfg_path)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed_s = time.perf_counter() - t0
    ok = proc.returncode == 0 and (adapter_dir / "adapters.safetensors").exists()
    return TrainResult(
        ok=ok,
        adapter_dir=adapter_dir,
        elapsed_s=round(elapsed_s, 2),
        returncode=proc.returncode,
        stdout_tail=proc.stdout[-2000:],
        stderr_tail=proc.stderr[-2000:],
    )


def config_to_dict(cfg: LoRATrainConfig) -> dict:
    return asdict(cfg)
