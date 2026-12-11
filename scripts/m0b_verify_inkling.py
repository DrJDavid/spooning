"""M0b verification for Inkling 2 Mini local MLX LoRA (PR ml-explore/mlx-lm#2086).

Tests:
  (a) Train-mode (plain MLX fallback) vs. Eval-mode (custom Metal kernels) logit
      parity on BOTH the base model (no adapter) and with the trained Spike A
      LoRA adapter, plus eval vs. train with kernels disabled (must be exact 0.0).
  (b) Exact float32 finite-difference gradient check on a small Inkling2 TextModel
      (exact PR #2086 _run_loop + SparseMoeBlock + LoRALinear + LoRASwitchLinear,
      3 loop passes) to eliminate bf16/4-bit rounding noise and verify autograd
      correctness to ~1e-3..1e-4 relative error.
  (c) Directional finite-difference check (d = g / ||g||) on the real 4-bit
      Inkling-2-Mini-4bit checkpoint in looped layer 10 (self_attn.q_proj and
      mlp.experts.down_proj), so ΔL rises well above bf16 noise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.inkling2 import layers as inkling_layers
from mlx_lm.models.inkling2.config import ModelArgs, TextArgs
from mlx_lm.models.inkling2.model import Model as InklingModel
from mlx_lm.tuner.utils import linear_to_lora_layers

MODEL_ID = "mlx-community/Inkling-2-Mini-4bit"
ADAPTER_DIR = Path("runs/m0/lora_inkling2_mini/adapter")


def _compare_logits(a: mx.array, b: mx.array) -> dict:
    diff = mx.abs(a - b)
    max_abs = float(mx.max(diff).item())
    mean_abs = float(mx.mean(diff).item())
    p99_abs = float(mx.sort(diff.reshape(-1))[int(diff.size * 0.99)].item())
    rel_l2 = float(
        (mx.linalg.norm(a - b) / (mx.linalg.norm(a) + 1e-8)).item()
    )
    top1_match = float(
        mx.mean((mx.argmax(a, axis=-1) == mx.argmax(b, axis=-1)).astype(mx.float32)).item()
    )
    return {
        "max_abs_diff": round(max_abs, 5),
        "p99_abs_diff": round(p99_abs, 5),
        "mean_abs_diff": round(mean_abs, 6),
        "rel_l2_diff": round(rel_l2, 6),
        "top1_match_rate": round(top1_match, 4),
    }


def check_parity_full(tokenizer) -> dict:
    prompt = (
        "Predict resource cost JSON for task #42 (family=bug_repair, spec_hash=123). "
        "Output only JSON."
    )
    ids = tokenizer.encode(prompt)
    x = mx.array([ids])

    out = {"seq_len": len(ids)}
    orig_use_kernels = inkling_layers._use_kernels

    for label, adapter_path in [("base_no_adapter", None), ("with_spike_a_adapter", str(ADAPTER_DIR))]:
        model, _ = load(MODEL_ID, adapter_path=adapter_path)

        inkling_layers._use_kernels = orig_use_kernels
        model.eval()
        logits_eval_kern = model(x).astype(mx.float32)
        mx.eval(logits_eval_kern)

        model.train()
        logits_train = model(x).astype(mx.float32)
        mx.eval(logits_train)

        inkling_layers._use_kernels = lambda: False
        model.eval()
        logits_eval_nokern = model(x).astype(mx.float32)
        mx.eval(logits_eval_nokern)

        inkling_layers._use_kernels = orig_use_kernels
        out[label] = {
            "eval_kernels_vs_train_fallback": _compare_logits(logits_eval_kern, logits_train),
            "eval_nokern_vs_train_fallback": _compare_logits(logits_eval_nokern, logits_train),
        }
        del model
        mx.clear_cache()

    return out


def check_toy_float32_loop_grads() -> dict:
    """Exact float32 finite-diff check on PR #2086 InklingModel with 3 loop passes."""
    mx.random.seed(123)
    text_cfg = dict(
        hidden_size=64,
        num_hidden_layers=4,
        vocab_size=128,
        unpadded_vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        local_layer_ids=[0, 2],
        d_rel=8,
        rel_extent=16,
        log_scaling_n_floor=16,
        log_scaling_alpha=0.1,
        rms_norm_eps=1e-6,
        qk_l2_clip_threshold=10.0,
        rel_l2_clip_threshold=10.0,
        sconv_kernel_size=4,
        n_layers_per_attn_res_block=2,
        n_routed_experts=8,
        num_experts_per_tok=2,
        intermediate_size=64,
        mlp_gate_softcap=30.0,
        mlp_up_softcap=30.0,
        route_scale=1.0,
        final_logit_softcapping=30.0,
        loop_config={
            "core_start": 1,
            "core_end": 3,
            "num_passes": 3,
            "gate_rank": 16,
            "is_varloop": False,
        },
    )
    args = ModelArgs(model_type="inkling2_loop", text_config=text_cfg)
    model = InklingModel(args)
    # Initialize router weights cleanly (defaults are zeros in TopKRouter)
    for l in model.layers:
        l.mlp.gate.weight = mx.random.normal(l.mlp.gate.weight.shape) * 0.2
    mx.eval(model.parameters())

    model.freeze()
    linear_to_lora_layers(
        model, num_layers=-1, config={"rank": 4, "scale": 2.0, "dropout": 0.0}
    )
    loop_layer_idx = 1  # inside core_start=1..core_end=3, executed 3x per token
    layer = model.layers[loop_layer_idx]
    targets = [
        ("self_attn.q_proj", layer.self_attn.q_proj),
        ("mlp.experts.down_proj", layer.mlp.experts.down_proj),
    ]
    for _, mod in targets:
        mod.lora_a = (mx.random.normal(mod.lora_a.shape) * 0.1).astype(mx.float32)
        mod.lora_b = (mx.random.normal(mod.lora_b.shape) * 0.1).astype(mx.float32)
    mx.eval(model.parameters())

    x = mx.array([[1, 5, 12, 33, 7, 19, 42, 8]])
    y = mx.array([[5, 12, 33, 7, 19, 42, 8, 3]])

    model.train()

    def loss_fn(m):
        return nn.losses.cross_entropy(m(x).astype(mx.float32), y, reduction="mean")

    val_and_grad = nn.value_and_grad(model, loss_fn)
    loss0, grads = val_and_grad(model)
    mx.eval(loss0, grads)

    layer_grads = grads["model"]["language_model"]["layers"][loop_layer_idx]
    eps = 1e-3
    checks = []
    for name, mod in targets:
        g_node = layer_grads
        for p in name.split("."):
            g_node = g_node[p]
        for param_name in ("lora_a", "lora_b"):
            g = g_node[param_name].astype(mx.float32)
            mx.eval(g)
            g_norm = float(mx.linalg.norm(g).item())
            d = g / (g_norm + 1e-12)
            expected_dir_deriv = g_norm  # <g, g/||g||> == ||g||
            w0 = getattr(mod, param_name).astype(mx.float32)

            setattr(mod, param_name, w0 + eps * d)
            lp = float(loss_fn(model).item())
            setattr(mod, param_name, w0 - eps * d)
            lm = float(loss_fn(model).item())
            setattr(mod, param_name, w0)

            fd = (lp - lm) / (2.0 * eps)
            rel_err = abs(expected_dir_deriv - fd) / max(abs(expected_dir_deriv), abs(fd), 1e-8)
            checks.append(
                {
                    "module": f"toy.layers[{loop_layer_idx}].{name}.{param_name}",
                    "autograd_dir_deriv": round(expected_dir_deriv, 6),
                    "finite_diff_dir_deriv": round(fd, 6),
                    "rel_err": round(rel_err, 6),
                }
            )

    return {"loop_passes": 3, "base_loss": round(float(loss0.item()), 6), "eps": eps, "checks": checks}


def check_real_directional_grads(tokenizer, layer_idx: int = 10) -> dict:
    """Directional finite-diff (d = g / ||g||) on real 4-bit Inkling-2-Mini-4bit.

    Freezes discrete TopKRouter expert indices (matching mx.stop_gradient(indices)
    in autograd) so step-function router flips across 48 layer passes don't swamp
    the smooth directional derivative, and uses eps=0.02 so ΔL >> bf16 noise.
    """
    from mlx_lm.models.inkling2.layers import TopKRouter

    model, _ = load(MODEL_ID)
    model.freeze()
    linear_to_lora_layers(
        model, num_layers=-1, config={"rank": 8, "scale": 10.0, "dropout": 0.0}
    )
    layer = model.layers[layer_idx]
    mx.random.seed(42)
    targets = [
        ("self_attn.q_proj", layer.self_attn.q_proj),
        ("mlp.experts.down_proj", layer.mlp.experts.down_proj),
    ]
    for _, mod in targets:
        mod.lora_a = (mx.random.normal(mod.lora_a.shape) * 0.05).astype(mx.float32)
        mod.lora_b = (mx.random.normal(mod.lora_b.shape) * 0.05).astype(mx.float32)
    mx.eval(model.parameters())

    ids = tokenizer.encode("Solve a 6x6 constraint puzzle using Python.")
    x = mx.array([ids[:-1]])
    y = mx.array([ids[1:]])

    model.train()

    saved_indices: list[mx.array] = []
    mode = ["record"]
    call_idx = [0]
    orig_router_call = TopKRouter.__call__

    def patched_router_call(self, hidden_states):
        logits = hidden_states.astype(mx.float32) @ self.weight.T
        scores = mx.sigmoid(logits)
        if mode[0] == "record":
            biased = scores + self.e_score_correction_bias
            indices = mx.argpartition(-biased, kth=self.top_k - 1, axis=-1)[
                ..., : self.top_k
            ]
            indices = mx.stop_gradient(indices)
            saved_indices.append(indices)
        else:
            indices = saved_indices[call_idx[0]]
            call_idx[0] += 1
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
        return indices, weights * self.routed_scaling_factor

    TopKRouter.__call__ = patched_router_call
    try:
        def loss_fn(m):
            call_idx[0] = 0
            return nn.losses.cross_entropy(m(x).astype(mx.float32), y, reduction="mean")

        val_and_grad = nn.value_and_grad(model, loss_fn)
        loss0, grads = val_and_grad(model)
        mx.eval(loss0, grads, *saved_indices)
        layer_grads = grads["model"]["language_model"]["layers"][layer_idx]

        mode[0] = "replay"
        eps = 2e-2
        checks = []
        for name, mod in targets:
            g_node = layer_grads
            for p in name.split("."):
                g_node = g_node[p]
            for param_name in ("lora_a", "lora_b"):
                g = g_node[param_name].astype(mx.float32)
                mx.eval(g)
                g_norm = float(mx.linalg.norm(g).item())
                d = g / (g_norm + 1e-12)
                w0 = getattr(mod, param_name).astype(mx.float32)

                setattr(mod, param_name, w0 + eps * d)
                lp = float(loss_fn(model).item())
                setattr(mod, param_name, w0 - eps * d)
                lm = float(loss_fn(model).item())
                setattr(mod, param_name, w0)

                fd = (lp - lm) / (2.0 * eps)
                rel_err = abs(g_norm - fd) / max(abs(g_norm), abs(fd), 1e-8)
                checks.append(
                    {
                        "module": f"real.layers[{layer_idx}].{name}.{param_name}",
                        "autograd_dir_deriv": round(g_norm, 6),
                        "finite_diff_dir_deriv": round(fd, 6),
                        "rel_err": round(rel_err, 4),
                        "loss_plus": round(lp, 5),
                        "loss_minus": round(lm, 5),
                    }
                )
    finally:
        TopKRouter.__call__ = orig_router_call

    del model
    mx.clear_cache()
    return {
        "layer_idx": layer_idx,
        "router_calls_frozen": len(saved_indices),
        "base_loss": round(float(loss0.item()), 6),
        "eps": eps,
        "checks": checks,
    }


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/m0/m0b_inkling.json")
    print("1) Exact float32 toy Inkling2 (3 loop passes) grad check...", flush=True)
    toy_res = check_toy_float32_loop_grads()

    _, tokenizer = load(MODEL_ID, lazy=True)
    print("2) Base vs. adapter train/eval parity check on real 4-bit checkpoint...", flush=True)
    parity_res = check_parity_full(tokenizer)

    print("3) Directional grad check on real 4-bit Inkling-2-Mini (layer 10)...", flush=True)
    real_grad_res = check_real_directional_grads(tokenizer, layer_idx=10)

    report = {
        "model": MODEL_ID,
        "toy_float32_loop_grad_check": toy_res,
        "parity_train_vs_eval": parity_res,
        "real_4bit_directional_grad_check": real_grad_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
