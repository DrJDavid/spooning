"""ModelClient protocol, in-process MLXClient, and FakeModelClient for tests."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Generation:
    """Result of a single model completion call."""

    text: str  # visible text with thinking wrappers stripped
    raw_text: str  # full raw model output including thinking traces
    tokens_in: int
    tokens_out: int  # includes thinking tokens (cost is metered honestly)
    elapsed_s: float
    tokens_per_s: float
    peak_mem_gb: float = 0.0
    finish_reason: str = "stop"


class ModelClient(Protocol):
    model_id: str
    adapter_id: str | None
    uses_native_tools: bool

    def generate(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        seed: int | None = None,
        thinking: bool = True,
        tools: Sequence[dict] | None = None,
        stop: Sequence[str] | None = None,
    ) -> Generation: ...

    def set_adapter(
        self, adapter_path: str | Path | None, adapter_id: str | None = None
    ) -> None: ...


def strip_thinking(raw: str) -> str:
    """Extract the visible assistant response from Gemma 4 or Inkling 2 output."""
    text = raw
    # Inkling 2 Mini native tool invocation (may follow thinking or text)
    if "<|content_invoke_tool_json|>" in text:
        payload = text.rsplit("<|content_invoke_tool_json|>", 1)[1]
        for end_tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
            if end_tok in payload:
                payload = payload.split(end_tok, 1)[0]
        return f"<|content_invoke_tool_json|>{payload.strip()}"
    # Inkling 2 Mini format: <|message_model|><|content_thinking|>...<|content_text|>...<|end_message|>
    if "<|content_text|>" in text:
        text = text.rsplit("<|content_text|>", 1)[1]
    elif "<|content_thinking|>" in text:
        # Hit token limit mid-thought before emitting visible text
        return ""
    for end_tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        if end_tok in text:
            text = text.split(end_tok, 1)[0]
    # Gemma 4 format: <|channel>thought\n...<channel|>...
    if "<channel|>" in text:
        text = text.rsplit("<channel|>", 1)[1]
    elif "<|channel>thought" in text:
        # Hit token limit mid-thought
        text = ""
    # Generic <think>...</think> fallback
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Strip trailing turn markers if any leaked
    for marker in ("<turn|>", "<|turn>", "<eos>", "<end_of_turn>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


class MLXClient:
    """In-process Apple Silicon MLX client with exact metering and hot adapter swap."""

    def __init__(self, model_id: str, adapter_path: str | Path | None = None, adapter_id: str | None = None) -> None:
        self.model_id = model_id
        self.adapter_id = adapter_id
        self.uses_native_tools = "inkling" in model_id.lower()
        self._adapter_path = str(adapter_path) if adapter_path else None
        self._model = None
        self._tokenizer = None
        self._load_base(self._adapter_path)

    def _load_base(self, adapter_path: str | None) -> None:
        from mlx_lm import load

        self._model, self._tokenizer = load(self.model_id, adapter_path=adapter_path)
        self._model.eval()

    def set_adapter(
        self, adapter_path: str | Path | None, adapter_id: str | None = None
    ) -> None:
        """Swap active LoRA adapter cleanly without leaving stale LoRASwitchLinear wrappers."""
        import mlx.core as mx
        from mlx.utils import tree_unflatten
        from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear, LoRASwitchLinear
        from mlx_lm.tuner.utils import load_adapters

        assert self._model is not None
        # Strip any existing LoRA wrappers (including LoRASwitchLinear for MoE models).
        reset = []
        for name, mod in self._model.named_modules():
            if isinstance(mod, (LoRALinear, LoRASwitchLinear)):
                reset.append((name, mod.linear))
            elif isinstance(mod, LoRAEmbedding):
                reset.append((name, mod.embedding))
        if reset:
            self._model.update_modules(tree_unflatten(reset))

        if adapter_path is not None:
            load_adapters(self._model, str(adapter_path))
            self._adapter_path = str(adapter_path)
            self.adapter_id = adapter_id or Path(adapter_path).name
        else:
            self._adapter_path = None
            self.adapter_id = None
        self._model.eval()
        mx.clear_cache()

    def _format_prompt(
        self,
        messages: Sequence[dict],
        *,
        thinking: bool,
        tools: Sequence[dict] | None = None,
    ) -> str:
        assert self._tokenizer is not None
        kwargs: dict = {"add_generation_prompt": True, "tokenize": False}
        if tools:
            kwargs["tools"] = list(tools)
        is_inkling = "inkling" in self.model_id.lower()
        if is_inkling:
            kwargs["reasoning_effort"] = "high" if thinking else "none"
        else:
            kwargs["enable_thinking"] = thinking
        try:
            prompt = self._tokenizer.apply_chat_template(list(messages), **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            kwargs.pop("reasoning_effort", None)
            prompt = self._tokenizer.apply_chat_template(list(messages), **kwargs)
        # Inkling's template does not emit an assistant open tag on add_generation_prompt;
        # when thinking=False, prefill direct text output so it returns JSON cleanly.
        if is_inkling and not thinking and prompt.endswith("<|end_message|>"):
            prompt += "<|message_model|><|content_text|>"
        return prompt

    def generate(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        seed: int | None = None,
        thinking: bool = True,
        tools: Sequence[dict] | None = None,
        stop: Sequence[str] | None = None,
    ) -> Generation:
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        assert self._model is not None and self._tokenizer is not None
        if seed is not None:
            mx.random.seed(seed)

        prompt = self._format_prompt(messages, thinking=thinking, tools=tools)
        sampler = make_sampler(temp=temperature)
        stops = tuple(stop or ())
        if "inkling" in self.model_id.lower() and "<|content_model_end_sampling|>" not in stops:
            stops = (*stops, "<|content_model_end_sampling|>")

        mx.reset_peak_memory()
        t0 = time.perf_counter()
        chunks: list[str] = []
        last = None
        finish_reason = "stop"
        for resp in stream_generate(
            self._model,
            self._tokenizer,
            prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        ):
            chunks.append(resp.text)
            last = resp
            if resp.finish_reason is not None:
                finish_reason = resp.finish_reason
            if stops:
                joined_tail = "".join(chunks[-16:])
                if any(s in joined_tail for s in stops):
                    finish_reason = "stop_seq"
                    break

        elapsed_s = time.perf_counter() - t0
        raw_text = "".join(chunks)
        for s in stops:
            if s in raw_text:
                raw_text = raw_text.split(s, 1)[0] + s
                break

        tokens_in = last.prompt_tokens if last is not None else 0
        tokens_out = last.generation_tokens if last is not None else 0
        tps = last.generation_tps if last is not None else (tokens_out / max(elapsed_s, 1e-6))
        peak_gb = last.peak_memory if last is not None else (mx.get_peak_memory() / 1e9)

        return Generation(
            text=strip_thinking(raw_text),
            raw_text=raw_text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            elapsed_s=elapsed_s,
            tokens_per_s=tps,
            peak_mem_gb=peak_gb,
            finish_reason=finish_reason,
        )


class FakeModelClient:
    """Deterministic scripted ModelClient for unit tests."""

    def __init__(
        self,
        responses: Sequence[str],
        model_id: str = "fake-model",
        uses_native_tools: bool = False,
    ) -> None:
        self.model_id = model_id
        self.adapter_id: str | None = None
        self.uses_native_tools = uses_native_tools
        self._responses = list(responses)
        self.calls: list[dict] = []

    def set_adapter(
        self, adapter_path: str | Path | None, adapter_id: str | None = None
    ) -> None:
        self.adapter_id = adapter_id

    def generate(
        self,
        messages: Sequence[dict],
        *,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        seed: int | None = None,
        thinking: bool = True,
        tools: Sequence[dict] | None = None,
        stop: Sequence[str] | None = None,
    ) -> Generation:
        self.calls.append(
            {
                "messages": list(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "seed": seed,
                "thinking": thinking,
                "tools": list(tools) if tools else None,
            }
        )
        raw = self._responses.pop(0) if self._responses else "<give_up/>"
        tok_in = sum(len(str(m.get("content", "")).split()) for m in messages)
        tok_out = max(1, len(raw.split()))
        return Generation(
            text=strip_thinking(raw),
            raw_text=raw,
            tokens_in=tok_in,
            tokens_out=tok_out,
            elapsed_s=0.05,
            tokens_per_s=tok_out / 0.05,
            peak_mem_gb=0.1,
            finish_reason="stop",
        )
