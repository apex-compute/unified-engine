"""Independent CPU Qwen3 reference for converted Bonsai INT2 parameters.

The numerical operations follow Hugging Face Qwen3 eager attention and YaRN:
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py

Weights and activations are BF16; RMS statistics and softmax use FP32. This is
a mathematical reference, not a model of the FPGA's approximate arithmetic.
No hardware runner is imported or replaced here.
"""
from __future__ import annotations

import json
import math
import mmap
from pathlib import Path
import sys
from typing import Mapping

import torch
from torch.nn import functional as F


def _configuration(config) -> dict:
    if isinstance(config, Mapping):
        return dict(config)
    if hasattr(config, "to_dict"):
        return config.to_dict()
    return vars(config).copy()


def rope_parameters(config) -> dict:
    """Return FP32 inverse frequencies and explicit YaRN amplitude metadata.

    ``factor`` is taken from the configuration, independently of the requested
    table length. ``original_max_position_embeddings`` sets the YaRN ramp's
    training length; it does not override factor with a context-length ratio.
    Both the older ``rope_scaling`` and newer ``rope_parameters`` HF spelling
    are accepted. Qwen3 uses full-head, non-interleaved rotary embeddings.
    """
    cfg = _configuration(config)
    params = dict(cfg.get("rope_parameters") or cfg.get("rope_scaling") or {})
    kind = params.get("rope_type", params.get("type", "default"))
    head_dim = int(cfg.get("head_dim") or int(cfg["hidden_size"]) // int(cfg["num_attention_heads"]))
    if head_dim <= 0 or head_dim % 2:
        raise ValueError("RoPE head_dim must be a positive even integer")
    if float(params.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0))) != 1.0:
        raise ValueError("Bonsai Qwen3 requires full-head rotary embeddings")
    base = float(params.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    if not math.isfinite(base) or base <= 1:
        raise ValueError("rope_theta must be finite and greater than one")
    original = int(params.get("original_max_position_embeddings") or cfg.get("max_position_embeddings", 32768))
    if original <= 0:
        raise ValueError("original_max_position_embeddings must be positive")
    frequencies = base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    inverse = 1.0 / frequencies
    amplitude, factor = 1.0, 1.0
    metadata = {"rope_type": kind, "head_dim": head_dim, "rope_theta": base,
                "original_max_position_embeddings": original}
    if kind in ("linear", "yarn"):
        factor = float(params["factor"])
        if not math.isfinite(factor) or factor < 1:
            raise ValueError("RoPE scaling factor must be finite and at least one")
        if kind == "linear":
            inverse = inverse / factor
        else:
            def magnitude(value):
                return 1.0 if factor <= 1 else 1.0 + 0.1 * float(value) * math.log(factor)

            if params.get("attention_factor") is not None:
                amplitude = float(params["attention_factor"])
            elif params.get("mscale") and params.get("mscale_all_dim"):
                amplitude = magnitude(params["mscale"]) / magnitude(params["mscale_all_dim"])
            else:
                amplitude = magnitude(1)
            fast, slow = float(params.get("beta_fast") or 32), float(params.get("beta_slow") or 1)
            if not (math.isfinite(fast) and math.isfinite(slow) and fast >= slow > 0):
                raise ValueError("YaRN requires finite beta_fast >= beta_slow > 0")
            bounds = [head_dim * math.log(original / (rotations * 2 * math.pi)) /
                      (2 * math.log(base)) for rotations in (fast, slow)]
            truncate = bool(params.get("truncate", True))
            if truncate:
                bounds = [math.floor(bounds[0]), math.ceil(bounds[1])]
            low, high = max(bounds[0], 0), min(bounds[1], head_dim - 1)
            if low == high:
                high += 0.001
            interpolation = ((torch.arange(head_dim // 2, dtype=torch.float32) - low) /
                             (high - low)).clamp(0, 1)
            # Keep HF's FP32 evaluation order: scale before reciprocal.
            extrapolation = 1 - interpolation
            inverse = (1.0 / (factor * frequencies)) * (1 - extrapolation) + inverse * extrapolation
            metadata.update(beta_fast=fast, beta_slow=slow, truncate=truncate,
                            correction_range=(low, high))
    elif kind != "default":
        raise ValueError(f"Unsupported Bonsai RoPE type: {kind}")
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("RoPE attention_factor must be finite and positive")
    metadata.update(factor=factor, attention_factor=amplitude, inv_freq=inverse)
    return metadata


def build_rope_tables(config, context_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 ``(cos, signed_sin)`` tables of shape [context, head_dim].

    The second table is ``[-sin, +sin]``. To apply it, swap the two halves of
    each head without negating them, then evaluate ``x*cos + swapped*sin``.
    This equals HF's ``x*cos + rotate_half(x)*sin``. YaRN's attention factor
    multiplies both tables, including cosine at position zero.
    """
    if isinstance(context_length, bool) or int(context_length) != context_length or context_length <= 0:
        raise ValueError("context_length must be a positive integer")
    metadata = rope_parameters(config)
    angles = torch.outer(torch.arange(int(context_length), dtype=torch.float32), metadata["inv_freq"])
    cos = angles.cos() * metadata["attention_factor"]
    sin = angles.sin() * metadata["attention_factor"]
    return (torch.cat((cos, cos), dim=-1).to(torch.bfloat16),
            torch.cat((-sin, sin), dim=-1).to(torch.bfloat16))


class CPUReference:
    """Single-sequence, inference-only reference with bounded weight decoding.

    ``model_dir/manifest.json`` describes ``params.bin``. Only one row chunk
    is decoded for each F.linear call; no dense matrix cache is retained.
    ``forward(ids)`` starts at position zero without changing the KV cache.
    ``forward(ids, use_cache=True)`` appends a prompt chunk; ``step(id)`` appends
    one token. Logits have shape [tokens, vocabulary], or [vocabulary] for step.
    Set return_intermediates=True to return (logits, named BF16/FP32 tensors).
    The object can be used as a context manager to release its parameter map.
    """

    def __init__(self, model_dir, config=None, *, context_length=None, chunk_rows=128):
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text())
        if config is None:
            config = self.manifest.get("config")
            if config is None:
                config = json.loads((self.model_dir / "config.json").read_text())
        self.config = _configuration(config)
        cfg = self.config
        self.hidden_size = int(cfg["hidden_size"])
        self.heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg.get("num_key_value_heads", self.heads))
        self.head_dim = int(cfg.get("head_dim") or self.hidden_size // self.heads)
        self.layers = int(cfg["num_hidden_layers"])
        self.vocab_size = int(cfg["vocab_size"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        if min(self.hidden_size, self.heads, self.kv_heads, self.layers, self.vocab_size, int(chunk_rows)) <= 0:
            raise ValueError("Model dimensions and chunk_rows must be positive")
        if self.heads % self.kv_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("rms_norm_eps must be finite and positive")
        if cfg.get("hidden_act", "silu") != "silu":
            raise ValueError("Bonsai reference supports the Qwen3 SiLU gated MLP")
        if cfg.get("use_sliding_window") or "sliding_attention" in cfg.get("layer_types", []):
            raise ValueError("Bonsai reference requires full causal attention")
        self.context_length = int(cfg.get("max_position_embeddings", 32768) if context_length is None else context_length)
        self.chunk_rows = int(chunk_rows)
        self.block_size = int(self.manifest.get("block_size", self.manifest.get("vector_size", 128)))
        if self.block_size <= 0 or self.block_size % 4:
            raise ValueError("INT2 block_size must be positive and divisible by four")
        self.rope_metadata = rope_parameters(cfg)
        self.cos, self.signed_sin = build_rope_tables(cfg, self.context_length)
        self.tensors = self.manifest["tensors"]
        self._file = (self.model_dir / "params.bin").open("rb")
        self._mmap = None
        try:
            # Private writable mapping lets torch.frombuffer read without a
            # read-only-buffer warning. This class never modifies mapped bytes.
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_COPY)
            self._validate_tensors()
        except Exception:
            self.close()
            raise
        self.reset_cache()

    def _entry(self, name):
        seen = set()
        if name == "output.weight" and name not in self.tensors and self.config.get("tie_word_embeddings", False):
            name = "token_embd.weight"
        while True:
            if name in seen:
                raise ValueError(f"Cyclic tensor alias: {name}")
            seen.add(name)
            entry = self.tensors[name]
            target = entry if isinstance(entry, str) else entry.get("alias", entry.get("alias_of"))
            if target is None:
                return entry
            name = target

    def _validate_tensors(self):
        size = len(self._mmap)
        for name in self.tensors:
            entry = self._entry(name)
            shape = tuple(int(v) for v in entry["shape"])
            padded = tuple(int(v) for v in entry.get("padded_shape", shape))
            if len(shape) not in (1, 2) or len(shape) != len(padded) or any(a <= 0 or b < a for a, b in zip(shape, padded)):
                raise ValueError(f"Invalid tensor shape: {name}")
            dtype = entry["dtype"].lower()
            count = math.prod(padded)
            if dtype == "int2":
                block = int(entry.get("block_size", self.block_size))
                if len(shape) != 2 or block <= 0 or block % 4 or padded[1] % block:
                    raise ValueError(f"Invalid INT2 block geometry: {name}")
                ranges = (("data", count // 4), ("scale", count // block * 2))
            elif dtype == "bf16":
                ranges = (("data", count * 2),)
            else:
                raise ValueError(f"Unsupported tensor dtype {dtype}: {name}")
            for kind, expected in ranges:
                offset, length = int(entry[kind + "_offset"]), int(entry[kind + "_bytes"])
                if length != expected or offset < 0 or offset + length > size:
                    raise ValueError(f"Invalid {kind} byte range: {name}")

    def _buffer(self, offset, count, dtype):
        if self._mmap is None:
            raise RuntimeError("CPU reference is closed")
        values = torch.frombuffer(self._mmap, dtype=dtype, count=count, offset=offset)
        if sys.byteorder != "little" and values.element_size() > 1:
            # Swap a copy: the mapped parameters must remain little-endian for
            # subsequent row reads and the independently checked FPGA upload.
            return (values.view(torch.uint8).reshape(-1, values.element_size())
                    .flip(1).contiguous().reshape(-1).view(dtype))
        return values

    def tensor_rows(self, name, start=0, stop=None):
        """Decode selected logical matrix rows; padded rows/columns are removed."""
        entry = self._entry(name)
        shape = tuple(entry["shape"])
        padded = tuple(entry.get("padded_shape", shape))
        if len(shape) == 1:
            if start != 0 or stop not in (None, 1):
                raise ValueError("Row slicing requires a matrix tensor")
            return self._buffer(int(entry["data_offset"]), shape[0], torch.bfloat16).clone()
        stop = shape[0] if stop is None else stop
        if not (0 <= start < stop <= shape[0]):
            raise ValueError("Tensor row range is outside the logical shape")
        rows, columns = stop - start, padded[1]
        if entry["dtype"].lower() == "bf16":
            values = self._buffer(int(entry["data_offset"]) + start * columns * 2,
                                  rows * columns, torch.bfloat16).reshape(rows, columns)
            return values[:, :shape[1]].clone()
        packed = self._buffer(int(entry["data_offset"]) + start * columns // 4,
                              rows * columns // 4, torch.uint8)
        codes = (packed[:, None] >> torch.tensor([0, 2, 4, 6], dtype=torch.uint8)) & 3
        values = ((codes == 1).to(torch.int8) - (codes == 3).to(torch.int8)).reshape(rows, columns)
        block = int(entry.get("block_size", self.block_size))
        scales = self._buffer(int(entry["scale_offset"]) + start * (columns // block) * 2,
                              rows * columns // block, torch.bfloat16).reshape(rows, columns // block)
        result = (values.reshape(rows, -1, block).to(torch.bfloat16) * scales.abs()[..., None]).reshape(rows, columns)
        return result[:, :shape[1]].contiguous()

    def linear(self, x, name):
        """BF16 F.linear with at most chunk_rows dense weight rows resident."""
        entry = self._entry(name)
        rows, columns = entry["shape"]
        if x.shape[-1] != columns:
            raise ValueError(f"Input width does not match {name}")
        bias_name = name.removesuffix(".weight") + ".bias"
        bias = self.tensor_rows(bias_name) if bias_name in self.tensors else None
        result = torch.empty((*x.shape[:-1], rows), dtype=torch.bfloat16)
        for start in range(0, rows, self.chunk_rows):
            stop = min(start + self.chunk_rows, rows)
            weight = self.tensor_rows(name, start, stop)
            result[..., start:stop] = F.linear(x, weight, None if bias is None else bias[start:stop])
        return result

    def embedding(self, token_ids):
        return torch.stack([self.tensor_rows("token_embd.weight", int(token), int(token) + 1)[0]
                            for token in token_ids])

    def _norm(self, x, name):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(torch.bfloat16) * self.tensor_rows(name)

    @property
    def cache_length(self):
        return self._cache_length

    @property
    def kv_cache(self):
        """Per-layer (K, V), each [kv_heads, used_positions, head_dim]."""
        return tuple(self._cache)

    def reset_cache(self):
        self._cache = [None] * self.layers
        self._cache_length = 0

    @torch.inference_mode()
    def forward(self, token_ids, *, use_cache=False, return_intermediates=False):
        ids = torch.as_tensor(token_ids, device="cpu")
        if ids.ndim != 1 or ids.numel() == 0 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("token_ids must be a nonempty one-dimensional integer sequence")
        if ids.min() < 0 or ids.max() >= self.vocab_size:
            raise ValueError("Token id is outside the vocabulary")
        start = self._cache_length if use_cache else 0
        length = ids.numel()
        if start + length > self.context_length:
            raise ValueError("Input would exceed the configured context_length")
        captured = {}

        def save(name, value):
            if return_intermediates:
                captured[name] = value.clone()
            return value

        x = save("embedding", self.embedding(ids))
        cos = self.cos[start:start + length].unsqueeze(0)
        sin = self.signed_sin[start:start + length].unsqueeze(0)
        positions = torch.arange(start, start + length)
        causal = torch.arange(start + length)[None, :] > positions[:, None]
        pending_cache = []
        for layer in range(self.layers):
            prefix = f"blk.{layer}."
            key = f"layer.{layer}."
            residual = x
            normalized = save(key + "input_norm", self._norm(x, prefix + "attn_norm.weight"))
            q = save(key + "q_proj", self.linear(normalized, prefix + "attn_q.weight"))
            k = save(key + "k_proj", self.linear(normalized, prefix + "attn_k.weight"))
            v = save(key + "v_proj", self.linear(normalized, prefix + "attn_v.weight"))
            q = q.reshape(length, self.heads, self.head_dim).transpose(0, 1)
            k = k.reshape(length, self.kv_heads, self.head_dim).transpose(0, 1)
            v = v.reshape(length, self.kv_heads, self.head_dim).transpose(0, 1)
            q = save(key + "q_norm", self._norm(q, prefix + "attn_q_norm.weight"))
            k = save(key + "k_norm", self._norm(k, prefix + "attn_k_norm.weight"))
            half = self.head_dim // 2
            q = save(key + "q_rope", q * cos + torch.cat((q[..., half:], q[..., :half]), -1) * sin)
            k = save(key + "k_rope", k * cos + torch.cat((k[..., half:], k[..., :half]), -1) * sin)
            previous = self._cache[layer] if use_cache else None
            if previous is not None:
                k, v = torch.cat((previous[0], k), 1), torch.cat((previous[1], v), 1)
            if use_cache:
                pending_cache.append((k, v))
            repeated_k = k.repeat_interleave(self.heads // self.kv_heads, dim=0)
            repeated_v = v.repeat_interleave(self.heads // self.kv_heads, dim=0)
            scores = (q @ repeated_k.transpose(-1, -2)) * (self.head_dim ** -0.5)
            scores = save(key + "attention_scores", scores.masked_fill(causal.unsqueeze(0), -torch.inf))
            probabilities = save(key + "attention_probs", F.softmax(scores, dim=-1, dtype=torch.float32).to(torch.bfloat16))
            context = save(key + "attention_context", (probabilities @ repeated_v).transpose(0, 1).reshape(length, -1))
            attention = save(key + "attention_output", self.linear(context, prefix + "attn_output.weight"))
            x = save(key + "attention_residual", residual + attention)
            normalized = save(key + "post_attention_norm", self._norm(x, prefix + "ffn_norm.weight"))
            gate = save(key + "gate", self.linear(normalized, prefix + "ffn_gate.weight"))
            up = save(key + "up", self.linear(normalized, prefix + "ffn_up.weight"))
            activated = save(key + "activation", F.silu(gate) * up)
            mlp = save(key + "mlp", self.linear(activated, prefix + "ffn_down.weight"))
            x = save(key + "output", x + mlp)
        normalized = save("final_norm", self._norm(x, "output_norm.weight"))
        logits = save("logits", self.linear(normalized, "output.weight"))
        if use_cache:
            self._cache, self._cache_length = pending_cache, start + length
        return (logits, captured) if return_intermediates else logits

    def step(self, token_id, *, return_intermediates=False):
        output = self.forward([token_id], use_cache=True, return_intermediates=return_intermediates)
        return (output[0][0], output[1]) if return_intermediates else output[0]

    def close(self):
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if hasattr(self, "_file"):
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
