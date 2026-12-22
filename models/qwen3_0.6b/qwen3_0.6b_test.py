#!/usr/bin/env python3
"""
Qwen3-0.6B inference on accelerator: prefill + decode.

  - Config from qwen3_0.6b_config.json; weights from a single params artifact.
  - Compile and write a unified prefill + decoder image (qwen3_0.6b_bin/programs.bin +
    programs.json) every run; --run-from-bin reuses them instead (error unless they
    match the current layout).
  - Run prefill and then the decode loop.

Architecture notes vs Gemma3:
  - 28 layers, 16 Q heads / 8 KV heads (group_size=2), actual head_dim=128.
  - hidden_size=1024, mlp_intermediate=3072, vocab=151936.
  - QK RMSNorm per head (gamma_offset=0.0, like Gemma3 but no +1).
  - No post-attention norm; residual applied directly to o_proj output (like LLaMA).
  - No post-FFN norm; residual applied directly to down_proj output (like LLaMA).
  - post_attention_layernorm in HF IS the pre-FFN norm (like LLaMA).
  - Embedding NOT scaled by sqrt(hidden_size) (like LLaMA).
  - HF ties lm_head to the embedding; the accelerator stores both an exact BF16
    embedding table and a separately packed adaptive-IF4 LM-head copy.
  - Adaptive IF4 is the default for every layer; packaged BF16 L27 weights remain
    available through ``--bf16-last-layer``.
  - SwiGLU activation: silu_enable=True on gate_proj (like LLaMA).
  - Single RoPE base theta=1_000_000 (no local/global split).
  - RoPE applied per head (N=128) without lo|hi permutation.

Weights:
  - Default: qwen3_0.6b_bin/params.bin (generated from HF model if missing).
  - --local-weights: use qwen3_0.6b_bin/full_model_weights.bin instead.

Usage:
  python3 models/qwen3_0.6b/qwen3_0.6b_test.py
  python3 models/qwen3_0.6b/qwen3_0.6b_test.py --prompt "your prompt"
  python3 models/qwen3_0.6b/qwen3_0.6b_test.py --dev xdma0
  python3 models/qwen3_0.6b/qwen3_0.6b_test.py --local-weights
"""

import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
import time

# This file's folder; user_dma_core.py is two folders up (repo root); that directory is added to sys.path.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))

import user_dma_core
from user_dma_core import DMA_DEVICE_H2C, TYPE, UE_MODE, UE_VECTOR_SIZE, SCALE_BRAM_ELEMENTS, INSTRUCTION_SIZE_BYTES, set_dma_device, ue_35bit_addr_shifter
from user_dma_core import UnifiedEngine
from ue_sram import sram
from quant_lib import quantize
from models.profile_report import (aggregate_checkpoints, annotate_execution,
                                   measurement, write_profile_markdown)

# --- BROAD PRINT SUPPRESSION FOR LIBRARIES ---
import builtins

_original_print = builtins.print
_SILENT_MODE = False

def quiet_print(*args, **kwargs):
    """Suppress prints when _SILENT_MODE is True; otherwise print normally."""
    if _SILENT_MODE:
        return
    _original_print(*args, **kwargs)

builtins.print = quiet_print
# ---------------------------------------------

# down_proj K=3072 ≤ SCALE_BRAM_ELEMENTS=8192 — no K-split needed.

_DEVICE_DRAM_LIMIT = 0x100000000
_PROGRAM_DRAM_BASE = 0xE0000000
_RUNTIME_PREAMBLE_BYTES = 128
_EMBEDDING_DISPATCH_STRIDE_BYTES = 64

def _attention_flops(batch: int, aligned: int, head_dim: int, pre_scaled: bool) -> int:
    """FLOPs unified_attention_core returns for one call: optional Q pre-scale, Q.K^T with
    softmax and full-matrix bias, then scores.V  (matmat_mul_core: 2*M*K*N, +5*M*N softmax,
    +M*N bias)."""
    flops = 0 if pre_scaled else batch * head_dim
    flops += 2 * batch * head_dim * aligned + 6 * batch * aligned
    flops += 2 * batch * aligned * head_dim
    return flops


def _prefill_flops(ue, inst_meta: dict, actual_seq_len: int, pre_scaled: bool) -> int:
    """FLOPs the prefill program runs for ``actual_seq_len`` rows.

    The meta holds the count at the compile-time template length. Everything except
    attention is linear in the rows; attention is batch x context, and at run time its
    context is the 64-aligned ACTUAL length, so it is taken out of the template count and
    put back at the real size. Scaling the whole template linearly counted attention at the
    template's context width and gave prefill rates above the hardware peak."""
    template = int(inst_meta["prefill_template_seq_len"])
    calls = int(ue.LAYER_SIZE) * int(ue.num_kv_heads)
    def attention(rows):
        q_rows = rows * int(ue.group_size)
        return calls * _attention_flops(q_rows, ((q_rows + 63) // 64) * 64,
                                        int(ue.actual_head_dim), pre_scaled)
    linear = int(inst_meta["prefill_template_flops"]) - attention(template)
    return linear * actual_seq_len // max(template, 1) + attention(actual_seq_len)


def _decode_flops(ue, inst_meta: dict, first_context: int, steps: int, pre_scaled: bool) -> list:
    """Per-step FLOPs of the decode program for ``steps`` tokens, the first one attending
    over ``first_context`` positions. The meta count has attention at the compiled context
    (DECODER_ALIGNED_SEQ_LEN); each step really runs it over the 64-aligned live context."""
    calls = int(ue.LAYER_SIZE) * int(ue.num_kv_heads)
    def attention(aligned):
        return calls * _attention_flops(int(ue.group_size), aligned,
                                        int(ue.actual_head_dim), pre_scaled)
    fixed = int(inst_meta["decoder_total_flops"]) - attention(int(ue.DECODER_ALIGNED_SEQ_LEN))
    return [fixed + attention(((first_context + i + 63) // 64) * 64) for i in range(steps)]


def _shared_report(input_desc, engines, stages, prefill_tokens=None, decoded_tokens=None,
                   decode_first_tok_s=None, decode_avg_tok_s=None, peak_gflops=None) -> dict:
    """Shared TEST_RESULT keys that model_auto_test.py reads (_REPORT_REQUIRED / _REPORT_DECODER).

    ``stages`` is ``[(name, hw_seconds, gflop), ...]`` in run order.  ``hw_seconds`` is the
    device latency counter and ``gflop`` the compile-time theoretical FLOP count of what ran,
    in units of 1e9.  A value that was not measured is passed as None and stays null in the
    result -- nothing is estimated here.  ``peak_gflops`` defaults to the per-engine peak times
    ``engines``.  One engine does 128 FLOPs per clock cycle, i.e. 128 / clock_period_ns GFLOPS
    (= freq_MHz * 0.128, the expression gemma4 / qwen2.5 use).  user_dma_core.UE_PEAK_GFLOPS
    is 0.128 / clock_period_ns, which is that same peak in TFLOPS, so it is not used directly.
    """
    import user_dma_core as _udc
    if peak_gflops is None:
        clock_ns = getattr(_udc, "CLOCK_CYCLE_TIME_NS", None)
        peak_gflops = 128.0 / clock_ns * engines if (clock_ns and engines) else None

    def _num(value, digits=4):
        return round(float(value), digits) if value is not None else None

    def _pct(rate):
        return _num(100.0 * rate / peak_gflops, 2) if (rate is not None and peak_gflops) else None

    rows = []
    for name, hw_s, gflop in stages:
        rate = gflop / hw_s if (gflop is not None and hw_s) else None
        rows.append({"name": name, "hw_s": _num(hw_s, 6), "gflop": _num(gflop),
                     "gflops": _num(rate), "pct_peak": _pct(rate)})
    hw_all = [hw_s for _, hw_s, _ in stages]
    gflop_all = [gflop for _, _, gflop in stages]
    total_hw_s = sum(hw_all) if (hw_all and all(v is not None for v in hw_all)) else None
    total_gflop = sum(gflop_all) if (gflop_all and all(v is not None for v in gflop_all)) else None
    avg_gflops = total_gflop / total_hw_s if (total_gflop is not None and total_hw_s) else None
    return {
        "input": input_desc,
        "engines": engines,
        "peak_gflops": _num(peak_gflops),
        "stages": rows,
        "total_hw_s": _num(total_hw_s, 6),
        "total_gflop": _num(total_gflop),
        "avg_gflops": _num(avg_gflops),
        "avg_pct_peak": _pct(avg_gflops),
        "prefill_tokens": prefill_tokens,
        "decoded_tokens": decoded_tokens,
        "decode_first_tok_s": _num(decode_first_tok_s, 3),
        "decode_avg_tok_s": _num(decode_avg_tok_s, 3),
    }


def _parse_offset(val) -> int:
    """Parse offset/size from JSON: int or hex string like '0x24000000'."""
    if isinstance(val, str):
        return int(val, 0)
    return int(val)

def _model_layout_signature(cfg: dict) -> str:
    """Stable signature for config fields that determine packed/program addresses."""
    public_cfg = {key: value for key, value in cfg.items() if not key.startswith("_")}
    payload = json.dumps(public_cfg, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()

def _instruction_compiler_fingerprint(script_dir: str, execution_sig: str) -> str:
    """Hash every source that can change emitted accelerator instructions."""
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    sources = (
        ("model_codegen", os.path.join(script_dir, "qwen3_0.6b_test.py")),
        ("engine_codegen", os.path.join(repo_root, "user_dma_core.py")),
        ("multi_engine_codegen", os.path.join(repo_root, "multi_engine_shard.py")),
        ("decode_sharding", os.path.join(repo_root, "multi_engine_decode.py")),
        ("model_config", os.path.join(script_dir, "qwen3_0.6b_config.json")),
    )
    digest = hashlib.sha256()
    digest.update(b"qwen3_0.6b-program-abi-v1\0")
    digest.update(execution_sig.encode())
    for label, path in sources:
        digest.update(b"\0" + label.encode() + b"\0")
        with open(path, "rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()

def _weight_artifact_fingerprint(cfg: dict, script_dir: str) -> str:
    """Fingerprint the packed-weight ABI and canonical IF4 codec."""
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    digest = hashlib.sha256()
    digest.update(b"qwen3_0.6b-weight-pack-v2\0")
    digest.update(_model_layout_signature(cfg).encode())
    with open(os.path.join(repo_root, "quant_lib.py"), "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _expected_weight_bin_size(cfg: dict) -> int:
    """Return the exact byte length implied by all configured file regions."""
    embedding = cfg["special"]["embedding"]
    ends = [_parse_offset(embedding["token_embd_offset"]) + _parse_offset(embedding["token_embd_size"])]
    num_layers = cfg["file_info"]["num_layers"]
    layer_size = cfg["file_info"]["layer_size"]
    ends.extend(
        _parse_offset(region["offset"]) + (num_layers - 1) * layer_size + region["size"]
        for region in cfg.get("regions", {}).values()
    )
    ends.extend(
        _parse_offset(region["offset"]) + region["size"]
        for region in cfg.get("non_layer_regions", {}).values()
    )
    return max(ends)

def _device_bf16_embedding_layout(cfg: dict, model_base: int = 0x80000000) -> tuple[int, int]:
    """Return the fixed top-down device-DRAM slot for the exact BF16 table."""
    embedding = cfg["special"]["embedding"]
    size = (int(embedding["vocab_size"]) * int(embedding["embedding_dim"])
            * int(cfg["file_info"]["bytes_per_element"]))
    configured_size = _parse_offset(embedding["token_embd_size"])
    if configured_size != size:
        raise ValueError(
            f"Embedding layout mismatch: config region is {configured_size} bytes, "
            f"but vocab/dimension require {size}."
        )
    dram_limit = model_base + 2 * 2**30
    base = dram_limit - size
    if base < model_base + 0x60000000 or base % 64:
        raise ValueError(
            f"BF16 embedding slot 0x{base:X}..0x{dram_limit:X} is invalid."
        )
    return base, size

def _validate_program_embedding_separation(
        program_size: int, embedding_base: int, dispatch_size: int,
        program_base: int = _PROGRAM_DRAM_BASE) -> None:
    """Keep programs, runtime preamble, and token dispatch below the embedding."""
    aligned_program_size = (int(program_size) + 63) & ~63
    program_end = (program_base + aligned_program_size
                   + _RUNTIME_PREAMBLE_BYTES + int(dispatch_size))
    if program_end > embedding_base:
        raise ValueError(
            f"programs.bin, runtime preamble, and token dispatch end at "
            f"0x{program_end:X}, "
            f"overlapping the BF16 embedding table at 0x{embedding_base:X}."
        )

def _quantize_bf16_to_if4_packed(weight_bf16: torch.Tensor, block_size: int = 64) -> tuple[bytes, bytes]:
    """Pack BF16 weights as adaptive IF4, one scale per 64-value K block.

    The canonical codec picks INT4 or FP4 independently per block by minimum
    reconstruction MSE. The BF16 scale sign carries the hardware dispatch bit,
    so storage and accelerator kernels are unchanged from forced INT4.
    """
    return quantize("if4", weight_bf16, block_size=block_size)

def _validate_hf_model_layout(model, cfg: dict) -> None:
    """Reject a checkpoint whose architecture cannot match the packed layout."""
    fi = cfg["file_info"]
    hf_cfg = model.config
    expected_fields = {
        "model_type": "qwen3",
        "hidden_size": fi["hidden_size"],
        "intermediate_size": fi["mlp_elements"],
        "num_hidden_layers": fi["num_layers"],
        "num_attention_heads": fi["num_kv_heads"] * fi["group_size"],
        "num_key_value_heads": fi["num_kv_heads"],
        "head_dim": fi["actual_head_dim"],
        "vocab_size": fi["embedding_vocab"],
        "rope_theta": cfg["special"]["rope"]["theta"],
        "tie_word_embeddings": True,
    }
    mismatches = []
    for field, expected in expected_fields.items():
        actual = getattr(hf_cfg, field, None)
        if field == "rope_theta" and actual is None:
            rope_parameters = getattr(hf_cfg, "rope_parameters", None) or {}
            actual = rope_parameters.get("rope_theta")
        if actual != expected:
            mismatches.append(f"config.{field}={actual!r} (expected {expected!r})")
    if getattr(hf_cfg, "attention_bias", False):
        mismatches.append("config.attention_bias=True (bias tensors are not supported)")
    if mismatches:
        raise ValueError("Checkpoint architecture does not match Qwen3-0.6B layout: " + "; ".join(mismatches))

    hidden = fi["hidden_size"]
    q_width = fi["head_dim"] * fi["group_size"]
    kv_width = fi["head_dim"]
    intermediate = fi["mlp_elements"]
    vocab = fi["embedding_vocab"]

    def require_shape(name: str, tensor: torch.Tensor, expected: tuple[int, ...]) -> None:
        actual = tuple(tensor.shape)
        if actual != expected:
            raise ValueError(f"{name} has shape {actual}; expected {expected}")

    embedding = model.get_input_embeddings().weight
    lm_head = model.get_output_embeddings().weight
    require_shape("model.embed_tokens.weight", embedding, (vocab, hidden))
    require_shape("lm_head.weight", lm_head, (vocab, hidden))
    require_shape("model.norm.weight", model.model.norm.weight, (hidden,))
    if embedding.data_ptr() != lm_head.data_ptr() and not torch.equal(embedding, lm_head):
        raise ValueError("Checkpoint declares tied embeddings but input and output weights differ")

    if len(model.model.layers) != fi["num_layers"]:
        raise ValueError(f"Checkpoint has {len(model.model.layers)} layers; expected {fi['num_layers']}")
    for layer_idx, layer in enumerate(model.model.layers):
        tensors = {
            "input_layernorm.weight": (layer.input_layernorm.weight, (hidden,)),
            "post_attention_layernorm.weight": (layer.post_attention_layernorm.weight, (hidden,)),
            "self_attn.q_proj.weight": (layer.self_attn.q_proj.weight, (q_width, hidden)),
            "self_attn.k_proj.weight": (layer.self_attn.k_proj.weight, (kv_width, hidden)),
            "self_attn.v_proj.weight": (layer.self_attn.v_proj.weight, (kv_width, hidden)),
            "self_attn.o_proj.weight": (layer.self_attn.o_proj.weight, (hidden, q_width)),
            "self_attn.q_norm.weight": (layer.self_attn.q_norm.weight, (fi["actual_head_dim"],)),
            "self_attn.k_norm.weight": (layer.self_attn.k_norm.weight, (fi["actual_head_dim"],)),
            "mlp.gate_proj.weight": (layer.mlp.gate_proj.weight, (intermediate, hidden)),
            "mlp.up_proj.weight": (layer.mlp.up_proj.weight, (intermediate, hidden)),
            "mlp.down_proj.weight": (layer.mlp.down_proj.weight, (hidden, intermediate)),
        }
        for name, (tensor, expected) in tensors.items():
            require_shape(f"model.layers.{layer_idx}.{name}", tensor, expected)
        biased = [
            name for name, module in (
                ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj),
                ("v_proj", layer.self_attn.v_proj), ("o_proj", layer.self_attn.o_proj),
                ("gate_proj", layer.mlp.gate_proj), ("up_proj", layer.mlp.up_proj),
                ("down_proj", layer.mlp.down_proj),
            ) if getattr(module, "bias", None) is not None
        ]
        if biased:
            raise ValueError(f"model.layers.{layer_idx} has unsupported projection biases: {', '.join(biased)}")

def weight_bin_generate(script_dir: str | None = None, output_path: str | None = None) -> str:
    """Generate params.bin from Hugging Face model per qwen3_0.6b_config.json layout.
    Returns the path to the written file. Use this bin to replace full_model_weights.bin."""
    script_dir = script_dir or os.path.dirname(os.path.abspath(__file__))
    cfg = _load_config(script_dir)
    weight_defs = cfg["_weight_defs"]
    paths = cfg["paths"]
    paths_full = os.path.join(script_dir, paths["weights_bin"])
    out_path = output_path or paths_full

    model, model_dir = _ensure_hf_model(script_dir, cfg)
    _validate_hf_model_layout(model, cfg)
    gamma_offset = cfg["special"]["rms_norm"]["gamma_offset"]  # 0.0 for Qwen3
    emb_cfg = cfg["special"]["embedding"]
    token_embd_offset = _parse_offset(emb_cfg["token_embd_offset"])
    token_embd_size = _parse_offset(emb_cfg["token_embd_size"])
    LAYER_WEIGHT_SIZE = weight_defs["LAYER_WEIGHT_SIZE"]
    base_layer0 = weight_defs["BLK0_ATTN_NORM_WEIGHT"]
    num_layers = cfg["file_info"]["num_layers"]
    actual_head_dim = cfg["file_info"]["actual_head_dim"]
    blk0_structure = cfg["layers"]["structure"]

    # Compute total file size: max(offset + size) over all regions
    max_end = 0
    for key, r in cfg.get("regions", {}).items():
        off = weight_defs[key]
        max_end = max(max_end, off + (num_layers - 1) * LAYER_WEIGHT_SIZE + r["size"])
    for key, r in cfg.get("non_layer_regions", {}).items():
        off = weight_defs[key]
        max_end = max(max_end, off + r["size"])
    max_end = max(max_end, token_embd_offset + token_embd_size)
    buf = bytearray(max_end)

    def write_at(offset: int, data: bytes) -> None:
        end = offset + len(data)
        if offset < 0 or end > len(buf):
            raise ValueError(f"Write [{offset}, {end}) exceeds params.bin size {len(buf)}")
        buf[offset:end] = data

    def pad_region(data: bytes, size: int, label: str) -> bytes:
        if len(data) > size:
            raise ValueError(f"{label} has {len(data)} bytes; region allows {size}")
        return data + b"\x00" * (size - len(data))

    # Embedding
    embed = model.get_input_embeddings().weight.detach().cpu().to(torch.bfloat16)
    raw_emb = user_dma_core.tensor_le_bytes(embed)
    if len(raw_emb) != token_embd_size:
        raise ValueError(f"Embedding has {len(raw_emb)} bytes; config expects {token_embd_size}")
    write_at(token_embd_offset, raw_emb)

    # Layers
    for layer_idx in range(num_layers):
        layer = model.model.layers[layer_idx]
        attn = layer.self_attn

        # Qwen3 norms: gamma_offset=0.0 (stored as-is)
        gamma_in = (layer.input_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        q_w = attn.q_proj.weight.detach().cpu().to(torch.bfloat16)
        k_w = attn.k_proj.weight.detach().cpu().to(torch.bfloat16)
        v_w = attn.v_proj.weight.detach().cpu().to(torch.bfloat16)
        # Qwen3 has QK norm per actual head dim (128); store as (actual_head_dim,)
        gamma_q = (attn.q_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        gamma_k = (attn.k_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        o_w = attn.o_proj.weight.detach().cpu().to(torch.bfloat16)
        # Qwen3: no post-attention norm — write zero placeholder (pipeline skips this step)
        gamma_post = torch.zeros(cfg["file_info"]["hidden_size"], dtype=torch.bfloat16)
        # Qwen3: post_attention_layernorm IS the pre-FFN norm (same as LLaMA)
        gamma_ffn = (layer.post_attention_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        gate_w = layer.mlp.gate_proj.weight.detach().cpu().to(torch.bfloat16)
        up_w = layer.mlp.up_proj.weight.detach().cpu().to(torch.bfloat16)
        down_w = layer.mlp.down_proj.weight.detach().cpu().to(torch.bfloat16)
        # Qwen3: no post-FFN norm — write zero placeholder (pipeline skips this step)
        gamma_post_ffn = torch.zeros(cfg["file_info"]["hidden_size"], dtype=torch.bfloat16)

        # K=3072 ≤ SCALE_BRAM_ELEMENTS=8192 — single down_proj (no split needed)
        region_writes = [
            (gamma_in, "bf16"),
            (q_w, "if4"),
            (k_w, "if4"),
            (v_w, "if4"),
            (gamma_q, "bf16"),
            (gamma_k, "bf16"),
            (o_w, "if4"),
            (gamma_post, "bf16"),
            (gamma_ffn, "bf16"),
            (up_w, "if4"),
            (gate_w, "if4"),
            (down_w, "if4"),
            (gamma_post_ffn, "bf16"),
        ]
        j = 0
        i = 0
        while i < len(blk0_structure):
            off_key = blk0_structure[i]["key"]
            sz_key = f"{off_key}_SIZE"
            off = weight_defs[off_key]
            sz = weight_defs[sz_key]
            file_off = off + layer_idx * LAYER_WEIGHT_SIZE
            tensor, kind = region_writes[j]
            if kind == "if4":
                next_key = blk0_structure[i + 1]["key"]
                data_sz = weight_defs[f"{next_key}_SIZE"]
                data_bytes, scale_bytes = _quantize_bf16_to_if4_packed(tensor)
                scale_padded = pad_region(scale_bytes, sz, f"layer {layer_idx} {off_key}")
                data_padded = pad_region(data_bytes, data_sz, f"layer {layer_idx} {next_key}")
                write_at(file_off, scale_padded)
                data_off = weight_defs[next_key] + layer_idx * LAYER_WEIGHT_SIZE
                write_at(data_off, data_padded)
                i += 2
            else:
                t = tensor.detach().cpu().to(torch.bfloat16).contiguous()
                raw = pad_region(user_dma_core.tensor_le_bytes(t), sz,
                                 f"layer {layer_idx} {off_key}")
                write_at(file_off, raw)
                i += 1
            j += 1

    # ROPE: single base theta for all layers (rope_global_layers is empty)
    # Per-head frequencies: D_per_head = actual_head_dim // 2 = 64
    rope_cfg = cfg["special"]["rope"]
    theta = rope_cfg["theta"]
    num_positions = rope_cfg["num_positions"]
    D_per_head = actual_head_dim // 2  # 64
    inv_freq = 1.0 / (theta ** (torch.arange(D_per_head, dtype=torch.float32) / D_per_head))
    pos = torch.arange(num_positions, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)         # (num_positions, 64)
    cos_ = freqs.cos().to(torch.bfloat16)      # (num_positions, 64)
    sin_ = freqs.sin().to(torch.bfloat16)      # (num_positions, 64)
    # rope_hf_core(N=actual_head_dim=128) layout: [cos(64), cos(64), -sin(64), sin(64)]
    rope_tensor = torch.cat([cos_, cos_, -sin_, sin_], dim=1)  # (num_positions, 256)
    for off_key, sz_key in [("ROPE_LOCAL", "ROPE_LOCAL_SIZE"), ("ROPE_GLOBAL", "ROPE_GLOBAL_SIZE")]:
        sz = weight_defs[sz_key]
        raw = pad_region(user_dma_core.tensor_le_bytes(rope_tensor), sz, off_key)
        write_at(weight_defs[off_key], raw)

    # OUTPUT_NORM
    out_norm = (model.model.norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
    sz = weight_defs["OUTPUT_NORM_WEIGHT_SIZE"]
    raw = pad_region(user_dma_core.tensor_le_bytes(out_norm), sz,
                     "OUTPUT_NORM_WEIGHT")
    write_at(weight_defs["OUTPUT_NORM_WEIGHT"], raw)

    # LM_HEAD is tied to the embedding in HF. Materialize a separately quantized
    # copy for the accelerator's output projection.
    lm_head_w = model.lm_head.weight.detach().cpu().to(torch.bfloat16)
    scale_sz = weight_defs["LM_HEAD_WEIGHT_SCALE_SIZE"]
    data_sz = weight_defs["LM_HEAD_WEIGHT_DATA_SIZE"]
    data_bytes, scale_bytes = _quantize_bf16_to_if4_packed(lm_head_w)
    scale_padded = pad_region(scale_bytes, scale_sz, "LM_HEAD_WEIGHT_SCALE")
    data_padded = pad_region(data_bytes, data_sz, "LM_HEAD_WEIGHT_DATA")
    write_at(weight_defs["LM_HEAD_WEIGHT_SCALE"], scale_padded)
    write_at(weight_defs["LM_HEAD_WEIGHT_DATA"], data_padded)

    # Package the final layer's BF16 projection weights in params.bin. The
    # runtime can route this layer through BF16 to avoid compounding IF4 error,
    # and keeping the weights in the artifact makes run_from_bin truly offline.
    last_layer = model.model.layers[num_layers - 1]
    last_layer_bf16 = {
        "LAST_LAYER_Q_WEIGHT_BF16": last_layer.self_attn.q_proj.weight,
        "LAST_LAYER_K_WEIGHT_BF16": last_layer.self_attn.k_proj.weight,
        "LAST_LAYER_V_WEIGHT_BF16": last_layer.self_attn.v_proj.weight,
        "LAST_LAYER_O_WEIGHT_BF16": last_layer.self_attn.o_proj.weight,
        "LAST_LAYER_GATE_WEIGHT_BF16": last_layer.mlp.gate_proj.weight,
        "LAST_LAYER_UP_WEIGHT_BF16": last_layer.mlp.up_proj.weight,
        "LAST_LAYER_DOWN_WEIGHT_BF16": last_layer.mlp.down_proj.weight,
    }
    for key, weight in last_layer_bf16.items():
        raw = user_dma_core.tensor_le_bytes(weight.detach().cpu().to(torch.bfloat16))
        expected_size = weight_defs[f"{key}_SIZE"]
        if len(raw) != expected_size:
            raise ValueError(f"{key} has {len(raw)} bytes; config expects {expected_size}")
        write_at(weight_defs[key], raw)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf)
    meta_rel = paths.get("weights_meta", "qwen3_0.6b_bin/params.json")
    meta_path = os.path.join(script_dir, meta_rel)
    with open(meta_path, "w") as f:
        json.dump({
            "size": len(buf),
            "model_layout_sig": _model_layout_signature(cfg),
            "weight_fingerprint": _weight_artifact_fingerprint(cfg, script_dir),
        }, f)
    print(f"Generated weights bin: {out_path} ({len(buf)} bytes)")
    return out_path

def _ensure_hf_model(script_dir: str, cfg: dict):
    """Ensure HF model is downloaded and loaded. Returns (model, model_dir). Single place for download + load."""
    model_dir = os.path.join(script_dir, cfg["paths"]["hf_model_dir"])
    hf_repo = cfg["paths"]["hf_model_repo"]
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        _original_print(f"Downloading HF model {hf_repo} to {os.path.abspath(model_dir)} ...")
        # huggingface_hub 1.6 can race while finalizing large local-dir downloads
        # with multiple workers. A single worker is reliable and still resumes.
        snapshot_download(repo_id=hf_repo, local_dir=model_dir, max_workers=1)
        _original_print("Download complete.")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map=None, trust_remote_code=True
    )
    return model, model_dir

def _load_config(script_dir: str) -> dict:
    """Load qwen3_0.6b_config.json and build weight_defs (offset/size dict) from regions."""
    config_path = os.path.join(script_dir, "qwen3_0.6b_config.json")
    with open(config_path, "r") as f:
        cfg = json.load(f)
    weight_defs = {"LAYER_WEIGHT_SIZE": cfg["file_info"]["layer_size"]}
    for key, r in cfg.get("regions", {}).items():
        weight_defs[key] = _parse_offset(r["offset"])
        weight_defs[f"{key}_SIZE"] = r["size"]
    for key, r in cfg.get("non_layer_regions", {}).items():
        weight_defs[key] = _parse_offset(r["offset"])
        weight_defs[f"{key}_SIZE"] = r["size"]
    cfg["_weight_defs"] = weight_defs
    return cfg

# -----------------------------------------------------------------------------
# Qwen3-0.6B unified engine
# -----------------------------------------------------------------------------
class Qwen3_0_6b_UnifiedEngine(UnifiedEngine):
    """UnifiedEngine for Qwen3-0.6B: loads config + weight bin, compile_prefill/compile_decoder, run_prefill/run_decoder.

    Key architectural differences from Gemma3:
      - QK RMSNorm per actual head dim (128), gamma_offset=0.0.
      - No post-attention norm: residual applied directly to o_proj output.
      - No post-FFN norm: residual applied directly to down_proj output.
      - post_attention_layernorm in HF IS the pre-FFN norm.
      - Embedding NOT scaled by sqrt(hidden_size).
      - Tied HF embedding/lm_head: exact BF16 embedding rows live in device DRAM,
        alongside a separately quantized accelerator LM head.
      - SwiGLU (SiLU gate): silu_enable=True on gate_proj.
      - Single RoPE theta=1_000_000 for all layers; rope applied per head (N=128).
      - Per-KV-head flash attention (8 KV heads x 128 dim); group_size=2.
    """

    def __init__(self, script_dir: str | None = None, hf_model_dir: str | None = None,
                 weights_bin: str | None = None, use_bf16_last_layer: bool = False,
                 multi_core: int = 1):
        # Qwen3-0.6B DRAM layout in the 2 GiB accelerator window:
        #   params:       0x80000000 – 0xA0000000 (512 MB)
        #   tensors:      0xA0000000 – 0xE0000000 (KV cache + activations)
        #   programs:     0xE0000000 – 0xED740000 (bin, preamble, dispatch)
        #   embedding:    0xED740000 – 0x100000000 (exact BF16 rows)
        self.multi_core = int(multi_core)
        if self.multi_core < 1:
            raise ValueError("multi_core must be at least 1")
        self._model_base = 0x80000000
        self._board_windows = None
        self.shard_group = None
        self.controller_decoder = None
        self.sharded_weights = {}
        if self.multi_core > 1:
            from multi_engine_shard import model_multicore_layout
            self._board_windows, self._model_base = model_multicore_layout(self.multi_core)
        self._program_base = self._model_base + 0x60000000
        super().__init__(
            params_dram_base=self._model_base,
            tensor_dram_base=self._model_base + 0x20000000,
            program_dram_base=self._program_base,
        )
        self.script_dir = script_dir or os.path.dirname(os.path.abspath(__file__))
        self.use_bf16_last_layer = bool(use_bf16_last_layer)
        self._cfg = _load_config(self.script_dir)
        self.weight_defs = self._cfg["_weight_defs"]

        fi = self._cfg["file_info"]
        model = self._cfg["model"]
        # HF config.json rms_norm_eps (1e-6 for Qwen3), added as N * eps on the LALU RSQRT step;
        # softmax adds a small guard epsilon to sum(exp) (1 / (eps + sum)).
        self.rms_norm_eps = float(model.get("rms_norm_eps", 1e-6))
        self.softmax_epsilon = 1e-10
        paths = self._cfg["paths"]

        self.vector_length = fi["hidden_size"]           # 1024
        self.head_dim = fi["head_dim"]                   # 1024 (= num_kv_heads * actual_head_dim)
        self.actual_head_dim = fi["actual_head_dim"]     # 128
        self.num_kv_heads = fi["num_kv_heads"]           # 8
        self.bytes_per_element = fi["bytes_per_element"] # 2
        self.group_size = fi["group_size"]               # 2 (Q heads per KV head)
        self.mlp_elements = fi["mlp_elements"]           # 3072
        self.hf_model_dir = hf_model_dir or os.path.join(self.script_dir, paths["hf_model_dir"])
        # q_size = total Q output dim * bpe = (num_kv_heads * actual_head_dim * group_size) * bpe
        self.q_size = self.head_dim * self.group_size * self.bytes_per_element   # 1024*2*2 = 4096
        self.k_size = self.head_dim * self.bytes_per_element                     # 1024*2 = 2048
        self.MAX_CONTEXT_SIZE = model["max_context_size"]
        self.PREFILL_MAX_SEQ_LEN = int(model.get("prefill_max_seq_len", 256))
        self.LAYER_SIZE = fi["num_layers"]
        self.EMBEDDING_ELEMENTS = fi["embedding_vocab"]
        (self.DRAM_ADDR_TOKEN_EMBEDDING,
         self.DEVICE_EMBEDDING_TABLE_SIZE) = _device_bf16_embedding_layout(self._cfg, self._model_base)
        self.EMBEDDING_ROW_BYTES = self.vector_length * self.bytes_per_element
        self.EMBEDDING_DISPATCH_STRIDE_BYTES = _EMBEDDING_DISPATCH_STRIDE_BYTES
        self.EMBEDDING_DISPATCH_TABLE_SIZE = (
            self.EMBEDDING_ELEMENTS * self.EMBEDDING_DISPATCH_STRIDE_BYTES)
        # Dynamic-PBI GPR layout:
        #   reg 1 = TMP_REG            — scratch for reg_mul_imm + add_imm address math
        #   reg 2 = GPR_SEQ_LEN_REG    — runtime row count for matmul/norm/rope (M=seq_len ops)
        #   reg 3 = GPR_Q_SEQ_LEN_REG  — for ops with M = seq_len * group_size (Q-side norms/rope)
        #   reg 4 = GPR_ALIGNED_SEQ_LEN_REG — 64-aligned seq_len for dynamic unified_attention_core
        # Dynamic GPR allocation (via alloc_isa_reg) starts at 5; PBI op-internal loop counters
        # consume from there and release back at loop_end.
        fixed = self._cfg.get("fixed_isa_regs", {})
        self.TMP_REG            = fixed["TMP_REG"]
        self.gpr_seq_len        = fixed["GPR_SEQ_LEN_REG"]
        self.gpr_q_seq_len      = fixed["GPR_Q_SEQ_LEN_REG"]
        self.gpr_aligned_seq_len = fixed["GPR_ALIGNED_SEQ_LEN_REG"]
        self._isa_reg_counter = 5
        self.causal_mask_upper = False
        self._end_of_turn_token_id = model["end_of_turn_token_id"]

        # Single shared identity matrix slot (UE_VECTOR_SIZE × UE_VECTOR_SIZE,
        # populated by tensor_init). Passed as IDENTITY_DRAM_ADDR= to every
        # attention/transpose kernel call site.

        bin_path = weights_bin or paths["weights_bin"]
        full_path = os.path.join(self.script_dir, bin_path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Bin file not found: {full_path}")
        with open(full_path, "rb") as f:
            self.weight_bin = f.read()
        expected_size = _expected_weight_bin_size(self._cfg)
        if len(self.weight_bin) != expected_size:
            raise ValueError(
                f"Weight bin has {len(self.weight_bin)} bytes; config requires {expected_size}: {full_path}"
            )
        self.weight_init()
        self.tensor_init()
        if self.get_params_dram_addr() > self._model_base + 0x20000000:
            raise MemoryError("Qwen params overlap its tensor region")
        if self.get_tensor_dram_addr() > self._program_base:
            raise MemoryError("Qwen tensors overlap its program region")
        self.setup_multi_core()

    def setup_multi_core(self) -> None:
        """Copy output-column shards to independent DDR/HBM controllers for decode."""
        if self.multi_core == 1 or self.shard_group is not None:
            return
        from multi_engine_decode import ControllerShardedDecoder
        self.controller_decoder = ControllerShardedDecoder(
            self, self.multi_core, self._board_windows)
        self.shard_group = self.controller_decoder.scheduler
        layers = self.LAYER_SIZE - int(self.use_bf16_last_layer)
        for proj, k, n in (
                ("q", self.vector_length, self.head_dim * self.group_size),
                ("k", self.vector_length, self.head_dim),
                ("v", self.vector_length, self.head_dim),
                ("o", self.head_dim * self.group_size, self.vector_length),
                ("gate", self.vector_length, self.mlp_elements),
                ("up", self.vector_length, self.mlp_elements),
                ("down", self.mlp_elements, self.vector_length)):
            source = self._matmul_b_kwargs(0, proj)
            self.sharded_weights[proj] = self.controller_decoder.add_weight(
                name=proj, main_weight_addr=source["B_DRAM_ADDR"],
                main_scale_addr=source["SCALE_DRAM_ADDR"], K=k, N=n,
                layers=layers, main_layer_stride=self.weight_defs["LAYER_WEIGHT_SIZE"],
                data_type=TYPE.IF4)
        self.sharded_weights["lm_head"] = self.controller_decoder.add_weight(
            name="lm_head", main_weight_addr=self.DRAM_ADDR_LM_HEAD_QUANT,
            main_scale_addr=self.DRAM_ADDR_LM_HEAD_SCALE,
            K=self.vector_length, N=self.EMBEDDING_ELEMENTS, layers=1,
            main_layer_stride=0, data_type=TYPE.IF4)
        self.shard_group.verify_private_space()

    def _multicore_signature(self) -> str:
        layout = {"cores": self.multi_core, "model_base": self._model_base,
                  "windows": self._board_windows}
        return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()

    def instruction_paths(self, profile: bool = False) -> tuple[str, str]:
        paths = self._cfg["paths"]
        tag = (f"_mc{self.multi_core}_{self._multicore_signature()[:12]}"
               if self.multi_core > 1 else "")
        if profile:
            tag += "_profile"
        result = []
        for key in ("instruction_bin", "instruction_meta"):
            stem, ext = os.path.splitext(paths[key])
            result.append(os.path.join(self.script_dir, stem + tag + ext))
        return tuple(result)

    # XDMA drivers/bitstreams commonly cap one os.write() well below the large
    # contiguous model regions. Chunk every large H2C transfer so failures are
    # reported immediately instead of silently leaving partial weights in DRAM.
    DMA_CHUNK_BYTES = 1 * 1024 * 1024

    def dma_write(self, device: str, address: int, buffer, size: int) -> int:
        if size <= self.DMA_CHUNK_BYTES:
            written = super().dma_write(device, address, buffer, size)
            if written != size:
                raise OSError(f"DMA write at 0x{address:X}: wrote {written} of {size} bytes")
            return written

        if isinstance(buffer, (torch.Tensor, np.ndarray)):
            # Little-endian DRAM bytes on any host.
            raw = user_dma_core.dma_payload(buffer, size)
        elif isinstance(buffer, (bytes, bytearray, memoryview)):
            raw = memoryview(buffer).cast("B")[:size]
        else:
            raw = bytes(buffer)[:size]
        if len(raw) != size:
            raise ValueError(f"DMA source has {len(raw)} bytes; requested {size}")

        total = 0
        while total < size:
            chunk_size = min(self.DMA_CHUNK_BYTES, size - total)
            written = super().dma_write(
                device, address + total, raw[total : total + chunk_size], chunk_size,
            )
            if written != chunk_size:
                raise OSError(
                    f"DMA write at 0x{address + total:X}: wrote {written} of {chunk_size} bytes"
                )
            total += written
        return total

    # ---- On-FPGA repetition penalty (the sole decode path; no host sampling) ----
    # The penalty is folded into the LM-head matmul as its per-vocab additive C bias
    # (bias_mode="broadcast_N"): logits = W·h + bias, argmaxed ON CHIP, so the HW
    # argmax register already holds the penalized token id — no logit readback, no
    # host sort, fully deterministic.
    def _structural_token_ids(self) -> set:
        """Token ids that must NEVER be repetition-penalized: punctuation, whitespace,
        newline, and special tokens. These 'glue' tokens recur constantly; penalizing
        them over a long generation starves the model of grammar → word-salad. Cached."""
        cached = getattr(self, "_struct_ids_cache", None)
        if cached is not None:
            return cached
        import string
        allowed = set(string.punctuation) | set(string.whitespace) | set("—–’‘“”…·•‹›«»¡¿")
        ids = set(int(i) for i in (getattr(self.tokenizer, "all_special_ids", []) or []))
        for i in range(self.EMBEDDING_ELEMENTS):
            s = self.tokenizer.decode([i]).strip()
            if s == "" or all(ch in allowed for ch in s):
                ids.add(i)
        self._struct_ids_cache = ids
        return ids

    def _structural_ids_tensor(self) -> torch.Tensor:
        """1-D LongTensor of the structural/special token ids (cached)."""
        t = getattr(self, "_struct_ids_tensor_cache", None)
        if t is None:
            t = torch.tensor(sorted(self._structural_token_ids()), dtype=torch.long)
            self._struct_ids_tensor_cache = t
        return t

    def _write_penalty_bias(self, prev_tokens) -> None:
        """Build the per-vocab additive bias from the windowed token frequency and DMA it
        to PENALTY_BIAS_DRAM (the LM-head matmul's C term). bias[t] = clamp(−alpha·count[t],
        min=−cap); structural tokens stay 0. The HW argmax of (logits + bias) then returns
        the penalized token id — no logit readback. One full-buffer DMA per step."""
        vocab = self.EMBEDDING_ELEMENTS
        alpha = float(getattr(self, "pen_alpha", 1.0))
        cap = float(getattr(self, "pen_cap", 20.0))
        W = int(getattr(self, "rep_window", 256))
        window = prev_tokens[-W:]
        count = torch.zeros(vocab, dtype=torch.float32)
        if window:
            win = torch.tensor(window, dtype=torch.long)
            count.index_add_(0, win, torch.ones(win.numel(), dtype=torch.float32))
            count[self._structural_ids_tensor()] = 0.0   # never penalize punctuation/whitespace/specials
        bias = (-alpha * count).clamp(min=-cap).to(torch.bfloat16).view(1, vocab)
        self.dma_to_accelerator_memory(self.PENALTY_BIAS_DRAM, bias)

    def _load_last_layer_bf16(self) -> None:
        """DMA the packaged final-layer BF16 projections into params DRAM.

        With ``--bf16-last-layer``, prefill and decode route L27 through these
        weights to avoid compounding IF4 error. Keeping the seven tensors in
        ``params.bin`` also means the
        run-from-bin path never has to reopen the full Hugging Face checkpoint.
        """
        self._last_layer_bf16_addrs: dict[str, int] = {}
        if not self.use_bf16_last_layer:
            print(f"  Fast IF4 path selected for L{self.LAYER_SIZE-1}; "
                  "packaged BF16 fallback remains in params.bin")
            return
        regions = {
            "q": "LAST_LAYER_Q_WEIGHT_BF16",
            "k": "LAST_LAYER_K_WEIGHT_BF16",
            "v": "LAST_LAYER_V_WEIGHT_BF16",
            "o": "LAST_LAYER_O_WEIGHT_BF16",
            "gate": "LAST_LAYER_GATE_WEIGHT_BF16",
            "up": "LAST_LAYER_UP_WEIGHT_BF16",
            "down": "LAST_LAYER_DOWN_WEIGHT_BF16",
        }
        total_bytes = 0
        for name, key in regions.items():
            offset = self.weight_defs[key]
            sz = self.weight_defs[f"{key}_SIZE"]
            raw = self.weight_bin[offset : offset + sz]
            if len(raw) != sz:
                raise ValueError(f"params.bin is missing {key}: got {len(raw)} of {sz} bytes")
            addr = self.allocate_params_dram(sz)
            self.dma_write(DMA_DEVICE_H2C, addr, raw, sz)
            self._last_layer_bf16_addrs[name] = addr
            total_bytes += sz
        print(f"  Packaged BF16 L{self.LAYER_SIZE-1} weights DMA'd: "
              f"{total_bytes / 1024 / 1024:.1f} MB")

    def _matmul_b_kwargs(self, layer_idx: int, proj: str) -> dict:
        """Return matmat_mul_core B/scale/quant kwargs; routes the last layer
        through bf16 when ``_load_last_layer_bf16`` populated the addrs."""
        if (layer_idx == self.LAYER_SIZE - 1
                and self._last_layer_bf16_addrs
                and proj in self._last_layer_bf16_addrs):
            return {
                "B_DRAM_ADDR":   self._last_layer_bf16_addrs[proj],
                "is_B_quantized": False,
            }
        proj_to_attrs = {
            "q":    ("DRAM_ADDR_LAYER0_Q_PROJ_QUANT",     "DRAM_ADDR_LAYER0_Q_PROJ_SCALE"),
            "k":    ("DRAM_ADDR_LAYER0_K_PROJ_QUANT",     "DRAM_ADDR_LAYER0_K_PROJ_SCALE"),
            "v":    ("DRAM_ADDR_LAYER0_V_PROJ_QUANT",     "DRAM_ADDR_LAYER0_V_PROJ_SCALE"),
            "o":    ("DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT",  "DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE"),
            "gate": ("DRAM_ADDR_LAYER0_MLP_GATE_QUANT",   "DRAM_ADDR_LAYER0_MLP_GATE_SCALE"),
            "up":   ("DRAM_ADDR_LAYER0_MLP_UP_QUANT",     "DRAM_ADDR_LAYER0_MLP_UP_SCALE"),
            "down": ("DRAM_ADDR_LAYER0_MLP_DOWN_QUANT",   "DRAM_ADDR_LAYER0_MLP_DOWN_SCALE"),
        }
        quant_attr, scale_attr = proj_to_attrs[proj]
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        layer_off = layer_idx * LAYER_WEIGHT_SIZE
        return {
            "B_DRAM_ADDR":     getattr(self, quant_attr) + layer_off,
            "is_B_quantized":  True,
            "data_type":       TYPE.IF4,
            "SCALE_DRAM_ADDR": getattr(self, scale_attr) + layer_off,
        }

    def _decode_matmul(self, layer_idx: int, proj: str, *,
                       M: int, K: int, N: int,
                       A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                       gpr_M_reg: int = None, **extras) -> int:
        """Decode-path matmul dispatcher.

        IF4 path → quantized_matmat_core (fused, ~2× at M=1) — BUT only when
        ``K <= SCALE_BRAM_ELEMENTS`` (=8192). In larger model variants whose
        ``down_proj`` K exceeds 8192, the kernel's chunk math collapses to
        ``SCALE_BRAM // K = 0`` → ``N_chunk = 0`` → ``chunk_ranges(N, 0)``
        infinite loop. Fall back to ``matmat_mul_core`` (unfused) in that case;
        we lose the ~2× M=1 speedup on that one op but the rest of decode keeps
        the fused-kernel win.

        BF16 path (L27) → matmat_mul_core(is_B_quantized=False).
        Returns total FLOPS for accounting.
        """
        b = self._matmul_b_kwargs(layer_idx, proj)
        if b.get("is_B_quantized") and K <= SCALE_BRAM_ELEMENTS:
            if self.controller_decoder is not None:
                sharded_flops = self.controller_decoder.projection(
                    M=M, K=K, N=N, A_DRAM_ADDR=A_DRAM_ADDR,
                    B_DRAM_ADDR=b["B_DRAM_ADDR"], OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
                    SCALE_DRAM_ADDR=b["SCALE_DRAM_ADDR"], data_type=b["data_type"],
                    **extras)
                if sharded_flops is not None:
                    return sharded_flops
            self.quantized_matmat_core(
                M=M, K=K, N=N,
                A_DRAM_ADDR=A_DRAM_ADDR,
                B_DRAM_ADDR=b["B_DRAM_ADDR"],
                OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
                SCALE_DRAM_ADDR=b["SCALE_DRAM_ADDR"],
                data_type=b["data_type"],
                **extras)
            return 2 * M * K * N
        return self.matmat_mul_core(
            M=M, K=K, N=N,
            A_DRAM_ADDR=A_DRAM_ADDR, OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
            gpr_M_reg=gpr_M_reg,
            **b, **extras) or 0

    def _decode_rope_qk_shared(self, rope_addr_reg: int) -> int:
        """Apply decode RoPE to every K and Q head after loading the table once.

        All heads at a decode position use the same packed ``[cos | sin]`` row.
        The generic per-head helper reloads that row for every head; keeping it
        resident in URAM-B removes 23 redundant 512-byte table reads per layer
        without changing the BF16 arithmetic or output layout.
        """
        n = self.actual_head_dim
        half = n // 2
        bpe = self.bytes_per_element
        sram_x = sram(0x00000)
        sram_a = sram(0x20000)
        sram_d = sram(0x40000)
        sram_cos = sram(0x80000)
        sram_sin = sram_cos + n * bpe
        sram_bc = sram_sin + n * bpe

        # rope_addr_reg is the absolute word address of this position's packed
        # [cos(n), sin(n)] row.
        self.accelerator_memory_to_sram(
            accelerator_dram_address=self.DRAM_ADDR_ROPE_LOCAL,
            sram_address=sram_cos,
            element_size=2 * n,
            general_reg_src=rope_addr_reg,
        )

        def apply_rows(base: int, rows: int) -> None:
            for row in range(rows):
                addr = base + row * n * bpe
                self.accelerator_memory_to_sram(addr, sram_x, n)
                self.eltwise_mul_core(sram_x, sram_cos, sram_a, n)
                self.eltwise_mul_core(sram_x + half * bpe, sram_sin, sram_bc, half)
                self.eltwise_mul_core(sram_x, sram_sin + half * bpe,
                                      sram_bc + half * bpe, half)
                self.eltwise_add_core(sram_a, sram_bc, sram_d, n)
                self.sram_to_accelerator_memory(sram_d, addr, n)

        apply_rows(self.LAYER0_K_NORM_DRAM, self.num_kv_heads)
        apply_rows(self.LAYER0_Q_NORM_DRAM, self.num_kv_heads * self.group_size)
        return 4 * n * self.num_kv_heads * (1 + self.group_size)

    def get_embedding_for_tokens(self, token_ids: list[int] | tuple) -> torch.Tensor:
        """Return (len(token_ids), vector_length) bfloat16 tensor from self.embedding_weight (no scaling)."""
        tid_t = torch.tensor(token_ids, dtype=torch.long)
        out = torch.zeros(len(token_ids), self.vector_length, dtype=torch.bfloat16)
        valid = tid_t < self.embedding_weight.shape[0]
        out[valid] = self.embedding_weight[tid_t[valid]]
        return out

    def get_device_embedding_row_addr(self, token_id: int) -> int:
        """Return the byte address of one exact BF16 embedding row in device DRAM."""
        token_id = int(token_id)
        if not 0 <= token_id < self.EMBEDDING_ELEMENTS:
            raise ValueError(
                f"token_id={token_id} is outside embedding vocabulary "
                f"[0, {self.EMBEDDING_ELEMENTS})."
            )
        return self.DRAM_ADDR_TOKEN_EMBEDDING + token_id * self.EMBEDDING_ROW_BYTES

    def get_embedding_dispatch_entry_addr(self, token_id: int) -> int:
        """Return the executable dispatch-entry address for one token id."""
        self.get_device_embedding_row_addr(token_id)  # validates the id
        if not hasattr(self, "embedding_dispatch_addr"):
            raise RuntimeError("Embedding dispatch table was not built before decode.")
        return (self.embedding_dispatch_addr
                + int(token_id) * self.EMBEDDING_DISPATCH_STRIDE_BYTES)

    def build_embedding_dispatch_table(self, preamble_addr: int) -> int:
        """Build one two-instruction, 64-byte dispatch entry per token.

        The host launches the entry selected by the latest token id. The entry
        places that token's exact BF16 row word address in ``TMP_REG`` and jumps
        through the bucket-cached decoder preamble. This removes both embedding
        H2C DMA and instruction H2C DMA from the token-to-token hot path.
        """
        dispatch_addr = self.get_program_dram_addr()
        dispatch_end = dispatch_addr + self.EMBEDDING_DISPATCH_TABLE_SIZE
        if preamble_addr % 64 or dispatch_addr % 64:
            raise ValueError("Runtime preamble and embedding dispatch must be 64-byte aligned.")
        if dispatch_end > self.DRAM_ADDR_TOKEN_EMBEDDING:
            raise ValueError(
                f"Embedding dispatch ends at 0x{dispatch_end:X}, overlapping "
                f"the BF16 embedding table at 0x{self.DRAM_ADDR_TOKEN_EMBEDDING:X}."
            )

        print(f"  Building {self.EMBEDDING_ELEMENTS:,}-entry embedding dispatch "
              f"({self.EMBEDDING_DISPATCH_TABLE_SIZE / 2**20:.2f} MiB)...", flush=True)
        global _SILENT_MODE
        previous_silent_mode = _SILENT_MODE
        _SILENT_MODE = True
        try:
            self.start_capture()
            for token_id in range(self.EMBEDDING_ELEMENTS):
                entry_start = self.capture_count
                self.clear_inst_id()
                self.generate_instruction_add_set(
                    self.TMP_REG,
                    ue_35bit_addr_shifter(self.get_device_embedding_row_addr(token_id)),
                )
                self.generate_instruction_jump_abs(ue_35bit_addr_shifter(preamble_addr))
                entry_size = self.capture_count - entry_start
                if entry_size != 2:
                    raise RuntimeError(
                        f"Embedding dispatch entry {token_id} has {entry_size} instructions; "
                        "expected exactly 2."
                    )
            self.stop_capture()
            dispatch_size = self.get_capture_instruction_size_bytes()
            if dispatch_size != self.EMBEDDING_DISPATCH_TABLE_SIZE:
                raise RuntimeError(
                    f"Embedding dispatch is {dispatch_size} bytes; expected "
                    f"{self.EMBEDDING_DISPATCH_TABLE_SIZE}."
                )
            written = self.write_captured_instructions_to_dram(dispatch_addr)
            if written != dispatch_size:
                raise RuntimeError(
                    f"Embedding dispatch DMA wrote {written} of {dispatch_size} bytes."
                )
            allocated_addr = self.allocate_program_dram(dispatch_size)
            if allocated_addr != dispatch_addr:
                raise RuntimeError(
                    f"Embedding dispatch allocation moved from 0x{dispatch_addr:X} "
                    f"to 0x{allocated_addr:X}."
                )
        finally:
            if self.is_capture_on:
                self.stop_capture()
            self.clear_capture_buffer()
            _SILENT_MODE = previous_silent_mode

        self.embedding_dispatch_addr = dispatch_addr
        print(f"  Embedding dispatch ready at 0x{dispatch_addr:X}")
        return dispatch_addr

    def _load_rope_host(self, rope_theta: float | None = None) -> None:
        """Generate per-head RoPE (cos, cos, -sin, sin) on host and write to DRAM.
        D_per_head = actual_head_dim // 2 = 64. Both ROPE_LOCAL and ROPE_GLOBAL use the
        same theta (rope_global_layers is empty for Qwen3)."""
        rope_cfg = self._cfg["special"]["rope"]
        theta = rope_theta if rope_theta is not None else rope_cfg["theta"]
        num_rope_positions = rope_cfg["num_positions"]
        D_per_head = self.actual_head_dim // 2   # 64
        inv_freq = 1.0 / (theta ** (torch.arange(D_per_head, dtype=torch.float32) / D_per_head))
        pos = torch.arange(num_rope_positions, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)                     # (num_positions, 64)
        cos_ = freqs.cos().to(torch.bfloat16)
        sin_ = freqs.sin().to(torch.bfloat16)
        # rope_hf_core(N=actual_head_dim=128): [cos(64), cos(64), -sin(64), sin(64)]
        rope_tensor = torch.cat([cos_, cos_, -sin_, sin_], dim=1)  # (num_positions, 256)
        # Single DMA: write ROPE_LOCAL and ROPE_GLOBAL back-to-back (same table, same theta)
        rope_raw = user_dma_core.tensor_le_bytes(rope_tensor)
        local_sz  = self.weight_defs["ROPE_LOCAL_SIZE"]
        global_sz = self.weight_defs["ROPE_GLOBAL_SIZE"]
        local_raw  = (rope_raw + b"\x00" * local_sz)[:local_sz]
        global_raw = (rope_raw + b"\x00" * global_sz)[:global_sz]
        rope_buf = local_raw + global_raw
        rope_base = self.allocate_params_dram(len(rope_buf))
        self.dma_write(DMA_DEVICE_H2C, rope_base, rope_buf, len(rope_buf))
        self.DRAM_ADDR_ROPE_LOCAL  = rope_base
        self.DRAM_ADDR_ROPE_GLOBAL = rope_base + local_sz

    def weight_init(self) -> None:
        """Initialize DRAM from weight bin: load embedding+tokenizer offline from
        cached files, layers from bin, host-computed RoPE, then OUTPUT_NORM/LM_HEAD
        from bin. The embedding is read straight out of ``self.weight_bin`` (no HF
        model needed at this stage); the tokenizer is loaded with
        ``local_files_only=True``. ``main()`` runs ``weight_bin_generate`` first
        on a fresh machine — it handles the HF download — so by the time we get
        here both the weight bin and the tokenizer files exist locally."""
        emb_cfg = self._cfg["special"]["embedding"]
        token_embd_offset = _parse_offset(emb_cfg["token_embd_offset"])
        vocab_size = emb_cfg["vocab_size"]
        emb_dim = emb_cfg["embedding_dim"]
        emb_bytes = vocab_size * emb_dim * self.bytes_per_element
        raw_emb = memoryview(self.weight_bin)[token_embd_offset : token_embd_offset + emb_bytes]
        if len(raw_emb) != self.DEVICE_EMBEDDING_TABLE_SIZE:
            raise ValueError(
                f"BF16 embedding slice has {len(raw_emb)} bytes; "
                f"expected {self.DEVICE_EMBEDDING_TABLE_SIZE}."
            )
        print(f"  DMA exact BF16 embedding: {emb_bytes / 1024 / 1024:.2f} MB "
              f"→ DRAM 0x{self.DRAM_ADDR_TOKEN_EMBEDDING:X}...", flush=True)
        _embedding_dma_start = time.perf_counter()
        self.dma_write(
            DMA_DEVICE_H2C, self.DRAM_ADDR_TOKEN_EMBEDDING, raw_emb, emb_bytes)
        print(f"  BF16 embedding DMA done in "
              f"{time.perf_counter() - _embedding_dma_start:.1f}s")
        # Prefill still gathers prompt rows on the host. Keep one mutable copy
        # backing the torch view, but avoid another 296.75-MiB clone at startup.
        if user_dma_core.HOST_IS_LITTLE_ENDIAN:
            self._embedding_host_storage = bytearray(raw_emb)
            self.embedding_weight = torch.frombuffer(
                self._embedding_host_storage, dtype=torch.bfloat16).reshape(vocab_size, emb_dim)
        else:
            # The weight bin is little-endian; decode a native-order copy.
            self.embedding_weight = user_dma_core.tensor_from_le_bytes(
                raw_emb, torch.bfloat16).reshape(vocab_size, emb_dim)
        del raw_emb
        model_dir = os.path.join(self.script_dir, self._cfg["paths"]["hf_model_dir"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=True, local_files_only=True,
        )

        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        base_layer0 = self.weight_defs["BLK0_ATTN_NORM_WEIGHT"]
        blk0_regions = [
            (s["key"], f"{s['key']}_SIZE", s["attr"])
            for s in self._cfg["layers"]["structure"]
        ]
        non_layer = [
            (s["key"], f"{s['key']}_SIZE", s["attr"])
            for s in self._cfg["layers"]["non_layer"]
            if s["key"] not in ("ROPE_LOCAL", "ROPE_GLOBAL")  # RoPE loaded via _load_rope_host()
        ]

        layer0_end = (self.weight_defs["BLK0_POST_FFW_NORM_WEIGHT"] - base_layer0
                      + self.weight_defs["BLK0_POST_FFW_NORM_WEIGHT_SIZE"])
        assert layer0_end <= LAYER_WEIGHT_SIZE, (
            f"Layer 0 size mismatch: computed {layer0_end} > LAYER_WEIGHT_SIZE {LAYER_WEIGHT_SIZE}"
        )

        import time as _time
        print(f"\n--- Weights DRAM allocation, start at DRAM address: {self.get_params_dram_addr()} ---")
        layers_total = self.LAYER_SIZE * LAYER_WEIGHT_SIZE
        layers_base_dram = self.allocate_params_dram(layers_total)

        # Single large DMA for all layer weights: the bin file stores layers at base_layer0
        # with the same LAYER_WEIGHT_SIZE stride as DRAM, so data maps directly.
        # This avoids 28*20=560 small DMA calls (each with PCIe round-trip overhead).
        bin_layers_start = base_layer0
        print(f"  DMA layers: {layers_total // 1024 // 1024} MB → DRAM 0x{layers_base_dram:X}...", flush=True)
        _t0 = _time.perf_counter()
        self.dma_write(DMA_DEVICE_H2C, layers_base_dram,
                       self.weight_bin[bin_layers_start : bin_layers_start + layers_total],
                       layers_total)
        print(f"  DMA layers done in {_time.perf_counter() - _t0:.1f}s")
        # Set layer-0 DRAM attribute addresses from known offsets (same for all layers)
        for off_key, sz_key, attr in blk0_regions:
            offset_in_layer = self.weight_defs[off_key] - base_layer0
            setattr(self, attr, layers_base_dram + offset_in_layer)
        print(f"Layers 0..{self.LAYER_SIZE - 1} loaded: 0x{layers_base_dram:X} size {layers_total} (LAYER_WEIGHT_SIZE={LAYER_WEIGHT_SIZE})")

        # Single large DMA for all non-layer weights (OUTPUT_NORM + LM_HEAD).
        # Assemble a contiguous buffer then transfer in one shot.
        nl_slices = [self.weight_bin[self.weight_defs[k] : self.weight_defs[k] + self.weight_defs[s]]
                     for k, s, _ in non_layer]
        nl_buf = b"".join(nl_slices)
        print(f"  DMA non-layer weights: {len(nl_buf) // 1024 // 1024} MB...", flush=True)
        _t0 = _time.perf_counter()
        nl_base_dram = self.allocate_params_dram(len(nl_buf))
        self.dma_write(DMA_DEVICE_H2C, nl_base_dram, nl_buf, len(nl_buf))
        print(f"  DMA non-layer done in {_time.perf_counter() - _t0:.1f}s")
        nl_offset = 0
        for off_key, sz_key, attr in non_layer:
            setattr(self, attr, nl_base_dram + nl_offset)
            nl_offset += self.weight_defs[sz_key]

        self._load_rope_host()

        # Load the packaged final-layer BF16 matmul weights. Their allocation
        # order is shared with run_from_bin because program addresses are baked.
        self._load_last_layer_bf16()

        # Every artifact slice needed at runtime has now been copied to host
        # tensors or device DRAM. Drop the 645 MiB source blob before allocating
        # activation tensors.
        self.weight_bin = b""

        print(f"    Allocate weights end at DRAM address: 0x{self.get_params_dram_addr():X}, usage: {self.get_params_dram_usage()} bytes")
        print("Tokenizer loaded successfully.")

    def tensor_init(self) -> None:
        """Initialize hardware DRAM tensors for Qwen3-0.6B.

        KV cache layout (per layer, per KV head):
          LAYER0_V_DRAM[layer][kv_h][t]  (MAX_CONTEXT_SIZE * actual_head_dim per head)
          LAYER0_K_ROPE_DRAM[layer][kv_h][t]  (same shape)
        KV cache is placed last in the activation region so it can grow with max_context_size.
        """
        seq_len = self.MAX_CONTEXT_SIZE
        # Qwen3: q_seq_len = seq_len * group_size (2 Q heads per KV head)
        q_seq_len = seq_len * self.group_size
        aligned_seq_len = ((q_seq_len + 63) // 64) * 64
        ahd = self.actual_head_dim   # 128
        nkvh = self.num_kv_heads     # 8
        bpe = self.bytes_per_element

        print(f"Allocate tensor dram start at DRAM address: 0x{self.get_tensor_dram_addr():X}")

        # --- Fixed tensors (reused per layer, do not grow with KV cache) ---
        # Constant zero and identity buffers
        zero_add = torch.zeros(seq_len * self.head_dim, dtype=torch.bfloat16)
        self.ZERO_DRAM_ADDR = self.allocate_tensor_dram(seq_len * self.head_dim * bpe)
        self.dma_to_accelerator_memory(self.ZERO_DRAM_ADDR, zero_add)
        # Single UE_VECTOR_SIZE × UE_VECTOR_SIZE identity matrix reused by
        # unified_attention_core's V^T transpose. Passed as IDENTITY_DRAM_ADDR= at
        # every call site; bin bakes one address.
        self.IDENTITY_DRAM_ADDR = self.allocate_tensor_dram(UE_VECTOR_SIZE * UE_VECTOR_SIZE * bpe)
        self.dma_to_accelerator_memory(self.IDENTITY_DRAM_ADDR, torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16))
        self.PREFILL_ALIGNED_SEQ_LEN = ((self.PREFILL_MAX_SEQ_LEN * self.group_size + 63) // 64) * 64
        self.DECODER_ALIGNED_SEQ_LEN = ((self.MAX_CONTEXT_SIZE + 63) // 64) * 64
        # ATTN_P scratch retained for compatibility with the flash-buffer address map.
        aligned_q_max = self.PREFILL_ALIGNED_SEQ_LEN
        self.LAYER0_FLASH_ATTN_P_DRAM = self.allocate_tensor_dram(aligned_q_max * aligned_q_max * bpe)

        # Per-head flash attention buffers: one KV head at a time, reused across heads
        # FLASH_Q: (q_seq_len_aligned, ahd) for one KV head's Q group (group_size=2 Q heads)
        self.LAYER0_FLASH_Q_DRAM = self.allocate_tensor_dram(aligned_seq_len * ahd * bpe)
        self.LAYER0_FLASH_K_DRAM = self.allocate_tensor_dram(aligned_seq_len * ahd * bpe)
        self.LAYER0_FLASH_V_DRAM = self.allocate_tensor_dram(aligned_seq_len * ahd * bpe)
        zero_pad = torch.zeros(aligned_seq_len * ahd, dtype=torch.bfloat16)
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_Q_DRAM, zero_pad)
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_K_DRAM, zero_pad)
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_V_DRAM, zero_pad)

        # Per-head flash output (seq_len * group_size, ahd); reused across KV heads
        self.LAYER0_FLASH_OUT_HEAD_DRAM = self.allocate_tensor_dram(aligned_seq_len * ahd * bpe)
        # Final assembled flash output (seq_len, head_dim * group_size) = (seq_len, 2048)
        self.LAYER0_FLASH_OUTPUT_DRAM = self.allocate_tensor_dram(seq_len * self.head_dim * self.group_size * bpe)
        def _unified_scratch_elems(batch: int, aligned: int) -> int:
            return (ahd + aligned) * aligned + batch * ahd
        scratch_elems = max(
            _unified_scratch_elems(self.PREFILL_ALIGNED_SEQ_LEN, self.PREFILL_ALIGNED_SEQ_LEN),
            _unified_scratch_elems(self.group_size, self.DECODER_ALIGNED_SEQ_LEN),
        )
        self.LAYER0_FLASH_SCRATCH_DRAM = self.allocate_tensor_dram(scratch_elems * bpe)
        bias_elems = max(
            self.PREFILL_ALIGNED_SEQ_LEN * self.PREFILL_ALIGNED_SEQ_LEN,
            self.group_size * self.DECODER_ALIGNED_SEQ_LEN,
        )
        self.LAYER0_FLASH_BIAS_DRAM = self.allocate_tensor_dram(bias_elems * bpe)

        # Layer intermediate tensors
        self.LAYER0_INPUT_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_PRE_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_Q_DRAM = self.allocate_tensor_dram(seq_len * self.q_size)
        self.LAYER0_K_DRAM = self.allocate_tensor_dram(seq_len * self.k_size)
        self.LAYER0_K_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.k_size)
        self.LAYER0_Q_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.q_size)
        # V proj temp buffer: standard layout (seq_len, head_dim) = (seq_len, nkvh * ahd)
        self.LAYER0_V_PROJ_TEMP = self.allocate_tensor_dram(seq_len * self.k_size)
        self.LAYER0_ATTN_PROJ_OUTPUT_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        # POST_ATTN_NORM_DRAM: Qwen3 has no post-attn norm; allocated but unused in pipeline
        self.LAYER0_POST_ATTN_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_POST_ATTN_RESIDUAL_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_PRE_MLP_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_MLP_GATE_DRAM = self.allocate_tensor_dram(seq_len * self.mlp_elements * 2)
        self.LAYER0_MLP_UP_DRAM = self.allocate_tensor_dram(seq_len * self.mlp_elements * 2)
        self.LAYER0_MLP_MULT_DRAM = self.allocate_tensor_dram(seq_len * self.mlp_elements * 2)
        self.LAYER0_MLP_DOWN_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        # K=3072 fits in SCALE_BRAM directly — no split buffers needed
        # POST_MLP_NORM_DRAM: Qwen3 has no post-FFN norm; allocated but unused in pipeline
        self.LAYER0_POST_MLP_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_OUTPUT_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.OUTPUT_NORM_DRAM = self.allocate_tensor_dram(1 * self.vector_length * bpe)
        self.LOGITS_DRAM = self.allocate_tensor_dram(1 * self.EMBEDDING_ELEMENTS * bpe)

        # --- KV cache (at tail of activation region, grows with MAX_CONTEXT_SIZE) ---
        # Per-head contiguous layout: [layer][kv_head][position] = ahd elements per position
        kv_cache_total = self.LAYER_SIZE * nkvh * self.MAX_CONTEXT_SIZE * ahd * bpe
        self.LAYER0_V_DRAM = self.allocate_tensor_dram(kv_cache_total)
        self.LAYER0_K_ROPE_DRAM = self.allocate_tensor_dram(kv_cache_total)
        zero_kv = torch.zeros(kv_cache_total // bpe, dtype=torch.bfloat16)
        self.dma_to_accelerator_memory(self.LAYER0_V_DRAM, zero_kv)
        self.dma_to_accelerator_memory(self.LAYER0_K_ROPE_DRAM, zero_kv)

        # On-FPGA repetition penalty: per-vocab additive bias (the LM-head matmul's C term,
        # bias_mode="broadcast_N"). Allocated LAST so adding it never shifts the addresses
        # baked into the bin; run_from_bin's tensor_init allocates it at the same position.
        # All-zero = no penalty. The host refreshes it each penalized step (_write_penalty_bias).
        self.PENALTY_BIAS_DRAM = self.allocate_tensor_dram(1 * self.EMBEDDING_ELEMENTS * self.bytes_per_element)
        self.dma_to_accelerator_memory(self.PENALTY_BIAS_DRAM,
                                       torch.zeros(1, self.EMBEDDING_ELEMENTS, dtype=torch.bfloat16))

        print(f"    Allocate tensor dram end at DRAM address: 0x{self.get_tensor_dram_addr():X}, usage: {self.get_tensor_dram_usage()} bytes")

    def _emit_prefill_program(self, seq_len: int, layer_size: int,
                              profile: bool = False) -> dict:
        """Emit ONE seq_len-agnostic prefill program (no capture-session boundary).

        Caller wraps this in start_capture()/stop_capture(). The emitted program
        ends with a halt so it can be jumped to via a runtime preamble that
        primes gpr_seq_len / gpr_q_seq_len / gpr_aligned_seq_len GPRs.

        ``seq_len`` here is a **compile-time template** used only for FLOPS
        bookkeeping and as the static ``M=`` arg to PBI ops (overridden at
        runtime by ``gpr_M_reg``). K/V/Q scatter, FLASH_K/V duplication, and the
        FLASH_OUTPUT assembly are emitted as **PBI runtime loops** keyed off
        ``gpr_seq_len``, so the bin is truly seq_len-agnostic up to
        ``MAX_CONTEXT_SIZE`` regardless of the template value.

        All bulk ops (rms_norm, matmat, rope, eltwise) are PBI-dispatched via
        gpr_M_reg=self.gpr_seq_len. Per-token outer loops for matmul/norm/rope
        run gpr_seq_len iterations at runtime regardless of the template value.
        Attention is an inline unified_attention_core call per KV head, reading its
        live KV length from gpr_aligned_seq_len.
        """
        q_seq_len = seq_len * self.group_size
        aligned_seq_len = ((q_seq_len + 63) // 64) * 64

        ahd  = self.actual_head_dim   # 128
        nkvh = self.num_kv_heads      # 8
        qpkv = self.group_size        # 2 (Q heads per KV head)
        bpe  = self.bytes_per_element
        hd   = self.head_dim          # 1024
        ROPE_WEIGHT_ADDR = self.DRAM_ADDR_ROPE_LOCAL   # single base for all layers

        # Reset dynamic GPR allocator so PBI-op-internal loop counters don't
        # accumulate across consecutive layers. (Also done in compile_instructions
        # but defensively reset here too.)
        self._isa_reg_counter = 5

        # Attention is now inline per (layer, kv_head): no shared subroutine, no
        # return-address register, no jump patching.

        total_flops = 0
        checkpoints = []
        checkpoint_flops = 0

        def _checkpoint(name: str) -> None:
            nonlocal checkpoint_flops
            if not profile:
                return
            self.generate_instruction_halt()
            self.pad_capture_to_64b_boundary()
            resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
            checkpoints.append([name, f"0x{resume:X}",
                                int(total_flops - checkpoint_flops)])
            checkpoint_flops = total_flops
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        for layer_idx in range(layer_size):
            _original_print(f"    prefill layer {layer_idx + 1}/{layer_size}", end="\r", flush=True)
            layer_off = layer_idx * LAYER_WEIGHT_SIZE
            layer_input_addr = (self.LAYER0_INPUT_DRAM if layer_idx == 0
                                else self.LAYER0_OUTPUT_DRAM)

            # Pre-norm (input_layernorm) — M=seq_len rows at runtime via gpr_seq_len
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=layer_input_addr,
                              OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                              gpr_M_reg=self.gpr_seq_len) or 0)
            _checkpoint(f"L{layer_idx}_pre_norm")

            # Q, K, V projections — M=seq_len rows at runtime
            total_flops += (self.matmat_mul_core(M=seq_len, K=self.vector_length, N=hd * qpkv,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_Q_DRAM,
                gpr_M_reg=self.gpr_seq_len, **self._matmul_b_kwargs(layer_idx, "q")) or 0)
            total_flops += (self.matmat_mul_core(M=seq_len, K=self.vector_length, N=hd,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_K_DRAM,
                gpr_M_reg=self.gpr_seq_len, **self._matmul_b_kwargs(layer_idx, "k")) or 0)
            total_flops += (self.matmat_mul_core(M=seq_len, K=self.vector_length, N=hd,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_V_PROJ_TEMP,
                gpr_M_reg=self.gpr_seq_len, **self._matmul_b_kwargs(layer_idx, "v")) or 0)
            _checkpoint(f"L{layer_idx}_qkv_proj")

            # QK RMSNorm per head — M = seq_len * nkvh and M = seq_len * nkvh * qpkv.
            # Compute M for each into TMP_REG via reg_mul_imm(gpr_seq_len, multiplier).
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, nkvh)
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len * nkvh, N=ahd, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                              OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off,
                              gpr_M_reg=self.TMP_REG) or 0)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, nkvh * qpkv)
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len * nkvh * qpkv, N=ahd, A_DRAM_ADDR=self.LAYER0_Q_DRAM,
                              OUTPUT_DRAM_ADDR=self.LAYER0_Q_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off,
                              gpr_M_reg=self.TMP_REG) or 0)

            # RoPE per head per token via rope_hf_core_dram_gqa:
            # K_NORM layout per token: nkvh groups sharing one cos/sin row.
            # Q_NORM layout per token: (nkvh*qpkv) groups sharing one cos/sin row.
            # Runtime row count = gpr_seq_len tokens.
            total_flops += self.rope_hf_core_dram_gqa(
                M=seq_len, group_size=nkvh, N=ahd,
                input_dram_addr=self.LAYER0_K_NORM_DRAM,
                output_dram_addr=self.LAYER0_K_NORM_DRAM,
                cos_dram_addr=ROPE_WEIGHT_ADDR,
                sin_dram_addr=ROPE_WEIGHT_ADDR + ahd * bpe,
                gpr_M_reg=self.gpr_seq_len)
            total_flops += self.rope_hf_core_dram_gqa(
                M=seq_len, group_size=nkvh * qpkv, N=ahd,
                input_dram_addr=self.LAYER0_Q_NORM_DRAM,
                output_dram_addr=self.LAYER0_Q_NORM_DRAM,
                cos_dram_addr=ROPE_WEIGHT_ADDR,
                sin_dram_addr=ROPE_WEIGHT_ADDR + ahd * bpe,
                gpr_M_reg=self.gpr_seq_len)

            # Pre-scale the full token-major Q tensor once. The eight per-KV-head
            # attention calls then consume already-scaled slices.
            self.generate_instruction_reg_mul_imm(
                self.TMP_REG, self.gpr_seq_len, nkvh * qpkv)
            total_flops += self.eltwise_core_dram(
                M=seq_len * nkvh * qpkv,
                N=ahd,
                dram_a=self.LAYER0_Q_NORM_DRAM,
                dram_b=None,
                dram_out=self.LAYER0_Q_NORM_DRAM,
                mode=UE_MODE.MUL_BROADCAST,
                scalar=1.0 / math.sqrt(ahd),
                gpr_M_reg=self.TMP_REG,
            )
            _checkpoint(f"L{layer_idx}_qk_norm_rope_scale")

            # Per-KV-head: scatter K/V to cache + flash buffers, scatter Q, then flash_attention.
            # All per-token scatters are PBI runtime loops (gpr_seq_len trips) — the bin is
            # truly seq_len-agnostic up to MAX_CONTEXT_SIZE; no PREFILL_MAX_SEQ_LEN cap.
            for kv_h in range(nkvh):
                k_cache_base = (self.LAYER0_K_ROPE_DRAM
                                + layer_idx * nkvh * self.MAX_CONTEXT_SIZE * ahd * bpe
                                + kv_h * self.MAX_CONTEXT_SIZE * ahd * bpe)
                v_cache_base = (self.LAYER0_V_DRAM
                                + layer_idx * nkvh * self.MAX_CONTEXT_SIZE * ahd * bpe
                                + kv_h * self.MAX_CONTEXT_SIZE * ahd * bpe)

                # K scatter: K_NORM[t][kv_h] → K cache[kv_h][t] + FLASH_K[t*qpkv+g] for g in 0..qpkv-1
                k_write_specs = [(k_cache_base, ahd * bpe)]
                for g in range(qpkv):
                    k_write_specs.append((self.LAYER0_FLASH_K_DRAM + g * ahd * bpe, qpkv * ahd * bpe))
                self._emit_pbi_scatter_per_token(
                    read_base=self.LAYER0_K_NORM_DRAM + kv_h * ahd * bpe,
                    read_stride_bytes=nkvh * ahd * bpe,
                    write_specs=k_write_specs,
                    sram_byte_addr=sram(0x10000),
                    element_count=ahd,
                    gpr_seq_len=self.gpr_seq_len,
                    template_seq_len=seq_len,
                )
                # V scatter: V_PROJ_TEMP[t][kv_h] → V cache[kv_h][t] + FLASH_V[t*qpkv+g]
                v_write_specs = [(v_cache_base, ahd * bpe)]
                for g in range(qpkv):
                    v_write_specs.append((self.LAYER0_FLASH_V_DRAM + g * ahd * bpe, qpkv * ahd * bpe))
                self._emit_pbi_scatter_per_token(
                    read_base=self.LAYER0_V_PROJ_TEMP + kv_h * ahd * bpe,
                    read_stride_bytes=nkvh * ahd * bpe,
                    write_specs=v_write_specs,
                    sram_byte_addr=sram(0x20000),
                    element_count=ahd,
                    gpr_seq_len=self.gpr_seq_len,
                    template_seq_len=seq_len,
                )

                # Q scatter: Q_NORM[t][kv_h*qpkv:kv_h*qpkv+qpkv] → FLASH_Q[t*qpkv:(t+1)*qpkv]
                # Per token, copy qpkv contiguous Q rows (qpkv*ahd elements) in one DMA.
                self._emit_pbi_scatter_per_token(
                    read_base=self.LAYER0_Q_NORM_DRAM + kv_h * qpkv * ahd * bpe,
                    read_stride_bytes=nkvh * qpkv * ahd * bpe,
                    write_specs=[(self.LAYER0_FLASH_Q_DRAM, qpkv * ahd * bpe)],
                    sram_byte_addr=sram(0x30000),
                    element_count=qpkv * ahd,
                    gpr_seq_len=self.gpr_seq_len,
                    template_seq_len=seq_len,
                )

                total_flops += (self.unified_attention_core(softmax_epsilon=self.softmax_epsilon,
                    batch=q_seq_len,
                    aligned_seq_len=aligned_seq_len,
                    head_dim=ahd,
                    Q_DRAM_ADDR=self.LAYER0_FLASH_Q_DRAM,
                    K_DRAM_ADDR=self.LAYER0_FLASH_K_DRAM,
                    V_DRAM_ADDR=self.LAYER0_FLASH_V_DRAM,
                    BIAS_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_OUT_HEAD_DRAM,
                    SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                    IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                    gpr_batch_reg=self.gpr_q_seq_len,
                    gpr_aligned_seq_len_reg=self.gpr_aligned_seq_len,
                    q_pre_scaled=True,
                ) or 0)

                # Assemble per-head output into FLASH_OUTPUT_DRAM. Per token, copy
                # qpkv contiguous rows from FLASH_OUT_HEAD[t*qpkv:(t+1)*qpkv] to
                # FLASH_OUTPUT[t][kv_h*qpkv:(kv_h+1)*qpkv]. PBI runtime loop.
                self._emit_pbi_scatter_per_token(
                    read_base=self.LAYER0_FLASH_OUT_HEAD_DRAM,
                    read_stride_bytes=qpkv * ahd * bpe,
                    write_specs=[(self.LAYER0_FLASH_OUTPUT_DRAM + kv_h * qpkv * ahd * bpe,
                                  hd * qpkv * bpe)],
                    sram_byte_addr=sram(0x40000),
                    element_count=qpkv * ahd,
                    gpr_seq_len=self.gpr_seq_len,
                    template_seq_len=seq_len,
                )

            _checkpoint(f"L{layer_idx}_kv_attention")

            # o_proj
            total_flops += (self.matmat_mul_core(M=seq_len, K=hd * qpkv, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                gpr_M_reg=self.gpr_seq_len, **self._matmul_b_kwargs(layer_idx, "o")) or 0)

            # Qwen3: no post-attention norm; add residual directly to o_proj output.
            # PBI runtime loop (one row per iter, gpr_seq_len trips) so seq_len > URAM-A capacity is safe.
            self.eltwise_core_dram(
                M=seq_len, N=self.vector_length,
                dram_a=layer_input_addr,
                dram_b=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                dram_out=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                mode=UE_MODE.ELTWISE_ADD,
                gpr_M_reg=self.gpr_seq_len,
            )
            _checkpoint(f"L{layer_idx}_o_proj_residual")

            # Qwen3: post_attention_layernorm IS the pre-FFN norm
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                              OUTPUT_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off,
                              gpr_M_reg=self.gpr_seq_len) or 0)
            _checkpoint(f"L{layer_idx}_pre_ffn_norm")

            # MLP: gate_proj with SiLU, up_proj, gate x up element-wise, down_proj
            total_flops += (self.matmat_mul_core(M=seq_len, K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM,
                silu_enable=True, gpr_M_reg=self.gpr_seq_len,
                **self._matmul_b_kwargs(layer_idx, "gate")) or 0)
            total_flops += (self.matmat_mul_core(M=seq_len, K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM,
                gpr_M_reg=self.gpr_seq_len, **self._matmul_b_kwargs(layer_idx, "up")) or 0)

            # gate × up: PBI runtime loop, one row of mlp_elements per iter (gpr_seq_len trips).
            self.eltwise_core_dram(
                M=seq_len, N=self.mlp_elements,
                dram_a=self.LAYER0_MLP_GATE_DRAM,
                dram_b=self.LAYER0_MLP_UP_DRAM,
                dram_out=self.LAYER0_MLP_MULT_DRAM,
                mode=UE_MODE.ELTWISE_MUL,
                gpr_M_reg=self.gpr_seq_len,
            )
            _checkpoint(f"L{layer_idx}_mlp_gateup_mul")

            # down_proj: K=3072 ≤ SCALE_BRAM_ELEMENTS=8192, single call
            total_flops += (self.matmat_mul_core(M=seq_len, K=self.mlp_elements, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                gpr_M_reg=self.gpr_seq_len, **self._matmul_b_kwargs(layer_idx, "down")) or 0)

            # Qwen3: no post-FFN norm; add residual directly to down_proj output
            # Post-MLP residual: layer_output = POST_ATTN_RESIDUAL + MLP_DOWN. PBI runtime loop.
            self.eltwise_core_dram(
                M=seq_len, N=self.vector_length,
                dram_a=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                dram_b=self.LAYER0_MLP_DOWN_DRAM,
                dram_out=self.LAYER0_OUTPUT_DRAM,
                mode=UE_MODE.ELTWISE_ADD,
                gpr_M_reg=self.gpr_seq_len,
            )
            _checkpoint(f"L{layer_idx}_mlp_down_residual")
        # HALT ends the prefill program (attention is inline, no trailing subroutine).
        self.generate_instruction_halt()
        return {"flops": total_flops, "checkpoints": checkpoints}

    def run_prefill(self, prefill_program_addr: int, preamble_addr: int,
                    prefill_seq, gflops: int = None) -> dict:
        """Run prefill via dynamic-PBI runtime preamble.

        Emits a tiny preamble program at ``preamble_addr`` that primes the three
        runtime GPRs (gpr_seq_len, gpr_q_seq_len, gpr_aligned_seq_len) and then
        unconditional-jumps into the cached prefill program. Single cached bin
        handles any actual_seq_len ≤ PREFILL_MAX_SEQ_LEN — no padding needed.

        Args:
            prefill_program_addr: address of the cached prefill program in DRAM.
            preamble_addr: pre-reserved DRAM slot for the runtime preamble.
                Caller (compile_instructions or run_from_bin's loader) reserved
                this via ``allocate_program_dram(SMALL_SIZE)`` once at startup.
            prefill_seq: full tokenized prompt; last token is decoder seed.
            gflops: FLOPS estimate (from meta).
        """
        if prefill_seq is None:
            raise ValueError("run_prefill: prefill_seq is required (caller must tokenize via apply_chat_template).")
        if len(prefill_seq) <= 1:
            raise ValueError("Prefill sequence must have at least 2 tokens.")

        # Prefill processes all but the last token (last token seeds the decoder).
        prefill_seq = prefill_seq[:-1]
        actual_seq_len = len(prefill_seq)
        if actual_seq_len > self.PREFILL_MAX_SEQ_LEN:
            raise ValueError(
                f"Prompt too long: actual_seq_len={actual_seq_len} > PREFILL_MAX_SEQ_LEN={self.PREFILL_MAX_SEQ_LEN}. "
                f"Rebuild the bin with a larger prefill_max_seq_len in config."
            )
        self.seq_len = actual_seq_len

        q_seq_len = actual_seq_len * self.group_size
        aligned_seq_len = ((q_seq_len + 63) // 64) * 64
        qpkv = self.group_size

        # DMA inputs: embedding (actual_seq_len rows) and bias mask.
        embedding_tensor = self.get_embedding_for_tokens(prefill_seq)
        self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
        bias_one_group = torch.full((aligned_seq_len, aligned_seq_len), float("-inf"), dtype=torch.bfloat16)
        # FLASH_K/V repeat every token once per Q head. Expand causality at the
        # token level so all heads for token t can attend every duplicate of
        # tokens <= t (a scalar-row tril would hide part of the current token).
        token_rows = torch.ones(actual_seq_len, actual_seq_len, dtype=torch.bool)
        token_mask = (torch.triu(token_rows, diagonal=0) if self.causal_mask_upper
                      else torch.tril(token_rows, diagonal=0))
        valid_mask = token_mask.repeat_interleave(qpkv, dim=0).repeat_interleave(qpkv, dim=1)
        bias_one_group[:q_seq_len, :q_seq_len].masked_fill_(valid_mask, 0.0)
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias_one_group)

        # Emit runtime preamble: ADD_SETs for the 3 GPRs + JUMP_ABS into prefill.
        # Same slot is reused across calls (overwritten each time).
        self.clear_inst_id()
        self.start_capture()
        self.generate_instruction_add_set(self.gpr_seq_len,         actual_seq_len)
        self.generate_instruction_add_set(self.gpr_q_seq_len,       q_seq_len)
        self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned_seq_len)
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(prefill_program_addr))
        self.stop_capture()
        self.write_captured_instructions_to_dram(preamble_addr)
        self.clear_capture_buffer()

        # Execute from the preamble — it jumps into the cached prefill, which halts.
        # Device latency counter of the prefill program, kept for the TEST_RESULT line.
        self._report_prefill_hw_us, _ = self.program_execute(preamble_addr, timeout=120.0, flops=gflops)

    def _emit_decoder_program(self, layer_size: int, profile: bool = False) -> dict:
        """Emit ONE decode-position-agnostic decoder program.

        Caller wraps this in start_capture()/stop_capture(). The emitted program
        ends with a halt so it can be jumped to via a runtime preamble that
        primes TMP_REG with the selected BF16 embedding-row address and primes
        gpr_aligned_seq_len with the 64-aligned KV context length. gpr_seq_len
        is primed once by the prefill preamble and auto-incremented at the end
        of every decoder execution via ADD_INC.

        Address math: K/V cache write addresses are computed at runtime as
        ``base + gpr_seq_len * (ahd*bpe)`` via reg_mul_imm + add_imm into TMP_REG,
        then passed as ``general_reg_src=TMP_REG`` to the scatter store.

        Decoder attention is an inline ``unified_attention_core`` call per KV head:
        batch = qpkv (the Q heads sharing this KV head), K/V read straight from the
        per-head KV cache, and gpr_aligned_seq_len bounds the active KV length so no
        stale-cache positions enter the softmax.

        All bulk ops (matmul, rms_norm) use ``gpr_M_reg`` GPRs (gpr_one for M=1).
        """
        ahd  = self.actual_head_dim   # 128
        nkvh = self.num_kv_heads      # 8
        qpkv = self.group_size        # 2
        bpe  = self.bytes_per_element
        hd   = self.head_dim          # 1024
        rope_row_bytes = ahd * 2 * bpe   # 512 B per token

        decoder_aligned_seq_len = self.DECODER_ALIGNED_SEQ_LEN
        ROPE_WEIGHT_ADDR = self.DRAM_ADDR_ROPE_LOCAL

        # The selected token-dispatch entry supplies the row's device word
        # address in TMP_REG. Copy that exact BF16 row from the resident table
        # into the recurrent decoder input before TMP_REG becomes scratch.
        self.accelerator_memcpy(
            dram_src_addr=0,
            dram_dst_addr=self.LAYER0_INPUT_DRAM,
            size_in_bytes=self.EMBEDDING_ROW_BYTES,
            gr_src_addr=self.TMP_REG,
        )

        # Three locals survive across the layer loop:
        #   gpr_one          (5) — gpr_M_reg for M=1 matmul/norm ops
        #   gpr_rope_cos_abs (6) — absolute cos-base addr for this step's rope; reused
        #                         across all rope_hf_core calls in all layers
        #   gpr_cache_row_off(7) — gpr_seq_len * one-head cache-row bytes; reused
        #                          by every K/V cache append in every layer
        # unified_attention_core allocates its scratch GPRs above these (from counter 8)
        # and releases them before returning.
        self._isa_reg_counter = 5
        gpr_one          = self.alloc_isa_reg()
        gpr_rope_cos_abs = self.alloc_isa_reg()
        gpr_cache_row_off = self.alloc_isa_reg()
        self.generate_instruction_add_set(gpr_one, 1)
        # gpr_rope_cos_abs = ROPE_LOCAL_BASE + gpr_seq_len * rope_row_bytes (word address)
        self.generate_instruction_reg_mul_imm(
            gpr_rope_cos_abs, self.gpr_seq_len, ue_35bit_addr_shifter(rope_row_bytes))
        self.generate_instruction_add_imm(
            gpr_rope_cos_abs, ue_35bit_addr_shifter(ROPE_WEIGHT_ADDR), gpr_rope_cos_abs)
        self.generate_instruction_reg_mul_imm(
            gpr_cache_row_off, self.gpr_seq_len, ue_35bit_addr_shifter(ahd * bpe))

        total_flops = 0
        checkpoints = []
        checkpoint_flops = 0

        def _checkpoint(name: str) -> None:
            nonlocal checkpoint_flops
            if not profile:
                return
            self.generate_instruction_halt()
            self.pad_capture_to_64b_boundary()
            resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
            checkpoints.append([name, f"0x{resume:X}",
                                int(total_flops - checkpoint_flops)])
            checkpoint_flops = total_flops
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        for layer_idx in range(layer_size):
            layer_off = layer_idx * LAYER_WEIGHT_SIZE
            layer_input_addr = (self.LAYER0_INPUT_DRAM if layer_idx == 0
                                else self.LAYER0_OUTPUT_DRAM)

            # Pre-norm — M=1 via gpr_one
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=layer_input_addr,
                          OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                          gpr_M_reg=gpr_one) or 0)
            _checkpoint(f"L{layer_idx}_pre_norm")

            # Q, K, V projections — fused IF4 by default; optional L27 BF16 fallback.
            total_flops += self._decode_matmul(layer_idx, "q",
                M=1, K=self.vector_length, N=hd * qpkv,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_Q_DRAM,
                gpr_M_reg=gpr_one)
            total_flops += self._decode_matmul(layer_idx, "k",
                M=1, K=self.vector_length, N=hd,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_K_DRAM,
                gpr_M_reg=gpr_one)
            total_flops += self._decode_matmul(layer_idx, "v",
                M=1, K=self.vector_length, N=hd,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_V_PROJ_TEMP,
                gpr_M_reg=gpr_one)
            _checkpoint(f"L{layer_idx}_qkv_proj")

            # QK RMSNorm: M is a compile-time constant (nkvh for K, nkvh*qpkv for Q).
            # Pass static M; no gpr_M_reg needed.
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=nkvh, N=ahd, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off) or 0)
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=nkvh * qpkv, N=ahd, A_DRAM_ADDR=self.LAYER0_Q_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_Q_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off) or 0)

            # Every head uses the same position's RoPE row. Load it once and keep
            # it resident while rotating all 8 K and 16 Q heads.
            total_flops += self._decode_rope_qk_shared(gpr_rope_cos_abs)

            # Scale all 16 contiguous Q heads once. Each attention group can then
            # read its two-head slice directly from Q_NORM, eliminating eight
            # FLASH_Q staging copies and eight small scale operations.
            q_all_elements = nkvh * qpkv * ahd
            self.accelerator_memory_to_sram(
                self.LAYER0_Q_NORM_DRAM, sram(0x30000), q_all_elements)
            self.broadcast_mul(
                scalar=1.0 / math.sqrt(ahd),
                sram_start_addr=sram(0x30000),
                sram_wb_addr=sram(0x30000),
                element_size=q_all_elements,
            )
            self.sram_to_accelerator_memory(
                sram(0x30000), self.LAYER0_Q_NORM_DRAM, q_all_elements)
            total_flops += q_all_elements
            _checkpoint(f"L{layer_idx}_qk_norm_rope_scale")

            # Per-KV-head: store new K/V to cache at decode position, then per-Q-head attention.
            # K cache write addr = k_cache_base + gpr_seq_len * (ahd*bpe); same for V.
            for kv_h in range(nkvh):
                k_cache_base = (self.LAYER0_K_ROPE_DRAM
                                + layer_idx * nkvh * self.MAX_CONTEXT_SIZE * ahd * bpe
                                + kv_h * self.MAX_CONTEXT_SIZE * ahd * bpe)
                v_cache_base = (self.LAYER0_V_DRAM
                                + layer_idx * nkvh * self.MAX_CONTEXT_SIZE * ahd * bpe
                                + kv_h * self.MAX_CONTEXT_SIZE * ahd * bpe)

                # K cache write
                self.accelerator_memory_to_sram(self.LAYER0_K_NORM_DRAM + kv_h * ahd * bpe, sram(0x10000), ahd)
                self.generate_instruction_add_imm(
                    gpr_cache_row_off, ue_35bit_addr_shifter(k_cache_base), self.TMP_REG)
                self.sram_to_accelerator_memory(
                    sram_address=sram(0x10000), accelerator_dram_address=0,
                    element_size=ahd, general_reg_src=self.TMP_REG)

                # V cache write
                self.accelerator_memory_to_sram(self.LAYER0_V_PROJ_TEMP + kv_h * ahd * bpe, sram(0x20000), ahd)
                self.generate_instruction_add_imm(
                    gpr_cache_row_off, ue_35bit_addr_shifter(v_cache_base), self.TMP_REG)
                self.sram_to_accelerator_memory(
                    sram_address=sram(0x20000), accelerator_dram_address=0,
                    element_size=ahd, general_reg_src=self.TMP_REG)

                # The two Q heads for this KV head are contiguous and already
                # pre-scaled above, so attention reads them in place.
                q_src = self.LAYER0_Q_NORM_DRAM + kv_h * qpkv * ahd * bpe

                total_flops += (self.unified_attention_core(softmax_epsilon=self.softmax_epsilon,
                    batch=qpkv,
                    aligned_seq_len=decoder_aligned_seq_len,
                    head_dim=ahd,
                    Q_DRAM_ADDR=q_src,
                    K_DRAM_ADDR=k_cache_base,
                    V_DRAM_ADDR=v_cache_base,
                    BIAS_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM,
                    OUTPUT_DRAM_ADDR=(self.LAYER0_FLASH_OUTPUT_DRAM
                                      + kv_h * qpkv * ahd * bpe),
                    SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                    IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                    gpr_aligned_seq_len_reg=self.gpr_aligned_seq_len,
                    q_pre_scaled=True,
                ) or 0)
            _checkpoint(f"L{layer_idx}_kv_attention")

            # o_proj
            total_flops += self._decode_matmul(layer_idx, "o",
                M=1, K=hd * qpkv, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                gpr_M_reg=gpr_one)

            # Qwen3: no post-attention norm; residual direct on o_proj output
            self.accelerator_memory_to_sram(accelerator_dram_address=layer_input_addr, sram_address=sram(0x10000), element_size=self.vector_length)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, sram_address=sram(0x90000), element_size=self.vector_length)
            self.eltwise_add_core(vector_A_sram_start_addr=sram(0x10000), vector_B_sram_start_addr=sram(0x90000), vector_C_sram_wb_addr=sram(0x10000), element_size=self.vector_length)
            self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, element_size=self.vector_length)
            _checkpoint(f"L{layer_idx}_o_proj_residual")

            # Qwen3: post_attention_layernorm IS the pre-FFN norm
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off,
                          gpr_M_reg=gpr_one) or 0)
            _checkpoint(f"L{layer_idx}_pre_ffn_norm")

            # MLP: SwiGLU
            total_flops += self._decode_matmul(layer_idx, "gate",
                M=1, K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM,
                silu_enable=True, gpr_M_reg=gpr_one)
            total_flops += self._decode_matmul(layer_idx, "up",
                M=1, K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM,
                gpr_M_reg=gpr_one)

            # gate x up (M=1: mlp_elements fits in SRAM in one shot)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_GATE_DRAM, sram_address=sram(0x10000), element_size=self.mlp_elements)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_UP_DRAM, sram_address=sram(0x90000), element_size=self.mlp_elements)
            self.eltwise_mul_core(vector_A_sram_start_addr=sram(0x10000), vector_B_sram_start_addr=sram(0x90000), vector_C_sram_wb_addr=sram(0x10000), element_size=self.mlp_elements)
            self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_MLP_MULT_DRAM, element_size=self.mlp_elements)
            _checkpoint(f"L{layer_idx}_mlp_gateup_mul")

            # down_proj: K=3072 ≤ SCALE_BRAM_ELEMENTS=8192, single call
            total_flops += self._decode_matmul(layer_idx, "down",
                M=1, K=self.mlp_elements, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                gpr_M_reg=gpr_one)

            # Qwen3: no post-FFN norm; residual direct on down_proj output
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, sram_address=sram(0x10000), element_size=self.vector_length)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_DOWN_DRAM, sram_address=sram(0x90000), element_size=self.vector_length)
            self.eltwise_add_core(vector_A_sram_start_addr=sram(0x10000), vector_B_sram_start_addr=sram(0x90000), vector_C_sram_wb_addr=sram(0x10000), element_size=self.vector_length)
            self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_OUTPUT_DRAM, element_size=self.vector_length)
            _checkpoint(f"L{layer_idx}_mlp_down_residual")

        if layer_size == self.LAYER_SIZE:
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_OUTPUT_DRAM,
                OUTPUT_DRAM_ADDR=self.OUTPUT_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_OUTPUT_NORM_GAMMA,
                gpr_M_reg=gpr_one) or 0)
            # LM head with the on-FPGA repetition-penalty bias folded in: the matmul adds
            # PENALTY_BIAS_DRAM (its per-vocab C term, bias_mode="broadcast_N") before the
            # on-chip argmax, so the HW argmax register holds the PENALIZED token id directly.
            # write_back_disable=True: greedy/argmax needs no 304 KB LOGITS_DRAM writeback
            # (no host logit readback at all). The bias buffer is zero pre-gate / in
            # --pure-greedy, so the same bin serves plain greedy and penalty.
            lm_head = (self.controller_decoder.projection if self.controller_decoder is not None
                       else self.quantized_matmat_core)
            lm_head(M=1, K=self.vector_length, N=self.EMBEDDING_ELEMENTS,
                A_DRAM_ADDR=self.OUTPUT_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_QUANT, OUTPUT_DRAM_ADDR=self.LOGITS_DRAM,
                data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_SCALE,
                C_DRAM_ADDR=self.PENALTY_BIAS_DRAM, bias_mode="broadcast_N",
                write_back_disable=True)
            total_flops += 2 * self.vector_length * self.EMBEDDING_ELEMENTS

        # Advance gpr_seq_len for next decode step (matches gemma3 convention).
        # Host preamble primes only gpr_aligned_seq_len between steps; gpr_seq_len carries
        # across via this in-bin increment.
        self.generate_instruction_add_inc(self.gpr_seq_len)

        # End-of-program halt so the runtime preamble's JUMP_ABS returns control after
        # execute (attention is inline, no trailing subroutine).
        self.generate_instruction_halt()
        return {"flops": total_flops, "checkpoints": checkpoints}

    def compile_instructions(self, layer_size: int | None = None,
                             profile: bool = False, run_from_bin: bool = False) -> dict:
        """Compile a UNIFIED single-bin instruction image: ONE prefill program
        + ONE decoder program in one capture session. Writes
        ``programs.bin`` + matching ``programs.json`` meta to disk.

        Both programs are **seq_len-agnostic**: matmul/norm/rope row counts come
        from gpr_seq_len / gpr_q_seq_len GPRs, and unified_attention_core reads its
        live KV length from gpr_aligned_seq_len — all primed by the runtime preamble in
        run_prefill / run_decoder per call. The cached bin therefore works across any
        prompt length ≤ PREFILL_MAX_SEQ_LEN and any decode position < MAX_CONTEXT_SIZE.

        Always recompiles unless ``run_from_bin``: then a matching bin + meta is
        returned without recompile, and a missing/mismatched one is an error.

        Returns the meta dict:
          {
            "prefill_template_seq_len":  int,   # static template used at compile time
            "prefill_program_start_addr": "0x...",
            "prefill_program_size":      int,   # bytes
            "prefill_template_flops":    int,
            "decoder_program_start_addr": "0x...",
            "decoder_program_size":      int,
            "decoder_total_flops":       int,
          }
        """
        if layer_size is None:
            layer_size = self.LAYER_SIZE

        bin_path, meta_path = self.instruction_paths(profile=profile)

        # The decode LM head is uniform now: write_back_disable=True + the penalty C bias
        # (PENALTY_BIAS_DRAM). Penalty vs --pure-greedy differ only in the runtime bias
        # buffer contents, NOT in the instructions, so one bin serves both. The cache is
        # keyed on this signature so a stale bin from the older sampling/greedy builds is
        # detected and recompiled.
        last_layer_sig = "bf16_l27" if self.use_bf16_last_layer else "if4_l27"
        lm_head_sig = f"fused_lm_shared_rope_qscale_bf16_embed_dispatch_v3:{last_layer_sig}"
        if self.multi_core > 1:
            lm_head_sig += f":mc:{self._multicore_signature()}"
        model_layout_sig = _model_layout_signature(self._cfg)
        compiler_fingerprint = _instruction_compiler_fingerprint(self.script_dir, lm_head_sig)

        # Cache short-circuit: reuse the on-disk bin only if it exists AND was compiled
        # with the same LM-head signature. Identity-matrix DMAs happen in weight_init at
        # fixed addresses every invocation, so loading the bin off disk is otherwise
        # sufficient. A bin from an older build (missing/different key) is recompiled.
        bin_cached = os.path.exists(bin_path) and os.path.exists(meta_path)
        # Worker images are emitted and uploaded together with the primary. A
        # cached primary alone cannot reconstruct them, so multi-core recompiles.
        if run_from_bin and self.controller_decoder is not None:
            sys.exit("ERROR: --run-from-bin is not supported with --multi-core > 1 "
                     "(worker images are compiled with the primary).")
        if run_from_bin and bin_cached:
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
            except (OSError, ValueError, json.JSONDecodeError):
                meta = {}
            if (meta.get("lm_head_sig") == lm_head_sig
                    and meta.get("model_layout_sig") == model_layout_sig
                    and meta.get("compiler_fingerprint") == compiler_fingerprint
                    and meta.get("layer_size") == layer_size
                    and meta.get("instruction_base_addr") == f"0x{self._program_base:X}"
                    and meta.get("instruction_total_size") == os.path.getsize(bin_path)
                    and meta.get("prefill_program_start_addr")
                        == f"0x{self._program_base:X}"
                    and _parse_offset(meta.get("decoder_program_start_addr", -1))
                        == self._program_base + int(meta.get("prefill_program_size", -1))
                    and (int(meta.get("prefill_program_size", -1))
                         + int(meta.get("decoder_program_size", -1)))
                        == os.path.getsize(bin_path)
                    and meta.get("device_embedding_base")
                        == f"0x{self.DRAM_ADDR_TOKEN_EMBEDDING:X}"
                    and meta.get("device_embedding_size")
                        == self.DEVICE_EMBEDDING_TABLE_SIZE
                    and meta.get("runtime_preamble_size") == _RUNTIME_PREAMBLE_BYTES
                    and meta.get("embedding_dispatch_stride")
                        == self.EMBEDDING_DISPATCH_STRIDE_BYTES
                    and meta.get("embedding_dispatch_size")
                        == self.EMBEDDING_DISPATCH_TABLE_SIZE
                    and (not profile or (
                        meta.get("prefill_profile_checkpoints")
                        and meta.get("decoder_profile_checkpoints")))):
                _validate_program_embedding_separation(
                    os.path.getsize(bin_path), self.DRAM_ADDR_TOKEN_EMBEDDING,
                    self.EMBEDDING_DISPATCH_TABLE_SIZE, self._program_base)
                print(f"compile_instructions: cache hit, skipping compile ({bin_path}).")
                return meta
        if run_from_bin:
            sys.exit(f"ERROR: --run-from-bin: {bin_path} (+ .json) is missing or its signature does "
                     "not match the current model layout; run without --run-from-bin to compile it.")

        os.makedirs(os.path.dirname(bin_path), exist_ok=True)
        # Template seq_len: drives static M= args (overridden at runtime by gpr_M_reg),
        # FLOPs estimate, and unrolled scatter-loop iteration count. Set to
        # PREFILL_MAX_SEQ_LEN so the bin can handle any actual_seq_len up to that.
        prefill_template_seq_len = self.PREFILL_MAX_SEQ_LEN

        global _SILENT_MODE
        _SILENT_MODE = True
        self.clear_inst_id()
        self.start_capture()

        # Track start address (= current program-DRAM allocator tail before any DMA).
        instruction_base_addr = self.get_program_dram_addr()

        _original_print(f"  Compiling prefill (template seq_len={prefill_template_seq_len}, {layer_size} layers)...")
        prefill_count_at_start = self.capture_count
        prefill_result = self._emit_prefill_program(
            seq_len=prefill_template_seq_len, layer_size=layer_size, profile=profile)
        prefill_flops = prefill_result["flops"]
        prefill_program_size = (self.capture_count - prefill_count_at_start) * 32

        _original_print(f"  Compiling decoder ({layer_size} layers)...")
        decoder_count_at_start = self.capture_count
        try:
            if self.controller_decoder is not None:
                self.controller_decoder.begin()
            decoder_result = self._emit_decoder_program(
                layer_size=layer_size, profile=profile)
            decoder_flops = decoder_result["flops"]
            if self.controller_decoder is not None:
                self.controller_decoder.finalize()
        except Exception:
            if self.shard_group is not None:
                self.shard_group.abort_program()
            self.stop_capture()
            _SILENT_MODE = False
            raise
        decoder_program_size = (self.capture_count - decoder_count_at_start) * 32

        self.stop_capture()
        _SILENT_MODE = False

        # Sanity check vs MAX_DECODER_INSTRUCTIONS cap.
        from user_dma_core import MAX_DECODER_INSTRUCTIONS
        if self.capture_count >= MAX_DECODER_INSTRUCTIONS:
            raise RuntimeError(
                f"Capture hit MAX_DECODER_INSTRUCTIONS cap "
                f"({MAX_DECODER_INSTRUCTIONS} instructions = "
                f"{MAX_DECODER_INSTRUCTIONS * 32 / 2**20:.0f} MiB). "
                f"Captured {self.capture_count} instructions = "
                f"{self.capture_count * 32 / 2**20:.0f} MiB. "
                f"Shrink PREFILL_MAX_SEQ_LEN or move more ops to PBI loop_start."
            )

        all_bytes = bytearray()
        for inst in self.capture_buffer:
            all_bytes.extend(inst.get_bytes())

        if instruction_base_addr != self._program_base:
            raise ValueError(
                f"Instruction image starts at 0x{instruction_base_addr:X}; expected "
                f"0x{self._program_base:X} for the selected embedding layout."
            )
        _validate_program_embedding_separation(
            len(all_bytes), self.DRAM_ADDR_TOKEN_EMBEDDING,
            self.EMBEDDING_DISPATCH_TABLE_SIZE, self._program_base)

        prefill_program_start_addr = instruction_base_addr
        decoder_program_start_addr = instruction_base_addr + prefill_program_size

        meta = {
            "instruction_base_addr":        f"0x{instruction_base_addr:X}",
            "instruction_total_size":       len(all_bytes),
            "prefill_template_seq_len":     prefill_template_seq_len,
            "prefill_program_start_addr":   f"0x{prefill_program_start_addr:X}",
            "prefill_program_size":         prefill_program_size,
            "prefill_template_flops":       prefill_flops,
            "decoder_program_start_addr":   f"0x{decoder_program_start_addr:X}",
            "decoder_program_size":         decoder_program_size,
            "decoder_total_flops":          decoder_flops,
            "lm_head_sig":                  lm_head_sig,
            "multi_core":                   self.multi_core,
            "layer_size":                   layer_size,
            "multicore_layout_sig":         self._multicore_signature(),
            "model_base":                   self._model_base,
            "model_layout_sig":             model_layout_sig,
            "compiler_fingerprint":          compiler_fingerprint,
            "device_embedding_base":         f"0x{self.DRAM_ADDR_TOKEN_EMBEDDING:X}",
            "device_embedding_size":         self.DEVICE_EMBEDDING_TABLE_SIZE,
            "runtime_preamble_size":         _RUNTIME_PREAMBLE_BYTES,
            "embedding_dispatch_stride":     self.EMBEDDING_DISPATCH_STRIDE_BYTES,
            "embedding_dispatch_size":       self.EMBEDDING_DISPATCH_TABLE_SIZE,
        }
        if profile:
            meta["prefill_profile_checkpoints"] = prefill_result["checkpoints"]
            meta["decoder_profile_checkpoints"] = decoder_result["checkpoints"]
        with open(bin_path, "wb") as f:
            f.write(all_bytes)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Instruction bin written: {bin_path} ({len(all_bytes)} bytes; "
              f"prefill {prefill_program_size} B + decoder {decoder_program_size} B)")
        self.clear_capture_buffer()
        return meta

    def run_decoder(self, decoder_program_addr: int, preamble_addr: int,
                    token_id: int, gflops_per_token: int | None = None) -> dict:
        """Run decode loop via dynamic-PBI runtime preamble.

        The host starts the 64-byte dispatch entry selected by ``token_id``. That
        entry primes ``TMP_REG`` with the exact BF16 embedding-row word address
        and jumps through the bucket-cached preamble at ``preamble_addr``. The
        preamble primes gpr_aligned_seq_len and jumps into the cached decoder.
        gpr_seq_len carries across steps via the in-bin ADD_INC.

        Args:
            decoder_program_addr: address of the cached decoder program in DRAM.
            preamble_addr: pre-reserved DRAM slot for runtime preamble (same
                slot reused as run_prefill).
            token_id: seed token (last token of the prompt).
            gflops_per_token: single FLOPS estimate for the decoder program.
        """
        if token_id is None:
            print("No last token available for decode.")
            return {}

        # Qwen3 stop tokens: <|im_end|>=151645, <|endoftext|>=151643
        _qwen3_stop_tokens = {151643, 151645, self._end_of_turn_token_id}

        global _SILENT_MODE
        max_seq_len = self.MAX_CONTEXT_SIZE
        max_new_tokens = int(getattr(self, "max_new_tokens", 0))
        decoded_new_tokens = 0

        # On-FPGA repetition-penalty state. _generated_tokens is seeded with the prompt by
        # main() (or run_from_bin); decoded ids are appended below. The penalty is folded
        # into the LM-head matmul bias, so token selection is always the HW argmax — no host
        # logit readback. Position-gated: pure greedy for the first `greedy_until` decoded
        # tokens, then the per-vocab bias turns on. --pure-greedy leaves the bias all-zero.
        if not hasattr(self, "_generated_tokens"):
            self._generated_tokens = []
        _fpga_penalty = bool(getattr(self, "fpga_penalty", True))
        _greedy_until = int(getattr(self, "greedy_until", 512))
        _prompt_len = len(self._generated_tokens)
        self.dma_to_accelerator_memory(self.PENALTY_BIAS_DRAM,
                                       torch.zeros(1, self.EMBEDDING_ELEMENTS, dtype=torch.bfloat16))

        # Live decode status bar (llama3.2-style): pin the bottom terminal row as a status
        # line via an ANSI scroll region; tokens stream above it and the counter refreshes in
        # place. Only on a real TTY (skipped when piped/redirected, so logs stay clean).
        import shutil
        _dec_timer = time.perf_counter()
        _seq_len_start = self.seq_len
        _use_status = sys.stdout.isatty()
        def _status_setup():
            rows = shutil.get_terminal_size().lines
            sys.stdout.write(f"\033[1;{rows - 1}r")    # scroll region = rows 1..rows-1
            sys.stdout.write(f"\033[{rows - 1};1H")    # park cursor at bottom of region
            sys.stdout.flush()
        def _status_update():
            rows = shutil.get_terminal_size().lines
            n = self.seq_len - _seq_len_start
            elapsed = time.perf_counter() - _dec_timer
            rate = n / elapsed if elapsed > 0 else 0.0
            sys.stdout.write("\0337")                  # save cursor
            sys.stdout.write(f"\033[{rows};1H\033[2K") # bottom row, clear it
            sys.stdout.write(f" decoding… {n} tokens  (pos {self.seq_len}/{self.MAX_CONTEXT_SIZE})  "
                             f"{elapsed:.1f}s  {rate:.1f} tok/s")
            sys.stdout.write("\0338")                  # restore cursor
            sys.stdout.flush()
        def _status_teardown():
            rows = shutil.get_terminal_size().lines
            sys.stdout.write("\033[r")                 # reset scroll region
            sys.stdout.write(f"\033[{rows};1H\033[2K") # clear the status row
            sys.stdout.flush()
        if _use_status:
            _status_setup()

        preamble_aligned_ctx = None
        decoder_hw_latency_us = 0.0
        # Per-step device latency + streamed text, kept for the TEST_RESULT line.
        self._report_decode_lats_us = []
        self._report_decoded_chars = []
        while self.seq_len < max_seq_len:
            _SILENT_MODE = True
            # self.seq_len at entry is the count of K/V already in cache; the
            # current decode token will be written at that index.
            decode_pos = self.seq_len               # K/V cache write index for this token
            new_ctx_len = decode_pos + 1            # KV positions [0..decode_pos] inclusive
            aligned_ctx = ((new_ctx_len + 63) // 64) * 64

            # unified_attention_core uses full-matrix bias, one row per Q head in
            # the KV group. Mask positions past the live context so stale cache rows
            # never enter softmax.
            bias_host = torch.full((1, aligned_ctx), float("-inf"), dtype=torch.bfloat16)
            bias_host[0, :new_ctx_len] = 0.0
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias_host.repeat(self.group_size, 1))

            # The two-instruction preamble depends only on the 64-token attention
            # bucket. The token-specific BF16 row address comes from the prebuilt
            # dispatch entry, so this H2C write remains once per bucket.
            if aligned_ctx != preamble_aligned_ctx:
                self.clear_inst_id()
                self.start_capture()
                self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned_ctx)
                self.generate_instruction_jump_abs(ue_35bit_addr_shifter(decoder_program_addr))
                self.stop_capture()
                self.write_captured_instructions_to_dram(preamble_addr)
                self.clear_capture_buffer()
                preamble_aligned_ctx = aligned_ctx

            # Refresh the per-vocab penalty bias (this step's LM-head matmul C term) once
            # past the gate, BEFORE execute, so the HW argmax of (logits + bias) returns the
            # penalized token directly. One full-buffer DMA per step.
            if _fpga_penalty and (len(self._generated_tokens) - _prompt_len) >= _greedy_until:
                self._write_penalty_bias(self._generated_tokens)

            dispatch_entry_addr = self.get_embedding_dispatch_entry_addr(token_id)
            if self.controller_decoder is not None:
                self.controller_decoder.start()
            step_latency_us, _ = self.program_execute(
                dispatch_entry_addr, timeout=10.0, flops=gflops_per_token)
            if self.controller_decoder is not None:
                self.controller_decoder.wait()
            decoder_hw_latency_us += float(step_latency_us)
            self._report_decode_lats_us.append(float(step_latency_us))
            # Read the HW argmax register — the LM-head matmul already added the penalty bias
            # on chip, so this is the penalized (or pure-greedy) token. No host logit readback.
            token_id = (self.controller_decoder.global_argmax("lm_head", self.LOGITS_DRAM)
                        if self.controller_decoder is not None else self.get_arg_max_index())
            self._generated_tokens.append(token_id)
            token_char = self.tokenizer.decode([token_id])
            _SILENT_MODE = False
            self.seq_len += 1
            decoded_new_tokens += 1
            if token_id in _qwen3_stop_tokens:
                if _use_status:
                    _status_teardown()
                print(f"\nStop token {token_id} reached.")
                break
            self._report_decoded_chars.append(token_char)
            print(token_char, end="", flush=True)
            if max_new_tokens > 0 and decoded_new_tokens >= max_new_tokens:
                if _use_status:
                    _status_teardown()
                print(f"\nMaximum new-token limit ({max_new_tokens}) reached.")
                break
            if _use_status:
                _status_update()
        else:
            if _use_status:
                _status_teardown()
        self.last_decoder_hw_latency_us = decoder_hw_latency_us
        self.last_decoder_tokens = decoded_new_tokens
        return self.seq_len

    def _profile_execute(self, entry_addr: int, checkpoints: list,
                         tail_label: str | None = None,
                         tail_flops: int | None = None,
                         timeout: float = 120.0,
                         shard: bool = False) -> tuple[list, float]:
        """Single-step a checkpointed image and return raw per-layer samples.

        ``shard=True`` launches the worker engines once before the segmented
        HALT walk and joins them after (only the decode program is sharded;
        prefill runs single-engine). The workers rendezvous with the primary at
        each sharded matmul, so the primary's per-checkpoint HALT/resume between
        rendezvous points keeps the lockstep."""
        samples = []
        cpu_start = time.perf_counter()
        if shard and self.controller_decoder is not None:
            self.controller_decoder.start()
        self.start_execute_from_dram(entry_addr)
        for checkpoint in checkpoints:
            name, resume_hex = checkpoint[:2]
            flops = checkpoint[2] if len(checkpoint) > 2 else None
            self.wait_queue(timeout)
            step = name.split("_", 1)[1] if name.startswith("L") else name
            samples.append({"name": step,
                            "hw_ms": self.report_latency_in_us() / 1e3,
                            "issued_flops": flops,
                            "effective_flops": flops})
            self.start_execute_from_dram(int(resume_hex, 16))
        self.wait_queue(timeout)
        tail_ms = self.report_latency_in_us() / 1e3   # read before wait() clobbers the counter
        if shard and self.controller_decoder is not None:
            self.controller_decoder.wait(timeout)
        if tail_label is not None:
            samples.append({"name": tail_label,
                            "hw_ms": tail_ms,
                            "issued_flops": tail_flops,
                            "effective_flops": tail_flops})
        return samples, (time.perf_counter() - cpu_start) * 1e3

    def run_profile(self, meta: dict, preamble_addr: int,
                    prefill_seq: tuple[int, ...]) -> dict:
        """Profile prefill, first decode, and a forced maximum-context decode."""
        prefill_addr = _parse_offset(meta["prefill_program_start_addr"])
        decoder_addr = _parse_offset(meta["decoder_program_start_addr"])
        pf_checkpoints = meta.get("prefill_profile_checkpoints", [])
        dec_checkpoints = meta.get("decoder_profile_checkpoints", [])
        # Aggregate peak across all engines: sharded decode matmuls approach
        # 100% while single-engine steps cap near 1/multi_core.
        peak = user_dma_core.configured_hardware_info().frequency_mhz * 0.128 * self.multi_core
        actual = len(prefill_seq) - 1
        template = int(meta["prefill_template_seq_len"])
        q_len = actual * self.group_size
        aligned = ((q_len + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

        embedding = self.get_embedding_for_tokens(prefill_seq[:-1])
        self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding)
        bias = torch.full((aligned, aligned), float("-inf"), dtype=torch.bfloat16)
        token_rows = torch.ones(actual, actual, dtype=torch.bool)
        token_mask = (torch.triu(token_rows, diagonal=0) if self.causal_mask_upper
                      else torch.tril(token_rows, diagonal=0))
        valid = token_mask.repeat_interleave(self.group_size, 0).repeat_interleave(
            self.group_size, 1)
        bias[:q_len, :q_len].masked_fill_(valid, 0.0)
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias)
        self.clear_inst_id(); self.start_capture()
        self.generate_instruction_add_set(self.gpr_seq_len, actual)
        self.generate_instruction_add_set(self.gpr_q_seq_len, q_len)
        self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned)
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(prefill_addr))
        self.stop_capture(); self.write_captured_instructions_to_dram(preamble_addr)
        self.clear_capture_buffer()
        pf_samples, pf_cpu = self._profile_execute(preamble_addr, pf_checkpoints)
        tmpl_q = template * self.group_size
        tmpl_aligned = ((tmpl_q + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
        for sample in pf_samples:
            scale = actual / template
            if sample["name"] == "kv_attention":
                scale *= aligned / tmpl_aligned
            sample["issued_flops"] = int((sample["issued_flops"] or 0) * scale)
            sample["effective_flops"] = sample["issued_flops"]
            if sample["name"] == "kv_attention" and aligned:
                sample["effective_flops"] = int(sample["issued_flops"] * q_len / aligned)
        pf_rows = aggregate_checkpoints(pf_samples, peak_gflops=peak)
        annotate_execution(pf_rows, self.multi_core)

        tail_flops = max(int(meta["decoder_total_flops"])
                         - sum(int(cp[2]) for cp in dec_checkpoints if len(cp) > 2), 0)
        token_id = prefill_seq[-1]
        embed_word_addr = ue_35bit_addr_shifter(
            self.DRAM_ADDR_TOKEN_EMBEDDING + token_id * self.EMBEDDING_ROW_BYTES)

        def _decode_at(context_len: int):
            aligned_ctx = ((context_len + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
            decode_bias = torch.full(
                (self.group_size, aligned_ctx), float("-inf"), dtype=torch.bfloat16)
            decode_bias[:, :context_len] = 0.0
            self.dma_to_accelerator_memory(
                self.LAYER0_FLASH_BIAS_DRAM, decode_bias)
            self.clear_inst_id(); self.start_capture()
            self.generate_instruction_add_set(self.TMP_REG, embed_word_addr)
            self.generate_instruction_add_set(self.gpr_seq_len, context_len - 1)
            self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned_ctx)
            self.generate_instruction_jump_abs(ue_35bit_addr_shifter(decoder_addr))
            self.stop_capture(); self.write_captured_instructions_to_dram(preamble_addr)
            self.clear_capture_buffer()
            samples, cpu_ms = self._profile_execute(
                preamble_addr, dec_checkpoints, "output_norm_lm_head", tail_flops,
                shard=True)
            for sample in samples:
                if sample["name"] == "kv_attention":
                    sample["issued_flops"] = int(
                        (sample["issued_flops"] or 0) * aligned_ctx
                        / self.DECODER_ALIGNED_SEQ_LEN)
                    sample["effective_flops"] = int(
                        sample["issued_flops"] * context_len / aligned_ctx)
            rows = aggregate_checkpoints(samples, peak_gflops=peak)
            annotate_execution(
                rows, self.multi_core,
                sharded={"qkv_proj"},
                mixed={
                    "o_proj_residual": "o_proj sharded; residual primary",
                    "mlp_gateup_mul": "gate/up sharded; multiply primary",
                    "mlp_down_residual": "down_proj sharded; residual primary",
                    "output_norm_lm_head": "LM head sharded; norm primary",
                })
            return rows, cpu_ms, sum(row["hw_ms"] for row in rows)

        first_ctx = actual + 1
        first_rows, first_cpu, first_hw = _decode_at(first_ctx)
        large_ctx = self.MAX_CONTEXT_SIZE
        large_rows, large_cpu, large_hw = _decode_at(large_ctx)
        return {
            "peak_gflops": peak, "prefill_seq_len": actual,
            "prefill_rows": pf_rows, "prefill_cpu_ms": pf_cpu,
            "prefill_hw_ms": sum(row["hw_ms"] for row in pf_rows),
            "first_position": first_ctx - 1, "first_rows": first_rows,
            "first_cpu_ms": first_cpu, "first_hw_ms": first_hw,
            "large_position": large_ctx - 1, "large_rows": large_rows,
            "large_cpu_ms": large_cpu, "large_hw_ms": large_hw,
        }

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Qwen3-0.6B prefill + decode on accelerator.")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt: tokenizer encodes this to prefill_seq (overrides default)")
    parser.add_argument("--local-weights", action="store_true", help="Use qwen3_0.6b_bin/full_model_weights.bin instead of generated params.bin")
    parser.add_argument('--dev', type=str, default='xdma0',
                        help='DMA device name (e.g., xdma0, xdma1). Default: xdma0')
    parser.add_argument("--multi-core", type=int, default=1, metavar="N",
                        help="Shard decode projections and LM head across N memory controllers.")
    parser.add_argument('--device', type=str, default='kintex7',
                        help='FPGA board profile (kintex7, rk, puzhi, bittware, bittware_256, alveo, efinix).')
    # Decode is deterministic, on-FPGA only: token selection is always the HW argmax of
    # (logits + penalty bias). No host sampling (temperature/top-k/top-p/multinomial) — the
    # repetition penalty is folded into the LM-head matmul bias.
    parser.add_argument('--pure-greedy', action='store_true',
                        help='Disable the on-FPGA repetition penalty — plain greedy decode '
                             '(the penalty bias stays all-zero). Penalty is ENABLED by default.')
    parser.add_argument('--max-new-tokens', type=int, default=0,
                        help='Stop after N decoded tokens. Default 0 means decode until a stop token '
                             'or the context limit.')
    parser.add_argument('--bf16-last-layer', action='store_true',
                        help='Use the packaged BF16 projections for transformer layer 27. '
                             'The default fused IF4 path is faster; this flag keeps the '
                             'previous quality-first execution mode.')
    parser.add_argument('--profile', action='store_true',
                        help='Generate a checkpointed profile and Markdown report for prefill, '
                             'first-token decode, and maximum-context decode.')
    parser.add_argument('--run-from-bin', action='store_true',
                        help='Skip compiling and load the cached program image; error if it is missing '
                             'or does not match. Default: recompile every run. Single-engine only.')
    pen_group = parser.add_argument_group('on-FPGA repetition penalty (active unless --pure-greedy)')
    pen_group.add_argument('--greedy-until', type=int, default=512,
                        help='Pure greedy for the first N decoded tokens (math/reasoning lands '
                             'early), then the penalty turns on to break long-context loops. '
                             '0 = penalty from the start. Default 512.')
    pen_group.add_argument('--pen-alpha', type=float, default=1.0,
                        help='bias[t] = -alpha*count[t] (logit units). Default 1.0.')
    pen_group.add_argument('--pen-cap', type=float, default=20.0,
                        help='max |bias| per token (floor on -alpha*count). Default 20.')
    pen_group.add_argument('--rep-window', type=int, default=256,
                        help='count tokens over the last N (never penalizes punctuation/whitespace/'
                             'special tokens). Default 256.')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    cfg = _load_config(script_dir)
    paths_cfg = cfg["paths"]
    if args.local_weights:
        weights_bin_rel = paths_cfg["local_weights_bin"]
        weights_bin_full = os.path.join(script_dir, weights_bin_rel)
        if not os.path.exists(weights_bin_full):
            raise SystemExit(f"Local weight bin not found: {weights_bin_full}")
        actual_size = os.path.getsize(weights_bin_full)
        expected_size = _expected_weight_bin_size(cfg)
        if actual_size != expected_size:
            raise SystemExit(
                f"{weights_bin_rel} has {actual_size} bytes; "
                f"qwen3_0.6b_config.json requires {expected_size}."
            )
    else:
        weights_bin_rel = paths_cfg["weights_bin"]
        weights_bin_full = os.path.join(script_dir, weights_bin_rel)
        weights_meta_full = os.path.join(script_dir, paths_cfg["weights_meta"])
        weights_current = os.path.exists(weights_bin_full) and os.path.exists(weights_meta_full)
        if weights_current:
            try:
                with open(weights_meta_full) as f:
                    weights_meta = json.load(f)
                weights_current = (
                    os.path.getsize(weights_bin_full) == _expected_weight_bin_size(cfg)
                    and weights_meta.get("size") == os.path.getsize(weights_bin_full)
                    and weights_meta.get("model_layout_sig") == _model_layout_signature(cfg)
                    and weights_meta.get("weight_fingerprint")
                        == _weight_artifact_fingerprint(cfg, script_dir)
                )
            except (OSError, ValueError, json.JSONDecodeError):
                weights_current = False
        if not weights_current:
            if os.path.exists(weights_bin_full):
                print("Cached params artifact does not match the current layout; rebuilding.")
            weight_bin_generate(script_dir=script_dir, output_path=weights_bin_full)

    set_dma_device("efinix" if args.device == "efinix" else args.dev)
    global DMA_DEVICE_H2C, DMA_DEVICE_C2H, DMA_DEVICE_USER
    DMA_DEVICE_H2C = user_dma_core.DMA_DEVICE_H2C
    DMA_DEVICE_C2H = user_dma_core.DMA_DEVICE_C2H
    DMA_DEVICE_USER = user_dma_core.DMA_DEVICE_USER
    user_dma_core.configure_clock_from_hardware()

    # Clear every participating queue before loading model or private weights.
    from multi_engine_decode import reset_engine_queues
    reset_engine_queues(args.multi_core)

    ue = Qwen3_0_6b_UnifiedEngine(
        script_dir=script_dir,
        weights_bin=weights_bin_rel,
        use_bf16_last_layer=args.bf16_last_layer,
        multi_core=args.multi_core,
    )
    # Always tokenize via apply_chat_template — no hardcoded ids in the config.
    user_prompt = args.prompt if args.prompt is not None else cfg.get("default_prompt", "What is 3 + 5?")
    system_prompt = cfg.get("default_system_prompt", "You are a helpful assistant.")
    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": user_prompt},
    ]
    prompt_with_template = ue.tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    prefill_seq = tuple(ue.tokenizer.encode(prompt_with_template, add_special_tokens=False))
    print(f"User prompt ({len(prefill_seq)} tokens): {user_prompt!r}")
    print(f"Sequence ids: {prefill_seq}")

    # On-FPGA repetition-penalty config (deterministic; the sole decode path).
    ue.fpga_penalty = not bool(args.pure_greedy)
    ue.greedy_until = int(args.greedy_until)
    ue.pen_alpha = float(args.pen_alpha)
    ue.pen_cap = float(args.pen_cap)
    ue.rep_window = int(args.rep_window)
    ue.max_new_tokens = max(0, int(args.max_new_tokens))
    ue._generated_tokens = list(prefill_seq)   # seed the penalty window with the prompt
    if ue.fpga_penalty:
        print(f"On-FPGA penalty: alpha={ue.pen_alpha} cap={ue.pen_cap} "
              f"rep_window={ue.rep_window} greedy_until={ue.greedy_until}")
    else:
        print("Pure greedy (on-FPGA penalty disabled).")

    print("\n--- Compiling unified instruction bin (1 prefill + 1 decoder, dynamic PBI) ---")
    timer = time.perf_counter()
    inst_meta = ue.compile_instructions(profile=args.profile, run_from_bin=args.run_from_bin)
    print(f"  compile_instructions done in {time.perf_counter() - timer:.2f}s")

    inst_bin_path, _ = ue.instruction_paths(profile=args.profile)
    base_addr, program_size = ue.load_program_instructions_from_file(inst_bin_path)
    if base_addr != ue._program_base:
        raise RuntimeError(
            f"Program loaded at 0x{base_addr:X}; expected 0x{ue._program_base:X}."
        )
    _validate_program_embedding_separation(
        program_size, ue.DRAM_ADDR_TOKEN_EMBEDDING,
        ue.EMBEDDING_DISPATCH_TABLE_SIZE, ue._program_base)
    # Reserve a slot AFTER the loaded bin for the runtime preamble. Prefill preamble
    # is 4 instructions (3 ADD_SET + JUMP_ABS) = 128 B. The decode bucket preamble
    # is 2 instructions and is reached through a prebuilt 64-byte token dispatch.
    preamble_addr = ue.get_program_dram_addr()
    ue.allocate_program_dram(_RUNTIME_PREAMBLE_BYTES)
    ue.build_embedding_dispatch_table(preamble_addr)

    if args.profile:
        result = ue.run_profile(inst_meta, preamble_addr, prefill_seq)
        peak = result["peak_gflops"]

        def _total(rows, key):
            return sum(row.get(key) or 0 for row in rows)

        overall = [
            measurement(label="Prefill", tokens=result["prefill_seq_len"],
                        hw_ms=result["prefill_hw_ms"], cpu_ms=result["prefill_cpu_ms"],
                        issued_flops=_total(result["prefill_rows"], "issued_flops"),
                        effective_flops=_total(result["prefill_rows"], "effective_flops"),
                        peak_gflops=peak),
            measurement(label="Decode first token", tokens=1,
                        position=result["first_position"], hw_ms=result["first_hw_ms"],
                        cpu_ms=result["first_cpu_ms"],
                        issued_flops=_total(result["first_rows"], "issued_flops"),
                        effective_flops=_total(result["first_rows"], "effective_flops"),
                        peak_gflops=peak),
            measurement(label="Decode maximum context", tokens=1,
                        position=result["large_position"], hw_ms=result["large_hw_ms"],
                        cpu_ms=result["large_cpu_ms"],
                        issued_flops=_total(result["large_rows"], "issued_flops"),
                        effective_flops=_total(result["large_rows"], "effective_flops"),
                        peak_gflops=peak),
        ]
        hw = user_dma_core.configured_hardware_info()
        _mc_tag = f"_multi-core_{args.multi_core}" if args.multi_core != 1 else ""
        summary_path = os.path.join(
            SCRIPT_DIR, f"qwen3_0.6b_profile_{args.dev}{_mc_tag}.md")
        write_profile_markdown(
            summary_path, title="Qwen3-0.6B profile summary",
            hardware={
                "HW info": user_dma_core.hardware_info_summary(),
                "Board profile": args.device,
                "DMA device": args.dev,
                "Clock": f"{hw.frequency_mhz:.2f} MHz",
                "AXI width": f"{user_dma_core.UE_AXI_DATA_WIDTH_BITS} bit",
                "Engines": args.multi_core,
                "Peak throughput": f"{peak:.2f} GFLOPS",
                "Context capacity": ue.MAX_CONTEXT_SIZE,
            },
            overall=overall,
            breakdowns=[
                ("Prefill major-step breakdown", result["prefill_rows"]),
                ("Decode first-token breakdown", result["first_rows"]),
                ("Decode maximum-context breakdown", result["large_rows"]),
            ],
            notes=["The maximum-context pass is timing-only; cache values are not used for "
                   "numeric validation.",
                   "Effective attention FLOPs exclude 64-lane KV padding."],
        )
        print(f"Wrote profile summary: {summary_path}")
        return

    prefill_program_addr = _parse_offset(inst_meta["prefill_program_start_addr"])
    decoder_program_addr = _parse_offset(inst_meta["decoder_program_start_addr"])
    decoder_total_flops  = inst_meta["decoder_total_flops"]

    actual_seq_len = len(prefill_seq) - 1
    # FLOPs for the rows that really run (see _prefill_flops / _decode_flops).
    gflops_prefill = _prefill_flops(ue, inst_meta, actual_seq_len, pre_scaled=True)
    decoder_total_flops = _decode_flops(ue, inst_meta, actual_seq_len + 1, 1, pre_scaled=True)[0]
    print(f"\n--- Starting prefill (actual {actual_seq_len} tokens, dynamic seq_len) ---")
    print(f"Prompt tokens ({len(prefill_seq)}): {prefill_seq}")
    print(f"Prompt text: {ue.tokenizer.decode(prefill_seq, skip_special_tokens=False)!r}")
    timer = time.perf_counter()
    ue.run_prefill(prefill_program_addr, preamble_addr, prefill_seq=prefill_seq,
                   gflops=gflops_prefill)
    latency_prefill = time.perf_counter() - timer
    print(f"Prefill execute done in {latency_prefill:.2f} seconds, start decoding...\n")

    print("\n--- Starting decoder ---")
    timer = time.perf_counter()
    token_cnt_decoded = ue.run_decoder(decoder_program_addr, preamble_addr,
                                       token_id=prefill_seq[-1],
                                       gflops_per_token=decoder_total_flops)
    latency_decoder = time.perf_counter() - timer
    decoded_tokens = max(token_cnt_decoded - len(prefill_seq) + 1, 1)
    print(f"\nDecoder done in {latency_prefill + latency_decoder:.2f}s, "
          f"speed: {decoded_tokens / latency_decoder:.2f} tokens/s, total {token_cnt_decoded} tokens.")
    if ue.last_decoder_hw_latency_us > 0:
        print(f"Decoder hardware: {ue.last_decoder_hw_latency_us / 1000:.2f} ms total, "
              f"{ue.last_decoder_hw_latency_us / 1000 / decoded_tokens:.2f} ms/token, "
              f"{decoded_tokens * 1e6 / ue.last_decoder_hw_latency_us:.2f} tokens/s.")
    print("Qwen3-0.6B test ends.")

    # One-line structured result for model_auto_test.py. HW seconds are the device latency
    # counter read by program_execute(); FLOPs are the compile-time counts from the program
    # meta (the ones the "Report FLOPS" lines use): prefill rescaled to the real seq_len,
    # decode = per-token count x decode steps.
    _dec_lats_us = getattr(ue, "_report_decode_lats_us", [])
    _dec_hw_us = sum(_dec_lats_us)
    _pf_hw_us = getattr(ue, "_report_prefill_hw_us", None)
    # Weight DRAM: the params image, the BF16 embedding table in its fixed slot, plus every
    # engine's private decode shard copies (multi-core).
    try:
        _weight_regions = [
            (ue._params_dram_base, ue._next_params_dram_addr),
            (ue.DRAM_ADDR_TOKEN_EMBEDDING,
             ue.DRAM_ADDR_TOKEN_EMBEDDING + ue.DEVICE_EMBEDDING_TABLE_SIZE)]
        _arena = getattr(ue.shard_group, "arena", None)
        if _arena is not None:
            _weight_regions += [(_a["base"], _a["base"] + _a["size"])
                                for _a in _arena.weight_allocations()]
        _dram_weight_regions = [[int(_a), int(_b)] for _a, _b in (_weight_regions)]
    except Exception:
        _dram_weight_regions = None
    _original_print("TEST_RESULT: " + json.dumps({
        "decoded_text": "".join(getattr(ue, "_report_decoded_chars", [])),
        "generated_token_ids": [int(t) for t in ue._generated_tokens[len(prefill_seq):]],
        "system_prompt": system_prompt,
        "multi_core": args.multi_core,
        "prefill_speed_tok_s": round(actual_seq_len / latency_prefill, 2) if latency_prefill > 0 else None,
        "decode_speed_tok_s": round(decoded_tokens / latency_decoder, 2) if latency_decoder > 0 else None,
        "prefill_size_kb": round(inst_meta["prefill_program_size"] / 1024, 1) if "prefill_program_size" in inst_meta else None,
        "decoder_size_kb": round(inst_meta["decoder_program_size"] / 1024, 1) if "decoder_program_size" in inst_meta else None,
        "prefill_hw_ms": _pf_hw_us / 1e3 if _pf_hw_us is not None else None,
        "decode_first_hw_ms": _dec_lats_us[0] / 1e3 if _dec_lats_us else None,
        "decode_avg_hw_ms": _dec_hw_us / len(_dec_lats_us) / 1e3 if _dec_lats_us else None,
        "dram_weight_regions": _dram_weight_regions,
        # decode_first_tok_s: HW-latency rate of the first decode step;
        # decode_avg_tok_s: wall-clock average over the loop (the "speed:" printed above).
        **_shared_report(
            user_prompt, args.multi_core,
            [("prefill", _pf_hw_us / 1e6 if _pf_hw_us is not None else None, gflops_prefill / 1e9),
             ("decode", _dec_hw_us / 1e6,
              sum(_decode_flops(ue, inst_meta, actual_seq_len + 1, len(_dec_lats_us), pre_scaled=True)) / 1e9)],
            prefill_tokens=actual_seq_len, decoded_tokens=len(_dec_lats_us),
            decode_first_tok_s=(1e6 / _dec_lats_us[0]) if (_dec_lats_us and _dec_lats_us[0]) else None,
            decode_avg_tok_s=(decoded_tokens / latency_decoder) if (_dec_lats_us and latency_decoder > 0) else None),
    }, ensure_ascii=False))

if __name__ == "__main__":
    main()
