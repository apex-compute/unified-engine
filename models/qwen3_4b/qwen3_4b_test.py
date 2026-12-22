#!/usr/bin/env python3
"""
Qwen3-4B inference on accelerator: prefill + decode.

  - Config from qwen3_4b_bin/qwen3_4b_config.json; weights from a single bin (see below).
  - Prefill + decoder: compiled each run into qwen3_4b_bin/programs.bin + programs.json.
    --run-from-bin skips the compile and loads them (error if missing or mismatched).
  - Run prefill then decode loop. For numeric verification use qwen3_4b_numeric.py.

Architecture notes vs Gemma3:
  - 36 layers, 32 Q heads / 8 KV heads (group_size=4), actual head_dim=128.
  - hidden_size=2560, mlp_intermediate=9728, vocab=151936.
  - QK RMSNorm per head (gamma_offset=0.0, like Gemma3 but no +1).
  - No post-attention norm; residual applied directly to o_proj output (like LLaMA).
  - No post-FFN norm; residual applied directly to down_proj output (like LLaMA).
  - post_attention_layernorm in HF IS the pre-FFN norm (like LLaMA).
  - Embedding NOT scaled by sqrt(hidden_size) (like LLaMA).
  - Separate lm_head weight (NOT tied to embedding).
  - SwiGLU activation: silu_enable=True on gate_proj (like LLaMA).
  - Single RoPE base theta=1_000_000 (no local/global split).
  - RoPE applied per head (N=128) without lo|hi permutation.

Weights:
  - Default: qwen3_4b_bin/params.bin (generated from HF model if missing).
  - --local-weights: use qwen3_4b_bin/full_model_weights.bin instead.

Multi-engine (--engines N|max, default 1). --engines 1 emits exactly the original
single-engine programs. With N > 1 (see _qwen_multicore_map and the MULTI-ENGINE notes):
  * prefill: rows (tokens) for pre-norm + q/k/v and for o-proj .. MLP .. residual; the
    QK norms, RoPE, K/V/Q scatters and attention stay on the primary. Compiled for the
    prompt's exact length.
  * decode: output columns of q/k/v/o/gate/up/down (IF4 layers) and the LM head, copied
    once into each engine's private window; the bf16 last layer, norms, RoPE, KV-cache
    writes and attention stay on the primary.
  * --run-from-bin is refused and no program image is written.

Usage:
  python qwen3_4b_test.py
  python qwen3_4b_test.py --prompt "your prompt"
  python qwen3_4b_test.py --dev xdma0 [--cycle 5.88]
  python qwen3_4b_test.py --local-weights
"""

import json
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
from user_dma_core import DMA_DEVICE_H2C, TYPE, UE_MODE, UE_VECTOR_SIZE, SCALE_BRAM_ELEMENTS, set_dma_device, ue_35bit_addr_shifter
from user_dma_core import UnifiedEngine
from ue_sram import sram
from multi_engine_decode import reset_engine_queues
from multi_engine_shard import (MultiEngineScheduler, PrivateArena, max_shards,
                                model_multicore_layout, sequential_windows)


def _live_matmul_k_max() -> int:
    """Largest K one matmat_mul_core weight strip takes on the live activation bank
    (matmat_mul_core_dynamic: K/64 <= dot rows // narrowest strip). 16320 on a full
    bank, 8192 on half and quarter. Read at call time: it follows HW_INFO."""
    rows = user_dma_core.ue_dot_z_rows()
    hw_rows = user_dma_core.engine_config.URAM_HW_ROWS
    min_strip = 8 if user_dma_core.URAM_ROWS <= hw_rows // 4 else 16
    return rows // min_strip * UE_VECTOR_SIZE


def _k_slices(K: int, block: int = 64) -> list[tuple[int, int]]:
    """Split K into (k_off, k_len) slices that each fit one live weight strip, on
    ``block`` (IF4 scale block) boundaries. One slice whenever K fits (always on a
    full bank for this model, so the full-depth program is unchanged)."""
    k_max = _live_matmul_k_max() // block * block
    if K <= k_max:
        return [(0, K)]
    assert K % block == 0, f"K={K} is not a multiple of the {block}-element scale block"
    blocks = K // block
    n = -(-K // k_max)
    base, rem = divmod(blocks, n)
    out, off = [], 0
    for i in range(n):
        kl = (base + (1 if i < rem else 0)) * block
        out.append((off, kl))
        off += kl
    return out


def _split_k_rows(raw, N: int, K: int, slices) -> bytes:
    """Repack an [N, K]-row-major weight blob (any per-K byte width: IF4 data, IF4
    scales, bf16) into its K-slices stored one after another, each [N, k_len]
    row-major: slice j starts at N * bytes(k_off_j)."""
    a = np.frombuffer(bytes(raw), dtype=np.uint8).reshape(N, -1)
    row = a.shape[1]
    assert all(k0 * row % K == 0 and kl * row % K == 0 for k0, kl in slices), (row, K, slices)
    return b"".join(np.ascontiguousarray(a[:, k0 * row // K:(k0 + kl) * row // K]).tobytes()
                    for k0, kl in slices)


def _weight_dram_no_rope(ue):
    """Weight DRAM: the params region without the host RoPE tables (not weights)."""
    try:
        r0 = min(ue.DRAM_ADDR_ROPE_LOCAL, ue.DRAM_ADDR_ROPE_GLOBAL)
        r1 = max(ue.DRAM_ADDR_ROPE_LOCAL + ue.weight_defs["ROPE_LOCAL_SIZE"],
                 ue.DRAM_ADDR_ROPE_GLOBAL + ue.weight_defs["ROPE_GLOBAL_SIZE"])
        return [[int(_a), int(_b)] for _a, _b in ([(ue._params_dram_base, r0),
                                          (r1, ue._next_params_dram_addr)])]
    except Exception:
        return [[getattr(ue, "_params_dram_base", 0), getattr(ue, "_next_params_dram_addr", 0)]]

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

# down_proj K=6144 ≤ SCALE_BRAM_ELEMENTS=8192 — no K-split needed.
# (Previously was 8960 which required splitting; mlp_elements corrected to 6144.)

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

def _quantize_bf16_to_int4_packed(weight_bf16: torch.Tensor, block_size: int = 64) -> tuple[bytes, bytes]:
    """Quantize bf16 weight (N_w, K_w) to INT4 packed + scale per block of 64 along K. Returns (data_bytes, scale_bytes).
    Scale is stored with negative sign so HW IF4 path dispatches as INT4 (sign(bf16 scale)=neg → INT4 codebook)."""
    w = weight_bf16.detach().cpu().float().reshape(-1)
    N_w, K_w = weight_bf16.shape
    assert K_w % block_size == 0
    w_blocks = w.reshape(N_w, K_w // block_size, block_size)
    scale = w_blocks.abs().amax(dim=-1).clamp(min=1e-8) / 7.0
    scale_bf16 = (-scale).to(torch.bfloat16)
    w_int8 = (w_blocks / scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
    w_nibbles = w_int8.numpy().astype(np.int16) & 0x0F
    low = w_nibbles[:, :, 0::2].reshape(N_w, -1)
    high = w_nibbles[:, :, 1::2].reshape(N_w, -1)
    packed = (high << 4) | low
    data_bytes = packed.astype(np.uint8).tobytes()
    scale_bytes = user_dma_core.tensor_le_bytes(scale_bf16)
    return (data_bytes, scale_bytes)

def weight_bin_generate(script_dir: str | None = None, output_path: str | None = None) -> str:
    """Generate params.bin from Hugging Face model per qwen3_4b_config.json layout.
    Returns the path to the written file. Use this bin to replace full_model_weights.bin."""
    script_dir = script_dir or os.path.dirname(os.path.abspath(__file__))
    cfg = _load_config(script_dir)
    weight_defs = cfg["_weight_defs"]
    paths = cfg["paths"]
    paths_full = os.path.join(script_dir, paths["weights_bin"])
    out_path = output_path or paths_full

    model, model_dir = _ensure_hf_model(script_dir, cfg)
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
        buf[offset : offset + len(data)] = data[: len(buf) - offset]

    # Embedding
    embed = model.get_input_embeddings().weight.detach().cpu().to(torch.bfloat16)
    raw_emb = user_dma_core.tensor_le_bytes(embed)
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

        # K=6144 ≤ SCALE_BRAM_ELEMENTS=8192 — single down_proj (no split needed)
        region_writes = [
            (gamma_in, "bf16"),
            (q_w, "int4"),
            (k_w, "int4"),
            (v_w, "int4"),
            (gamma_q, "bf16"),
            (gamma_k, "bf16"),
            (o_w, "int4"),
            (gamma_post, "bf16"),
            (gamma_ffn, "bf16"),
            (up_w, "int4"),
            (gate_w, "int4"),
            (down_w, "int4"),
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
            if kind == "int4":
                next_key = blk0_structure[i + 1]["key"]
                data_sz = weight_defs[f"{next_key}_SIZE"]
                data_bytes, scale_bytes = _quantize_bf16_to_int4_packed(tensor)
                scale_padded = (scale_bytes + b"\x00" * sz)[:sz]
                data_padded = (data_bytes + b"\x00" * data_sz)[:data_sz]
                write_at(file_off, scale_padded)
                data_off = weight_defs[next_key] + layer_idx * LAYER_WEIGHT_SIZE
                write_at(data_off, data_padded)
                i += 2
            else:
                t = tensor.detach().cpu().to(torch.bfloat16).contiguous()
                raw = (user_dma_core.tensor_le_bytes(t) + b"\x00" * sz)[:sz]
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
        raw = (user_dma_core.tensor_le_bytes(rope_tensor) + b"\x00" * sz)[:sz]
        write_at(weight_defs[off_key], raw)

    # OUTPUT_NORM
    out_norm = (model.model.norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
    sz = weight_defs["OUTPUT_NORM_WEIGHT_SIZE"]
    raw = (user_dma_core.tensor_le_bytes(out_norm) + b"\x00" * sz)[:sz]
    write_at(weight_defs["OUTPUT_NORM_WEIGHT"], raw)

    # LM_HEAD: Qwen3 has a separate lm_head weight (NOT tied to embedding)
    lm_head_w = model.lm_head.weight.detach().cpu().to(torch.bfloat16)
    scale_sz = weight_defs["LM_HEAD_WEIGHT_SCALE_SIZE"]
    data_sz = weight_defs["LM_HEAD_WEIGHT_DATA_SIZE"]
    data_bytes, scale_bytes = _quantize_bf16_to_int4_packed(lm_head_w)
    scale_padded = (scale_bytes + b"\x00" * scale_sz)[:scale_sz]
    data_padded = (data_bytes + b"\x00" * data_sz)[:data_sz]
    write_at(weight_defs["LM_HEAD_WEIGHT_SCALE"], scale_padded)
    write_at(weight_defs["LM_HEAD_WEIGHT_DATA"], data_padded)

    with open(out_path, "wb") as f:
        f.write(buf)
    meta_rel = paths.get("weights_meta", "qwen3_4b_bin/params.json")
    meta_path = os.path.join(script_dir, meta_rel)
    with open(meta_path, "w") as f:
        json.dump({"size": len(buf)}, f)
    print(f"Generated weights bin: {out_path} ({len(buf)} bytes)")
    return out_path

def _ensure_hf_model(script_dir: str, cfg: dict):
    """Ensure HF model is downloaded and loaded. Returns (model, model_dir). Single place for download + load."""
    model_dir = os.path.join(script_dir, cfg["paths"]["hf_model_dir"])
    hf_repo = cfg["paths"]["hf_model_repo"]
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        _original_print(f"Downloading HF model {hf_repo} to {os.path.abspath(model_dir)} ...")
        snapshot_download(repo_id=hf_repo, local_dir=model_dir, local_dir_use_symlinks=False)
        _original_print("Download complete.")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=None, trust_remote_code=True
    )
    return model, model_dir

def _load_config(script_dir: str) -> dict:
    """Load qwen3_4b_config.json and build weight_defs (offset/size dict) from regions."""
    config_path = os.path.join(script_dir, "qwen3_4b_config.json")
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
# Qwen3-4B unified engine
# -----------------------------------------------------------------------------
# ============================================================================
# MULTI-ENGINE DRAM MAP (--engines N > 1)
#
# The single-engine map spans the whole 4 GiB from 0x0 (params 0x0, tensors
# 0x90000000, programs 0xE0000000, end 0x100000000). With N engines it moves up
# WHOLESALE by model_base; every offset inside it stays the same.
#
#   [0, model_base)                    N private windows, one per engine:
#                                      [ weights | worker ISA (64 MiB) | tensor (16 MiB) ]
#   [model_base, model_base + 4 GiB)   the model map, rebased
#
# A window holds that engine's column block of the decode weights (the IF4 layers'
# seven projections plus the LM head: ~2.1 GB in all, divided by N), the
# worker's prefill and decode programs, and an 8 MiB block for the constants its
# kernels upload at compile time (rms-norm 1/N vectors), which would otherwise land
# on the window base on top of the weight shards. Windows are as large as the board
# allows (N of them plus the 4 GiB map, 256 MiB steps, at most 2 GiB); on the 8 GiB
# U50 that is 2 GiB at N = 2, 1.25 GiB at 3, 1 GiB at 4, 768 MiB at 5 and 512 MiB at
# 6..8. No multi-engine map fits a 4 GiB board: the run falls back to one engine.
# ============================================================================
QWEN_MODEL_SPAN = 4 << 30
QWEN_WORKER_ISA_BYTES = 64 << 20
QWEN_WORKER_PARAMS_BYTES = 8 << 20
QWEN_WINDOW_STEP = 256 << 20
QWEN_MAX_WINDOW = 2 << 30


def _qwen_multicore_map(num_engines: int):
    """(private windows, model_base) for num_engines > 1. Raises ValueError when the
    board cannot hold N windows plus the 4 GiB model map."""
    windows, model_base = model_multicore_layout(num_engines, model_bytes=QWEN_MODEL_SPAN)
    dram_bytes = user_dma_core.AVAILABLE_DRAM_SIZE_GB << 30
    if windows == sequential_windows(num_engines, windows[0][1]):
        size = min(QWEN_MAX_WINDOW, (dram_bytes - QWEN_MODEL_SPAN) // num_engines
                   // QWEN_WINDOW_STEP * QWEN_WINDOW_STEP)
        if size > windows[0][1]:
            windows, model_base = sequential_windows(num_engines, size), num_engines * size
    return windows, model_base


def _resolve_engines(arg: str, is_efinix: bool = False) -> int:
    """--engines N|max -> engine count for this board (1 on boards with no map)."""
    cores = user_dma_core.ANDROMEDA_CORE_COUNT or 1
    if arg == "max":
        n = cores
    elif arg.isdigit():
        n = int(arg)
    else:
        raise SystemExit(f"ERROR: --engines takes a number or 'max', got {arg!r}")
    if not 1 <= n <= cores:
        raise SystemExit(f"ERROR: --engines {n}: HW_INFO reports {cores} engine(s)")
    if n > 1 and is_efinix:
        _original_print(f"WARNING: --engines {n}: the efinix profile is single-engine; RUNNING ON ONE ENGINE")
        return 1
    if n > 1:
        try:
            _qwen_multicore_map(n)
        except ValueError as e:
            _original_print(f"WARNING: --engines {n} does not fit this board's DRAM "
                            f"({user_dma_core.AVAILABLE_DRAM_SIZE_GB} GiB: {e}); RUNNING ON ONE ENGINE")
            return 1
    return n


class Qwen3_4b_UnifiedEngine(UnifiedEngine):
    """UnifiedEngine for Qwen3-4B: loads config + weight bin, compile_prefill/compile_decoder, run_prefill/run_decoder.

    Key architectural differences from Gemma3:
      - QK RMSNorm per actual head dim (128), gamma_offset=0.0.
      - No post-attention norm: residual applied directly to o_proj output.
      - No post-FFN norm: residual applied directly to down_proj output.
      - post_attention_layernorm in HF IS the pre-FFN norm.
      - Embedding NOT scaled by sqrt(hidden_size).
      - Separate lm_head weight (not tied to embedding).
      - SwiGLU (SiLU gate): silu_enable=True on gate_proj.
      - Single RoPE theta=1_000_000 for all layers; rope applied per head (N=128).
      - Per-KV-head flash attention (8 KV heads x 128 dim); group_size=2.
    """

    def __init__(self, script_dir: str | None = None, hf_model_dir: str | None = None, weights_bin: str | None = None,
                 num_engines: int = 1):
        # Qwen3-4B DRAM layout (weights ~2.15 GB → needs more params region than 1.7B):
        #   params:       0x00000000 – 0x90000000 (~2.25 GB)
        #   tensors:      0x90000000 – 0xE0000000 (~1.25 GB, KV cache + activations)
        #   instructions: 0xE0000000 – 0x100000000 (~512 MB, compiled bin)
        # Multi-engine state. num_engines == 1 leaves all of it None and every
        # compile path emits the original single-engine programs.
        cores = user_dma_core.ANDROMEDA_CORE_COUNT
        if num_engines < 1 or (num_engines > 1 and (cores is None or num_engines > cores)):
            raise ValueError(f"num_engines={num_engines}: HW_INFO reports {cores} engine(s)")
        self.num_engines = num_engines
        self._sched = None          # MultiEngineScheduler shared by prefill and decode
        self.mc_arena = None        # the one PrivateArena over the private windows
        self._mc_windows = None
        self._mc_flags_cleared = False
        self._mc_worker_isa = {}    # stage -> per-worker image bytes
        self._dec_src = None        # IF4 weight address -> (ShardedWeight, layer) for decode
        self._dec_lm_shard = None
        self._mc_pending = None     # decode projections deferred into one round
        self._mc_ones = None        # per-engine M = 1 register of the decoder program
        self._prefill_mc_seq_len = None
        _rebase = 0
        if num_engines > 1:
            self._mc_windows, _rebase = _qwen_multicore_map(num_engines)
        # One past the model map: 0x100000000 on one engine, model_base + 4 GiB on N.
        self.DRAM_END = 0x100000000 + _rebase
        # --engines N > 1: the same map, rebased above the private windows (_qwen_multicore_map).
        super().__init__(
            params_dram_base=0x00000000 + _rebase,
            tensor_dram_base=0x90000000 + _rebase,
            program_dram_base=0xE0000000 + _rebase,
        )
        if num_engines > 1:
            # Workers exist before any weight is uploaded (engine construction runs a
            # DRAM self-test at the start of DRAM).
            self._mc_build_scheduler()
        self.script_dir = script_dir or os.path.dirname(os.path.abspath(__file__))
        self._cfg = _load_config(self.script_dir)
        self.weight_defs = self._cfg["_weight_defs"]

        fi = self._cfg["file_info"]
        model = self._cfg["model"]
        # HF config.json rms_norm_eps (1e-6 for Qwen3), added as N * eps on the LALU RSQRT step;
        # softmax adds a small guard epsilon to sum(exp) (1 / (eps + sum)).
        self.rms_norm_eps = float(model.get("rms_norm_eps", 1e-6))
        self.softmax_epsilon = 1e-10
        paths = self._cfg["paths"]

        self.vector_length = fi["hidden_size"]           # 2048
        self.head_dim = fi["head_dim"]                   # 1024 (= num_kv_heads * actual_head_dim)
        self.actual_head_dim = fi["actual_head_dim"]     # 128
        self.num_kv_heads = fi["num_kv_heads"]           # 8
        self.bytes_per_element = fi["bytes_per_element"] # 2
        self.group_size = fi["group_size"]               # 2 (Q heads per KV head)
        self.mlp_elements = fi["mlp_elements"]           # 8960
        self.hf_model_dir = hf_model_dir or os.path.join(self.script_dir, paths["hf_model_dir"])
        # q_size = total Q output dim * bpe = (num_kv_heads * actual_head_dim * group_size) * bpe
        self.q_size = self.head_dim * self.group_size * self.bytes_per_element   # 1024*2*2 = 4096
        self.k_size = self.head_dim * self.bytes_per_element                     # 1024*2 = 2048
        self.MAX_CONTEXT_SIZE = model["max_context_size"]
        self.PREFILL_MAX_SEQ_LEN = int(model.get("prefill_max_seq_len", 256))
        self.LAYER_SIZE = fi["num_layers"]
        self.EMBEDDING_ELEMENTS = fi["embedding_vocab"]
        # Dynamic-PBI GPR layout (see core_changes.md §3a):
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
        # attention/transpose kernel call site. See Trick 4 in
        # shared_design_notes.md.

        bin_path = weights_bin or paths["weights_bin"]
        full_path = os.path.join(self.script_dir, bin_path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Bin file not found: {full_path}")
        with open(full_path, "rb") as f:
            self.weight_bin = f.read()
        self.weight_init()
        self.tensor_init()

    # ---- On-FPGA repetition penalty (the sole decode path; no host sampling) ----
    # The penalty is folded into the LM-head matmul as its per-vocab additive C bias
    # (bias_mode="broadcast_N"): logits = W·h + bias, argmaxed ON CHIP, so the HW
    # argmax register already holds the penalized token id — no logit readback, no
    # host sort, fully deterministic. See notes_repetition_penalty_fpga_bias.md.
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
        """Load the last layer's 7 matmul weights as bf16 from the HF model and
        DMA them to params DRAM. The prefill+decoder emit below routes layer
        L=LAYER_SIZE-1 matmuls to these bf16 addresses via the bf16 matmul path,
        eliminating the INT4 quantization noise that's amplified by L35's
        extreme RMSNorm gammas (which otherwise cascades into long-context
        filler-token lock-in past ~1500 decoded tokens).

        Disable via env ``QWEN3_L27_BF16=0`` (env name kept for cross-model
        consistency with qwen3_1.7b) if DRAM is constrained.
        """
        self._last_layer_bf16_addrs: dict[str, int] = {}
        if os.environ.get("QWEN3_L27_BF16", "1") in ("0", "false", "no"):
            print(f"  QWEN3_L27_BF16=0 → keeping L{self.LAYER_SIZE-1} as INT4 (long-context output may degrade).")
            return
        import time as _time
        print(f"  Loading HF model L{self.LAYER_SIZE-1} weights as bf16 (mitigates INT4 amplification) ...")
        _t0 = _time.perf_counter()
        hf_model, _ = _ensure_hf_model(self.script_dir, self._cfg)
        layer = hf_model.model.layers[self.LAYER_SIZE - 1]
        weights = {
            "q":    layer.self_attn.q_proj.weight.detach().cpu().to(torch.bfloat16).contiguous(),
            "k":    layer.self_attn.k_proj.weight.detach().cpu().to(torch.bfloat16).contiguous(),
            "v":    layer.self_attn.v_proj.weight.detach().cpu().to(torch.bfloat16).contiguous(),
            "o":    layer.self_attn.o_proj.weight.detach().cpu().to(torch.bfloat16).contiguous(),
            "gate": layer.mlp.gate_proj.weight.detach().cpu().to(torch.bfloat16).contiguous(),
            "up":   layer.mlp.up_proj.weight.detach().cpu().to(torch.bfloat16).contiguous(),
            "down": layer.mlp.down_proj.weight.detach().cpu().to(torch.bfloat16).contiguous(),
        }
        total_bytes = 0
        for name, w in weights.items():
            sz = w.numel() * 2  # bf16
            addr = self.allocate_params_dram(sz)
            raw = user_dma_core.tensor_le_bytes(w)
            if name == "down" and len(self._down_k_slices()) > 1:
                raw = _split_k_rows(raw, w.shape[0], w.shape[1], self._down_k_slices())
            self.dma_write(DMA_DEVICE_H2C, addr, raw, sz)
            self._last_layer_bf16_addrs[name] = addr
            total_bytes += sz
        del hf_model
        print(f"  bf16 L{self.LAYER_SIZE-1} weights DMA'd: {total_bytes / 1024 / 1024:.1f} MB "
              f"in {_time.perf_counter() - _t0:.1f}s")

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

    def _down_k_slices(self) -> list[tuple[int, int]]:
        """(k_off, k_len) K-slices of down_proj (K = mlp_elements = 9728) that each fit
        one weight strip of the live bank: [(0, 9728)] on a full bank, two 4864-wide
        slices on half / quarter (limit 8192). Read at call time."""
        return _k_slices(self.mlp_elements)

    def _b_rows(self, layer_idx: int, proj: str, n_off: int, K: int) -> dict:
        """_matmul_b_kwargs for output columns n_off.. of an [N, K] weight: a column
        block of B (and of its [N, K/64] scales) is a contiguous row block."""
        b = dict(self._matmul_b_kwargs(layer_idx, proj))
        if n_off:
            if b.get("is_B_quantized"):
                b["B_DRAM_ADDR"] += n_off * K // 2
                b["SCALE_DRAM_ADDR"] += n_off * (K // 64) * 2
            else:
                b["B_DRAM_ADDR"] += n_off * K * 2
        return b

    def _b_down_slice(self, layer_idx: int, k_off: int) -> dict:
        """_matmul_b_kwargs for the down_proj K-slice starting at k_off. On a reduced
        bank the down weights (IF4 data + scales, and the bf16 last layer) are stored
        K-slice after K-slice, each [N, k_len] row-major (_repack_down_k_slices), so
        slice j starts N * bytes(k_off) into the blob. k_off = 0 is the plain weight."""
        b = dict(self._matmul_b_kwargs(layer_idx, "down"))
        N = self.vector_length
        if k_off:
            if b.get("is_B_quantized"):
                b["B_DRAM_ADDR"] += N * k_off // 2
                b["SCALE_DRAM_ADDR"] += N * (k_off // 64) * 2
            else:
                b["B_DRAM_ADDR"] += N * k_off * 2
        return b

    def _repack_down_k_slices(self) -> None:
        """Reduced bank only: rewrite every layer's IF4 down_proj data and scales in
        place as consecutive K-slices (_down_k_slices), each [N, k_len] row-major.
        Same bytes and same DRAM region; nothing changes when there is one slice."""
        slices = self._down_k_slices()
        if len(slices) == 1:
            return
        N, K = self.vector_length, self.mlp_elements
        stride = self.weight_defs["LAYER_WEIGHT_SIZE"]
        for key, attr, size in (("BLK0_FFN_DOWN_WEIGHT_DATA", "DRAM_ADDR_LAYER0_MLP_DOWN_QUANT", N * K // 2),
                                ("BLK0_FFN_DOWN_WEIGHT_SCALE", "DRAM_ADDR_LAYER0_MLP_DOWN_SCALE", N * (K // 64) * 2)):
            off = self.weight_defs[key]
            assert self.weight_defs[f"{key}_SIZE"] == size, (key, self.weight_defs[f"{key}_SIZE"], size)
            for li in range(self.LAYER_SIZE):
                blob = _split_k_rows(self.weight_bin[off + li * stride: off + li * stride + size], N, K, slices)
                self.dma_write(DMA_DEVICE_H2C, getattr(self, attr) + li * stride, blob, size)
        print(f"  down_proj repacked as K-slices {[kl for _, kl in slices]} for the "
              f"{user_dma_core.URAM_ROWS}-row activation bank")

    def _decode_matmul(self, layer_idx: int, proj: str, *,
                       M: int, K: int, N: int,
                       A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                       gpr_M_reg: int = None, b: dict = None, dequant: bool = False,
                       **extras) -> int:
        """Decode-path matmul dispatcher (Trick 7 in shared_design_notes.md).

        IF4 path → quantized_matmat_core (fused, ~2× at M=1) — BUT only when
        ``K <= SCALE_BRAM_ELEMENTS`` (=8192). For K > 8192 (e.g. Qwen3-4B
        ``down_proj`` with K=9728) the kernel's chunk math collapses to
        ``SCALE_BRAM // K = 0`` → ``N_chunk = 0`` → ``chunk_ranges(N, 0)``
        infinite loop. Fall back to ``matmat_mul_core`` (unfused) in that case;
        we lose the ~2× M=1 speedup on that one op but the rest of decode keeps
        the fused-kernel win.

        bf16 path (L35 mitigation) → matmat_mul_core(is_B_quantized=False).
        ``b`` overrides the B kwargs (a down_proj K-slice); ``dequant`` keeps the
        dequantizing matmat_mul_core for a K-slice of a projection that uses it
        whole (4B down on a reduced bank), so splitting K never changes the kernel.

        Returns total FLOPS for accounting.
        """
        if b is None:
            b = self._matmul_b_kwargs(layer_idx, proj)
        if self._sched is not None and b.get("is_B_quantized"):
            hit = self._dec_src.get(b["B_DRAM_ADDR"])
            if hit is not None:
                assert M == 1 and K == hit[0].K and N == hit[0].N, f"{proj}: shard shape mismatch"
                op = self._mc_op(hit[0], hit[1], K, A_DRAM_ADDR, OUTPUT_DRAM_ADDR, extras,
                                 dequant=dequant)
                if self._mc_pending is not None:
                    self._mc_pending.append(op)
                else:
                    self._mc_round([op])
                return 2 * M * K * N
        if b.get("is_B_quantized") and K <= SCALE_BRAM_ELEMENTS and not dequant:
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

    def get_embedding_for_tokens(self, token_ids: list[int] | tuple) -> torch.Tensor:
        """Return (len(token_ids), vector_length) bfloat16 tensor from self.embedding_weight (no scaling)."""
        tid_t = torch.tensor(token_ids, dtype=torch.long)
        out = torch.zeros(len(token_ids), self.vector_length, dtype=torch.bfloat16)
        valid = tid_t < self.embedding_weight.shape[0]
        out[valid] = self.embedding_weight[tid_t[valid]]
        return out

    # ------------------------------------------------------------------ multi-engine
    # Only reached with num_engines > 1. ONE scheduler (one set of worker engines,
    # one PrivateArena) serves prefill and decode, so each worker has a single
    # program cursor and a single weight cursor for the whole run.

    def _mc_build_scheduler(self) -> None:
        n = self.num_engines
        self.mc_arena = PrivateArena(n, windows=self._mc_windows,
                                     isa_bytes=QWEN_WORKER_ISA_BYTES, verbose=True)
        self._sched = MultiEngineScheduler(
            self, num_engines=n, arena=self.mc_arena,
            handshake="four_phase", region_rendezvous="master_worker",
            allow_unaligned_rows=True, allow_more_than_two_engines=True)
        # Kernels upload small constants (rms-norm 1/N vectors) through the engine they
        # are emitted on, at that engine's PARAMS cursor. A worker's params base is its
        # window base, where the arena also places its decode weight shards, so give
        # each worker its own zero-filled block for them.
        self._mc_worker_params = []
        zeros = torch.zeros(QWEN_WORKER_PARAMS_BYTES // 2, dtype=torch.bfloat16)
        for idx, worker in enumerate(self._sched.workers, start=1):
            blk = self.mc_arena.alloc_weights(idx, QWEN_WORKER_PARAMS_BYTES, "worker kernel constants")
            self.dma_to_accelerator_memory(blk, zeros)
            worker._params_dram_base = blk
            worker._next_params_dram_addr = blk
            self._mc_worker_params.append((blk, blk + QWEN_WORKER_PARAMS_BYTES))
        _original_print(f"  [engines] {n} engines: model map 0x{self._params_dram_base:X}.."
                        f"0x{self.DRAM_END:X}, private windows "
                        + ", ".join(f"0x{b:X}+{s >> 20}MiB" for b, s in self._mc_windows))

    def _mc_finalize(self, stage: str) -> list[int]:
        """Close and write every worker program of `stage`; check the private bounds
        the hardware does not check. Returns the worker entry addresses."""
        sched = self._sched
        sizes = [w.get_capture_instruction_size_bytes() for w in sched.workers]
        addrs = sched.finalize()
        self._mc_worker_isa[stage] = sizes
        for (lo, hi), worker in zip(self._mc_worker_params, sched.workers):
            assert lo <= worker.get_params_dram_addr() <= hi, (
                f"{stage}: a worker's kernel constants overran its 0x{hi - lo:X}-byte block "
                f"(cursor 0x{worker.get_params_dram_addr():X}); raise QWEN_WORKER_PARAMS_BYTES")
        _original_print(f"  [engines] {stage}: worker programs "
                        + ", ".join(f"{s / 2**20:.2f}" for s in sizes) + " MiB")
        return addrs

    def _mc_start_workers(self, addrs: list[int]) -> None:
        """Launch the workers of one stage. Every run: workers first, then the primary."""
        if not self._mc_flags_cleared:
            self._sched.preclear_flags()
            self._mc_flags_cleared = True
        self._sched.start_workers(addrs)

    def _mc_wait_workers(self, timeout: float) -> None:
        """Wait for every worker to HALT before anything reads their results."""
        for idx, worker in enumerate(self._sched.workers, start=1):
            worker.wait_queue(timeout)
            if worker.is_queue_busy():
                raise TimeoutError(f"engine {idx} did not halt within {timeout}s")

    def _mc_row_regs(self) -> list[int]:
        """One row-count GPR per engine, allocated right after begin_program() (which
        resets the workers' register counters). The primary's comes from this class's
        allocator (regs 1-4 are its fixed preamble regs)."""
        return [self.alloc_isa_reg()] + [w.alloc_isa_reg() for w in self._sched.workers]

    def _ensure_decode_shards(self) -> None:
        """Copy every engine's output-column block of the IF4 decode projections and the
        LM head into its private window (card -> host -> card, once per process).

        Column blocks of an [N, K] weight are contiguous row blocks of B and of its
        [N, K/64] scale blob, so nothing is repacked. All IF4 layers of one projection
        go in one stacked shard (layer stride = the shard's own size). The bf16 last
        layer (QWEN3_L27_BF16) is not sharded: its decode matmuls stay on the primary.
        k/v (N = 1024, 16 blocks) and the rest split over every engine."""
        if self._dec_src is not None:
            return
        sched = self._sched
        d, q, kv, f = (self.vector_length, self.head_dim * self.group_size,
                       self.head_dim, self.mlp_elements)
        layers = self.LAYER_SIZE - (1 if self._last_layer_bf16_addrs else 0)
        stride = self.weight_defs["LAYER_WEIGHT_SIZE"]
        t0 = time.perf_counter()
        src = {}
        for proj, K, N in (("q", d, q), ("k", d, kv), ("v", d, kv), ("o", q, d),
                           ("gate", d, f), ("up", d, f), ("down", f, d)):
            if proj == "down" and len(self._down_k_slices()) > 1:
                continue                # sharded per K-slice below
            b = self._matmul_b_kwargs(0, proj)
            assert b.get("is_B_quantized"), f"{proj}: layer 0 is expected to be IF4"
            sw = sched.shard_quantized_weight(
                name=f"dec_{proj}", main_weight_addr=b["B_DRAM_ADDR"],
                main_scale_addr=b["SCALE_DRAM_ADDR"], K=K, N=N, layers=layers,
                main_layer_stride=stride, data_type=TYPE.IF4,
                max_engines=min(sched.num_engines, max_shards(N)), verbose=False)
            for li in range(layers):
                src[b["B_DRAM_ADDR"] + li * stride] = (sw, li)
        # Reduced bank: each down_proj K-slice of the repacked weight is its own
        # [d, k_len] weight with its own column shards.
        down_slices = self._down_k_slices()
        if len(down_slices) > 1:
            for k0, kl in down_slices:
                b = self._b_down_slice(0, k0)
                sw = sched.shard_quantized_weight(
                    name=f"dec_down_k{k0}", main_weight_addr=b["B_DRAM_ADDR"],
                    main_scale_addr=b["SCALE_DRAM_ADDR"], K=kl, N=d, layers=layers,
                    main_layer_stride=stride, data_type=TYPE.IF4,
                    max_engines=min(sched.num_engines, max_shards(d)), verbose=False)
                for li in range(layers):
                    src[b["B_DRAM_ADDR"] + li * stride] = (sw, li)
        self._dec_lm_shard = sched.shard_quantized_weight(
            name="dec_lm_head", main_weight_addr=self.DRAM_ADDR_LM_HEAD_QUANT,
            main_scale_addr=self.DRAM_ADDR_LM_HEAD_SCALE, K=d, N=self.EMBEDDING_ELEMENTS,
            layers=1, main_layer_stride=0, data_type=TYPE.IF4, verbose=False)
        assert len(self._dec_lm_shard.shards) == sched.num_engines
        self._dec_src = src
        _original_print(f"  [engines] decode weights column-sharded in {time.perf_counter() - t0:.1f}s; "
                        f"private weight arenas: "
                        + ", ".join(f"{u / 2**20:.0f}" for u in sched.private_usage()) + " MiB")

    def _mc_op(self, sw, layer: int, K: int, A: int, OUT: int, extras: dict,
               dequant: bool = False):
        """(shard, emit) for one column-sharded M = 1 projection: each engine writes its
        column block of OUT; an N-broadcast bias is sliced at the same offset. K <= 8192
        uses the fused quantized_matmat_core like single-engine; a larger K (4B down) the
        dequantizing matmat_mul_core, also like single-engine, with each engine's own
        M = 1 register."""
        kw = {k: v for k, v in extras.items() if k != "gpr_M_reg"}

        def emit(eng, sh, e):
            c = dict(kw)
            if c.get("C_DRAM_ADDR") is not None:
                c["C_DRAM_ADDR"] += sh.col_offset * 2
            b = sh.weight_addr + layer * sh.layer_stride
            sc = sh.scale_addr + layer * sh.scale_layer_stride
            out = OUT + sh.col_offset * 2
            if K <= SCALE_BRAM_ELEMENTS and not dequant:
                eng.quantized_matmat_core(M=1, K=K, N=sh.cols, A_DRAM_ADDR=A, B_DRAM_ADDR=b,
                                          OUTPUT_DRAM_ADDR=out, SCALE_DRAM_ADDR=sc,
                                          data_type=TYPE.IF4, **c)
            else:
                eng.matmat_mul_core(M=1, K=K, N=sh.cols, A_DRAM_ADDR=A, B_DRAM_ADDR=b,
                                    OUTPUT_DRAM_ADDR=out, SCALE_DRAM_ADDR=sc, is_B_quantized=True,
                                    data_type=TYPE.IF4, gpr_M_reg=self._mc_ones[e], **c)
        return sw, emit

    def _mc_round(self, ops) -> None:
        """One rendezvous round of column-sharded decode projections. Every worker runs
        every round, with or without a block in it."""
        sched = self._sched
        sched.release()
        for e, eng in enumerate(sched.engines):
            if e:
                sched.begin_worker_round(e)
            for sw, emit in ops:
                sh = sw.shard_or_none(e)
                if sh is not None:
                    emit(eng, sh, e)
            if e:
                sched.end_worker_round(e)
        sched.join()

    def _mc_group_begin(self) -> None:
        """Decode: defer the following sharded projections (same input, independent
        outputs) into ONE round. No-op on one engine."""
        if self._sched is not None:
            self._mc_pending = []

    def _mc_group_end(self) -> None:
        if self._sched is not None:
            ops, self._mc_pending = self._mc_pending, None
            if ops:
                self._mc_round(ops)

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
        raw_emb = bytearray(self.weight_bin[token_embd_offset : token_embd_offset + emb_bytes])
        self.embedding_weight = user_dma_core.tensor_from_le_bytes(raw_emb, torch.bfloat16).reshape(vocab_size, emb_dim)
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

        self._repack_down_k_slices()
        self._load_rope_host()

        # Load last-layer matmul weights as bf16 to mitigate INT4 amplification
        # at L35's extreme RMSNorm gammas (default-on; QWEN3_L27_BF16=0 to opt out).
        # NOTE: the bin's baked addresses + matmul instruction shape depend on
        # this toggle, so delete the cached *_instruction.bin if you flip it.
        self._load_last_layer_bf16()

        print(f"    Allocate weights end at DRAM address: 0x{self.get_params_dram_addr():X}, usage: {self.get_params_dram_usage()} bytes")
        print("Tokenizer loaded successfully.")

    def tensor_init(self) -> None:
        """Initialize hardware DRAM tensors for Qwen3-4B.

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
        zero_add = torch.zeros(seq_len * self.head_dim * bpe, dtype=torch.bfloat16)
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
        zero_pad = torch.zeros(aligned_seq_len * ahd * bpe, dtype=torch.bfloat16)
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
        # K=6144 fits in SCALE_BRAM directly — no split buffers needed
        # POST_MLP_NORM_DRAM: Qwen3 has no post-FFN norm; allocated but unused in pipeline
        self.LAYER0_POST_MLP_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_OUTPUT_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        # Reduced bank: down_proj K-slice partials 1.. land here before the add-reduce.
        # Qwen3 has no post-FFN norm, so the unused POST_MLP_NORM buffer serves (no new
        # allocation: the tensor map is the same at every depth).
        self.LAYER0_MLP_DOWN_PART_DRAM = self.LAYER0_POST_MLP_NORM_DRAM
        self.OUTPUT_NORM_DRAM = self.allocate_tensor_dram(1 * self.vector_length * bpe)
        self.LOGITS_DRAM = self.allocate_tensor_dram(1 * self.EMBEDDING_ELEMENTS * bpe)

        # --- KV cache (at tail of activation region, grows with MAX_CONTEXT_SIZE) ---
        # Per-head contiguous layout: [layer][kv_head][position] = ahd elements per position
        kv_cache_total = self.LAYER_SIZE * nkvh * self.MAX_CONTEXT_SIZE * ahd * bpe
        self.LAYER0_V_DRAM = self.allocate_tensor_dram(kv_cache_total)
        self.LAYER0_K_ROPE_DRAM = self.allocate_tensor_dram(kv_cache_total)
        zero_kv = torch.zeros(kv_cache_total, dtype=torch.bfloat16)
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

    def _emit_prefill_program(self, seq_len: int, layer_size: int, sched=None) -> int:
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
        if sched is not None:
            # MULTI-ENGINE: compiled for exactly seq_len rows (the row split is static).
            if seq_len < sched.num_engines:
                raise ValueError(f"prefill of {seq_len} rows cannot give each of "
                                 f"{sched.num_engines} engines a row; use fewer engines")
            m_regs = self._mc_row_regs()
            vlb = self.vector_length * bpe
            mlpb = self.mlp_elements * bpe
            qb = hd * qpkv * bpe

        # Attention is now inline per (layer, kv_head): no shared subroutine, no
        # return-address register, no jump patching.

        total_flops = 0
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        for layer_idx in range(layer_size):
            _original_print(f"    prefill layer {layer_idx + 1}/{layer_size}", end="\r", flush=True)
            layer_off = layer_idx * LAYER_WEIGHT_SIZE
            if layer_idx != 0:
                # Inter-layer copy: previous layer's OUTPUT → next layer's INPUT.
                # Per-token PBI loop (one row of vector_length per iter) to avoid the
                # URAM-A overflow that a single seq_len*vector_length SRAM stage hits
                # once seq_len * vector_length * bpe > 512 KB (URAM_A capacity).
                self._emit_pbi_scatter_per_token(
                    read_base=self.LAYER0_OUTPUT_DRAM,
                    read_stride_bytes=self.vector_length * bpe,
                    write_specs=[(self.LAYER0_INPUT_DRAM, self.vector_length * bpe)],
                    sram_byte_addr=sram(0x10000),
                    element_count=self.vector_length,
                    gpr_seq_len=self.gpr_seq_len,
                    template_seq_len=seq_len,
                )

            if sched is not None:
                # MULTI-ENGINE: pre-norm + q/k/v over this engine's rows. Weights are
                # shared (no row offset); every activation takes the row offset.
                acc = [0]

                def _qkv(ctx, layer_idx=layer_idx, layer_off=layer_off, acc=acc):
                    eng, m = ctx.unsafe_ue, m_regs[ctx.engine_idx]
                    eng.generate_instruction_add_set(m, ctx.rows)
                    r = ctx.rows_addr
                    a_norm = r(self.LAYER0_PRE_NORM_DRAM, vlb)
                    acc[0] += eng.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length,
                        A_DRAM_ADDR=r(self.LAYER0_INPUT_DRAM, vlb), OUTPUT_DRAM_ADDR=a_norm,
                        GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                        gpr_M_reg=m) or 0
                    acc[0] += eng.matmat_mul_core(M=ctx.rows, K=self.vector_length, N=hd * qpkv,
                        A_DRAM_ADDR=a_norm, OUTPUT_DRAM_ADDR=r(self.LAYER0_Q_DRAM, qb),
                        gpr_M_reg=m, **self._matmul_b_kwargs(layer_idx, "q")) or 0
                    acc[0] += eng.matmat_mul_core(M=ctx.rows, K=self.vector_length, N=hd,
                        A_DRAM_ADDR=a_norm, OUTPUT_DRAM_ADDR=r(self.LAYER0_K_DRAM, self.k_size),
                        gpr_M_reg=m, **self._matmul_b_kwargs(layer_idx, "k")) or 0
                    acc[0] += eng.matmat_mul_core(M=ctx.rows, K=self.vector_length, N=hd,
                        A_DRAM_ADDR=a_norm, OUTPUT_DRAM_ADDR=r(self.LAYER0_V_PROJ_TEMP, self.k_size),
                        gpr_M_reg=m, **self._matmul_b_kwargs(layer_idx, "v")) or 0

                # join: the QK norms, RoPE and the scatters on the primary read every row.
                sched.sharded_region(seq_len, _qkv, join=True)
                total_flops += acc[0]
            else:
                # Pre-norm (input_layernorm) — M=seq_len rows at runtime via gpr_seq_len
                total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_INPUT_DRAM,
                                  OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                                  gpr_M_reg=self.gpr_seq_len) or 0)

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

            if sched is not None:
                # MULTI-ENGINE: o_proj .. post-attn residual .. ffn norm .. gate/up .. down ..
                # post-MLP residual, all row-local, over this engine's rows. The attention
                # output it reads was assembled by the primary before the region opened.
                acc = [0]

                def _post(ctx, layer_idx=layer_idx, layer_off=layer_off, acc=acc):
                    eng, m = ctx.unsafe_ue, m_regs[ctx.engine_idx]
                    eng.generate_instruction_add_set(m, ctx.rows)
                    r = ctx.rows_addr
                    acc[0] += eng.matmat_mul_core(M=ctx.rows, K=hd * qpkv, N=self.vector_length,
                        A_DRAM_ADDR=r(self.LAYER0_FLASH_OUTPUT_DRAM, qb),
                        OUTPUT_DRAM_ADDR=r(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, vlb),
                        gpr_M_reg=m, **self._matmul_b_kwargs(layer_idx, "o")) or 0
                    eng.eltwise_core_dram(M=ctx.rows, N=self.vector_length,
                        dram_a=r(self.LAYER0_INPUT_DRAM, vlb), dram_b=r(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, vlb),
                        dram_out=r(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, vlb),
                        mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=m)
                    acc[0] += eng.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length,
                        A_DRAM_ADDR=r(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, vlb),
                        OUTPUT_DRAM_ADDR=r(self.LAYER0_PRE_MLP_NORM_DRAM, vlb),
                        GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off,
                        gpr_M_reg=m) or 0
                    # One pass per K-slice of down (one on a full bank): see the
                    # single-engine path below.
                    for j, (k0, kl) in enumerate(self._down_k_slices()):
                        plane, pb = self.MAX_CONTEXT_SIZE * k0 * bpe, kl * bpe
                        acc[0] += eng.matmat_mul_core(M=ctx.rows, K=self.vector_length, N=kl,
                            A_DRAM_ADDR=r(self.LAYER0_PRE_MLP_NORM_DRAM, vlb),
                            OUTPUT_DRAM_ADDR=r(self.LAYER0_MLP_GATE_DRAM + plane, pb), silu_enable=True,
                            gpr_M_reg=m, **self._b_rows(layer_idx, "gate", k0, self.vector_length)) or 0
                        acc[0] += eng.matmat_mul_core(M=ctx.rows, K=self.vector_length, N=kl,
                            A_DRAM_ADDR=r(self.LAYER0_PRE_MLP_NORM_DRAM, vlb),
                            OUTPUT_DRAM_ADDR=r(self.LAYER0_MLP_UP_DRAM + plane, pb),
                            gpr_M_reg=m, **self._b_rows(layer_idx, "up", k0, self.vector_length)) or 0
                        eng.eltwise_core_dram(M=ctx.rows, N=kl,
                            dram_a=r(self.LAYER0_MLP_GATE_DRAM + plane, pb), dram_b=r(self.LAYER0_MLP_UP_DRAM + plane, pb),
                            dram_out=r(self.LAYER0_MLP_MULT_DRAM + plane, pb),
                            mode=UE_MODE.ELTWISE_MUL, gpr_M_reg=m)
                        acc[0] += eng.matmat_mul_core(M=ctx.rows, K=kl, N=self.vector_length,
                            A_DRAM_ADDR=r(self.LAYER0_MLP_MULT_DRAM + plane, pb),
                            OUTPUT_DRAM_ADDR=r(self.LAYER0_MLP_DOWN_DRAM if j == 0 else self.LAYER0_MLP_DOWN_PART_DRAM, vlb),
                            gpr_M_reg=m, **self._b_down_slice(layer_idx, k0)) or 0
                        if j:
                            eng.eltwise_core_dram(M=ctx.rows, N=self.vector_length,
                                dram_a=r(self.LAYER0_MLP_DOWN_DRAM, vlb), dram_b=r(self.LAYER0_MLP_DOWN_PART_DRAM, vlb),
                                dram_out=r(self.LAYER0_MLP_DOWN_DRAM, vlb),
                                mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=m)
                    eng.eltwise_core_dram(M=ctx.rows, N=self.vector_length,
                        dram_a=r(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, vlb), dram_b=r(self.LAYER0_MLP_DOWN_DRAM, vlb),
                        dram_out=r(self.LAYER0_OUTPUT_DRAM, vlb),
                        mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=m)

                # join: the next layer's input copy (primary) reads every row, and this
                # layer's buffers are rewritten by the next layer (write-after-read).
                sched.sharded_region(seq_len, _post, join=True)
                total_flops += acc[0]
                continue

            # o_proj
            total_flops += (self.matmat_mul_core(M=seq_len, K=hd * qpkv, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                gpr_M_reg=self.gpr_seq_len, **self._matmul_b_kwargs(layer_idx, "o")) or 0)

            # Qwen3: no post-attention norm; add residual directly to o_proj output.
            # PBI runtime loop (one row per iter, gpr_seq_len trips) so seq_len > URAM-A capacity is safe.
            self.eltwise_core_dram(
                M=seq_len, N=self.vector_length,
                dram_a=self.LAYER0_INPUT_DRAM,
                dram_b=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                dram_out=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                mode=UE_MODE.ELTWISE_ADD,
                gpr_M_reg=self.gpr_seq_len,
            )

            # Qwen3: post_attention_layernorm IS the pre-FFN norm
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                              OUTPUT_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off,
                              gpr_M_reg=self.gpr_seq_len) or 0)

            # MLP: gate_proj with SiLU, up_proj, gate x up element-wise, down_proj.
            # One K-slice of down (= one column block of gate/up) per pass; a single
            # pass on a full bank. On a reduced bank K=9728 exceeds one weight strip:
            # each pass writes its [rows, k_len] gate/up/mult plane, its own down
            # partial, and the partials are add-reduced into MLP_DOWN.
            for j, (k0, kl) in enumerate(self._down_k_slices()):
                plane = self.MAX_CONTEXT_SIZE * k0 * bpe
                total_flops += (self.matmat_mul_core(M=seq_len, K=self.vector_length, N=kl,
                    A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM + plane,
                    silu_enable=True, gpr_M_reg=self.gpr_seq_len,
                    **self._b_rows(layer_idx, "gate", k0, self.vector_length)) or 0)
                total_flops += (self.matmat_mul_core(M=seq_len, K=self.vector_length, N=kl,
                    A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM + plane,
                    gpr_M_reg=self.gpr_seq_len, **self._b_rows(layer_idx, "up", k0, self.vector_length)) or 0)

                # gate × up: PBI runtime loop, one row of mlp_elements per iter (gpr_seq_len trips).
                self.eltwise_core_dram(
                    M=seq_len, N=kl,
                    dram_a=self.LAYER0_MLP_GATE_DRAM + plane,
                    dram_b=self.LAYER0_MLP_UP_DRAM + plane,
                    dram_out=self.LAYER0_MLP_MULT_DRAM + plane,
                    mode=UE_MODE.ELTWISE_MUL,
                    gpr_M_reg=self.gpr_seq_len,
                )

                # down_proj over this K-slice (the whole K on a full bank)
                total_flops += (self.matmat_mul_core(M=seq_len, K=kl, N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM + plane,
                    OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM if j == 0 else self.LAYER0_MLP_DOWN_PART_DRAM,
                    gpr_M_reg=self.gpr_seq_len, **self._b_down_slice(layer_idx, k0)) or 0)
                if j:
                    self.eltwise_core_dram(
                        M=seq_len, N=self.vector_length,
                        dram_a=self.LAYER0_MLP_DOWN_DRAM,
                        dram_b=self.LAYER0_MLP_DOWN_PART_DRAM,
                        dram_out=self.LAYER0_MLP_DOWN_DRAM,
                        mode=UE_MODE.ELTWISE_ADD,
                        gpr_M_reg=self.gpr_seq_len,
                    )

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
        # HALT ends the prefill program (attention is inline, no trailing subroutine).
        self.generate_instruction_halt()
        return total_flops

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

        # Zero the intermediate buffers that the prefill scatter loop reads at
        # ``template_seq_len`` rows. With ``gpr_M_reg=gpr_seq_len``, ops compute only
        # ``actual_seq_len`` rows but the static-unrolled scatter still iterates
        # ``template_seq_len`` rows, so slots [actual_seq_len..template_seq_len) would
        # otherwise pick up stale DRAM (potentially NaN bits from prior runs) and
        # propagate NaN through K/V cache → attention → all layers.
        ahd = self.actual_head_dim
        nkvh = self.num_kv_heads
        qpkv = self.group_size
        template = self.PREFILL_MAX_SEQ_LEN
        # K_NORM, Q_NORM, V_PROJ_TEMP are sized for MAX_CONTEXT_SIZE × per_token_K/Q
        # but only the first `template * (nkvh|nkvh*qpkv)` rows are read by the scatter.
        # Zero those leading regions to defeat stale-NaN.
        zero_kvq = torch.zeros(template * nkvh * qpkv * ahd, dtype=torch.bfloat16)
        self.dma_to_accelerator_memory(self.LAYER0_K_NORM_DRAM, zero_kvq[: template * nkvh * ahd])
        self.dma_to_accelerator_memory(self.LAYER0_Q_NORM_DRAM, zero_kvq[: template * nkvh * qpkv * ahd])
        self.dma_to_accelerator_memory(self.LAYER0_V_PROJ_TEMP, zero_kvq[: template * nkvh * ahd])

        # DMA inputs: embedding (actual_seq_len rows) and bias mask.
        embedding_tensor = self.get_embedding_for_tokens(prefill_seq)
        self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
        bias_one_group = torch.full((aligned_seq_len, aligned_seq_len), float("-inf"), dtype=torch.bfloat16)
        valid_mask = torch.tril(torch.ones(aligned_seq_len, aligned_seq_len, dtype=torch.bool), diagonal=0) if not self.causal_mask_upper else torch.triu(torch.ones(aligned_seq_len, aligned_seq_len, dtype=torch.bool), diagonal=0)
        bias_one_group.masked_fill_(valid_mask, 0.0)
        bias_one_group[:, q_seq_len:] = float("-inf")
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
        if self._sched is not None:
            if actual_seq_len != self._prefill_mc_seq_len:
                raise ValueError(f"the multi-engine prefill was compiled for "
                                 f"{self._prefill_mc_seq_len} rows, this prompt has {actual_seq_len}")
            self._mc_start_workers(self._prefill_worker_addrs)   # workers before the primary
        self._report_prefill_hw_us, _ = self.program_execute(preamble_addr, timeout=120.0, flops=gflops)
        if self._sched is not None:
            self._mc_wait_workers(120.0)

    def _emit_decoder_program(self, layer_size: int, sched=None) -> int:
        """Emit ONE decode-position-agnostic decoder program.

        Caller wraps this in start_capture()/stop_capture(). The emitted program
        ends with a halt so it can be jumped to via a runtime preamble that
        primes gpr_aligned_seq_len (64-aligned KV context length). gpr_seq_len is
        primed once by the prefill preamble and auto-incremented at the end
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

        # Two locals survive across the layer loop:
        #   gpr_one          (5) — gpr_M_reg for M=1 matmul/norm ops
        #   gpr_rope_cos_abs (6) — absolute cos-base addr for this step's rope; reused
        #                         across all rope_hf_core calls in all layers
        # unified_attention_core allocates its scratch GPRs above these (from counter 7)
        # and releases them before returning.
        self._isa_reg_counter = 5
        gpr_one          = self.alloc_isa_reg()
        gpr_rope_cos_abs = self.alloc_isa_reg()
        self.generate_instruction_add_set(gpr_one, 1)
        if sched is not None:
            # Each engine's own M = 1 register (dequantizing matmat_mul_core for K > 8192),
            # allocated after begin_program(), which reset the workers' counters.
            self._mc_ones = [gpr_one]
            for w in sched.workers:
                r = w.alloc_isa_reg()
                w.generate_instruction_add_set(r, 1)
                self._mc_ones.append(r)
        # gpr_rope_cos_abs = ROPE_LOCAL_BASE + gpr_seq_len * rope_row_bytes (word address)
        self.generate_instruction_reg_mul_imm(
            gpr_rope_cos_abs, self.gpr_seq_len, ue_35bit_addr_shifter(rope_row_bytes))
        self.generate_instruction_add_imm(
            gpr_rope_cos_abs, ue_35bit_addr_shifter(ROPE_WEIGHT_ADDR), gpr_rope_cos_abs)

        total_flops = 0
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        for layer_idx in range(layer_size):
            layer_off = layer_idx * LAYER_WEIGHT_SIZE
            if layer_idx != 0:
                self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_OUTPUT_DRAM, sram_address=sram(0x10000), element_size=self.vector_length)
                self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_INPUT_DRAM, element_size=self.vector_length)

            # Pre-norm — M=1 via gpr_one
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_INPUT_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                          gpr_M_reg=gpr_one) or 0)

            # Q, K, V projections — fused for IF4 layers, unfused for L35 bf16 (see Trick 7).
            self._mc_group_begin()      # one round on --engines > 1; no-op on one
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
            self._mc_group_end()

            # QK RMSNorm: M is a compile-time constant (nkvh for K, nkvh*qpkv for Q).
            # Pass static M; no gpr_M_reg needed.
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=nkvh, N=ahd, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off) or 0)
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=nkvh * qpkv, N=ahd, A_DRAM_ADDR=self.LAYER0_Q_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_Q_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off) or 0)

            # RoPE per head — use base-class rope_hf_core with gr_weight_dram (single GPR
            # holding absolute cos-base address). gpr_rope_cos_abs was primed once at the
            # start of the bin (= ROPE_LOCAL + gpr_seq_len * rope_row_bytes).
            for kv_h in range(nkvh):
                total_flops += user_dma_core.UnifiedEngine.rope_hf_core_decode(self,
                    N=ahd,
                    input_dram_addr=self.LAYER0_K_NORM_DRAM + kv_h * ahd * bpe,
                    output_dram_addr=self.LAYER0_K_NORM_DRAM + kv_h * ahd * bpe,
                    cos_dram_addr=ROPE_WEIGHT_ADDR,
                    gr_weight_dram=gpr_rope_cos_abs)
            for q_h in range(nkvh * qpkv):
                total_flops += user_dma_core.UnifiedEngine.rope_hf_core_decode(self,
                    N=ahd,
                    input_dram_addr=self.LAYER0_Q_NORM_DRAM + q_h * ahd * bpe,
                    output_dram_addr=self.LAYER0_Q_NORM_DRAM + q_h * ahd * bpe,
                    cos_dram_addr=ROPE_WEIGHT_ADDR,
                    gr_weight_dram=gpr_rope_cos_abs)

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
                self.generate_instruction_reg_mul_imm(
                    self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(ahd * bpe))
                self.generate_instruction_add_imm(
                    self.TMP_REG, ue_35bit_addr_shifter(k_cache_base), self.TMP_REG)
                self.sram_to_accelerator_memory(
                    sram_address=sram(0x10000), accelerator_dram_address=0,
                    element_size=ahd, general_reg_src=self.TMP_REG)

                # V cache write
                self.accelerator_memory_to_sram(self.LAYER0_V_PROJ_TEMP + kv_h * ahd * bpe, sram(0x20000), ahd)
                self.generate_instruction_reg_mul_imm(
                    self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(ahd * bpe))
                self.generate_instruction_add_imm(
                    self.TMP_REG, ue_35bit_addr_shifter(v_cache_base), self.TMP_REG)
                self.sram_to_accelerator_memory(
                    sram_address=sram(0x20000), accelerator_dram_address=0,
                    element_size=ahd, general_reg_src=self.TMP_REG)

                # Gather this KV head's Q group (qpkv contiguous head_dim rows) into FLASH_Q.
                for q in range(qpkv):
                    q_src = self.LAYER0_Q_NORM_DRAM + (kv_h * qpkv + q) * ahd * bpe
                    flash_q_addr = self.LAYER0_FLASH_Q_DRAM + q * ahd * bpe
                    self.accelerator_memory_to_sram(q_src, sram(0x30000), ahd)
                    self.sram_to_accelerator_memory(sram(0x30000), flash_q_addr, ahd)

                total_flops += (self.unified_attention_core(softmax_epsilon=self.softmax_epsilon,
                    batch=qpkv,
                    aligned_seq_len=decoder_aligned_seq_len,
                    head_dim=ahd,
                    Q_DRAM_ADDR=self.LAYER0_FLASH_Q_DRAM,
                    K_DRAM_ADDR=k_cache_base,
                    V_DRAM_ADDR=v_cache_base,
                    BIAS_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_OUT_HEAD_DRAM,
                    SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                    IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                    gpr_aligned_seq_len_reg=self.gpr_aligned_seq_len,
                ) or 0)
                # Copy per-head output FLASH_OUT_HEAD → FLASH_OUTPUT[kv_h slot].
                self.accelerator_memory_to_sram(self.LAYER0_FLASH_OUT_HEAD_DRAM, sram(0x40000), qpkv * ahd)
                self.sram_to_accelerator_memory(
                    sram(0x40000), self.LAYER0_FLASH_OUTPUT_DRAM + kv_h * qpkv * ahd * bpe, qpkv * ahd)

            # o_proj
            total_flops += self._decode_matmul(layer_idx, "o",
                M=1, K=hd * qpkv, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                gpr_M_reg=gpr_one)

            # Qwen3: no post-attention norm; residual direct on o_proj output
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_INPUT_DRAM, sram_address=sram(0x10000), element_size=self.vector_length)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, sram_address=sram(0x90000), element_size=self.vector_length)
            self.eltwise_add_core(vector_A_sram_start_addr=sram(0x10000), vector_B_sram_start_addr=sram(0x90000), vector_C_sram_wb_addr=sram(0x10000), element_size=self.vector_length)
            self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, element_size=self.vector_length)

            # Qwen3: post_attention_layernorm IS the pre-FFN norm
            total_flops += (self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off,
                          gpr_M_reg=gpr_one) or 0)

            # MLP: SwiGLU
            self._mc_group_begin()      # one round on --engines > 1; no-op on one
            total_flops += self._decode_matmul(layer_idx, "gate",
                M=1, K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM,
                silu_enable=True, gpr_M_reg=gpr_one)
            total_flops += self._decode_matmul(layer_idx, "up",
                M=1, K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM,
                gpr_M_reg=gpr_one)
            self._mc_group_end()

            # gate x up (M=1: mlp_elements fits in SRAM in one shot)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_GATE_DRAM, sram_address=sram(0x10000), element_size=self.mlp_elements)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_UP_DRAM, sram_address=sram(0x90000), element_size=self.mlp_elements)
            self.eltwise_mul_core(vector_A_sram_start_addr=sram(0x10000), vector_B_sram_start_addr=sram(0x90000), vector_C_sram_wb_addr=sram(0x10000), element_size=self.mlp_elements)
            self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_MLP_MULT_DRAM, element_size=self.mlp_elements)

            # down_proj: one call over K=9728 on a full bank (dequantizing
            # matmat_mul_core, K > 8192); on a reduced bank one call per K-slice of the
            # repacked weight (same kernel), partials add-reduced into MLP_DOWN.
            down_slices = self._down_k_slices()
            if len(down_slices) == 1:
                total_flops += self._decode_matmul(layer_idx, "down",
                    M=1, K=self.mlp_elements, N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                    gpr_M_reg=gpr_one)
            else:
                self._mc_group_begin()      # the slices write separate outputs: one round
                for j, (k0, kl) in enumerate(down_slices):
                    total_flops += self._decode_matmul(layer_idx, "down",
                        M=1, K=kl, N=self.vector_length,
                        A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM + k0 * bpe,
                        OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM if j == 0 else self.LAYER0_MLP_DOWN_PART_DRAM,
                        gpr_M_reg=gpr_one, b=self._b_down_slice(layer_idx, k0), dequant=True)
                self._mc_group_end()
                assert len(down_slices) == 2, "decode add-reduce expects two down partials"
                self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_DOWN_DRAM, sram_address=sram(0x10000), element_size=self.vector_length)
                self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_DOWN_PART_DRAM, sram_address=sram(0x90000), element_size=self.vector_length)
                self.eltwise_add_core(vector_A_sram_start_addr=sram(0x10000), vector_B_sram_start_addr=sram(0x90000), vector_C_sram_wb_addr=sram(0x10000), element_size=self.vector_length)
                self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_MLP_DOWN_DRAM, element_size=self.vector_length)

            # Qwen3: no post-FFN norm; residual direct on down_proj output
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, sram_address=sram(0x10000), element_size=self.vector_length)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_DOWN_DRAM, sram_address=sram(0x90000), element_size=self.vector_length)
            self.eltwise_add_core(vector_A_sram_start_addr=sram(0x10000), vector_B_sram_start_addr=sram(0x90000), vector_C_sram_wb_addr=sram(0x10000), element_size=self.vector_length)
            self.sram_to_accelerator_memory(sram_address=sram(0x10000), accelerator_dram_address=self.LAYER0_OUTPUT_DRAM, element_size=self.vector_length)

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
            if sched is not None:
                # Column-sharded LM head: each engine's argmax register indexes ITS block,
                # so the logits are written back for the host's global_argmax compare.
                self._mc_round([self._mc_op(
                    self._dec_lm_shard, 0, self.vector_length, self.OUTPUT_NORM_DRAM, self.LOGITS_DRAM,
                    dict(C_DRAM_ADDR=self.PENALTY_BIAS_DRAM, bias_mode="broadcast_N",
                         write_back_disable=False))])
                total_flops += 2 * self.vector_length * self.EMBEDDING_ELEMENTS
            else:
                total_flops += (self.matmat_mul_core(M=1, K=self.vector_length, N=self.EMBEDDING_ELEMENTS,
                    A_DRAM_ADDR=self.OUTPUT_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_QUANT, OUTPUT_DRAM_ADDR=self.LOGITS_DRAM,
                    is_B_quantized=True, data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_SCALE, gpr_M_reg=gpr_one,
                    C_DRAM_ADDR=self.PENALTY_BIAS_DRAM, bias_mode="broadcast_N",
                    write_back_disable=True) or 0)

        # Advance gpr_seq_len for next decode step (matches gemma3 convention).
        # Host preamble primes only gpr_aligned_seq_len between steps; gpr_seq_len carries
        # across via this in-bin increment.
        self.generate_instruction_add_inc(self.gpr_seq_len)

        # End-of-program halt so the runtime preamble's JUMP_ABS returns control after
        # execute (attention is inline, no trailing subroutine).
        self.generate_instruction_halt()
        return total_flops

    def compile_instructions(self, layer_size: int | None = None, run_from_bin: bool = False,
                             seq_len: int | None = None) -> dict:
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
        if self._sched is not None:
            if run_from_bin:
                sys.exit("ERROR: --run-from-bin replays single-engine programs only; "
                         f"it cannot run at --engines {self.num_engines}.")
            return self._compile_instructions_mc(layer_size, seq_len)

        paths_cfg = self._cfg.get("paths", {})
        bin_rel  = paths_cfg.get("instruction_bin",  "qwen3_4b_bin/programs.bin")
        meta_rel = paths_cfg.get("instruction_meta", "qwen3_4b_bin/programs.json")
        bin_path  = os.path.join(self.script_dir, bin_rel)
        meta_path = os.path.join(self.script_dir, meta_rel)

        # The decode LM head is uniform now: write_back_disable=True + the penalty C bias
        # (PENALTY_BIAS_DRAM). Penalty vs --pure-greedy differ only in the runtime bias
        # buffer contents, NOT in the instructions, so one bin serves both. The cache is
        # keyed on this signature so a stale bin from the older sampling/greedy builds is
        # detected and recompiled.
        lm_head_sig = "penalty_bias_argmax"

        # Cache short-circuit: reuse the on-disk bin only if it exists AND was compiled
        # with the same LM-head signature. Identity-matrix DMAs happen in weight_init at
        # fixed addresses every invocation, so loading the bin off disk is otherwise
        # sufficient. A bin from an older build (missing/different key) is recompiled.
        bin_cached = os.path.exists(bin_path) and os.path.exists(meta_path)
        if run_from_bin:
            if not bin_cached:
                sys.exit(f"ERROR: --run-from-bin: {bin_path} (+ .json) not found; "
                         "run without --run-from-bin to compile it.")
            with open(meta_path, "r") as f:
                meta = json.load(f)
            if meta.get("num_engines", 1) != 1:
                sys.exit(f"ERROR: --run-from-bin: {bin_path} is a {meta['num_engines']}-engine image; "
                         "run without --run-from-bin to compile it.")
            if meta.get("lm_head_sig") == lm_head_sig:
                print(f"compile_instructions: cache hit, skipping compile ({bin_path}).")
                return meta
            sys.exit(f"ERROR: --run-from-bin: cached bin LM-head sig "
                     f"({meta.get('lm_head_sig')}) != this run ({lm_head_sig}); run without --run-from-bin.")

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
        prefill_flops = self._emit_prefill_program(seq_len=prefill_template_seq_len, layer_size=layer_size)
        prefill_program_size = (self.capture_count - prefill_count_at_start) * 32

        _original_print(f"  Compiling decoder ({layer_size} layers)...")
        decoder_count_at_start = self.capture_count
        decoder_flops = self._emit_decoder_program(layer_size=layer_size)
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
            "num_engines":                  1,
        }
        with open(bin_path, "wb") as f:
            f.write(all_bytes)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Instruction bin written: {bin_path} ({len(all_bytes)} bytes; "
              f"prefill {prefill_program_size} B + decoder {decoder_program_size} B)")
        self.clear_capture_buffer()
        return meta

    def _compile_instructions_mc(self, layer_size: int, seq_len: int | None) -> dict:
        """--engines > 1: the prefill program for exactly `seq_len` rows and the decoder,
        each with its worker programs, written straight to program DRAM. No program
        image is written to disk: its rendezvous rounds only work with the worker
        programs, which live in the private windows."""
        if seq_len is None or not 1 <= seq_len <= self.PREFILL_MAX_SEQ_LEN:
            raise ValueError(f"multi-engine prefill is compiled for the prompt's length: "
                             f"pass 1 <= seq_len <= {self.PREFILL_MAX_SEQ_LEN}, got {seq_len}")
        self._ensure_decode_shards()
        sched = self._sched
        global _SILENT_MODE
        _SILENT_MODE = True
        self.clear_inst_id()
        self.start_capture()
        instruction_base_addr = self.get_program_dram_addr()
        try:
            _original_print(f"  Compiling prefill ({seq_len} rows over {self.num_engines} engines, "
                            f"{layer_size} layers)...")
            sched.begin_program()
            c0 = self.capture_count
            prefill_flops = self._emit_prefill_program(seq_len=seq_len, layer_size=layer_size, sched=sched)
            prefill_program_size = (self.capture_count - c0) * 32
            self._prefill_worker_addrs = self._mc_finalize("prefill")
            _original_print(f"  Compiling decoder ({layer_size} layers, {self.num_engines} engines)...")
            sched.begin_program()
            c1 = self.capture_count
            decoder_flops = self._emit_decoder_program(layer_size=layer_size, sched=sched)
            decoder_program_size = (self.capture_count - c1) * 32
            self._decoder_worker_addrs = self._mc_finalize("decode")
            self.stop_capture()
        except BaseException:
            sched.abort_program()
            if self.is_capture_on:
                self.stop_capture()
            self.clear_capture_buffer()
            raise
        finally:
            _SILENT_MODE = False
        size = self.get_capture_instruction_size_bytes()
        self.write_captured_instructions_to_dram(instruction_base_addr)
        self.allocate_program_dram(size)
        self.clear_capture_buffer()
        end = self.get_program_dram_addr()
        assert end <= self.DRAM_END, f"program end 0x{end:X} is past the model map end 0x{self.DRAM_END:X}"
        self._prefill_mc_seq_len = seq_len
        print(f"Instructions written to program DRAM 0x{instruction_base_addr:X} ({size} bytes; "
              f"prefill {prefill_program_size} B + decoder {decoder_program_size} B, primary)")
        return {
            "instruction_base_addr":        f"0x{instruction_base_addr:X}",
            "instruction_total_size":       size,
            "prefill_template_seq_len":     seq_len,
            "prefill_program_start_addr":   f"0x{instruction_base_addr:X}",
            "prefill_program_size":         prefill_program_size,
            "prefill_template_flops":       prefill_flops,
            "decoder_program_start_addr":   f"0x{instruction_base_addr + prefill_program_size:X}",
            "decoder_program_size":         decoder_program_size,
            "decoder_total_flops":          decoder_flops,
            "lm_head_sig":                  "penalty_bias_argmax",
            "num_engines":                  self.num_engines,
            "in_dram":                      True,
        }

    def run_decoder(self, decoder_program_addr: int, preamble_addr: int,
                    token_id: int, gflops_per_token: int | None = None) -> dict:
        """Run decode loop via dynamic-PBI runtime preamble.

        Each step emits a small preamble at ``preamble_addr`` that primes
        gpr_aligned_seq_len (64-aligned KV context length), then jump_abs's into
        the cached decoder program. gpr_seq_len carries across steps via the in-bin
        ADD_INC. Same preamble slot is overwritten per token.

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
        # Optional cap on generated tokens (--max-new-tokens).
        _limit = getattr(self, "max_new_tokens", None)
        if _limit:
            max_seq_len = min(max_seq_len, self.seq_len + int(_limit))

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

            embedding_tensor = self.get_embedding_for_tokens([token_id])
            self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
            # unified_attention_core uses full-matrix bias, one row per Q head in
            # the KV group. Mask positions past the live context so stale cache rows
            # never enter softmax.
            bias_host = torch.full((1, aligned_ctx), float("-inf"), dtype=torch.bfloat16)
            bias_host[0, :new_ctx_len] = 0.0
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias_host.repeat(self.group_size, 1))

            # Decode preamble: prime gpr_aligned_seq_len only; gpr_seq_len is carried over
            # from prefill (or previous decode step) via the in-bin ADD_INC.
            self.clear_inst_id()
            self.start_capture()
            self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned_ctx)
            self.generate_instruction_jump_abs(ue_35bit_addr_shifter(decoder_program_addr))
            self.stop_capture()
            self.write_captured_instructions_to_dram(preamble_addr)
            self.clear_capture_buffer()

            # Refresh the per-vocab penalty bias (this step's LM-head matmul C term) once
            # past the gate, BEFORE execute, so the HW argmax of (logits + bias) returns the
            # penalized token directly. One full-buffer DMA per step.
            if _fpga_penalty and (len(self._generated_tokens) - _prompt_len) > _greedy_until:
                self._write_penalty_bias(self._generated_tokens)

            if self._sched is not None:
                self._mc_start_workers(self._decoder_worker_addrs)   # workers before the primary
            _step_hw_us, _ = self.program_execute(preamble_addr, timeout=10.0, flops=gflops_per_token)
            if self._sched is not None:
                self._mc_wait_workers(10.0)
            self._report_decode_lats_us.append(_step_hw_us)
            # Read the HW argmax register — the LM-head matmul already added the penalty bias
            # on chip, so this is the penalized (or pure-greedy) token. No host logit readback.
            # Sharded LM head: each engine's argmax is local to its column block; compare
            # the N candidates' (logit + bias) values read back from LOGITS_DRAM.
            token_id = (self._sched.global_argmax(self._dec_lm_shard, self.LOGITS_DRAM)
                        if self._sched is not None else self.get_arg_max_index())
            self._generated_tokens.append(token_id)
            token_char = self.tokenizer.decode([token_id])
            _SILENT_MODE = False
            self.seq_len += 1
            if token_id in _qwen3_stop_tokens:
                if _use_status:
                    _status_teardown()
                print(f"\nStop token {token_id} reached.")
                break
            self._report_decoded_chars.append(token_char)
            print(token_char, end="", flush=True)
            if _use_status:
                _status_update()
        else:
            if _use_status:
                _status_teardown()
        return self.seq_len

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Qwen3-4B prefill + decode on accelerator.")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt: tokenizer encodes this to prefill_seq (overrides default)")
    parser.add_argument("--local-weights", action="store_true", help="Use qwen3_4b_bin/full_model_weights.bin instead of generated params.bin")
    parser.add_argument('--dev', type=str, default='xdma0',
                        help='DMA device name (e.g., xdma0, xdma1). Default: xdma0')
    parser.add_argument('--device', type=str, default='kintex7',
                        help='FPGA board profile (kintex7, rk, puzhi, bittware, bittware_256, alveo, efinix).')
    # Decode is deterministic, on-FPGA only: token selection is always the HW argmax of
    # (logits + penalty bias). No host sampling (temperature/top-k/top-p/multinomial) — the
    # repetition penalty is folded into the LM-head matmul bias (notes_repetition_penalty_fpga_bias.md).
    parser.add_argument('--pure-greedy', action='store_true',
                        help='Disable the on-FPGA repetition penalty — plain greedy decode '
                             '(the penalty bias stays all-zero). Penalty is ENABLED by default.')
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
    parser.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=None, metavar="N",
                        help="Stop decoding after N generated tokens (default: run to the stop token or the context).")
    parser.add_argument('--run-from-bin', action='store_true',
                        help='Skip compiling and load the cached program image; error if it is missing '
                             'or does not match. Default: recompile every run.')
    parser.add_argument("--engines", default="1",
                        help="engines to run on: N or 'max' (every engine HW_INFO reports). Default 1 = "
                             "the original single-engine programs. N > 1 row-shards prefill and "
                             "column-shards the decode projections + LM head")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.local_weights:
        weights_bin_rel = "qwen3_4b_bin/full_model_weights.bin"
    else:
        weights_bin_rel = "qwen3_4b_bin/params.bin"
        weights_bin_full = os.path.join(script_dir, weights_bin_rel)
        if not os.path.exists(weights_bin_full):
            weight_bin_generate(script_dir=script_dir, output_path=weights_bin_full)

    set_dma_device("efinix" if args.device == "efinix" else args.dev)
    global DMA_DEVICE_H2C, DMA_DEVICE_C2H, DMA_DEVICE_USER
    DMA_DEVICE_H2C = user_dma_core.DMA_DEVICE_H2C
    DMA_DEVICE_C2H = user_dma_core.DMA_DEVICE_C2H
    DMA_DEVICE_USER = user_dma_core.DMA_DEVICE_USER
    user_dma_core.configure_clock_from_hardware()
    engines = _resolve_engines(args.engines, is_efinix=(args.device == "efinix"))
    if engines > 1 and args.run_from_bin:
        sys.exit(f"ERROR: --run-from-bin replays single-engine programs only; no worker programs "
                 f"are saved, so it cannot run at --engines {engines} (drop one of the two).")
    if engines > 1:
        reset_engine_queues(engines)            # clear queues a previous run left busy
        _original_print(f"  engines: {engines} of {user_dma_core.ANDROMEDA_CORE_COUNT}")

    ue = Qwen3_4b_UnifiedEngine(script_dir=script_dir, weights_bin=weights_bin_rel, num_engines=engines)
    ue.max_new_tokens = args.max_new_tokens
    cfg = _load_config(script_dir)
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
    ue._generated_tokens = list(prefill_seq)   # seed the penalty window with the prompt
    if ue.fpga_penalty:
        print(f"On-FPGA penalty: alpha={ue.pen_alpha} cap={ue.pen_cap} "
              f"rep_window={ue.rep_window} greedy_until={ue.greedy_until}")
    else:
        print("Pure greedy (on-FPGA penalty disabled).")

    print("\n--- Compiling unified instruction bin (1 prefill + 1 decoder, dynamic PBI) ---")
    timer = time.perf_counter()
    inst_meta = ue.compile_instructions(run_from_bin=args.run_from_bin, seq_len=len(prefill_seq) - 1)
    print(f"  compile_instructions done in {time.perf_counter() - timer:.2f}s")

    paths_cfg = cfg.get("paths", {})
    inst_bin_path = os.path.join(script_dir, paths_cfg.get("instruction_bin",
                                  "qwen3_4b_bin/programs.bin"))
    if not inst_meta.get("in_dram"):            # --engines > 1 compiles straight into DRAM
        base_addr, _ = ue.load_program_instructions_from_file(inst_bin_path)
    # Reserve a slot AFTER the loaded bin for the runtime preamble. Prefill preamble
    # is 4 instructions (3 ADD_SET + JUMP_ABS) = 128 B; decode preamble is 2 instructions
    # (ADD_SET gpr_aligned_seq_len + JUMP_ABS) and overwrites the same slot.
    preamble_addr = ue.get_program_dram_addr()
    ue.allocate_program_dram(128)

    prefill_program_addr = _parse_offset(inst_meta["prefill_program_start_addr"])
    decoder_program_addr = _parse_offset(inst_meta["decoder_program_start_addr"])
    decoder_total_flops  = inst_meta["decoder_total_flops"]

    actual_seq_len = len(prefill_seq) - 1
    # FLOPs for the rows that really run (see _prefill_flops / _decode_flops).
    gflops_prefill = _prefill_flops(ue, inst_meta, actual_seq_len, pre_scaled=False)
    decoder_total_flops = _decode_flops(ue, inst_meta, actual_seq_len + 1, 1, pre_scaled=False)[0]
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
    print("Qwen3-4B test ends.")

    # One-line structured result for model_auto_test.py. HW seconds are the device latency
    # counter read by program_execute(); FLOPs are the compile-time counts from the program
    # meta (the ones the "Report FLOPS" lines use): prefill rescaled to the real seq_len,
    # decode = per-token count x decode steps.
    _dec_lats_us = getattr(ue, "_report_decode_lats_us", [])
    _dec_hw_us = sum(_dec_lats_us)
    _pf_hw_us = getattr(ue, "_report_prefill_hw_us", None)
    _original_print("TEST_RESULT: " + json.dumps({
        "decoded_text": "".join(getattr(ue, "_report_decoded_chars", [])),
        "generated_token_ids": [int(t) for t in ue._generated_tokens[len(prefill_seq):]],
        "system_prompt": system_prompt,
        "prefill_speed_tok_s": round(actual_seq_len / latency_prefill, 2) if latency_prefill > 0 else None,
        "decode_speed_tok_s": round(decoded_tokens / latency_decoder, 2) if latency_decoder > 0 else None,
        "prefill_size_kb": round(inst_meta["prefill_program_size"] / 1024, 1) if "prefill_program_size" in inst_meta else None,
        "decoder_size_kb": round(inst_meta["decoder_program_size"] / 1024, 1) if "decoder_program_size" in inst_meta else None,
        "prefill_hw_ms": _pf_hw_us / 1e3 if _pf_hw_us is not None else None,
        "decode_first_hw_ms": _dec_lats_us[0] / 1e3 if _dec_lats_us else None,
        "decode_avg_hw_ms": _dec_hw_us / len(_dec_lats_us) / 1e3 if _dec_lats_us else None,
        # + on --engines > 1 the decode shards in the private windows (each engine's
        # contiguous block from its window base; includes the workers' constant blocks)
        "dram_weight_regions": _weight_dram_no_rope(ue) + (
            [[int(_r.weight_base), int(_r.weight_base + _u)]
             for _r, _u in zip(ue.mc_arena.regions, ue.mc_arena.usage()) if _u]
            if ue.mc_arena is not None else []),
        # decode_first_tok_s: HW-latency rate of the first decode step;
        # decode_avg_tok_s: wall-clock average over the loop (the "speed:" printed above).
        **_shared_report(
            user_prompt, ue.num_engines,
            [("prefill", _pf_hw_us / 1e6 if _pf_hw_us is not None else None, gflops_prefill / 1e9),
             ("decode", _dec_hw_us / 1e6,
              sum(_decode_flops(ue, inst_meta, actual_seq_len + 1, len(_dec_lats_us), pre_scaled=False)) / 1e9)],
            prefill_tokens=actual_seq_len, decoded_tokens=len(_dec_lats_us),
            decode_first_tok_s=(1e6 / _dec_lats_us[0]) if (_dec_lats_us and _dec_lats_us[0]) else None,
            decode_avg_tok_s=(decoded_tokens / latency_decoder) if (_dec_lats_us and latency_decoder > 0) else None),
    }, ensure_ascii=False))

if __name__ == "__main__":
    main()
