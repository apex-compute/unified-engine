#!/usr/bin/env python3
"""
Gemma3 inference on accelerator: prefill + decode.

  - Config from gemma3_config.json; weights from a single bin (see below).
  - A single prefill program plus a single decoder program are compiled into ONE combined
    instruction image plus a metadata sidecar (per-stage start addresses, sizes, FLOPs). Both are
    runtime-generated tmp artifacts inside gemma3_bin/, with relative paths declared in
    gemma3_config.json (paths.instruction_bin / instruction_meta). The bin is tied to the prompt
    length used at compile time and is recompiled per run.
  - Run phase loads the combined bin once into program DRAM, executes the single prefill
    program, then dispatches per-token decoder programs by start address.

Weights:
  - Default: gemma3_bin/weights_gemma3_hf.bin (generated from HF model if missing).
  - --local-weights: use gemma3_bin/full_model_weights.bin instead.

Usage:
  python gemma3_test.py
  python gemma3_test.py --prompt "your prompt"
  python gemma3_test.py --dev xdma0
  python gemma3_test.py --local-weights

``--dev`` is the DMA device name (e.g. ``xdma0``); AXI width, clock, DRAM size, and core count come from HW_INFO.

Fixed layout: gemma3_test.py, gemma3_numeric.py, *.json, and gemma3_bin/ live in the same folder.
  user_dma_core.py is two folders up (models/../..); that grandparent is added to sys.path.
"""

import gc
import hashlib
import json
import os
import re
import sys

# This file's folder: gemma3_bin/, *.json live here. user_dma_core is two folders up (models/../..).
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))

import torch
import time
# pcie_utils imports (run from andromeda/pcie_utils or with PYTHONPATH)
from models.engine_geometry import fixed_64_lane_driver
user_dma_core = fixed_64_lane_driver(model='Gemma3')
from user_dma_core import DMA_DEVICE_H2C, DRAM_INSTRUCTION_ADDR, INSTRUCTION_SIZE_BYTES, TYPE, UE_MODE, UE_VECTOR_SIZE, set_dma_device, ue_35bit_addr_shifter, calculate_snr
from user_dma_core import UnifiedEngine
from models.profile_report import (aggregate_checkpoints, annotate_execution,
                                   measurement, write_profile_markdown)

# Bank B follows 4096 BF16 rows; its byte base grows with the lane count.
URAM_B_SCRATCH = 4096 * UE_VECTOR_SIZE * 2 + 0x10000
from multi_engine_shard import (ALVEO_BOARD_CORES, ALVEO_U55C_BOARD_CORES,
                                KINTEX7_BOARD_CORES, KU5P_MODEL_WINDOW_BYTES,
                                KU5P_TWO_ENGINE_HW_INFO, MULTICORE_WINDOW_BYTES,
                                model_multicore_layout, multicore_arena_bytes,
                                require_multicore_dram)

# The board-aware layout keeps the original two-GiB model offsets together
# and places the private weight shards beside them: on the interleaved U50,
# U55C and Kintex-7 the shards follow one another from 0 and the model follows
# them (multi_engine_shard.model_multicore_layout). Unknown boards retain the
# historical layout policy below.
MULTI_CORE_MAX_ENGINES = 12
MULTI_CORE_FIXED_MAP_MIN_ENGINES = 8
MULTI_CORE_ENGINE_WINDOW_BYTES = MULTICORE_WINDOW_BYTES
MULTI_CORE_MODEL_BASE = 0x180000000
MULTI_CORE_DRAM_LIMIT = 0x200000000
MULTI_CORE_MODEL_REBASE = MULTI_CORE_MODEL_BASE - user_dma_core.DRAM_START_ADDR
MULTI_CORE_MODEL_SPAN = MULTI_CORE_DRAM_LIMIT - MULTI_CORE_MODEL_BASE
BOARD_MAP_PROFILES = {(KINTEX7_BOARD_CORES, 4), (ALVEO_BOARD_CORES, 8),
                      (ALVEO_U55C_BOARD_CORES, 16)}


def _board_multicore_map(num_engines: int):
    """Use the shared model-safe controller map, or None on an unknown board."""
    profile = (user_dma_core.ANDROMEDA_CORE_COUNT,
               user_dma_core.AVAILABLE_DRAM_SIZE_GB)
    span = MULTI_CORE_MODEL_SPAN
    if user_dma_core.hardware_profile_word(user_dma_core.HW_INFO_RAW) in KU5P_TWO_ENGINE_HW_INFO:
        # Keep the normal weights, tensors and ISA offsets. The remaining
        # 1408 MiB includes 128 MiB above the primary program base.
        span = (user_dma_core.AVAILABLE_DRAM_SIZE_GB << 30) - num_engines * KU5P_MODEL_WINDOW_BYTES
    elif profile not in BOARD_MAP_PROFILES:
        return None
    windows, base = model_multicore_layout(num_engines, model_bytes=span,
                                           preferred_model_base=MULTI_CORE_MODEL_BASE)
    return windows, base, span


# --- BROAD PRINT SUPPRESSION FOR LIBRARIES ---
import builtins

_original_print = builtins.print
_SILENT_MODE = False

# Compilation has exactly two modes, selected by ``use_pbi`` (``use_pbi = not self.legacy``):
#   * use_pbi=True  -> the dynamic path: ONE compiled layer body, hardware-looped ``layer_size``
#     times, with every dimension (matmul M/K/N) sourced from GPR registers and every DRAM base
#     computed at runtime from running per-layer offsets. Prefill and decode each have one such
#     folded body.
#   * use_pbi=False -> the legacy path: the layer body Python-unrolled ``layer_size`` times with
#     compile-time literal addresses and no GPR dimension registers.
# RoPE / DRAM-eltwise / RMS-norm always bake N (a model constant); only the matmul dims and the
# per-layer addresses are runtime GPRs. head_dim stays baked (its 1/sqrt(head_dim) attention scale
# rides gpr_attn_scale through arithmetic PBI field 11).

def quiet_print(*args, **kwargs):
    """Suppress prints when _SILENT_MODE is True; otherwise print normally."""
    if _SILENT_MODE:
        return
    _original_print(*args, **kwargs)

builtins.print = quiet_print
# ---------------------------------------------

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

# Codec lives in quant_schemas.py -- the single canonical HW-aligned implementation
# shared across all model templates. Parallels src/quantization/kv_quant_schemas.py
# (KV-cache schemas for SW simulation). Gemma3 calls the string-dispatched
# ``quantize`` directly so the codebook is config-driven; today's release uses "if4".
# To switch codebooks, change QUANT_PRECISION (``int4`` / ``fp4`` / ``if4``); to force
# a per-block variant within IF4, pass ``int_variant=True`` (uniform INT4) or ``False``
# (uniform FP4) to quantize().
from quant_lib import quantize

QUANT_PRECISION = "if4"

# --profile runs the decoder twice: once at the first decoded token (short KV) and once at this
# token position, so the tables show how a full-length KV cache shifts the attention step. It is
# a latency probe, not a decode — the KV cache below the position is never filled, so the logits
# of that second pass are meaningless. Clamped to the model's max_context_size.
LONG_DECODE_PROFILE_POS = 512

def weight_bin_generate(output_path: str | None = None, config_path: str | None = None) -> str:
    """Generate full_model_weights.bin from Hugging Face model per gemma3_config.json layout.

    Quantizable weights (Q/K/V/O projections, MLP up/gate/down, LM head) use
    IF4: per-K-block min-MSE selection between INT4 and FP4, dispatched on
    the FPGA via the bf16 scale's sign bit. Norms / embeddings stay BF16.

    Returns the path to the written file."""
    cfg = Gemma3_UnifiedEngine.load_config(config_path=config_path, script_dir=SCRIPT_DIR)
    weight_defs = cfg["_weight_defs"]
    paths = cfg["paths"]
    paths_full = os.path.join(SCRIPT_DIR, paths["weights_bin"])
    out_path = output_path or paths_full

    model, model_dir = _ensure_hf_model(SCRIPT_DIR, cfg)
    gamma_offset = cfg["special"]["rms_norm"]["gamma_offset"]
    emb_cfg = cfg["special"]["embedding"]
    token_embd_offset = _parse_offset(emb_cfg["token_embd_offset"])
    token_embd_size = _parse_offset(emb_cfg["token_embd_size"])
    LAYER_WEIGHT_SIZE = weight_defs["LAYER_WEIGHT_SIZE"]
    num_layers = cfg["file_info"]["num_layers"]
    head_dim = cfg["file_info"]["head_dim"]
    blk0_structure = cfg["layers"]["structure"]

    # Compute total file size: max(offset + size) over all regions (layer regions use last layer)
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
    embedding_scale = model.config.hidden_size ** 0.5
    emb_scaled = (embed.float() * embedding_scale).to(torch.bfloat16)
    raw_emb = user_dma_core.tensor_le_bytes(emb_scaled)
    write_at(token_embd_offset, raw_emb)

    # Layers
    for layer_idx in range(num_layers):
        layer = model.model.layers[layer_idx]
        attn = layer.self_attn
        gamma_in = (layer.input_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        q_w = attn.q_proj.weight.detach().cpu().to(torch.bfloat16)
        k_w = attn.k_proj.weight.detach().cpu().to(torch.bfloat16)
        v_w = attn.v_proj.weight.detach().cpu().to(torch.bfloat16)
        gamma_q = (attn.q_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)[:head_dim]
        gamma_k = (attn.k_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        o_w = attn.o_proj.weight.detach().cpu().to(torch.bfloat16)
        gamma_post = (layer.post_attention_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        gamma_ffn = (layer.pre_feedforward_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        gate_w = layer.mlp.gate_proj.weight.detach().cpu().to(torch.bfloat16)
        up_w = layer.mlp.up_proj.weight.detach().cpu().to(torch.bfloat16)
        down_w = layer.mlp.down_proj.weight.detach().cpu().to(torch.bfloat16)
        gamma_post_ffn = (layer.post_feedforward_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)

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
                data_bytes, scale_bytes = quantize(QUANT_PRECISION, tensor)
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

    # ROPE
    rope_cfg = cfg["special"]["rope"]
    theta = rope_cfg["theta"]
    local_base = rope_cfg["local_base"]
    num_positions = rope_cfg["num_positions"]
    D = head_dim // 2
    for _name, theta_val, off_key, sz_key in [
        ("ROPE_LOCAL", local_base, "ROPE_LOCAL", "ROPE_LOCAL_SIZE"),
        ("ROPE_GLOBAL", theta, "ROPE_GLOBAL", "ROPE_GLOBAL_SIZE"),
    ]:
        inv_freq = 1.0 / (theta_val ** (torch.arange(D, dtype=torch.float32) / D))
        pos = torch.arange(num_positions, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        cos_ = freqs.cos().to(torch.bfloat16)
        sin_ = freqs.sin().to(torch.bfloat16)
        rope_tensor = torch.cat([cos_, cos_, -sin_, sin_], dim=1)
        sz = weight_defs[sz_key]
        raw = (user_dma_core.tensor_le_bytes(rope_tensor) + b"\x00" * sz)[:sz]
        write_at(weight_defs[off_key], raw)

    # OUTPUT_NORM: Gemma3RMSNorm scales by (1 + w), like every per-layer norm above;
    # the hardware RMS norm multiplies by gamma as stored, so the offset is baked in here.
    out_norm = (model.model.norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
    sz = weight_defs["OUTPUT_NORM_WEIGHT_SIZE"]
    raw = (user_dma_core.tensor_le_bytes(out_norm) + b"\x00" * sz)[:sz]
    write_at(weight_defs["OUTPUT_NORM_WEIGHT"], raw)

    # LM_HEAD
    lm_head_w = model.lm_head.weight.detach().cpu().to(torch.bfloat16)
    scale_sz = weight_defs["LM_HEAD_WEIGHT_SCALE_SIZE"]
    data_sz = weight_defs["LM_HEAD_WEIGHT_DATA_SIZE"]
    data_bytes, scale_bytes = quantize(QUANT_PRECISION, lm_head_w)
    scale_padded = (scale_bytes + b"\x00" * scale_sz)[:scale_sz]
    data_padded = (data_bytes + b"\x00" * data_sz)[:data_sz]
    write_at(weight_defs["LM_HEAD_WEIGHT_SCALE"], scale_padded)
    write_at(weight_defs["LM_HEAD_WEIGHT_DATA"], data_padded)

    with open(out_path, "wb") as f:
        f.write(buf)
    print(f"Generated weights bin: {out_path} ({len(buf)} bytes)")
    return out_path

def _ensure_hf_model(script_dir: str, cfg: dict):
    """Ensure HF model is downloaded and loaded. Returns (model, model_dir). Single place for download + load."""
    model_dir = os.path.join(script_dir, cfg["paths"]["hf_model_dir"])
    hf_repo = cfg["paths"]["hf_model_repo"]
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        from huggingface_hub import snapshot_download
        _original_print(f"Downloading HF model {hf_repo} to {os.path.abspath(model_dir)} ...")
        snapshot_download(repo_id=hf_repo, local_dir=model_dir, local_dir_use_symlinks=False)
        _original_print("Download complete.")
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=None, trust_remote_code=True
    )
    return model, model_dir

# -----------------------------------------------------------------------------
# Gemma3 unified engine
# -----------------------------------------------------------------------------
class Gemma3_UnifiedEngine(UnifiedEngine):
    """UnifiedEngine with Gemma3 dims: loads config + weight bin; compile_prefill/compile_decoder;
    run_prefill/run_decoder (numeric checks in gemma3_numeric.py).
    """

    def __init__(self, script_dir: str | None = None, local_weights: bool = False, legacy: bool = False, matmatmul: bool = False, two_pass_prefill: bool = False, multi_core: int = 1, initialize_model: bool = True):
        self.multi_core = int(multi_core)
        if not 1 <= self.multi_core <= MULTI_CORE_MAX_ENGINES:
            raise ValueError(
                f"multi_core must be in [1, {MULTI_CORE_MAX_ENGINES}], "
                f"got {self.multi_core}")
        self._board_windows = None
        self._model_span = MULTI_CORE_MODEL_SPAN
        self._model_base = user_dma_core.DRAM_START_ADDR
        # Select by the hardware signature even when only two engines of an
        # Alveo board are active.
        if self.multi_core > 1:
            if user_dma_core.AVAILABLE_DRAM_SIZE_GB is None:
                user_dma_core.configure_clock_from_hardware()
            if self.multi_core > user_dma_core.ANDROMEDA_CORE_COUNT:
                raise ValueError(
                    f"multi_core={self.multi_core} exceeds the "
                    f"{user_dma_core.ANDROMEDA_CORE_COUNT} engines HW_INFO reports")
            board = _board_multicore_map(self.multi_core)
            if board is not None:
                self._board_windows, self._model_base, self._model_span = board
        self._use_multicore_dram_layout = (
            self._board_windows is not None
            or self.multi_core >= MULTI_CORE_FIXED_MAP_MIN_ENGINES)
        if self._use_multicore_dram_layout and self._board_windows is None:
            require_multicore_dram(self.multi_core, "Gemma3")
            self._model_base = MULTI_CORE_MODEL_BASE
        _rebase = self._model_base - user_dma_core.DRAM_START_ADDR
        super().__init__(
            BASE_ADDR=user_dma_core.UE_0_BASE_ADDR,
            params_dram_base=user_dma_core.DRAM_START_ADDR + _rebase,
            tensor_dram_base=user_dma_core.DRAM_ACTIVATION_ADDR + _rebase,
            program_dram_base=DRAM_INSTRUCTION_ADDR + _rebase,
        )
        # Decode sharding N-splits ONE quantized_matmat_core across engines. --legacy
        # (no PBI) and --two-pass-decoder (matmat_mul_core) are different decode kernels
        # with no sharded form, so multi-core forces the quantized/PBI path.
        if self.multi_core > 1:
            if legacy:
                raise ValueError("--multi-core requires the PBI decoder; drop --legacy")
            if matmatmul:
                raise ValueError("--multi-core shards quantized_matmat_core only; drop --two-pass-decoder")
        self.shard_group = None          # set by setup_multi_core() once HW_INFO is known
        self.sharded_mlp_gate = None
        self.sharded_mlp_up = None
        self.sharded_lm_head = None
        self.sharded_mlp_down = None
        self.sharded_attn_oproj = None
        self.sharded_q_proj = None
        self.sharded_k_proj = None
        self.sharded_v_proj = None
        self.legacy = legacy
        self.two_pass_prefill = two_pass_prefill
        self.matmatmul = matmatmul
        self.local_weights = local_weights
        self.script_dir = script_dir or SCRIPT_DIR
        self._cfg = self.load_config(script_dir=self.script_dir)
        self.weight_defs = self._cfg["_weight_defs"]

        fi = self._cfg["file_info"]
        model = self._cfg["model"]
        # HF config's RMSNorm epsilon, added as N * eps on the LALU RSQRT step; softmax adds a
        # small guard epsilon to sum(exp) (1 / (eps + sum)), so a fully masked row gives 0, not NaN.
        self.rms_norm_eps = float(model.get("rms_norm_eps", 1e-6))
        self.softmax_epsilon = 1e-6
        paths = self._cfg["paths"]

        self.vector_length = fi["hidden_size"]
        self.head_dim = fi["head_dim"]
        self.bytes_per_element = fi["bytes_per_element"]
        self.group_size = fi["group_size"]
        self.mlp_elements = fi["mlp_elements"]
        self.q_size = self.head_dim * self.group_size * self.bytes_per_element
        self.k_size = self.head_dim * self.bytes_per_element
        self.MAX_CONTEXT_SIZE = model["max_context_size"]
        self.PREFILL_CONTEXT_SIZE = model["prefill_context_size"]
        self.PREFILL_MAX_SEQ_LEN = int(model["prefill_max_seq_len"])
        self.LAYER_SIZE = fi["num_layers"]
        self.EMBEDDING_ELEMENTS = fi["embedding_vocab"]
        fixed = self._cfg.get("fixed_isa_regs", {})
        self.TMP_REG = fixed["TMP_REG"]
        # Fixed GPR indices (see ``fixed_isa_regs`` in gemma3_config.json):
        #   GPR_SEQ_LEN — current token position; multiplied at runtime to derive K/V/RoPE offsets.
        #   GPR_Q_SEQ_LEN — row count for PBI Q-head RMS outer loops.
        #   GPR_ALIGNED_SEQ_LEN — 64-aligned seq_len for dynamic attention (= ceil(seq_len/64)*64).
        self.gpr_seq_len = fixed["GPR_SEQ_LEN_REG"]
        self.gpr_q_seq_len = fixed["GPR_Q_SEQ_LEN_REG"]
        self.gpr_aligned_seq_len = fixed["GPR_ALIGNED_SEQ_LEN_REG"]
        # Dynamic GPR allocation must not use 1–4 (TMP, GPR_SEQ_LEN, GPR_Q_SEQ_LEN, GPR_ALIGNED_SEQ_LEN).
        self._isa_reg_counter = 5
        self.causal_mask_upper = False
        self._rope_global_layers = set(model["rope_global_layers"])
        self._end_of_turn_token_id = model["end_of_turn_token_id"]
        self._gamma_bin_offset = self._cfg["special"]["rms_norm"]["gamma_offset"]
        self.prefill_seq = None

        self._weights_bin_rel = "gemma3_bin/full_model_weights.bin" if local_weights else paths["weights_bin"]
        # Library callers can supply the existing packed embedding/weights without
        # loading a second full Hugging Face model or initializing hardware here.
        if not initialize_model:
            return
        self.weight_init()
        self.tensor_init()
        if self._use_multicore_dram_layout:
            if self.get_params_dram_addr() > self._tensor_dram_base:
                raise MemoryError(
                    f"Gemma3 params end at 0x{self.get_params_dram_addr():X}, "
                    f"crossing tensor base 0x{self._tensor_dram_base:X}")
            if self.get_tensor_dram_addr() > self._program_dram_base:
                raise MemoryError(
                    f"Gemma3 tensors end at 0x{self.get_tensor_dram_addr():X}, "
                    f"crossing program base 0x{self._program_dram_base:X}")

    def _check_model_region(self, kind: str, start: int, size: int,
                            lower: int, upper: int) -> None:
        if (self._use_multicore_dram_layout
                and (size < 0 or start < lower or start + size > upper)):
            raise MemoryError(
                f"Gemma3 {kind} range 0x{start:X}..0x{start + size:X} "
                f"leaves its model region 0x{lower:X}..0x{upper:X}")

    def allocate_params_dram(self, size_bytes: int, label=None,
                             align_bytes: int = 64) -> int:
        self._check_model_region(
            "params", self._align_up(self.get_params_dram_addr(), align_bytes),
            size_bytes, self._params_dram_base, self._tensor_dram_base)
        return super().allocate_params_dram(size_bytes, label, align_bytes)

    def allocate_tensor_dram(self, size_bytes: int, label=None,
                             align_bytes: int = 64) -> int:
        self._check_model_region(
            "tensor", self._align_up(self.get_tensor_dram_addr(), align_bytes),
            size_bytes, self._tensor_dram_base, self._program_dram_base)
        return super().allocate_tensor_dram(size_bytes, label, align_bytes)

    def allocate_program_dram(self, size_bytes: int, label=None,
                              align_bytes: int = 64) -> int:
        self._check_model_region(
            "program", self._align_up(self.get_program_dram_addr(), align_bytes),
            self._align_up(size_bytes, align_bytes), self._program_dram_base,
            self._model_base + self._model_span)
        return super().allocate_program_dram(size_bytes, label, align_bytes)

    def write_captured_instructions_to_dram(self, start_addr=DRAM_INSTRUCTION_ADDR) -> int:
        # Runtime preambles write before advancing the allocator; guard the
        # padded DMA transfer itself as well as later program reservations.
        self._check_model_region(
            "program", start_addr,
            self._align_up(self.capture_count * INSTRUCTION_SIZE_BYTES, 64),
            self._program_dram_base, self._model_base + self._model_span)
        return super().write_captured_instructions_to_dram(start_addr)

    @staticmethod
    def load_config(config_path: str | None = None, script_dir: str | None = None) -> dict:
        """Load gemma3_config.json and build weight_defs (offset/size dict) from regions."""
        if config_path is None:
            script_dir = script_dir or SCRIPT_DIR
            config_path = os.path.join(script_dir, "gemma3_config.json")
        with open(config_path) as f:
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

    def set_prefill_seq(self, prompt: str | None = None) -> None:
        """Set self.prefill_seq.

        Prefill compiles a single program sized to ``len(self.prefill_seq) - 1`` (last token feeds
        the decoder), so the tokenized prompt length must lie in ``[2, prefill_max_seq_len + 1]``.
        Out-of-range prompts fall back to the default prompt with a warning.
        """
        max_prefill = self.PREFILL_MAX_SEQ_LEN
        default_tokens = tuple(self._cfg["default_prefill_tokens"])
        if prompt is not None:
            conversation = [{"role": "user", "content": prompt}]
            prompt_with_template = self.tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            tokens = tuple(self.tokenizer.encode(prompt_with_template, add_special_tokens=True))
            if len(tokens) < 2 or len(tokens) > max_prefill + 1:
                print(
                    f"WARNING: Tokenized prompt has {len(tokens)} tokens; supported prompt length is "
                    f"[2, {max_prefill + 1}] (prefill seq_len in [1, {max_prefill}]). "
                    "Falling back to default prompt."
                )
                self.prefill_seq = default_tokens
            else:
                self.prefill_seq = tokens
                print(f"Prefill from prompt ({len(self.prefill_seq)} tokens): {prompt!r}")
        else:
            self.prefill_seq = default_tokens
        print(f"Sequence ids: {self.prefill_seq}")

    def get_embedding_for_tokens(self, token_ids: list[int] | tuple) -> torch.Tensor:
        """Return (len(token_ids), vector_length) bfloat16 tensor from self.embedding_weight (HF, scale applied)."""
        tid_t = torch.tensor(token_ids, dtype=torch.long)
        out = torch.zeros(len(token_ids), self.vector_length, dtype=torch.bfloat16)
        valid = tid_t < self.embedding_weight.shape[0]
        out[valid] = self.embedding_weight[tid_t[valid]]
        return out

    def _load_rope_host(self, rope_theta: float | None = None, rope_local_base: float | None = None) -> None:
        """Generate RoPE (cos, cos, -sin, sin) on host and write to DRAM. Uses config for sizes and num_positions."""
        rope_cfg = self._cfg["special"]["rope"]
        theta = rope_theta if rope_theta is not None else rope_cfg["theta"]
        local_base = rope_local_base if rope_local_base is not None else rope_cfg["local_base"]
        num_rope_positions = rope_cfg["num_positions"]
        D = self.head_dim // 2
        for _name, theta_val, sz_key, attr in [
            ("ROPE_LOCAL", local_base, "ROPE_LOCAL_SIZE", "DRAM_ADDR_ROPE_LOCAL"),
            ("ROPE_GLOBAL", theta, "ROPE_GLOBAL_SIZE", "DRAM_ADDR_ROPE_GLOBAL"),
        ]:
            inv_freq = 1.0 / (theta_val ** (torch.arange(D, dtype=torch.float32) / D))
            pos = torch.arange(num_rope_positions, dtype=torch.float32)
            freqs = torch.outer(pos, inv_freq)
            cos_ = freqs.cos().to(torch.bfloat16)
            sin_ = freqs.sin().to(torch.bfloat16)
            rope_tensor = torch.cat([cos_, cos_, -sin_, sin_], dim=1)
            sz = self.weight_defs[sz_key]
            raw = user_dma_core.tensor_le_bytes(rope_tensor)
            raw = (raw + b"\x00" * sz)[:sz]
            addr = self.allocate_params_dram(sz)
            self.dma_write(DMA_DEVICE_H2C, addr, raw, sz)
            setattr(self, attr, addr)

    def weight_init(self) -> None:
        """Ensure weight bin exists (generate from HF if missing), load it, then initialize DRAM: embedding, layers from bin, RoPE, OUTPUT_NORM/LM_HEAD."""
        full_path = os.path.join(self.script_dir, self._weights_bin_rel)
        if os.path.exists(full_path):
            print(f"Weight bin exists, skip generation: {full_path}")
        else:
            print(f"Weight bin not found, generating: {full_path}")
            weight_bin_generate(output_path=full_path)
        # Local (not self.weight_bin) so the 1.1 GB buffer is freed when this
        # function returns; Gemma3_NumericEngine keeps its own copy for torch refs.
        with open(full_path, "rb") as f:
            weight_bin = f.read()
        model, model_dir = _ensure_hf_model(self.script_dir, self._cfg)
        embed = model.get_input_embeddings().weight.detach().cpu().to(torch.bfloat16)
        embedding_scale = model.config.hidden_size ** 0.5
        self.embedding_weight = (embed.float() * embedding_scale).to(torch.bfloat16)
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        # Only the scaled embedding and tokenizer are needed from the HF model;
        # release it before the DRAM upload below instead of holding ~2 GB through it.
        del model, embed
        gc.collect()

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
        assert layer0_end == LAYER_WEIGHT_SIZE, (
            f"Layer 0 size mismatch: computed {layer0_end} != LAYER_WEIGHT_SIZE {LAYER_WEIGHT_SIZE}"
        )

        print(f"\n--- Weights DRAM allocation, start at DRAM address: 0x{self.get_params_dram_addr():X} ---")
        layers_total = self.LAYER_SIZE * LAYER_WEIGHT_SIZE
        layers_base_dram = self.allocate_params_dram(layers_total)
        for layer_idx in range(self.LAYER_SIZE):
            for off_key, sz_key, _attr in blk0_regions:
                off = self.weight_defs[off_key]
                sz = self.weight_defs[sz_key]
                bin_off = off + layer_idx * LAYER_WEIGHT_SIZE
                raw = weight_bin[bin_off : bin_off + sz]
                offset_in_layer = off - base_layer0
                dram_addr = layers_base_dram + layer_idx * LAYER_WEIGHT_SIZE + offset_in_layer
                self.dma_write(DMA_DEVICE_H2C, dram_addr, raw, sz)
            if layer_idx == 0:
                for off_key, _sz_key, attr in blk0_regions:
                    off = self.weight_defs[off_key]
                    offset_in_layer = off - base_layer0
                    setattr(self, attr, layers_base_dram + offset_in_layer)
        print(f"Layers 0..{self.LAYER_SIZE - 1} loaded: 0x{layers_base_dram:X} size {layers_total} (LAYER_WEIGHT_SIZE={LAYER_WEIGHT_SIZE})")

        for off_key, sz_key, attr in non_layer:
            off = self.weight_defs[off_key]
            sz = self.weight_defs[sz_key]
            raw = weight_bin[off : off + sz]
            addr = self.allocate_params_dram(sz)
            self.dma_write(DMA_DEVICE_H2C, addr, raw, sz)
            setattr(self, attr, addr)

        self._load_rope_host()
        print(f"    Allocate weights end at DRAM address: 0x{self.get_params_dram_addr():X}, usage: {self.get_params_dram_usage()} bytes")
        print("Tokenizer loaded successfully.")

    def tensor_init(self) -> None:
        """Initialize hardware DRAM for gemma3 model (layer-wise overlap except for kv cache).
        """
        seq_len = self.MAX_CONTEXT_SIZE
        q_seq_len = seq_len * self.group_size
        aligned_seq_len_q = ((q_seq_len + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
        self.FLASH_ATTN_ROWS = aligned_seq_len_q

        print(f"Allocate tensor dram start at DRAM address: 0x{self.get_tensor_dram_addr():X}")
        # Allocate shared memory for K/V cache. Runtime paths clear this before use so repeated
        # prefill/decode passes start from a known DRAM state.
        self.LAYER0_V_DRAM = self.allocate_tensor_dram(self.LAYER_SIZE * self.MAX_CONTEXT_SIZE * self.k_size)
        self.LAYER0_K_ROPE_DRAM = self.allocate_tensor_dram(self.LAYER_SIZE * self.MAX_CONTEXT_SIZE * self.k_size)
        self.LAYER0_K_ROPE_DECODE_DRAM = self.allocate_tensor_dram(self.k_size)
        # Allocate memory for constant zero tensor, identity matrix, and bias:
        zero_add = torch.zeros(seq_len * self.head_dim * self.bytes_per_element, dtype=torch.bfloat16)
        self.ZERO_DRAM_ADDR = self.allocate_tensor_dram(seq_len * self.head_dim * self.bytes_per_element)
        self.dma_to_accelerator_memory(self.ZERO_DRAM_ADDR, zero_add)
        self.IDENTITY_DRAM_ADDR = self.allocate_tensor_dram(UE_VECTOR_SIZE * UE_VECTOR_SIZE * self.bytes_per_element)
        self.dma_to_accelerator_memory(self.IDENTITY_DRAM_ADDR, torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16))
        self.IDENTITY_FULL_DRAM_ADDR = self.allocate_tensor_dram(self.head_dim * self.head_dim * self.bytes_per_element)
        self.dma_to_accelerator_memory(self.IDENTITY_FULL_DRAM_ADDR, torch.eye(self.head_dim, dtype=torch.bfloat16))
        # Allocate memory for flash attention and zero pad:
        self.LAYER0_FLASH_Q_DRAM = self.allocate_tensor_dram(aligned_seq_len_q * self.head_dim * self.bytes_per_element)
        self.LAYER0_FLASH_K_DRAM = self.allocate_tensor_dram(aligned_seq_len_q * self.head_dim * self.bytes_per_element)
        self.LAYER0_FLASH_V_DRAM = self.allocate_tensor_dram(aligned_seq_len_q * self.head_dim * self.bytes_per_element)
        # Allocate memory for layer intermediate tensors:
        self.LAYER0_INPUT_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_PRE_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_Q_DRAM = self.allocate_tensor_dram(seq_len * self.q_size)
        self.LAYER0_K_DRAM = self.allocate_tensor_dram(seq_len * self.k_size)
        self.LAYER0_K_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.k_size)
        self.LAYER0_Q_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.q_size)
        self.LAYER0_FLASH_OUTPUT_DRAM = self.allocate_tensor_dram(aligned_seq_len_q * self.head_dim * self.bytes_per_element)
        unified_attention_scratch_elements = (
            self.head_dim * aligned_seq_len_q
            + aligned_seq_len_q * aligned_seq_len_q
            + aligned_seq_len_q * self.head_dim
        )
        self.LAYER0_FLASH_SCRATCH_DRAM = self.allocate_tensor_dram(unified_attention_scratch_elements * self.bytes_per_element)
        self.LAYER0_FLASH_ATTN_P_DRAM = self.allocate_tensor_dram(aligned_seq_len_q * aligned_seq_len_q * self.bytes_per_element)
        self.LAYER0_FLASH_BIAS_DRAM = self.allocate_tensor_dram(aligned_seq_len_q * aligned_seq_len_q * self.bytes_per_element)
        self.LAYER0_ATTN_PROJ_OUTPUT_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_POST_ATTN_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_POST_ATTN_RESIDUAL_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_PRE_MLP_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_MLP_GATE_DRAM = self.allocate_tensor_dram(seq_len * self.mlp_elements * 2)
        self.LAYER0_MLP_UP_DRAM = self.allocate_tensor_dram(seq_len * self.mlp_elements * 2)
        self.LAYER0_MLP_MULT_DRAM = self.allocate_tensor_dram(seq_len * self.mlp_elements * 2)
        self.LAYER0_MLP_DOWN_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_POST_MLP_NORM_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.LAYER0_OUTPUT_DRAM = self.allocate_tensor_dram(seq_len * self.vector_length * 2)
        self.OUTPUT_NORM_DRAM = self.allocate_tensor_dram(1 * self.vector_length * self.bytes_per_element)
        self.LOGITS_DRAM = self.allocate_tensor_dram(1 * self.EMBEDDING_ELEMENTS * self.bytes_per_element)

        print(f"    Allocate tensor dram end at DRAM address: 0x{self.get_tensor_dram_addr():X}, usage: {self.get_tensor_dram_usage()} bytes")

        # KV cache and flash-attention scratch start zeroed once at construction; callers that
        # need a clean slate for a repeated run must zero these explicitly (see run_extensive.py).
        self._zero_kv_cache()
        self._zero_flash_attention_inputs()

    def _zero_dram_bf16(self, dram_addr: int, elements: int, chunk_elements: int = 1 << 20) -> None:
        """Clear a BF16 DRAM range without requiring the caller to allocate a huge tensor."""
        remaining = int(elements)
        offset = 0
        while remaining > 0:
            take = min(remaining, chunk_elements)
            self.dma_to_accelerator_memory(
                dram_addr + offset * self.bytes_per_element,
                torch.zeros(take, dtype=torch.bfloat16),
            )
            remaining -= take
            offset += take

    def _zero_kv_cache(self, start_token: int = 0) -> None:
        """Clear K/V cache rows ``[start_token:MAX_CONTEXT_SIZE)`` for every layer."""
        if start_token >= self.MAX_CONTEXT_SIZE:
            return
        if start_token < 0:
            raise ValueError(f"start_token must be non-negative, got {start_token}")
        rows = self.MAX_CONTEXT_SIZE - start_token
        elements = rows * self.head_dim
        for layer_idx in range(self.LAYER_SIZE):
            layer_offset = layer_idx * self.MAX_CONTEXT_SIZE * self.k_size
            row_offset = start_token * self.k_size
            self._zero_dram_bf16(self.LAYER0_K_ROPE_DRAM + layer_offset + row_offset, elements)
            self._zero_dram_bf16(self.LAYER0_V_DRAM + layer_offset + row_offset, elements)

    def _zero_flash_attention_inputs(self, aligned_rows: int | None = None) -> None:
        """Clear flash-attention Q/K/V input buffers."""
        if aligned_rows is None:
            aligned_rows = self.FLASH_ATTN_ROWS
        if aligned_rows <= 0:
            return
        elements = aligned_rows * self.head_dim
        self._zero_dram_bf16(self.LAYER0_FLASH_Q_DRAM, elements)
        self._zero_dram_bf16(self.LAYER0_FLASH_K_DRAM, elements)
        self._zero_dram_bf16(self.LAYER0_FLASH_V_DRAM, elements)

    def _emit_strided_copy_pbi(self, src_base: int, dst_base: int, copy_elems: int,
                               src_row_bytes: int, dst_row_bytes: int,
                               n_template: int, gpr_loop: int,
                               sram_addr: int = 0x10000) -> None:
        """PBI hardware loop: for ``n_template`` rows (runtime trip count =
        ``gpr_loop``) copy ``copy_elems`` bf16 from ``src_base`` to ``dst_base``,
        advancing the source DRAM addr by ``src_row_bytes`` and the dest by
        ``dst_row_bytes`` each iteration (both register-computed → arbitrary,
        independent strides). Used to permute prefill Q between token-major and
        head-major layouts for the proper-GQA per-head attention loop. Bases are
        layer-invariant FLASH_* scratch, so they are baked compile-time constants."""
        i_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(i_reg, 0)
        self.loop_start(loop_cnt=n_template, gpr_loop_cnt=gpr_loop)
        self.generate_instruction_reg_mul_imm(
            self.TMP_REG, i_reg, ue_35bit_addr_shifter(src_row_bytes))
        self.generate_instruction_add_imm(
            self.TMP_REG, ue_35bit_addr_shifter(src_base), self.TMP_REG)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0, sram_address=sram_addr,
            element_size=copy_elems, general_reg_src=self.TMP_REG)
        self.generate_instruction_reg_mul_imm(
            self.TMP_REG, i_reg, ue_35bit_addr_shifter(dst_row_bytes))
        self.generate_instruction_add_imm(
            self.TMP_REG, ue_35bit_addr_shifter(dst_base), self.TMP_REG)
        self.sram_to_accelerator_memory(
            sram_address=sram_addr, accelerator_dram_address=0,
            element_size=copy_elems, general_reg_src=self.TMP_REG)
        self.generate_instruction_add_inc(i_reg)
        self.loop_end()
        self.release_isa_reg()       # i_reg

    def _emit_strided_copy_static(self, src_base: int, dst_base: int, copy_elems: int,
                                  src_row_bytes: int, dst_row_bytes: int,
                                  n_rows: int, sram_addr: int = 0x10000) -> None:
        """Compile-time (Python-unrolled) equivalent of :meth:`_emit_strided_copy_pbi`
        for the legacy static-unrolled prefill path, which is deliberately ISA-loop
        free (no backward-branch jumps → no 512-instruction i-cache window concern).
        Copies ``n_rows`` rows of ``copy_elems`` bf16 via a shared SRAM staging cell,
        advancing src/dst by their own byte strides each row."""
        for i in range(n_rows):
            self.accelerator_memory_to_sram(
                src_base + i * src_row_bytes, sram_addr, copy_elems)
            self.sram_to_accelerator_memory(
                sram_address=sram_addr,
                accelerator_dram_address=dst_base + i * dst_row_bytes,
                element_size=copy_elems)

    def _compile_prefill_program(self, prefill_seq_len: int, layer_size: int = 26, use_pbi: bool = False, profile: bool = False) -> dict:
        """
        Compile a single prefill program and return its metadata (start_addr, size_bytes, flops).

        ``prefill_seq_len`` is a **compile-time template value** used only for FLOPs accounting and
        the static ``M=`` / ``seq_len=`` arguments to inner ops (which all use ``gpr_M_reg`` /
        ``gpr_aligned_seq_len`` for the actual runtime row count, so the static M only affects FLOPs and
        asserts — not the captured program semantics). The captured program reads the *real*
        seq_len at execute time from three GPRs the **caller must prime before entering this
        program**: ``self.gpr_seq_len``, ``self.gpr_q_seq_len``, ``self.gpr_aligned_seq_len`` (lane-aligned
        seq_len). This function emits **no** ADD_SETs for these registers, so a single
        cached prefill bin works for any real prefill_seq_len.

        Args:
            prefill_seq_len: Compile-time template (typically ``UE_VECTOR_SIZE``); does not bound
                the runtime seq_len. Drives FLOPs estimate and inner-op static M args only.
            layer_size: Number of transformer layers to compile.
            use_pbi: When ``True`` (the usual path), compiles **one** layer body wrapped in a
                hardware-counted loop (``loop_start``/``loop_end``), executed ``layer_size`` times
                at runtime. Every per-layer DRAM address (weights, scales, gammas, KV-cache
                read/write, RoPE global/local table selection) is computed from runtime GPRs instead
                of Python-time literals, so rope, flash attention, and every matmul in the layer use
                fully dynamic addressing. When ``False`` (the old/legacy path), Python-unrolls
                ``layer_size`` copies of the layer body with literal per-layer addresses baked in
                at compile time (no dynamic addressing).

        Note:
            **Dual-engine + PBI** has not been verified on hardware since the PBI update. Where
            practical, this compile path still applies the row shard and flag choreography so a
            future dual-PBI bring-up can extend it without rewriting the whole prefill graph.

        Captures into the active capture session; the caller is responsible for
        starting/stopping capture around one or more calls. Each program ends
        with a HALT so it can be jumped to independently at runtime.
        """
        if not getattr(self, "is_capture_on", False):
            raise RuntimeError("_compile_prefill_program() requires an active capture session")
        count_at_start = self.capture_count
        seq_len = prefill_seq_len
        # Proper-GQA per-head attention runs over the compact (seq_len-long) KV, so
        # its static batch/aligned are seq_len / align_lanes(seq_len), not the q_seq_len
        # values (which only size the token-major Q/OUTPUT scratch buffers).
        aligned_seq_len = ((seq_len + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
        checkpoints: list[list] = []

        # Running FLOPs mark, so each checkpoint can record what the step it closes cost.
        # Entry shape is [name, resume_addr, flops_delta, attn_flops_delta]. The attention
        # component is carried separately because it scales differently from everything else
        # when the run's seq_len differs from the compiled template: the projections and MLP
        # are linear in seq_len, attention is quadratic in the 64-aligned seq_len.
        _flops_mark = [0, 0]
        attn_flops = 0

        def _checkpoint(name: str) -> None:
            # HALT + 64B pad inside the folded body; the resume address is the next instruction.
            # The body is hardware-looped layer_size×, so each checkpoint fires once per layer at
            # runtime — run_gemma3_profile walks all iterations and sums per step (no per-layer rows).
            self.generate_instruction_halt()
            self.pad_capture_to_64b_boundary()
            resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
            checkpoints.append([name, f"0x{resume:X}",
                                total_flops - _flops_mark[0], attn_flops - _flops_mark[1]])
            _flops_mark[0], _flops_mark[1] = total_flops, attn_flops

        def prefill_projection_core(**kwargs) -> int:
            """Select the default one-pass streaming kernel or two-pass compatibility path."""
            if self.two_pass_prefill:
                return self.matmat_mul_core(**kwargs)
            kwargs.pop("is_B_quantized", None)
            return self.quantized_matmat_core(**kwargs)

        def partitioned_matmat_mul_core(
            input_dram_addr: int,
            k_dim: int,
            n_dim: int,
            weight_dram_addr: int,
            output_dram_addr: int,
            scale_dram_addr: int,
            **kwargs,
        ) -> int:
            projection_kwargs = dict(
                M=seq_len,
                K=k_dim,
                N=n_dim,
                gpr_M_reg=None,
                A_DRAM_ADDR=input_dram_addr,
                B_DRAM_ADDR=weight_dram_addr,
                OUTPUT_DRAM_ADDR=output_dram_addr,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=scale_dram_addr,
                **kwargs,
            )
            return prefill_projection_core(**projection_kwargs)

        def duplicate_gqa_rows_pbi(src_dram_addr: int, dst_dram_addr: int, staging_sram_addr: int, gpr_seq_len: int = None,
                                   gpr_src_addr: int = None, gpr_dst_addr: int = None) -> None:
            """Stream K/V rows directly from the persistent KV cache into the GQA-duplicated
            flash scratch buffer, one row at a time — replaces the old two-step
            "bulk-stage PREFILL_CONTEXT_SIZE rows to SRAM, then duplicate" pair. There is no
            bulk pre-stage, so no separate fixed-size cap is needed: only MAX_CONTEXT_SIZE
            bounds the cache/scratch DRAM allocations, and the loop trip count is the true
            runtime seq_len (gpr_seq_len). One row (head_dim elements) always fits the
            staging cell, so on-chip capacity is a non-issue at this granularity.

            Each K/V row at src_dram_addr + row_idx*row_bytes is read into a shared staging
            cell, then written out group_size times into consecutive DRAM slots starting at
            dst_dram_addr (GQA duplication).

            ``gpr_src_addr`` / ``gpr_dst_addr`` (PBI path only): optional GPR indices (word addr,
            ``byte >> 3``) that override the src / dst pointers' DRAM base after ``pbi_init`` seeds
            them, via :meth:`_pbi_override_dram_base_from_gpr` — lets the per-layer KV-cache read
            base (``gpr_src_addr``) and the flash-scratch write base (``gpr_dst_addr``) be sourced
            from runtime registers instead of the literal ``src_dram_addr`` / ``dst_dram_addr``.
            """
            row_bytes = self.head_dim * self.bytes_per_element
            if gpr_seq_len is None:
                # Legacy: software for-loop — no PBI pointer, no ISA loops, no jumps.
                for row_idx in range(seq_len):
                    self.accelerator_memory_to_sram(
                        src_dram_addr + row_idx * row_bytes, staging_sram_addr, self.head_dim
                    )
                    for group_idx in range(self.group_size):
                        self.sram_to_accelerator_memory(
                            sram_address=staging_sram_addr,
                            accelerator_dram_address=dst_dram_addr + (row_idx * self.group_size + group_idx) * row_bytes,
                            element_size=self.head_dim,
                        )
                return
            # PBI / ISA loop path (use_pbi=True): runtime seq_len from gpr_seq_len.
            # Two pointers share one staging cell:
            #   src_ptr auto-increments the DRAM *read* address (cache row -> staging cell)
            #     by row_bytes once per outer iteration.
            #   dst_ptr auto-increments the DRAM *write* address (staging cell -> flash row)
            #     by row_bytes per write, group_size writes per outer iteration (GQA dup).
            src_ptr = self.alloc_inst_ptr()
            dst_ptr = self.alloc_inst_ptr()
            self.generate_instruction_pbi_init(
                dram_shared_addr=src_dram_addr,
                dma_length=row_bytes,
                inst_pointer_idx=src_ptr,
            )
            if gpr_src_addr is not None:
                self._pbi_override_dram_base_from_gpr(inst_pointer_idx=src_ptr, gpr_addr_reg=gpr_src_addr)
            self.generate_instruction_pbi_init(
                dram_shared_addr=dst_dram_addr,
                dma_length=row_bytes,
                inst_pointer_idx=dst_ptr,
            )
            if gpr_dst_addr is not None:
                self._pbi_override_dram_base_from_gpr(inst_pointer_idx=dst_ptr, gpr_addr_reg=gpr_dst_addr)
            self.loop_start(loop_cnt=seq_len, gpr_loop_cnt=gpr_seq_len)
            self.accelerator_memory_to_sram(
                accelerator_dram_address=row_bytes,
                sram_address=0,
                element_size=self.head_dim,
                inst_pointer_idx=src_ptr,
                memcpy_length_bytes=0,
            )
            self.loop_start(self.group_size)
            self.sram_to_accelerator_memory(
                sram_address=0,
                accelerator_dram_address=row_bytes,
                element_size=self.head_dim,
                inst_pointer_idx=dst_ptr,
                memcpy_length_bytes=0,
            )
            self.loop_end()
            self.loop_end()
            self.release_inst_ptr(dst_ptr)
            self.release_inst_ptr(src_ptr)

        # --- Gemma3 26 layers: compile---
        global _SILENT_MODE
        _SILENT_MODE = True
        total_flops = 0
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        KV_CACHE_LAYER_STRIDE = self.MAX_CONTEXT_SIZE * self.k_size

        # NOTE: gpr_seq_len / gpr_q_seq_len / gpr_aligned_seq_len are primed in the runtime preamble for dynamic seq_len
        #
        # Folded (single HW-looped layer) prefill: the whole point of the 26-SW-layer -> 1-HW-layer
        # mapping — it shrinks the prefill ~26x (the layer body is captured ONCE and hardware-looped
        # 26x with runtime per-layer DRAM addressing, gpr_layer_off / gpr_kv_off). ENABLED, fully
        # dynamic: every DRAM base is register-sourced and every dim (matmul K/N, rope/eltwise N via
        # gpr_N_reg) is runtime. Set _PREFILL_FOLDED=False to fall back to the plain unrolled `else`
        # body (26 literal-addressed copies — correct but ~26x larger).
        if use_pbi:
            # ------------------------------------------------------------------
            # Single compiled layer body, hardware-looped `layer_size` times
            # (loop_start/loop_end). Per-layer weight/scale/gamma DRAM bases and
            # the KV-cache write/read bases are computed at runtime from two
            # running GPR word-offsets (bumped once per iteration by a fixed
            # stride via ADD_IMM); RoPE global/local table selection is a
            # runtime mod-6 branch (rope_global_layers is periodic: global
            # exactly when layer_idx % 6 == 5), built from
            # _emit_forward_skip_jz the same way matmat_mul_core_dynamic picks
            # its no-chunk fast path.
            # ------------------------------------------------------------------
            gpr_layer_off = self.alloc_isa_reg()
            gpr_kv_off = self.alloc_isa_reg()      # K/V WRITE cursor: this layer's cache, row P
            gpr_kv_rd = self.alloc_isa_reg()       # K/V READ cursor: this layer's cache, row 0
            # Prompt position of the first row (P), primed by the run preamble: a chunk
            # of a long prompt, or the next turn of a conversation whose earlier turns
            # are already in the K/V cache, writes its K/V at rows [P, P+n), takes its
            # RoPE rows from P, and attends over [0, P+n).
            gpr_pos = self.alloc_isa_reg()
            self._pf_gpr_pos = gpr_pos
            gpr_rope_cycle = self.alloc_isa_reg()
            gpr_rope_saved = self.alloc_isa_reg()
            gpr_rope_base = self.alloc_isa_reg()
            gpr_scratch_a = self.alloc_isa_reg()
            gpr_scratch_b = self.alloc_isa_reg()
            gpr_scratch_c = self.alloc_isa_reg()
            gpr_scratch_d = self.alloc_isa_reg()
            gpr_scratch_e = self.alloc_isa_reg()
            # Persistent dimension registers, seeded once (they never change layer-to-layer) and
            # sourced as the runtime M/K/N of every op — matmul (gpr_K_reg/gpr_N_reg), RoPE and
            # DRAM-eltwise (gpr_N_reg), and RMS-norm (gpr_N_reg + the sqrt(N) RSQRT scalar). N is a
            # model constant so the runtime value equals the baked template, but keeping it in a
            # register means one bitstream serves any config. Attention head_dim stays baked; its
            # 1/sqrt(head_dim) scale rides gpr_attn_scale through arithmetic PBI field 11.
            gpr_dim_vector_length = self.alloc_isa_reg()
            gpr_dim_head_dim = self.alloc_isa_reg()
            gpr_dim_head_dim_group = self.alloc_isa_reg()
            gpr_dim_mlp_elements = self.alloc_isa_reg()
            # RMS RSQRT scalar registers: bf19 of sqrt(N) for each N an RMS-norm runs over (the ISA
            # has no on-device sqrt, so the host bakes the bf19 here). RMS is applied over
            # vector_length and head_dim only.
            gpr_sqrt_vector_length = self.alloc_isa_reg()
            gpr_sqrt_head_dim = self.alloc_isa_reg()
            gpr_attn_scale = self.alloc_isa_reg()  # bf16 of 1/sqrt(head_dim) for the runtime attention scale
            # Multi-core: every projection is column-sharded over the engines (see
            # _prefill_rows_rounds). One layer-index register drives every slice's per-layer
            # weight/scale base, instead of a cursor pair per slice.
            _pf_rounds = self._prefill_rows_rounds() if self._prefill_sharded() else None
            gpr_pf_layer = self.alloc_isa_reg() if _pf_rounds is not None else None
            self.generate_instruction_add_set(gpr_layer_off, 0)
            self.generate_instruction_reg_mul_imm(gpr_kv_off, gpr_pos, ue_35bit_addr_shifter(self.k_size))
            self.generate_instruction_add_set(gpr_kv_rd, 0)
            if gpr_pf_layer is not None:
                self.generate_instruction_add_set(gpr_pf_layer, 0)
            self.generate_instruction_add_set(gpr_rope_cycle, 6)
            self.generate_instruction_add_set(gpr_dim_vector_length, self.vector_length)
            self.generate_instruction_add_set(gpr_dim_head_dim, self.head_dim)
            self.generate_instruction_add_set(gpr_dim_head_dim_group, self.head_dim * self.group_size)
            self.generate_instruction_add_set(gpr_dim_mlp_elements, self.mlp_elements)
            self.generate_instruction_add_set(gpr_sqrt_vector_length, self.float_to_bf19(self.vector_length ** 0.5))
            self.generate_instruction_add_set(gpr_sqrt_head_dim, self.float_to_bf19(self.head_dim ** 0.5))
            # Attention Q pre-scale = 1/sqrt(head_dim). head_dim is constant here, so seed the bf16 as a
            # compile-time constant; a host that wanted a different head_dim on the same bitstream would
            # instead prime this register in the runtime preamble (the ISA has no on-device rsqrt).
            self.generate_instruction_add_set(gpr_attn_scale, self.float_to_bf16(1.0 / (self.head_dim ** 0.5)))
            program_start = self.get_program_dram_addr()

            # RMS N -> (dimension register, sqrt(N) RSQRT-scalar register). RMS runs over
            # vector_length and head_dim in the prefill body.
            _rms_dim_reg = {self.vector_length: gpr_dim_vector_length, self.head_dim: gpr_dim_head_dim}
            _rms_sqrt_reg = {self.vector_length: gpr_sqrt_vector_length, self.head_dim: gpr_sqrt_head_dim}

            def fold_rms(M, N, A, O, GAMMA, gpr_M, ga, go, gg):
                """One fold RMS-norm through the fully-dynamic RMS core: runtime row count (``gpr_M``),
                runtime N (``gpr_N_reg``) and runtime sqrt(N) RSQRT scalar (``gpr_sqrt_n_reg``), with
                gpr-sourced addresses. ``M`` is FLOPs/template only."""
                return self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                    M=M, N=N, A_DRAM_ADDR=A, OUTPUT_DRAM_ADDR=O, GAMMA_DRAM_ADDR=GAMMA,
                    gpr_M_reg=gpr_M, gpr_N_reg=_rms_dim_reg[N], gpr_sqrt_n_reg=_rms_sqrt_reg[N],
                    gpr_a_addr=ga, gpr_out_addr=go, gpr_gamma_addr=gg)

            def layer_addr(base_literal: int, scratch_reg: int) -> int:
                self.generate_instruction_add_imm(
                    src_reg_idx=gpr_layer_off,
                    immediate_value=ue_35bit_addr_shifter(base_literal),
                    dst_reg_idx=scratch_reg,
                )
                return scratch_reg

            # Full-width dimension -> the persistent register already holding it. A sharded
            # slice takes its K and its output row pitch (the FULL N) from here.
            _pf_dim_reg = {self.vector_length: gpr_dim_vector_length,
                           self.head_dim: gpr_dim_head_dim,
                           self.head_dim * self.group_size: gpr_dim_head_dim_group,
                           self.mlp_elements: gpr_dim_mlp_elements}

            def rows_round(ops) -> int:
                """Engine 0's share of one column-sharded round, between release and join.

                Every engine computes ALL runtime rows (gpr_seq_len) of its column block and
                writes it in place into the shared full-width output, so the round is as
                seq_len-agnostic as the rest of the body. The workers run the same ops from
                their own programs (emit_rows_worker_programs). Returns the WHOLE round's
                FLOPs at the template seq_len.
                """
                sg = self.shard_group
                sg.release()
                for op in ops:
                    for shard in op.engine_slices(0):
                        sg.emit_rows_slice(
                            self, op, shard, gpr_M=self.gpr_seq_len,
                            gpr_K=_pf_dim_reg[op.K], gpr_stride=_pf_dim_reg[op.N],
                            gpr_layer=gpr_pf_layer, gpr_w=gpr_scratch_b, gpr_s=gpr_scratch_d,
                            gpr_a=gpr_scratch_a, gpr_out=gpr_scratch_c, gpr_kv=gpr_kv_off,
                            M_template=seq_len)
                sg.join()
                return sum(op.flops(seq_len) for op in ops)

            def kv_addr(base_literal: int, scratch_reg: int) -> int:
                self.generate_instruction_add_imm(
                    src_reg_idx=gpr_kv_off,
                    immediate_value=ue_35bit_addr_shifter(base_literal),
                    dst_reg_idx=scratch_reg,
                )
                return scratch_reg

            def kv_read_addr(base_literal: int, scratch_reg: int) -> int:
                """This layer's cache from row 0 (attention reads every cached position)."""
                self.generate_instruction_add_imm(
                    src_reg_idx=gpr_kv_rd,
                    immediate_value=ue_35bit_addr_shifter(base_literal),
                    dst_reg_idx=scratch_reg,
                )
                return scratch_reg

            def const_addr(base_literal: int, scratch_reg: int) -> int:
                """Source a *layer-invariant* DRAM base (the LAYER0_* / LAYER0_FLASH_* scratch
                buffers, which are the same physical DRAM every layer) from a GPR, so the looped
                body carries no literal addresses at all. Unlike layer_addr / kv_addr there is no
                running per-layer offset — the value is a compile-time constant loaded with a plain
                ADD_SET. The result register is passed as a gpr_*_addr override to the compute core.
                """
                self.generate_instruction_add_set(scratch_reg, ue_35bit_addr_shifter(base_literal))
                return scratch_reg

            # NOTE: the outer per-layer loop CANNOT use loop_start()/loop_end() — that emits a
            # backward-RELATIVE jump, which the hardware i-cache only supports within 512
            # instructions of the most recent unconditional absolute-jump anchor (see
            # check_isa_jumps). A full layer body (7 matmuls + norms + rope + attention) is many
            # thousands of instructions, so the loop-back must be an ABSOLUTE conditional jump
            # instead — absolute jumps (including JNZ/JZ) always re-trigger an instruction-cache
            # refetch from DRAM in hardware, so they carry no 512-instruction distance limit.
            gpr_layer_cnt = self.alloc_isa_reg()
            self.generate_instruction_add_set(gpr_layer_cnt, layer_size)
            self.pad_capture_to_64b_boundary()
            layer_body_start_word_addr = ue_35bit_addr_shifter(program_start + self.capture_count * INSTRUCTION_SIZE_BYTES)

            # --- per-iteration RoPE table selection (runtime mod-6) ---
            # gpr_layer_off / gpr_kv_off are the running per-layer weight and KV-cache word offsets.
            # They start at 0 (set before the loop) and are advanced by exactly one layer stride at
            # the *end* of the body (just before the loop-back jump), so iteration i (0-based) reads
            # layer i's weights/KV — they hold i*stride throughout the body and only become
            # (i+1)*stride after the ops complete. Advancing them here at the top instead would make
            # the first iteration use layer 1's addresses (off-by-one) and the last iteration read
            # one layer past the weight/KV region.
            self.generate_instruction_add_dec(reg_idx=gpr_rope_cycle)
            self.generate_instruction_add_imm(src_reg_idx=gpr_rope_cycle, immediate_value=0, dst_reg_idx=gpr_rope_saved)

            # rope_base = GLOBAL if (post-decrement) cycle == 0 else LOCAL
            self.generate_instruction_add_set(gpr_rope_base, ue_35bit_addr_shifter(self.DRAM_ADDR_ROPE_GLOBAL))
            _rope_patch = self._emit_forward_skip_jz(gpr_rope_saved, program_start)
            self.generate_instruction_add_set(gpr_rope_base, ue_35bit_addr_shifter(self.DRAM_ADDR_ROPE_LOCAL))
            _rope_patch()
            # ... from position P: one table row is cos+sin, 2*k_size bytes.
            self.generate_instruction_reg_mul_imm(self.TMP_REG, gpr_pos, ue_35bit_addr_shifter(self.k_size * 2))
            self.generate_instruction_add_reg(gpr_rope_base, gpr_rope_base, self.TMP_REG)

            # cycle = 6 if it just hit 0 (wraparound), else keep the decremented value
            self.generate_instruction_add_set(gpr_rope_cycle, 6)
            _cycle_patch = self._emit_forward_skip_jz(gpr_rope_saved, program_start)
            self.generate_instruction_add_imm(src_reg_idx=gpr_rope_saved, immediate_value=0, dst_reg_idx=gpr_rope_cycle)
            _cycle_patch()

            total_flops += fold_rms(
                seq_len, self.vector_length,
                self.LAYER0_INPUT_DRAM, self.LAYER0_PRE_NORM_DRAM, self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA,
                self.gpr_seq_len,
                const_addr(self.LAYER0_INPUT_DRAM, gpr_scratch_a),
                const_addr(self.LAYER0_PRE_NORM_DRAM, gpr_scratch_b),
                layer_addr(self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA, gpr_scratch_c),
            )
            if profile:
                _checkpoint("pre_norm")
            if _pf_rounds is not None:
                total_flops += rows_round(_pf_rounds["qkv"])
            else:
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.head_dim * self.group_size,
                    gpr_M_reg=self.gpr_seq_len,
                    A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT,
                    OUTPUT_DRAM_ADDR=self.LAYER0_Q_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE,
                    gpr_K_reg=gpr_dim_vector_length,
                    gpr_N_reg=gpr_dim_head_dim_group,
                    gpr_a_addr=const_addr(self.LAYER0_PRE_NORM_DRAM, gpr_scratch_a),
                    gpr_b_addr=layer_addr(self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT, gpr_scratch_b),
                    gpr_out_addr=const_addr(self.LAYER0_Q_DRAM, gpr_scratch_c),
                    gpr_scale_addr=layer_addr(self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE, gpr_scratch_d),
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.head_dim,
                    gpr_M_reg=self.gpr_seq_len,
                    A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_QUANT,
                    OUTPUT_DRAM_ADDR=self.LAYER0_K_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_SCALE,
                    gpr_K_reg=gpr_dim_vector_length,
                    gpr_N_reg=gpr_dim_head_dim,
                    gpr_a_addr=const_addr(self.LAYER0_PRE_NORM_DRAM, gpr_scratch_a),
                    gpr_b_addr=layer_addr(self.DRAM_ADDR_LAYER0_K_PROJ_QUANT, gpr_scratch_b),
                    gpr_out_addr=const_addr(self.LAYER0_K_DRAM, gpr_scratch_c),
                    gpr_scale_addr=layer_addr(self.DRAM_ADDR_LAYER0_K_PROJ_SCALE, gpr_scratch_d),
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.head_dim,
                    gpr_M_reg=self.gpr_seq_len,
                    A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_QUANT,
                    OUTPUT_DRAM_ADDR=self.LAYER0_V_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_SCALE,
                    gpr_K_reg=gpr_dim_vector_length,
                    gpr_N_reg=gpr_dim_head_dim,
                    gpr_a_addr=const_addr(self.LAYER0_PRE_NORM_DRAM, gpr_scratch_a),
                    gpr_b_addr=layer_addr(self.DRAM_ADDR_LAYER0_V_PROJ_QUANT, gpr_scratch_b),
                    gpr_scale_addr=layer_addr(self.DRAM_ADDR_LAYER0_V_PROJ_SCALE, gpr_scratch_d),
                    gpr_out_addr=kv_addr(self.LAYER0_V_DRAM, gpr_scratch_c),
                )
            if profile:
                _checkpoint("qkv_proj_vcache")
            total_flops += fold_rms(
                seq_len, self.head_dim,
                self.LAYER0_K_DRAM, self.LAYER0_K_NORM_DRAM, self.DRAM_ADDR_LAYER0_K_NORM_GAMMA,
                self.gpr_seq_len,
                const_addr(self.LAYER0_K_DRAM, gpr_scratch_a),
                const_addr(self.LAYER0_K_NORM_DRAM, gpr_scratch_b),
                layer_addr(self.DRAM_ADDR_LAYER0_K_NORM_GAMMA, gpr_scratch_c),
            )
            total_flops += fold_rms(
                seq_len * self.group_size, self.head_dim,
                self.LAYER0_Q_DRAM, self.LAYER0_Q_NORM_DRAM, self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA,
                self.gpr_q_seq_len,
                const_addr(self.LAYER0_Q_DRAM, gpr_scratch_a),
                const_addr(self.LAYER0_Q_NORM_DRAM, gpr_scratch_b),
                layer_addr(self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA, gpr_scratch_c),
            )

            # ROPE weights are shared between layers; global/local table selection is the
            # runtime mod-6 branch above (gpr_rope_base), not a compile-time layer_idx check.
            total_flops += self.rope_hf_core_dram(
                M=seq_len,
                N=self.head_dim,
                input_dram_addr=self.LAYER0_K_NORM_DRAM,
                output_dram_addr=self.LAYER0_K_ROPE_DRAM,
                cos_dram_addr=self.DRAM_ADDR_ROPE_GLOBAL,
                sin_dram_addr=self.DRAM_ADDR_ROPE_GLOBAL + self.head_dim * self.bytes_per_element,
                gpr_M_reg=self.gpr_seq_len,
                gpr_N_reg=gpr_dim_head_dim,
                gpr_input_addr=const_addr(self.LAYER0_K_NORM_DRAM, gpr_scratch_b),
                gpr_out_addr=kv_addr(self.LAYER0_K_ROPE_DRAM, gpr_scratch_a),
                gpr_cos_addr=gpr_rope_base,
            )
            total_flops += self.rope_hf_core_dram_gqa(
                M=seq_len,
                group_size=self.group_size,
                N=self.head_dim,
                input_dram_addr=self.LAYER0_Q_NORM_DRAM,
                output_dram_addr=self.LAYER0_FLASH_Q_DRAM,
                cos_dram_addr=self.DRAM_ADDR_ROPE_GLOBAL,
                sin_dram_addr=self.DRAM_ADDR_ROPE_GLOBAL + self.head_dim * self.bytes_per_element,
                gpr_M_reg=self.gpr_seq_len,
                gpr_N_reg=gpr_dim_head_dim,
                gpr_input_addr=const_addr(self.LAYER0_Q_NORM_DRAM, gpr_scratch_a),
                gpr_out_addr=const_addr(self.LAYER0_FLASH_Q_DRAM, gpr_scratch_b),
                gpr_cos_addr=gpr_rope_base,
            )
            if profile:
                _checkpoint("qk_norm_rope")

            # ---- Proper GQA: an outer loop over the group's query heads ----
            # Standard GQA: the group_size query heads all attend the SAME K/V
            # head (num_kv=1). Instead of replicating the compact per-layer K/V
            # cache group_size times and running ONE attention over a
            # q_seq_len=(seq_len*group_size)-long KV dimension — which spends
            # group_size x the score-matrix FLOPs and DMA — the K/V are read
            # straight from the compact per-layer cache (seq_len rows) and one
            # SDPA is run per query head, reusing that shared K/V. This turns the
            # attention cost from O((seq_len*group_size)^2) into
            # group_size * O(seq_len^2) — a group_size-fold reduction.
            head_bytes = self.head_dim * self.bytes_per_element
            # A chunk at position P attends P+n cached rows, up to the whole context, so the
            # attention core's scratch carve (and the head-major Q slots) are sized for it.
            per_head_rows = ((self.MAX_CONTEXT_SIZE + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
            qhm_head_bytes = per_head_rows * head_bytes
            # Q token-major -> head-major (into freed FLASH_K per-head slots).
            for g in range(self.group_size):
                self._emit_strided_copy_pbi(
                    self.LAYER0_FLASH_Q_DRAM + g * head_bytes,        # token-major head g
                    self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes,    # head-major head g
                    self.head_dim,
                    self.group_size * head_bytes,                     # token-major row stride
                    head_bytes,                                       # head-major contiguous
                    seq_len, self.gpr_seq_len)

            # head_dim is a model constant, so it is kept BAKED (no gpr_head_dim_reg)
            # — the V transpose and Q pre-scale then take their validated
            # dynamic-M / N-baked paths. Only batch (seq_len) and aligned_seq_len
            # (align_lanes(seq_len)) are runtime. K/V bases are sourced from the
            # per-layer KV GPR (kv_addr — the identical gpr-address path the
            # decoder fold uses); Q/OUT/bias bases are layer-invariant scratch
            # (const_addr); the 1/sqrt(head_dim) scale from gpr_attn_scale.
            for g in range(self.group_size):
                head_slot = self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes
                flash_attention_result = self.unified_attention_core(softmax_epsilon=self.softmax_epsilon, 
                    batch=seq_len,
                    # aligned_seq_len is the compile-time MAX per-head aligned KV
                    # length (per_head_rows = align_lanes(PREFILL_MAX_SEQ_LEN)); it sizes
                    # the core's scratch sub-buffers (Vᵀ / score / scaled_q) so they
                    # never overlap at any runtime length. The real KV length is
                    # primed into gpr_aligned_seq_len at run time (dynamic path), and
                    # the caller owns the SCRATCH buffer (LAYER0_FLASH_SCRATCH_DRAM,
                    # sized for the max). Keeping this at the per-head max (not the
                    # duplicated q_seq_len) is what makes the reserved scratch and the
                    # reported attention FLOPs match the compact per-head shapes.
                    aligned_seq_len=per_head_rows,
                    head_dim=self.head_dim,
                    Q_DRAM_ADDR=head_slot,
                    K_DRAM_ADDR=self.LAYER0_K_ROPE_DRAM,
                    V_DRAM_ADDR=self.LAYER0_V_DRAM,
                    BIAS_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM,
                    OUTPUT_DRAM_ADDR=head_slot,
                    SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                    IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                    gpr_batch_reg=self.gpr_seq_len,
                    gpr_aligned_seq_len_reg=self.gpr_aligned_seq_len,
                    gpr_q_addr=const_addr(head_slot, gpr_scratch_a),
                    gpr_k_addr=kv_read_addr(self.LAYER0_K_ROPE_DRAM, gpr_scratch_b),
                    gpr_v_addr=kv_read_addr(self.LAYER0_V_DRAM, gpr_scratch_c),
                    gpr_bias_addr=const_addr(self.LAYER0_FLASH_BIAS_DRAM, gpr_scratch_d),
                    gpr_out_addr=const_addr(head_slot, gpr_scratch_e),
                    gpr_scale_reg=gpr_attn_scale,
                )
                total_flops += flash_attention_result or 0
                attn_flops += flash_attention_result or 0
            # head-major OUT -> token-major FLASH_OUTPUT for the O projection.
            for g in range(self.group_size):
                self._emit_strided_copy_pbi(
                    self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes,    # head-major head g
                    self.LAYER0_FLASH_OUTPUT_DRAM + g * head_bytes,   # token-major head g
                    self.head_dim,
                    head_bytes,                                       # head-major contiguous
                    self.group_size * head_bytes,                     # token-major row stride
                    seq_len, self.gpr_seq_len)
            if profile:
                _checkpoint("attention")
            if _pf_rounds is not None:
                total_flops += rows_round(_pf_rounds["o_proj"])
            else:
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.head_dim * self.group_size,
                    N=self.vector_length,
                    gpr_M_reg=self.gpr_seq_len,
                    A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT,
                    OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE,
                    gpr_K_reg=gpr_dim_head_dim_group,
                    gpr_N_reg=gpr_dim_vector_length,
                    gpr_a_addr=const_addr(self.LAYER0_FLASH_OUTPUT_DRAM, gpr_scratch_a),
                    gpr_b_addr=layer_addr(self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT, gpr_scratch_b),
                    gpr_out_addr=const_addr(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, gpr_scratch_c),
                    gpr_scale_addr=layer_addr(self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE, gpr_scratch_d),
                )
            total_flops += fold_rms(
                seq_len, self.vector_length,
                self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, self.LAYER0_POST_ATTN_NORM_DRAM, self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA,
                self.gpr_seq_len,
                const_addr(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, gpr_scratch_a),
                const_addr(self.LAYER0_POST_ATTN_NORM_DRAM, gpr_scratch_b),
                layer_addr(self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA, gpr_scratch_c),
            )
            total_flops += self.eltwise_core_dram(
                seq_len,
                self.vector_length,
                self.LAYER0_INPUT_DRAM,
                self.LAYER0_POST_ATTN_NORM_DRAM,
                self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                UE_MODE.ELTWISE_ADD,
                gpr_M_reg=self.gpr_seq_len,
                gpr_N_reg=gpr_dim_vector_length,
                gpr_a_addr=const_addr(self.LAYER0_INPUT_DRAM, gpr_scratch_a),
                gpr_b_addr=const_addr(self.LAYER0_POST_ATTN_NORM_DRAM, gpr_scratch_b),
                gpr_out_addr=const_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, gpr_scratch_c),
            )
            if profile:
                _checkpoint("o_proj_post_attn_norm_residual")
            total_flops += fold_rms(
                seq_len, self.vector_length,
                self.LAYER0_POST_ATTN_RESIDUAL_DRAM, self.LAYER0_PRE_MLP_NORM_DRAM, self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA,
                self.gpr_seq_len,
                const_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, gpr_scratch_a),
                const_addr(self.LAYER0_PRE_MLP_NORM_DRAM, gpr_scratch_b),
                layer_addr(self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA, gpr_scratch_c),
            )
            if profile:
                _checkpoint("pre_ffn_norm")
            if _pf_rounds is not None:
                total_flops += rows_round(_pf_rounds["gate_up"])
            else:
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.mlp_elements,
                    gpr_M_reg=self.gpr_seq_len,
                    A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT,
                    OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE,
                    gelu_enable=True,
                    gpr_K_reg=gpr_dim_vector_length,
                    gpr_N_reg=gpr_dim_mlp_elements,
                    gpr_a_addr=const_addr(self.LAYER0_PRE_MLP_NORM_DRAM, gpr_scratch_a),
                    gpr_b_addr=layer_addr(self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT, gpr_scratch_b),
                    gpr_out_addr=const_addr(self.LAYER0_MLP_GATE_DRAM, gpr_scratch_c),
                    gpr_scale_addr=layer_addr(self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE, gpr_scratch_d),
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.mlp_elements,
                    gpr_M_reg=self.gpr_seq_len,
                    A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_QUANT,
                    OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_SCALE,
                    gpr_K_reg=gpr_dim_vector_length,
                    gpr_N_reg=gpr_dim_mlp_elements,
                    gpr_a_addr=const_addr(self.LAYER0_PRE_MLP_NORM_DRAM, gpr_scratch_a),
                    gpr_b_addr=layer_addr(self.DRAM_ADDR_LAYER0_MLP_UP_QUANT, gpr_scratch_b),
                    gpr_out_addr=const_addr(self.LAYER0_MLP_UP_DRAM, gpr_scratch_c),
                    gpr_scale_addr=layer_addr(self.DRAM_ADDR_LAYER0_MLP_UP_SCALE, gpr_scratch_d),
                )
            # BF16 multiply of [seq_len, mlp_elements] tensors in DRAM; tiles inside
            # eltwise_core_dram so large prefill (up through model.prefill_max_seq_len, 64-aligned
            # with flash attn) is not limited by staging full tensors in flat URAM.
            total_flops += self.eltwise_core_dram(
                seq_len,
                self.mlp_elements,
                self.LAYER0_MLP_GATE_DRAM,
                self.LAYER0_MLP_UP_DRAM,
                self.LAYER0_MLP_MULT_DRAM,
                UE_MODE.ELTWISE_MUL,
                gpr_M_reg=self.gpr_seq_len,
                gpr_N_reg=gpr_dim_mlp_elements,
                gpr_a_addr=const_addr(self.LAYER0_MLP_GATE_DRAM, gpr_scratch_a),
                gpr_b_addr=const_addr(self.LAYER0_MLP_UP_DRAM, gpr_scratch_b),
                gpr_out_addr=const_addr(self.LAYER0_MLP_MULT_DRAM, gpr_scratch_c),
            )
            if profile:
                _checkpoint("mlp_gateup_gelu_mul")
            if _pf_rounds is not None:
                total_flops += rows_round(_pf_rounds["down"])
            else:
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.mlp_elements,
                    N=self.vector_length,
                    gpr_M_reg=self.gpr_seq_len,
                    A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT,
                    OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE,
                    gpr_K_reg=gpr_dim_mlp_elements,
                    gpr_N_reg=gpr_dim_vector_length,
                    gpr_a_addr=const_addr(self.LAYER0_MLP_MULT_DRAM, gpr_scratch_a),
                    gpr_b_addr=layer_addr(self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT, gpr_scratch_b),
                    gpr_out_addr=const_addr(self.LAYER0_MLP_DOWN_DRAM, gpr_scratch_c),
                    gpr_scale_addr=layer_addr(self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE, gpr_scratch_d),
                )
            total_flops += fold_rms(
                seq_len, self.vector_length,
                self.LAYER0_MLP_DOWN_DRAM, self.LAYER0_POST_MLP_NORM_DRAM, self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA,
                self.gpr_seq_len,
                const_addr(self.LAYER0_MLP_DOWN_DRAM, gpr_scratch_a),
                const_addr(self.LAYER0_POST_MLP_NORM_DRAM, gpr_scratch_b),
                layer_addr(self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA, gpr_scratch_c),
            )
            total_flops += self.eltwise_core_dram(
                seq_len,
                self.vector_length,
                self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                self.LAYER0_POST_MLP_NORM_DRAM,
                self.LAYER0_INPUT_DRAM,
                UE_MODE.ELTWISE_ADD,
                gpr_M_reg=self.gpr_seq_len,
                gpr_N_reg=gpr_dim_vector_length,
                gpr_a_addr=const_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, gpr_scratch_a),
                gpr_b_addr=const_addr(self.LAYER0_POST_MLP_NORM_DRAM, gpr_scratch_b),
                gpr_out_addr=const_addr(self.LAYER0_INPUT_DRAM, gpr_scratch_c),
            )
            if profile:
                _checkpoint("mlp_down_post_ffn_norm_residual")

            # Advance the running per-layer offsets by one layer stride for the NEXT iteration.
            # Done here at the end (not the top) so iteration i reads layer i: the offsets hold
            # i*stride throughout the body above and become (i+1)*stride only now, after every op
            # for this layer has been captured. The final iteration's advance is harmless (the
            # loop-back JNZ falls through before the bumped value is used again).
            self.generate_instruction_add_imm(
                src_reg_idx=gpr_layer_off, immediate_value=ue_35bit_addr_shifter(LAYER_WEIGHT_SIZE), dst_reg_idx=gpr_layer_off
            )
            self.generate_instruction_add_imm(
                src_reg_idx=gpr_kv_off, immediate_value=ue_35bit_addr_shifter(KV_CACHE_LAYER_STRIDE), dst_reg_idx=gpr_kv_off
            )
            self.generate_instruction_add_imm(
                src_reg_idx=gpr_kv_rd, immediate_value=ue_35bit_addr_shifter(KV_CACHE_LAYER_STRIDE), dst_reg_idx=gpr_kv_rd
            )
            if gpr_pf_layer is not None:
                self.generate_instruction_add_inc(gpr_pf_layer)
            self.generate_instruction_add_dec(reg_idx=gpr_layer_cnt)
            self.generate_instruction_jump_abs_jnz(layer_body_start_word_addr, gpr_layer_cnt)
            self.release_isa_reg()  # gpr_layer_cnt
            if gpr_pf_layer is not None:
                self.release_isa_reg()  # gpr_pf_layer
                # The workers mirror the folded body: one program each, hardware-looped
                # layer_size x, meeting the primary once per round. They stay resident next
                # to the decode workers; run_gemma3_prefill launches them per prompt.
                (self._prefill_worker_addrs,
                 self._prefill_worker_m_regs) = self.shard_group.emit_rows_worker_programs(
                    [_pf_rounds[k] for k in ("qkv", "o_proj", "gate_up", "down")],
                    layers=layer_size, kv_layer_stride=KV_CACHE_LAYER_STRIDE)
                self._prefill_worker_kv_regs = list(self.shard_group.rows_kv_regs)
            self.release_isa_reg()  # gpr_attn_scale
            self.release_isa_reg()  # gpr_sqrt_head_dim
            self.release_isa_reg()  # gpr_sqrt_vector_length
            self.release_isa_reg()  # gpr_dim_mlp_elements
            self.release_isa_reg()  # gpr_dim_head_dim_group
            self.release_isa_reg()  # gpr_dim_head_dim
            self.release_isa_reg()  # gpr_dim_vector_length
            self.release_isa_reg()  # gpr_scratch_e
            self.release_isa_reg()  # gpr_scratch_d
            self.release_isa_reg()  # gpr_scratch_c
            self.release_isa_reg()  # gpr_scratch_b
            self.release_isa_reg()  # gpr_scratch_a
            self.release_isa_reg()  # gpr_rope_base
            self.release_isa_reg()  # gpr_rope_saved
            self.release_isa_reg()  # gpr_rope_cycle
            self.release_isa_reg()  # gpr_pos
            self.release_isa_reg()  # gpr_kv_rd
            self.release_isa_reg()  # gpr_kv_off
            self.release_isa_reg()  # gpr_layer_off
            total_flops *= layer_size
        else:
            for layer_idx in range(layer_size):
                layer_off = layer_idx * LAYER_WEIGHT_SIZE
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                    M=seq_len,
                    N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_INPUT_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                    GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                    gpr_M_reg=None,
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.head_dim * self.group_size,
                    gpr_M_reg=None,
                    A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_Q_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE + layer_off,
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.head_dim,
                    gpr_M_reg=None,
                    A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_K_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_SCALE + layer_off,
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.head_dim,
                    gpr_M_reg=None,
                    A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_V_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_SCALE + layer_off,
                )
                # TODO: OUTPUT_DRAM_ADDR=temp addr. Then memcpy from temp addr to self.LAYER0_V_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                    M=seq_len,
                    N=self.head_dim,
                    A_DRAM_ADDR=self.LAYER0_K_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM,
                    GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off,
                    gpr_M_reg=None,
                )
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                    M=seq_len * self.group_size,
                    N=self.head_dim,
                    A_DRAM_ADDR=self.LAYER0_Q_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_Q_NORM_DRAM,
                    GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off,
                    gpr_M_reg=None,
                )

                # ROPE weights are shared between layers
                # TODO: need to enumerate the two cases (global and local) and use jump_abs to switch between them
                ROPE_WEIGHT_ADDR = self.DRAM_ADDR_ROPE_GLOBAL if layer_idx in self._rope_global_layers else self.DRAM_ADDR_ROPE_LOCAL
                total_flops += self.rope_hf_core_dram(
                    M=seq_len,
                    N=self.head_dim,
                    input_dram_addr=self.LAYER0_K_NORM_DRAM,
                    output_dram_addr=self.LAYER0_K_ROPE_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size,
                    cos_dram_addr=ROPE_WEIGHT_ADDR,
                    sin_dram_addr=ROPE_WEIGHT_ADDR + self.head_dim * self.bytes_per_element,
                    gpr_M_reg=None,
                )
                # TODO: output_dram_addr= fixed dram addr, then memcpy from temp addr to self.LAYER0_K_ROPE_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size,
                total_flops += self.rope_hf_core_dram_gqa(
                    M=seq_len,
                    group_size=self.group_size,
                    N=self.head_dim,
                    input_dram_addr=self.LAYER0_Q_NORM_DRAM,
                    output_dram_addr=self.LAYER0_FLASH_Q_DRAM,
                    cos_dram_addr=ROPE_WEIGHT_ADDR,
                    sin_dram_addr=ROPE_WEIGHT_ADDR + self.head_dim * self.bytes_per_element,
                    gpr_M_reg=None,
                )

                # ---- Proper GQA (legacy static-unrolled path) ----
                # Same correctness fix as the folded path: no K/V duplication.
                # seq_len is a compile-time constant here (legacy bakes it), so
                # the per-head permutes + attention use static addresses and the
                # static (Python-unrolled) copy helper — no ISA loops, matching
                # the legacy path's loop-free style. Q token-major -> head-major
                # into freed FLASH_K per-head slots; one attention per head over
                # the compact per-layer K/V; head-major OUT permuted back to
                # token-major FLASH_OUTPUT for the O projection.
                head_bytes = self.head_dim * self.bytes_per_element
                per_head_rows = ((self.PREFILL_MAX_SEQ_LEN + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
                qhm_head_bytes = per_head_rows * head_bytes
                k_cache_base = self.LAYER0_K_ROPE_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size
                v_cache_base = self.LAYER0_V_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size
                for g in range(self.group_size):
                    self._emit_strided_copy_static(
                        self.LAYER0_FLASH_Q_DRAM + g * head_bytes,
                        self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes,
                        self.head_dim,
                        self.group_size * head_bytes,
                        head_bytes,
                        seq_len)
                for g in range(self.group_size):
                    head_slot = self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes
                    flash_attention_result = self.unified_attention_core(softmax_epsilon=self.softmax_epsilon, 
                        batch=seq_len,
                        aligned_seq_len=aligned_seq_len,
                        head_dim=self.head_dim,
                        Q_DRAM_ADDR=head_slot,
                        K_DRAM_ADDR=k_cache_base,
                        V_DRAM_ADDR=v_cache_base,
                        BIAS_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM,
                        OUTPUT_DRAM_ADDR=head_slot,
                        SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                        IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                        gpr_batch_reg=None,
                        gpr_aligned_seq_len_reg=None,
                    )
                    total_flops += flash_attention_result or 0
                for g in range(self.group_size):
                    self._emit_strided_copy_static(
                        self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes,
                        self.LAYER0_FLASH_OUTPUT_DRAM + g * head_bytes,
                        self.head_dim,
                        head_bytes,
                        self.group_size * head_bytes,
                        seq_len)
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.head_dim * self.group_size,
                    N=self.vector_length,
                    gpr_M_reg=None,
                    A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE + layer_off,
                )
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                    M=seq_len,
                    N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_POST_ATTN_NORM_DRAM,
                    GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA + layer_off,
                    gpr_M_reg=None,
                )
                total_flops += self.eltwise_core_dram(
                    seq_len,
                    self.vector_length,
                    self.LAYER0_INPUT_DRAM,
                    self.LAYER0_POST_ATTN_NORM_DRAM,
                    self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                    UE_MODE.ELTWISE_ADD,
                    gpr_M_reg=None,
                )
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                    M=seq_len,
                    N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                    GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off,
                    gpr_M_reg=None,
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.mlp_elements,
                    gpr_M_reg=None,
                    A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE + layer_off,
                    gelu_enable=True,
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.vector_length,
                    N=self.mlp_elements,
                    gpr_M_reg=None,
                    A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_SCALE + layer_off,
                )
                # BF16 multiply of [seq_len, mlp_elements] tensors in DRAM; tiles inside
                # eltwise_core_dram so large prefill (up through model.prefill_max_seq_len, 64-aligned
                # with flash attn) is not limited by staging full tensors in flat URAM.
                total_flops += self.eltwise_core_dram(
                    seq_len,
                    self.mlp_elements,
                    self.LAYER0_MLP_GATE_DRAM,
                    self.LAYER0_MLP_UP_DRAM,
                    self.LAYER0_MLP_MULT_DRAM,
                    UE_MODE.ELTWISE_MUL,
                    gpr_M_reg=None,
                )
                total_flops += prefill_projection_core(
                    M=seq_len,
                    K=self.mlp_elements,
                    N=self.vector_length,
                    gpr_M_reg=None,
                    A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                    is_B_quantized=True,
                    data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE + layer_off,
                )
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                    M=seq_len,
                    N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_POST_MLP_NORM_DRAM,
                    GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA + layer_off,
                    gpr_M_reg=None,
                )
                total_flops += self.eltwise_core_dram(
                    seq_len,
                    self.vector_length,
                    self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                    self.LAYER0_POST_MLP_NORM_DRAM,
                    self.LAYER0_INPUT_DRAM,
                    UE_MODE.ELTWISE_ADD,
                    gpr_M_reg=None,
                )
        # NOTE: gpr_seq_len holds the current token position and is primed by the runtime preamble.
        # K/V and RoPE DRAM offsets are derived at runtime via MUL_IMM(gpr_seq_len, stride) + ADD_IMM(base).
        self.generate_instruction_halt()
        prefill_program_addr = self.get_program_dram_addr() + count_at_start * INSTRUCTION_SIZE_BYTES
        prefill_program_size = (self.capture_count - count_at_start) * INSTRUCTION_SIZE_BYTES
        _SILENT_MODE = False

        return {
            "prefill_seq_len": prefill_seq_len,
            "start_addr": prefill_program_addr,
            "size_bytes": prefill_program_size,
            "flops": total_flops,
            # Prefill attention is compiled with batch=prefill_seq_len but a FIXED per-head KV
            # length of align_lanes(PREFILL_MAX_SEQ_LEN) -- the scratch-sizing maximum, not the
            # template seq_len. Both are needed to rescale the step to a run's real shape.
            "attn_aligned_seq_len": ((self.PREFILL_MAX_SEQ_LEN + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE,
            "checkpoints": checkpoints,
        }

    def _mc_tag(self) -> str:
        """Identify every address baked into a multi-engine instruction image."""
        if self.multi_core <= 1:
            return ""
        if self._board_windows is not None:
            # Core count alone cannot distinguish DDR/HBM placements, nor a
            # corrected engine-to-controller assignment on the same board.
            layout = (self._model_base, self._model_span,
                      self._board_windows)
            digest = hashlib.sha256(json.dumps(layout).encode()).hexdigest()[:12]
            return f"_mc{self.multi_core}_board_{digest}"
        if self._use_multicore_dram_layout:
            return f"_mc{self.multi_core}_mcmap"
        return f"_mc{self.multi_core}"

    def setup_multi_core(self) -> None:
        """Bring up the worker engines and copy each one's column block of the MLP gate.

        Called after the weights are in DRAM (the shard copy reads them back out of the
        main params image) and before compile. A no-op at --multi-core 1.
        """
        if self.multi_core <= 1:
            return
        from multi_engine_shard import MultiEngineScheduler, PrivateArena

        print(f"\n--- Multi-core setup ({self.multi_core} engines) ---")
        # The shared layout reserves the model before assigning any private
        # window, so uploading a worker shard cannot overwrite its source.
        if self._use_multicore_dram_layout and self._board_windows is not None:
            # Keep hardware engine order and each window's explicit base.
            _scheduler_map = {"arena": PrivateArena(self.multi_core,
                                                   windows=self._board_windows)}
        elif self._use_multicore_dram_layout:
            _arena_bytes = multicore_arena_bytes(self.multi_core)
            assert _arena_bytes <= self._model_base, (
                f"{self.multi_core} x "
                f"{MULTI_CORE_ENGINE_WINDOW_BYTES // 2**20} MB private windows reach "
                f"0x{_arena_bytes:X}, into the model map at "
                f"0x{self._model_base:X}")
            _scheduler_map = {"arena": PrivateArena(self.multi_core,
                                                   arena_base=0,
                                                   arena_bytes=_arena_bytes)}
        else:
            # Compatibility path for an unrecognized hardware signature.
            _scheduler_map = {"worker_map": "private_low"}
        # handshake="four_phase": see release()/join() -- the master/worker rendezvous is
        # always four-phase; this also makes any symmetric barrier() margin-free.
        self.shard_group = MultiEngineScheduler(
            self, num_engines=self.multi_core,
            handshake="four_phase", verbose=True, **_scheduler_map)
        self.shard_group.reset_workers()
        self.sharded_mlp_gate = self.shard_group.shard_quantized_weight(
            name="mlp_gate",
            main_weight_addr=self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT,
            main_scale_addr=self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE,
            K=self.vector_length, N=self.mlp_elements, layers=self.LAYER_SIZE,
            main_layer_stride=self.weight_defs["LAYER_WEIGHT_SIZE"],
            data_type=TYPE.IF4,
        )
        # gate and up read the SAME pre-MLP-norm input and write disjoint column slices of
        # their own outputs, so an engine's lane covers both. They ride in one round.
        self.sharded_mlp_up = self.shard_group.shard_quantized_weight(
            name="mlp_up",
            main_weight_addr=self.DRAM_ADDR_LAYER0_MLP_UP_QUANT,
            main_scale_addr=self.DRAM_ADDR_LAYER0_MLP_UP_SCALE,
            K=self.vector_length, N=self.mlp_elements, layers=self.LAYER_SIZE,
            main_layer_stride=self.weight_defs["LAYER_WEIGHT_SIZE"],
            data_type=TYPE.IF4,
        )
        # Q / K / V projections: all three read PRE_NORM and write disjoint LITERAL staging
        # buffers (the KV-cache append happens separately, after), so they share one round.
        # K and V are N=256 -- only 4 blocks of 64 -- so they cannot be split beyond 4
        # engines and are left full-width above that; Q (N=1024) uses all 12, unevenly.
        if SHARD_QKV:
            from multi_engine_shard import can_split
            _qkv = [("q_proj", self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT,
                     self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE, self.head_dim * self.group_size),
                    ("k_proj", self.DRAM_ADDR_LAYER0_K_PROJ_QUANT,
                     self.DRAM_ADDR_LAYER0_K_PROJ_SCALE, self.head_dim),
                    ("v_proj", self.DRAM_ADDR_LAYER0_V_PROJ_QUANT,
                     self.DRAM_ADDR_LAYER0_V_PROJ_SCALE, self.head_dim)]
            for _name, _w, _s, _n in _qkv:
                if not can_split(_n, self.multi_core):
                    print(f"  {_name}: N={_n} is only {_n // 64} block(s) of 64, too few for "
                          f"{self.multi_core} engines -- left full-width on engine 0")
                    continue
                setattr(self, f"sharded_{_name}", self.shard_group.shard_quantized_weight(
                    name=_name, main_weight_addr=_w, main_scale_addr=_s,
                    K=self.vector_length, N=_n, layers=self.LAYER_SIZE,
                    main_layer_stride=self.weight_defs["LAYER_WEIGHT_SIZE"],
                    data_type=TYPE.IF4))

        # Attention output projection. Reads FLASH_OUTPUT, which only the master produces
        # (attention itself is not sharded), so it needs its own round before the post-attn
        # norm. K=1024, N=1152 -- the same N split as mlp down.
        if SHARD_ATTN_OPROJ:
            self.sharded_attn_oproj = self.shard_group.shard_quantized_weight(
                name="attn_oproj",
                main_weight_addr=self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT,
                main_scale_addr=self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE,
                K=self.head_dim * self.group_size, N=self.vector_length,
                layers=self.LAYER_SIZE,
                main_layer_stride=self.weight_defs["LAYER_WEIGHT_SIZE"],
                data_type=TYPE.IF4,
            )

        # MLP down consumes the FULL gate*up product, so its K spans every engine's
        # columns. It cannot ride in the gate/up round and needs a second four-phase
        # rendezvous per layer.
        if SHARD_MLP_DOWN:
            self.sharded_mlp_down = self.shard_group.shard_quantized_weight(
                name="mlp_down",
                main_weight_addr=self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT,
                main_scale_addr=self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE,
                K=self.mlp_elements, N=self.vector_length, layers=self.LAYER_SIZE,
                main_layer_stride=self.weight_defs["LAYER_WEIGHT_SIZE"],
                data_type=TYPE.IF4,
            )
        # LM head: once per token, layer-independent, and N=262144 splits into 4096 blocks
        # of 64. At 12 cores the trailing four engines receive one extra block.
        self.sharded_lm_head = self.shard_group.shard_quantized_weight(
            name="lm_head",
            main_weight_addr=self.DRAM_ADDR_LM_HEAD_QUANT,
            main_scale_addr=self.DRAM_ADDR_LM_HEAD_SCALE,
            K=self.vector_length, N=self.EMBEDDING_ELEMENTS, layers=1,
            main_layer_stride=0,
            data_type=TYPE.IF4,
        )
        self.shard_group.verify_private_space()

    def _prefill_sharded(self) -> bool:
        """Whether the prefill projections run on every engine.

        Needs the folded (PBI) body and the one-pass streaming kernel: the column shards are
        quantized_matmat_core slices with a strided output row. The legacy unrolled path and
        --prefill-twopass stay single-engine.
        """
        return (self.shard_group is not None and self.multi_core > 1
                and not self.legacy and not self.two_pass_prefill)

    def _prefill_rows_rounds(self) -> dict:
        """The four column-sharded prefill rounds of one layer, as RowsColumnOps.

        Each engine computes every (runtime) row of its own column block, so the folded,
        seq_len-agnostic body survives sharding unchanged. The weights are the SAME private
        column copies decode reads (setup_multi_core) wherever decode sharded a weight over
        every engine -- no second layout. K and V (N=256, four 64-column blocks each) are too
        narrow for that above four engines; their blocks are dealt out together from the
        shared image instead, so at 8 engines engines 0-3 each take a K block and 4-7 a V
        block, and every engine's QKV share is 192 columns.

          qkv      Q / K / V           read PRE_NORM; V lands straight in the KV cache
          o_proj   attention output    reads FLASH_OUTPUT (primary-only attention before it)
          gate_up  gate(gelu) + up     read PRE_MLP_NORM, disjoint outputs: one round
          down     MLP down            reads the gate*up product the primary multiplies
        """
        from multi_engine_shard import RowsColumnOp
        sg = self.shard_group
        n = self.multi_core
        lws = self.weight_defs["LAYER_WEIGHT_SIZE"]
        vl, hd, qn, mlp = (self.vector_length, self.head_dim,
                           self.head_dim * self.group_size, self.mlp_elements)

        def full(sw):
            return sw is not None and len(sw.shards) == n

        def op(sw, name, w, s, K, N, a, out, gelu=False, kv=False, slices=None):
            if slices is None and full(sw):
                return RowsColumnOp.from_sharded(sw, a, out, gelu=gelu, out_kv_relative=kv)
            if slices is None:
                slices = sg.zero_copy_column_slices([(name, w, s, K, N, lws)])[name]
            return RowsColumnOp(name=name, K=K, N=N, a_addr=a, out_addr=out, slices=slices,
                                gelu=gelu, out_kv_relative=kv, data_type=TYPE.IF4)

        k_args = ("k_proj", self.DRAM_ADDR_LAYER0_K_PROJ_QUANT, self.DRAM_ADDR_LAYER0_K_PROJ_SCALE, vl, hd)
        v_args = ("v_proj", self.DRAM_ADDR_LAYER0_V_PROJ_QUANT, self.DRAM_ADDR_LAYER0_V_PROJ_SCALE, vl, hd)
        kv_slices = ({} if full(self.sharded_k_proj) and full(self.sharded_v_proj) else
                     sg.zero_copy_column_slices([k_args + (lws,), v_args + (lws,)]))
        qkv = [
            op(self.sharded_q_proj, "q_proj", self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT,
               self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE, vl, qn,
               self.LAYER0_PRE_NORM_DRAM, self.LAYER0_Q_DRAM),
            op(self.sharded_k_proj, *k_args, self.LAYER0_PRE_NORM_DRAM, self.LAYER0_K_DRAM,
               slices=kv_slices.get("k_proj")),
            op(self.sharded_v_proj, *v_args, self.LAYER0_PRE_NORM_DRAM, self.LAYER0_V_DRAM,
               kv=True, slices=kv_slices.get("v_proj")),
        ]
        rounds = {
            "qkv": qkv,
            "o_proj": [op(self.sharded_attn_oproj, "attn_oproj",
                          self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT, self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE,
                          qn, vl, self.LAYER0_FLASH_OUTPUT_DRAM, self.LAYER0_ATTN_PROJ_OUTPUT_DRAM)],
            "gate_up": [op(self.sharded_mlp_gate, "mlp_gate",
                           self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT, self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE,
                           vl, mlp, self.LAYER0_PRE_MLP_NORM_DRAM, self.LAYER0_MLP_GATE_DRAM, gelu=True),
                        op(self.sharded_mlp_up, "mlp_up",
                           self.DRAM_ADDR_LAYER0_MLP_UP_QUANT, self.DRAM_ADDR_LAYER0_MLP_UP_SCALE,
                           vl, mlp, self.LAYER0_PRE_MLP_NORM_DRAM, self.LAYER0_MLP_UP_DRAM)],
            "down": [op(self.sharded_mlp_down, "mlp_down",
                        self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT, self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE,
                        mlp, vl, self.LAYER0_MLP_MULT_DRAM, self.LAYER0_MLP_DOWN_DRAM)],
        }
        for ops in rounds.values():
            for o in ops:
                cols = sorted((sh.col_offset, sh.cols) for e in o.slices for sh in o.slices[e])
                covered = 0
                for off, c in cols:
                    assert off == covered, f"{o.name}: column slices leave a gap/overlap at {off}"
                    covered += c
                assert covered == o.N, f"{o.name}: column slices cover {covered} of {o.N}"
        return rounds

    def _compile_decoder_programs(self, layer_size: int = 26, use_pbi: bool = False, profile: bool = False) -> dict:
        """Compile a single decoder program; KV length is selected at runtime via ``gpr_aligned_seq_len``.

        Grouped attention uses :meth:`unified_attention_core` with ``gpr_aligned_seq_len``
        holding the 64-aligned seq_len. ``decoder_aligned_seq_len`` is still used internally to size
        the static ``aligned_seq_len=`` arg for SCRATCH address layout (must be max possible seq_len).
        """
        if not getattr(self, "is_capture_on", False):
            raise RuntimeError("_compile_decoder_programs() requires an active capture session")
        if use_pbi:
            # Dynamic path: compile ONE decoder layer body and hardware-loop it ``layer_size`` times
            # with runtime per-layer addressing and GPR-sourced dimensions — the decode-side mirror of
            # the folded prefill in :meth:`_compile_prefill_program`. This is what shrinks the decoder
            # from ~548 KB (26 unrolled layers) to ~79 KB. The Python-unrolled body below is the
            # ``use_pbi is False`` (legacy) fallback.
            return self._compile_decoder_programs_folded(layer_size=layer_size, profile=profile)
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        decoder_aligned_seq_len = ((self.MAX_CONTEXT_SIZE + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

        decoder_count_at_start = self.capture_count
        count_at_start = self.capture_count
        total_flops = 0
        # Attention FLOPs are tracked separately from the rest: they are the ONLY part of a
        # decode step whose cost depends on the KV length, and they are compiled at the
        # worst case (decoder_aligned_seq_len == align_lanes(MAX_CONTEXT_SIZE)). run_gemma3_decode
        # rescales this component by the real aligned KV length of each token.
        attn_flops = 0
        checkpoints: list[list] = []

        # Dynamic RMS row-count registers (single-token decode: M=1; Q-norm: M=group_size). Allocated
        # only in the PBI / non-legacy compile — the --legacy reference keeps the plain baked-N RMS.
        # Allocated first so they land on LOW GPR indices (rms_norm_core_dram_dynamic needs gpr_M_reg
        # in 1..15). Released at the end of this method.
        gpr_rms_m1 = gpr_rms_mg = None
        if not self.legacy:
            gpr_rms_m1 = self.alloc_isa_reg()
            gpr_rms_mg = self.alloc_isa_reg()
            self.generate_instruction_add_set(gpr_rms_m1, 1)
            self.generate_instruction_add_set(gpr_rms_mg, self.group_size)

        _flops_mark = [0, 0]   # [total, attention] -- see the prefill _checkpoint note

        def _checkpoint(name: str) -> None:
            self.generate_instruction_halt()
            self.pad_capture_to_64b_boundary()
            resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
            checkpoints.append([name, f"0x{resume:X}",
                                total_flops - _flops_mark[0], attn_flops - _flops_mark[1]])
            _flops_mark[0], _flops_mark[1] = total_flops, attn_flops

        def decoder_matmat_mul_core(K: int, N: int, force_stream: bool = False, **kwargs) -> int:
            if self.legacy:
                kwargs.pop("is_B_quantized", None)
                return self.quantized_matmat_core(M=1, K=K, N=N, **kwargs)
            if not self.matmatmul or force_stream:
                kwargs.pop("is_B_quantized", None)
                return self.quantized_matmat_core(M=1, K=K, N=N, **kwargs)
            m_reg = self.alloc_isa_reg()
            self.generate_instruction_add_set(m_reg, 1)
            flops = self.matmat_mul_core(M=1, K=K, N=N, gpr_M_reg=m_reg, **kwargs)
            self.release_isa_reg()
            return flops

        global _SILENT_MODE
        _SILENT_MODE = True
        for layer_idx in range(layer_size):
            layer_off = layer_idx * LAYER_WEIGHT_SIZE
            if layer_idx != 0:
                self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_OUTPUT_DRAM, sram_address=0x10000, element_size=self.vector_length)
                self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_INPUT_DRAM, element_size=self.vector_length)
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_INPUT_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off, gpr_M_reg=gpr_rms_m1)
            if profile:
                _checkpoint(f"L{layer_idx}_pre_norm")
            total_flops += decoder_matmat_mul_core(K=self.vector_length, N=self.head_dim * self.group_size,
                                                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                                                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT + layer_off,
                                                OUTPUT_DRAM_ADDR=self.LAYER0_Q_DRAM,
                                                is_B_quantized=True,
                                                data_type=TYPE.IF4,
                                                SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE + layer_off,
                                                )
            total_flops += decoder_matmat_mul_core(K=self.vector_length, N=self.head_dim,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_QUANT + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_K_DRAM,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_SCALE + layer_off,
                )
            total_flops += decoder_matmat_mul_core(K=self.vector_length, N=self.head_dim,
                A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_QUANT + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_V_DRAM,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_SCALE + layer_off,
                )
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_FLASH_V_DRAM, sram_address=0x10000, element_size=self.head_dim)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(self.k_size))
            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(self.LAYER0_V_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size), self.TMP_REG)
            self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=0, element_size=self.head_dim, general_reg_src=self.TMP_REG)
            if profile:
                _checkpoint(f"L{layer_idx}_qkv_proj_vcache")
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.head_dim, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off, gpr_M_reg=gpr_rms_m1)
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=self.group_size, N=self.head_dim, A_DRAM_ADDR=self.LAYER0_Q_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_Q_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off, gpr_M_reg=gpr_rms_mg)

            ROPE_WEIGHT_ADDR = self.DRAM_ADDR_ROPE_GLOBAL if layer_idx in self._rope_global_layers else self.DRAM_ADDR_ROPE_LOCAL
            k_rope_layer_addr = self.LAYER0_K_ROPE_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(self.k_size * 2))
            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(ROPE_WEIGHT_ADDR), self.TMP_REG)
            total_flops += self.rope_hf_core_decode(N=self.head_dim, input_dram_addr=self.LAYER0_K_NORM_DRAM, output_dram_addr=self.LAYER0_K_ROPE_DECODE_DRAM,
                    gr_weight_dram=self.TMP_REG)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(self.k_size))
            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(k_rope_layer_addr), self.TMP_REG)
            self.accelerator_memcpy(self.LAYER0_K_ROPE_DECODE_DRAM, 0, self.k_size, gr_dst_addr=self.TMP_REG)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(self.k_size * 2))
            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(ROPE_WEIGHT_ADDR), self.TMP_REG)
            for g in range(self.group_size):
                total_flops += self.rope_hf_core_decode(N=self.head_dim, input_dram_addr=self.LAYER0_Q_NORM_DRAM + g * self.head_dim * self.bytes_per_element, output_dram_addr=self.LAYER0_FLASH_Q_DRAM + g * self.head_dim * self.bytes_per_element,
                        gr_weight_dram=self.TMP_REG)
            if profile:
                _checkpoint(f"L{layer_idx}_qk_norm_rope")
            attn_result = self.unified_attention_core(softmax_epsilon=self.softmax_epsilon, 
                batch=self.group_size,
                aligned_seq_len=decoder_aligned_seq_len,
                head_dim=self.head_dim,
                Q_DRAM_ADDR=self.LAYER0_FLASH_Q_DRAM,
                K_DRAM_ADDR=self.LAYER0_K_ROPE_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size,
                V_DRAM_ADDR=self.LAYER0_V_DRAM + layer_idx * self.MAX_CONTEXT_SIZE * self.k_size,
                BIAS_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM,
                OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                gpr_aligned_seq_len_reg=self.gpr_aligned_seq_len,
            )
            total_flops += attn_result
            attn_flops += attn_result
            if profile:
                _checkpoint(f"L{layer_idx}_attention")
            total_flops += decoder_matmat_mul_core(K=self.head_dim * self.group_size, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE + layer_off,
                )
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_POST_ATTN_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA + layer_off, gpr_M_reg=gpr_rms_m1)

            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_INPUT_DRAM, sram_address=0x10000, element_size=self.vector_length)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_ATTN_NORM_DRAM, sram_address=URAM_B_SCRATCH, element_size=self.vector_length)
            self.eltwise_add_core(vector_A_sram_start_addr=0x10000, vector_B_sram_start_addr=URAM_B_SCRATCH, vector_C_sram_wb_addr=0x10000, element_size=self.vector_length)
            self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, element_size=self.vector_length)
            if profile:
                _checkpoint(f"L{layer_idx}_o_proj_post_attn_norm_residual")

            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off, gpr_M_reg=gpr_rms_m1)
            if profile:
                _checkpoint(f"L{layer_idx}_pre_ffn_norm")

            total_flops += decoder_matmat_mul_core(K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE + layer_off,
                gelu_enable=True,
                )
            total_flops += decoder_matmat_mul_core(K=self.vector_length, N=self.mlp_elements,
                A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_QUANT + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_SCALE + layer_off,
                )

            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_GATE_DRAM, sram_address=0x10000, element_size=self.mlp_elements)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_UP_DRAM, sram_address=URAM_B_SCRATCH, element_size=self.mlp_elements)
            self.eltwise_mul_core(vector_A_sram_start_addr=0x10000, vector_B_sram_start_addr=URAM_B_SCRATCH, vector_C_sram_wb_addr=0x10000, element_size=self.mlp_elements)
            self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_MLP_MULT_DRAM, element_size=self.mlp_elements)
            if profile:
                _checkpoint(f"L{layer_idx}_mlp_gateup_gelu_mul")

            total_flops += decoder_matmat_mul_core(K=self.mlp_elements, N=self.vector_length,
                A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE + layer_off,
                )
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                          OUTPUT_DRAM_ADDR=self.LAYER0_POST_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA + layer_off, gpr_M_reg=gpr_rms_m1)

            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, sram_address=0x10000, element_size=self.vector_length)
            self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_MLP_NORM_DRAM, sram_address=URAM_B_SCRATCH, element_size=self.vector_length)
            self.eltwise_add_core(vector_A_sram_start_addr=0x10000, vector_B_sram_start_addr=URAM_B_SCRATCH, vector_C_sram_wb_addr=0x10000, element_size=self.vector_length)
            self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_OUTPUT_DRAM, element_size=self.vector_length)
            if profile:
                _checkpoint(f"L{layer_idx}_mlp_down_post_ffn_norm_residual")

        if layer_size == self.LAYER_SIZE:
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_OUTPUT_DRAM,
                OUTPUT_DRAM_ADDR=self.OUTPUT_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_OUTPUT_NORM_GAMMA, gpr_M_reg=gpr_rms_m1)
            total_flops += decoder_matmat_mul_core(K=self.vector_length, N=self.EMBEDDING_ELEMENTS,
                A_DRAM_ADDR=self.OUTPUT_NORM_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_QUANT,
                OUTPUT_DRAM_ADDR=self.LOGITS_DRAM,
                is_B_quantized=True,
                data_type=TYPE.IF4,
                SCALE_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_SCALE,
                write_back_disable=True,
                )

        # Advance token position; K/V/RoPE offsets are derived as gpr_seq_len * stride at each usage site.
        self.generate_instruction_add_inc(self.gpr_seq_len)

        if not self.legacy:
            self.release_isa_reg()  # gpr_rms_mg
            self.release_isa_reg()  # gpr_rms_m1

        self.generate_instruction_halt()
        inst_count = self.capture_count - count_at_start
        _SILENT_MODE = False
        decoder_program_addr = self.get_program_dram_addr() + decoder_count_at_start * INSTRUCTION_SIZE_BYTES
        program_size_bytes = inst_count * INSTRUCTION_SIZE_BYTES
        print(
            f"Decoder program compiled at 0x{decoder_program_addr:X}, single segment with "
            f"PBI grouped attention (dynamic seq_len via gpr), size {program_size_bytes} bytes"
        )
        return {
            "program_size_bytes": program_size_bytes,
            "total_flops": total_flops,
            "attn_flops": attn_flops,
            "attn_aligned_seq_len": decoder_aligned_seq_len,
            "checkpoints": checkpoints,
        }

    def _compile_decoder_programs_folded(self, layer_size: int = 26, profile: bool = False) -> dict:
        """Dynamic decoder: compile ONE decoder layer body and hardware-loop it ``layer_size``
        times, the decode-side mirror of the folded prefill in :meth:`_compile_prefill_program`.

        Everything per-layer is sourced from runtime GPRs so the body is captured exactly once:
          * ``gpr_layer_off`` — running word offset into the packed per-layer weight/scale/gamma
            region (advanced by ``LAYER_WEIGHT_SIZE`` at the end of each iteration).
          * ``gpr_kv_off``    — running word offset into the per-layer KV / K-rope cache region
            (advanced by ``MAX_CONTEXT_SIZE * k_size`` each iteration). The *within-layer* token
            position is still ``gpr_seq_len * k_size`` added on top at each cache read/write.
          * ``gpr_rope_base`` — runtime global/local RoPE table select via the same mod-6 counter
            the prefill uses (``rope_global_layers == {i : i%6==5}``, verified against the config).

        All in-loop matmuls route through :meth:`quantized_matmat_core` (M=1), which now dispatches to
        :meth:`quantized_matmat_core_dynamic` when GPR dims are given — a **1-pass** streaming quantized
        dot (streams IF4 weights through DOT_PRODUCT, no dequantize) that is fully dynamic in K/N and
        every DRAM base. This replaces the earlier :meth:`matmat_mul_core` route, whose dynamic path
        DEQUANTIZES B first (2 passes over the weights) — that 2x weight traffic was the folded-decode
        "streaming regression" (dynamic decode ~2x slower than the unrolled legacy at identical dims).
        The once-per-token LM head + final norm run *after* the loop with literal addresses (they are
        layer-independent). The outer
        loop-back is an absolute conditional jump (JNZ) — a full decoder layer body is far larger
        than the 512-instruction relative i-cache window, exactly as in the prefill.
        """
        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        KV_CACHE_LAYER_STRIDE = self.MAX_CONTEXT_SIZE * self.k_size
        decoder_aligned_seq_len = ((self.MAX_CONTEXT_SIZE + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
        bpe = self.bytes_per_element

        decoder_count_at_start = self.capture_count
        count_at_start = self.capture_count
        total_flops = 0
        # Attention FLOPs are tracked separately from the rest: they are the ONLY part of a
        # decode step whose cost depends on the KV length, and they are compiled at the
        # worst case (decoder_aligned_seq_len == align_lanes(MAX_CONTEXT_SIZE)). run_gemma3_decode
        # rescales this component by the real aligned KV length of each token.
        attn_flops = 0
        checkpoints: list[list] = []

        _flops_mark = [0, 0]   # [total, attention] -- see the prefill _checkpoint note

        def _checkpoint(name: str) -> None:
            self.generate_instruction_halt()
            self.pad_capture_to_64b_boundary()
            resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
            checkpoints.append([name, f"0x{resume:X}",
                                total_flops - _flops_mark[0], attn_flops - _flops_mark[1]])
            _flops_mark[0], _flops_mark[1] = total_flops, attn_flops

        global _SILENT_MODE
        _SILENT_MODE = True

        # ---- persistent registers (seeded once, before the loop) ----
        # PBI row-loop trip-count registers (matmul/rms gpr_M_reg) must be low GPRs (1..15) because
        # the hardware loop-counter field is narrow — allocate the two decode row-counts (M=1 and
        # M=group_size) FIRST so they land in that window. Address/dimension registers may be high.
        gpr_one = self.alloc_isa_reg()  # holds M=1 for the single-token matmuls / rms
        gpr_dim_group = self.alloc_isa_reg()  # holds group_size (Q-norm row count)
        gpr_layer_off = self.alloc_isa_reg()
        gpr_kv_off = self.alloc_isa_reg()
        gpr_rope_cycle = self.alloc_isa_reg()
        gpr_rope_saved = self.alloc_isa_reg()
        gpr_rope_base = self.alloc_isa_reg()
        gpr_scratch_a = self.alloc_isa_reg()
        gpr_scratch_b = self.alloc_isa_reg()
        gpr_scratch_c = self.alloc_isa_reg()
        gpr_scratch_d = self.alloc_isa_reg()
        gpr_scratch_e = self.alloc_isa_reg()
        gpr_dim_vector_length = self.alloc_isa_reg()
        gpr_dim_head_dim = self.alloc_isa_reg()
        gpr_dim_head_dim_group = self.alloc_isa_reg()
        gpr_dim_mlp_elements = self.alloc_isa_reg()
        # RMS RSQRT scalar registers: bf19 of sqrt(N) for each N an RMS-norm runs over (head_dim and
        # vector_length in the decode body). The ISA has no on-device sqrt, so the host bakes them.
        gpr_sqrt_vector_length = self.alloc_isa_reg()
        gpr_sqrt_head_dim = self.alloc_isa_reg()
        gpr_attn_scale = self.alloc_isa_reg()  # bf16 of 1/sqrt(head_dim) for the runtime attention scale
        # Decode sharding: engine 0's own private weight/scale cursors. They cannot ride on
        # gpr_layer_off -- that steps by the main image's LAYER_WEIGHT_SIZE, while the private
        # arena holds only this engine's columns, packed layer after layer.
        _shard = self.shard_group if (self.shard_group is not None
                                      and self.sharded_mlp_gate is not None
                                      and self.sharded_mlp_up is not None
                                      and self.sharded_lm_head is not None) else None
        _shard_down = _shard if (_shard is not None
                                 and self.sharded_mlp_down is not None) else None
        _shard_op = _shard if (_shard is not None
                               and self.sharded_attn_oproj is not None) else None
        # V-transpose shard. Nothing to pre-carve: V is a plain bf16 tensor, the workers
        # write disjoint COLUMN slices of the one shared V^T in engine 0's scratch, and
        # the identity matrix is read-only, so all three live in the main image and every
        # engine addresses them directly (DRAM is flat; the per-engine base only selects
        # control registers).
        _shard_tr = _shard if (_shard is not None and SHARD_ATTN_TRANSPOSE) else None
        # P@V^T column shard. Same shape of round as the transpose but a SEPARATE one: it
        # consumes both the scores and the FINISHED V^T, so it cannot ride in the
        # transpose's round.
        _shard_pv = _shard if (_shard is not None and SHARD_PV_MAX_ENGINES > 1
                               and _shard_tr is not None) else None
        _pv_op = _pv_cols = None
        _tr_op = None
        if _shard_tr is not None:
            from multi_engine_shard import TransposeOp
            _tr_op = TransposeOp(
                in_addr=self.LAYER0_V_DRAM,
                out_addr=self.LAYER0_FLASH_SCRATCH_DRAM,   # V^T is the scratch's first buffer
                identity_addr=self.IDENTITY_DRAM_ADDR,
                N=self.head_dim, max_rows=decoder_aligned_seq_len,
                kv_layer_stride=KV_CACHE_LAYER_STRIDE,
                bytes_per_element=self.bytes_per_element)
        if _shard_pv is not None:
            from multi_engine_shard import ColumnMatmatOp
            _pv_op = ColumnMatmatOp(
                a_addr=(self.LAYER0_FLASH_SCRATCH_DRAM
                        + self.head_dim * decoder_aligned_seq_len * self.bytes_per_element),
                b_addr=self.LAYER0_FLASH_SCRATCH_DRAM,       # V^T
                out_addr=self.LAYER0_FLASH_OUTPUT_DRAM,
                M=self.group_size, N=self.head_dim,
                K_max=decoder_aligned_seq_len,
                max_engines=SHARD_PV_MAX_ENGINES,
                bytes_per_element=self.bytes_per_element)
        # Q/K/V: whichever of the three actually got sharded (K/V drop out above 4 engines).
        _qkv_ops = [] if _shard is None else [
            (sw, self.LAYER0_PRE_NORM_DRAM, out, kdim)
            for sw, out, kdim in ((self.sharded_q_proj, self.LAYER0_Q_DRAM,
                                   self.head_dim * self.group_size),
                                  (self.sharded_k_proj, self.LAYER0_K_DRAM, self.head_dim),
                                  (self.sharded_v_proj, self.LAYER0_FLASH_V_DRAM, self.head_dim))
            if sw is not None]
        _shard_qkv = _shard if _qkv_ops else None
        gpr_shard_w = self.alloc_isa_reg() if _shard is not None else None
        gpr_shard_s = self.alloc_isa_reg() if _shard is not None else None
        gpr_shard_w_up = self.alloc_isa_reg() if _shard is not None else None
        gpr_shard_s_up = self.alloc_isa_reg() if _shard is not None else None
        gpr_shard_w_dn = self.alloc_isa_reg() if _shard_down is not None else None
        gpr_shard_s_dn = self.alloc_isa_reg() if _shard_down is not None else None
        gpr_shard_w_op = self.alloc_isa_reg() if _shard_op is not None else None
        gpr_shard_s_op = self.alloc_isa_reg() if _shard_op is not None else None
        # Engine 0's own P@V^T column count. The row stride it writes at is the FULL
        # head_dim, which gpr_dim_head_dim already holds.
        gpr_pv_cols = self.alloc_isa_reg() if _shard_pv is not None else None
        gpr_qkv = [(self.alloc_isa_reg(), self.alloc_isa_reg()) for _ in _qkv_ops]
        self.generate_instruction_add_set(gpr_one, 1)
        self.generate_instruction_add_set(gpr_dim_group, self.group_size)
        self.generate_instruction_add_set(gpr_layer_off, 0)
        if _shard is not None:
            _shard.emit_primary_prologue(self.sharded_mlp_gate, gpr_shard_w, gpr_shard_s)
            _shard.emit_primary_prologue(self.sharded_mlp_up, gpr_shard_w_up, gpr_shard_s_up)
        if _shard_down is not None:
            _shard_down.emit_primary_prologue(self.sharded_mlp_down, gpr_shard_w_dn, gpr_shard_s_dn)
        if _shard_op is not None:
            _shard_op.emit_primary_prologue(self.sharded_attn_oproj, gpr_shard_w_op, gpr_shard_s_op)
        for (sw, _a, _o, _k), (gw, gs) in zip(_qkv_ops, gpr_qkv):
            _shard.emit_primary_prologue(sw, gw, gs)
        self.generate_instruction_add_set(gpr_kv_off, 0)
        self.generate_instruction_add_set(gpr_rope_cycle, 6)
        self.generate_instruction_add_set(gpr_dim_vector_length, self.vector_length)
        self.generate_instruction_add_set(gpr_dim_head_dim, self.head_dim)
        self.generate_instruction_add_set(gpr_dim_head_dim_group, self.head_dim * self.group_size)
        self.generate_instruction_add_set(gpr_dim_mlp_elements, self.mlp_elements)
        self.generate_instruction_add_set(gpr_sqrt_vector_length, self.float_to_bf19(self.vector_length ** 0.5))
        self.generate_instruction_add_set(gpr_sqrt_head_dim, self.float_to_bf19(self.head_dim ** 0.5))
        self.generate_instruction_add_set(gpr_attn_scale, self.float_to_bf16(1.0 / (self.head_dim ** 0.5)))
        if _shard_pv is not None:
            _pv_off, _pv_cols = _shard_pv.column_matmat_shard(_pv_op, 0)
            assert _pv_off == 0, "engine 0 must own the first P@V^T column block"
            self.generate_instruction_add_set(gpr_pv_cols, _pv_cols)
        program_start = self.get_program_dram_addr()

        # RMS N -> (dimension register, sqrt(N) RSQRT-scalar register).
        _rms_dim_reg = {self.vector_length: gpr_dim_vector_length, self.head_dim: gpr_dim_head_dim}
        _rms_sqrt_reg = {self.vector_length: gpr_sqrt_vector_length, self.head_dim: gpr_sqrt_head_dim}

        def dec_rms(M, N, A, O, GAMMA, gpr_M, ga, go, gg):
            """One decoder-fold RMS-norm through the fully-dynamic RMS core: runtime row count
            (``gpr_M``), runtime N (``gpr_N_reg``) and runtime sqrt(N) RSQRT scalar
            (``gpr_sqrt_n_reg``), with gpr-sourced addresses. ``M`` is FLOPs/template only."""
            return self.rms_norm_core_dram(epsilon=self.rms_norm_eps, 
                M=M, N=N, A_DRAM_ADDR=A, OUTPUT_DRAM_ADDR=O, GAMMA_DRAM_ADDR=GAMMA,
                gpr_M_reg=gpr_M, gpr_N_reg=_rms_dim_reg[N], gpr_sqrt_n_reg=_rms_sqrt_reg[N],
                gpr_a_addr=ga, gpr_out_addr=go, gpr_gamma_addr=gg)

        def layer_addr(base_literal: int, scratch_reg: int) -> int:
            # per-layer weight/scale/gamma base = gpr_layer_off + base_literal
            self.generate_instruction_add_imm(src_reg_idx=gpr_layer_off,
                                              immediate_value=ue_35bit_addr_shifter(base_literal),
                                              dst_reg_idx=scratch_reg)
            return scratch_reg

        def kv_addr(base_literal: int, scratch_reg: int) -> int:
            # per-layer KV-cache base = gpr_kv_off + base_literal (row 0 of this layer's cache)
            self.generate_instruction_add_imm(src_reg_idx=gpr_kv_off,
                                              immediate_value=ue_35bit_addr_shifter(base_literal),
                                              dst_reg_idx=scratch_reg)
            return scratch_reg

        def const_addr(base_literal: int, scratch_reg: int) -> int:
            # layer-invariant scratch buffer base, loaded from a plain ADD_SET
            self.generate_instruction_add_set(scratch_reg, ue_35bit_addr_shifter(base_literal))
            return scratch_reg

        def cache_pos_ptr(base_literal: int) -> int:
            # TMP = gpr_seq_len*k_size + base_literal + gpr_kv_off  (append slot at token position)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len,
                                                  ue_35bit_addr_shifter(self.k_size))
            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(base_literal), self.TMP_REG)
            self.generate_instruction_add_reg(self.TMP_REG, self.TMP_REG, gpr_kv_off)
            return self.TMP_REG

        def rope_weight_ptr() -> int:
            # TMP = gpr_seq_len*(k_size*2) + gpr_rope_base  (runtime global/local table + position)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len,
                                                  ue_35bit_addr_shifter(self.k_size * 2))
            self.generate_instruction_add_reg(self.TMP_REG, self.TMP_REG, gpr_rope_base)
            return self.TMP_REG

        def fold_matmul(K, N, a_lit, b_lit, out_lit, scale_lit, gpr_K, gpr_N, gelu=False):
            # 1-PASS streaming quantized matvec (quantized_matmat_core_dynamic): streams the IF4
            # weights straight through DOT_PRODUCT (no dequantize pass), fully dynamic in K/N and every
            # DRAM base. matmat_mul_core's dynamic path DEQUANTIZES B first (2 passes) — that 2x weight
            # traffic was the streaming decode regression, so the folded decoder must use this core.
            return self.quantized_matmat_core(
                M=1, K=K, N=N,
                A_DRAM_ADDR=a_lit, B_DRAM_ADDR=b_lit, OUTPUT_DRAM_ADDR=out_lit, SCALE_DRAM_ADDR=scale_lit,
                data_type=TYPE.IF4, gelu_enable=gelu,
                gpr_M_reg=gpr_one, gpr_K_reg=gpr_K, gpr_N_reg=gpr_N,
                gpr_a_addr=const_addr(a_lit, gpr_scratch_a),
                gpr_b_addr=layer_addr(b_lit, gpr_scratch_b),
                gpr_out_addr=const_addr(out_lit, gpr_scratch_c),
                gpr_scale_addr=layer_addr(scale_lit, gpr_scratch_d),
            )

        # ---- outer per-layer loop: absolute-JNZ hardware loop over one body ----
        gpr_layer_cnt = self.alloc_isa_reg()
        self.generate_instruction_add_set(gpr_layer_cnt, layer_size)
        self.pad_capture_to_64b_boundary()
        layer_body_start_word_addr = ue_35bit_addr_shifter(program_start + self.capture_count * INSTRUCTION_SIZE_BYTES)

        # --- per-iteration RoPE global/local selection (runtime mod-6), identical to prefill ---
        self.generate_instruction_add_dec(reg_idx=gpr_rope_cycle)
        self.generate_instruction_add_imm(src_reg_idx=gpr_rope_cycle, immediate_value=0, dst_reg_idx=gpr_rope_saved)
        self.generate_instruction_add_set(gpr_rope_base, ue_35bit_addr_shifter(self.DRAM_ADDR_ROPE_GLOBAL))
        _rope_patch = self._emit_forward_skip_jz(gpr_rope_saved, program_start)
        self.generate_instruction_add_set(gpr_rope_base, ue_35bit_addr_shifter(self.DRAM_ADDR_ROPE_LOCAL))
        _rope_patch()
        self.generate_instruction_add_set(gpr_rope_cycle, 6)
        _cycle_patch = self._emit_forward_skip_jz(gpr_rope_saved, program_start)
        self.generate_instruction_add_imm(src_reg_idx=gpr_rope_saved, immediate_value=0, dst_reg_idx=gpr_rope_cycle)
        _cycle_patch()

        # --- pre-attention RMS norm ---
        total_flops += dec_rms(
            1, self.vector_length,
            self.LAYER0_INPUT_DRAM, self.LAYER0_PRE_NORM_DRAM, self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA,
            gpr_one,
            const_addr(self.LAYER0_INPUT_DRAM, gpr_scratch_a),
            const_addr(self.LAYER0_PRE_NORM_DRAM, gpr_scratch_b),
            layer_addr(self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA, gpr_scratch_c),
        )
        if profile:
            _checkpoint("pre_norm")

        # --- Q / K / V projections (single token) ---
        if _shard_qkv is not None:
            # All three read PRE_NORM and write disjoint literal buffers, so every sharded
            # one rides in a SINGLE round -- no barrier between them.
            _shard_qkv.release()
            for (sw, a_addr, out_addr, _k), (gw, gs) in zip(_qkv_ops, gpr_qkv):
                total_flops += _shard_qkv.emit_primary_matmat(
                    sw, a_addr=a_addr, out_addr=out_addr, gpr_w=gw, gpr_s=gs,
                    gpr_a=gpr_scratch_a, gpr_out=gpr_scratch_c,
                    gpr_M_reg=gpr_one, gelu=False)
                total_flops += _shard_qkv.worker_flops(sw)
            _shard_qkv.join()
        if self.sharded_q_proj is None:
            total_flops += fold_matmul(self.vector_length, self.head_dim * self.group_size,
                                       self.LAYER0_PRE_NORM_DRAM, self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT,
                                       self.LAYER0_Q_DRAM, self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE,
                                       gpr_dim_vector_length, gpr_dim_head_dim_group)
        if self.sharded_k_proj is None:
            total_flops += fold_matmul(self.vector_length, self.head_dim,
                                       self.LAYER0_PRE_NORM_DRAM, self.DRAM_ADDR_LAYER0_K_PROJ_QUANT,
                                       self.LAYER0_K_DRAM, self.DRAM_ADDR_LAYER0_K_PROJ_SCALE,
                                       gpr_dim_vector_length, gpr_dim_head_dim)
        if self.sharded_v_proj is None:
            total_flops += fold_matmul(self.vector_length, self.head_dim,
                                       self.LAYER0_PRE_NORM_DRAM, self.DRAM_ADDR_LAYER0_V_PROJ_QUANT,
                                       self.LAYER0_FLASH_V_DRAM, self.DRAM_ADDR_LAYER0_V_PROJ_SCALE,
                                       gpr_dim_vector_length, gpr_dim_head_dim)

        # --- append V row into this layer's V cache at the current token position ---
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_FLASH_V_DRAM,
                                        sram_address=0x10000, element_size=self.head_dim)
        cache_pos_ptr(self.LAYER0_V_DRAM)
        self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=0,
                                        element_size=self.head_dim, general_reg_src=self.TMP_REG)
        if profile:
            _checkpoint("qkv_proj_vcache")

        # --- Q/K RMS norms ---
        total_flops += dec_rms(
            1, self.head_dim,
            self.LAYER0_K_DRAM, self.LAYER0_K_NORM_DRAM, self.DRAM_ADDR_LAYER0_K_NORM_GAMMA,
            gpr_one,
            const_addr(self.LAYER0_K_DRAM, gpr_scratch_a),
            const_addr(self.LAYER0_K_NORM_DRAM, gpr_scratch_b),
            layer_addr(self.DRAM_ADDR_LAYER0_K_NORM_GAMMA, gpr_scratch_c),
        )
        total_flops += dec_rms(
            self.group_size, self.head_dim,  # loops group_size rows at runtime (gpr_dim_group)
            self.LAYER0_Q_DRAM, self.LAYER0_Q_NORM_DRAM, self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA,
            gpr_dim_group,
            const_addr(self.LAYER0_Q_DRAM, gpr_scratch_a),
            const_addr(self.LAYER0_Q_NORM_DRAM, gpr_scratch_b),
            layer_addr(self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA, gpr_scratch_c),
        )

        # --- RoPE (decode, single token): K then Q(group_size) ---
        rope_weight_ptr()  # TMP -> K rope table base at this position
        total_flops += self.rope_hf_core_decode(
            N=self.head_dim, input_dram_addr=self.LAYER0_K_NORM_DRAM,
            output_dram_addr=self.LAYER0_K_ROPE_DECODE_DRAM, gr_weight_dram=self.TMP_REG)
        cache_pos_ptr(self.LAYER0_K_ROPE_DRAM)  # TMP -> K-rope cache append slot
        self.accelerator_memcpy(self.LAYER0_K_ROPE_DECODE_DRAM, 0, self.k_size, gr_dst_addr=self.TMP_REG)
        rope_weight_ptr()  # TMP -> Q rope table base (recomputed; TMP was clobbered above)
        for g in range(self.group_size):
            total_flops += self.rope_hf_core_decode(
                N=self.head_dim,
                input_dram_addr=self.LAYER0_Q_NORM_DRAM + g * self.head_dim * bpe,
                output_dram_addr=self.LAYER0_FLASH_Q_DRAM + g * self.head_dim * bpe,
                gr_weight_dram=self.TMP_REG)
        if profile:
            _checkpoint("qk_norm_rope")

        # --- grouped flash attention over the full accumulated cache for this layer ---
        if _shard_tr is not None:
            # Inlined unified_attention_core, so the V transpose can run on the workers
            # while engine 0 does the parts that do not depend on it. Same scratch carve
            # the core uses internally, so the buffer allocated for it still fits:
            #   V^T [head_dim, aligned] | scores [aligned, aligned] | scaled Q [batch, head_dim]
            _v_t_addr = self.LAYER0_FLASH_SCRATCH_DRAM
            _score_addr = _v_t_addr + self.head_dim * decoder_aligned_seq_len * bpe
            _scaled_q_addr = _score_addr + decoder_aligned_seq_len * decoder_aligned_seq_len * bpe
            _shard_tr.release()
            # Engine 0, concurrent with the workers' transpose: Q * (1/sqrt(head_dim)),
            # then Q@K^T + bias + softmax. matmat B is [N, K], so B = K gives Q@K^T. The
            # bias is NOT sharded -- only engine 0 reads it.
            _attn_flops = self.eltwise_core_dram(
                M=self.group_size, N=self.head_dim,
                dram_a=self.LAYER0_FLASH_Q_DRAM, dram_b=None, dram_out=_scaled_q_addr,
                mode=UE_MODE.MUL_BROADCAST, scalar=1.0 / (self.head_dim ** 0.5),
                gpr_M_reg=gpr_dim_group,
                gpr_a_addr=const_addr(self.LAYER0_FLASH_Q_DRAM, gpr_scratch_a),
                gpr_scalar_reg=gpr_attn_scale) or 0
            _attn_flops += self.matmat_mul_core(
                M=self.group_size, K=self.head_dim, N=decoder_aligned_seq_len,
                A_DRAM_ADDR=_scaled_q_addr, B_DRAM_ADDR=self.LAYER0_K_ROPE_DRAM,
                OUTPUT_DRAM_ADDR=_score_addr,
                softmax_enable=True, softmax_epsilon=self.softmax_epsilon,
                C_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM, bias_mode="full_matrix",
                gpr_M_reg=gpr_dim_group, gpr_K_reg=gpr_dim_head_dim,
                gpr_N_reg=self.gpr_aligned_seq_len,
                gpr_b_addr=kv_addr(self.LAYER0_K_ROPE_DRAM, gpr_scratch_b),
                gpr_c_addr=const_addr(self.LAYER0_FLASH_BIAS_DRAM, gpr_scratch_d)) or 0
            _shard_tr.join()
            # Scores and V^T are both complete; P@V^T closes the chain. B is V^T, stored
            # [head_dim, aligned], so an output column block is a contiguous ROW BLOCK of
            # it -- but the OUTPUT block is strided (M = group_size > 1), so each engine
            # writes IN PLACE at row stride head_dim instead of into a private buffer.
            # An M-shard would divide the MACs and not the traffic -- every engine would
            # still stream the whole V^T -- which is why this is split on N.
            if _shard_pv is not None:
                _shard_pv.release()
                _attn_flops += self.matmat_mul_core(
                    M=self.group_size, K=decoder_aligned_seq_len, N=_pv_cols,
                    A_DRAM_ADDR=_score_addr, B_DRAM_ADDR=_v_t_addr,
                    OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                    gpr_M_reg=gpr_dim_group, gpr_K_reg=self.gpr_aligned_seq_len,
                    gpr_N_reg=gpr_pv_cols,
                    gpr_out_row_stride_reg=gpr_dim_head_dim) or 0
                _attn_flops += _shard_pv.column_matmat_worker_flops(
                    _pv_op, decoder_aligned_seq_len)
                _shard_pv.join()
            else:
                _attn_flops += self.matmat_mul_core(
                    M=self.group_size, K=decoder_aligned_seq_len, N=self.head_dim,
                    A_DRAM_ADDR=_score_addr, B_DRAM_ADDR=_v_t_addr,
                    OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                    gpr_M_reg=gpr_dim_group, gpr_K_reg=self.gpr_aligned_seq_len,
                    gpr_N_reg=gpr_dim_head_dim,
                    gpr_out_addr=const_addr(self.LAYER0_FLASH_OUTPUT_DRAM, gpr_scratch_e)) or 0
        else:
            _attn_flops = self.unified_attention_core(softmax_epsilon=self.softmax_epsilon, 
                batch=self.group_size,
                aligned_seq_len=decoder_aligned_seq_len,
                head_dim=self.head_dim,
                Q_DRAM_ADDR=self.LAYER0_FLASH_Q_DRAM,
                K_DRAM_ADDR=self.LAYER0_K_ROPE_DRAM,
                V_DRAM_ADDR=self.LAYER0_V_DRAM,
                BIAS_DRAM_ADDR=self.LAYER0_FLASH_BIAS_DRAM,
                OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                gpr_batch_reg=gpr_dim_group,  # batch = group_size
                gpr_aligned_seq_len_reg=self.gpr_aligned_seq_len,
                gpr_q_addr=const_addr(self.LAYER0_FLASH_Q_DRAM, gpr_scratch_a),
                gpr_k_addr=kv_addr(self.LAYER0_K_ROPE_DRAM, gpr_scratch_b),
                gpr_v_addr=kv_addr(self.LAYER0_V_DRAM, gpr_scratch_c),
                gpr_bias_addr=const_addr(self.LAYER0_FLASH_BIAS_DRAM, gpr_scratch_d),
                gpr_out_addr=const_addr(self.LAYER0_FLASH_OUTPUT_DRAM, gpr_scratch_e),
                gpr_scale_reg=gpr_attn_scale,
            ) or 0
        total_flops += _attn_flops
        attn_flops += _attn_flops
        if profile:
            _checkpoint("attention")

        # --- attention output projection ---
        if _shard_op is not None:
            # FIRST round of the layer: attention above is master-only, so the workers sit
            # parked here until its result exists for them to project.
            _shard_op.release()
            total_flops += _shard_op.emit_primary_matmat(
                self.sharded_attn_oproj,
                a_addr=self.LAYER0_FLASH_OUTPUT_DRAM,
                out_addr=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                gpr_w=gpr_shard_w_op, gpr_s=gpr_shard_s_op,
                gpr_a=gpr_scratch_a, gpr_out=gpr_scratch_c,
                gpr_M_reg=gpr_one, gelu=False)
            total_flops += _shard_op.worker_flops(self.sharded_attn_oproj)
            _shard_op.join()
        else:
            total_flops += fold_matmul(self.head_dim * self.group_size, self.vector_length,
                                       self.LAYER0_FLASH_OUTPUT_DRAM, self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT,
                                       self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE,
                                       gpr_dim_head_dim_group, gpr_dim_vector_length)
        total_flops += dec_rms(
            1, self.vector_length,
            self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, self.LAYER0_POST_ATTN_NORM_DRAM, self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA,
            gpr_one,
            const_addr(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, gpr_scratch_a),
            const_addr(self.LAYER0_POST_ATTN_NORM_DRAM, gpr_scratch_b),
            layer_addr(self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA, gpr_scratch_c),
        )

        # --- post-attention residual (SRAM-staged; layer-invariant buffers, literal addrs) ---
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_INPUT_DRAM, sram_address=0x10000, element_size=self.vector_length)
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_ATTN_NORM_DRAM, sram_address=URAM_B_SCRATCH, element_size=self.vector_length)
        self.eltwise_add_core(vector_A_sram_start_addr=0x10000, vector_B_sram_start_addr=URAM_B_SCRATCH, vector_C_sram_wb_addr=0x10000, element_size=self.vector_length)
        self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, element_size=self.vector_length)
        if profile:
            _checkpoint("o_proj_post_attn_norm_residual")

        # --- pre-FFN RMS norm ---
        total_flops += dec_rms(
            1, self.vector_length,
            self.LAYER0_POST_ATTN_RESIDUAL_DRAM, self.LAYER0_PRE_MLP_NORM_DRAM, self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA,
            gpr_one,
            const_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, gpr_scratch_a),
            const_addr(self.LAYER0_PRE_MLP_NORM_DRAM, gpr_scratch_b),
            layer_addr(self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA, gpr_scratch_c),
        )
        if profile:
            _checkpoint("pre_ffn_norm")

        # --- MLP gate (gelu) + up ---
        if _shard is not None:
            # ONE sharded region covering gate AND up: both read PRE_MLP_NORM and write
            # disjoint column slices of their own outputs, so each engine stays in its own
            # lane and no barrier is needed BETWEEN them -- one release, one join per layer.
            _shard.release()
            total_flops += _shard.emit_primary_matmat(
                self.sharded_mlp_gate,
                a_addr=self.LAYER0_PRE_MLP_NORM_DRAM,
                out_addr=self.LAYER0_MLP_GATE_DRAM,
                gpr_w=gpr_shard_w, gpr_s=gpr_shard_s,
                gpr_a=gpr_scratch_a, gpr_out=gpr_scratch_c,
                gpr_M_reg=gpr_one, gelu=True)
            total_flops += _shard.worker_flops(self.sharded_mlp_gate)
            total_flops += _shard.emit_primary_matmat(
                self.sharded_mlp_up,
                a_addr=self.LAYER0_PRE_MLP_NORM_DRAM,
                out_addr=self.LAYER0_MLP_UP_DRAM,
                gpr_w=gpr_shard_w_up, gpr_s=gpr_shard_s_up,
                gpr_a=gpr_scratch_a, gpr_out=gpr_scratch_c,
                gpr_M_reg=gpr_one, gelu=False)
            total_flops += _shard.worker_flops(self.sharded_mlp_up)
            _shard.join()
        else:
            total_flops += fold_matmul(self.vector_length, self.mlp_elements,
                                       self.LAYER0_PRE_MLP_NORM_DRAM, self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT,
                                       self.LAYER0_MLP_GATE_DRAM, self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE,
                                       gpr_dim_vector_length, gpr_dim_mlp_elements, gelu=True)
            total_flops += fold_matmul(self.vector_length, self.mlp_elements,
                                       self.LAYER0_PRE_MLP_NORM_DRAM, self.DRAM_ADDR_LAYER0_MLP_UP_QUANT,
                                       self.LAYER0_MLP_UP_DRAM, self.DRAM_ADDR_LAYER0_MLP_UP_SCALE,
                                       gpr_dim_vector_length, gpr_dim_mlp_elements)

        # --- gate * up (SRAM-staged) ---
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_GATE_DRAM, sram_address=0x10000, element_size=self.mlp_elements)
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_UP_DRAM, sram_address=URAM_B_SCRATCH, element_size=self.mlp_elements)
        self.eltwise_mul_core(vector_A_sram_start_addr=0x10000, vector_B_sram_start_addr=URAM_B_SCRATCH, vector_C_sram_wb_addr=0x10000, element_size=self.mlp_elements)
        self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_MLP_MULT_DRAM, element_size=self.mlp_elements)
        if profile:
            _checkpoint("mlp_gateup_gelu_mul")

        # --- MLP down ---
        if _shard_down is not None:
            # SECOND round of the layer. down reads the whole gate*up product, which only
            # exists after the master's multiply above, so it cannot share the gate/up
            # rendezvous -- it needs its own release/join.
            _shard_down.release()
            total_flops += _shard_down.emit_primary_matmat(
                self.sharded_mlp_down,
                a_addr=self.LAYER0_MLP_MULT_DRAM,
                out_addr=self.LAYER0_MLP_DOWN_DRAM,
                gpr_w=gpr_shard_w_dn, gpr_s=gpr_shard_s_dn,
                gpr_a=gpr_scratch_a, gpr_out=gpr_scratch_c,
                gpr_M_reg=gpr_one, gelu=False)
            total_flops += _shard_down.worker_flops(self.sharded_mlp_down)
            _shard_down.join()
        else:
            total_flops += fold_matmul(self.mlp_elements, self.vector_length,
                                       self.LAYER0_MLP_MULT_DRAM, self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT,
                                       self.LAYER0_MLP_DOWN_DRAM, self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE,
                                       gpr_dim_mlp_elements, gpr_dim_vector_length)
        total_flops += dec_rms(
            1, self.vector_length,
            self.LAYER0_MLP_DOWN_DRAM, self.LAYER0_POST_MLP_NORM_DRAM, self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA,
            gpr_one,
            const_addr(self.LAYER0_MLP_DOWN_DRAM, gpr_scratch_a),
            const_addr(self.LAYER0_POST_MLP_NORM_DRAM, gpr_scratch_b),
            layer_addr(self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA, gpr_scratch_c),
        )

        # --- post-MLP residual (SRAM-staged) -> LAYER0_OUTPUT_DRAM ---
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, sram_address=0x10000, element_size=self.vector_length)
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_POST_MLP_NORM_DRAM, sram_address=URAM_B_SCRATCH, element_size=self.vector_length)
        self.eltwise_add_core(vector_A_sram_start_addr=0x10000, vector_B_sram_start_addr=URAM_B_SCRATCH, vector_C_sram_wb_addr=0x10000, element_size=self.vector_length)
        self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_OUTPUT_DRAM, element_size=self.vector_length)
        if profile:
            _checkpoint("mlp_down_post_ffn_norm_residual")

        # --- end of body: copy OUTPUT -> INPUT for the next layer, advance running offsets ---
        # The unrolled decoder copies OUTPUT->INPUT at the *top* of every layer except layer 0;
        # doing it at the *bottom* here is equivalent (layer 0 reads the primed INPUT embedding,
        # every later layer reads the previous layer's OUTPUT) and needs no per-iteration special
        # case. OUTPUT still holds the final layer's result after the last iteration for the LM head.
        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_OUTPUT_DRAM, sram_address=0x10000, element_size=self.vector_length)
        self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_INPUT_DRAM, element_size=self.vector_length)
        self.generate_instruction_add_imm(src_reg_idx=gpr_layer_off, immediate_value=ue_35bit_addr_shifter(LAYER_WEIGHT_SIZE), dst_reg_idx=gpr_layer_off)
        self.generate_instruction_add_imm(src_reg_idx=gpr_kv_off, immediate_value=ue_35bit_addr_shifter(KV_CACHE_LAYER_STRIDE), dst_reg_idx=gpr_kv_off)
        if _shard is not None:
            _shard.emit_primary_layer_advance(self.sharded_mlp_gate, gpr_shard_w, gpr_shard_s)
            _shard.emit_primary_layer_advance(self.sharded_mlp_up, gpr_shard_w_up, gpr_shard_s_up)
        if _shard_down is not None:
            _shard_down.emit_primary_layer_advance(self.sharded_mlp_down, gpr_shard_w_dn, gpr_shard_s_dn)
        if _shard_op is not None:
            _shard_op.emit_primary_layer_advance(self.sharded_attn_oproj, gpr_shard_w_op, gpr_shard_s_op)
        for (sw, _a, _o, _k), (gw, gs) in zip(_qkv_ops, gpr_qkv):
            _shard.emit_primary_layer_advance(sw, gw, gs)
        self.generate_instruction_add_dec(reg_idx=gpr_layer_cnt)
        self.generate_instruction_jump_abs_jnz(layer_body_start_word_addr, gpr_layer_cnt)

        total_flops *= layer_size
        attn_flops *= layer_size

        # Shard cursors, released in reverse allocation order. These MUST be released:
        # alloc_isa_reg()'s counter is per-engine and cumulative, and compile_gemma3 runs
        # TWICE under --profile. Leaking them pushes the next compile's gpr_one out of the
        # low 1..15 window that PBI row-loop trip counts require.
        for _ in gpr_qkv:
            self.release_isa_reg()   # qkv scale cursor
            self.release_isa_reg()   # qkv weight cursor
        if _shard_pv is not None:
            self.release_isa_reg()   # gpr_pv_cols
        if _shard_op is not None:
            self.release_isa_reg()   # gpr_shard_s_op
            self.release_isa_reg()   # gpr_shard_w_op
        if _shard_down is not None:
            self.release_isa_reg()   # gpr_shard_s_dn
            self.release_isa_reg()   # gpr_shard_w_dn
        if _shard is not None:
            self.release_isa_reg()   # gpr_shard_s_up
            self.release_isa_reg()   # gpr_shard_w_up
            self.release_isa_reg()   # gpr_shard_s
            self.release_isa_reg()   # gpr_shard_w
        self.release_isa_reg()  # gpr_layer_cnt
        self.release_isa_reg()  # gpr_attn_scale
        self.release_isa_reg()  # gpr_sqrt_head_dim
        self.release_isa_reg()  # gpr_sqrt_vector_length
        self.release_isa_reg()  # gpr_dim_mlp_elements
        self.release_isa_reg()  # gpr_dim_head_dim_group
        self.release_isa_reg()  # gpr_dim_head_dim
        self.release_isa_reg()  # gpr_dim_vector_length
        self.release_isa_reg()  # gpr_scratch_e
        self.release_isa_reg()  # gpr_scratch_d
        self.release_isa_reg()  # gpr_scratch_c
        self.release_isa_reg()  # gpr_scratch_b
        self.release_isa_reg()  # gpr_scratch_a
        self.release_isa_reg()  # gpr_rope_base
        self.release_isa_reg()  # gpr_rope_saved
        self.release_isa_reg()  # gpr_rope_cycle
        self.release_isa_reg()  # gpr_kv_off
        self.release_isa_reg()  # gpr_layer_off
        self.release_isa_reg()  # gpr_dim_group
        self.release_isa_reg()  # gpr_one

        # --- once-per-token tail: final norm + LM head (layer-independent, literal addresses) ---
        if layer_size == self.LAYER_SIZE:
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_OUTPUT_DRAM,
                OUTPUT_DRAM_ADDR=self.OUTPUT_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_OUTPUT_NORM_GAMMA)
            # LM head is a single large matmul with fixed addresses; keep it on the streaming/matmatmul
            # dispatch (quantized_matmat_core for the streaming variant) — no per-layer addressing needed.
            if self.matmatmul:
                lm_one = self.alloc_isa_reg()
                self.generate_instruction_add_set(lm_one, 1)
                total_flops += self.matmat_mul_core(M=1, K=self.vector_length, N=self.EMBEDDING_ELEMENTS,
                    gpr_M_reg=lm_one,
                    A_DRAM_ADDR=self.OUTPUT_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_QUANT,
                    OUTPUT_DRAM_ADDR=self.LOGITS_DRAM, is_B_quantized=True, data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_SCALE, write_back_disable=True)
                self.release_isa_reg()
            elif _shard is not None:
                # Sharded: one more rendezvous, after the final norm has produced the input.
                # Writeback is ENABLED here (unlike the single-engine path, which keeps the
                # logits on-chip): the per-engine argmax registers report indices only, so
                # the host has to read the 8 candidate logits back to compare them.
                _shard.release()
                total_flops += _shard.emit_static_matmat(
                    self, 0, self.sharded_lm_head,
                    a_addr=self.OUTPUT_NORM_DRAM, out_addr=self.LOGITS_DRAM,
                    write_back_disable=False)
                total_flops += _shard.worker_flops(self.sharded_lm_head)
                _shard.join()
            else:
                total_flops += self.quantized_matmat_core(M=1, K=self.vector_length, N=self.EMBEDDING_ELEMENTS,
                    A_DRAM_ADDR=self.OUTPUT_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_QUANT,
                    OUTPUT_DRAM_ADDR=self.LOGITS_DRAM, data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_SCALE, write_back_disable=True)

        # Advance token position once per decode step (shared with the unrolled path's semantics).
        self.generate_instruction_add_inc(self.gpr_seq_len)
        self.generate_instruction_halt()

        inst_count = self.capture_count - count_at_start
        _SILENT_MODE = False
        decoder_program_addr = self.get_program_dram_addr() + decoder_count_at_start * INSTRUCTION_SIZE_BYTES
        program_size_bytes = inst_count * INSTRUCTION_SIZE_BYTES
        print(
            f"Decoder program compiled (FOLDED single-layer body, HW-looped {layer_size}x) at "
            f"0x{decoder_program_addr:X}, size {program_size_bytes} bytes"
        )
        if _shard is not None:
            # Workers mirror the folded structure: one body, hardware-looped layer_size x,
            # each iteration gated on the primary's release flag.
            _shard.emit_worker_program(
                rounds=(([[(sw, a, o, False) for sw, a, o, _k in _qkv_ops]]
                         if _shard_qkv is not None else [])
                        + ([[_tr_op]] if _shard_tr is not None else [])
                        + ([[_pv_op]] if _shard_pv is not None else []) + ([
                    # attention output projection, straight after attention
                    [(self.sharded_attn_oproj, self.LAYER0_FLASH_OUTPUT_DRAM,
                      self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, False)],
                ] if _shard_op is not None else []) + [
                    # round 1: gate + up share a lane (same input, disjoint outputs)
                    [(self.sharded_mlp_gate, self.LAYER0_PRE_MLP_NORM_DRAM,
                      self.LAYER0_MLP_GATE_DRAM, True),
                     (self.sharded_mlp_up, self.LAYER0_PRE_MLP_NORM_DRAM,
                      self.LAYER0_MLP_UP_DRAM, False)],
                ] + ([
                    # round 2: down, after the master has multiplied gate*up
                    [(self.sharded_mlp_down, self.LAYER0_MLP_MULT_DRAM,
                      self.LAYER0_MLP_DOWN_DRAM, False)],
                ] if _shard_down is not None else [])),
                layers=layer_size,
                tail_rounds=[[(self.sharded_lm_head, self.OUTPUT_NORM_DRAM,
                               self.LOGITS_DRAM, False)]])

        return {
            "program_size_bytes": program_size_bytes,
            "total_flops": total_flops,
            "attn_flops": attn_flops,
            "attn_aligned_seq_len": decoder_aligned_seq_len,
            "checkpoints": checkpoints,
        }

    def compile_gemma3(self, layer_size: int = 26, use_pbi: bool = False, profile: bool = False, bin_reuse: bool = False, run_from_bin: bool = False) -> None:
        """Compile a single prefill program (seq_len-agnostic) and one decoder program into a
        combined instruction image.

        Layout in program DRAM (after loading the combined instruction image):
          [prefill][decoder]

        Prefill is compiled with a fixed template ``prefill_seq_len = UE_VECTOR_SIZE`` (only used
        for FLOPs accounting and static inner-op ``M=`` args — captured ops drive their loop counts
        off ``gpr_M_reg`` / ``gpr_aligned_seq_len`` at runtime, so the bin is valid for any real
        seq_len). The runtime preamble in :meth:`run_gemma3` primes three GPRs
        (gpr_seq_len, gpr_q_seq_len, gpr_aligned_seq_len) before entering the cached prefill program,
        so the same bin works across all prompt lengths and we only need to compile once.

        The decoder program is also captured once; grouped attention uses ``gpr_aligned_seq_len``
        (lane-aligned seq_len). Each decode step rebuilds a tiny dispatch stub that sets
        ``gpr_aligned_seq_len`` then jumps into the cached decoder program.

        By default the image is always recompiled from scratch. Pass ``bin_reuse=True``
        to reuse an existing single-engine bin + meta sidecar; with ``run_from_bin=True``
        (CLI ``--run-from-bin`` / ``--bin-reuse``) a missing or mismatched cache is an error.
        Multi-engine compilation also emits and uploads persistent worker programs,
        so those runs always rebuild the image and workers together.

        Writes:
          - paths.instruction_bin : raw 32 B/instruction stream (HALT appends a trailing NOP when
            needed so each segment length is a multiple of 64 B; see :meth:`UnifiedEngine.generate_instruction_halt`).
          - paths.instruction_meta : per-stage start addresses, sizes, FLOPs.
        """
        use_pbi = not self.legacy
        if self.legacy:
            # Static: prefill seq_len is baked in at compile time, so the binary is prompt-specific.
            assert self.prefill_seq is not None, "--legacy requires set_prefill_seq() before compile_gemma3()"
            prefill_seq_len = len(self.prefill_seq) - 1
            matmatmul_tag = "_matmatmul" if self.matmatmul else ""
            matmatmul_tag += "_prefill_twopass" if self.two_pass_prefill else ""
            instruction_bin_path  = os.path.join(self.script_dir, f"gemma3_bin/gemma3_legacy{matmatmul_tag}_{prefill_seq_len}_program.bin")
            instruction_meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3_legacy{matmatmul_tag}_{prefill_seq_len}_program.json")
        elif profile:
            prefill_seq_len = UE_VECTOR_SIZE
            matmatmul_tag = "_matmatmul" if self.matmatmul else ""
            matmatmul_tag += "_prefill_twopass" if self.two_pass_prefill else ""
            matmatmul_tag += self._mc_tag()
            instruction_bin_path  = os.path.join(self.script_dir, f"gemma3_bin/gemma3{matmatmul_tag}_profile_program.bin")
            instruction_meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3{matmatmul_tag}_profile_program.json")
        elif self.matmatmul or self.two_pass_prefill:
            prefill_seq_len = UE_VECTOR_SIZE
            mode_tag = ("_matmatmul" if self.matmatmul else "") + ("_prefill_twopass" if self.two_pass_prefill else "")
            mode_tag += self._mc_tag()
            instruction_bin_path  = os.path.join(self.script_dir, f"gemma3_bin/gemma3{mode_tag}_program.bin")
            instruction_meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3{mode_tag}_program.json")
        else:
            prefill_seq_len = UE_VECTOR_SIZE
            mc_tag = self._mc_tag()
            instruction_bin_path  = os.path.join(self.script_dir, f"gemma3_bin/gemma3{mc_tag}_program.bin")
            instruction_meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3{mc_tag}_program.json")
        print(f"Decode kernel: {'matmat_mul_core (two-pass)' if self.matmatmul else 'quantized_matmat_core (streaming)'}")
        print(f"Prefill kernel: {'two-pass (matmat_mul_core)' if self.two_pass_prefill else 'streaming (quantized_matmat_core)'}")
        if bin_reuse and self.multi_core > 1:
            if run_from_bin:
                sys.exit("ERROR: --run-from-bin is not supported with --multi-core > 1 "
                         "(worker programs are rebuilt with the image).")
            print("--bin-reuse: rebuilding multi-core images to prepare worker programs.")
            bin_reuse = False
        if bin_reuse and os.path.exists(instruction_bin_path) and os.path.exists(instruction_meta_path):
            with open(instruction_meta_path) as stream:
                cached_geometry = json.load(stream)
            if (cached_geometry.get("vector_size") == UE_VECTOR_SIZE
                    and cached_geometry.get("activation_bank_rows", 4096) == user_dma_core.URAM_ROWS
                    and cached_geometry.get("axi_width") == user_dma_core.UE_AXI_DATA_WIDTH_BITS):
                print(f"--bin-reuse: reusing existing instruction image at {instruction_bin_path}")
                print(f"  delete {instruction_bin_path} (or drop --bin-reuse) to force recompile.")
                return
            print("Recompiling instruction image for the current lane, AXI, and SRAM geometry.")
        if run_from_bin:
            sys.exit(f"ERROR: --run-from-bin: no usable cached image at {instruction_bin_path} (+ .json; "
                     "missing or built for another lane, AXI, and SRAM geometry); run without it to compile.")
        print("Compiling instruction image from scratch"
              f"{' (--bin-reuse set but no cached bin found)' if bin_reuse else ''}.")

        self.clear_inst_id()
        self.start_capture()
        print(f"Compiling prefill (prefill_seq_len={prefill_seq_len}; use_pbi={use_pbi})...")
        compile_t0 = time.perf_counter()
        prefill_prog = self._compile_prefill_program(
            prefill_seq_len=prefill_seq_len, layer_size=layer_size, use_pbi=use_pbi, profile=profile
        )
        print(f"  prefill compiled, size={prefill_prog['size_bytes']} bytes, "
              f"elapsed={time.perf_counter() - compile_t0:.1f}s")
        decoder_program = self._compile_decoder_programs(layer_size=layer_size, use_pbi=use_pbi, profile=profile)
        self.stop_capture()

        # --- Static jump safety check on the full compiled binary ---
        instruction_base_addr = self.get_program_dram_addr()
        jump_issues = user_dma_core.check_isa_jumps(
            self.capture_buffer, instruction_base_addr, name="compiled_binary"
        )
        if jump_issues:
            print(f"\n[JUMP CHECKER] {len(jump_issues)} issue(s) found in compiled binary:")
            for issue in jump_issues:
                print(f"  {issue}")
            raise RuntimeError(
                f"compile_gemma3: {len(jump_issues)} ISA jump safety violation(s) — "
                "see output above. Fix before writing to hardware DRAM."
            )
        else:
            print(f"[JUMP CHECKER] compiled binary OK ({len(self.capture_buffer)} instructions)")

        os.makedirs(os.path.dirname(instruction_bin_path), exist_ok=True)
        instruction_bytes = bytearray()
        for inst in self.capture_buffer:
            instruction_bytes.extend(inst.get_bytes())
        assert len(instruction_bytes) % 64 == 0, (
            "combined instruction image must be 64-byte aligned (HALT emits trailing NOP via generate_instruction_halt)"
        )
        # The model map's own top, not a fixed 8 GB: a board map can seat the
        # model anywhere it leaves its reserved span free, and the program
        # must stay inside THAT span or it lands on a private window.
        _model_limit = self._model_base + self._model_span
        if (self._use_multicore_dram_layout
                and instruction_base_addr + len(instruction_bytes) > _model_limit):
            raise MemoryError(
                f"Gemma3 program ends at "
                f"0x{instruction_base_addr + len(instruction_bytes):X}, beyond the "
                f"model map limit 0x{_model_limit:X}")
        with open(instruction_bin_path, "wb") as f:
            f.write(instruction_bytes)
        self.clear_capture_buffer()

        # Start address of the single decoder segment (after prefill in the combined image).
        prefill_program_addr = instruction_base_addr
        decoder_program_addr = instruction_base_addr + prefill_prog["size_bytes"]

        # Only fields the compiler decides at capture time go in the meta (start addresses,
        # sizes, FLOPs). The prefill bin is seq_len-agnostic, so no prefill_seq_len cross-check is
        # stored — the runtime preamble in run_gemma3 sets the actual seq_len via GPRs.
        metadata = {
            "instruction_bin": os.path.relpath(instruction_bin_path, self.script_dir),
            "instruction_base_addr": f"0x{instruction_base_addr:X}",
            "instruction_total_size": len(instruction_bytes),
            "two_pass_prefill": self.two_pass_prefill,
            "matmatmul": self.matmatmul,
            "legacy": self.legacy,
            "prefill_template_seq_len": prefill_seq_len,
            "prefill_program_start_addr": f"0x{prefill_program_addr:X}",
            "prefill_program_size": prefill_prog["size_bytes"],
            "prefill_template_flops": prefill_prog["flops"],
            "prefill_attn_aligned_seq_len": prefill_prog["attn_aligned_seq_len"],
            # Register the run preamble primes with the first row's prompt position.
            "prefill_pos_reg": getattr(self, "_pf_gpr_pos", None),
            "decoder_program_start_addr": f"0x{decoder_program_addr:X}",
            "decoder_program_size": decoder_program["program_size_bytes"],
            "decoder_total_flops": decoder_program["total_flops"],
            # Attention component of decoder_total_flops, and the KV length it was costed at.
            # Both are needed to rescale a decode step to its real KV length at run time.
            "decoder_attn_flops": decoder_program["attn_flops"],
            "decoder_attn_aligned_seq_len": decoder_program["attn_aligned_seq_len"],
        }
        metadata.update(vector_size=UE_VECTOR_SIZE, axi_width=user_dma_core.UE_AXI_DATA_WIDTH_BITS,
                        activation_bank_rows=user_dma_core.URAM_ROWS)
        if profile:
            # Both prefill and decoder are FOLDED (one body hardware-looped `layer_size`×), so each
            # checkpoint fires once per layer at runtime. run_gemma3_profile walks all iterations and
            # sums per step. Store the fold count so the profiler knows how many times to loop.
            metadata["profile_folded_layers"] = layer_size
            metadata["multi_core"] = self.multi_core
            metadata["prefill_profile_checkpoints"] = prefill_prog["checkpoints"]
            metadata["decoder_profile_checkpoints"] = decoder_program["checkpoints"]

        with open(instruction_meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Combined gemma3 instruction image written to {instruction_bin_path} ({len(instruction_bytes)} bytes)")
        print(f"  prefill: seq_len-agnostic (template={prefill_seq_len}), {prefill_prog['size_bytes']} bytes")
        print(f"  decoder: {decoder_program['program_size_bytes']} bytes")
        print(f"Metadata written to {instruction_meta_path}")

    def _profile_execute_folded(self, preamble_addr: int, checkpoints: list, folded_layers: int,
                                tail_label: str | None = None, timeout: float = 30.0) -> tuple[list, dict]:
        """Walk a FOLDED program (one body hardware-looped ``folded_layers``×) through its per-step
        HALT checkpoints for *every* loop iteration, summing each step's HW latency across all layers.

        Prefill and decoder are both a single captured layer body that the hardware repeats
        ``folded_layers`` times, so each checkpoint fires once per layer at runtime. Entering at
        ``preamble_addr`` runs the register-seeding preamble and stops at the first checkpoint; the
        host then walks ``folded_layers × len(checkpoints)`` HALTs, resuming each at its captured
        address. The post-loop fall-through segment (the once-per-token final norm + LM head for
        decode; just the terminating HALT for prefill) is always drained, and recorded under
        ``tail_label`` when one is given. Returns ``(ordered_step_names, {step: summed_ms})``.
        """
        from collections import OrderedDict
        # Entries are [name, resume_addr, flops_delta, attn_flops_delta]; older cached metadata
        # has just [name, resume_addr], so ignore anything past the address here.
        step_ms = OrderedDict((entry[0], 0.0) for entry in checkpoints)
        order = [entry[0] for entry in checkpoints]
        self.start_execute_from_dram(preamble_addr)
        for _ in range(folded_layers):
            for name, resume_addr_hex, *_rest in checkpoints:
                self.wait_queue(timeout)
                step_ms[name] += self.report_latency_in_us() / 1e3
                self.start_execute_from_dram(int(resume_addr_hex, 16))
        # Drain the post-loop fall-through (final norm + LM head for decode; bare HALT for prefill).
        self.wait_queue(timeout)
        tail_ms = self.report_latency_in_us() / 1e3
        if tail_label is not None:
            step_ms[tail_label] = tail_ms
            order.append(tail_label)
        return order, step_ms

    @staticmethod
    def _print_profile_table(title: str, order: list, step_ms: dict,
                             step_flops: dict = None, peak_gflops: float = 0.0,
                             sharded_steps=(), peak_1core: float = 0.0) -> float:
        """Print one per-step HW-latency table (summed over all layers) and return the total ms.

        With ``step_flops`` (per-step FLOPs, scaled the same way the latencies are summed) the
        table also carries each step's achieved GFLOPS and its share of peak -- which is what
        identifies a step as compute-bound or memory/latency-bound.

        ``peak_gflops`` is one engine's peak and scores every step by default; a step named in
        ``sharded_steps`` runs on all ``cores`` engines at once and is scored against
        ``peak_all`` instead."""
        total_ms = sum(step_ms.values())
        total_flops = sum(step_flops.values()) if step_flops else 0.0
        print(f"\n=== {title} (HW latency, summed over all layers) ===")
        print(f"{'Step':<38} {'ms':>9}  {'%':>6}  {'GFLOPS':>9}  {'%peak':>6}  {'vs':>3}")
        print("-" * 82)

        def _engines(name):
            n = sharded_steps.get(name, 1) if isinstance(sharded_steps, dict) else (
                1 if name not in sharded_steps else 0)
            return max(int(n), 1)

        def _row(name, ms, flops, engines=1):
            pct = ms / total_ms * 100 if total_ms > 0 else 0.0
            gf = flops / (ms * 1e6) if (flops and ms > 0) else 0.0
            peak = (peak_1core or peak_gflops) * engines
            util = gf / peak * 100 if peak else 0.0
            gf_s = f"{gf:9.2f}" if gf else f"{'n/a':>9}"
            ut_s = f"{util:5.1f}%" if gf and peak else f"{'n/a':>6}"
            eng_s = f"{engines:>2}" if float(engines).is_integer() else f"{engines:.1f}"
            print(f"{name:<38} {ms:>9.3f}  {pct:>5.1f}%  {gf_s}  {ut_s}  {eng_s}c")

        for name in order:
            _row(name, step_ms[name], (step_flops or {}).get(name, 0.0),
                 engines=_engines(name))
        print("-" * 82)
        _den = sum((step_flops or {}).get(n, 0.0) / ((peak_1core or peak_gflops) * _engines(n))
                   for n in order) or 1.0
        _row("Total", total_ms, total_flops,
             engines=max((total_flops / _den) / (peak_1core or peak_gflops), 1.0))
        return total_ms

    def run_gemma3_profile(self) -> dict:
        """Load the profile instruction image and print ONE per-step table for prefill and ONE for
        the first decoded token. Both programs are folded (one body hardware-looped ``layer_size``×),
        so :meth:`_profile_execute_folded` walks every iteration and sums each step across all layers
        — the tables are per-step totals for the whole phase, with no per-layer breakdown.

        Returns the same numbers as a dict, so write_profile_summary can render them as the
        Markdown tables of the ``--profile`` run summary.
        """
        matmatmul_tag = "_matmatmul" if self.matmatmul else ""
        matmatmul_tag += "_prefill_twopass" if self.two_pass_prefill else ""
        matmatmul_tag += self._mc_tag()   # must match what compile_gemma3(profile=True) wrote
        profile_meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3{matmatmul_tag}_profile_program.json")
        with open(profile_meta_path) as f:
            meta = json.load(f)

        self.load_program_instructions_from_file(os.path.join(self.script_dir, meta["instruction_bin"]))
        preamble_addr = self.get_program_dram_addr()

        prefill_program_addr = _parse_offset(meta["prefill_program_start_addr"])
        decoder_program_addr = _parse_offset(meta["decoder_program_start_addr"])
        folded_layers        = int(meta.get("profile_folded_layers", self.LAYER_SIZE))
        prefill_checkpoints  = meta.get("prefill_profile_checkpoints", [])
        decoder_checkpoints  = meta["decoder_profile_checkpoints"]

        hw_info = user_dma_core.configured_hardware_info()
        # Two ceilings: every step is single-engine EXCEPT the sharded one, which runs on all
        # engines at once. Scoring an unsharded step against the aggregate would understate it
        # by exactly 1/cores, so each step is measured against the peak it could actually hit.
        peak_gflops = hw_info.frequency_mhz * 0.128            # one engine
        # Which profile steps contain a SHARDED matmul, derived from what setup_multi_core
        # actually sharded rather than hardcoded -- each op is behind its own flag, and K/V
        # silently drop out above 4 engines. A step is listed if ANY matmul inside it is
        # sharded; the norms, residuals and the gate*up multiply folded into these steps
        # still run on engine 0 alone, so the aggregate peak flatters them slightly.
        # step -> how many engines ACTUALLY work on it.
        _step_of = [
            ("qkv_proj_vcache", (self.sharded_q_proj, self.sharded_k_proj, self.sharded_v_proj)),
            ("o_proj_post_attn_norm_residual", (self.sharded_attn_oproj,)),
            ("mlp_gateup_gelu_mul", (self.sharded_mlp_gate, self.sharded_mlp_up)),
            ("mlp_down_post_ffn_norm_residual", (self.sharded_mlp_down,)),
            ("output_norm_lm_head", (self.sharded_lm_head,)),
        ]
        sharded_steps = {}
        _pv_engines = (min(self.multi_core, SHARD_PV_MAX_ENGINES,
                           self.head_dim // UE_VECTOR_SIZE)
                       if (SHARD_ATTN_TRANSPOSE and SHARD_PV_MAX_ENGINES > 1) else 1)
        if self.shard_group is not None:
            for step, sws in _step_of:
                if any(sw is not None for sw in sws):
                    sharded_steps[step] = self.multi_core
            # "attention" is scored against however many engines P@V^T actually uses.
            # The step is a mix: the V transpose is spread over every worker but is pure
            # data movement and contributes NO FLOPs; Q scale and Q@K^T run on engine 0
            # alone; only P@V^T -- half the step's arithmetic -- is genuinely spread, and
            # only over SHARD_PV_MAX_ENGINES. So this denominator is generous by roughly
            # 2x and the reported %-of-peak for this step is a lower bound.
            if _pv_engines > 1:
                sharded_steps["attention"] = _pv_engines

        def _step_flops(cps, layers: int, aligned_kv: int = 0, attn_aligned: int = 0,
                        seq_scale: float = 1.0, attn_scale: float = 1.0) -> dict:
            """Per-step FLOPs, scaled the way _profile_execute_folded scales the latencies.

            Each checkpoint carries the FLOPs of the step it closes for ONE layer body, so the
            in-loop steps are multiplied by ``layers``.

            The compiled deltas describe the program as COMPILED, which is not the shape it ran
            at, so two corrections apply. ``seq_scale`` / ``attn_scale`` rescale a prefill step
            from the template seq_len to the run's (linear for projections and MLP, quadratic in
            the 64-aligned seq_len for attention). ``aligned_kv`` / ``attn_aligned`` rescale a
            decode step's attention from the worst-case KV length it was costed at to the one it
            ran at -- the same correction run_gemma3_decode applies per token."""
            out = {}
            for entry in cps:
                delta = entry[2] if len(entry) > 2 else 0.0
                attn = entry[3] if len(entry) > 3 else 0.0
                if attn and aligned_kv and attn_aligned:
                    delta = (delta - attn) + attn * aligned_kv / attn_aligned
                else:
                    delta = (delta - attn) * seq_scale + attn * attn_scale
                out[entry[0]] = delta * layers
            return out

        prefill_seq = self.prefill_seq or tuple(self._cfg["default_prefill_tokens"])
        prefill_seq = prefill_seq[:-1]
        prefill_seq_len = len(prefill_seq)
        self.seq_len = prefill_seq_len

        q_seq_len = prefill_seq_len * self.group_size
        self._zero_kv_cache()
        self._zero_flash_attention_inputs()

        # --- Prefill preamble + inputs ---
        self.clear_inst_id()
        self.start_capture()
        # Proper GQA: prime gpr_aligned_seq_len with align_lanes(seq_len) (compact KV
        # length), NOT align_lanes(q_seq_len) — the per-head attention loop reads the
        # un-duplicated K/V cache.
        aligned_seq_len = ((prefill_seq_len + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
        self.generate_instruction_add_set(self.gpr_seq_len, prefill_seq_len)
        self.generate_instruction_add_set(self.gpr_q_seq_len, q_seq_len)
        self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned_seq_len)
        self._emit_prefill_pos(meta, 0)
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(prefill_program_addr))
        self.stop_capture()
        self.write_captured_instructions_to_dram(preamble_addr)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()

        embedding_tensor = self.get_embedding_for_tokens(prefill_seq)
        self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
        # Proper-GQA per-head causal bias (both folded and legacy paths): one
        # [aligned_seq, aligned_seq] plane shared by every query head (num_kv=1),
        # over the compact seq_len-long KV.
        bias_one_group = torch.full((aligned_seq_len, aligned_seq_len), float("-inf"), dtype=torch.bfloat16)
        valid_mask = torch.tril(torch.ones(aligned_seq_len, aligned_seq_len, dtype=torch.bool))
        bias_one_group.masked_fill_(valid_mask, 0.0)
        bias_one_group[:, prefill_seq_len:] = float("-inf")
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias_one_group)

        print(f"\n--- Profiling: prefill (seq_len={prefill_seq_len}) ---")
        if prefill_checkpoints:
            _pf_cpu_start = time.perf_counter()
            self._start_prefill_workers(prefill_seq_len)
            pf_order, pf_step_ms = self._profile_execute_folded(preamble_addr, prefill_checkpoints, folded_layers)
            self._wait_prefill_workers()
            prefill_cpu_ms = (time.perf_counter() - _pf_cpu_start) * 1e3
            # The prefill program is compiled once at a template seq_len and replayed at the
            # run's seq_len via gpr_seq_len, so its compiled FLOPs describe the template, not
            # this run (run_gemma3_prefill rescales its total the same way).
            _tmpl_seq = int(meta.get("prefill_template_seq_len", prefill_seq_len)) or prefill_seq_len
            _seq_scale = prefill_seq_len / _tmpl_seq
            _align = lambda n: ((n + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
            # Attention carries TWO compile-time shapes, and they rescale differently:
            #   batch = the template seq_len          -> linear, like every other step
            #   KV    = align_lanes(PREFILL_MAX_SEQ_LEN)  -> a fixed max, and the run's real KV
            #           length (align_lanes(seq_len), what gpr_aligned_seq_len holds) is smaller.
            # Scaling by the seq ratio alone leaves the KV dimension pinned at the max and
            # overstates the step; hence the product.
            _pf_attn_aligned = int(meta.get("prefill_attn_aligned_seq_len", 0))
            _attn_scale = (_seq_scale * (_align(prefill_seq_len) / _pf_attn_aligned)
                           if _pf_attn_aligned else _seq_scale)
            pf_step_flops = _step_flops(prefill_checkpoints, folded_layers,
                                        seq_scale=_seq_scale, attn_scale=_attn_scale)
            # Multi-core: the four projection steps run on every engine (column-sharded),
            # the norms, RoPE and attention between them on engine 0.
            prefill_total_ms = self._print_profile_table(f"Prefill  (seq_len={prefill_seq_len})",
                                                         pf_order, pf_step_ms, pf_step_flops, peak_gflops,
                                                         sharded_steps=self._prefill_sharded_steps(),
                                                         peak_1core=peak_gflops)
        else:
            pf_order, pf_step_ms, pf_step_flops = [], {}, {}
            prefill_total_ms = 0.0
            prefill_cpu_ms = 0.0
            print("  (no prefill checkpoints in meta — recompile with --profile to enable)")

        # --- Decoder preamble + inputs, run once per profiled token position ---
        # gpr_seq_len holds the token position the decoder appends its K/V at, and the folded
        # body increments it once per decode step, so entering a decode pass at token position
        # ``pos`` means priming gpr_seq_len with pos-1 (exactly what prefill leaves behind for
        # the first decoded token). Seeding it explicitly is what lets us drop the decoder onto
        # an arbitrary position -- e.g. the long-context point below -- without decoding there.
        token_id = prefill_seq[-1]
        _attn_aligned = int(meta.get("decoder_attn_aligned_seq_len", 0))
        _attn_flops = meta.get("decoder_attn_flops", 0)

        def _profile_decode_at(token_pos: int, label: str):
            """Run one decode step with the KV cache pretending to hold ``token_pos`` tokens and
            return (order, step_ms, step_flops, total_ms). Only the shapes matter here — the
            cache below the current position is whatever the previous pass left in DRAM, so the
            logits are meaningless; this measures the latency of a decode at that context length."""
            aligned = ((token_pos + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
            self.seq_len = token_pos
            self._zero_flash_attention_inputs()
            embedding_tensor = self.get_embedding_for_tokens([token_id])
            self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
            bias_host = torch.full((1, aligned), float("-inf"), dtype=torch.bfloat16)
            bias_host[0, :token_pos] = 0.0
            # unified_attention_core's Q@K^T bias is always "full_matrix" (no broadcast_N), so
            # materialize the same causal-mask row for every group_size query head.
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias_host.repeat(self.group_size, 1))

            self.clear_inst_id()
            self.start_capture()
            self.generate_instruction_add_set(self.gpr_seq_len, token_pos - 1)
            self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned)
            self.generate_instruction_jump_abs(ue_35bit_addr_shifter(decoder_program_addr))
            self.stop_capture()
            self.write_captured_instructions_to_dram(preamble_addr)
            self.clear_capture_buffer()

            print(f"\n--- Profiling: decoder ({label}) ---")
            if self.shard_group is not None:
                # Workers run ONE folded pass then HALT, so they are relaunched for every
                # profiled decode pass and must already be executing when the primary starts:
                # the primary's flag_check has no timeout and would hang forever against
                # unlaunched workers. Single-stepping the primary through its HALT checkpoints
                # is safe -- no checkpoint falls between a flag_set and its matching
                # flag_check, so the per-layer rendezvous stays intact.
                self.shard_group.start_workers(aligned_seq_len=aligned)
            _dec_cpu_start = time.perf_counter()
            order, step_ms = self._profile_execute_folded(
                preamble_addr, decoder_checkpoints, folded_layers, tail_label="output_norm_lm_head")
            cpu_ms = (time.perf_counter() - _dec_cpu_start) * 1e3

            # Decode FLOPs at the KV length this token actually ran at, not the compiled worst case.
            step_flops = _step_flops(decoder_checkpoints, folded_layers, aligned, _attn_aligned)
            total_flops = meta["decoder_total_flops"]
            if _attn_flops and _attn_aligned:
                total_flops = ((total_flops - _attn_flops)
                               + _attn_flops * aligned / _attn_aligned)
            # The post-loop fall-through (final norm + LM head) runs once per token, outside the
            # hardware-looped body, so it has no checkpoint of its own: it is whatever the compiled
            # per-token total has left over after the in-loop steps.
            step_flops["output_norm_lm_head"] = max(total_flops - sum(step_flops.values()), 0.0)
            total_ms = self._print_profile_table(f"Decoder  ({label})", order, step_ms,
                                                 step_flops, peak_gflops,
                                                 sharded_steps=sharded_steps,
                                                 peak_1core=peak_gflops)
            return order, step_ms, step_flops, aligned, total_ms, cpu_ms

        self._zero_kv_cache(start_token=prefill_seq_len)
        first_pos = prefill_seq_len + 1
        order, step_ms, dec_step_flops, aligned_dec, decoder_total_ms, decoder_cpu_ms = _profile_decode_at(
            first_pos, "first token")

        # Second decode pass at a long context: the same folded decoder body, entered at token
        # position LONG_DECODE_PROFILE_POS so the attention step sees a full-length KV cache.
        long_pos = min(LONG_DECODE_PROFILE_POS, self.MAX_CONTEXT_SIZE)
        long_result = None
        if long_pos > first_pos:
            (long_order, long_step_ms, long_step_flops,
             long_aligned, long_total_ms, long_cpu_ms) = _profile_decode_at(
                 long_pos, f"token {long_pos}")
            long_result = {
                "decoder_long_pos": long_pos,
                "decoder_long_total_ms": long_total_ms,
                "decoder_long_cpu_ms": long_cpu_ms,
                "decoder_long_steps": [[n, long_step_ms[n], long_step_flops.get(n, 0.0)]
                                       for n in long_order],
                "decoder_long_aligned_kv": long_aligned,
            }

        if prefill_total_ms > 0:
            print(f"\nPrefill (HW): {prefill_total_ms:.2f} ms  ({prefill_seq_len} tokens)")
        print(f"Decode  (HW): {decoder_total_ms:.2f} ms/tok  ({1000/decoder_total_ms:.2f} tok/s)")
        if long_result:
            _lms = long_result["decoder_long_total_ms"]
            print(f"Decode  (HW, token {long_pos}): {_lms:.2f} ms/tok  ({1000/_lms:.2f} tok/s)")

        result = {
            "prefill_size_kb": round(meta["prefill_program_size"] / 1024, 1),
            "decoder_size_kb": round(meta["decoder_program_size"] / 1024, 1),
            "prefill_tokens": prefill_seq_len,
            "prefill_total_ms": prefill_total_ms,
            "prefill_cpu_ms": prefill_cpu_ms,
            "prefill_steps": [[n, pf_step_ms[n], pf_step_flops.get(n, 0.0)] for n in pf_order],
            "decoder_total_ms": decoder_total_ms,
            "decoder_cpu_ms": decoder_cpu_ms,
            "decoder_steps": [[n, step_ms[n], dec_step_flops.get(n, 0.0)] for n in order],
            "decoder_aligned_kv": aligned_dec,
            # Steps that ran on every engine at once; the summary scores only these against
            # the aggregate peak. {step: engines} -- how many engines each step really ran on.
            # Decode and prefill share step names but not their sharding, hence two maps.
            "sharded_steps": dict(sharded_steps),
            "prefill_sharded_steps": self._prefill_sharded_steps(),
        }
        if long_result:
            result.update(long_result)
        return result

    # Prefill profile steps holding a column-sharded projection round (the rest is engine 0).
    PREFILL_SHARDED_STEPS = ("qkv_proj_vcache", "o_proj_post_attn_norm_residual",
                             "mlp_gateup_gelu_mul", "mlp_down_post_ffn_norm_residual")

    def _prefill_sharded_steps(self) -> dict:
        """{step: engines} for the prefill profile; empty when prefill is single-engine."""
        if not self._prefill_sharded():
            return {}
        return dict.fromkeys(self.PREFILL_SHARDED_STEPS, self.multi_core)

    def _emit_prefill_pos(self, meta: dict, pos: int) -> None:
        """Preamble: prime the folded prefill's position register with the first row's position."""
        reg = meta.get("prefill_pos_reg")
        if reg is None:
            if pos:
                raise RuntimeError("this gemma3 program has no prefill position register; recompile it")
            return
        self.generate_instruction_add_set(int(reg), int(pos))

    def _start_prefill_workers(self, seq_len: int, pos: int = 0) -> None:
        """Launch the sharded-prefill workers, priming each one's runtime row count.

        Call right before the primary's prefill program on EVERY run: the workers park on
        the primary's first release, and each run ends with them halted.
        """
        if not self._prefill_sharded():
            return
        addrs = getattr(self, "_prefill_worker_addrs", None)
        if not addrs:
            raise RuntimeError("sharded prefill: no worker programs -- compile_gemma3() first "
                               "(multi-core images are always rebuilt with their workers)")
        kv_regs = getattr(self, "_prefill_worker_kv_regs", None) or [None] * len(self._prefill_worker_m_regs)
        kv_words = ue_35bit_addr_shifter(int(pos) * self.k_size)    # V write cursor: row P of layer 0
        self.shard_group.start_workers(
            addrs, gpr_sets_by_worker=[[(r, seq_len)] + ([(kv, kv_words)] if kv is not None else [])
                                       for r, kv in zip(self._prefill_worker_m_regs, kv_regs)])

    def _wait_prefill_workers(self, timeout: float = 30.0) -> None:
        """Wait for every prefill worker to HALT (they finish with the primary's last join)."""
        if not self._prefill_sharded():
            return
        for w in self.shard_group.workers:
            w.wait_queue(timeout)

    def run_gemma3_prefill(self, numeric: bool = False) -> dict:
        """Load the unified instruction image once and run prefill only.

        The cached gemma3_program.bin is seq_len-agnostic; the runtime prefill_seq_len is
        applied via a small preamble program compiled fresh per run that primes three GPRs
        (gpr_seq_len, gpr_q_seq_len, gpr_aligned_seq_len) and then unconditional-jumps into the cached
        prefill program.

        Returns a context dict consumed by :meth:`run_gemma3_decode`, which can be called
        repeatedly against the same prefill (same KV cache, no recompile/re-prefill) to get
        multiple independent decode passes — e.g. for a stability/regression loop that wants to
        amortize the (comparatively expensive) prefill+numeric-reference cost across many runs.
        """
        if self.legacy:
            prefill_seq_len = len(self.prefill_seq) - 1
            matmatmul_tag = "_matmatmul" if self.matmatmul else ""
            matmatmul_tag += "_prefill_twopass" if self.two_pass_prefill else ""
            meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3_legacy{matmatmul_tag}_{prefill_seq_len}_program.json")
        elif self.matmatmul or self.two_pass_prefill:
            mode_tag = ("_matmatmul" if self.matmatmul else "") + ("_prefill_twopass" if self.two_pass_prefill else "")
            mode_tag += self._mc_tag()
            meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3{mode_tag}_program.json")
        else:
            meta_path = os.path.join(self.script_dir, f"gemma3_bin/gemma3{self._mc_tag()}_program.json")
        with open(meta_path) as f:
            meta = json.load(f)
        self.load_program_instructions_from_file(os.path.join(self.script_dir, meta["instruction_bin"]))
        preamble_addr = self.get_program_dram_addr()

        prefill_program_addr = _parse_offset(meta["prefill_program_start_addr"])
        # FLOPs in meta are scaled to compile-time template seq_len; we rescale per actual seq_len below.
        flops_prefill_template = meta["prefill_template_flops"]
        template_prefill_seq_len = int(meta["prefill_template_seq_len"])

        decoder_program_addr = _parse_offset(meta["decoder_program_start_addr"])
        decoder_flops_per_token = meta["decoder_total_flops"]
        decoder_attn_flops = meta.get("decoder_attn_flops", 0)
        decoder_attn_aligned = int(meta.get("decoder_attn_aligned_seq_len", 0))

        prefill_seq = self.prefill_seq
        if prefill_seq is None:
            prefill_seq = tuple(self._cfg["default_prefill_tokens"])
        if len(prefill_seq) <= 1:
            raise ValueError("Prefill sequence must have at least 2 tokens.")
        # Prefill program processes all but the last token (the last one feeds the decoder).
        prefill_seq = prefill_seq[:-1]
        prefill_seq_len = len(prefill_seq)
        # A continued conversation (_prefill_start = P) prefills only rows [P, end): the
        # K/V cache already holds the earlier turns. A span longer than the program's
        # PREFILL_MAX_SEQ_LEN rows runs as several chunks, each at its own position.
        start = int(getattr(self, "_prefill_start", 0) or 0)
        if not 0 <= start < prefill_seq_len:
            raise ValueError(f"prefill start {start} is outside the {prefill_seq_len}-row prompt")
        if prefill_seq_len > self.MAX_CONTEXT_SIZE - 1:
            raise ValueError(f"a {prefill_seq_len + 1}-token prompt leaves no room in the "
                             f"{self.MAX_CONTEXT_SIZE}-token context")
        cap = max(1, int(self.PREFILL_MAX_SEQ_LEN))
        n_chunks = -(-(prefill_seq_len - start) // cap)
        base, rem = divmod(prefill_seq_len - start, n_chunks)
        chunks, off = [], start
        for i in range(n_chunks):
            ln = base + (1 if i < rem else 0)
            chunks.append((off, ln))
            off += ln

        print(f"\n--- Starting prefill (rows [{start}, {prefill_seq_len}) in {len(chunks)} chunk(s)) ---")
        print(f"Prompt ({len(self.prefill_seq)}) tokens: {self.prefill_seq[start:]}")

        latency_hw_prefill, flops_prefill_total, flop_rate_hw_prefill = 0.0, 0, None
        timer = time.perf_counter()
        for pos, seq_len in chunks:
            # Rough FLOPs rescale (linear in seq_len for the bulk of the work).
            flops_prefill = flops_prefill_template * seq_len // max(template_prefill_seq_len, 1)
            q_seq_len = seq_len * self.group_size
            # Proper GQA: gpr_aligned_seq_len holds the compact KV length this chunk attends:
            # every cached row before it plus its own.
            kv_len = pos + seq_len
            aligned_seq_len = ((kv_len + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

            # ----- Runtime preamble: prime the GPRs, then jump into the cached prefill -----
            self.clear_inst_id()
            self.start_capture()
            self.generate_instruction_add_set(self.gpr_seq_len, seq_len)
            self.generate_instruction_add_set(self.gpr_q_seq_len, q_seq_len)
            self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned_seq_len)
            self._emit_prefill_pos(meta, pos)
            # Unconditional absolute jump into the cached prefill program.
            self.generate_instruction_jump_abs(ue_35bit_addr_shifter(prefill_program_addr))
            self.stop_capture()
            _preamble_issues = user_dma_core.check_isa_jumps(
                self.capture_buffer, preamble_addr, name="prefill_preamble"
            )
            if _preamble_issues:
                raise RuntimeError(
                    f"Prefill preamble jump violations: {_preamble_issues}"
                )
            self.write_captured_instructions_to_dram(preamble_addr)
            self.clear_capture_buffer()

            embedding_tensor = self.get_embedding_for_tokens(prefill_seq[pos:pos + seq_len])
            self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
            # Proper-GQA per-head causal bias, shared by every query head (num_kv=1): query
            # row i is position pos+i and attends cached rows [0, pos+i]. Row pitch is the
            # runtime aligned KV length. A chunk at 0 writes the whole aligned square (as
            # before); a later one its own rows.
            rows = aligned_seq_len if pos == 0 else seq_len
            _i = torch.arange(rows).unsqueeze(1) + pos
            _j = torch.arange(aligned_seq_len).unsqueeze(0)
            valid_mask = (_j <= _i) if not self.causal_mask_upper else (_j >= _i)
            bias_one_group = torch.full((rows, aligned_seq_len), float("-inf"), dtype=torch.bfloat16)
            bias_one_group.masked_fill_(valid_mask, 0.0)
            bias_one_group[:, kv_len:] = float("-inf")
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias_one_group)
            # Execute from the preamble; preamble jumps into cached prefill, which HALTs on completion.
            self._start_prefill_workers(seq_len, pos)
            _lat, _rate = self.program_execute(preamble_addr, flops=flops_prefill)
            self._wait_prefill_workers()
            latency_hw_prefill += _lat
            flops_prefill_total += flops_prefill
        self.allocate_program_dram(INSTRUCTION_SIZE_BYTES * 8)      # the preamble's slot
        latency_prefill = time.perf_counter() - timer
        if latency_hw_prefill:
            flop_rate_hw_prefill = flops_prefill_total / (latency_hw_prefill * 1e3)
        self.seq_len = prefill_seq_len
        self._prefill_rows = prefill_seq_len - start
        self._prefill_chunks = len(chunks)
        print(f"Prefill execute done in {latency_prefill:.2f} seconds, start decoding...\n")

        _ref_kv = None
        _dec_new_kv = None
        if numeric:
            _ref_cache_key = (tuple(prefill_seq), self.prefill_seq[-1], self.LAYER_SIZE)
            _cached = getattr(self, "_numeric_ref_cache", None)
            if _cached is not None and _cached[0] == _ref_cache_key:
                _original_print("[Numeric] Reusing cached host prefill/first-decode references (prompt unchanged).")
                _ref_kv, _dec_new_kv = _cached[1]
            else:
                from gemma3_numeric import Gemma3_NumericEngine
                _original_print("[Numeric] Running host prefill and first-decode references...")
                # Host-only reference: initialize_model=False skips weight_init()/tensor_init(),
                # which would re-upload the weights and re-allocate DRAM on the board mid-run.
                _num_ue = Gemma3_NumericEngine(script_dir=self.script_dir, local_weights=self.local_weights,
                                               initialize_model=False)
                _num_ue.embedding_weight = self.embedding_weight
                _, _ref_kv = _num_ue._compute_torch_prefill(tuple(prefill_seq), self.LAYER_SIZE)
                _, _dec_new_kv = _num_ue._compute_torch_decoder(self.prefill_seq[-1], _ref_kv, self.LAYER_SIZE)
                self._numeric_ref_cache = (_ref_cache_key, (_ref_kv, _dec_new_kv))

        return {
            "meta": meta,
            "preamble_addr": preamble_addr,
            "decoder_program_addr": decoder_program_addr,
            "decoder_flops_per_token": decoder_flops_per_token,
            "decoder_attn_flops": decoder_attn_flops,
            "decoder_attn_aligned_seq_len": decoder_attn_aligned,
            "prefill_seq_len": prefill_seq_len,
            "latency_prefill": latency_prefill,
            "latency_hw_prefill": latency_hw_prefill,
            "flops_prefill_total": flops_prefill_total,
            "flop_rate_hw_prefill": flop_rate_hw_prefill,
            "numeric": numeric,
            "_ref_kv": _ref_kv,
            "_dec_new_kv": _dec_new_kv,
        }

    def run_gemma3_decode(self, ctx: dict) -> dict:
        """Run one decode pass (prompt token -> stop token) against a prefill context returned
        by :meth:`run_gemma3_prefill`. Resets ``self.seq_len`` back to the prefill length on
        entry, so repeated calls against the same ``ctx`` reuse the same prefill KV cache
        (overwriting the same post-prefill DRAM slots each time) instead of re-running prefill.
        """
        meta = ctx["meta"]
        preamble_addr = ctx["preamble_addr"]
        decoder_program_addr = ctx["decoder_program_addr"]
        decoder_flops_per_token = ctx["decoder_flops_per_token"]
        decoder_attn_flops = ctx.get("decoder_attn_flops", 0)
        decoder_attn_aligned = ctx.get("decoder_attn_aligned_seq_len", 0)

        def _token_flops(aligned_kv_len: int):
            """Decode FLOPs for ONE token at a real 64-aligned KV length.

            The compiled constant costs attention at align_lanes(MAX_CONTEXT_SIZE) — the worst
            case — because the decoder program is KV-length-agnostic (the real length only
            reaches the hardware through gpr_aligned_seq_len). Everything else in a decode
            step (projections, MLP, LM head; all M=1) is genuinely position-invariant, so
            only the attention term is rescaled, and it is linear in the KV length."""
            if not isinstance(decoder_flops_per_token, (int, float)):
                return None
            if not decoder_attn_flops or not decoder_attn_aligned:
                return decoder_flops_per_token          # pre-split cache: worst case, as before
            base = decoder_flops_per_token - decoder_attn_flops
            return base + decoder_attn_flops * aligned_kv_len / decoder_attn_aligned
        prefill_seq_len = ctx["prefill_seq_len"]
        latency_prefill = ctx["latency_prefill"]
        latency_hw_prefill = ctx["latency_hw_prefill"]
        flop_rate_hw_prefill = ctx.get("flop_rate_hw_prefill")
        numeric = ctx["numeric"]
        _ref_kv = ctx["_ref_kv"]
        _dec_new_kv = ctx["_dec_new_kv"]

        self.seq_len = prefill_seq_len

        snr_k_new = snr_v_new = None
        snr_k_pre = snr_v_pre = None

        if numeric and _ref_kv is not None:
            # Checkpoint the prefill KV cache right before this decode pass starts
            hw_k = self.dma_from_accelerator_memory(self.LAYER0_K_ROPE_DRAM,
                (self.LAYER_SIZE * self.MAX_CONTEXT_SIZE, self.head_dim))
            hw_v = self.dma_from_accelerator_memory(self.LAYER0_V_DRAM,
                (self.LAYER_SIZE * self.MAX_CONTEXT_SIZE, self.head_dim))
            hw_k_valid = torch.cat([hw_k[l * self.MAX_CONTEXT_SIZE : l * self.MAX_CONTEXT_SIZE + prefill_seq_len]
                                    for l in range(self.LAYER_SIZE)], dim=0)
            hw_v_valid = torch.cat([hw_v[l * self.MAX_CONTEXT_SIZE : l * self.MAX_CONTEXT_SIZE + prefill_seq_len]
                                    for l in range(self.LAYER_SIZE)], dim=0)
            ref_k_pre = torch.cat([_ref_kv[l]["k_rope"] for l in range(self.LAYER_SIZE)], dim=0)
            ref_v_pre = torch.cat([_ref_kv[l]["v"]      for l in range(self.LAYER_SIZE)], dim=0)
            snr_k_pre = calculate_snr(ref_k_pre, hw_k_valid)
            snr_v_pre = calculate_snr(ref_v_pre, hw_v_valid)
            _original_print(f"[Numeric/Prefill KV]  K SNR={snr_k_pre:.2f} dB  V SNR={snr_v_pre:.2f} dB")

        print("\n--- Starting decoder ---")
        timer = time.perf_counter()
        token_id = self.prefill_seq[-1]
        global _SILENT_MODE
        max_seq_len = self.MAX_CONTEXT_SIZE
        # Optional cap on generated tokens (a driver such as the web server sets it).
        _limit = getattr(self, "max_new_tokens", None)
        if _limit:
            max_seq_len = min(max_seq_len, self.seq_len + int(_limit))
        # Optional per-token hook: on_token(token_id, text) -> True stops generation.
        _on_token = getattr(self, "on_token", None)
        total_latency, total_flop_rate = 0, 0
        decoder_token_cnt = 0
        hw_decode_lats_us: list[float] = []
        first_token_flops = last_token_flops = None
        decoded_text = ""

        # Two-region live counter: pin the bottom terminal row as a status line via
        # an ANSI scroll region; tokens stream in the area above it and the counter
        # refreshes in place. Only when stdout is a real TTY (skip when piped/redirected).
        import shutil
        _use_status = sys.stdout.isatty()
        def _status_setup():
            rows = shutil.get_terminal_size().lines
            sys.stdout.write(f"\033[1;{rows - 1}r")   # scroll region = rows 1..rows-1
            sys.stdout.write(f"\033[{rows - 1};1H")   # park cursor at bottom of region
            sys.stdout.flush()
        def _status_update():
            rows = shutil.get_terminal_size().lines
            elapsed = time.perf_counter() - timer
            rate = decoder_token_cnt / elapsed if elapsed > 0 else 0.0
            sys.stdout.write("\0337")                 # save cursor
            sys.stdout.write(f"\033[{rows};1H\033[2K") # bottom row, clear it
            sys.stdout.write(f" decoding… {decoder_token_cnt} tokens  (pos {self.seq_len}/{max_seq_len})  "
                             f"{elapsed:.1f}s  {rate:.1f} tok/s")
            sys.stdout.write("\0338")                 # restore cursor
            sys.stdout.flush()
        def _status_teardown():
            rows = shutil.get_terminal_size().lines
            sys.stdout.write("\033[r")                # reset scroll region
            sys.stdout.write(f"\033[{rows};1H\033[2K") # clear the status row
            sys.stdout.flush()
        if _use_status:
            _status_setup()

        while self.seq_len < max_seq_len:
            decoder_token_cnt += 1
            _SILENT_MODE = True
            self.seq_len += 1
            aligned_seq_len_q = ((self.seq_len + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
            # Workers run one folded pass per token and HALT, so they are relaunched each
            # token; they immediately block on the primary's first release flag.
            if self.shard_group is not None:
                # Sharded attention needs this token's KV length; the workers' bodies are
                # compiled once, so it arrives through their per-token preamble.
                self.shard_group.start_workers(aligned_seq_len=aligned_seq_len_q)
            flops_hw = _token_flops(aligned_seq_len_q)
            if decoder_token_cnt == 1:
                first_token_flops = flops_hw
            last_token_flops = flops_hw

            # Host interuption only for each decoded token to handle argmax result
            embedding_tensor = self.get_embedding_for_tokens([token_id])
            self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
            bias_host = torch.full((1, aligned_seq_len_q), float("-inf"), dtype=torch.bfloat16)
            bias_host[0, :self.seq_len] = 0.0
            # unified_attention_core's Q@K^T bias is always "full_matrix" (no broadcast_N), so
            # materialize the same causal-mask row for every group_size query head.
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_DRAM, bias_host.repeat(self.group_size, 1))

            self.clear_inst_id()
            self.start_capture()
            # This token's position: decode appends its K/V there and advances the
            # register itself, but priming it every step keeps a decode correct after
            # any prefill (a chunk, a continued conversation) or an earlier decode pass.
            self.generate_instruction_add_set(self.gpr_seq_len, self.seq_len - 1)
            self.generate_instruction_add_set(self.gpr_aligned_seq_len, aligned_seq_len_q)
            self.generate_instruction_jump_abs(ue_35bit_addr_shifter(decoder_program_addr))
            self.stop_capture()
            # Check only on the first decode step; the stub is identical every step.
            if decoder_token_cnt == 1:
                _stub_issues = user_dma_core.check_isa_jumps(
                    self.capture_buffer, preamble_addr, name="decoder_stub"
                )
                if _stub_issues:
                    raise RuntimeError(
                        f"Decoder stub jump violations: {_stub_issues}"
                    )
            self.write_captured_instructions_to_dram(preamble_addr)
            self.clear_capture_buffer()

            latency, flop_rate_program = self.program_execute(preamble_addr, flops=flops_hw)
            hw_decode_lats_us.append(latency)
            total_latency += latency
            total_flop_rate += flop_rate_program

            if numeric and decoder_token_cnt == 1 and _dec_new_kv is not None:
                hw_k_dec = self.dma_from_accelerator_memory(self.LAYER0_K_ROPE_DRAM,
                    (self.LAYER_SIZE * self.MAX_CONTEXT_SIZE, self.head_dim))
                hw_v_dec = self.dma_from_accelerator_memory(self.LAYER0_V_DRAM,
                    (self.LAYER_SIZE * self.MAX_CONTEXT_SIZE, self.head_dim))
                hw_k_new = torch.cat(
                    [hw_k_dec[l * self.MAX_CONTEXT_SIZE + prefill_seq_len :
                               l * self.MAX_CONTEXT_SIZE + prefill_seq_len + 1]
                     for l in range(self.LAYER_SIZE)], dim=0)
                hw_v_new = torch.cat(
                    [hw_v_dec[l * self.MAX_CONTEXT_SIZE + prefill_seq_len :
                               l * self.MAX_CONTEXT_SIZE + prefill_seq_len + 1]
                     for l in range(self.LAYER_SIZE)], dim=0)
                ref_k_new = torch.cat([_dec_new_kv[l]["k_rope"] for l in range(self.LAYER_SIZE)], dim=0)
                ref_v_new = torch.cat([_dec_new_kv[l]["v"]      for l in range(self.LAYER_SIZE)], dim=0)
                snr_k_new = calculate_snr(ref_k_new, hw_k_new)
                snr_v_new = calculate_snr(ref_v_new, hw_v_new)
                _original_print(f"[Numeric/Decoder step 1 KV]  K SNR={snr_k_new:.2f} dB  V SNR={snr_v_new:.2f} dB")

            token_id = (self.shard_group.global_argmax(self.sharded_lm_head, self.LOGITS_DRAM)
                        if self.shard_group is not None
                        else self.get_arg_max_index())
            token_char = self.tokenizer.decode([token_id])
            _SILENT_MODE = False
            if token_id in [1, self._end_of_turn_token_id]:
                if _use_status:
                    _status_teardown()
                print(f"\nStop token {token_id} reached.")
                break
            decoded_text += token_char
            print(token_char, end="", flush=True)
            if _use_status:
                _status_update()
            if _on_token is not None and _on_token(token_id, token_char):
                if _use_status:
                    _status_teardown()
                break
        else:
            if _use_status:
                _status_teardown()

        latency_decoder = time.perf_counter() - timer
        tokens_decoded = decoder_token_cnt
        # The last sampled token was never fed back: its K/V is not cached (a continued
        # conversation feeds it first; self.seq_len is the number of cached positions).
        self._decode_last_token_id = int(token_id)
        print(f"\nDecoder done in {latency_prefill + latency_decoder:.2f}s, "
              f"speed: {tokens_decoded / latency_decoder:.2f} tokens/s, "
              f"total {self.seq_len} tokens.")

        hw_decode_avg_ms  = sum(hw_decode_lats_us) / len(hw_decode_lats_us) / 1e3 if hw_decode_lats_us else 0.0
        hw_decode_first_ms = hw_decode_lats_us[0] / 1e3 if hw_decode_lats_us else 0.0
        hw_decode_total_us = sum(hw_decode_lats_us)
        # Attention cost grows linearly with the KV length and every other decode term is
        # constant, so the mean per-token FLOPs over the run is the midpoint of the first and
        # last tokens -- no need to sum the per-token values.
        avg_token_flops = (
            (first_token_flops + last_token_flops) / 2
            if first_token_flops is not None and last_token_flops is not None
            else decoder_flops_per_token
        )
        decoder_gflops = (
            avg_token_flops * len(hw_decode_lats_us)
            / (hw_decode_total_us * 1e3)
            if (
                hw_decode_total_us > 0
                and isinstance(decoder_flops_per_token, (int, float))
            )
            else 0.0
        )
        _original_print(
            f"Report FLOPS for decoder execution: {decoder_gflops:.2f} GFLOPS"
        )
        cpu_decode_avg_ms = latency_decoder * 1e3 / tokens_decoded if tokens_decoded else 0.0
        _original_print("\n=== Performance Summary ===")
        _original_print(f"Instruction size  : prefill={meta['prefill_program_size']/1024:.1f} kB  decoder={meta['decoder_program_size']/1024:.1f} kB  total={(meta['prefill_program_size']+meta['decoder_program_size'])/1024:.1f} kB")
        _original_print(f"Prefill ({prefill_seq_len} tokens): HW={latency_hw_prefill/1e3:,.1f} ms  CPU={latency_prefill*1e3:,.1f} ms")
        _original_print(f"Decode 1st token  : HW={hw_decode_first_ms:,.1f} ms/tok  ({1000/hw_decode_first_ms:.2f} tok/s)")
        _original_print(f"Decode  ({tokens_decoded} tokens): HW={hw_decode_avg_ms:,.1f} ms/tok  CPU={cpu_decode_avg_ms:,.1f} ms/tok  ({tokens_decoded/latency_decoder:.2f} tok/s)")
        peak_tokens_per_s = 1000.0 / hw_decode_first_ms if hw_decode_first_ms > 0 else 0.0
        avg_tokens_per_s = tokens_decoded / latency_decoder if latency_decoder > 0 else 0.0
        result = {
            "prefill_tokens": prefill_seq_len,
            "total_tokens": self.seq_len,
            "decoded_text": decoded_text,
            "decoded_tokens": tokens_decoded,
            "tokens_decoded": tokens_decoded,
            "prefill_gflops": round(flop_rate_hw_prefill, 2) if flop_rate_hw_prefill else None,
            "avg_tokens_per_s": avg_tokens_per_s,
            "peak_tokens_per_s": peak_tokens_per_s,
            "prefill_speed_tok_s": prefill_seq_len / latency_prefill if latency_prefill > 0 else 0.0,
            "decode_speed_tok_s": avg_tokens_per_s,
            "prefill_size_kb": round(meta["prefill_program_size"] / 1024, 1),
            "decoder_size_kb": round(meta["decoder_program_size"] / 1024, 1),
            "prefill_hw_ms": latency_hw_prefill / 1e3,
            "prefill_cpu_ms": latency_prefill * 1e3,
            "decode_first_hw_ms": hw_decode_first_ms,
            "decode_avg_hw_ms": hw_decode_avg_ms,
            "decode_avg_cpu_ms": cpu_decode_avg_ms,
            "decoder_gflops": round(decoder_gflops, 2),
            "snr_k_pre": snr_k_pre,
            "snr_v_pre": snr_v_pre,
            "snr_k_new": snr_k_new,
            "snr_v_new": snr_v_new,
            # Shared report keys (model_auto_test.py); "input" is filled in by main().
            # GFLOP are the counts behind the two "Report FLOPS" lines: prefill = template
            # FLOPs rescaled to the rows that ran, decode = mean per-token FLOPs x decode steps.
            # decode_first_tok_s is the HW-latency rate of the first decode step,
            # decode_avg_tok_s the wall-clock average printed above.
            **_shared_report(
                None, self.multi_core,
                [("prefill", latency_hw_prefill / 1e6,
                  ctx["flops_prefill_total"] / 1e9 if "flops_prefill_total" in ctx else None),
                 ("decode", hw_decode_total_us / 1e6,
                  avg_token_flops * len(hw_decode_lats_us) / 1e9
                  if isinstance(avg_token_flops, (int, float)) else None)],
                prefill_tokens=prefill_seq_len, decoded_tokens=tokens_decoded,
                decode_first_tok_s=peak_tokens_per_s if hw_decode_lats_us else None,
                decode_avg_tok_s=avg_tokens_per_s if tokens_decoded else None),
        }
        # host wall time per stage, which the harness uses for its rates
        result["stages"][0]["wall_s"] = round(latency_prefill, 6)
        result["stages"][1]["wall_s"] = round(latency_decoder, 6)
        return result

    def run_gemma3(self, numeric: bool = False) -> dict:
        """Convenience wrapper: run one prefill pass, then one decode pass against it.

        For repeated decode passes against the same prefill (e.g. a stability/regression loop),
        call :meth:`run_gemma3_prefill` once and :meth:`run_gemma3_decode` per iteration instead.
        """
        ctx = self.run_gemma3_prefill(numeric=numeric)
        return self.run_gemma3_decode(ctx)

    def _summary_head_lines(self, args, cores: int, prefill_kb, decoder_kb, title: str):
        """Common head of both Markdown summaries -- device/clock/cores, weight sizes and
        program-image sizes. Reads no FPGA state beyond the version register, so it is cheap
        to call after a run.

        Returns ``(lines, peak_1core, peak_all)``. Both peaks are reported because only the
        SHARDED step runs on every engine: scoring an unsharded, single-engine step against
        the aggregate would make it look 1/cores as efficient as it really is."""
        hw_info = user_dma_core.configured_hardware_info()
        clock_ns = 1000.0 / hw_info.frequency_mhz
        freq_mhz = hw_info.frequency_mhz
        peak_1core = freq_mhz * 0.128            # freq(MHz) * 128 MAC/cyc / 1000
        peak_gflops = peak_1core * cores         # aggregate, all engines busy
        try:
            hw_version = self.user_read_reg32(user_dma_core.UE_FPGA_VERSION_ADDR) & 0xFFFFFFFF
            hw_version_str = f"0x{hw_version:08x}"
        except Exception as e:
            hw_version_str = f"(read failed: {e})"

        # Weights.
        weight_bin_path = os.path.join(self.script_dir, self._weights_bin_rel)
        weight_bin_size = os.path.getsize(weight_bin_path) if os.path.exists(weight_bin_path) else 0
        total_weight_dram_mb = self.get_params_dram_usage() / (1024 * 1024)
        combined_kb = (prefill_kb or 0) + (decoder_kb or 0)

        def _mb(n):
            return f"{n / (1024 * 1024):.2f} MB" if n else "n/a"
        def _kb(v):
            return f"{v:.1f} KB" if v is not None else "n/a"

        L = []
        L.append(f"# {title} run summary")
        L.append("")
        L.append(f"- **HW version:** {hw_version_str}")
        L.append(f"- **Hardware info register:** {user_dma_core.hardware_info_summary()}")
        L.append(f"- **--dev:** {args.dev}")
        L.append(f"- **Clock / frequency:** {clock_ns:.4f} ns ({freq_mhz:.1f} MHz)")
        L.append(f"- **Cores:** {cores}")
        L.append(f"- **Peak throughput (1 core):** {peak_1core:.2f} GFLOPS "
                 f"({freq_mhz:.1f} MHz × 128)")
        if cores > 1:
            L.append(f"- **Peak throughput ({cores} cores):** {peak_gflops:.2f} GFLOPS "
                     f"({freq_mhz:.1f} MHz × 128 × {cores})")
        L.append("")
        L.append("## Weights")
        L.append("")
        L.append(f"- **Weight bin:** `{os.path.basename(weight_bin_path)}` — {_mb(weight_bin_size)}")
        L.append(f"- **Total weight DRAM (quantized, on FPGA):** {total_weight_dram_mb:.1f} MB")
        L.append("")
        L.append("## Program image")
        L.append("")
        L.append(f"- **Prefill program:** {_kb(prefill_kb)}")
        L.append(f"- **Decoder program:** {_kb(decoder_kb)}")
        L.append(f"- **Combined program image:** {_kb(combined_kb)}")
        L.append("")
        return L, peak_1core, peak_gflops

    def write_profile_summary(self, out_path: str, args, profile_result: dict, cores: int = 1,
                              title: str = "gemma3_test") -> str:
        """Write the ``--profile`` Markdown summary: the same device/weights/program-image head
        as :meth:`write_run_summary`, with the throughput and prompt/output sections replaced by
        the two per-step HW-latency tables (prefill, and the first decoded token) that
        run_gemma3_profile prints. Returns the written path."""
        L, peak_1core, peak_all = self._summary_head_lines(
            args, cores, profile_result.get("prefill_size_kb"),
            profile_result.get("decoder_size_kb"), title)
        # Only the sharded step spreads across engines; everything else is single-engine, so
        # each row is scored against the peak that its own step could actually reach.
        # Per table: prefill and decode checkpoints carry the same names
        # (qkv_proj_vcache, mlp_gateup_gelu_mul, ...) but are sharded differently, so each
        # table gets its own {step: engines} map.
        _ds = profile_result.get("sharded_steps") or {}
        # {step: engines}. Older metadata stored a plain list of names; fall back to
        # "all cores" for those so an old profile still renders.
        decode_sharded = _ds if isinstance(_ds, dict) else dict.fromkeys(_ds, cores)

        def _table(heading: str, steps, total_ms: float, sharded=frozenset()) -> None:
            L.append(f"## {heading}")
            L.append("")
            if not steps:
                L.append("(no checkpoints in meta — recompile with --profile to enable)")
                L.append("")
                return
            total_flops = sum((s[2] if len(s) > 2 else 0.0) for s in steps)
            L.append("| Step | ms | % | GFLOP | GFLOPS | % peak | vs |")
            L.append("|---|---:|---:|---:|---:|---:|---|")

            def _engines(name):
                """How many engines actually ran this step (1 when it is not sharded)."""
                n = sharded.get(name, 1) if isinstance(sharded, dict) else (
                    cores if name in sharded else 1)
                return max(int(n), 1)

            def _row(name, ms, flops, bold=False, engines=1, peak=None, label=None):
                pct = ms / total_ms * 100 if total_ms > 0 else 0.0
                gf = flops / (ms * 1e6) if (flops and ms > 0) else 0.0
                if peak is None:
                    peak = peak_1core * engines
                    label = f"{engines} core" + ("s" if engines > 1 else "")
                util = gf / peak * 100 if (gf and peak) else 0.0
                b = "**" if bold else ""
                cells = [f"{b}{name}{b}", f"{b}{ms:.3f}{b}", f"{b}{pct:.1f}%{b}",
                         f"{b}{flops / 1e9:.3f}{b}" if flops else "n/a",
                         f"{b}{gf:.2f}{b}" if gf else "n/a",
                         f"{b}{util:.1f}%{b}" if util else "n/a",
                         label if gf else "n/a"]
                L.append("| " + " | ".join(cells) + " |")

            for step in steps:
                _row(step[0], step[1], step[2] if len(step) > 2 else 0.0,
                     engines=_engines(step[0]))
            # The total mixes sharded and unsharded work, so neither peak alone is honest.
            # Score it against the FLOP-WEIGHTED peak -- the throughput this step mix could
            # reach if every step hit its own ceiling. Formally sum(F) / sum(F_i / peak_i),
            # which collapses to peak_1core when nothing is sharded and to peak_all when
            # everything is. Without it, adding shards makes the Total row look worse.
            _den = sum((s[2] if len(s) > 2 else 0.0) / (peak_1core * _engines(s[0]))
                       for s in steps)
            _blend = (total_flops / _den) if _den else peak_1core
            _row("Total", total_ms, total_flops, bold=True, peak=_blend,
                 label=f"blend ({_blend / peak_1core:.1f} cores eff.)")
            L.append("")

        pf_tokens = profile_result.get("prefill_tokens")
        pf_ms = profile_result.get("prefill_total_ms") or 0.0
        dec_ms = profile_result.get("decoder_total_ms") or 0.0

        # Both programs are folded (one body hardware-looped layer_size×), so each table is a
        # per-step total across ALL layers, not a per-layer breakdown.
        # Multi-core prefill shards its projection steps; the rest scores against one core.
        _table(f"Prefill profile (seq_len={pf_tokens if pf_tokens is not None else 'n/a'}, "
               f"HW latency summed over all layers)",
               profile_result.get("prefill_steps", []), pf_ms,
               sharded=profile_result.get("prefill_sharded_steps") or {})
        _kv = profile_result.get("decoder_aligned_kv")
        _table("Decode profile (first token"
               + (f", aligned KV={_kv}" if _kv else "")
               + ", HW latency summed over all layers)",
               profile_result.get("decoder_steps", []), dec_ms, sharded=decode_sharded)
        # Optional second decode table: the same decoder body entered at a long token position,
        # so its attention step runs against a full-length KV cache.
        long_pos = profile_result.get("decoder_long_pos")
        long_ms = profile_result.get("decoder_long_total_ms") or 0.0
        if long_pos:
            _lkv = profile_result.get("decoder_long_aligned_kv")
            _table(f"Decode profile (token {long_pos}"
                   + (f", aligned KV={_lkv}" if _lkv else "")
                   + ", HW latency summed over all layers)",
                   profile_result.get("decoder_long_steps", []), long_ms, sharded=decode_sharded)

        L.append("## Totals")
        L.append("")
        if pf_ms > 0:
            L.append(f"- **Prefill (HW):** {pf_ms:.2f} ms "
                     f"({pf_tokens if pf_tokens is not None else 'n/a'} tokens)")
        if dec_ms > 0:
            L.append(f"- **Decode (HW):** {dec_ms:.2f} ms/tok ({1000 / dec_ms:.2f} tok/s)")
        if long_ms > 0:
            L.append(f"- **Decode (HW, token {long_pos}):** {long_ms:.2f} ms/tok "
                     f"({1000 / long_ms:.2f} tok/s)")
        L.append("")

        with open(out_path, "w") as f:
            f.write("\n".join(L))
        return out_path

    def write_run_summary(self, out_path: str, args, run_result: dict, cores: int = 1,
                          title: str = "gemma3_test") -> str:
        """Write a per-run Markdown performance summary (device info, weight/program
        sizes, prefill + decode HW latency/throughput, and the prompt/decoded text),
        built from ``run_result`` (the run_gemma3_decode dict) plus cheap host-side
        bookkeeping. No FPGA program is launched here, so calling it after a run is
        free. Mirrors gemma4_e2b_test.write_run_summary. Returns the written path."""
        L, _peak_1core, peak_gflops = self._summary_head_lines(
            args, cores, run_result.get("prefill_size_kb"),
            run_result.get("decoder_size_kb"), title)

        def _util(gflops):
            """Reported throughput as a percent of this run's peak GFLOPS."""
            return f"{100.0 * gflops / peak_gflops:.1f}%" if peak_gflops else "n/a"

        pf_tokens = run_result.get("prefill_tokens")
        pf_hw_ms = run_result.get("prefill_hw_ms")
        pf_gflops = run_result.get("prefill_gflops")
        pf_cpu_ms = run_result.get("prefill_cpu_ms")
        dec_n = run_result.get("decoded_tokens")
        total_tok = run_result.get("total_tokens")
        peak_toks = run_result.get("peak_tokens_per_s")
        avg_toks = run_result.get("avg_tokens_per_s")
        dec_gflops = run_result.get("decoder_gflops")

        try:
            prompt_text = self.tokenizer.decode(list(self.prefill_seq), skip_special_tokens=False)
        except Exception:
            prompt_text = "(decode failed)"
        decoded_text = run_result.get("decoded_text") or "(none)"

        L.append("## Prefill")
        L.append("")
        L.append(f"- **Prefill tokens (seq_len):** {pf_tokens if pf_tokens is not None else 'n/a'}")
        if pf_hw_ms is not None:
            L.append(f"- **Prefill FPGA run time (HW latency):** {pf_hw_ms:.2f} ms")
        if pf_gflops is not None:
            L.append(f"- **Prefill reported FLOPS:** {pf_gflops:.2f} GFLOPS")
            L.append(f"- **Prefill utilization (% peak):** {_util(pf_gflops)}")
        if pf_cpu_ms is not None:
            L.append(f"- **Prefill end-to-end (CPU timer):** {pf_cpu_ms / 1e3:.2f} s")
            L.append(f"- **Time to first token (TTFT, CPU timer):** {pf_cpu_ms / 1e3:.2f} s")
        if pf_hw_ms is not None:
            L.append(f"- **Time to first token (TTFT, HW counter):** {pf_hw_ms:.2f} ms")
        L.append("")
        L.append("## Decode")
        L.append("")
        L.append(f"- **Decoded tokens:** {dec_n if dec_n is not None else 'n/a'} generated "
                 f"(sequence total {total_tok if total_tok is not None else 'n/a'})")
        if peak_toks is not None:
            L.append(f"- **First-token speed (peak):** {peak_toks:.2f} tok/s")
        if avg_toks is not None:
            L.append(f"- **Average speed:** {avg_toks:.2f} tok/s")
        if dec_gflops is not None:
            L.append(f"- **Average FLOPS:** {dec_gflops:.2f} GFLOPS")
            L.append(f"- **Decode utilization (% peak):** {_util(dec_gflops)}")
        L.append("")
        L.append("## Prompt & output")
        L.append("")
        L.append("### Full prefill prompt")
        L.append("")
        L.append("```")
        L.append(prompt_text)
        L.append("```")
        L.append("")
        L.append("### Decoded text")
        L.append("")
        L.append("```")
        L.append(decoded_text)
        L.append("```")
        L.append("")

        with open(out_path, "w") as f:
            f.write("\n".join(L))
        return out_path


def gemma3_run_summary_filename(args, parser, prefix: str = "gemma3_test") -> str:
    """Per-run summary .md filename: ``gemma3_test.md`` when the script is run with no
    arguments, plus one token per argument that was actually given (i.e. differs from
    its default), e.g. ``gemma3_test_xdma1_multi-core-8_profile.md``.

    Token per argument kind:
      * store_true flag  -> its flag name (``profile``, ``legacy``)
      * text value       -> the value alone, which already names itself (``xdma1``)
      * numeric value    -> ``flag-value``, because a bare number in a filename says
                            nothing about which knob it set (``multi-core-8``, not ``8``)
      * ``--prompt``     -> skipped; its value is freeform prose, not a configuration
    """
    flag_names = {
        a.dest: a.option_strings[0].lstrip("-")
        for a in parser._actions if a.option_strings
    }

    def _sanitize(v):
        return re.sub(r"[^A-Za-z0-9.-]+", "-", str(v)).strip("-")

    tokens = []
    for dest, value in vars(args).items():
        if dest == "prompt" or value == parser.get_default(dest):
            continue
        flag = flag_names.get(dest, dest.replace("_", "-"))
        if isinstance(value, bool):
            tokens.append(flag)
        elif isinstance(value, (int, float)):
            tokens.append(f"{flag}-{_sanitize(value)}")
        else:
            tokens.append(_sanitize(value))
    return prefix + ("_" + "_".join(tokens) if tokens else "") + ".md"

SHARD_ATTN_TRANSPOSE = True
"""M-shard decode attention's V transpose across the worker engines.

V^T dominates decode attention and grows linearly with the KV length, while engine 0's
Q@K^T does not depend on it -- so the workers transpose row slices of V while engine 0
scales Q and computes the scores, and the two meet at P@V^T. This replaces the batch
split of the whole attention core: batch = group_size = 4 capped that at 4 engines and
left the transpose serial inside each."""

SHARD_PV_MAX_ENGINES = 4
"""N-shard decode attention's P@V^T across at most this many engines; 0 or 1 disables it.

The output is [group_size, head_dim] = [4, 256], so N splits into four 64-column blocks
and four engines is the ceiling -- engines past that emit nothing for this round and just
run its handshake. Unlike every other column shard here M > 1, so a column block of the
output is STRIDED; each engine writes in place at the full row stride rather than into a
private dense buffer, which is what keeps the result interleaved with no gather step."""

SHARD_QKV = True
"""Shard the Q / K / V projections. All three share ONE round (same input, disjoint
literal outputs). K and V are N=256 = 4 blocks of 64, so they are skipped above 4
engines and run full-width there; Q is N=1024: 128 columns/core at 8, and 64/128 columns at 12."""

SHARD_ATTN_OPROJ = True
"""Shard the attention output projection (K=1024, N=1152).

Adds a round per layer BEFORE the MLP: attention itself is master-only, so the workers
wait on FLASH_OUTPUT before they can project it. N=1152 splits like mlp down does: 128x6 + 192x2 at 8 cores, and
64x6 + 128x6 at 12 cores."""

SHARD_MLP_DOWN = True
"""Shard the MLP down projection too (adds a 2nd rendezvous per layer).

Down needs its own round because its K spans the whole gate*up product. Its N=1152
splits 128x6 + 192x2 at 8 cores and 64x6 + 128x6 at 12 cores. The four-phase
handshake keeps the extra round re-armed safely at either engine count."""

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Gemma3 layer-0 prefill: run on accelerator, verify with torch ref.")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt: tokenizer encodes this to prefill_seq (overrides default)")
    parser.add_argument("--local-weights", action="store_true", help="Use gemma3_bin/full_model_weights.bin instead of generated weights_gemma3_hf.bin")
    parser.add_argument('--dev', type=str, default='xdma0',
                        help='DMA device name (e.g., xdma0, xdma1). Default: xdma0')
    parser.add_argument('--multi-core', dest='multi_core', type=int, default=1, metavar='N',
                        help='N-shard the decoder across N engines (1..12, default 1). '
                             'Forces the quantized_matmat_core decode path: incompatible with '
                             '--legacy and --two-pass-decoder. The ceiling is the engine count '
                             'HW_INFO reports for the loaded bitstream.')
    parser.add_argument('--profile', action='store_true',
                        help='Compile a profile binary with per-step HALT checkpoints and run one decode step to measure per-step latency breakdown.')
    parser.add_argument('--legacy', action='store_true',
                        help='Compile without PBI for non-attention ops (static M/K/N). '
                             'Attention (flash_attention, decoder_group_attention) stays dynamic. '
                             'Uses a separate gemma3_legacy_program.bin cache. '
                             'Without --legacy (the usual path), prefill compiles as a single '
                             'hardware-looped layer body where rope, flash attention, and every '
                             'matmul use fully dynamic (runtime GPR-sourced) addressing.')
    parser.add_argument('--two-pass-prefill', action='store_true',
                        help='Use two-pass matmat_mul_core for prefill projections. Default: one-pass streaming quantized_matmat_core.')
    parser.add_argument('--two-pass-decoder', dest='matmatmul', action='store_true',
                        help='Use matmat_mul_core for decoder projections. Default: streaming quantized_matmat_core.')
    parser.add_argument('--numeric', action='store_true',
                        help='After prefill and after the first decoded token, compare HW KV cache against host reference and print SNR for K and V.')
    parser.add_argument('--run-from-bin', '--bin-reuse', dest='bin_reuse', action='store_true',
                        help='Skip compiling and load the cached program image (gemma3_bin/*_program.bin + .json); '
                             'errors out if it is missing or built for another geometry. '
                             'Not supported with --multi-core > 1. '
                             'Default: always recompile the program image from scratch.')
    args = parser.parse_args()
    if not 1 <= args.multi_core <= MULTI_CORE_MAX_ENGINES:
        parser.error(
            f"--multi-core must be in [1, {MULTI_CORE_MAX_ENGINES}], "
            f"got {args.multi_core}")

    set_dma_device(args.dev)
    global DMA_DEVICE_H2C, DMA_DEVICE_C2H, DMA_DEVICE_USER
    DMA_DEVICE_H2C = user_dma_core.DMA_DEVICE_H2C
    DMA_DEVICE_C2H = user_dma_core.DMA_DEVICE_C2H
    DMA_DEVICE_USER = user_dma_core.DMA_DEVICE_USER

    user_dma_core.configure_clock_from_hardware()
    print(user_dma_core.hardware_info_summary())
    _hw_cores = user_dma_core.ANDROMEDA_CORE_COUNT
    if _hw_cores is not None and args.multi_core > _hw_cores:
        parser.error(
            f"--multi-core {args.multi_core} exceeds the {_hw_cores} cores "
            "reported by HW_INFO")

    from multi_engine_decode import reset_engine_queues
    reset_engine_queues(args.multi_core)

    _boot = user_dma_core.UnifiedEngine(BASE_ADDR=user_dma_core.UE_0_BASE_ADDR)
    _boot.clear_dram()

    print(f"Using DMA device: {args.dev}")
    print(f"  H2C: {DMA_DEVICE_H2C}")
    print(f"  C2H: {DMA_DEVICE_C2H}")
    print(f"  USER: {DMA_DEVICE_USER}")

    ue = Gemma3_UnifiedEngine(local_weights=args.local_weights, legacy=args.legacy,
                              matmatmul=args.matmatmul, two_pass_prefill=args.two_pass_prefill,
                              multi_core=args.multi_core)
    ue.set_prefill_seq(args.prompt)
    ue.setup_multi_core()

    print("\n--- Compiling ---")
    timer = time.perf_counter()
    ue.compile_gemma3(bin_reuse=args.bin_reuse, run_from_bin=args.bin_reuse)
    print(f"Compile done in {time.perf_counter() - timer:.2f} seconds")

    if args.profile:
        print("\n--- Compiling profile binary ---")
        timer = time.perf_counter()
        ue.compile_gemma3(profile=True, bin_reuse=args.bin_reuse, run_from_bin=args.bin_reuse)
        print(f"Profile compile done in {time.perf_counter() - timer:.2f} seconds")
        profile_result = ue.run_gemma3_profile()
        _summary_path = os.path.join(SCRIPT_DIR, gemma3_run_summary_filename(args, parser))
        try:
            _peak = (user_dma_core.configured_hardware_info().frequency_mhz
                     * 0.128 * args.multi_core)

            def _profile_rows(items, attention_ratio=1.0):
                return aggregate_checkpoints(({
                    "name": name, "hw_ms": ms,
                    "issued_flops": flops,
                    "effective_flops": (flops * attention_ratio
                                        if name == "attention" else flops),
                } for name, ms, flops in items), peak_gflops=_peak)

            _pf_align = ((profile_result["prefill_tokens"] + UE_VECTOR_SIZE - 1)
                         // UE_VECTOR_SIZE * UE_VECTOR_SIZE)
            _first_pos = profile_result["prefill_tokens"] + 1
            _pf_rows = _profile_rows(
                profile_result["prefill_steps"],
                profile_result["prefill_tokens"] / _pf_align)
            _first_rows = _profile_rows(
                profile_result["decoder_steps"],
                _first_pos / profile_result["decoder_aligned_kv"])
            _long_rows = _profile_rows(
                profile_result.get("decoder_long_steps", []),
                (profile_result.get("decoder_long_pos", 0)
                 / profile_result.get("decoder_long_aligned_kv", 1)))
            annotate_execution(_pf_rows, args.multi_core, sharded=(
                ("qkv_proj_vcache",) if profile_result.get("prefill_sharded_steps") else ()),
                mixed=({
                    "o_proj_post_attn_norm_residual": "o_proj sharded; norm/residual primary",
                    "mlp_gateup_gelu_mul": "gate/up sharded; GELU*up multiply primary",
                    "mlp_down_post_ffn_norm_residual": "down_proj sharded; norm/residual primary",
                } if profile_result.get("prefill_sharded_steps") else None))
            _decode_mixed = {
                "qkv_proj_vcache": "Q/K/V projections sharded; cache work primary",
                "attention": "P@V sharded; Q@K and remaining work primary",
                "o_proj_post_attn_norm_residual": "o_proj sharded; norm/residual primary",
                "mlp_gateup_gelu_mul": "gate/up sharded; GELU/multiply primary",
                "mlp_down_post_ffn_norm_residual": "down_proj sharded; norm/residual primary",
                "output_norm_lm_head": "LM head sharded; output norm primary",
            }
            annotate_execution(_first_rows, args.multi_core, mixed=_decode_mixed)
            annotate_execution(_long_rows, args.multi_core, mixed=_decode_mixed)
            _pf_flops = sum(row.get("issued_flops") or 0 for row in _pf_rows)
            _first_flops = sum(row.get("issued_flops") or 0 for row in _first_rows)
            _long_flops = sum(row.get("issued_flops") or 0 for row in _long_rows)
            _pf_effective = sum(row.get("effective_flops") or 0 for row in _pf_rows)
            _first_effective = sum(row.get("effective_flops") or 0 for row in _first_rows)
            _long_effective = sum(row.get("effective_flops") or 0 for row in _long_rows)
            _overall = [
                measurement(label="Prefill", tokens=profile_result["prefill_tokens"],
                            hw_ms=profile_result["prefill_total_ms"],
                            cpu_ms=profile_result["prefill_cpu_ms"],
                            issued_flops=_pf_flops, effective_flops=_pf_effective,
                            peak_gflops=_peak),
                measurement(label="Decode first token", tokens=1, position=_first_pos,
                            hw_ms=profile_result["decoder_total_ms"],
                            cpu_ms=profile_result["decoder_cpu_ms"],
                            issued_flops=_first_flops, effective_flops=_first_effective,
                            peak_gflops=_peak),
            ]
            if _long_rows:
                _overall.append(measurement(
                    label="Decode large context", tokens=1,
                    position=profile_result["decoder_long_pos"],
                    hw_ms=profile_result["decoder_long_total_ms"],
                    cpu_ms=profile_result["decoder_long_cpu_ms"],
                    issued_flops=_long_flops, effective_flops=_long_effective,
                    peak_gflops=_peak))
            _hw = user_dma_core.configured_hardware_info()
            write_profile_markdown(
                _summary_path, title="Gemma3-1B profile summary",
                hardware={
                    "HW info": user_dma_core.hardware_info_summary(),
                    "DMA device": args.dev,
                    "Clock": f"{_hw.frequency_mhz:.2f} MHz",
                    "AXI width": f"{user_dma_core.UE_AXI_DATA_WIDTH_BITS} bit",
                    "Engines": args.multi_core,
                    "Peak throughput": f"{_peak:.2f} GFLOPS",
                    "Prefill kernel": "matmatmul" if args.two_pass_prefill else "streaming",
                    "Decode kernel": "matmatmul" if args.matmatmul else "streaming",
                },
                overall=_overall,
                breakdowns=[
                    ("Prefill major-step breakdown", _pf_rows),
                    ("Decode first-token breakdown", _first_rows),
                    ("Decode large-context breakdown", _long_rows),
                ],
                notes=["Effective attention FLOPs exclude 64-lane KV padding; other "
                       "major steps currently have identical issued and effective counts."],
            )
            print(f"Wrote profile summary: {_summary_path}")
        except Exception as _e:
            print(f"[warn] failed to write profile summary: {_e}")
        print("Decoder profile done.")
        return

    run_result = ue.run_gemma3(numeric=args.numeric)
    # "input": the prompt that ran (the default tokens when no / an out-of-range prompt was given).
    _default_tokens = tuple(ue._cfg["default_prefill_tokens"])
    run_result["input"] = (args.prompt if (args.prompt is not None
                                           and tuple(ue.prefill_seq) != _default_tokens)
                           else ue.tokenizer.decode(list(ue.prefill_seq)))
    # Weight DRAM: the params image, plus every engine's private shard copies (multi-core).
    try:
        _weight_regions = [(ue._params_dram_base, ue._next_params_dram_addr)]
        _arena = getattr(ue.shard_group, "arena", None)
        if _arena is not None:
            _weight_regions += [(_a["base"], _a["base"] + _a["size"])
                                for _a in _arena.weight_allocations()]
        run_result["dram_weight_regions"] = [[int(_a), int(_b)] for _a, _b in (_weight_regions)]
    except Exception:
        run_result["dram_weight_regions"] = None
    print("Gemma3 test ends.")
    _original_print(f"TEST_RESULT: {json.dumps(run_result)}")

    # Per-run Markdown performance summary, named for the CLI config, written
    # next to this script (see gemma3_run_summary_filename / write_run_summary).
    _summary_path = os.path.join(SCRIPT_DIR, gemma3_run_summary_filename(args, parser))
    try:
        ue.write_run_summary(_summary_path, args, run_result, cores=args.multi_core)
        print(f"Wrote run summary: {_summary_path}")
    except Exception as _e:
        print(f"[warn] failed to write run summary: {_e}")

if __name__ == "__main__":
    main()
