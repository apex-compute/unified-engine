#!/usr/bin/env python3
"""
Parakeet-TDT-0.6B inference on FPGA accelerator (BF16).

Subsampling, encoder, and decoder all run on-device.
CPU only does mel extraction and decoder loop orchestration
(register writes, program dispatch, argmax reads).

Usage:
  python parakeet_test.py
  python parakeet_test.py --audio test.wav
  python parakeet_test.py --dev xdma0 [--device kintex7] [--cycle 5.15]
  python parakeet_test.py --run-from-bin   # reuse parakeet_bin/params.bin + programs.bin

Every run rebuilds params (weights + Toeplitz + tiled BN/biases, whose addresses the
programs embed) and recompiles, then dumps parakeet_bin/params.bin + programs.bin.
--run-from-bin loads both instead (the checkpoint/tokenizer download stays cached) and
fails if they are missing or were built for a different L_pad or --engines.

Multi-engine (--engines N|max, default 1 = the original single-engine programs, byte for byte):
  The subsampling stem and the 24-layer encoder are sharded over N engines; every sharded
  program is one primary program plus one program per worker, synchronised by four-phase
  master/worker rounds (multi_engine_shard.MultiEngineScheduler). Each round is a full fence.
    stem   im2col_s0 + conv0      output rows (mel row selection is split with its rows)
           im2col_s1/s2           channels (transpose rows, per-channel row selection, gather matmul)
           DW + bias | transpose | PW   channels | 256-position chunks | rows (3 rounds)
           flatten linear         rows of H2
    encoder (per layer, 4 rounds)
           rows      FF1, LN_attn, Q/K/V (L_pad rows) + pos projection (P_pad rows)
           heads     rel-pos attention, one head (or more) per engine: every engine reads the
                     full Q/K/V/P of its own heads; only the output columns are per head
           rows      out-proj + residual, LN_conv, PW1a/PW1b, GLU
           channels  transpose, Toeplitz DW conv, BN, SiLU, transpose back (64-channel blocks)
           rows      PW2 + residual, FF2, final LN (+ the next layer's first row stretch)
  Rows split evenly and unaligned (L_pad is 64..192 here, i.e. 1-3 blocks of 64: a 64-row-block
  split would leave most engines idle at the default 5 s clip). An engine with no share still
  joins every round. The mel front end and the TDT decoder (M = 1 programs per joint step) stay
  on engine 0: a per-step rendezvous costs more than the sub-millisecond programs it would split.
  DRAM: the model map is unchanged for every N (params 0x0, tensors 0xC0000000, programs
  0xF0000000). Workers own small explicit arenas in the top 256 MiB of the tensor region
  (0xE0000000..0xF0000000), which caps tensor allocation at 0xE0000000 when N > 1; no weights
  are copied, so params.bin is the same for every N and only the program image differs.
"""

import json
import math
import os
import builtins
import struct
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))

import torch
import torch.nn.functional as F

# Silent mode: suppress internal prints during compilation
_original_print = builtins.print
_SILENT_MODE = False

def quiet_print(*args, **kwargs):
    if _SILENT_MODE:
        return
    _original_print(*args, **kwargs)

builtins.print = quiet_print

import user_dma_core
from user_dma_core import (
    DMA_DEVICE_H2C, DMA_DEVICE_C2H, UE_VECTOR_SIZE,
    URAM_NEAR_FULL_ELEMENTS, UnifiedEngine, set_dma_device,
    UE_MODE, BROADCAST_MODE, UE_ARGMAX_INDEX, LALU_MODE,
    ue_35bit_addr_shifter
)
from nn_lib import (
    batch_norm_core_dram, tanh_core_dram, silu_core_dram, half_step_residual_core_dram, rel_shift_core_dram, chunked_transpose_core_dram,
    smart_bf16_permute_core,
)
from multi_engine_shard import MultiEngineScheduler

URAM_A_BASE = 0x00000
URAM_B_BASE = 0x80000
EPS = 1e-5
# NeMo ConformerLayer norm_feed_forward1/norm_self_att/norm_conv/norm_feed_forward2/norm_out are
# torch.nn.LayerNorm(d_model) (nemo/collections/asr/parts/submodules/conformer_modules.py) -> eps 1e-5.
LN_EPS = 1e-5
SOFTMAX_EPS = 1e-10
MEL_NORM_EPS = 1e-5   # NeMo FilterbankFeatures per-feature normalization: (x - mean) / (std + 1e-5)

def _make_add_set_bytes(dst_reg, immediate_value):
    """Build raw 32-byte ADD_SET instruction: dst_reg = immediate_value."""
    INSTRUCTION_ADD = 2
    INST_ADD_SET = 4
    w = [0] * 8
    w[0] = ((INST_ADD_SET & 0xF) << 0) | ((dst_reg & 0xF) << 4) | ((dst_reg & 0xF) << 8)
    w[1] = immediate_value & 0xFFFFFFFF
    w[7] = (INSTRUCTION_ADD & 0x7) << 29
    result = bytearray(32)
    for i in range(8):
        result[i*4:(i+1)*4] = struct.pack('<I', w[i] & 0xFFFFFFFF)
    return bytes(result)

WEIGHTS_PATH = os.path.join(SCRIPT_DIR, "parakeet_bin", "model_weights.ckpt")
TOKENIZER_PATH = os.path.join(SCRIPT_DIR, "parakeet_bin", "tokenizer.model")
# ---------------------------------------------------------------------------
# Core functions: custom ops for Parakeet Conformer
# ---------------------------------------------------------------------------
def batch_norm_fuse_params(ue: UnifiedEngine, bn_weight, bn_bias, bn_mean, bn_var, eps=EPS):
    """Pre-fuse BN params to scale+shift, write to DRAM. Call once at weight load.
    Returns (scale_dram_addr, shift_dram_addr, C).
    """
    scale = (bn_weight.float() / torch.sqrt(bn_var.float() + eps)).to(torch.bfloat16).contiguous()
    shift = (bn_bias.float() - bn_mean.float() * scale.float()).to(torch.bfloat16).contiguous()
    C = scale.shape[0]
    scale_addr = ue.get_params_dram_addr()
    ue.allocate_params_dram(C * 2)
    ue.dma_write(DMA_DEVICE_H2C, scale_addr, scale, C * 2)
    shift_addr = ue.get_params_dram_addr()
    ue.allocate_params_dram(C * 2)
    ue.dma_write(DMA_DEVICE_H2C, shift_addr, shift, C * 2)
    return scale_addr, shift_addr, C
def batch_norm_prepare_tiled(ue, C, L, SCALE_DRAM_ADDR, SHIFT_DRAM_ADDR):
    """Pre-tile BN scale/shift vectors into (C, L) matrices for bulk ops.
    Returns (tiled_scale_addr, tiled_shift_addr).
    Call once before compile, not inside instruction capture.
    """
    bpe = 2
    # Read scale and shift from DRAM
    scale_host = torch.zeros(C, dtype=torch.bfloat16)
    shift_host = torch.zeros(C, dtype=torch.bfloat16)
    ue.dma_read(DMA_DEVICE_C2H, SCALE_DRAM_ADDR, scale_host, C * bpe)
    ue.dma_read(DMA_DEVICE_C2H, SHIFT_DRAM_ADDR, shift_host, C * bpe)
    # Tile: each scalar repeated L times per row
    scale_tiled = scale_host.unsqueeze(1).expand(C, L).contiguous()
    shift_tiled = shift_host.unsqueeze(1).expand(C, L).contiguous()
    # Write to DRAM
    scale_tiled_addr = ue.get_params_dram_addr()
    ue.allocate_params_dram(C * L * bpe)
    ue.dma_to_accelerator_memory(scale_tiled_addr, scale_tiled)
    shift_tiled_addr = ue.get_params_dram_addr()
    ue.allocate_params_dram(C * L * bpe)
    ue.dma_to_accelerator_memory(shift_tiled_addr, shift_tiled)
    return scale_tiled_addr, shift_tiled_addr
def allocate_identity(ue: UnifiedEngine, N: int):
    """Allocate and write an (N, N) bf16 identity matrix to DRAM. Call once at init.
    Returns DRAM address. Reused by tanh_core_dram and glu_core_dram.
    """
    assert N % UE_VECTOR_SIZE == 0, f"N={N} must be a multiple of {UE_VECTOR_SIZE}"
    identity = torch.eye(N, dtype=torch.bfloat16).contiguous()
    addr = ue.get_params_dram_addr()
    ue.allocate_params_dram(N * N * 2)
    ue.dma_write(DMA_DEVICE_H2C, addr, identity, N * N * 2)
    return addr
def bf16_smart_permute_core(ue, dims, permute_indices, input_dram_addr, output_dram_addr,
                             params_dram_addr, temp_dram_start):
    """Permute via DMA gather + batched transpose decomposition."""
    from user_dma_core import (UE_VECTOR_SIZE, UE_MODE, URAM_NEAR_FULL_ELEMENTS, URAM_HALF_ELEMENTS,
                               URAM_SECTION, URAM_WRITE_SRC, URAM_START_ADDR, LALU_MODE)
    n = len(dims) - 1
    bpe = 2
    total_elements = 1
    for d in dims:
        total_elements *= d
    k = permute_indices[n]
    inst_id = 0

    # Case 1: last dim stays fixed (P[n] == n) — pure DMA gather
    if k == n:
        last_dim = dims[n]
        output_shape = tuple(dims[permute_indices[i]] for i in range(len(dims)))
        permute_a = torch.arange(total_elements, dtype=torch.int32).reshape(*dims)
        permute_a = permute_a.permute(*permute_indices).contiguous().flatten()

        if last_dim < UE_VECTOR_SIZE:
            for j in range(total_elements // last_dim):
                src_idx = permute_a[j * last_dim].item()
                ue.ue_memcpy_from_dram(input_dram_addr + src_idx * bpe, last_dim * bpe, 0,
                    URAM_START_ADDR, URAM_SECTION.URAM_A.value)
                ue.wait_queue(); inst_id += 1
                ue.ue_memcpy_to_dram(0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                    output_dram_addr + j * last_dim * bpe, last_dim * bpe)
                ue.wait_queue(); inst_id += 1
            return (1, output_shape)

        out_addr = output_dram_addr
        remaining = total_elements
        aligned = (URAM_NEAR_FULL_ELEMENTS // (UE_VECTOR_SIZE * last_dim)) * UE_VECTOR_SIZE * last_dim
        i = 0
        while remaining > 0:
            cur = min(aligned, remaining)
            n_blocks = cur // last_dim
            for j in range(n_blocks):
                src_idx = permute_a[i + j * last_dim].item()
                ue.ue_memcpy_from_dram(input_dram_addr + src_idx * bpe, last_dim * bpe, 0,
                    URAM_START_ADDR + (j * last_dim) // UE_VECTOR_SIZE,
                    URAM_SECTION.URAM_A.value)
                ue.wait_queue(); inst_id += 1
            ue.ue_memcpy_to_dram(0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                out_addr, n_blocks * last_dim * bpe)
            ue.wait_queue(); inst_id += 1
            remaining -= cur; out_addr += n_blocks * last_dim * bpe; i += cur
        return (1, output_shape)

    # Case 2: last dim changes — Q1 + transpose + Q3
    remaining_for_q1 = [i for i in range(n + 1) if i != k and i != n]
    q1 = remaining_for_q1 + [k, n]
    q1_is_identity = all(q1[i] == i for i in range(n + 1))
    dims_after_q1 = [dims[q1[i]] for i in range(n + 1)]

    M_transpose = dims_after_q1[n - 1]
    N_transpose = dims_after_q1[n]
    M_aligned = ((M_transpose - 1) // UE_VECTOR_SIZE + 1) * UE_VECTOR_SIZE
    batch_size = 1
    for i in range(n - 1):
        batch_size *= dims_after_q1[i]
    dims_after_transpose = list(dims_after_q1[:n - 1]) + [N_transpose, M_aligned]

    current_dim_at_pos = list(q1[:n - 1]) + [n, k]
    pos_of_orig_dim = [0] * (n + 1)
    for pos, orig_dim in enumerate(current_dim_at_pos):
        pos_of_orig_dim[orig_dim] = pos
    q3 = [pos_of_orig_dim[permute_indices[i]] for i in range(n + 1)]
    q3_is_identity = all(q3[i] == i for i in range(n + 1))
    output_shape = tuple(dims_after_transpose[q3[i]] for i in range(n + 1))

    transposed_total = batch_size * N_transpose * M_aligned
    safe_temp = temp_dram_start
    if q1_is_identity:
        p2_in = input_dram_addr
    else:
        p2_in = safe_temp; safe_temp += total_elements * bpe
    if q3_is_identity:
        p2_out = output_dram_addr
    else:
        p2_out = safe_temp

    # Phase 1: Q1 permute (last-dim-fixed DMA gather)
    if not q1_is_identity:
        q1_pa = torch.arange(total_elements, dtype=torch.int32).reshape(*dims).permute(*q1).contiguous().flatten()
        last_dim = dims[n]
        out_addr = p2_in; remaining = total_elements
        aligned = (URAM_NEAR_FULL_ELEMENTS // (UE_VECTOR_SIZE * last_dim)) * UE_VECTOR_SIZE * last_dim
        i = 0
        while remaining > 0:
            cur = min(aligned, remaining); n_blocks = cur // last_dim
            for j in range(n_blocks):
                ue.ue_memcpy_from_dram(input_dram_addr + q1_pa[i + j * last_dim].item() * bpe,
                    last_dim * bpe, 0, URAM_START_ADDR + (j * last_dim) // UE_VECTOR_SIZE,
                    URAM_SECTION.URAM_A.value)
                ue.wait_queue(); inst_id += 1
            ue.ue_memcpy_to_dram(0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                out_addr, n_blocks * last_dim * bpe)
            ue.wait_queue(); inst_id += 1
            remaining -= cur; out_addr += n_blocks * last_dim * bpe; i += cur

    # Phase 2: Batched transpose (identity dot-product)
    input_uram_addr = URAM_START_ADDR
    ue.ue_memcpy_from_dram(params_dram_addr, UE_VECTOR_SIZE * UE_VECTOR_SIZE * bpe,
        0, input_uram_addr, URAM_SECTION.URAM_A.value)
    ue.wait_queue(); inst_id += 1

    max_N_chunk = min(((URAM_NEAR_FULL_ELEMENTS // N_transpose) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE, M_aligned)
    max_M_chunk = min(N_transpose, URAM_HALF_ELEMENTS // N_transpose, URAM_HALF_ELEMENTS // max_N_chunk)
    in_stride = M_transpose * N_transpose * bpe
    out_stride = M_aligned * N_transpose * bpe

    for batch in range(batch_size):
        cur_in = p2_in + batch * in_stride
        cur_out = p2_out + batch * out_stride
        remaining_M = N_transpose; start_vec = 0; out_chunk = cur_out

        while remaining_M > 0:
            cur_M = min(max_M_chunk, remaining_M)
            output_uram = UE_VECTOR_SIZE; remaining_N = M_aligned
            weight_addr = cur_in; out_offset = out_chunk

            while remaining_N > 0:
                cur_N = min(max_N_chunk, remaining_N)
                ue.ue_memcpy_from_dram(weight_addr, cur_N * N_transpose * bpe,
                    0, URAM_START_ADDR, URAM_SECTION.URAM_B.value)
                ue.wait_queue(); inst_id += 1

                for i in range(cur_M):
                    abs_row = start_vec + i
                    vec_idx = abs_row % UE_VECTOR_SIZE
                    col_block = abs_row // UE_VECTOR_SIZE
                    ue.ue_arithmetic_op(0, 0, N_transpose // UE_VECTOR_SIZE, 0, 0, LALU_MODE.BYPASS.value, 0,
                        0, 0, output_uram, URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                        UE_MODE.BF16_DOT_PRODUCT, 0, input_uram_addr + vec_idx, URAM_START_ADDR + col_block,
                        1, 0, cur_N * N_transpose, cur_N)
                    inst_id += 1; ue.wait_queue()
                    ue.ue_memcpy_to_dram(0, URAM_SECTION.URAM_A.value, output_uram,
                        out_offset + i * M_aligned * bpe, cur_N * bpe)
                    ue.wait_queue(); inst_id += 1

                remaining_N -= cur_N; out_offset += cur_N * bpe; weight_addr += cur_N * N_transpose * bpe
            out_chunk += cur_M * M_aligned * bpe; remaining_M -= cur_M; start_vec += cur_M

    # Phase 3: Q3 permute (last-dim-fixed DMA gather)
    if not q3_is_identity:
        q3_pa = torch.arange(transposed_total, dtype=torch.int32).reshape(*dims_after_transpose).permute(*q3).contiguous().flatten()
        last_dim = M_aligned
        out_addr = output_dram_addr; remaining = transposed_total
        aligned = (URAM_NEAR_FULL_ELEMENTS // (UE_VECTOR_SIZE * last_dim)) * UE_VECTOR_SIZE * last_dim
        i = 0
        while remaining > 0:
            cur = min(aligned, remaining); n_blocks = cur // last_dim
            for j in range(n_blocks):
                ue.ue_memcpy_from_dram(p2_out + q3_pa[i + j * last_dim].item() * bpe,
                    last_dim * bpe, 0, URAM_START_ADDR + (j * last_dim) // UE_VECTOR_SIZE,
                    URAM_SECTION.URAM_A.value)
                ue.wait_queue(); inst_id += 1
            ue.ue_memcpy_to_dram(0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                out_addr, n_blocks * last_dim * bpe)
            ue.wait_queue(); inst_id += 1
            remaining -= cur; out_addr += n_blocks * last_dim * bpe; i += cur

    return (2, output_shape)
# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------
def _shared_report(input_desc, engines, stages, decoded_tokens=None,
                   decode_first_tok_s=None, decode_avg_tok_s=None, peak_gflops=None) -> dict:
    """Shared TEST_RESULT keys that model_auto_test.py reads (_REPORT_REQUIRED / _REPORT_DECODER).

    ``stages`` is ``[(name, hw_seconds, gflop), ...]`` in run order.  ``hw_seconds`` is the
    device latency counter and ``gflop`` the compile-time theoretical FLOP count of what ran,
    in units of 1e9.  A value that was not measured is passed as None and stays null in the
    result -- nothing is estimated here.  ``peak_gflops`` defaults to the per-engine peak
    (128 FLOP per clock cycle per engine) times ``engines``.
    The decoder keys are only emitted when ``decoded_tokens`` is given.
    """
    import user_dma_core as _udc
    if peak_gflops is None:
        _hz = getattr(_udc, "CORE_CLOCK_FREQ_HZ", None)
        per_engine = _hz * 128 / 1e9 if _hz else None  # GFLOP/s per engine
        peak_gflops = per_engine * engines if (per_engine and engines) else None

    def _num(value, digits=4):
        return round(float(value), digits) if value is not None else None

    def _pct(rate):
        return _num(100.0 * rate / peak_gflops, 2) if (rate is not None and peak_gflops) else None

    rows = []
    for name, hw_s, gflop in stages:
        rate = gflop / hw_s if (gflop is not None and hw_s) else None
        rows.append({"name": name, "hw_s": _num(hw_s, 6), "gflop": _num(gflop, 6),
                     "gflops": _num(rate), "pct_peak": _pct(rate)})
    hw_all = [hw_s for _, hw_s, _ in stages]
    gflop_all = [gflop for _, _, gflop in stages]
    total_hw_s = sum(hw_all) if (hw_all and all(v is not None for v in hw_all)) else None
    total_gflop = sum(gflop_all) if (gflop_all and all(v is not None for v in gflop_all)) else None
    avg_gflops = total_gflop / total_hw_s if (total_gflop is not None and total_hw_s) else None
    report = {
        "input": input_desc,
        "engines": engines,
        "peak_gflops": _num(peak_gflops),
        "stages": rows,
        "total_hw_s": _num(total_hw_s, 6),
        "total_gflop": _num(total_gflop, 6),
        "avg_gflops": _num(avg_gflops),
        "avg_pct_peak": _pct(avg_gflops),
    }
    if decoded_tokens is not None:
        report.update({"decoded_tokens": decoded_tokens,
                       "decode_first_tok_s": _num(decode_first_tok_s, 3),
                       "decode_avg_tok_s": _num(decode_avg_tok_s, 3)})
    return report


def load_config(config_path=None):
    """Load parakeet_config.json."""
    if config_path is None:
        config_path = os.path.join(SCRIPT_DIR, "parakeet_config.json")
    with open(config_path, "r") as f:
        return json.load(f)
def pad_to_multiple(n, multiple):
    return ((n + multiple - 1) // multiple) * multiple
def conv2d_outsize(H, k=3, s=2, p=1):
    """Output spatial dim for conv2d/pool with given kernel, stride, padding."""
    return (H + 2 * p - k) // s + 1
def hw_vs_cpu(name, hw_tensor, ref_tensor, cos_threshold=0.99):
    """Compare HW result to CPU reference. Asserts on NaN or cosine failure."""
    h = hw_tensor.float().flatten()
    r = ref_tensor.float().flatten()
    assert not torch.isnan(h).any(), f"{name}: HW output contains NaN"
    assert not torch.isnan(r).any(), f"{name}: CPU reference contains NaN"
    n = min(len(h), len(r))
    cos = F.cosine_similarity(h[:n].unsqueeze(0), r[:n].unsqueeze(0)).item()
    mae = (h[:n] - r[:n]).abs().mean().item()
    max_err = (h[:n] - r[:n]).abs().max().item()
    print(f"  [{name}] cos={cos:.6f}  mae={mae:.6f}  max_err={max_err:.6f}  "
          f"hw_norm={h[:n].norm():.4f}  ref_norm={r[:n].norm():.4f}")
    assert cos >= cos_threshold, (
        f"MISMATCH {name}: cos={cos:.6f} < {cos_threshold}  "
        f"mae={mae:.6f}  max_err={max_err:.6f}")
def rel_shift(x):
    """Relative position shift (skew trick): (B, H, T, 2T-1) -> (B, H, T, T)."""
    B, H, T, P = x.shape
    zero_pad = torch.zeros(B, H, T, 1, device=x.device, dtype=x.dtype)
    x_padded = torch.cat([zero_pad, x], dim=-1)
    x_padded = x_padded.view(B, H, P + 1, T)
    x = x_padded[:, :, 1:].reshape(B, H, T, P)
    x = x[:, :, :, :P // 2 + 1]
    return x
def compile_and_run(engine, emit_fn):
    """Compile a block of HW instructions and execute it."""
    engine.clear_capture_buffer()
    engine.start_capture()
    engine.generate_instruction_flag_clear()
    emit_fn()
    engine.stop_capture()
    engine.generate_instruction_halt()
    prog = engine.get_program_dram_addr()
    engine.write_captured_instructions_to_dram(prog)
    engine.allocate_program_dram(engine.get_capture_instruction_size_bytes())
    engine.program_execute(prog)
def read_dram(engine, addr, numel):
    """Read bf16 tensor from accelerator DRAM."""
    buf = torch.zeros(numel, dtype=torch.bfloat16)
    engine.dma_read(DMA_DEVICE_C2H, addr, buf, numel * engine.bytes_per_element)
    return buf
# ---------------------------------------------------------------------------
# Host-side mel spectrogram (runs on CPU, not accelerator)
# ---------------------------------------------------------------------------
def compute_mel_spectrogram(waveform, cfg, ckpt_sd=None):
    """waveform: (B, samples) float32 → (B, T_mel, 128) bf16.

    Args:
        ckpt_sd: checkpoint state_dict — used to load the mel filterbank
                 and STFT window from 'preprocessor.featurizer.fb' and
                 'preprocessor.featurizer.window'.
    """
    pre = cfg["preprocessing"]
    n_fft = pre["n_fft"]
    hop_length = pre["hop_length"]
    win_length = pre["win_length"]
    if ckpt_sd is not None:
        fb = ckpt_sd["preprocessor.featurizer.fb"].float()       # (1, 128, 257)
        window = ckpt_sd["preprocessor.featurizer.window"].float()  # (400,)
    else:
        raise RuntimeError("Checkpoint state_dict required for mel filterbank and window")
    stft = torch.stft(waveform.float(), n_fft, hop_length, win_length,
                       window=window, center=True, pad_mode="reflect",
                       return_complex=True)
    mag = stft.abs()
    power = mag * mag
    mel = torch.matmul(fb, power)                      # (B, 128, T)
    mel = torch.log(torch.clamp(mel, min=1e-5))
    mean = mel.mean(dim=-1, keepdim=True)
    var = mel.var(dim=-1, keepdim=True, unbiased=True)
    std = torch.clamp(torch.sqrt(var), min=1e-5)
    mel = (mel - mean) / std
    return mel.transpose(1, 2).to(torch.bfloat16)      # (B, T_mel, 128)
# ---------------------------------------------------------------------------
# Parakeet Unified Engine
# ---------------------------------------------------------------------------
# Parakeet DRAM partition over 4GB address space:
#   2.5 GB params / 750 MB tensors / 750 MB programs
PARAKEET_PARAMS_BASE  = 0x00000000   # 3 GB for weights + identities + Toeplitz DW conv matrices
PARAKEET_TENSOR_BASE  = 0xC0000000   # 768 MB for intermediate activations + im2col temp buffers
PARAKEET_PROGRAM_BASE = 0xF0000000   # 256 MB for compiled instruction programs
PARAKEET_MAP_END      = 0x100000000  # end of the model map (programs must stay below)
# --engines N > 1: worker engines' private arenas, carved from the top of the tensor region.
# Row/head/channel sharding copies no weights, so a worker only needs its program and a few MB
# of attention/transpose scratch. Keeping the arenas inside the model's own 4 GiB map leaves the
# map itself unchanged for every engine count (params.bin is shared) and fits the 4 GiB boards.
# Tensor allocations are capped at PARAKEET_WORKER_ARENA_BASE when N > 1 (tensor_init asserts):
# the largest clip the params region holds (L_pad 192, the Toeplitz matrices fill it) needs
# ~480 MB of tensors, inside the 512 MB left.
PARAKEET_WORKER_ARENA_BASE  = 0xE0000000
PARAKEET_WORKER_ARENA_BYTES = 0x10000000   # 256 MB shared by all workers
WORKER_TENSOR_OFF  = 0x00100000            # per-worker layout: [1 MB unused params | tensors | program]
WORKER_PROGRAM_OFF = 0x00800000            # 7 MB of per-engine scratch, the rest of the slot is ISA


def resolve_engines(value) -> int:
    """--engines N|max -> engine count, checked against the bitstream's HW_INFO core count.

    FLAG_CHECK has no timeout: a barrier addressed at an engine the board does not have spins
    forever, so asking for more engines than HW_INFO reports is refused here."""
    if user_dma_core.ANDROMEDA_CORE_COUNT is None:
        user_dma_core.configure_clock_from_hardware()
    cores = user_dma_core.ANDROMEDA_CORE_COUNT
    if str(value).strip().lower() == "max":
        n = int(cores) if cores else 1
    else:
        try:
            n = int(value)
        except ValueError:
            raise SystemExit(f"--engines must be an integer or 'max', got {value!r}")
    if n < 1:
        raise SystemExit(f"--engines must be >= 1, got {n}")
    if n > 1 and (cores is None or n > cores):
        raise SystemExit(f"--engines {n}: the bitstream reports {cores} engine(s)")
    return n


def _engine_split(total, n, align=1):
    """[(offset, count)] per engine: `total` split as evenly as possible in units of `align`.
    A count may be 0; that engine still takes part in every round."""
    assert total % align == 0, f"{total} is not a multiple of {align}"
    base, rem = divmod(total // align, n)
    out, off = [], 0
    for i in range(n):
        c = (base + (1 if i < rem else 0)) * align
        out.append((off, c))
        off += c
    return out


class Parakeet_UnifiedEngine(UnifiedEngine):
    """UnifiedEngine subclass for Parakeet-TDT-0.6B."""

    def __init__(self, script_dir=None, clock_period_ns=None, engines=1):
        super().__init__(BASE_ADDR=user_dma_core.UE_0_BASE_ADDR, params_dram_base=PARAKEET_PARAMS_BASE, tensor_dram_base=PARAKEET_TENSOR_BASE, program_dram_base=PARAKEET_PROGRAM_BASE, clock_period_ns=clock_period_ns)
        self.script_dir = script_dir or SCRIPT_DIR
        # Multi-engine state. engines == 1: no scheduler, every compile/run path is the original.
        self.num_engines = int(engines)
        assert self.num_engines >= 1, f"engines must be >= 1, got {engines}"
        self.sched = None
        self.worker_progs = {}        # primary program addr -> [(worker addr, size)] per worker
        self.worker_prog_names = {}   # program name -> primary program addr, in compile order
        self._flags_cleared = False
        self.worker_slot_bytes = 0
        if self.num_engines > 1:
            cores = user_dma_core.ANDROMEDA_CORE_COUNT
            assert cores is not None and self.num_engines <= cores, (
                f"--engines {self.num_engines} but the bitstream reports {cores} engine(s)")
            # One slot per worker in the arena, MB aligned. At 8 engines: 36 MB (28 MB of ISA).
            slot = (PARAKEET_WORKER_ARENA_BYTES // (self.num_engines - 1)) & ~0xFFFFF
            assert slot >= WORKER_PROGRAM_OFF + (8 << 20), (
                f"{self.num_engines} engines leave a {slot >> 20} MB worker slot; need "
                f">= {(WORKER_PROGRAM_OFF >> 20) + 8} MB")
            self.worker_slot_bytes = slot
            # Built before any weight upload; the scheduler also snapshots/restores the region an
            # engine constructor's DRAM self-test would hit. Workers are placed explicitly: the
            # default worker arena (0x90000000) is inside this model's params region.
            self.sched = MultiEngineScheduler(
                self, num_engines=self.num_engines,
                worker_dram_base=PARAKEET_WORKER_ARENA_BASE, worker_dram_stride=slot,
                worker_tensor_offset=WORKER_TENSOR_OFF, worker_program_offset=WORKER_PROGRAM_OFF,
                allow_unaligned_rows=True, handshake="four_phase", region_rendezvous="master_worker",
                allow_more_than_two_engines=True)
            for i in range(1, self.num_engines):
                lo, hi = self._worker_slot(i)
                # Clear of the weights (below PARAKEET_TENSOR_BASE) and of the primary's programs.
                assert PARAKEET_WORKER_ARENA_BASE <= lo and hi <= PARAKEET_PROGRAM_BASE, \
                    f"worker {i} slot 0x{lo:X}..0x{hi:X} leaves the worker arena"
        # Hang prevention: stop stale execution, write HALT to program base
        self.start_capture()
        self.generate_instruction_halt()
        self.stop_capture()
        halt_bytes = bytearray()
        for inst in self.capture_buffer:
            halt_bytes.extend(inst.get_bytes())
        self.dma_write(DMA_DEVICE_H2C, PARAKEET_PROGRAM_BASE, halt_bytes, len(halt_bytes))
        self.clear_capture_buffer()
        self._cfg = load_config()
        enc = self._cfg["encoder"]
        pred = self._cfg["predictor"]
        jnt = self._cfg["joint"]
        hw = self._cfg["hardware"]
        self.d_model = enc["d_model"]           # 1024
        self.num_layers = enc["num_layers"]     # 24
        self.num_heads = enc["num_heads"]       # 8
        self.head_dim = enc["head_dim"]         # 128
        self.ff_dim = enc["ff_dim"]             # 4096
        self.conv_kernel = enc["conv_kernel"]   # 9
        self.conv_pad = enc["conv_pad"]         # 4
        self.sub_channels = enc["sub_channels"] # 256
        self.n_mels = enc["n_mels"]             # 128
        self.pred_hidden = pred["hidden_size"]  # 640
        self.vocab_size = pred["vocab_size"]    # 8193
        self.joint_hidden = jnt["hidden_size"]  # 640
        self.joint_output_padded = jnt["output_size_padded"]
        self.blank_id = jnt["blank_id"]
        self.tdt_durations = jnt["tdt_durations"]
        self.max_symbols_per_step = jnt["max_symbols_per_step"]
        self.block_size = hw["block_size"]      # 64
        self.bytes_per_element = enc["bytes_per_element"]
        # HW mel pipeline buffers (allocated in tensor_init)
        self.POWER_DRAM = None
        self.MEL_TEMP_DRAM = None
        self.MASK_DRAM = None
        self.ZEROS_DRAM = None
        self.mel_matmul_prog = 0
        self.mel_norm_prog = 0
        self.mel_transpose_prog = 0
        # ISA register assignments for decoder dynamic addressing
        regs = self._cfg.get("fixed_isa_regs", {})
        self.TOKEN_REG = regs.get("TOKEN_REG", 1)
        self.ENC_T_REG = regs.get("ENC_T_REG", 2)
        self.TMP_REG = regs.get("TMP_REG", 3)
        self.w = {}
    def isa_add_set_core(self, dst_reg_idx, immediate_value, timeout_s=10.0):
        """Set one ISA register to an immediate value via minimal program execution."""
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_add_set(dst_reg_idx, immediate_value)
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()
        self.start_execute_from_dram(prog)
        self.wait_queue(timeout_s)
    # XDMA driver has a transfer size limit (~16-64MB per os.write call).
    # Chunk large DMA uploads to avoid silent failures.
    DMA_CHUNK_BYTES = 1 * 1024 * 1024  # 1 MB per chunk
    def dma_to_accelerator_memory(self, dma_address, data):
        """Chunked DMA write that handles large transfers."""
        assert data.dtype == torch.bfloat16, "Data must be in bf16 format"
        flat = data.contiguous().flatten()
        total_bytes = flat.numel() * 2
        if total_bytes <= self.DMA_CHUNK_BYTES:
            self.dma_write(DMA_DEVICE_H2C, dma_address, flat, total_bytes)
            return
        elems_per_chunk = self.DMA_CHUNK_BYTES // 2
        offset = 0
        while offset < flat.numel():
            chunk_elems = min(elems_per_chunk, flat.numel() - offset)
            chunk = flat[offset:offset + chunk_elems].contiguous()
            addr = dma_address + offset * 2
            self.dma_write(DMA_DEVICE_H2C, addr, chunk, chunk_elems * 2)
            offset += chunk_elems
    def _alloc_write(self, tensor):
        """Allocate params DRAM, write bf16 tensor via chunked DMA. Returns DRAM address."""
        t = tensor.to(torch.bfloat16).contiguous()
        addr = self.get_params_dram_addr()
        nbytes = t.numel() * 2
        self.allocate_params_dram(nbytes)
        self.dma_to_accelerator_memory(addr, t)
        return addr
    def _stage_dw_conv1d(self, weight):
        """(C,1,K) -> (C,64) im2col padded."""
        C, _, K = weight.shape
        padded_K = pad_to_multiple(K, self.block_size)
        w_flat = weight.reshape(C, K).to(torch.bfloat16)
        w_padded = torch.zeros(C, padded_K, dtype=torch.bfloat16)
        w_padded[:, :K] = w_flat
        return self._alloc_write(w_padded)
    def _split_pw_conv1(self, weight):
        """(2D,D,1) -> (addr_a, addr_b) each (D,D)."""
        w = weight.squeeze(-1).to(torch.bfloat16)
        D = w.shape[0] // 2
        return self._alloc_write(w[:D].contiguous()), self._alloc_write(w[D:].contiguous())
    def _stage_sub_conv2d(self, weight, out_ch, in_ch, k=3):
        """Stage 2D conv weight for im2col: (out_ch, in_ch, k, k) -> (out_ch, k*k*in_ch padded to 64)."""
        w = weight.to(torch.bfloat16).reshape(out_ch, -1)
        flat_k = w.shape[1]
        padded = pad_to_multiple(flat_k, self.block_size)
        w_pad = torch.zeros(out_ch, padded, dtype=torch.bfloat16)
        w_pad[:, :flat_k] = w
        return self._alloc_write(w_pad), flat_k, padded
    @staticmethod
    def ensure_model_files():
        """Download Parakeet-TDT-0.6B from HuggingFace if not present."""
        if os.path.exists(WEIGHTS_PATH) and os.path.exists(TOKENIZER_PATH):
            return
        model_dir = os.path.dirname(WEIGHTS_PATH)
        os.makedirs(model_dir, exist_ok=True)
        print(f"Model files not found, downloading to {model_dir} ...")
        from huggingface_hub import hf_hub_download
        import tarfile
        nemo_path = hf_hub_download(
            repo_id="nvidia/parakeet-tdt-0.6b-v3",
            filename="parakeet-tdt-0.6b-v3.nemo",
            cache_dir=model_dir)
        print(f"  Extracting from {nemo_path} ...")
        with tarfile.open(nemo_path, "r") as tar:
            for member in tar.getmembers():
                if member.name.endswith("model_weights.ckpt"):
                    member.name = "model_weights.ckpt"
                    tar.extract(member, model_dir)
                elif "tokenizer.model" in member.name:
                    member.name = "tokenizer.model"
                    tar.extract(member, model_dir)
        if not os.path.exists(WEIGHTS_PATH):
            sys.exit("Failed to extract model_weights.ckpt")
        if not os.path.exists(TOKENIZER_PATH):
            sys.exit("Failed to extract tokenizer.model")
        print("  Download complete.")
    def weight_init(self):
        """Load checkpoint, stage all weights to DRAM."""
        self.ensure_model_files()
        ckpt_path = WEIGHTS_PATH
        print(f"Loading weights from {ckpt_path} ...")
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        print(f"  {sum(v.numel() for v in sd.values() if hasattr(v, 'numel')):,} parameters")
        D, FF, H = self.d_model, self.ff_dim, self.pred_hidden
        self.w = {}

        # Mel filterbank (padded 257→320 for HW 64-ALU alignment)
        fb = sd["preprocessor.featurizer.fb"].float().squeeze(0)  # (128, 257)
        K_padded = pad_to_multiple(257, self.block_size)  # 320
        fb_padded = torch.zeros(128, K_padded, dtype=torch.bfloat16)
        fb_padded[:, :257] = fb.to(torch.bfloat16)
        self.w["MEL_FB"] = self._alloc_write(fb_padded)

        # Identity matrices for LALU activation (sigmoid, softmax, etc.)
        self.w["IDENTITY_1024"] = allocate_identity(self, D)
        self.w["IDENTITY_4096"] = allocate_identity(self, FF)
        self.w["IDENTITY_640"] = allocate_identity(self, self.joint_hidden)
        # 64x64 identity for bf16_smart_permute_core transpose operations.
        self.w["IDENTITY_64"] = allocate_identity(self, UE_VECTOR_SIZE)

        # Subsampling weights for hardware im2col
        # Stage 0: Conv2d(1->256, k=3, s=2, p=1)
        self.w["SUB_CONV0_W"], self.sub0_flat_k, self.sub0_padded_k = \
            self._stage_sub_conv2d(sd["encoder.pre_encode.conv.0.weight"], 256, 1, 3)
        self.w["SUB_CONV0_B"] = self._alloc_write(sd["encoder.pre_encode.conv.0.bias"])
        # Im2col gathering matrices G: stored as (N=W_out*64, K=3*W_in) for B convention.
        # G[ow*64 + kh*3 + kw, kh*W_in + col] = 1 where col = ow*2 - 1 + kw (if valid).
        def _build_im2col_G(W_in, W_out):
            K_g = pad_to_multiple(3 * W_in, self.block_size)  # padded for matmul K alignment
            N_g = W_out * 64
            G = torch.zeros(N_g, K_g, dtype=torch.bfloat16)
            for kh in range(3):
                for kw in range(3):
                    for ow in range(W_out):
                        col = ow * 2 - 1 + kw
                        if 0 <= col < W_in:
                            G[ow * 64 + kh * 3 + kw, kh * W_in + col] = 1.0
            return G
        W_out_s0 = (self.n_mels + 2 - 3) // 2 + 1  # 64
        G_s0 = _build_im2col_G(self.n_mels, W_out_s0)
        self.w["IM2COL_G_S0"] = self._alloc_write(G_s0)
        print(f"  im2col G_s0: {tuple(G_s0.shape)} = {G_s0.numel()*2/1024:.0f} KB")
        W0_sub = (self.n_mels + 2 - 3) // 2 + 1  # 64 (= W_out of stage 0 = W_in of stage 1)
        W1_sub = (W0_sub + 2 - 3) // 2 + 1       # 32
        W2_sub = (W1_sub + 2 - 3) // 2 + 1        # 16
        G_s1 = _build_im2col_G(W0_sub, W1_sub)
        self.w["IM2COL_G_S1"] = self._alloc_write(G_s1)
        print(f"  im2col G_s1: {tuple(G_s1.shape)} = {G_s1.numel()*2/1024:.0f} KB")
        G_s2 = _build_im2col_G(W1_sub, W2_sub)
        self.w["IM2COL_G_S2"] = self._alloc_write(G_s2)
        print(f"  im2col G_s2: {tuple(G_s2.shape)} = {G_s2.numel()*2/1024:.0f} KB")
        # Stage 1: DW Conv2d(256, k=3, s=2, p=1) + PW Conv2d(256->256)
        self.w["SUB_DW1_W"] = self._stage_dw_conv1d(
            sd["encoder.pre_encode.conv.2.weight"].reshape(256, 1, 9))
        self.w["SUB_DW1_B"] = self._alloc_write(sd["encoder.pre_encode.conv.2.bias"])
        self.w["SUB_PW1_W"] = self._alloc_write(sd["encoder.pre_encode.conv.3.weight"].reshape(256, 256))
        self.w["SUB_PW1_B"] = self._alloc_write(sd["encoder.pre_encode.conv.3.bias"])
        # Stage 2: DW Conv2d(256, k=3, s=2, p=1) + PW Conv2d(256->256)
        self.w["SUB_DW2_W"] = self._stage_dw_conv1d(
            sd["encoder.pre_encode.conv.5.weight"].reshape(256, 1, 9))
        self.w["SUB_DW2_B"] = self._alloc_write(sd["encoder.pre_encode.conv.5.bias"])
        self.w["SUB_PW2_W"] = self._alloc_write(sd["encoder.pre_encode.conv.6.weight"].reshape(256, 256))
        self.w["SUB_PW2_B"] = self._alloc_write(sd["encoder.pre_encode.conv.6.bias"])
        # Final linear — original weight and permuted version for direct read from (N, SC) layout
        W_out_orig = sd["encoder.pre_encode.out.weight"]  # (D=1024, SC*W2=4096)
        self.w["SUB_OUT_W"] = self._alloc_write(W_out_orig)
        self.w["SUB_OUT_B"] = self._alloc_write(sd["encoder.pre_encode.out.bias"])
        # Permuted weight: absorbs the (H2,W2,SC)->(H2,SC,W2) flatten permute into the weight.
        # Original expects input ordered as [c*W2+w], permuted expects [w*SC+c].
        # W_perm[d, w*SC+c] = W_orig[d, c*W2+w]
        W2_sub = (W1_sub + 2 - 3) // 2 + 1  # 16
        W_perm = W_out_orig.reshape(self.d_model, self.sub_channels, W2_sub).permute(0, 2, 1).reshape(self.d_model, -1).contiguous()
        self.w["SUB_OUT_W_PERM"] = self._alloc_write(W_perm)

        # Per-layer conformer weights
        self.layer_addrs = []
        for i in range(self.num_layers):
            la = {}
            pfx = f"encoder.layers.{i}"
            ln_map = {"LN_FF1": "norm_feed_forward1", "LN_ATTN": "norm_self_att",
                      "LN_CONV": "norm_conv", "LN_FF2": "norm_feed_forward2", "LN_OUT": "norm_out"}
            for our_key, nemo_key in ln_map.items():
                la[f"{our_key}_WEIGHT"] = self._alloc_write(sd[f"{pfx}.{nemo_key}.weight"])
                la[f"{our_key}_BIAS"] = self._alloc_write(sd[f"{pfx}.{nemo_key}.bias"])
            w1 = sd[f"{pfx}.feed_forward1.linear1.weight"]  # (4096, 1024)
            la["FF1_W1_LO"] = self._alloc_write(w1[:FF//2, :].contiguous())
            la["FF1_W1_HI"] = self._alloc_write(w1[FF//2:, :].contiguous())
            w2 = sd[f"{pfx}.feed_forward1.linear2.weight"]  # (1024, 4096)
            la["FF1_W2_LO"] = self._alloc_write(w2[:, :FF//2].contiguous())
            la["FF1_W2_HI"] = self._alloc_write(w2[:, FF//2:].contiguous())
            w1 = sd[f"{pfx}.feed_forward2.linear1.weight"]
            la["FF2_W1_LO"] = self._alloc_write(w1[:FF//2, :].contiguous())
            la["FF2_W1_HI"] = self._alloc_write(w1[FF//2:, :].contiguous())
            w2 = sd[f"{pfx}.feed_forward2.linear2.weight"]
            la["FF2_W2_LO"] = self._alloc_write(w2[:, :FF//2].contiguous())
            la["FF2_W2_HI"] = self._alloc_write(w2[:, FF//2:].contiguous())
            la["ATTN_Q_W"] = self._alloc_write(sd[f"{pfx}.self_attn.linear_q.weight"])
            la["ATTN_K_W"] = self._alloc_write(sd[f"{pfx}.self_attn.linear_k.weight"])
            la["ATTN_V_W"] = self._alloc_write(sd[f"{pfx}.self_attn.linear_v.weight"])
            la["ATTN_POS_W"] = self._alloc_write(sd[f"{pfx}.self_attn.linear_pos.weight"])
            la["ATTN_OUT_W"] = self._alloc_write(sd[f"{pfx}.self_attn.linear_out.weight"])
            pw1_a, pw1_b = self._split_pw_conv1(sd[f"{pfx}.conv.pointwise_conv1.weight"])
            la["CONV_PW1A_W"], la["CONV_PW1B_W"] = pw1_a, pw1_b
            la["CONV_PW2_W"] = self._alloc_write(sd[f"{pfx}.conv.pointwise_conv2.weight"].squeeze(-1))
            la["ATTN_BIAS_U"] = self._alloc_write(sd[f"{pfx}.self_attn.pos_bias_u"].reshape(-1))
            la["ATTN_BIAS_V"] = self._alloc_write(sd[f"{pfx}.self_attn.pos_bias_v"].reshape(-1))
            la["CONV_DW_W"] = self._stage_dw_conv1d(sd[f"{pfx}.conv.depthwise_conv.weight"])
            bn_w = sd[f"{pfx}.conv.batch_norm.weight"]
            bn_b = sd[f"{pfx}.conv.batch_norm.bias"]
            bn_m = sd[f"{pfx}.conv.batch_norm.running_mean"]
            bn_v = sd[f"{pfx}.conv.batch_norm.running_var"]
            s_addr, sh_addr, _ = batch_norm_fuse_params(self, bn_w, bn_b, bn_m, bn_v)
            la["CONV_BN_SCALE"], la["CONV_BN_SHIFT"] = s_addr, sh_addr
            self.layer_addrs.append(la)
            print(f"\r  Layer {i:2d}/{self.num_layers - 1} staged", end="", flush=True)

        print()
        # Predictor weights
        self.w["EMBED"] = self._alloc_write(sd["decoder.prediction.embed.weight"])
        for i in range(2):
            self.w[f"LSTM_WIH{i}"] = self._alloc_write(sd[f"decoder.prediction.dec_rnn.lstm.weight_ih_l{i}"])
            self.w[f"LSTM_WHH{i}"] = self._alloc_write(sd[f"decoder.prediction.dec_rnn.lstm.weight_hh_l{i}"])
            self.w[f"LSTM_BIH{i}"] = self._alloc_write(sd[f"decoder.prediction.dec_rnn.lstm.bias_ih_l{i}"])
            self.w[f"LSTM_BHH{i}"] = self._alloc_write(sd[f"decoder.prediction.dec_rnn.lstm.bias_hh_l{i}"])

        # Joint weights
        self.w["JOINT_ENC_W"] = self._alloc_write(sd["joint.enc.weight"])
        self.w["JOINT_ENC_B"] = self._alloc_write(sd["joint.enc.bias"])
        self.w["JOINT_PRED_W"] = self._alloc_write(sd["joint.pred.weight"])
        self.w["JOINT_PRED_B"] = self._alloc_write(sd["joint.pred.bias"])

        # Split joint output: token (8256x640) + duration (64x640)
        out_w = sd["joint.joint_net.2.weight"].to(torch.bfloat16)
        out_b = sd["joint.joint_net.2.bias"].to(torch.bfloat16)
        N_tok, N_tok_pad = self.vocab_size, pad_to_multiple(self.vocab_size, self.block_size)
        N_dur, N_dur_pad = len(self.tdt_durations), pad_to_multiple(len(self.tdt_durations), self.block_size)
        w_tok = torch.zeros(N_tok_pad, self.joint_hidden, dtype=torch.bfloat16)
        w_tok[:N_tok] = out_w[:N_tok]
        # Padding biases must be -inf so padding positions never win argmax.
        b_tok = torch.full((N_tok_pad,), -1e4, dtype=torch.bfloat16)
        b_tok[:N_tok] = out_b[:N_tok]
        self.w["JOINT_OUT_TOK_W"] = self._alloc_write(w_tok)
        self.w["JOINT_OUT_TOK_B"] = self._alloc_write(b_tok)
        w_dur = torch.zeros(N_dur_pad, self.joint_hidden, dtype=torch.bfloat16)
        w_dur[:N_dur] = out_w[N_tok:N_tok + N_dur]
        b_dur = torch.full((N_dur_pad,), -1e4, dtype=torch.bfloat16)
        b_dur[:N_dur] = out_b[N_tok:N_tok + N_dur]
        self.w["JOINT_OUT_DUR_W"] = self._alloc_write(w_dur)
        self.w["JOINT_OUT_DUR_B"] = self._alloc_write(b_dur)
        # Store checkpoint for mel spectrogram (filterbank + window)
        self._ckpt_sd = sd
        params_used = self.get_params_dram_usage()
        params_limit = self._tensor_dram_base - self._params_dram_base
        print(f"  Weight staging complete: {params_used / 1024**2:.1f} MB in DRAM "
              f"(budget: {params_limit / 1024**2:.0f} MB)")
        assert params_used <= params_limit, (
            f"PARAMS DRAM OVERFLOW: {params_used/1024**2:.1f} MB used > "
            f"{params_limit/1024**2:.0f} MB budget. "
            f"Params bleed into tensor region — corrupts activations!"
        )
    def tensor_init(self, L_pad):
        """Allocate intermediate DRAM buffers."""
        # Zero entire tensor DRAM region up front to prevent stale NaN.
        tensor_budget = self._program_dram_base - self._tensor_dram_base
        print(f"  Zeroing tensor DRAM ({tensor_budget / 1024**2:.0f} MB budget)...")
        ZERO_CHUNK = 512 * 1024  # 512K elements = 1MB per chunk
        offset = 0
        total_elems = tensor_budget // 2
        while offset < total_elems:
            chunk_elems = min(ZERO_CHUNK, total_elems - offset)
            z = torch.zeros(chunk_elems, dtype=torch.bfloat16)
            self.dma_to_accelerator_memory(self._tensor_dram_base + offset * 2, z)
            offset += chunk_elems
        print("  Tensor DRAM zeroed.")

        bpe = self.bytes_per_element
        D, FF, H = self.d_model, self.ff_dim, self.pred_hidden
        dk = self.head_dim
        SC = self.sub_channels  # 256
        P_pad = pad_to_multiple(2 * L_pad - 1, self.block_size)
        N_tok_pad = pad_to_multiple(self.vocab_size, self.block_size)
        N_dur_pad = pad_to_multiple(len(self.tdt_durations), self.block_size)
        # Encoder intermediates
        self.INPUT_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.LN_OUT_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.FF_MID_DRAM = self.allocate_tensor_dram(L_pad * FF * bpe)
        self.FF_OUT_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.RESIDUAL_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.Q_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.K_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.V_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.POS_PROJ_DRAM = self.allocate_tensor_dram(P_pad * D * bpe)  # P_pad rows, not L_pad
        self.SCORE_DRAM = self.allocate_tensor_dram(L_pad * L_pad * bpe)
        self.ATTN_OUT_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.POS_EMB_DRAM = self.allocate_tensor_dram(P_pad * D * bpe)
        self.REL_SHIFT_DRAM = self.allocate_tensor_dram(L_pad * L_pad * bpe)
        self.CONV_A_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.CONV_B_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.CONV_T_DRAM = self.allocate_tensor_dram(D * L_pad * bpe)
        self.CONV_DW_DRAM = self.allocate_tensor_dram(D * L_pad * bpe)
        self.CONV_OUT_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        self.ATTN_VT_DRAM = self.allocate_tensor_dram(dk * L_pad * bpe)
        self.ATTN_MASK_DRAM = self.allocate_tensor_dram(L_pad * L_pad * bpe)
        self.PERMUTE_TEMP_DRAM = self.allocate_tensor_dram(D * L_pad * bpe)
        self.ENC_OUT_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        # L_pad-sized identity for softmax and SiLU in conv module
        self.IDENTITY_LPAD_DRAM = allocate_identity(self, L_pad)
        # Subsampling intermediates
        T_mel_max = L_pad * 8
        self.MEL_DRAM = self.allocate_tensor_dram(T_mel_max * self.n_mels * bpe)
        # HW mel pipeline: power spectrogram (T_mel_max × K_padded) and matmul temp (n_mels × T_mel_max)
        K_padded = pad_to_multiple(257, self.block_size)  # 320
        self.POWER_DRAM = self.allocate_tensor_dram(T_mel_max * K_padded * bpe)
        self.MEL_TEMP_DRAM = self.allocate_tensor_dram(self.n_mels * T_mel_max * bpe)
        # Mask and zeros for custom layer norm (size = max padded T_mel)
        T_mel_max_padded = pad_to_multiple(T_mel_max, self.block_size)
        self.ZEROS_DRAM = self.allocate_tensor_dram(T_mel_max_padded * bpe)
        self.MASK_DRAM = self.allocate_tensor_dram(T_mel_max_padded * bpe)
        # Temp buffer for R_combined (stage 0 im2col row selection)
        H0_max = (T_mel_max + 2 - 3) // 2 + 1
        self.IM2COL_R_DRAM = self.allocate_tensor_dram(H0_max * 3 * self.n_mels * bpe)
        H0, W0 = T_mel_max // 2, self.n_mels // 2  # after stage 0
        H1, W1 = H0 // 2, W0 // 2                  # after stage 1
        N0 = H0 * W0
        N1 = H1 * W1
        N1_pad = pad_to_multiple(N1, self.block_size)
        H2, W2_tmp = H1 // 2, W1 // 2
        N2 = H2 * W2_tmp
        N2_pad = pad_to_multiple(N2, self.block_size)
        N_dw_max_pad = max(N1_pad, N2_pad)
        max_patch_size = max(N0 * 64, SC * N_dw_max_pad * 64)
        self.SUB_PATCH_DRAM = self.allocate_tensor_dram(max_patch_size * bpe)
        # Temp buffers for depthwise im2col (stages 1, 2)
        max_N_dw_in = max(N0, N1_pad)  # max spatial positions for DW input
        max_M_aligned = pad_to_multiple(max_N_dw_in, self.block_size)
        self.IM2COL_TRANSPOSE_DRAM = self.allocate_tensor_dram(max_M_aligned * SC * bpe)
        self.IM2COL_PERMUTE_TEMP_DRAM = self.allocate_tensor_dram(
            SC * pad_to_multiple(max_N_dw_in, self.block_size) * bpe)
        # R_all: SC * H_out_pad * K_g per DW stage (K_g = pad(3*W_in, 64))
        H1_pad_max = N1_pad // W1 if W1 > 0 else 0
        H2_pad_max = N2_pad // W2_tmp if W2_tmp > 0 else 0
        K_g_s1 = pad_to_multiple(3 * W0, self.block_size)
        K_g_s2 = pad_to_multiple(3 * W1, self.block_size)
        r_all_max = max(SC * H1_pad_max * K_g_s1, SC * H2_pad_max * K_g_s2) if W1 > 0 else 0
        self.IM2COL_R_DW_DRAM = self.allocate_tensor_dram(r_all_max * bpe)
        self.SUB_OUT0_DRAM = self.allocate_tensor_dram(N0 * SC * bpe)
        self.SUB_DW_OUT_DRAM = self.allocate_tensor_dram(SC * N_dw_max_pad * bpe)
        self.SUB_PW_IN_DRAM = self.allocate_tensor_dram(N_dw_max_pad * SC * bpe)
        self.SUB_FLAT_DRAM = self.allocate_tensor_dram(L_pad * 4096 * bpe)
        # Decoder intermediates
        self.PRED_EMB_DRAM = self.allocate_tensor_dram(H * bpe)
        self.PRED_GATES_DRAM = self.allocate_tensor_dram(4 * H * bpe)
        self.PRED_GATES2_DRAM = self.allocate_tensor_dram(4 * H * bpe)
        self.PRED_H0_DRAM = self.allocate_tensor_dram(H * bpe)
        self.PRED_C0_DRAM = self.allocate_tensor_dram(H * bpe)
        self.PRED_H1_DRAM = self.allocate_tensor_dram(H * bpe)
        self.PRED_C1_DRAM = self.allocate_tensor_dram(H * bpe)
        self.PRED_OUT_DRAM = self.allocate_tensor_dram(H * bpe)
        # On-device LSTM state save buffers (for blank rollback without host DMA)
        self.SAVED_H0_DRAM = self.allocate_tensor_dram(H * bpe)
        self.SAVED_C0_DRAM = self.allocate_tensor_dram(H * bpe)
        self.SAVED_H1_DRAM = self.allocate_tensor_dram(H * bpe)
        self.SAVED_C1_DRAM = self.allocate_tensor_dram(H * bpe)
        self.JOINT_ENC_DRAM = self.allocate_tensor_dram(D * bpe)
        self.JOINT_PRED_DRAM = self.allocate_tensor_dram(self.joint_hidden * bpe)
        self.JOINT_SUM_DRAM = self.allocate_tensor_dram(self.joint_hidden * bpe)
        self.JOINT_TOK_DRAM = self.allocate_tensor_dram(N_tok_pad * bpe)
        self.JOINT_DUR_DRAM = self.allocate_tensor_dram(N_dur_pad * bpe)
        tensor_used = self.get_tensor_dram_usage()
        tensor_limit = self._program_dram_base - self._tensor_dram_base
        if self.sched is not None:   # the worker slots take the top of the tensor region
            tensor_limit = PARAKEET_WORKER_ARENA_BASE - self._tensor_dram_base
        print(f"  Tensor alloc: {tensor_used / 1024**2:.1f} MB "
              f"(budget: {tensor_limit / 1024**2:.0f} MB)")
        assert tensor_used <= tensor_limit, (
            f"TENSOR DRAM OVERFLOW: {tensor_used/1024**2:.1f} MB used > "
            f"{tensor_limit/1024**2:.0f} MB budget. "
            f"Tensors bleed into program region!"
        )
        self.register_per_engine_scratch(L_pad)
    # -----------------------------------------------------------------------
    # Multi-engine (--engines N > 1). Nothing below runs when num_engines == 1.
    # -----------------------------------------------------------------------
    def _worker_slot(self, i):
        """[lo, hi) of worker engine i's private slot (1 <= i < num_engines)."""
        lo = PARAKEET_WORKER_ARENA_BASE + (i - 1) * self.worker_slot_bytes
        return lo, lo + self.worker_slot_bytes

    def _check_worker_bounds(self, what):
        """Workers' tensor and program cursors must stay inside their own slot (the scheduler's
        explicit-base map has no ISA bounds check: an overflow would silently write the next
        worker's program)."""
        for i, w in enumerate(self.sched.workers, start=1):
            lo, hi = self._worker_slot(i)
            assert w.get_tensor_dram_addr() <= lo + WORKER_PROGRAM_OFF, (
                f"{what}: worker {i} scratch ends at 0x{w.get_tensor_dram_addr():X}, past its "
                f"tensor slice 0x{lo + WORKER_TENSOR_OFF:X}..0x{lo + WORKER_PROGRAM_OFF:X}")
            assert w.get_program_dram_addr() <= hi, (
                f"{what}: worker {i} programs end at 0x{w.get_program_dram_addr():X}, past its "
                f"slot end 0x{hi:X} ({self.worker_slot_bytes >> 20} MB slots at "
                f"{self.num_engines} engines)")

    def register_per_engine_scratch(self, L_pad):
        """Scratch WRITTEN inside sharded rounds gets one copy per engine. The primary keeps the
        model buffers (its single-engine addresses); workers get zero-filled copies in their slot.
        Called from tensor_init in a fixed order, so the worker addresses (which the worker
        programs embed) are the same when a program image is replayed."""
        if self.sched is None:
            return
        bpe, D, dk = self.bytes_per_element, self.d_model, self.head_dim
        SC = self.sub_channels
        P_pad = pad_to_multiple(2 * L_pad - 1, self.block_size)
        # back-transpose staging of the channel round: (L_pad, channels) dense, primary-only buffer
        self.CONV_BT_DRAM = self.allocate_tensor_dram(L_pad * D * bpe)
        assert self.get_tensor_dram_addr() <= PARAKEET_WORKER_ARENA_BASE, (
            f"primary tensors end at 0x{self.get_tensor_dram_addr():X}, inside the worker arena")
        scratch = [
            ("att_a", self.CONV_A_DRAM, L_pad * dk),           # Q_h + bias, then attn @ V_h
            ("att_b", self.CONV_B_DRAM, P_pad * dk),           # K_h, P_h, V_h
            ("att_score", self.SCORE_DRAM, L_pad * L_pad),
            ("att_pos", self.CONV_OUT_DRAM, L_pad * P_pad),    # positional scores (L_pad, P_pad)
            ("att_rel", self.REL_SHIFT_DRAM, L_pad * L_pad),
            ("att_vt", self.ATTN_VT_DRAM, dk * L_pad),
            ("ptemp", self.PERMUTE_TEMP_DRAM, max(D * L_pad, 2 * SC * SC)),   # transpose staging
            ("bt", self.CONV_BT_DRAM, L_pad * D),
        ]
        for name, primary_addr, n in scratch:
            self.sched.register_per_engine(name, primary_addr, n * bpe,
                                           init_tensor=torch.zeros(n, dtype=torch.bfloat16))
        self._check_worker_bounds("per-engine scratch")

    def _pe(self, name, e):
        return self.sched.per_engine_addr(name, e)

    def _round(self, body):
        """One master/worker round: body(ue, engine_idx) emitted on every engine, a full fence at
        both ends. Every engine takes part, including one whose share is empty."""
        S = self.sched
        S.release()
        body(self, 0)
        for e in S.worker_indices():
            S.begin_worker_round(e)
            body(S.engines[e], e)
            S.end_worker_round(e)
        S.join()

    def _compile_sharded(self, name, emit):
        """capture -> flag clear -> worker captures -> emit() (rounds) -> worker programs ->
        HALT -> primary program. Returns the primary program address; the worker programs are
        recorded in self.worker_progs under it (run_program launches them)."""
        S = self.sched
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        S.begin_program()
        try:
            emit()
            worker_addrs = S.finalize()
        except Exception:
            S.abort_program()
            self.stop_capture()
            self.clear_capture_buffer()
            raise
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        assert self.get_program_dram_addr() <= PARAKEET_MAP_END, f"{name}: primary programs overran the map"
        sizes = [w.get_program_dram_addr() - a for w, a in zip(S.workers, worker_addrs)]
        self.worker_progs[prog] = list(zip(worker_addrs, sizes))
        self.worker_prog_names[name] = prog
        self._check_worker_bounds(name)
        return prog

    def run_program(self, program_addr, timeout=50.0):
        """program_execute, launching the program's worker programs first when it has any.
        Returns (latency_us, gflops) of the primary, whose counter spans the workers' share (the
        primary's last join waits for every worker)."""
        workers = self.worker_progs.get(program_addr)
        if not workers:
            return self.program_execute(program_addr, timeout=timeout)
        S = self.sched
        if not self._flags_cleared:
            S.preclear_flags()       # once per process: clears flags a killed run left set
            self._flags_cleared = True
        S.start_workers([a for a, _ in workers])     # BEFORE the primary, every run
        try:
            result = self.program_execute(program_addr, timeout=timeout)
        except TimeoutError:
            busy = [i for i, e in enumerate(S.engines) if e.is_queue_busy()]
            _original_print(f"  [multi-engine] program 0x{program_addr:X}: engines still busy {busy} "
                            f"(barrier desync or a missing worker)")
            raise
        for w in S.workers:          # before any readback
            w.wait_queue(timeout)
        return result

    def _smart_transpose_rows(self, ue, M_in, N_in, input_dram_addr, output_dram_addr, r0, r1):
        """Rows [r0, r1) of the 2-D transpose (M_in, N_in) -> (N_in, pad64(M_in)).

        Phase 2 of bf16_smart_permute_core (the 2-D case has identity Q1/Q3) restricted to a range
        of OUTPUT rows, with the same chunking and the same instructions per row, so the engines of
        a round split one transpose by output row."""
        from user_dma_core import (URAM_START_ADDR, URAM_SECTION, URAM_WRITE_SRC,
                                   URAM_NEAR_FULL_ELEMENTS as NEAR_FULL, URAM_HALF_ELEMENTS as HALF)
        bpe = 2
        N_transpose = N_in
        M_aligned = pad_to_multiple(M_in, UE_VECTOR_SIZE)
        input_uram_addr = URAM_START_ADDR
        ue.ue_memcpy_from_dram(self.w["IDENTITY_64"], UE_VECTOR_SIZE * UE_VECTOR_SIZE * bpe,
                               0, input_uram_addr, URAM_SECTION.URAM_A.value)
        max_N_chunk = min(((NEAR_FULL // N_transpose) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE, M_aligned)
        max_M_chunk = min(N_transpose, HALF // N_transpose, HALF // max_N_chunk)
        remaining_M = r1 - r0
        start_vec = r0
        out_chunk = output_dram_addr + r0 * M_aligned * bpe
        while remaining_M > 0:
            cur_M = min(max_M_chunk, remaining_M)
            output_uram = UE_VECTOR_SIZE
            remaining_N = M_aligned
            weight_addr = input_dram_addr
            out_offset = out_chunk
            while remaining_N > 0:
                cur_N = min(max_N_chunk, remaining_N)
                ue.ue_memcpy_from_dram(weight_addr, cur_N * N_transpose * bpe,
                                       0, URAM_START_ADDR, URAM_SECTION.URAM_B.value)
                for i in range(cur_M):
                    abs_row = start_vec + i
                    vec_idx = abs_row % UE_VECTOR_SIZE
                    col_block = abs_row // UE_VECTOR_SIZE
                    ue.ue_arithmetic_op(0, 0, N_transpose // UE_VECTOR_SIZE, 0, 0, LALU_MODE.BYPASS.value, 0,
                        0, 0, output_uram, URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                        UE_MODE.BF16_DOT_PRODUCT, 0, input_uram_addr + vec_idx, URAM_START_ADDR + col_block,
                        1, 0, cur_N * N_transpose, cur_N)
                    ue.ue_memcpy_to_dram(0, URAM_SECTION.URAM_A.value, output_uram,
                                         out_offset + i * M_aligned * bpe, cur_N * bpe)
                remaining_N -= cur_N
                out_offset += cur_N * bpe
                weight_addr += cur_N * N_transpose * bpe
            out_chunk += cur_M * M_aligned * bpe
            remaining_M -= cur_M
            start_vec += cur_M

    def _transpose_col_range(self, ue, M, N, c_lo, c_hi, input_dram_addr, output_dram_addr, temp_dram_addr):
        """Columns [c_lo, c_hi) of chunked_transpose_core_dram (M, N) -> (N, M_aligned): the same
        64-column chunk body, for this engine's chunks only. c_lo / c_hi are 64-aligned."""
        bpe, VS = 2, UE_VECTOR_SIZE
        assert c_lo % VS == 0 and (c_hi % VS == 0 or c_hi == N), (c_lo, c_hi)
        M_aligned = ((M - 1) // VS + 1) * VS
        for c in range(c_lo // VS, (c_hi + VS - 1) // VS):
            col_start = c * VS
            col_end = min(col_start + VS, N)
            chunk_cols = col_end - col_start
            chunk_cols_pad = ((chunk_cols - 1) // VS + 1) * VS
            ue.accelerator_memory_to_sram(
                accelerator_dram_address=input_dram_addr + col_start * bpe, sram_address=URAM_A_BASE,
                element_size=M * chunk_cols, stride_bytes_per_chunk=chunk_cols * bpe, stride_jump_bytes=N * bpe)
            ue.sram_to_accelerator_memory(
                sram_address=URAM_A_BASE, accelerator_dram_address=temp_dram_addr, element_size=M * chunk_cols_pad)
            smart_bf16_permute_core(
                ue, dims=[M, chunk_cols_pad], permute_indices=[1, 0],
                input_dram_addr=temp_dram_addr,
                output_dram_addr=output_dram_addr + col_start * M_aligned * bpe,
                params_dram_addr=self.w["IDENTITY_64"],
                temp_dram_start=temp_dram_addr + M * chunk_cols_pad * bpe)

    @staticmethod
    def _sram_add(ue, a_addr, b_addr, out_addr, n_elems):
        """out = a + b over n_elems contiguous elements (the encoder's URAM residual adds)."""
        ue.accelerator_memory_to_sram(a_addr, URAM_A_BASE, n_elems)
        ue.accelerator_memory_to_sram(b_addr, URAM_B_BASE, n_elems)
        ue.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, n_elems)
        ue.sram_to_accelerator_memory(URAM_A_BASE, out_addr, n_elems)

    # ---- sharded subsampling stem ------------------------------------------------------------
    def _compile_im2col_s0_sharded(self, T_mel):
        """compile_im2col_s0 over output rows: each engine builds ITS rows of R_combined (the
        strided mel row selection) and multiplies them by G. No cross-engine read, one round."""
        from user_dma_core import URAM_START_ADDR, URAM_SECTION, URAM_NEAR_FULL_SIZE
        bpe, W_in, stride, padding = 2, self.n_mels, 2, 1
        H_out = (T_mel + 2 * padding - 3) // stride + 1
        W_out = (W_in + 2 * padding - 3) // stride + 1
        K_g = pad_to_multiple(3 * W_in, self.block_size)
        N_g = W_out * 64
        row_bytes = W_in * bpe
        self.dma_to_accelerator_memory(self.IM2COL_R_DRAM, torch.zeros(H_out * K_g, dtype=torch.bfloat16))
        split = _engine_split(H_out, self.num_engines)

        def body(ue, e):
            oh0, n_oh = split[e]
            if n_oh == 0:
                return
            for kh in range(3):
                lo = max(oh0, (padding - kh + stride - 1) // stride, 0)
                hi = min(oh0 + n_oh, H_out, (T_mel + padding - kh + stride - 1) // stride)
                n_rows = hi - lo
                if n_rows <= 0:
                    continue
                first_input_row = lo * stride - padding + kh
                read_bytes = n_rows * row_bytes
                max_read = (URAM_NEAR_FULL_SIZE // row_bytes) * row_bytes
                offset = 0
                while offset < read_bytes:
                    chunk = min(read_bytes - offset, max_read)
                    src_row = first_input_row + (offset // row_bytes) * stride
                    oh_base = lo + offset // row_bytes
                    ue.ue_memcpy_from_dram(
                        self.MEL_DRAM + src_row * W_in * bpe, chunk, 0, URAM_START_ADDR,
                        URAM_SECTION.URAM_A.value, stride_bytes_per_chunk=row_bytes,
                        stride_jump_bytes=stride * row_bytes)
                    ue.ue_memcpy_to_dram(
                        0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                        self.IM2COL_R_DRAM + oh_base * K_g * bpe + kh * W_in * bpe, chunk,
                        stride_bytes_per_chunk=row_bytes, stride_jump_bytes=K_g * bpe)
                    offset += chunk
            ue.matmat_mul_core(M=n_oh, K=K_g, N=N_g,
                A_DRAM_ADDR=self.IM2COL_R_DRAM + oh0 * K_g * bpe,
                B_DRAM_ADDR=self.w["IM2COL_G_S0"],
                OUTPUT_DRAM_ADDR=self.SUB_PATCH_DRAM + oh0 * N_g * bpe)

        prog = self._compile_sharded("im2col_s0", lambda: self._round(body))
        return prog, H_out, W_out

    def _compile_sub_stage0_sharded(self, N0, padded_k, SC):
        bpe = self.bytes_per_element
        split = _engine_split(N0, self.num_engines)

        def body(ue, e):
            r0, n = split[e]
            if n:
                ue.matmat_mul_core(M=n, K=padded_k, N=SC,
                    A_DRAM_ADDR=self.SUB_PATCH_DRAM + r0 * padded_k * bpe, B_DRAM_ADDR=self.w["SUB_CONV0_W"],
                    OUTPUT_DRAM_ADDR=self.SUB_OUT0_DRAM + r0 * SC * bpe,
                    C_DRAM_ADDR=self.w["SUB_CONV0_B"], clamp_enable=True)

        prog = self._compile_sharded("prog_s0", lambda: self._round(body))
        return prog, 2 * N0 * padded_k * SC

    def _compile_im2col_dw_sharded(self, H_in, W_in, N_out_pad, input_dram_addr, g_key):
        """compile_im2col_dw over channels: each engine transposes ITS channel rows, builds their
        row selections and runs their rows of the gather matmul. Channel c only ever touches its
        own rows of every buffer, so the whole program is one round."""
        from user_dma_core import URAM_START_ADDR, URAM_SECTION, URAM_NEAR_FULL_SIZE
        bpe, SC, stride, padding = 2, self.sub_channels, 2, 1
        N_in = H_in * W_in
        H_out = (H_in + 2 * padding - 3) // stride + 1
        W_out = (W_in + 2 * padding - 3) // stride + 1
        H_out_pad = N_out_pad // W_out
        K_g = pad_to_multiple(3 * W_in, self.block_size)
        N_g = W_out * 64
        row_bytes = W_in * bpe
        self.dma_to_accelerator_memory(self.IM2COL_R_DW_DRAM,
            torch.zeros(SC * H_out_pad * K_g, dtype=torch.bfloat16))
        M_aligned = pad_to_multiple(N_in, self.block_size)
        use_stride = (row_bytes >= UE_VECTOR_SIZE * bpe)
        max_read = (URAM_NEAR_FULL_SIZE // row_bytes) * row_bytes
        split = _engine_split(SC, self.num_engines)

        def body(ue, e):
            c0, nc = split[e]
            if nc == 0:
                return
            # Step 1: rows [c0, c0+nc) of the (N_in, SC) -> (SC, N_in) transpose
            self._smart_transpose_rows(ue, N_in, SC, input_dram_addr, self.IM2COL_TRANSPOSE_DRAM, c0, c0 + nc)
            # Step 2: per-channel row selection (the same DMAs as compile_im2col_dw)
            for c in range(c0, c0 + nc):
                ch_base = self.IM2COL_TRANSPOSE_DRAM + c * M_aligned * bpe
                r_base = self.IM2COL_R_DW_DRAM + c * H_out_pad * K_g * bpe
                for kh in range(3):
                    oh_start = max(0, (padding - kh + stride - 1) // stride)
                    oh_end = min(H_out, (H_in + padding - kh + stride - 1) // stride)
                    n_rows = oh_end - oh_start
                    if n_rows <= 0:
                        continue
                    first_input_row = oh_start * stride - padding + kh
                    if use_stride:
                        read_bytes = n_rows * row_bytes
                        offset = 0
                        while offset < read_bytes:
                            chunk = min(read_bytes - offset, max_read)
                            src_row = first_input_row + (offset // row_bytes) * stride
                            oh_base = oh_start + offset // row_bytes
                            ue.ue_memcpy_from_dram(
                                ch_base + src_row * W_in * bpe, chunk, 0, URAM_START_ADDR,
                                URAM_SECTION.URAM_A.value, stride_bytes_per_chunk=row_bytes,
                                stride_jump_bytes=stride * row_bytes)
                            ue.ue_memcpy_to_dram(
                                0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                                r_base + oh_base * K_g * bpe + kh * W_in * bpe, chunk,
                                stride_bytes_per_chunk=row_bytes, stride_jump_bytes=K_g * bpe)
                            offset += chunk
                    else:
                        for j in range(n_rows):
                            src_row = first_input_row + j * stride
                            ue.ue_memcpy_from_dram(
                                ch_base + src_row * W_in * bpe, row_bytes, 0, URAM_START_ADDR,
                                URAM_SECTION.URAM_A.value)
                            ue.ue_memcpy_to_dram(
                                0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                                r_base + (oh_start + j) * K_g * bpe + kh * W_in * bpe, row_bytes)
            # Step 3: this engine's channels' rows of R_all @ G
            ue.matmat_mul_core(M=nc * H_out_pad, K=K_g, N=N_g,
                A_DRAM_ADDR=self.IM2COL_R_DW_DRAM + c0 * H_out_pad * K_g * bpe,
                B_DRAM_ADDR=self.w[g_key],
                OUTPUT_DRAM_ADDR=self.SUB_PATCH_DRAM + c0 * H_out_pad * N_g * bpe)

        name = "im2col_s1" if g_key == "IM2COL_G_S1" else "im2col_s2"
        prog = self._compile_sharded(name, lambda: self._round(body))
        return prog, H_out, W_out

    def _compile_sub_stage_dw_pw_sharded(self, N_in, N_out, SC, dw_patch_addr, dw_w_key, dw_b_key, pw_w_key, pw_b_key):
        """compile_sub_stage_dw_pw in three rounds: DW + bias over channels | the (SC, N) -> (N, SC)
        transpose over 256-position chunks (each needs every channel) | PW over rows."""
        bpe = self.bytes_per_element
        N_out_pad = pad_to_multiple(N_out, self.block_size)
        dw_bias = torch.zeros(SC, dtype=torch.bfloat16)
        self.dma_read(DMA_DEVICE_C2H, self.w[dw_b_key], dw_bias, SC * bpe)
        chunk = SC
        starts = list(range(0, N_out_pad, chunk))
        ch_split = _engine_split(SC, self.num_engines)
        sp_split = _engine_split(len(starts), self.num_engines)
        row_split = _engine_split(N_out_pad, self.num_engines)

        def dw_body(ue, e):
            c0, nc = ch_split[e]
            for ch in range(c0, c0 + nc):
                ue.matmat_mul_core(M=1, K=64, N=N_out_pad,
                    A_DRAM_ADDR=self.w[dw_w_key] + ch * 64 * bpe,
                    B_DRAM_ADDR=dw_patch_addr + ch * N_out_pad * 64 * bpe,
                    OUTPUT_DRAM_ADDR=self.SUB_DW_OUT_DRAM + ch * N_out_pad * bpe)
            for ch in range(c0, c0 + nc):
                out_addr = self.SUB_DW_OUT_DRAM + ch * N_out_pad * bpe
                ue.accelerator_memory_to_sram(out_addr, URAM_A_BASE, N_out_pad)
                ue.broadcast_add(scalar=dw_bias[ch].float().item(),
                    sram_start_addr=URAM_A_BASE, sram_wb_addr=URAM_A_BASE, element_size=N_out_pad)
                ue.sram_to_accelerator_memory(URAM_A_BASE, out_addr, N_out_pad)

        def tr_body(ue, e):
            k0, nk = sp_split[e]
            ptemp = self._pe("ptemp", e)
            for c_start in starts[k0:k0 + nk]:
                c_end = min(c_start + chunk, N_out_pad)
                c_len = c_end - c_start
                c_len_pad = pad_to_multiple(c_len, self.block_size)
                for ch in range(SC):
                    ue.accelerator_memory_to_sram(self.SUB_DW_OUT_DRAM + (ch * N_out_pad + c_start) * bpe,
                                                  URAM_A_BASE, c_len)
                    ue.sram_to_accelerator_memory(URAM_A_BASE, ptemp + ch * c_len_pad * bpe, c_len)
                bf16_smart_permute_core(ue,
                    dims=[SC, c_len_pad], permute_indices=[1, 0],
                    input_dram_addr=ptemp,
                    output_dram_addr=self.SUB_PW_IN_DRAM + c_start * SC * bpe,
                    params_dram_addr=self.w["IDENTITY_64"],
                    temp_dram_start=ptemp + SC * c_len_pad * bpe)

        def pw_body(ue, e):
            r0, n = row_split[e]
            if n:
                ue.matmat_mul_core(M=n, K=SC, N=SC,
                    A_DRAM_ADDR=self.SUB_PW_IN_DRAM + r0 * SC * bpe, B_DRAM_ADDR=self.w[pw_w_key],
                    OUTPUT_DRAM_ADDR=self.SUB_PW_IN_DRAM + r0 * SC * bpe,
                    C_DRAM_ADDR=self.w[pw_b_key], clamp_enable=True)

        def emit():
            self._round(dw_body)
            self._round(tr_body)
            self._round(pw_body)

        name = "prog_s1" if dw_w_key == "SUB_DW1_W" else "prog_s2"
        prog = self._compile_sharded(name, emit)
        flops = SC * 2 * 64 * N_out_pad + 2 * N_out * SC * SC
        return prog, flops

    def _compile_sub_flatten_linear_sharded(self, H2, W2):
        D, bpe = self.d_model, self.bytes_per_element
        K = W2 * self.sub_channels
        split = _engine_split(H2, self.num_engines)

        def body(ue, e):
            r0, n = split[e]
            if n:
                ue.matmat_mul_core(M=n, K=K, N=D,
                    A_DRAM_ADDR=self.SUB_PW_IN_DRAM + r0 * K * bpe, B_DRAM_ADDR=self.w["SUB_OUT_W_PERM"],
                    OUTPUT_DRAM_ADDR=self.INPUT_DRAM + r0 * D * bpe, C_DRAM_ADDR=self.w["SUB_OUT_B"])

        prog = self._compile_sharded("prog_flatten_lin", lambda: self._round(body))
        return prog, 2 * H2 * K * D

    def compile_im2col_s0(self, T_mel):
        """Compile accelerator program for stage-0 im2col via permutation-matrix matmul.

        Builds R_combined(H_out, 3*W_in) in IM2COL_R_DRAM via strided DMA (row
        selection from MEL_DRAM), then matmuls R @ G → (N0, 64) at SUB_PATCH_DRAM.

        Must be called after mel is uploaded to MEL_DRAM.
        Returns (program_addr, H_out, W_out).
        """
        if self.sched is not None:
            return self._compile_im2col_s0_sharded(T_mel)
        from user_dma_core import URAM_START_ADDR, URAM_SECTION, URAM_NEAR_FULL_SIZE
        bpe = 2
        W_in = self.n_mels  # 128
        stride = 2
        padding = 1
        H_out = (T_mel + 2 * padding - 3) // stride + 1
        W_out = (W_in + 2 * padding - 3) // stride + 1
        N0 = H_out * W_out
        K_g = pad_to_multiple(3 * W_in, self.block_size)  # 384 (already aligned)
        N_g = W_out * 64      # 4096
        row_bytes = W_in * bpe  # 256 bytes per mel row — well above 32-byte AXI min

        # Pre-zero R_combined (padding rows stay zero)
        self.dma_to_accelerator_memory(self.IM2COL_R_DRAM,
            torch.zeros(H_out * K_g, dtype=torch.bfloat16))

        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        inst_id = 0

        # Build R_combined(H_out, 3*W_in) via strided DMA.
        # Row oh = [mel_row[oh*2-1] | mel_row[oh*2] | mel_row[oh*2+1]]
        for kh in range(3):
            # First valid oh where input row oh*2 - 1 + kh >= 0
            oh_start = max(0, (padding - kh + stride - 1) // stride)
            # Last valid oh (exclusive) where input row < T_mel
            oh_end = min(H_out, (T_mel + padding - kh + stride - 1) // stride)
            n_rows = oh_end - oh_start
            if n_rows <= 0:
                continue

            first_input_row = oh_start * stride - padding + kh
            read_bytes = n_rows * row_bytes

            # Chunk to fit URAM (contiguous packing of n_rows * W_in elements)
            max_read = (URAM_NEAR_FULL_SIZE // row_bytes) * row_bytes
            offset = 0
            while offset < read_bytes:
                chunk = min(read_bytes - offset, max_read)
                rows_in_chunk = chunk // row_bytes
                src_row = first_input_row + (offset // row_bytes) * stride
                oh_base = oh_start + offset // row_bytes

                # Strided read: gather every-other mel row into URAM
                src = self.MEL_DRAM + src_row * W_in * bpe
                self.ue_memcpy_from_dram(
                    src, chunk, 0, URAM_START_ADDR,
                    URAM_SECTION.URAM_A.value,
                    stride_bytes_per_chunk=row_bytes,
                    stride_jump_bytes=stride * row_bytes)
                self.wait_queue(); inst_id += 1

                # Strided write: scatter into kh-th column block of R_combined
                dst = (self.IM2COL_R_DRAM
                       + oh_base * K_g * bpe
                       + kh * W_in * bpe)
                self.ue_memcpy_to_dram(
                    0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                    dst, chunk,
                    stride_bytes_per_chunk=row_bytes,
                    stride_jump_bytes=K_g * bpe)
                self.wait_queue(); inst_id += 1

                offset += chunk

        # Matmul: R_combined(H_out, K_g) @ G(K_g, N_g) → (H_out, N_g) = (N0, 64)
        self.matmat_mul_core(M=H_out, K=K_g, N=N_g,
            A_DRAM_ADDR=self.IM2COL_R_DRAM,
            B_DRAM_ADDR=self.w["IM2COL_G_S0"],
            OUTPUT_DRAM_ADDR=self.SUB_PATCH_DRAM)

        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        prog_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(prog_bytes)
        return prog, H_out, W_out
    def compile_mel_matmul(self, T_mel_padded: int):
        """Compile matmul + log for mel spectrogram: fb(128×320) @ power^T(T_padded×320)."""
        K_padded = pad_to_multiple(257, self.block_size)  # 320
        self.clear_capture_buffer()
        self.start_capture()
        self.matmat_mul_core(M=self.n_mels, K=K_padded, N=T_mel_padded,
                             A_DRAM_ADDR=self.w["MEL_FB"],
                             B_DRAM_ADDR=self.POWER_DRAM,
                             OUTPUT_DRAM_ADDR=self.MEL_TEMP_DRAM,
                             log_enable=True)
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        return prog
    def compile_mel_norm(self, T_mel: int, T_mel_padded: int):
        """Compile custom masked layer norm with 0 CPU round-trips.

        Per-row sequence (7 HW ops, all compiled inline):
          0. eltwise_mul_core(x, mask)          → zero pads in x
          1. start_queue_for_bf16_layer_norm_mean → LALU = sum(x_real)/N  (pads=0)
          2. ADD_BROADCAST(LALU_RESULT_NEGATE)    → x - mean
          3. eltwise_mul_core(x, mask)           → zero pads in centered x
          4. start_queue_for_bf16_rms_mean        → LALU = 1/rms
          5. MUL_BROADCAST(LALU_RESULT)           → (x-μ)/rms
          6. broadcast_mul(sqrt(T_mel/N))         → correct rms divisor
        """
        N = T_mel_padded
        zeros_sram = 0x80000
        mask_sram = zeros_sram + N * 2
        vector_sram = 0x00000
        chunk_size = min(URAM_NEAR_FULL_ELEMENTS // N, self.n_mels)
        correction = math.sqrt(T_mel / N)
        # NeMo normalizes by (std + 1e-5); the LALU RSQRT adds its offset to the
        # sum of squares, so use the matching variance epsilon (1e-5)^2.
        mel_lalu_a = self._norm_epsilon_lalu_a("compile_mel_norm", N, MEL_NORM_EPS ** 2)

        self.clear_capture_buffer()
        self.start_capture()

        # Load zeros + mask from DRAM → SRAM (URAM_B)
        self.accelerator_memory_to_sram(self.ZEROS_DRAM, zeros_sram, N)
        self.accelerator_memory_to_sram(self.MASK_DRAM, mask_sram, N)

        for i, m_take in self.chunk_ranges(self.n_mels, chunk_size):
            self.accelerator_memory_to_sram(
                self.MEL_TEMP_DRAM + i * N * 2, vector_sram, m_take * N)

            for j in range(m_take):
                row = vector_sram + j * N * 2

                self.eltwise_mul_core(row, mask_sram, row, N)
                self.start_queue_for_bf16_layer_norm_mean(row, zeros_sram, N)
                self.start_queue_broadcast(UE_MODE.ADD_BROADCAST,
                    BROADCAST_MODE.LALU_RESULT_NEGATE, row, row, N)
                self.eltwise_mul_core(row, mask_sram, row, N)
                self.start_queue_for_bf16_rms_mean(row, N, lalu_a=mel_lalu_a)
                self.start_queue_broadcast(UE_MODE.MUL_BROADCAST,
                    BROADCAST_MODE.LALU_RESULT, row, row, N)
                self.broadcast_mul(correction, row, row, N)

            self.sram_to_accelerator_memory(
                vector_sram, self.MEL_TEMP_DRAM + i * N * 2, m_take * N)

        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        return prog
    def compile_mel_transpose(self, T_mel_padded: int):
        """Compile 2D transpose (128, T_padded) -> (T_padded, 128) via bf16_transpose_core."""
        self.clear_capture_buffer()
        self.start_capture()
        self.bf16_transpose_core(M=self.n_mels, N=T_mel_padded,
                                  INPUT_DRAM_ADDR=self.MEL_TEMP_DRAM,
                                  OUTPUT_DRAM_ADDR=self.MEL_DRAM)
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        return prog
    def compile_im2col_dw(self, H_in, W_in, N_out_pad, input_dram_addr, g_key):
        """Compile accelerator program for depthwise im2col via transpose + permutation-matrix matmul.

        Input: (H_in * W_in, SC) at input_dram_addr (spatial-major, SC=256 channels interleaved).
        Output: (SC, N_out_pad, 64) at SUB_PATCH_DRAM.

        Steps compiled into one program:
        1. Transpose (N_in, SC) → (SC, N_in) via bf16_smart_permute_core
        2. Build R_all (SC * H_out_pad, 3 * W_in) via strided DMA (per-channel row selection)
        3. Matmul: R_all @ G → (SC * H_out_pad, W_out * 64) = (SC, N_out_pad, 64)

        Returns (program_addr, H_out, W_out).
        """
        if self.sched is not None:
            return self._compile_im2col_dw_sharded(H_in, W_in, N_out_pad, input_dram_addr, g_key)
        from user_dma_core import URAM_START_ADDR, URAM_SECTION, URAM_NEAR_FULL_SIZE
        bpe = 2
        SC = self.sub_channels  # 256
        stride = 2
        padding = 1
        N_in = H_in * W_in
        H_out = (H_in + 2 * padding - 3) // stride + 1
        W_out = (W_in + 2 * padding - 3) // stride + 1
        N_out = H_out * W_out
        # Pad H_out so H_out_pad * W_out == N_out_pad (keeps (SC, N_out_pad, 64) layout aligned)
        H_out_pad = N_out_pad // W_out
        K_g = pad_to_multiple(3 * W_in, self.block_size)  # must be multiple of 64 for matmul
        N_g = W_out * 64
        row_bytes = W_in * bpe  # bytes per spatial row (one channel)

        # Pre-zero R_all (padding rows stay zero — extra K_g columns beyond 3*W_in also zero)
        self.dma_to_accelerator_memory(self.IM2COL_R_DW_DRAM,
            torch.zeros(SC * H_out_pad * K_g, dtype=torch.bfloat16))

        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()

        # Step 1: Transpose (N_in, SC) → (SC, N_in)
        bf16_smart_permute_core(self,
            dims=[N_in, SC],
            permute_indices=[1, 0],
            input_dram_addr=input_dram_addr,
            output_dram_addr=self.IM2COL_TRANSPOSE_DRAM,
            params_dram_addr=self.w["IDENTITY_64"],
            temp_dram_start=self.IM2COL_PERMUTE_TEMP_DRAM)

        # Step 2: Build R_all (SC * H_out_pad, 3 * W_in) via strided DMA.
        # After transpose, the output is (SC, M_aligned) where M_aligned = pad(N_in, 64).
        # Channel c starts at IM2COL_TRANSPOSE_DRAM + c * M_aligned * bpe.
        M_aligned = pad_to_multiple(N_in, self.block_size)
        uram_row_bytes = UE_VECTOR_SIZE * bpe  # 128 bytes — minimum for strided DMA
        use_stride = (row_bytes >= uram_row_bytes)
        inst_id = 0
        max_read = (URAM_NEAR_FULL_SIZE // row_bytes) * row_bytes
        for c in range(SC):
            ch_base = self.IM2COL_TRANSPOSE_DRAM + c * M_aligned * bpe
            r_base = self.IM2COL_R_DW_DRAM + c * H_out_pad * K_g * bpe
            for kh in range(3):
                oh_start = max(0, (padding - kh + stride - 1) // stride)
                oh_end = min(H_out, (H_in + padding - kh + stride - 1) // stride)
                n_rows = oh_end - oh_start
                if n_rows <= 0:
                    continue
                first_input_row = oh_start * stride - padding + kh

                if use_stride:
                    # Batched strided DMA (row_bytes >= 1 URAM row)
                    read_bytes = n_rows * row_bytes
                    offset = 0
                    while offset < read_bytes:
                        chunk = min(read_bytes - offset, max_read)
                        src_row = first_input_row + (offset // row_bytes) * stride
                        oh_base = oh_start + offset // row_bytes
                        src = ch_base + src_row * W_in * bpe
                        self.ue_memcpy_from_dram(
                            src, chunk, 0, URAM_START_ADDR,
                            URAM_SECTION.URAM_A.value,
                            stride_bytes_per_chunk=row_bytes,
                            stride_jump_bytes=stride * row_bytes)
                        self.wait_queue(); inst_id += 1
                        dst = r_base + oh_base * K_g * bpe + kh * W_in * bpe
                        self.ue_memcpy_to_dram(
                            0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                            dst, chunk,
                            stride_bytes_per_chunk=row_bytes,
                            stride_jump_bytes=K_g * bpe)
                        self.wait_queue(); inst_id += 1
                        offset += chunk
                else:
                    # Individual row DMA (row_bytes < 1 URAM row)
                    for j in range(n_rows):
                        src_row = first_input_row + j * stride
                        src = ch_base + src_row * W_in * bpe
                        self.ue_memcpy_from_dram(
                            src, row_bytes, 0, URAM_START_ADDR,
                            URAM_SECTION.URAM_A.value)
                        self.wait_queue(); inst_id += 1
                        dst = r_base + (oh_start + j) * K_g * bpe + kh * W_in * bpe
                        self.ue_memcpy_to_dram(
                            0, URAM_SECTION.URAM_A.value, URAM_START_ADDR,
                            dst, row_bytes)
                        self.wait_queue(); inst_id += 1

        # Step 3: Matmul R_all @ G → (SC * H_out_pad, W_out * 64) = (SC, N_out_pad, 64)
        self.matmat_mul_core(M=SC * H_out_pad, K=K_g, N=N_g,
            A_DRAM_ADDR=self.IM2COL_R_DW_DRAM,
            B_DRAM_ADDR=self.w[g_key],
            OUTPUT_DRAM_ADDR=self.SUB_PATCH_DRAM)

        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        prog_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(prog_bytes)
        return prog, H_out, W_out
    def compile_sub_stage0(self, N0, padded_k, SC):
        """HW program: im2col patches(N0,64) @ W(64,256) + bias, ReLU. Patches pre-built on host."""
        if self.sched is not None:
            return self._compile_sub_stage0_sharded(N0, padded_k, SC)
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        self.matmat_mul_core(M=N0, K=padded_k, N=SC,
            A_DRAM_ADDR=self.SUB_PATCH_DRAM, B_DRAM_ADDR=self.w["SUB_CONV0_W"],
            OUTPUT_DRAM_ADDR=self.SUB_OUT0_DRAM,
            C_DRAM_ADDR=self.w["SUB_CONV0_B"], clamp_enable=True)
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        return prog, 2 * N0 * padded_k * SC
    def compile_sub_stage_dw_pw(self, N_in, N_out, SC, dw_patch_addr, dw_w_key, dw_b_key, pw_w_key, pw_b_key):
        """HW program: DW patches(N_out,64) @ kernels via per-channel matmul, then PW(N_out,256)@(256,256)+bias+ReLU.
        DW im2col patches pre-built on host at dw_patch_addr as (SC, N_out_pad, 64).
        N_out is padded to N_out_pad (next multiple of block_size) for aligned matmuls."""
        if self.sched is not None:
            return self._compile_sub_stage_dw_pw_sharded(N_in, N_out, SC, dw_patch_addr,
                                                         dw_w_key, dw_b_key, pw_w_key, pw_b_key)
        bpe = self.bytes_per_element
        N_out_pad = pad_to_multiple(N_out, self.block_size)
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        flops = 0
        # DW: per channel, kernel(1,64) @ patches(N_out_pad,64)^T = (1, N_out_pad)
        for ch in range(SC):
            kernel_addr = self.w[dw_w_key] + ch * 64 * bpe
            patch_addr = dw_patch_addr + ch * N_out_pad * 64 * bpe
            out_addr = self.SUB_DW_OUT_DRAM + ch * N_out_pad * bpe
            self.matmat_mul_core(M=1, K=64, N=N_out_pad,
                A_DRAM_ADDR=kernel_addr, B_DRAM_ADDR=patch_addr, OUTPUT_DRAM_ADDR=out_addr)
            flops += 2 * 64 * N_out_pad
        # DW bias: broadcast_add per channel
        dw_bias = torch.zeros(SC, dtype=torch.bfloat16)
        self.dma_read(DMA_DEVICE_C2H, self.w[dw_b_key], dw_bias, SC * bpe)
        for ch in range(SC):
            out_addr = self.SUB_DW_OUT_DRAM + ch * N_out_pad * bpe
            self.accelerator_memory_to_sram(out_addr, URAM_A_BASE, N_out_pad)
            self.broadcast_add(scalar=dw_bias[ch].float().item(),
                sram_start_addr=URAM_A_BASE, sram_wb_addr=URAM_A_BASE, element_size=N_out_pad)
            self.sram_to_accelerator_memory(URAM_A_BASE, out_addr, N_out_pad)
        # Chunked on-device transpose: (SC, N_out_pad) -> (N_out_pad, SC)
        chunk = SC  # 256
        for c_start in range(0, N_out_pad, chunk):
            c_end = min(c_start + chunk, N_out_pad)
            c_len = c_end - c_start
            c_len_pad = pad_to_multiple(c_len, self.block_size)
            for ch in range(SC):
                src = self.SUB_DW_OUT_DRAM + (ch * N_out_pad + c_start) * bpe
                dst = self.PERMUTE_TEMP_DRAM + ch * c_len_pad * bpe
                self.accelerator_memory_to_sram(src, URAM_A_BASE, c_len)
                self.sram_to_accelerator_memory(URAM_A_BASE, dst, c_len)
            bf16_smart_permute_core(self,
                dims=[SC, c_len_pad], permute_indices=[1, 0],
                input_dram_addr=self.PERMUTE_TEMP_DRAM,
                output_dram_addr=self.SUB_PW_IN_DRAM + c_start * SC * bpe,
                params_dram_addr=self.w["IDENTITY_64"],
                temp_dram_start=self.PERMUTE_TEMP_DRAM + SC * c_len_pad * bpe)
        # PW: (N_out_pad, 256) @ (256, 256) + bias, ReLU
        self.matmat_mul_core(M=N_out_pad, K=SC, N=SC,
            A_DRAM_ADDR=self.SUB_PW_IN_DRAM, B_DRAM_ADDR=self.w[pw_w_key],
            OUTPUT_DRAM_ADDR=self.SUB_PW_IN_DRAM,
            C_DRAM_ADDR=self.w[pw_b_key], clamp_enable=True)
        flops += 2 * N_out * SC * SC
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        return prog, flops
    def compile_sub_flatten_linear(self, H2, W2):
        """HW program: read stage-2 output (N2, SC) directly from SUB_PW_IN_DRAM as (H2, W2*SC)
        and multiply by permuted weight to produce (H2, D) at INPUT_DRAM.
        The column permute is absorbed into the weight matrix (SUB_OUT_W_PERM)."""
        if self.sched is not None:
            return self._compile_sub_flatten_linear_sharded(H2, W2)
        D = self.d_model
        K = W2 * self.sub_channels  # W2*SC = 4096
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        self.matmat_mul_core(M=H2, K=K, N=D,
            A_DRAM_ADDR=self.SUB_PW_IN_DRAM,
            B_DRAM_ADDR=self.w["SUB_OUT_W_PERM"],
            OUTPUT_DRAM_ADDR=self.INPUT_DRAM,
            C_DRAM_ADDR=self.w["SUB_OUT_B"])
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        return prog, 2 * H2 * K * D
    def prepare_attention_tiled_biases(self, L_pad):
        """Pre-tile attention bias_u and bias_v for bulk eltwise_add.
        For each layer and head, creates (L_pad, dk) tiled bias in DRAM.
        Must be called after weight_init() and before compile_encoder().
        """
        dk = self.head_dim  # 128
        bpe = self.bytes_per_element
        for layer_idx in range(self.num_layers):
            la = self.layer_addrs[layer_idx]
            for bias_key in ("ATTN_BIAS_U", "ATTN_BIAS_V"):
                # Read the full (H_heads * dk) bias from DRAM
                full_bias = torch.zeros(self.num_heads * dk, dtype=torch.bfloat16)
                self.dma_read(DMA_DEVICE_C2H, la[bias_key], full_bias, self.num_heads * dk * bpe)
                tiled_key = f"{bias_key}_TILED"
                head_addrs = []
                for h in range(self.num_heads):
                    head_bias = full_bias[h * dk:(h + 1) * dk]
                    # Tile: repeat dk-element bias L_pad times
                    tiled = head_bias.unsqueeze(0).expand(L_pad, dk).contiguous()
                    addr = self._alloc_write(tiled)
                    head_addrs.append(addr)
                la[tiled_key] = head_addrs
    def _enc_matmul(self, M, K, N, A_DRAM_ADDR, w_addr, OUTPUT_DRAM_ADDR, **kw):
        """Encoder matmul (bf16)."""
        self.matmat_mul_core(M=M, K=K, N=N, A_DRAM_ADDR=A_DRAM_ADDR,
            B_DRAM_ADDR=w_addr, OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR, **kw)
    def compile_encoder(self, L_pad, toeplitz_addrs, bn_tiled):
        """Compile full 24-layer conformer encoder. Returns (program_addr, program_bytes).
        Must call prepare_attention_tiled_biases(L_pad) before this.
        Args:
            L_pad: padded sequence length
            toeplitz_addrs: list of 24 DRAM addresses for Toeplitz DW conv matrices
            bn_tiled: list of 24 (tiled_scale_addr, tiled_shift_addr) tuples
        """
        if self.sched is not None:
            return self._compile_encoder_sharded(L_pad, toeplitz_addrs, bn_tiled)
        D, FF, H_heads, dk = self.d_model, self.ff_dim, self.num_heads, self.head_dim
        bpe = self.bytes_per_element
        P = 2 * L_pad - 1
        P_pad = pad_to_multiple(P, self.block_size)

        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        total_flops = 0

        L_PAD_REG = self.alloc_isa_reg()
        P_PAD_REG = self.alloc_isa_reg()
        D_REG     = self.alloc_isa_reg()
        self.generate_instruction_add_set(L_PAD_REG, L_pad)
        self.generate_instruction_add_set(P_PAD_REG, P_pad)
        self.generate_instruction_add_set(D_REG, D)

        for layer_idx in range(self.num_layers):
            la = self.layer_addrs[layer_idx]

            # ===== FF1 (half-step residual, K-split) =====
            FF_HALF = FF // 2
            self.layer_norm_core_dram(epsilon=LN_EPS, M=L_pad, N=D,A_DRAM_ADDR=self.INPUT_DRAM, OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM,GAMMA_DRAM_ADDR=la["LN_FF1_WEIGHT"], BETA_DRAM_ADDR=la["LN_FF1_BIAS"])
            # Up-proj split: two (L_pad, D) @ (D, FF/2) = (L_pad, FF/2) with SiLU
            self._enc_matmul(L_pad, D, FF_HALF, self.LN_OUT_DRAM, la["FF1_W1_LO"], self.FF_MID_DRAM, silu_enable=True, gpr_M_reg=L_PAD_REG)
            self._enc_matmul(L_pad, D, FF_HALF, self.LN_OUT_DRAM, la["FF1_W1_HI"], self.FF_MID_DRAM + L_pad * FF_HALF * bpe, silu_enable=True, gpr_M_reg=L_PAD_REG)
            total_flops += 2 * L_pad * D * FF
            # Down-proj split: two (L_pad, FF/2) @ (FF/2, D) + accumulate
            self._enc_matmul(L_pad, FF_HALF, D, self.FF_MID_DRAM, la["FF1_W2_LO"], self.FF_OUT_DRAM, gpr_M_reg=L_PAD_REG)
            self._enc_matmul(L_pad, FF_HALF, D, self.FF_MID_DRAM + L_pad * FF_HALF * bpe, la["FF1_W2_HI"], self.LN_OUT_DRAM, gpr_M_reg=L_PAD_REG)
            self.accelerator_memory_to_sram(self.FF_OUT_DRAM, URAM_A_BASE, L_pad * D)
            self.accelerator_memory_to_sram(self.LN_OUT_DRAM, URAM_B_BASE, L_pad * D)
            self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * D)
            self.sram_to_accelerator_memory(URAM_A_BASE, self.FF_OUT_DRAM, L_pad * D)
            total_flops += 2 * L_pad * FF * D
            half_step_residual_core_dram(self, M=L_pad, N=D,
                RESIDUAL_DRAM_ADDR=self.INPUT_DRAM, FF_DRAM_ADDR=self.FF_OUT_DRAM,
                OUTPUT_DRAM_ADDR=self.INPUT_DRAM)
            total_flops += 2 * L_pad * D

            # ===== Self-attention =====
            self.layer_norm_core_dram(epsilon=LN_EPS, M=L_pad, N=D, A_DRAM_ADDR=self.INPUT_DRAM, OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM, GAMMA_DRAM_ADDR=la["LN_ATTN_WEIGHT"], BETA_DRAM_ADDR=la["LN_ATTN_BIAS"])
            self._enc_matmul(L_pad, D, D, self.LN_OUT_DRAM, la["ATTN_Q_W"], self.Q_DRAM, gpr_M_reg=L_PAD_REG)
            self._enc_matmul(L_pad, D, D, self.LN_OUT_DRAM, la["ATTN_K_W"], self.K_DRAM, gpr_M_reg=L_PAD_REG)
            self._enc_matmul(L_pad, D, D, self.LN_OUT_DRAM, la["ATTN_V_W"], self.V_DRAM, gpr_M_reg=L_PAD_REG)
            total_flops += 3 * 2 * L_pad * D * D
            self._enc_matmul(P_pad, D, D, self.POS_EMB_DRAM, la["ATTN_POS_W"], self.POS_PROJ_DRAM, gpr_M_reg=P_PAD_REG)
            total_flops += 2 * P_pad * D * D

            for h in range(H_heads):
                h_off = h * dk * bpe
                # Q_h + bias_u (TILED)
                self.accelerator_memory_to_sram(self.Q_DRAM + h_off, URAM_A_BASE, L_pad * dk,
                    stride_bytes_per_chunk=dk * bpe, stride_jump_bytes=D * bpe)
                self.accelerator_memory_to_sram(la["ATTN_BIAS_U_TILED"][h], URAM_B_BASE, L_pad * dk)
                self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * dk)
                self.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_A_DRAM, L_pad * dk)
                # K_h
                self.accelerator_memory_to_sram(self.K_DRAM + h_off, URAM_A_BASE, L_pad * dk,
                    stride_bytes_per_chunk=dk * bpe, stride_jump_bytes=D * bpe)
                self.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_B_DRAM, L_pad * dk)
                # Content scores
                self.matmat_mul_core(M=L_pad, K=dk, N=L_pad,
                    A_DRAM_ADDR=self.CONV_A_DRAM, B_DRAM_ADDR=self.CONV_B_DRAM,
                    OUTPUT_DRAM_ADDR=self.SCORE_DRAM, gpr_M_reg=L_PAD_REG)
                total_flops += 2 * L_pad * dk * L_pad
                # Positional: Q_h + bias_v (TILED)
                self.accelerator_memory_to_sram(self.Q_DRAM + h_off, URAM_A_BASE, L_pad * dk, stride_bytes_per_chunk=dk * bpe, stride_jump_bytes=D * bpe)
                self.accelerator_memory_to_sram(la["ATTN_BIAS_V_TILED"][h], URAM_B_BASE, L_pad * dk)
                self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * dk)
                self.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_A_DRAM, L_pad * dk)
                # P_h
                self.accelerator_memory_to_sram(self.POS_PROJ_DRAM + h_off, URAM_A_BASE, P_pad * dk, stride_bytes_per_chunk=dk * bpe, stride_jump_bytes=D * bpe)
                self.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_B_DRAM, P_pad * dk)
                self.matmat_mul_core(M=L_pad, K=dk, N=P_pad, A_DRAM_ADDR=self.CONV_A_DRAM, B_DRAM_ADDR=self.CONV_B_DRAM, OUTPUT_DRAM_ADDR=self.CONV_OUT_DRAM, gpr_M_reg=L_PAD_REG)
                total_flops += 2 * L_pad * dk * P_pad
                rel_shift_core_dram(self, L=L_pad, INPUT_DRAM_ADDR=self.CONV_OUT_DRAM, OUTPUT_DRAM_ADDR=self.REL_SHIFT_DRAM, input_row_stride=P_pad)
                # Combine content + pos
                score_elems = L_pad * L_pad
                self.accelerator_memory_to_sram(self.SCORE_DRAM, URAM_A_BASE, score_elems)
                self.accelerator_memory_to_sram(self.REL_SHIFT_DRAM, URAM_B_BASE, score_elems)
                self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, score_elems)
                # Scale (data already in URAM_A from eltwise_add above)
                inv_sqrt_dk = 1.0 / math.sqrt(dk)
                self.broadcast_mul(scalar=inv_sqrt_dk, sram_start_addr=URAM_A_BASE, sram_wb_addr=URAM_A_BASE, element_size=score_elems)
                self.sram_to_accelerator_memory(URAM_A_BASE, self.SCORE_DRAM, score_elems)
                # Softmax + mask
                self.matmat_mul_core(M=L_pad, K=L_pad, N=L_pad, A_DRAM_ADDR=self.SCORE_DRAM, B_DRAM_ADDR=self.IDENTITY_LPAD_DRAM, OUTPUT_DRAM_ADDR=self.SCORE_DRAM, softmax_enable=True, softmax_epsilon=SOFTMAX_EPS, C_DRAM_ADDR=self.ATTN_MASK_DRAM, bias_mode="full_matrix", gpr_M_reg=L_PAD_REG)
                total_flops += 2 * L_pad * L_pad * L_pad  # softmax identity matmul
                # V_h -> transpose -> attn @ V_h
                self.accelerator_memory_to_sram(self.V_DRAM + h_off, URAM_A_BASE, L_pad * dk, stride_bytes_per_chunk=dk * bpe, stride_jump_bytes=D * bpe)
                self.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_B_DRAM, L_pad * dk)
                chunked_transpose_core_dram(self, M=L_pad, N=dk, input_dram_addr=self.CONV_B_DRAM, output_dram_addr=self.ATTN_VT_DRAM, identity_dram_addr=self.w["IDENTITY_64"], temp_dram_addr=self.PERMUTE_TEMP_DRAM)
                total_flops += (dk // UE_VECTOR_SIZE) * dk * 2 * UE_VECTOR_SIZE * pad_to_multiple(L_pad, UE_VECTOR_SIZE)  # V transpose dot-products
                self.matmat_mul_core(M=L_pad, K=L_pad, N=dk, A_DRAM_ADDR=self.SCORE_DRAM, B_DRAM_ADDR=self.ATTN_VT_DRAM, OUTPUT_DRAM_ADDR=self.CONV_A_DRAM, gpr_M_reg=L_PAD_REG)
                total_flops += 2 * L_pad * L_pad * dk
                # Write head output (strided)
                self.accelerator_memory_to_sram(self.CONV_A_DRAM, URAM_A_BASE, L_pad * dk)
                self.sram_to_accelerator_memory(URAM_A_BASE, self.ATTN_OUT_DRAM + h_off, L_pad * dk, stride_bytes_per_chunk=dk * bpe, stride_jump_bytes=D * bpe)
            # Output projection + residual
            self._enc_matmul(L_pad, D, D, self.ATTN_OUT_DRAM, la["ATTN_OUT_W"], self.FF_OUT_DRAM, gpr_M_reg=L_PAD_REG)
            total_flops += 2 * L_pad * D * D
            self.accelerator_memory_to_sram(self.INPUT_DRAM, URAM_A_BASE, L_pad * D)
            self.accelerator_memory_to_sram(self.FF_OUT_DRAM, URAM_B_BASE, L_pad * D)
            self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * D)
            self.sram_to_accelerator_memory(URAM_A_BASE, self.INPUT_DRAM, L_pad * D)
            total_flops += L_pad * D

            # ===== Conv module =====
            self.layer_norm_core_dram(epsilon=LN_EPS, M=L_pad, N=D, A_DRAM_ADDR=self.INPUT_DRAM, OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM, GAMMA_DRAM_ADDR=la["LN_CONV_WEIGHT"], BETA_DRAM_ADDR=la["LN_CONV_BIAS"])
            self._enc_matmul(L_pad, D, D, self.LN_OUT_DRAM, la["CONV_PW1A_W"], self.CONV_A_DRAM, gpr_M_reg=L_PAD_REG)
            self._enc_matmul(L_pad, D, D, self.LN_OUT_DRAM, la["CONV_PW1B_W"], self.CONV_B_DRAM, sigmoid_enable=True, gpr_M_reg=L_PAD_REG)
            total_flops += 2 * 2 * L_pad * D * D
            # GLU: a * sigmoid(b) — sigmoid fused into PW1b above
            self.accelerator_memory_to_sram(self.CONV_A_DRAM, URAM_A_BASE, L_pad * D)
            self.accelerator_memory_to_sram(self.CONV_B_DRAM, URAM_B_BASE, L_pad * D)
            self.eltwise_mul_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * D)
            self.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_A_DRAM, L_pad * D)
            # Transpose (L_pad, D) -> (D, L_pad) for channel-first DW conv.
            chunked_transpose_core_dram(self, M=L_pad, N=D, input_dram_addr=self.CONV_A_DRAM, output_dram_addr=self.CONV_T_DRAM, identity_dram_addr=self.w["IDENTITY_64"], temp_dram_addr=self.PERMUTE_TEMP_DRAM)
            total_flops += (D // UE_VECTOR_SIZE) * D * 2 * UE_VECTOR_SIZE * pad_to_multiple(L_pad, UE_VECTOR_SIZE)  # transpose dot-products
            # DW Conv1d via Toeplitz: per-channel matmul(1, L_pad) @ T(L_pad, L_pad)
            t_addr = toeplitz_addrs[layer_idx]
            for ch in range(D):
                self.matmat_mul_core(M=1, K=L_pad, N=L_pad, A_DRAM_ADDR=self.CONV_T_DRAM + ch * L_pad * bpe, B_DRAM_ADDR=t_addr + ch * L_pad * L_pad * bpe, OUTPUT_DRAM_ADDR=self.CONV_DW_DRAM + ch * L_pad * bpe)
            total_flops += D * 2 * 1 * L_pad * L_pad  # actual HW compute (full Toeplitz matmul, not just 9-tap)
            batch_norm_core_dram(self, C=D, L=L_pad, A_DRAM_ADDR=self.CONV_DW_DRAM, OUTPUT_DRAM_ADDR=self.CONV_DW_DRAM, SCALE_DRAM_ADDR=la["CONV_BN_SCALE"], SHIFT_DRAM_ADDR=la["CONV_BN_SHIFT"], tiled_scale_addr=bn_tiled[layer_idx][0], tiled_shift_addr=bn_tiled[layer_idx][1])
            silu_core_dram(self, M=D, N=L_pad, A_DRAM_ADDR=self.CONV_DW_DRAM, OUTPUT_DRAM_ADDR=self.CONV_OUT_DRAM, IDENTITY_DRAM_ADDR=self.IDENTITY_LPAD_DRAM, gpr_M_reg=D_REG)
            total_flops += 2 * D * L_pad * L_pad  # SiLU identity matmul
            # Transpose (D, L_pad) -> (L_pad, D) from SiLU output.
            chunked_transpose_core_dram(self, M=D, N=L_pad, input_dram_addr=self.CONV_OUT_DRAM, output_dram_addr=self.CONV_T_DRAM, identity_dram_addr=self.w["IDENTITY_64"], temp_dram_addr=self.PERMUTE_TEMP_DRAM)
            total_flops += (L_pad // UE_VECTOR_SIZE) * L_pad * 2 * UE_VECTOR_SIZE * pad_to_multiple(D, UE_VECTOR_SIZE)  # transpose dot-products
            self._enc_matmul(L_pad, D, D, self.CONV_T_DRAM, la["CONV_PW2_W"], self.CONV_OUT_DRAM, gpr_M_reg=L_PAD_REG)
            total_flops += 2 * L_pad * D * D
            self.accelerator_memory_to_sram(self.INPUT_DRAM, URAM_A_BASE, L_pad * D)
            self.accelerator_memory_to_sram(self.CONV_OUT_DRAM, URAM_B_BASE, L_pad * D)
            self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * D)
            self.sram_to_accelerator_memory(URAM_A_BASE, self.INPUT_DRAM, L_pad * D)
            total_flops += L_pad * D

            # ===== FF2 (half-step residual, K-split) =====
            self.layer_norm_core_dram(epsilon=LN_EPS, M=L_pad, N=D, A_DRAM_ADDR=self.INPUT_DRAM, OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM, GAMMA_DRAM_ADDR=la["LN_FF2_WEIGHT"], BETA_DRAM_ADDR=la["LN_FF2_BIAS"])
            # Up-proj split
            self._enc_matmul(L_pad, D, FF_HALF, self.LN_OUT_DRAM, la["FF2_W1_LO"], self.FF_MID_DRAM, silu_enable=True, gpr_M_reg=L_PAD_REG)
            self._enc_matmul(L_pad, D, FF_HALF, self.LN_OUT_DRAM, la["FF2_W1_HI"], self.FF_MID_DRAM + L_pad * FF_HALF * bpe, silu_enable=True, gpr_M_reg=L_PAD_REG)
            total_flops += 2 * L_pad * D * FF
            # Down-proj split + accumulate
            self._enc_matmul(L_pad, FF_HALF, D, self.FF_MID_DRAM, la["FF2_W2_LO"], self.FF_OUT_DRAM, gpr_M_reg=L_PAD_REG)
            self._enc_matmul(L_pad, FF_HALF, D, self.FF_MID_DRAM + L_pad * FF_HALF * bpe, la["FF2_W2_HI"], self.LN_OUT_DRAM, gpr_M_reg=L_PAD_REG)
            self.accelerator_memory_to_sram(self.FF_OUT_DRAM, URAM_A_BASE, L_pad * D)
            self.accelerator_memory_to_sram(self.LN_OUT_DRAM, URAM_B_BASE, L_pad * D)
            self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * D)
            self.sram_to_accelerator_memory(URAM_A_BASE, self.FF_OUT_DRAM, L_pad * D)
            total_flops += 2 * L_pad * FF * D
            half_step_residual_core_dram(self, M=L_pad, N=D,
                RESIDUAL_DRAM_ADDR=self.INPUT_DRAM, FF_DRAM_ADDR=self.FF_OUT_DRAM,
                OUTPUT_DRAM_ADDR=self.INPUT_DRAM)
            total_flops += 2 * L_pad * D
            # ===== Final LayerNorm =====
            self.layer_norm_core_dram(epsilon=LN_EPS, M=L_pad, N=D, A_DRAM_ADDR=self.INPUT_DRAM, OUTPUT_DRAM_ADDR=self.INPUT_DRAM, GAMMA_DRAM_ADDR=la["LN_OUT_WEIGHT"], BETA_DRAM_ADDR=la["LN_OUT_BIAS"])
            _original_print(f"\r  Compiling encoder layer {layer_idx + 1}/{self.num_layers}", end="", flush=True)

        _original_print()  # newline after \r progress

        self.release_isa_reg()  # D_REG
        self.release_isa_reg()  # P_PAD_REG
        self.release_isa_reg()  # L_PAD_REG

        # Copy final encoder output
        self.accelerator_memory_to_sram(self.INPUT_DRAM, URAM_A_BASE, L_pad * D)
        self.sram_to_accelerator_memory(URAM_A_BASE, self.ENC_OUT_DRAM, L_pad * D)

        self.stop_capture()
        self.generate_instruction_halt()
        program_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(program_addr)
        program_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(program_bytes)
        self.enc_flops = total_flops
        return program_addr, program_bytes
    # ---- sharded encoder --------------------------------------------------------------------
    def _encoder_flops(self, L_pad):
        """compile_encoder's counted FLOPs (its total_flops), term for term. Sharding splits the
        work between engines without changing it, so the count is the same at every N."""
        D, FF, H, dk, VS = self.d_model, self.ff_dim, self.num_heads, self.head_dim, UE_VECTOR_SIZE
        L = L_pad
        P_pad = pad_to_multiple(2 * L - 1, self.block_size)
        La = pad_to_multiple(L, VS)
        ff = 2 * L * D * FF + 2 * L * FF * D + 2 * L * D
        per = 2 * ff
        per += 3 * 2 * L * D * D + 2 * P_pad * D * D
        per += H * (2 * L * dk * L + 2 * L * dk * P_pad + 2 * L * L * L
                    + (dk // VS) * dk * 2 * VS * La + 2 * L * L * dk)
        per += 2 * L * D * D + L * D
        per += (2 * 2 * L * D * D + (D // VS) * D * 2 * VS * La + D * 2 * L * L + 2 * D * L * L
                + (L // VS) * L * 2 * VS * pad_to_multiple(D, VS) + 2 * L * D * D + L * D)
        return per * self.num_layers

    def _enc_ff_rows(self, ue, la, pfx, r0, n, L_pad):
        """Half-step FF module (pfx FF1 / FF2) on rows [r0, r0+n): compile_encoder's sequence."""
        D, bpe = self.d_model, self.bytes_per_element
        FF_HALF = self.ff_dim // 2
        off = r0 * D * bpe
        ue.layer_norm_core_dram(epsilon=LN_EPS, M=n, N=D, A_DRAM_ADDR=self.INPUT_DRAM + off, OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM + off,
                                GAMMA_DRAM_ADDR=la[f"LN_{pfx}_WEIGHT"], BETA_DRAM_ADDR=la[f"LN_{pfx}_BIAS"])
        mid_lo = self.FF_MID_DRAM + r0 * FF_HALF * bpe                  # FF_MID = [L_pad, FF/2] LO | HI
        mid_hi = self.FF_MID_DRAM + (L_pad + r0) * FF_HALF * bpe
        ue.matmat_mul_core(M=n, K=D, N=FF_HALF, A_DRAM_ADDR=self.LN_OUT_DRAM + off,
                           B_DRAM_ADDR=la[f"{pfx}_W1_LO"], OUTPUT_DRAM_ADDR=mid_lo, silu_enable=True)
        ue.matmat_mul_core(M=n, K=D, N=FF_HALF, A_DRAM_ADDR=self.LN_OUT_DRAM + off,
                           B_DRAM_ADDR=la[f"{pfx}_W1_HI"], OUTPUT_DRAM_ADDR=mid_hi, silu_enable=True)
        ue.matmat_mul_core(M=n, K=FF_HALF, N=D, A_DRAM_ADDR=mid_lo,
                           B_DRAM_ADDR=la[f"{pfx}_W2_LO"], OUTPUT_DRAM_ADDR=self.FF_OUT_DRAM + off)
        ue.matmat_mul_core(M=n, K=FF_HALF, N=D, A_DRAM_ADDR=mid_hi,
                           B_DRAM_ADDR=la[f"{pfx}_W2_HI"], OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM + off)
        self._sram_add(ue, self.FF_OUT_DRAM + off, self.LN_OUT_DRAM + off, self.FF_OUT_DRAM + off, n * D)
        half_step_residual_core_dram(ue, M=n, N=D, RESIDUAL_DRAM_ADDR=self.INPUT_DRAM + off,
                                     FF_DRAM_ADDR=self.FF_OUT_DRAM + off, OUTPUT_DRAM_ADDR=self.INPUT_DRAM + off)

    def _enc_rows_ff1_qkv(self, ue, la, row, prow):
        """Row stretch 1: FF1, LN_attn, Q/K/V on this engine's L_pad rows; the positional projection
        on its P_pad rows (POS_EMB rows are independent of the sequence rows)."""
        D, bpe = self.d_model, self.bytes_per_element
        L_pad = self._enc_L_pad
        r0, n = row
        if n:
            off = r0 * D * bpe
            self._enc_ff_rows(ue, la, "FF1", r0, n, L_pad)
            ue.layer_norm_core_dram(epsilon=LN_EPS, M=n, N=D, A_DRAM_ADDR=self.INPUT_DRAM + off, OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM + off,
                                    GAMMA_DRAM_ADDR=la["LN_ATTN_WEIGHT"], BETA_DRAM_ADDR=la["LN_ATTN_BIAS"])
            for key, out in (("ATTN_Q_W", self.Q_DRAM), ("ATTN_K_W", self.K_DRAM), ("ATTN_V_W", self.V_DRAM)):
                ue.matmat_mul_core(M=n, K=D, N=D, A_DRAM_ADDR=self.LN_OUT_DRAM + off,
                                   B_DRAM_ADDR=la[key], OUTPUT_DRAM_ADDR=out + off)
        p0, pn = prow
        if pn:
            ue.matmat_mul_core(M=pn, K=D, N=D, A_DRAM_ADDR=self.POS_EMB_DRAM + p0 * D * bpe,
                               B_DRAM_ADDR=la["ATTN_POS_W"], OUTPUT_DRAM_ADDR=self.POS_PROJ_DRAM + p0 * D * bpe)

    def _enc_attn_head(self, ue, la, h, L_pad, P_pad, l_reg, scr):
        """One head of relative-position attention: compile_encoder's per-head sequence on engine
        `ue`, with that engine's scratch. Reads the FULL Q/K/V/P columns of head h (no row offset:
        the head owns every row) and writes only head h's columns of ATTN_OUT."""
        D, dk, bpe = self.d_model, self.head_dim, self.bytes_per_element
        A, B = scr["att_a"], scr["att_b"]
        SCORE, POS, REL, VT, PT = scr["att_score"], scr["att_pos"], scr["att_rel"], scr["att_vt"], scr["ptemp"]
        h_off = h * dk * bpe
        col = dict(stride_bytes_per_chunk=dk * bpe, stride_jump_bytes=D * bpe)
        # Q_h + bias_u
        ue.accelerator_memory_to_sram(self.Q_DRAM + h_off, URAM_A_BASE, L_pad * dk, **col)
        ue.accelerator_memory_to_sram(la["ATTN_BIAS_U_TILED"][h], URAM_B_BASE, L_pad * dk)
        ue.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * dk)
        ue.sram_to_accelerator_memory(URAM_A_BASE, A, L_pad * dk)
        # K_h, content scores
        ue.accelerator_memory_to_sram(self.K_DRAM + h_off, URAM_A_BASE, L_pad * dk, **col)
        ue.sram_to_accelerator_memory(URAM_A_BASE, B, L_pad * dk)
        ue.matmat_mul_core(M=L_pad, K=dk, N=L_pad, A_DRAM_ADDR=A, B_DRAM_ADDR=B,
                           OUTPUT_DRAM_ADDR=SCORE, gpr_M_reg=l_reg)
        # Q_h + bias_v, P_h, positional scores, rel_shift
        ue.accelerator_memory_to_sram(self.Q_DRAM + h_off, URAM_A_BASE, L_pad * dk, **col)
        ue.accelerator_memory_to_sram(la["ATTN_BIAS_V_TILED"][h], URAM_B_BASE, L_pad * dk)
        ue.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, L_pad * dk)
        ue.sram_to_accelerator_memory(URAM_A_BASE, A, L_pad * dk)
        ue.accelerator_memory_to_sram(self.POS_PROJ_DRAM + h_off, URAM_A_BASE, P_pad * dk, **col)
        ue.sram_to_accelerator_memory(URAM_A_BASE, B, P_pad * dk)
        ue.matmat_mul_core(M=L_pad, K=dk, N=P_pad, A_DRAM_ADDR=A, B_DRAM_ADDR=B,
                           OUTPUT_DRAM_ADDR=POS, gpr_M_reg=l_reg)
        rel_shift_core_dram(ue, L=L_pad, INPUT_DRAM_ADDR=POS, OUTPUT_DRAM_ADDR=REL, input_row_stride=P_pad)
        # content + pos, scale, masked softmax
        score_elems = L_pad * L_pad
        ue.accelerator_memory_to_sram(SCORE, URAM_A_BASE, score_elems)
        ue.accelerator_memory_to_sram(REL, URAM_B_BASE, score_elems)
        ue.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, score_elems)
        ue.broadcast_mul(scalar=1.0 / math.sqrt(dk), sram_start_addr=URAM_A_BASE, sram_wb_addr=URAM_A_BASE,
                         element_size=score_elems)
        ue.sram_to_accelerator_memory(URAM_A_BASE, SCORE, score_elems)
        ue.matmat_mul_core(M=L_pad, K=L_pad, N=L_pad, A_DRAM_ADDR=SCORE, B_DRAM_ADDR=self.IDENTITY_LPAD_DRAM,
                           OUTPUT_DRAM_ADDR=SCORE, softmax_enable=True, softmax_epsilon=SOFTMAX_EPS, C_DRAM_ADDR=self.ATTN_MASK_DRAM,
                           bias_mode="full_matrix", gpr_M_reg=l_reg)
        # V_h -> transpose -> attn @ V_h -> head h's columns of ATTN_OUT (256 B chunks, line aligned)
        ue.accelerator_memory_to_sram(self.V_DRAM + h_off, URAM_A_BASE, L_pad * dk, **col)
        ue.sram_to_accelerator_memory(URAM_A_BASE, B, L_pad * dk)
        chunked_transpose_core_dram(ue, M=L_pad, N=dk, input_dram_addr=B, output_dram_addr=VT,
                                    identity_dram_addr=self.w["IDENTITY_64"], temp_dram_addr=PT)
        ue.matmat_mul_core(M=L_pad, K=L_pad, N=dk, A_DRAM_ADDR=SCORE, B_DRAM_ADDR=VT,
                           OUTPUT_DRAM_ADDR=A, gpr_M_reg=l_reg)
        ue.accelerator_memory_to_sram(A, URAM_A_BASE, L_pad * dk)
        ue.sram_to_accelerator_memory(URAM_A_BASE, self.ATTN_OUT_DRAM + h_off, L_pad * dk, **col)

    def _enc_rows_attn_out_glu(self, ue, la, row):
        """Row stretch 2: out-proj + residual, LN_conv, PW1a / PW1b(sigmoid), GLU."""
        D, bpe = self.d_model, self.bytes_per_element
        r0, n = row
        if not n:
            return
        off = r0 * D * bpe
        ue.matmat_mul_core(M=n, K=D, N=D, A_DRAM_ADDR=self.ATTN_OUT_DRAM + off,
                           B_DRAM_ADDR=la["ATTN_OUT_W"], OUTPUT_DRAM_ADDR=self.FF_OUT_DRAM + off)
        self._sram_add(ue, self.INPUT_DRAM + off, self.FF_OUT_DRAM + off, self.INPUT_DRAM + off, n * D)
        ue.layer_norm_core_dram(epsilon=LN_EPS, M=n, N=D, A_DRAM_ADDR=self.INPUT_DRAM + off, OUTPUT_DRAM_ADDR=self.LN_OUT_DRAM + off,
                                GAMMA_DRAM_ADDR=la["LN_CONV_WEIGHT"], BETA_DRAM_ADDR=la["LN_CONV_BIAS"])
        ue.matmat_mul_core(M=n, K=D, N=D, A_DRAM_ADDR=self.LN_OUT_DRAM + off,
                           B_DRAM_ADDR=la["CONV_PW1A_W"], OUTPUT_DRAM_ADDR=self.CONV_A_DRAM + off)
        ue.matmat_mul_core(M=n, K=D, N=D, A_DRAM_ADDR=self.LN_OUT_DRAM + off,
                           B_DRAM_ADDR=la["CONV_PW1B_W"], OUTPUT_DRAM_ADDR=self.CONV_B_DRAM + off,
                           sigmoid_enable=True)
        ue.accelerator_memory_to_sram(self.CONV_A_DRAM + off, URAM_A_BASE, n * D)
        ue.accelerator_memory_to_sram(self.CONV_B_DRAM + off, URAM_B_BASE, n * D)
        ue.eltwise_mul_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, n * D)
        ue.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_A_DRAM + off, n * D)

    def _enc_channels_conv(self, ue, la, chan, t_addr, bn, e):
        """Channel stretch: channels [c0, c0+nc) of the conv module's channel-first middle.
        GLU (L_pad, D) columns -> CONV_T rows (D, L_pad); Toeplitz DW conv, BN, SiLU on those rows;
        transpose back into this engine's staging and scatter into CONV_B's columns [c0, c0+nc)
        (nc*2 B chunks starting on a 128 B line). Channel blocks are 64-aligned."""
        D, bpe = self.d_model, self.bytes_per_element
        L_pad = self._enc_L_pad
        c0, nc = chan
        if not nc:
            return
        ptemp, bt = self._pe("ptemp", e), self._pe("bt", e)
        self._transpose_col_range(ue, L_pad, D, c0, c0 + nc, self.CONV_A_DRAM, self.CONV_T_DRAM, ptemp)
        for ch in range(c0, c0 + nc):
            ue.matmat_mul_core(M=1, K=L_pad, N=L_pad, A_DRAM_ADDR=self.CONV_T_DRAM + ch * L_pad * bpe,
                               B_DRAM_ADDR=t_addr + ch * L_pad * L_pad * bpe,
                               OUTPUT_DRAM_ADDR=self.CONV_DW_DRAM + ch * L_pad * bpe)
        coff = c0 * L_pad * bpe
        batch_norm_core_dram(ue, C=nc, L=L_pad, A_DRAM_ADDR=self.CONV_DW_DRAM + coff,
                             OUTPUT_DRAM_ADDR=self.CONV_DW_DRAM + coff,
                             SCALE_DRAM_ADDR=la["CONV_BN_SCALE"] + c0 * bpe,
                             SHIFT_DRAM_ADDR=la["CONV_BN_SHIFT"] + c0 * bpe,
                             tiled_scale_addr=bn[0] + coff, tiled_shift_addr=bn[1] + coff)
        silu_core_dram(ue, M=nc, N=L_pad, A_DRAM_ADDR=self.CONV_DW_DRAM + coff,
                       OUTPUT_DRAM_ADDR=self.CONV_OUT_DRAM + coff, IDENTITY_DRAM_ADDR=self.IDENTITY_LPAD_DRAM)
        chunked_transpose_core_dram(ue, M=nc, N=L_pad, input_dram_addr=self.CONV_OUT_DRAM + coff,
                                    output_dram_addr=bt, identity_dram_addr=self.w["IDENTITY_64"],
                                    temp_dram_addr=ptemp)
        rows_per = max(1, user_dma_core.URAM_NEAR_FULL_ELEMENTS // nc)
        for r0, take in ue.chunk_ranges(L_pad, rows_per):
            ue.accelerator_memory_to_sram(bt + r0 * nc * bpe, URAM_A_BASE, take * nc)
            ue.sram_to_accelerator_memory(URAM_A_BASE, self.CONV_B_DRAM + r0 * D * bpe + c0 * bpe, take * nc,
                                          stride_bytes_per_chunk=nc * bpe, stride_jump_bytes=D * bpe)

    def _enc_rows_pw2_ff2(self, ue, la, row):
        """Row stretch 3: PW2 + residual, FF2, the layer's final LayerNorm."""
        D, bpe = self.d_model, self.bytes_per_element
        r0, n = row
        if not n:
            return
        off = r0 * D * bpe
        ue.matmat_mul_core(M=n, K=D, N=D, A_DRAM_ADDR=self.CONV_B_DRAM + off,
                           B_DRAM_ADDR=la["CONV_PW2_W"], OUTPUT_DRAM_ADDR=self.CONV_OUT_DRAM + off)
        self._sram_add(ue, self.INPUT_DRAM + off, self.CONV_OUT_DRAM + off, self.INPUT_DRAM + off, n * D)
        self._enc_ff_rows(ue, la, "FF2", r0, n, self._enc_L_pad)
        ue.layer_norm_core_dram(epsilon=LN_EPS, M=n, N=D, A_DRAM_ADDR=self.INPUT_DRAM + off, OUTPUT_DRAM_ADDR=self.INPUT_DRAM + off,
                                GAMMA_DRAM_ADDR=la["LN_OUT_WEIGHT"], BETA_DRAM_ADDR=la["LN_OUT_BIAS"])

    def _compile_encoder_sharded(self, L_pad, toeplitz_addrs, bn_tiled):
        """compile_encoder over N engines: 4 rounds per layer (rows | heads | rows | channels), the
        last row stretch of layer i merged with the first of layer i+1. See the module docstring."""
        D, bpe = self.d_model, self.bytes_per_element
        P_pad = pad_to_multiple(2 * L_pad - 1, self.block_size)
        ne = self.num_engines
        rows = _engine_split(L_pad, ne)                       # unaligned: L_pad is 1-3 blocks of 64
        prows = _engine_split(P_pad, ne)
        heads = _engine_split(self.num_heads, ne)
        chans = _engine_split(D, ne, align=self.block_size)   # 16 blocks of 64 channels
        S = self.sched
        self._enc_L_pad = L_pad
        l_regs = {}
        att_names = ("att_a", "att_b", "att_score", "att_pos", "att_rel", "att_vt", "ptemp")

        def emit():
            # L_pad in one register per engine: the head matmuls keep compile_encoder's runtime-M path.
            for e, ue in enumerate(S.engines):
                l_regs[e] = ue.alloc_isa_reg()
                ue.generate_instruction_add_set(l_regs[e], L_pad)
            la0 = self.layer_addrs[0]
            self._round(lambda ue, e: self._enc_rows_ff1_qkv(ue, la0, rows[e], prows[e]))
            for li in range(self.num_layers):
                la = self.layer_addrs[li]
                nxt = self.layer_addrs[li + 1] if li + 1 < self.num_layers else None

                def heads_body(ue, e, la=la):
                    h0, nh = heads[e]
                    scr = {k: self._pe(k, e) for k in att_names}
                    for h in range(h0, h0 + nh):
                        self._enc_attn_head(ue, la, h, L_pad, P_pad, l_regs[e], scr)

                def conv_body(ue, e, la=la, li=li):
                    self._enc_channels_conv(ue, la, chans[e], toeplitz_addrs[li], bn_tiled[li], e)

                def tail_body(ue, e, la=la, nxt=nxt):
                    self._enc_rows_pw2_ff2(ue, la, rows[e])
                    if nxt is not None:
                        self._enc_rows_ff1_qkv(ue, nxt, rows[e], prows[e])
                    elif rows[e][1]:
                        off, n_el = rows[e][0] * D * bpe, rows[e][1] * D
                        ue.accelerator_memory_to_sram(self.INPUT_DRAM + off, URAM_A_BASE, n_el)
                        ue.sram_to_accelerator_memory(URAM_A_BASE, self.ENC_OUT_DRAM + off, n_el)

                self._round(heads_body)
                self._round(lambda ue, e, la=la: self._enc_rows_attn_out_glu(ue, la, rows[e]))
                self._round(conv_body)
                self._round(tail_body)
                _original_print(f"\r  Compiling encoder layer {li + 1}/{self.num_layers} ({ne} engines)",
                                end="", flush=True)
            _original_print()
            self.release_isa_reg()     # the primary's L_pad register (workers reset per program)

        prog = self._compile_sharded("encoder", emit)
        self.enc_flops = self._encoder_flops(L_pad)
        _original_print("  Encoder worker programs: " + ", ".join(
            f"{size / 2**20:.1f} MB" for _, size in self.worker_progs[prog]))
        return prog, self.get_program_dram_addr() - prog

    def compile_decoder(self):
        """Compile decoder programs with on-device DMA (no host round-trips per step).

        Returns (pred_prog, tok_prog, dur_prog, state_restore_prog, total_flops).

        pred_prog: LSTM state save + embedding lookup (register-addressed) + predictor LSTM
        tok_prog: enc_out[t] copy (register-addressed) + pred_out copy + joint projections + token argmax
        dur_prog: duration matmul + argmax
        state_restore_prog: copy saved LSTM state back (for blank rollback)
        """
        H = self.pred_hidden
        D = self.d_model
        bpe = self.bytes_per_element
        N_tok_pad = pad_to_multiple(self.vocab_size, self.block_size)
        N_dur_pad = pad_to_multiple(len(self.tdt_durations), self.block_size)
        total_flops = 0
        # --- Predictor program: state save + embedding + LSTM ---
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        # 1. Save LSTM state to on-device temp buffers
        for src, dst in [(self.PRED_H0_DRAM, self.SAVED_H0_DRAM),
                         (self.PRED_C0_DRAM, self.SAVED_C0_DRAM),
                         (self.PRED_H1_DRAM, self.SAVED_H1_DRAM),
                         (self.PRED_C1_DRAM, self.SAVED_C1_DRAM)]:
            self.accelerator_memory_to_sram(src, URAM_A_BASE, H)
            self.sram_to_accelerator_memory(URAM_A_BASE, dst, H)
        # 2. Embedding lookup: TMP_REG = TOKEN_REG + EMBED_base, DMA from TMP_REG
        self.generate_instruction_add_imm(self.TOKEN_REG, ue_35bit_addr_shifter(self.w["EMBED"]), self.TMP_REG)
        self.accelerator_memory_to_sram(self.w["EMBED"], URAM_A_BASE, H, general_reg_src=self.TMP_REG)
        self.sram_to_accelerator_memory(URAM_A_BASE, self.PRED_EMB_DRAM, H)
        # 3. Predictor LSTM (2 layers)
        for i in range(2):
            h_addr = self.PRED_H0_DRAM if i == 0 else self.PRED_H1_DRAM
            c_addr = self.PRED_C0_DRAM if i == 0 else self.PRED_C1_DRAM
            x_addr = self.PRED_EMB_DRAM if i == 0 else self.PRED_H0_DRAM
            self.matmat_mul_core(M=1, K=H, N=4*H, A_DRAM_ADDR=x_addr, B_DRAM_ADDR=self.w[f"LSTM_WIH{i}"], OUTPUT_DRAM_ADDR=self.PRED_GATES_DRAM, C_DRAM_ADDR=self.w[f"LSTM_BIH{i}"])
            total_flops += 2 * H * 4 * H
            self.matmat_mul_core(M=1, K=H, N=4*H, A_DRAM_ADDR=h_addr, B_DRAM_ADDR=self.w[f"LSTM_WHH{i}"], OUTPUT_DRAM_ADDR=self.PRED_GATES2_DRAM, C_DRAM_ADDR=self.w[f"LSTM_BHH{i}"])
            total_flops += 2 * H * 4 * H
            self.accelerator_memory_to_sram(self.PRED_GATES_DRAM, URAM_A_BASE, 4*H)
            self.accelerator_memory_to_sram(self.PRED_GATES2_DRAM, URAM_B_BASE, 4*H)
            self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, 4*H)
            self.sram_to_accelerator_memory(URAM_A_BASE, self.PRED_GATES_DRAM, 4*H)
            self.matmat_mul_core(M=1, K=H, N=H, A_DRAM_ADDR=self.PRED_GATES_DRAM, B_DRAM_ADDR=self.w["IDENTITY_640"], OUTPUT_DRAM_ADDR=self.PRED_GATES_DRAM, sigmoid_enable=True)
            self.matmat_mul_core(M=1, K=H, N=H, A_DRAM_ADDR=self.PRED_GATES_DRAM + H * bpe, B_DRAM_ADDR=self.w["IDENTITY_640"], OUTPUT_DRAM_ADDR=self.PRED_GATES_DRAM + H * bpe, sigmoid_enable=True)
            tanh_core_dram(self, M=1, N=H, A_DRAM_ADDR=self.PRED_GATES_DRAM + 2 * H * bpe, OUTPUT_DRAM_ADDR=self.PRED_GATES_DRAM + 2 * H * bpe, IDENTITY_DRAM_ADDR=self.w["IDENTITY_640"])
            self.matmat_mul_core(M=1, K=H, N=H, A_DRAM_ADDR=self.PRED_GATES_DRAM + 3 * H * bpe, B_DRAM_ADDR=self.w["IDENTITY_640"], OUTPUT_DRAM_ADDR=self.PRED_GATES_DRAM + 3 * H * bpe, sigmoid_enable=True)
            self.accelerator_memory_to_sram(self.PRED_GATES_DRAM + H * bpe, URAM_A_BASE, H)
            self.accelerator_memory_to_sram(c_addr, URAM_B_BASE, H)
            self.eltwise_mul_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, H)
            self.sram_to_accelerator_memory(URAM_A_BASE, c_addr, H)
            self.accelerator_memory_to_sram(self.PRED_GATES_DRAM, URAM_A_BASE, H)
            self.accelerator_memory_to_sram(self.PRED_GATES_DRAM + 2 * H * bpe, URAM_B_BASE, H)
            self.eltwise_mul_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, H)
            self.accelerator_memory_to_sram(c_addr, URAM_B_BASE, H)
            self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, H)
            self.sram_to_accelerator_memory(URAM_A_BASE, c_addr, H)
            tanh_core_dram(self, M=1, N=H, A_DRAM_ADDR=c_addr, OUTPUT_DRAM_ADDR=self.PRED_OUT_DRAM, IDENTITY_DRAM_ADDR=self.w["IDENTITY_640"])
            self.accelerator_memory_to_sram(self.PRED_GATES_DRAM + 3 * H * bpe, URAM_A_BASE, H)
            self.accelerator_memory_to_sram(self.PRED_OUT_DRAM, URAM_B_BASE, H)
            self.eltwise_mul_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, H)
            self.sram_to_accelerator_memory(URAM_A_BASE, h_addr, H)
        self.accelerator_memory_to_sram(self.PRED_H1_DRAM, URAM_A_BASE, H)
        self.sram_to_accelerator_memory(URAM_A_BASE, self.PRED_OUT_DRAM, H)
        self.stop_capture()
        self.generate_instruction_halt()
        pred_prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(pred_prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        # --- Joint token program: enc_out copy + pred_out copy + projections + token argmax ---
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        # enc_out[t] copy: TMP_REG = ENC_T_REG + ENC_OUT_DRAM, DMA from TMP_REG
        self.generate_instruction_add_imm(self.ENC_T_REG, ue_35bit_addr_shifter(self.ENC_OUT_DRAM), self.TMP_REG)
        self.accelerator_memory_to_sram(self.ENC_OUT_DRAM, URAM_A_BASE, D, general_reg_src=self.TMP_REG)
        self.sram_to_accelerator_memory(URAM_A_BASE, self.JOINT_ENC_DRAM, D)
        # pred_out copy (static addresses)
        self.accelerator_memory_to_sram(self.PRED_OUT_DRAM, URAM_A_BASE, H)
        self.sram_to_accelerator_memory(URAM_A_BASE, self.JOINT_PRED_DRAM, H)
        # Joint projections + ReLU
        self.matmat_mul_core(M=1, K=D, N=H, A_DRAM_ADDR=self.JOINT_ENC_DRAM, B_DRAM_ADDR=self.w["JOINT_ENC_W"], OUTPUT_DRAM_ADDR=self.JOINT_ENC_DRAM, C_DRAM_ADDR=self.w["JOINT_ENC_B"])
        total_flops += 2 * D * H
        self.matmat_mul_core(M=1, K=H, N=H, A_DRAM_ADDR=self.JOINT_PRED_DRAM, B_DRAM_ADDR=self.w["JOINT_PRED_W"], OUTPUT_DRAM_ADDR=self.JOINT_PRED_DRAM, C_DRAM_ADDR=self.w["JOINT_PRED_B"])
        total_flops += 2 * H * H
        self.accelerator_memory_to_sram(self.JOINT_ENC_DRAM, URAM_A_BASE, H)
        self.accelerator_memory_to_sram(self.JOINT_PRED_DRAM, URAM_B_BASE, H)
        self.eltwise_add_core(URAM_A_BASE, URAM_B_BASE, URAM_A_BASE, H)
        self.sram_to_accelerator_memory(URAM_A_BASE, self.JOINT_SUM_DRAM, H)
        self.matmat_mul_core(M=1, K=H, N=H, A_DRAM_ADDR=self.JOINT_SUM_DRAM, B_DRAM_ADDR=self.w["IDENTITY_640"], OUTPUT_DRAM_ADDR=self.JOINT_SUM_DRAM, clamp_enable=True)
        # Token matmul + argmax
        self.matmat_mul_core(M=1, K=H, N=N_tok_pad, A_DRAM_ADDR=self.JOINT_SUM_DRAM, B_DRAM_ADDR=self.w["JOINT_OUT_TOK_W"], OUTPUT_DRAM_ADDR=self.JOINT_TOK_DRAM, C_DRAM_ADDR=self.w["JOINT_OUT_TOK_B"])
        total_flops += 2 * H * N_tok_pad
        self.stop_capture()
        self.generate_instruction_halt()
        tok_prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(tok_prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        # --- Joint duration program ---
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        self.matmat_mul_core(M=1, K=H, N=N_dur_pad, A_DRAM_ADDR=self.JOINT_SUM_DRAM, B_DRAM_ADDR=self.w["JOINT_OUT_DUR_W"], OUTPUT_DRAM_ADDR=self.JOINT_DUR_DRAM, C_DRAM_ADDR=self.w["JOINT_OUT_DUR_B"])
        total_flops += 2 * H * N_dur_pad
        self.stop_capture()
        self.generate_instruction_halt()
        dur_prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(dur_prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        # --- State restore program (for blank rollback) ---
        self.clear_capture_buffer()
        self.start_capture()
        self.generate_instruction_flag_clear()
        for src, dst in [(self.SAVED_H0_DRAM, self.PRED_H0_DRAM),
                         (self.SAVED_C0_DRAM, self.PRED_C0_DRAM),
                         (self.SAVED_H1_DRAM, self.PRED_H1_DRAM),
                         (self.SAVED_C1_DRAM, self.PRED_C1_DRAM)]:
            self.accelerator_memory_to_sram(src, URAM_A_BASE, H)
            self.sram_to_accelerator_memory(URAM_A_BASE, dst, H)
        self.stop_capture()
        self.generate_instruction_halt()
        restore_prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(restore_prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())

        return pred_prog, tok_prog, dur_prog, restore_prog, total_flops
    def program_execute(self, program_addr, timeout=50.0, flops=None):
        """Execute compiled program. Returns (latency_us, gflops)."""
        self.start_execute_from_dram(program_addr)
        latency_us, gflops = 0, 0
        if timeout > 0:
            self.wait_queue(timeout)
            latency_us = self.report_latency_in_us()
            if flops:
                gflops = self.report_flop_rate_gflops(flops)
        return latency_us, gflops
    def get_arg_max_index(self):
        """Read hardware argmax register."""
        return self.read_reg32(UE_ARGMAX_INDEX)
    def make_rel_pos_emb(self, seq_len):
        """Generate relative positional encoding: (2*seq_len-1, D) bf16."""
        D = self.d_model
        max_len = 2 * seq_len
        pe = torch.zeros(max_len, D)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, D, 2, dtype=torch.float32) * -(math.log(10000.0) / D))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        pe_pos = pe[:seq_len]
        pe_neg = torch.flip(pe[1:seq_len], [0])
        return torch.cat([pe_neg, pe_pos], dim=0).to(torch.bfloat16)
    # -----------------------------------------------------------------------
    # Bin dump / load
    # -----------------------------------------------------------------------
    def dump_params(self, L_pad, extras=None):
        """Dump entire params DRAM to parakeet_bin/params.bin + params.json.
        extras: optional dict {name: numpy.ndarray} appended after the DRAM region;
        offsets/shapes/dtypes recorded in params.json under 'extras'."""
        bin_dir = os.path.join(self.script_dir, "parakeet_bin")
        bin_path = os.path.join(bin_dir, "params.bin")
        meta_path = os.path.join(bin_dir, "params.json")
        total = self.get_params_dram_usage()
        CHUNK = 1 * 1024 * 1024
        with open(bin_path, "wb") as f:
            offset = 0
            while offset < total:
                sz = min(CHUNK, total - offset)
                buf = bytearray(sz)
                self.dma_read(DMA_DEVICE_C2H, self._params_dram_base + offset, buf, sz)
                f.write(buf)
                offset += sz
            extras_meta = {}
            cursor = total
            for name, arr in (extras or {}).items():
                b = arr.astype(arr.dtype.newbyteorder("<")).tobytes()  # bins are little-endian
                f.write(b)
                extras_meta[name] = {"offset": cursor, "size": len(b),
                                     "shape": list(arr.shape), "dtype": str(arr.dtype)}
                cursor += len(b)
        with open(meta_path, "w") as f:
            json.dump({"L_pad": L_pad, "size": total, "extras": extras_meta}, f)
        _original_print(f"  Params dumped: {total / 1024**2:.1f} MB → {bin_path}")
    def load_params(self, L_pad):
        """Load params DRAM from bin. Returns True if loaded, False if the cache is incomplete/mismatched."""
        bin_dir = os.path.join(self.script_dir, "parakeet_bin")
        bin_path = os.path.join(bin_dir, "params.bin")
        meta_path = os.path.join(bin_dir, "params.json")
        if not os.path.exists(bin_path) or not os.path.exists(meta_path):
            return False
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("L_pad") != L_pad:
            _original_print(f"  Params bin L_pad={meta.get('L_pad')} != {L_pad}, reloading weights")
            return False
        # params.bin stores raw DRAM bytes, but not the Python-side self.w address
        # map needed to compile programs. Therefore params and programs form one
        # cache unit: an orphaned or incompatible params cache must be rebuilt.
        programs_path = os.path.join(bin_dir, "programs.bin")
        programs_meta_path = os.path.join(bin_dir, "programs.json")
        if not os.path.exists(programs_path) or not os.path.exists(programs_meta_path):
            _original_print("  Programs cache missing; rebuilding weights and programs together")
            return False
        try:
            with open(programs_meta_path) as f:
                programs_meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            _original_print("  Programs metadata is invalid; rebuilding weights and programs together")
            return False
        if programs_meta.get("L_pad") != L_pad:
            _original_print(
                f"  Programs bin L_pad={programs_meta.get('L_pad')} != {L_pad}; "
                "rebuilding weights and programs together"
            )
            return False
        if programs_meta.get("engines", 1) != self.num_engines:
            _original_print(
                f"  Programs bin was compiled for --engines {programs_meta.get('engines', 1)}, this run uses "
                f"--engines {self.num_engines}; rebuilding weights and programs together"
            )
            return False
        total = meta["size"]
        CHUNK = 1 * 1024 * 1024
        with open(bin_path, "rb") as f:
            offset = 0
            while offset < total:
                data = f.read(min(CHUNK, total - offset))
                self.dma_write(DMA_DEVICE_H2C, self._params_dram_base + offset, data, len(data))
                offset += len(data)
        self.allocate_params_dram(total)
        _original_print(f"  Loading Toeplitz Staged BF16 Weights... {total / 1024**2:.1f} MB from bin")
        return True
    def dump_programs(self, program_addrs, L_pad, flops=None):
        """Dump compiled programs to bin + json manifest in parakeet_bin/.
        program_addrs: dict of {name: (dram_addr, size_bytes)}; flops: the programs' counted FLOPs
        ({stage: count}), kept so a run that loads them still reports throughput."""
        bin_dir = os.path.join(self.script_dir, "parakeet_bin")
        bin_path = os.path.join(bin_dir, "programs.bin")
        meta_path = os.path.join(bin_dir, "programs.json")
        manifest = {"L_pad": L_pad, "engines": self.num_engines, "programs": {}, "flops": dict(flops or {})}
        all_bytes = bytearray()
        worker_bytes = bytearray()   # --engines N > 1: each sharded program's worker programs
        for name, (addr, size) in program_addrs.items():
            buf = bytearray(size)
            self.dma_read(DMA_DEVICE_C2H, addr, buf, size)
            manifest["programs"][name] = {"offset": len(all_bytes), "size": size}
            all_bytes.extend(buf)
            workers = []
            for waddr, wsize in self.worker_progs.get(addr, []):
                wbuf = bytearray(wsize)
                self.dma_read(DMA_DEVICE_C2H, waddr, wbuf, wsize)
                workers.append({"addr": waddr, "offset": len(worker_bytes), "size": wsize})
                worker_bytes.extend(wbuf)
            if workers:
                manifest["programs"][name]["workers"] = workers
        with open(bin_path, "wb") as f:
            f.write(all_bytes)
        workers_path = os.path.join(bin_dir, "programs_workers.bin")
        if worker_bytes:
            with open(workers_path, "wb") as f:
                f.write(worker_bytes)
        elif os.path.exists(workers_path):
            os.remove(workers_path)      # a single-engine image has none; drop a stale one
        with open(meta_path, "w") as f:
            json.dump(manifest, f)
        _original_print(f"  Programs dumped: {len(all_bytes)} bytes → {bin_path}"
                        + (f" (+ {len(worker_bytes)} bytes of worker programs)" if worker_bytes else ""))
    def load_programs(self, L_pad):
        """Load compiled programs from bin. Returns dict of {name: dram_addr} or None if not found."""
        bin_dir = os.path.join(self.script_dir, "parakeet_bin")
        bin_path = os.path.join(bin_dir, "programs.bin")
        meta_path = os.path.join(bin_dir, "programs.json")
        if not os.path.exists(bin_path) or not os.path.exists(meta_path):
            return None
        with open(meta_path) as f:
            manifest = json.load(f)
        if manifest.get("L_pad") != L_pad:
            _original_print(f"  Bin L_pad={manifest.get('L_pad')} != current {L_pad}, recompiling")
            return None
        if manifest.get("engines", 1) != self.num_engines:
            _original_print(f"  Bin was compiled for --engines {manifest.get('engines', 1)}, this run uses "
                            f"--engines {self.num_engines}")
            return None
        with open(bin_path, "rb") as f:
            all_bytes = f.read()
        worker_bytes = b""
        if self.num_engines > 1:
            with open(os.path.join(bin_dir, "programs_workers.bin"), "rb") as f:
                worker_bytes = f.read()
        self.program_flops = manifest.get("flops", {})
        addrs = {}
        for name, meta in manifest["programs"].items():
            data = all_bytes[meta["offset"]:meta["offset"] + meta["size"]]
            addr = self.get_program_dram_addr()
            self.dma_write(DMA_DEVICE_H2C, addr, data, len(data))
            self.allocate_program_dram(len(data))
            addrs[name] = addr
            workers = []
            for i, wm in enumerate(meta.get("workers", []), start=1):
                # Worker programs embed absolute addresses (their scratch, their slot): they must land
                # exactly where they were compiled. Same engine count + same tensor_init order => same.
                w = self.sched.workers[i - 1]
                assert w.get_program_dram_addr() == wm["addr"], (
                    f"{name}: worker {i} program compiled at 0x{wm['addr']:X}, would load at "
                    f"0x{w.get_program_dram_addr():X}; rebuild without --run-from-bin")
                wdata = worker_bytes[wm["offset"]:wm["offset"] + wm["size"]]
                self.dma_write(DMA_DEVICE_H2C, wm["addr"], wdata, len(wdata))
                w.allocate_program_dram(len(wdata))
                workers.append((wm["addr"], wm["size"]))
            if workers:
                self.worker_progs[addr] = workers
                self.worker_prog_names[name] = addr
        _original_print(f"  Programs loaded: {len(all_bytes)} bytes from bin")
        return addrs
    # -----------------------------------------------------------------------
    # Execute: decoder
    # -----------------------------------------------------------------------
    def run_decode(self, enc_out_addr, L):
        """TDT greedy decode with on-device DMA. Host only sets registers and dispatches programs."""
        bpe = self.bytes_per_element
        H = self.pred_hidden
        D = self.d_model
        pred_prog = self.progs["pred"][0]
        tok_prog = self.progs["joint_tok"][0]
        dur_prog = self.progs["joint_dur"][0]
        restore_prog = self.progs["state_restore"][0]
        # Pre-zero all decoder intermediate buffers
        zeros_h = torch.zeros(H, dtype=torch.bfloat16)
        self.dma_to_accelerator_memory(self.PRED_H0_DRAM, zeros_h)
        self.dma_to_accelerator_memory(self.PRED_C0_DRAM, zeros_h)
        self.dma_to_accelerator_memory(self.PRED_H1_DRAM, zeros_h)
        self.dma_to_accelerator_memory(self.PRED_C1_DRAM, zeros_h)
        self.dma_to_accelerator_memory(self.PRED_EMB_DRAM, zeros_h)
        self.dma_to_accelerator_memory(self.PRED_OUT_DRAM, zeros_h)
        self.dma_to_accelerator_memory(self.PRED_GATES_DRAM, torch.zeros(4 * H, dtype=torch.bfloat16))
        self.dma_to_accelerator_memory(self.PRED_GATES2_DRAM, torch.zeros(4 * H, dtype=torch.bfloat16))
        self.dma_to_accelerator_memory(self.JOINT_ENC_DRAM, torch.zeros(D, dtype=torch.bfloat16))
        self.dma_to_accelerator_memory(self.JOINT_PRED_DRAM, zeros_h)
        self.dma_to_accelerator_memory(self.JOINT_SUM_DRAM, zeros_h)
        N_tok_pad = pad_to_multiple(self.vocab_size, self.block_size)
        N_dur_pad = pad_to_multiple(len(self.tdt_durations), self.block_size)
        self.dma_to_accelerator_memory(self.JOINT_TOK_DRAM, torch.zeros(N_tok_pad, dtype=torch.bfloat16))
        self.dma_to_accelerator_memory(self.JOINT_DUR_DRAM, torch.zeros(N_dur_pad, dtype=torch.bfloat16))
        tokens = []
        t = 0
        last_token = self.blank_id
        total_steps = 0
        hw_us = 0.0  # the engine's latency counter over every decoder program launch
        first_step_us = None  # HW latency of the first joint step (TEST_RESULT decode_first_tok_s)
        while t < L:
            symbols = 0
            while symbols < self.max_symbols_per_step:
                # Set registers: TOKEN_REG = embedding offset, ENC_T_REG = encoder position offset
                self.isa_add_set_core(self.TOKEN_REG, ue_35bit_addr_shifter(last_token * H * bpe))
                self.isa_add_set_core(self.ENC_T_REG, ue_35bit_addr_shifter(t * D * bpe))
                step_start_us = hw_us
                # Predictor: state save + embedding lookup (register-addressed) + LSTM
                hw_us += self.program_execute(pred_prog)[0]
                # Joint token: enc_out[t] copy (register-addressed) + pred_out copy + projections + argmax
                hw_us += self.program_execute(tok_prog)[0]
                token_id = self.get_arg_max_index()
                # Joint duration -> hardware argmax
                hw_us += self.program_execute(dur_prog)[0]
                dur_idx = self.get_arg_max_index()
                dur = self.tdt_durations[dur_idx] if dur_idx < len(self.tdt_durations) else 0
                total_steps += 1
                if token_id == self.blank_id:
                    # Restore LSTM state from on-device save buffers
                    hw_us += self.program_execute(restore_prog)[0]
                    if first_step_us is None:
                        first_step_us = hw_us - step_start_us
                    t += max(dur, 1)
                    break
                else:
                    if first_step_us is None:
                        first_step_us = hw_us - step_start_us
                    tokens.append(token_id)
                    last_token = token_id
                    symbols += 1
                    if dur > 0:
                        t += dur
                        break
            else:
                t += 1
        _original_print(f"  Decode: {total_steps} joint steps, {len(tokens)} tokens emitted")
        self.dec_hw_us, self.dec_steps, self.dec_tokens = hw_us, total_steps, len(tokens)
        self.dec_first_step_us = first_step_us
        return tokens

def write_run_summary(engine, args, *, audio_path, audio_dur, T_mel, L, L_pad, mel_flops, sub_hw_us, enc_hw_us,
                      walls, text) -> str:
    """parakeet_test_<dev>.md beside this script: hardware, sizes and per-stage metrics, as the other models' tests
    write theirs. Launches nothing on the FPGA.

    Two clocks are reported per stage. The HW counter is the engine's latency over the stage's programs (summed
    over every launch); the CPU timer wraps the stage with its host work (input DMA, register writes, argmax
    readback, the encoder output copied for the decoder). FLOPs are the programs' counted ones (programs.json):
    the mel matmul, the subsampling convolutions and linear, the encoder, and the decoder per joint step (predictor,
    token and duration heads); the mel norm, transposes and im2col add none.
    """
    clock_ns = getattr(engine, "_clock_period_ns", None) or user_dma_core.CLOCK_CYCLE_TIME_NS
    freq_mhz = 1000.0 / clock_ns if clock_ns else 0.0
    ne = getattr(engine, "num_engines", 1)
    peak = freq_mhz * 128 / 1000.0 * ne  # GFLOPS: 128 lanes x cores in use (the decoder uses 1 of them)
    try:
        hw = f"0x{engine.user_read_reg32(user_dma_core.UE_FPGA_VERSION_ADDR) & 0xFFFFFFFF:08x}"
    except Exception as exc:  # noqa: BLE001 - the summary states what it could not read
        hw = f"(read failed: {exc})"
    flops = getattr(engine, "program_flops", {}) or {}
    dec_steps = getattr(engine, "dec_steps", 0)
    dec_hw_us = getattr(engine, "dec_hw_us", 0.0)
    stages = [
        ("Mel + subsampling", sub_hw_us, mel_flops + flops["subsampling"] if "subsampling" in flops else None, walls[0]),
        (f"Encoder ({engine.num_layers} layers)", enc_hw_us, flops.get("encoder"), walls[1]),
        (f"Decoder ({dec_steps} joint steps)", dec_hw_us,
         flops["decoder_step"] * dec_steps if "decoder_step" in flops else None, walls[2]),
    ]
    total_hw = sum(s[1] for s in stages)
    total_wall = sum(walls)
    known = all(s[2] is not None for s in stages)
    total_flops = sum(s[2] for s in stages) if known else None

    def rate(fl, us):
        if fl is None or not us:
            return "n/a", "n/a"
        g = fl / (us * 1e3)
        return f"{g:.1f} GFLOPS", (f"{100.0 * g / peak:.1f}%" if peak else "n/a")

    bin_dir = os.path.join(SCRIPT_DIR, "parakeet_bin")
    def size(name):
        path = os.path.join(bin_dir, name)
        return f"{os.path.getsize(path) / 2**20:.1f} MiB" if os.path.exists(path) else "n/a"

    lines = [
        "# parakeet_test run summary", "",
        "## Hardware", "",
        f"- **HW version:** {hw}",
        f"- **Device:** {args.dev} (profile {args.device})",
        f"- **Clock:** {clock_ns:.4f} ns ({freq_mhz:.1f} MHz)",
        f"- **AXI data width:** {user_dma_core.UE_AXI_DATA_WIDTH_BITS} bits",
        f"- **DRAM:** {user_dma_core.AVAILABLE_DRAM_SIZE_GB} GiB",
        f"- **Cores in use:** {ne} of {user_dma_core.ANDROMEDA_CORE_COUNT} reported"
        + (" (stem + encoder sharded; the TDT decoder runs on engine 0)" if ne > 1 else ""),
        f"- **Peak throughput:** {peak:.1f} GFLOPS ({freq_mhz:.1f} MHz x 128 x {ne} core{'s' if ne > 1 else ''})",
        "",
        "## Weights and programs", "",
        f"- **Weight bin:** `params.bin` - {size('params.bin')}",
        f"- **Programs:** `programs.bin` - {size('programs.bin')} (mel programs compiled per utterance)", "",
        "## Input", "",
        f"- **Audio:** `{os.path.basename(audio_path)}` - {audio_dur:.2f} s",
        f"- **Mel frames:** {T_mel}; encoder frames: {L} (padded {L_pad})", "",
        "## Stages", "",
        "| Stage | HW latency (counter) | Counted FLOPs | Throughput (HW) | Utilization | CPU wall |",
        "|---|---|---|---|---|---|",
    ]
    for name, us, fl, wall in stages:
        g, u = rate(fl, us)
        lines.append(f"| {name} | {us / 1e3:.1f} ms | {fl / 1e9:.2f} GFLOP | {g} | {u} | {wall:.3f} s |"
                     if fl is not None else f"| {name} | {us / 1e3:.1f} ms | n/a | n/a | n/a | {wall:.3f} s |")
    g, u = rate(total_flops, total_hw)
    lines.append(f"| **Total** | **{total_hw / 1e3:.1f} ms** | "
                 f"{f'{total_flops / 1e9:.2f} GFLOP' if total_flops is not None else 'n/a'} | {g} | {u} | "
                 f"**{total_wall:.3f} s** |")
    lines += [
        "",
        f"- **Host overhead:** {100.0 * (1 - total_hw / 1e6 / total_wall):.1f}% of wall time outside the engine"
        if total_wall else "- **Host overhead:** n/a",
        f"- **Real-time factor (CPU wall / audio):** {total_wall / audio_dur:.3f}"
        f" ({audio_dur / total_wall:.2f}x real time)" if audio_dur and total_wall else "- **Real-time factor:** n/a",
        f"- **Decoder:** {getattr(engine, 'dec_tokens', 0)} tokens emitted over {dec_steps} joint steps, "
        f"{dec_hw_us / 1e3 / dec_steps:.2f} ms HW per step" if dec_steps else "- **Decoder:** no steps",
        "", "## Output", "", "```", text, "```", "",
    ]
    out = os.path.join(SCRIPT_DIR, f"parakeet_test_{args.dev}{f'_e{ne}' if ne > 1 else ''}.md")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    return out

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Parakeet-TDT-0.6B accelerator inference")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file (.wav, .flac, etc.)")
    parser.add_argument("--dev", type=str, default="xdma0", help="XDMA device")
    parser.add_argument("--device", type=str, default="kintex7", help='FPGA board profile (kintex7, rk, puzhi, bittware, bittware_256, alveo, efinix).')
    parser.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                        help="Skip weight staging and compile; load params.bin + programs.bin from parakeet_bin/ "
                             "(error if missing or built for another L_pad). Default: rebuild and recompile.")
    parser.add_argument("--engines", type=str, default="1",
                        help="Engines to shard the subsampling stem and encoder over: N or 'max' (default 1, "
                             "the single-engine programs unchanged). The TDT decoder stays on engine 0.")
    args = parser.parse_args()

    global _SILENT_MODE
    _SILENT_MODE = True

    cfg = load_config()
    set_dma_device("efinix" if args.device == "efinix" else args.dev)
    user_dma_core.configure_clock_from_hardware()
    print(f"FPGA profile: device={args.device}")
    print(user_dma_core.hardware_info_summary())
    num_engines = resolve_engines(args.engines)
    if num_engines > 1:
        from multi_engine_decode import reset_engine_queues
        reset_engine_queues(num_engines)     # a killed run can leave worker queues mid-program
    audio_path = args.audio or os.path.join(SCRIPT_DIR, cfg["defaults"]["default_audio"])

    import torchaudio
    import soundfile as sf
    assert os.path.exists(audio_path), f"Audio file not found: {audio_path}"
    data, sr = sf.read(audio_path, dtype="float32")
    waveform = torch.from_numpy(data).T if data.ndim > 1 else torch.from_numpy(data).unsqueeze(0)
    if sr != cfg["preprocessing"]["sample_rate"]:
        waveform = torchaudio.functional.resample(waveform, sr, cfg["preprocessing"]["sample_rate"])
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    audio_dur = waveform.shape[1] / cfg["preprocessing"]["sample_rate"]
    _original_print(f"Parakeet-TDT-0.6B on {user_dma_core.DMA_DEVICE_H2C} ({audio_dur:.1f}s audio)")

    # --- Init engine ---
    engine = Parakeet_UnifiedEngine(engines=num_engines)
    if num_engines > 1:
        _original_print(f"  Multi-engine: {num_engines} engines, worker slots "
                        f"{engine.worker_slot_bytes >> 20} MB at 0x{PARAKEET_WORKER_ARENA_BASE:X}")

    # --- Mel spectrogram: power spec on CPU, matmul+log on accelerator, norm on CPU ---
    Parakeet_UnifiedEngine.ensure_model_files()
    sd = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    pre = cfg["preprocessing"]
    window = sd["preprocessor.featurizer.window"].float()
    stft = torch.stft(waveform.float(), pre["n_fft"], pre["hop_length"], pre["win_length"],
                       window=window, center=True, pad_mode="reflect", return_complex=True)
    power = (stft.abs() * stft.abs())  # (1, 257, T_mel)
    T_mel = power.shape[-1]
    n_mels = cfg["encoder"]["n_mels"]  # 128

    # --- Compute correct output dimensions through 3 subsampling stages ---
    H0, W0 = conv2d_outsize(T_mel), conv2d_outsize(n_mels)      # stage 0
    H1, W1 = conv2d_outsize(H0), conv2d_outsize(W0)             # stage 1
    H2, W2 = conv2d_outsize(H1), conv2d_outsize(W1)             # stage 2
    N0 = H0 * W0
    L = H2
    L_pad = pad_to_multiple(L, cfg["hardware"]["block_size"])

    # --- Load weights + Toeplitz (from bin with --run-from-bin, else from checkpoint) ---
    params_loaded = engine.load_params(L_pad) if args.run_from_bin else False
    if args.run_from_bin and not params_loaded:
        _original_print("ERROR: --run-from-bin: parakeet_bin/params.bin + programs.bin missing or built for "
                        f"another L_pad / engine count (need L_pad {L_pad}, --engines {num_engines}); "
                        "run without --run-from-bin first")
        sys.exit(1)
    if not params_loaded:
        _original_print("  Loading weights...", end=" ", flush=True)
        engine.weight_init()
        _original_print("done")

    # Mel filterbank: always populate self.w (weight_init handles it fresh; on bin reload it's missing)
    if "MEL_FB" not in engine.w:
        K_padded = pad_to_multiple(257, engine.block_size)
        fb = sd["preprocessor.featurizer.fb"].float().squeeze(0)
        fb_padded = torch.zeros(128, K_padded, dtype=torch.bfloat16)
        fb_padded[:, :257] = fb.to(torch.bfloat16)
        engine.w["MEL_FB"] = engine._alloc_write(fb_padded)

    # --- Allocate DRAM buffers ---
    engine.tensor_init(L_pad)

    # Initialize ZEROS_DRAM (constant zeros, done once)
    T_mel_max_padded = pad_to_multiple(L_pad * 8, engine.block_size)
    engine.dma_to_accelerator_memory(engine.ZEROS_DRAM, torch.zeros(T_mel_max_padded, dtype=torch.bfloat16))

    SC = engine.sub_channels  # 256
    D = engine.d_model         # 1024
    bpe = engine.bytes_per_element

    N1 = H1 * W1
    N1_pad = pad_to_multiple(N1, engine.block_size)
    N2 = H2 * W2
    N2_pad = pad_to_multiple(N2, engine.block_size)
    P_pad = pad_to_multiple(2 * L_pad - 1, engine.block_size)

    if not params_loaded:
        # Toeplitz matrices for DW conv (all 24 layers)
        toeplitz_addrs = []
        for li in range(engine.num_layers):
            _original_print(f"\r  Staging Toeplitz layer {li + 1}/{engine.num_layers}", end="", flush=True)
            la_i = engine.layer_addrs[li]
            k_flat = torch.zeros(D * 64, dtype=torch.bfloat16)
            engine.dma_read(DMA_DEVICE_C2H, la_i["CONV_DW_W"], k_flat, D * 64 * bpe)
            kernel = k_flat.reshape(D, 64)
            toeplitz = torch.zeros(D, L_pad, L_pad, dtype=torch.bfloat16)
            for k in range(9):
                offset = k - 4
                t_idx = torch.arange(max(0, -offset), min(L_pad, L_pad - offset))
                toeplitz[:, t_idx, t_idx + offset] = kernel[:, k:k+1].expand(-1, len(t_idx))
            addr = engine.get_params_dram_addr()
            engine.allocate_params_dram(D * L_pad * L_pad * bpe)
            engine.dma_to_accelerator_memory(addr, toeplitz.reshape(-1).contiguous())
            toeplitz_addrs.append(addr)
        _original_print()

        # Pre-tile BN params and attention biases
        bn_tiled = []
        for li in range(engine.num_layers):
            la_i = engine.layer_addrs[li]
            s_addr, sh_addr = batch_norm_prepare_tiled(engine, D, L_pad,
                la_i["CONV_BN_SCALE"], la_i["CONV_BN_SHIFT"])
            bn_tiled.append((s_addr, sh_addr))
        engine.prepare_attention_tiled_biases(L_pad)

    # Position embedding + attention mask (tensor DRAM, always needed)
    rel_pe = engine.make_rel_pos_emb(L_pad)
    if rel_pe.shape[0] < P_pad:
        pe_padded = torch.zeros(P_pad, D, dtype=torch.bfloat16)
        pe_padded[:rel_pe.shape[0], :] = rel_pe
        rel_pe = pe_padded
    engine.dma_to_accelerator_memory(engine.POS_EMB_DRAM, rel_pe.contiguous())
    mask = torch.full((L_pad, L_pad), -1e38, dtype=torch.bfloat16)
    mask[:L, :L] = 0.0
    mask[L:, 0] = 0.0
    engine.dma_to_accelerator_memory(engine.ATTN_MASK_DRAM, mask.contiguous())

    # Dump params to bin (weights + Toeplitz + BN + attention biases)
    if not params_loaded:
        engine.dump_params(L_pad, extras={
            "mel_fb": sd["preprocessor.featurizer.fb"].float().numpy(),
            "mel_window": sd["preprocessor.featurizer.window"].float().numpy(),
        })

    # ==================================================================
    # Compile (or load from bin)
    # ==================================================================
    import time as _time
    import sentencepiece as spm

    loaded = engine.load_programs(L_pad) if args.run_from_bin else None
    if args.run_from_bin and not loaded:
        _original_print(f"ERROR: --run-from-bin: parakeet_bin/programs.bin missing or built for another L_pad "
                        f"/ engine count (need L_pad {L_pad}, --engines {num_engines}); "
                        "run without --run-from-bin first")
        sys.exit(1)
    if loaded:
        im2col_s0 = loaded["im2col_s0"]
        prog_s0 = loaded["prog_s0"]
        im2col_s1 = loaded["im2col_s1"]
        prog_s1 = loaded["prog_s1"]
        im2col_s2 = loaded["im2col_s2"]
        prog_s2 = loaded["prog_s2"]
        prog_flatten_lin = loaded["prog_flatten_lin"]
        enc_prog_addr = loaded["encoder"]
        pred_prog = loaded["pred"]
        tok_prog = loaded["tok"]
        dur_prog = loaded["dur"]
        restore_prog = loaded["restore"]
    else:
        # Subsampling programs
        im2col_s0, _, _ = engine.compile_im2col_s0(T_mel)
        prog_s0, f_s0 = engine.compile_sub_stage0(N0, 64, SC)
        im2col_s1, _, _ = engine.compile_im2col_dw(H0, W0, N1_pad, engine.SUB_OUT0_DRAM, "IM2COL_G_S1")
        prog_s1, f_s1 = engine.compile_sub_stage_dw_pw(N0, N1, SC,
            engine.SUB_PATCH_DRAM, "SUB_DW1_W", "SUB_DW1_B", "SUB_PW1_W", "SUB_PW1_B")
        im2col_s2, _, _ = engine.compile_im2col_dw(H1, W1, N2_pad, engine.SUB_PW_IN_DRAM, "IM2COL_G_S2")
        prog_s2, f_s2 = engine.compile_sub_stage_dw_pw(N1, N2, SC,
            engine.SUB_PATCH_DRAM, "SUB_DW2_W", "SUB_DW2_B", "SUB_PW2_W", "SUB_PW2_B")
        prog_flatten_lin, f_lin = engine.compile_sub_flatten_linear(H2, W2)
        # Encoder program
        enc_prog_addr, enc_prog_bytes = engine.compile_encoder(L_pad, toeplitz_addrs, bn_tiled)
        # Decoder programs
        pred_prog, tok_prog, dur_prog, restore_prog, f_dec = engine.compile_decoder()
        engine.program_flops = {"subsampling": int(f_s0 + f_s1 + f_s2 + f_lin), "encoder": int(engine.enc_flops),
                                "decoder_step": int(f_dec)}
        # Compute program sizes from consecutive DRAM addresses
        all_progs = [
            ("im2col_s0", im2col_s0), ("prog_s0", prog_s0),
            ("im2col_s1", im2col_s1), ("prog_s1", prog_s1),
            ("im2col_s2", im2col_s2), ("prog_s2", prog_s2),
            ("prog_flatten_lin", prog_flatten_lin), ("encoder", enc_prog_addr),
            ("pred", pred_prog), ("tok", tok_prog), ("dur", dur_prog),
            ("restore", restore_prog),
        ]
        prog_end = engine.get_program_dram_addr()  # next free address = end of last program
        sized = {}
        for i, (name, addr) in enumerate(all_progs):
            next_addr = all_progs[i + 1][1] if i + 1 < len(all_progs) else prog_end
            sized[name] = (addr, next_addr - addr)
        engine.dump_programs(sized, L_pad, engine.program_flops)
        if engine.worker_progs:
            for name, addr in engine.worker_prog_names.items():
                _original_print(f"  {name}: worker programs " + ", ".join(
                    f"{sz / 2**10:.0f} KB" for _, sz in engine.worker_progs[addr]))
    engine.progs = {"pred": (pred_prog, 0), "joint_tok": (tok_prog, 0), "joint_dur": (dur_prog, 0), "state_restore": (restore_prog, 0)}

    # --- HW mel pipeline program (always compiled — T_mel varies per utterance) ---
    K_padded = pad_to_multiple(257, engine.block_size)                     # 320
    T_mel_padded = pad_to_multiple(T_mel, engine.block_size)
    engine.mel_matmul_prog = engine.compile_mel_matmul(T_mel_padded)
    engine.mel_norm_prog = engine.compile_mel_norm(T_mel, T_mel_padded)
    engine.mel_transpose_prog = engine.compile_mel_transpose(T_mel_padded)

    import threading

    def _progress_timer(label, start_time, stop_event):
        """Print updating elapsed time until stop_event is set."""
        while not stop_event.wait(1.0):
            elapsed = _time.perf_counter() - start_time
            _original_print(f"\r  {label} ({elapsed:.0f}s)", end="", flush=True)

    t_start = _time.perf_counter()
    sub_hw_us = 0.0  # the engine's latency counter over the mel and subsampling programs

    stop = threading.Event()
    timer = threading.Thread(target=_progress_timer, args=("Executing", t_start, stop), daemon=True)
    timer.start()

    # --- HW mel: power spec -> matmul+log -> norm -> transpose (all HW) ---
    power_bt = power[0].t().contiguous()  # (T_mel, 257) float32
    power_padded = torch.zeros(T_mel_padded, K_padded, dtype=torch.bfloat16)
    power_padded[:T_mel, :257] = power_bt.to(torch.bfloat16)
    engine.dma_to_accelerator_memory(engine.POWER_DRAM, power_padded)

    # Matmul + log on HW
    sub_hw_us += engine.program_execute(engine.mel_matmul_prog)[0]   # (128, T_mel_padded) at MEL_TEMP_DRAM

    # Mask + norm on HW (in-place at MEL_TEMP_DRAM)
    mask = torch.zeros(T_mel_padded, dtype=torch.bfloat16)
    mask[:T_mel] = 1.0
    engine.dma_to_accelerator_memory(engine.MASK_DRAM, mask)
    sub_hw_us += engine.program_execute(engine.mel_norm_prog)[0]     # (128, T_mel_padded) normed at MEL_TEMP_DRAM

    # Transpose to (T_mel_padded, 128) at MEL_DRAM
    sub_hw_us += engine.program_execute(engine.mel_transpose_prog)[0]
    engine.dma_to_accelerator_memory(engine.SUB_OUT0_DRAM, torch.zeros(N0 * SC, dtype=torch.bfloat16))
    sub_hw_us += engine.run_program(im2col_s0)[0]
    sub_hw_us += engine.run_program(prog_s0)[0]
    sub_hw_us += engine.run_program(im2col_s1)[0]
    sub_hw_us += engine.run_program(prog_s1)[0]
    sub_hw_us += engine.run_program(im2col_s2)[0]
    sub_hw_us += engine.run_program(prog_s2)[0]
    engine.dma_to_accelerator_memory(engine.INPUT_DRAM, torch.zeros(L_pad * D, dtype=torch.bfloat16))
    sub_hw_us += engine.run_program(prog_flatten_lin)[0]
    if L_pad > H2:
        ef = torch.zeros((L_pad - H2) * D, dtype=torch.bfloat16)
        ef[0::2] = 0.1; ef[1::2] = -0.1
        engine.dma_to_accelerator_memory(engine.INPUT_DRAM + H2 * D * bpe, ef)
    t_sub_done = _time.perf_counter()

    # --- Encoder ---
    enc_hw_us = engine.run_program(enc_prog_addr, timeout=120.0)[0]
    t_enc_done = _time.perf_counter()

    # --- Decoder ---
    hw_enc_out = read_dram(engine, engine.INPUT_DRAM, L_pad * D)
    engine.dma_to_accelerator_memory(engine.ENC_OUT_DRAM, hw_enc_out.contiguous())
    hw_tokens = engine.run_decode(engine.ENC_OUT_DRAM, L)
    t_dec_done = _time.perf_counter()

    stop.set()
    timer.join()
    _original_print(f"\r  Executing ({t_dec_done - t_start:.0f}s) done")

    # ==================================================================
    # Results
    # ==================================================================
    sp = spm.SentencePieceProcessor()
    sp.Load(TOKENIZER_PATH)
    vocab_sz = sp.GetPieceSize()
    hw_text = sp.DecodeIds([t for t in hw_tokens if 0 <= t < vocab_sz])

    total = t_dec_done - t_start

    _original_print(f"\n  >>> {hw_text}")
    _original_print("\n  Timing:")
    _original_print(f"    Subsampling:         {t_sub_done - t_start:.3f}s")
    _original_print(f"    Encoder (24 layers): {t_enc_done - t_sub_done:.3f}s")
    _original_print(f"    Decoder:             {t_dec_done - t_enc_done:.3f}s")
    _original_print(f"    Total:               {total:.3f}s")

    summary = write_run_summary(engine, args, audio_path=audio_path, audio_dur=audio_dur, T_mel=T_mel, L=L, L_pad=L_pad,
                                mel_flops=2 * engine.n_mels * K_padded * T_mel_padded, sub_hw_us=sub_hw_us,
                                enc_hw_us=enc_hw_us, walls=(t_sub_done - t_start, t_enc_done - t_sub_done,
                                                            t_dec_done - t_enc_done), text=hw_text)
    _original_print(f"\nWrote summary: {summary}")

    # Shared TEST_RESULT keys (model_auto_test.py _REPORT_REQUIRED / _REPORT_DECODER). Same numbers as the
    # summary above: hw_s is the engine's latency counter summed over the stage's program launches, gflop the
    # programs' counted FLOPs (programs.json "flops" + the per-utterance mel matmul); a stage whose count is
    # not in the cached manifest stays null.
    pf = getattr(engine, "program_flops", {}) or {}
    mel_flops = 2 * engine.n_mels * K_padded * T_mel_padded
    dec_steps = getattr(engine, "dec_steps", 0)
    dec_hw_us = getattr(engine, "dec_hw_us", 0.0)
    first_us = getattr(engine, "dec_first_step_us", None)
    result = {"decoded_text": hw_text}
    result.update(_shared_report(
        {"audio": audio_path, "length": f"{audio_dur:.2f} s, {T_mel} mel frames, {L} encoder frames"},
        engine.num_engines,
        [("mel+subsampling", sub_hw_us / 1e6,
          (mel_flops + pf["subsampling"]) / 1e9 if "subsampling" in pf else None),
         (f"encoder_{engine.num_layers}L", enc_hw_us / 1e6, pf["encoder"] / 1e9 if "encoder" in pf else None),
         (f"decoder_{dec_steps}_steps", dec_hw_us / 1e6,
          pf["decoder_step"] * dec_steps / 1e9 if "decoder_step" in pf else None)],
        decoded_tokens=len(hw_tokens),
        decode_first_tok_s=(1e6 / first_us) if first_us else None,
        decode_avg_tok_s=(len(hw_tokens) * 1e6 / dec_hw_us) if (hw_tokens and dec_hw_us) else None))
    result["output"] = f"transcript ({len(hw_tokens)} tokens): {hw_text}"
    result["prefill_tokens"] = 0          # the transducer starts from blank: no prompt is prefilled
    result["decode_joint_steps"] = dec_steps
    result["wall_s"] = round(total, 3)
    result["dram_weight_regions"] = [[getattr(engine, "_params_dram_base", 0), getattr(engine, "_next_params_dram_addr", 0)]]
    import json as _json
    _original_print("TEST_RESULT:" + _json.dumps(result))

if __name__ == "__main__":
    main()
