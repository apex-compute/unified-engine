#!/usr/bin/env python3
"""MobileSAM mask decoder — hardware accelerator implementation.

Encoder + mask decoder compiled into instruction streams and
executed on the Unified Engine accelerator.

Usage:
    python mobilesam_test.py [--dev xdma0] [--device kintex7] [--cycle 5.15]
    python mobilesam_test.py --run-from-bin   # reuse mobilesam_bin/params.bin + programs.bin
    python mobilesam_test.py --engines 8      # shard the image encoder over 8 engines (or N|max);
                                              # the mask decoder stays on engine 0, no bins dumped

Every run rebuilds params from mobile_sam.pt and recompiles, then dumps
mobilesam_bin/params.bin + programs.bin (params carry the tensor layout the programs
embed, so they are regenerated together). --run-from-bin loads both instead and fails
if they are missing or stale.
"""

import argparse
import builtins
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch

_original_print = builtins.print
builtins.print = lambda *a, **k: None  # silence all compile/init noise; use _original_print for real output

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))
sys.path.insert(0, SCRIPT_DIR)

import user_dma_core
from user_dma_core import (
    DMA_DEVICE_H2C, DMA_DEVICE_C2H, UE_VECTOR_SIZE, URAM_NEAR_FULL_ELEMENTS, UE_FMAX_CONTEXT_SIZE,
    set_dma_device, UnifiedEngine, calculate_snr,
    INSTRUCTION_SIZE_BYTES, ue_35bit_addr_shifter,
)
import warnings as _warnings
_warnings.filterwarnings("ignore")

from nn_lib import flash_attention_batched_pbi
from multi_engine_shard import MultiEngineScheduler, PrivateArena, model_multicore_layout

COMPUTE_DTYPE = torch.bfloat16


# ---------------------------------------------------------------------------
# TEST_RESULT accounting (model_auto_test.py reads these keys)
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


# user_dma_core ops that return their theoretical FLOP count when captured.
_FLOP_RETURNING_OPS = (
    "matmat_mul_core", "matmat_mul_core_legacy", "matmat_mul_core_dynamic", "matmat_mul_dynamic_core",
    "matmat_mul_two_cores", "matmat_mul_multi_cores",
    "quantized_matmat_core", "quantized_matmat_core_legacy", "quantized_matmat_core_dynamic",
    "unified_attention_core", "unified_attention_core_legacy", "unified_attention_core_dynamic",
    "layer_norm_core_dram", "layer_norm_core_dram_legacy", "layer_norm_core_dram_dynamic",
    "rms_norm_core_dram", "rms_norm_core_dram_legacy", "rms_norm_core_dram_dynamic",
    "eltwise_core_dram", "eltwise_core_dram_legacy", "eltwise_core_dram_dynamic",
    "conv1d_core", "conv2d_core", "maxpool2d_core", "activation_core",
)
# SRAM-level ops that return nothing: counted at one FLOP per element (the same rate
# eltwise_core_dram reports), read from their ``element_size`` argument (4th positional).
_FLOP_PER_ELEMENT_OPS = ("eltwise_add_core", "eltwise_mul_core", "eltwise_sub_core",
                         "broadcast_mul", "broadcast_add")


def _install_flop_meter(ue, meter: dict | None = None) -> dict:
    """Sum the theoretical FLOPs of everything captured on ``ue`` (TEST_RESULT accounting only).

    Wraps the op methods on this one engine instance; the instruction stream is untouched.
    Only the outermost wrapped call counts, so an op built from other ops is not counted
    twice, and nothing is counted outside start_capture()/stop_capture().  A count made
    inside loop_start()/loop_end() is multiplied by the loop's ``loop_cnt``; a loop whose
    trip count exists only in a register at run time is recorded in ``runtime_loops`` and
    counted once (a lower bound).  ``start_queue_for_bf16_matvec_operation`` (returns
    nothing) is counted as 2*K*N.  Ops outside these lists -- DMA copies, permutes,
    transposes, softmax/exp -- add nothing, exactly as in the other models' counts.
    Read ``meter["flops"]`` before and after compiling a program to get that program's FLOPs.
    Pass the primary's ``meter`` when installing on a worker engine: the engines emit one at a
    time, so one shared count sums the work of every engine's stream.
    """
    existing = getattr(ue, "_flop_meter", None)
    if existing is not None:
        return existing
    if meter is None:
        meter = {"flops": 0, "depth": 0, "loops": [], "runtime_loops": 0}

    def _counted(orig, count_of):
        def counted(*args, **kwargs):
            meter["depth"] += 1
            try:
                ret = orig(*args, **kwargs)
            finally:
                meter["depth"] -= 1
            if meter["depth"] == 0 and getattr(ue, "is_capture_on", False):
                n = count_of(ret, args, kwargs)
                if isinstance(n, (int, float)) and not isinstance(n, bool):
                    for trips in meter["loops"]:
                        n *= trips
                    meter["flops"] += n
            return ret
        return counted

    def _element_size(ret, args, kwargs):
        return kwargs["element_size"] if "element_size" in kwargs else (args[3] if len(args) > 3 else None)

    def _matvec(ret, args, kwargs):
        return 2 * kwargs["K"] * kwargs["N"] if ("K" in kwargs and "N" in kwargs) else None

    for name in _FLOP_RETURNING_OPS:
        if hasattr(ue, name):
            setattr(ue, name, _counted(getattr(ue, name), lambda ret, args, kwargs: ret))
    for name in _FLOP_PER_ELEMENT_OPS:
        if hasattr(ue, name):
            setattr(ue, name, _counted(getattr(ue, name), _element_size))
    if hasattr(ue, "start_queue_for_bf16_matvec_operation"):
        ue.start_queue_for_bf16_matvec_operation = _counted(ue.start_queue_for_bf16_matvec_operation, _matvec)

    orig_loop_start, orig_loop_end = ue.loop_start, ue.loop_end

    def loop_start(*args, **kwargs):
        ret = orig_loop_start(*args, **kwargs)
        trips = kwargs.get("loop_cnt", args[0] if args else 0)
        if not (isinstance(trips, int) and trips > 0):
            trips = 1
            if meter["depth"] == 0:
                meter["runtime_loops"] += 1
        meter["loops"].append(trips)
        return ret

    def loop_end(*args, **kwargs):
        ret = orig_loop_end(*args, **kwargs)
        if meter["loops"]:
            meter["loops"].pop()
        return ret

    ue.loop_start, ue.loop_end = loop_start, loop_end
    ue._flop_meter = meter
    return meter


def _metered_flash_batched(fn):
    """flash_attention_batched_pbi captures the attention body ONCE as a subroutine and calls it
    ``num_batches`` times, so the FLOPs counted while it was captured run num_batches times."""
    def metered(ue, *args, **kwargs):
        meter = getattr(ue, "_flop_meter", None)
        before = meter["flops"] if meter is not None else 0
        ret = fn(ue, *args, **kwargs)
        if meter is not None:
            calls = kwargs["num_batches"] if "num_batches" in kwargs else args[0]
            meter["flops"] += (meter["flops"] - before) * (calls - 1)
        return ret
    return metered


flash_attention_batched_pbi = _metered_flash_batched(flash_attention_batched_pbi)


def nms(boxes: torch.Tensor, scores: torch.Tensor, threshold: float):
    """Non-maximum suppression. Returns list of kept indices."""
    if boxes.numel() == 0:
        return []
    x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True).tolist()
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        remaining = []
        for j in order:
            inter = max(0.0, min(x2[i].item(), x2[j].item()) - max(x1[i].item(), x1[j].item())) * \
                    max(0.0, min(y2[i].item(), y2[j].item()) - max(y1[i].item(), y1[j].item()))
            union = areas[i].item() + areas[j].item() - inter
            if union > 0 and inter / union <= threshold:
                remaining.append(j)
        order = remaining
    return keep


_prompt_weights = None


def _get_prompt_weights():
    """Lazy-load prompt encoder weights from checkpoint (no mobile_sam package needed)."""
    global _prompt_weights
    if _prompt_weights is not None:
        return _prompt_weights
    _sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    _prompt_weights = {
        "gauss_matrix": _sd["prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"],
        "no_mask_embed": _sd["prompt_encoder.no_mask_embed.weight"],
        "not_a_point": _sd["prompt_encoder.not_a_point_embed.weight"],
        "point_0": _sd["prompt_encoder.point_embeddings.0.weight"],
        "point_1": _sd["prompt_encoder.point_embeddings.1.weight"],
    }
    return _prompt_weights

# ---------------------------------------------------------------------------
# Local HW helpers (built on user_dma_core primitives only)
# ---------------------------------------------------------------------------

_BPE = 2  # bytes per bf16


def dram_zero_fill(ue: UnifiedEngine, DRAM_ADDR: int, num_elements: int) -> None:
    chunk = min(URAM_NEAR_FULL_ELEMENTS, num_elements)
    z_addr = ue.get_params_dram_addr()
    ue.allocate_params_dram(chunk * _BPE)
    ue.dma_write(DMA_DEVICE_H2C, z_addr,
                 torch.zeros(chunk, dtype=torch.bfloat16), chunk * _BPE)
    ue.accelerator_memory_to_sram(z_addr, 0x00000, chunk)
    offset = 0
    while offset < num_elements:
        take = min(chunk, num_elements - offset)
        ue.sram_to_accelerator_memory(0x00000, DRAM_ADDR + offset * _BPE, take)
        offset += take


def dram_copy(ue: UnifiedEngine, SRC: int, DST: int, num_elements: int) -> None:
    for offset in range(0, num_elements, URAM_NEAR_FULL_ELEMENTS):
        take = min(URAM_NEAR_FULL_ELEMENTS, num_elements - offset)
        ue.accelerator_memory_to_sram(SRC + offset * _BPE, 0x00000, take)
        ue.sram_to_accelerator_memory(0x00000, DST + offset * _BPE, take)


def eltwise_add_dram(ue: UnifiedEngine, A_ADDR: int, B_ADDR: int,
                     OUT_ADDR: int, num_elements: int) -> None:
    for offset in range(0, num_elements, URAM_NEAR_FULL_ELEMENTS):
        take = min(URAM_NEAR_FULL_ELEMENTS, num_elements - offset)
        ue.accelerator_memory_to_sram(A_ADDR + offset * _BPE, 0x00000, take)
        ue.accelerator_memory_to_sram(B_ADDR + offset * _BPE, 0x80000, take)
        ue.eltwise_add_core(0x00000, 0x80000, 0x00000, take)
        ue.sram_to_accelerator_memory(0x00000, OUT_ADDR + offset * _BPE, take)


def broadcast_mul_dram(ue: UnifiedEngine, ADDR: int,
                       scalar: float, num_elements: int) -> None:
    for offset in range(0, num_elements, URAM_NEAR_FULL_ELEMENTS):
        take = min(URAM_NEAR_FULL_ELEMENTS, num_elements - offset)
        ue.accelerator_memory_to_sram(ADDR + offset * _BPE, 0x00000, take)
        ue.broadcast_mul(scalar=scalar, sram_start_addr=0x00000,
                         sram_wb_addr=0x00000, element_size=take)
        ue.sram_to_accelerator_memory(0x00000, ADDR + offset * _BPE, take)


def pbi_strided_copy(ue: UnifiedEngine, gpr: int,
                     src_base: int, dst_base: int, count: int,
                     copy_bytes: int, src_stride: int, dst_stride: int) -> None:
    if copy_bytes <= 0 or copy_bytes % 2 != 0:
        raise ValueError(f"pbi_strided_copy: copy_bytes must be a positive even (bf16) byte count, got {copy_bytes}")
    if copy_bytes > URAM_NEAR_FULL_ELEMENTS * 2:
        raise ValueError(
            f"pbi_strided_copy: copy_bytes={copy_bytes} exceeds one staging row "
            f"({URAM_NEAR_FULL_ELEMENTS * 2} bytes)")
    if count < 1:
        raise ValueError(f"pbi_strided_copy: count must be >=1, got {count}")

    ue._isa_reg_counter = gpr + 1
    ue.reset_inst_ptr_counter()
    ue.generate_instruction_add_set(dst_reg_idx=gpr, immediate_value=count)

    _, load_uram_row = ue.sram_address_to_uram_address(0x00000)
    _, store_uram_row = ue.sram_address_to_uram_address(0x00000)

    ptr_src = ue.alloc_inst_ptr()
    ptr_dst = ue.alloc_inst_ptr()

    ue.generate_instruction_pbi_init(
        dram_shared_addr=src_base, dma_length=copy_bytes,
        uram_dst_addr=load_uram_row, inst_pointer_idx=ptr_src,
    )
    ue.generate_instruction_pbi_init(
        dram_shared_addr=dst_base, dma_length=copy_bytes,
        uram_a_start_addr=store_uram_row, inst_pointer_idx=ptr_dst,
    )

    program_dram_start_addr = ue.get_program_dram_addr()
    cur_inst_count = ue.capture_count
    ue.generate_instruction_jump_abs(
        ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES
        )
    )

    ue.loop_start(loop_cnt=count, gpr_loop_cnt=gpr)
    ue.accelerator_memory_to_sram(
        accelerator_dram_address=src_stride, sram_address=0x00000,
        element_size=0, inst_pointer_idx=ptr_src,
    )
    ue.sram_to_accelerator_memory(
        sram_address=0x00000, accelerator_dram_address=dst_stride,
        element_size=0, inst_pointer_idx=ptr_dst,
    )
    body = ue.loop_end()
    assert body <= 256, f"pbi_strided_copy: loop body {body} exceeds 256 i-cache budget"

    ue.release_inst_ptr(ptr_dst)
    ue.release_inst_ptr(ptr_src)


def multihead_reshape_dram_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int,
                                OUTPUT_DRAM_ADDR: int, TEMP_DRAM_ADDR: int,
                                seq_len: int, num_heads: int,
                                head_dim: int, head_dim_pad: int,
                                gpr_pbi: int,
                                input_row_stride: int = None) -> None:
    if input_row_stride is None:
        input_row_stride = num_heads * head_dim

    padded_dim = num_heads * head_dim_pad
    dram_zero_fill(ue, TEMP_DRAM_ADDR, seq_len * padded_dim)

    # Step 1 — scatter (seq_len, input_row_stride) -> padded (seq_len, num_heads, head_dim_pad).
    # MUST honor input_row_stride: when the qkv output is channel-padded (S2: 160 real in a
    # 192-wide row) a single contiguous sweep would read the pad columns into head>0 slots and
    # scramble every row after the first. One PBI loop per head reads that head's head_dim cols
    # at the TRUE row stride. For packed input (input_row_stride == num_heads*head_dim, e.g.
    # S1/S3) this is bit-identical to the old single-sweep scatter.
    in_row_bytes = input_row_stride * _BPE
    for h in range(num_heads):
        pbi_strided_copy(
            ue, gpr_pbi,
            src_base=INPUT_DRAM_ADDR + h * head_dim * _BPE,
            dst_base=TEMP_DRAM_ADDR + h * head_dim_pad * _BPE,
            count=seq_len,
            copy_bytes=head_dim * _BPE,
            src_stride=in_row_bytes,
            dst_stride=padded_dim * _BPE,
        )

    head_bytes = head_dim_pad * _BPE
    temp_row_stride = padded_dim * _BPE
    output_head_stride = seq_len * head_dim_pad * _BPE

    for h in range(num_heads):
        pbi_strided_copy(
            ue, gpr_pbi,
            src_base=TEMP_DRAM_ADDR + h * head_bytes,
            dst_base=OUTPUT_DRAM_ADDR + h * output_head_stride,
            count=seq_len,
            copy_bytes=head_bytes,
            src_stride=temp_row_stride,
            dst_stride=head_bytes,
        )


def multihead_split_heads_pbi(ue: UnifiedEngine, PADDED_DRAM_ADDR: int,
                              OUTPUT_DRAM_ADDR: int, seq_len: int, num_heads: int,
                              head_dim_pad: int, gpr_pbi: int,
                              t0: int = 0, n: int | None = None) -> None:
    """(seq_len, num_heads*head_dim_pad) token-major -> (num_heads, seq_len, head_dim_pad).

    The input is ALREADY head-padded: the Q/K/V projection's strip write-back put
    each head's real lanes at the start of its head_dim_pad slot (pad lanes zero), so
    this is the second half of multihead_reshape_dram_pbi with the scatter pass gone.
    One PBI loop per head, whole 128 B slots per iteration.

    ``t0``/``n`` restrict it to token rows [t0, t0+n) (one engine's rows under a
    multi-engine split); the defaults are the whole sequence."""
    if n is None:
        n = seq_len - t0
    if n <= 0:
        return
    head_bytes = head_dim_pad * _BPE
    row_bytes = num_heads * head_dim_pad * _BPE
    out_head_stride = seq_len * head_dim_pad * _BPE
    for h in range(num_heads):
        pbi_strided_copy(
            ue, gpr_pbi,
            src_base=PADDED_DRAM_ADDR + t0 * row_bytes + h * head_bytes,
            dst_base=OUTPUT_DRAM_ADDR + h * out_head_stride + t0 * head_bytes,
            count=n,
            copy_bytes=head_bytes,
            src_stride=row_bytes,
            dst_stride=head_bytes,
        )


def multihead_unpad_dma(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                        seq_len: int, num_heads: int, head_dim: int, head_dim_pad: int,
                        t0: int = 0, n: int | None = None) -> None:
    """(seq_len, num_heads*head_dim_pad) -> (seq_len, num_heads*head_dim): drop each
    head's pad lanes with a periodic strided-read DMA instead of a selection matmul.

    Every head is a head_dim-wide chunk on a head_dim_pad stride and a token row is an
    exact multiple of that stride, so ONE strided read walks across many consecutive
    tokens; SRAM capacity sets the batch. Only the read side is strided (a multi-chunk
    strided WRITE returns wrong data on this device); writes are contiguous. The chunk
    (head_dim*2 B) must be whole 32 B DMA beats: 64 B for head_dim 32, 32 B for 16."""
    chunk_bytes = head_dim * _BPE
    if chunk_bytes % 32:
        raise ValueError(f"multihead_unpad_dma: head_dim={head_dim} chunk ({chunk_bytes} B) "
                         f"is not a whole number of 32 B beats")
    out_row = num_heads * head_dim
    in_row = num_heads * head_dim_pad
    tokens_per_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // out_row)
    end = seq_len if n is None else t0 + n       # token rows [t0, end): one engine's share
    for tt in range(t0, end, tokens_per_chunk):
        take = min(tokens_per_chunk, end - tt)
        ue.accelerator_memory_to_sram(
            INPUT_DRAM_ADDR + tt * in_row * _BPE, 0x00000, take * out_row,
            stride_bytes_per_chunk=chunk_bytes,
            stride_jump_bytes=head_dim_pad * _BPE)
        ue.sram_to_accelerator_memory(
            0x00000, OUTPUT_DRAM_ADDR + tt * out_row * _BPE, take * out_row)


# ===========================================================================
# PBI conv / window / permute helpers (hardware-loop gathers -> tiny programs).
# Verified bit-/SNR-exact against torch in user_hw_test.py. The legacy conv/window
# functions below delegate to these. _PBI_GPR is a free GPR (encoder uses 1-5).
# ===========================================================================
_PBI_GPR = 8


def _prime_m_reg(ue: UnifiedEngine, gpr: int, m: int) -> None:
    """Prime a GPR with runtime row count M for matmat_mul_core(gpr_M_reg=...)."""
    ue._isa_reg_counter = gpr + 1
    ue.reset_inst_ptr_counter()
    ue.generate_instruction_add_set(dst_reg_idx=gpr, immediate_value=m)


def _pbi_zero_dram(ue: UnifiedEngine, DRAM_ADDR: int, num_elements: int) -> None:
    """Zero num_elements bf16 at DRAM_ADDR WITHOUT allocating params per call.

    Unlike dram_zero_fill (which allocates+DMAs a fresh zero buffer every call — fine
    for a handful of calls, catastrophic when called per output row), this lazily
    allocates ONE reusable zero source on `ue` and writes it via SRAM. Used by the
    per-row PBI conv/window zeroing."""
    full = URAM_NEAR_FULL_ELEMENTS
    if getattr(ue, "_pbi_zero_src", None) is None:
        z = ue.get_params_dram_addr()
        ue.allocate_params_dram(full * _BPE)
        ue.dma_write(DMA_DEVICE_H2C, z, torch.zeros(full, dtype=torch.bfloat16), full * _BPE)
        ue._pbi_zero_src = z
    offset = 0
    while offset < num_elements:
        take = min(full, num_elements - offset)
        ue.accelerator_memory_to_sram(ue._pbi_zero_src, 0x00000, take)
        ue.sram_to_accelerator_memory(0x00000, DRAM_ADDR + offset * _BPE, take)
        offset += take


def _conv3x3_im2col_row_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, IM2COL_ROW_ADDR: int,
                            h_out: int, H: int, W: int, C_total: int, c_off: int,
                            c_take: int, stride: int, gpr: int) -> None:
    """Build ONE output row's 3x3/pad-1 im2col (W_out, 9*c_take) into IM2COL_ROW_ADDR
    (caller pre-zeros the row). One PBI loop per in-bounds tap; gathers c_take channels
    at offset c_off from an HWC input of pitch C_total. Regular conv: c_off=0,
    c_take=C_total=C_in. Depthwise block: c_take=64, c_off=blk*64."""
    K = 9 * c_take
    W_out = (W - 1) // stride + 1
    cb = c_take * _BPE
    row_bytes = K * _BPE
    src_pitch = C_total * _BPE
    h_in = h_out * stride
    for dy in (-1, 0, 1):
        nh = h_in + dy
        if not (0 <= nh < H):
            continue
        for dx in (-1, 0, 1):
            tap = (dy + 1) * 3 + (dx + 1)
            lo = 0
            while lo < W_out and not (0 <= lo * stride + dx < W):
                lo += 1
            hi = W_out - 1
            while hi >= 0 and not (0 <= hi * stride + dx < W):
                hi -= 1
            if lo > hi:
                continue
            count = hi - lo + 1
            src_base = INPUT_DRAM_ADDR + ((nh * W + (lo * stride + dx)) * C_total + c_off) * _BPE
            dst_base = IM2COL_ROW_ADDR + (lo * K + tap * c_take) * _BPE
            pbi_strided_copy(ue, gpr, src_base=src_base, dst_base=dst_base, count=count,
                             copy_bytes=cb, src_stride=stride * src_pitch, dst_stride=row_bytes)


def conv2d_3x3_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                   IM2COL_DRAM_ADDR: int, WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                   H: int, W: int, C_in: int, C_out: int, stride: int = 1,
                   gelu_enable: bool = False, gpr: int = _PBI_GPR,
                   h_range: tuple | None = None) -> None:
    """Regular 3x3/pad-1 conv via PBI im2col + matmul (per output row). HWC; weight (C_out, 9*C_in).
    ``h_range=(h0, h1)`` emits only output rows [h0, h1) (one engine's rows); the input is
    read with its one-row halo, so every input row must be written before this runs."""
    K = 9 * C_in
    H_out = (H - 1) // stride + 1
    W_out = (W - 1) // stride + 1
    for h_out in (range(H_out) if h_range is None else range(*h_range)):
        _pbi_zero_dram(ue, IM2COL_DRAM_ADDR, W_out * K)
        _conv3x3_im2col_row_pbi(ue, INPUT_DRAM_ADDR, IM2COL_DRAM_ADDR, h_out,
                                H, W, C_in, 0, C_in, stride, gpr)
        _c_mreg = gpr if getattr(ue, "_conv_mreg", True) else None
        if _c_mreg is not None:
            _prime_m_reg(ue, gpr, W_out)
        ue.matmat_mul_core(
            M=W_out, K=K, N=C_out,
            A_DRAM_ADDR=IM2COL_DRAM_ADDR, B_DRAM_ADDR=WEIGHT_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR + (h_out * W_out) * C_out * _BPE,
            C_DRAM_ADDR=BIAS_DRAM_ADDR, bias_mode="broadcast_N",
            gelu_enable=gelu_enable, gpr_M_reg=_c_mreg)


def conv2d_3x3_dw_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                      IM2COL_DRAM_ADDR: int, WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                      H: int, W: int, C: int, stride: int = 1,
                      gelu_enable: bool = False, gpr: int = _PBI_GPR,
                      h_range: tuple | None = None) -> None:
    """Depthwise 3x3/pad-1 conv via PBI im2col + block matmul + PBI scatter (per block,row).
    Block weight (per 64-ch block: WEIGHT+blk*64*9*64, shape (64, 9*64)). IM2COL must hold
    W_out*(9*64 + 64) (im2col row + TEMP) — the existing buffers already do.
    ``h_range=(h0, h1)`` emits only output rows [h0, h1) of every channel block."""
    BLK = 64
    K = 9 * BLK
    n_blocks = C // BLK
    H_out = (H - 1) // stride + 1
    W_out = (W - 1) // stride + 1
    TEMP = IM2COL_DRAM_ADDR + W_out * K * _BPE
    for blk in range(n_blocks):
        c_off = blk * BLK
        W_ADDR = WEIGHT_DRAM_ADDR + blk * BLK * K * _BPE
        B_ADDR = BIAS_DRAM_ADDR + c_off * _BPE
        for h_out in (range(H_out) if h_range is None else range(*h_range)):
            _pbi_zero_dram(ue, IM2COL_DRAM_ADDR, W_out * K)
            _conv3x3_im2col_row_pbi(ue, INPUT_DRAM_ADDR, IM2COL_DRAM_ADDR, h_out,
                                    H, W, C, c_off, BLK, stride, gpr)
            _dw_mreg = gpr if getattr(ue, "_dw_mreg", True) else None
            if _dw_mreg is not None:
                _prime_m_reg(ue, gpr, W_out)
            ue.matmat_mul_core(
                M=W_out, K=K, N=BLK,
                A_DRAM_ADDR=IM2COL_DRAM_ADDR, B_DRAM_ADDR=W_ADDR,
                OUTPUT_DRAM_ADDR=TEMP, C_DRAM_ADDR=B_ADDR, bias_mode="broadcast_N",
                gelu_enable=gelu_enable, gpr_M_reg=_dw_mreg)
            pbi_strided_copy(
                ue, gpr, src_base=TEMP,
                dst_base=OUTPUT_DRAM_ADDR + (h_out * W_out * C + c_off) * _BPE,
                count=W_out, copy_bytes=BLK * _BPE,
                src_stride=BLK * _BPE, dst_stride=C * _BPE)


def conv2d_3x3_dw_pbi_looped(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                              IM2COL_DRAM_ADDR: int, WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                              H: int, W: int, C: int, stride: int = 1,
                              gelu_enable: bool = False, gpr: int = 1):
    """Hardware-looped depthwise 3x3/pad-1 conv — collapses h_out into ONE hardware loop.

    Same contract as conv2d_3x3_dw_pbi but interior rows use a single hardware loop
    with 3-row SRAM loads (general_reg_src) and 9 fixed strided tap scatters.
    Boundary rows (top/bottom) fall back to the existing PBI gather.
    """
    BLK = 64; K = 9 * BLK; n_blocks = C // BLK
    H_out = (H - 1) // stride + 1; W_out = (W - 1) // stride + 1
    TEMP = IM2COL_DRAM_ADDR + W_out * K * _BPE
    ROW_B = W * BLK * _BPE
    SRAM_R0 = 0; SRAM_R1 = ROW_B; SRAM_R2 = 2 * ROW_B
    SRAM_OT = 3 * ROW_B
    ZERO_SRAM = SRAM_OT + W_out * BLK * _BPE

    zero_dram = ue.get_params_dram_addr()
    ue.allocate_params_dram(BLK * _BPE)
    ue.dma_write(DMA_DEVICE_H2C, zero_dram, torch.zeros(BLK, dtype=torch.bfloat16), BLK * _BPE)
    ue.accelerator_memory_to_sram(zero_dram, ZERO_SRAM, BLK)

    for blk in range(n_blocks):
        c_off = blk * BLK
        W_ADDR = WEIGHT_DRAM_ADDR + blk * BLK * K * _BPE
        B_ADDR = BIAS_DRAM_ADDR + c_off * _BPE
        _pbi_zero_dram(ue, IM2COL_DRAM_ADDR, W_out * K)

        interior_first = 1
        if (H - 1) % stride == 0:
            interior_last = H_out - 2
        else:
            interior_last = H_out - 1
        n_interior = max(0, interior_last - interior_first + 1)

        if n_interior > 0:
            interior_first = 1
            ue.generate_instruction_add_set(dst_reg_idx=gpr, immediate_value=n_interior)
            h0m = interior_first - 1
            in0 = INPUT_DRAM_ADDR + (h0m * W * C + c_off) * _BPE
            out0 = OUTPUT_DRAM_ADDR + (interior_first * W_out * C + c_off) * _BPE
            ue.generate_instruction_add_set(dst_reg_idx=gpr + 1, immediate_value=ue_35bit_addr_shifter(in0))
            ue.generate_instruction_add_set(dst_reg_idx=gpr + 2, immediate_value=ue_35bit_addr_shifter(out0))
            ue.reset_inst_ptr_counter()
            ue._isa_reg_counter = gpr + 4
            ue.loop_start(loop_cnt=n_interior, gpr_loop_cnt=gpr)

            # Load 3 input rows into SRAM (gpr+1 = row h-1, all offsets positive)
            ue.accelerator_memory_to_sram(0, SRAM_R0, W * BLK, general_reg_src=gpr + 1)
            ue.generate_instruction_add_imm(src_reg_idx=gpr + 1, immediate_value=ue_35bit_addr_shifter(W * C * _BPE), dst_reg_idx=gpr + 3)
            ue.accelerator_memory_to_sram(0, SRAM_R1, W * BLK, general_reg_src=gpr + 3)
            ue.generate_instruction_add_imm(src_reg_idx=gpr + 1, immediate_value=ue_35bit_addr_shifter(2 * W * C * _BPE), dst_reg_idx=gpr + 3)
            ue.accelerator_memory_to_sram(0, SRAM_R2, W * BLK, general_reg_src=gpr + 3)

            # Column-boundary zero pixels (column 0 for dx=-1, column W-1 for dx=+1)
            for dy in (-1, 0, 1):
                ki = (dy + 1) * 3 + 0
                ue.sram_to_accelerator_memory(ZERO_SRAM, IM2COL_DRAM_ADDR + 0 * K * _BPE + ki * BLK * _BPE, BLK)
                ki = (dy + 1) * 3 + 2
                ue.sram_to_accelerator_memory(ZERO_SRAM, IM2COL_DRAM_ADDR + (W_out - 1) * K * _BPE + ki * BLK * _BPE, BLK)

            # 9 tap scatters
            for dy in (-1, 0, 1):
                sram_row = SRAM_R1 + dy * ROW_B
                for dx in (-1, 0, 1):
                    ki = (dy + 1) * 3 + (dx + 1)
                    w0 = 0 if dx >= 0 else 1
                    wl = W_out - 1 if dx <= 0 else W_out - 2
                    wv = wl - w0 + 1
                    if wv <= 0:
                        continue
                    ue.sram_to_accelerator_memory(
                        sram_row + max(0, dx) * BLK * _BPE,
                        IM2COL_DRAM_ADDR + w0 * K * _BPE + ki * BLK * _BPE,
                        wv * BLK,
                        stride_bytes_per_chunk=BLK * _BPE,
                        stride_jump_bytes=K * _BPE)

            # Matmul
            ue.generate_instruction_add_set(dst_reg_idx=gpr + 3, immediate_value=W_out)
            ue.matmat_mul_core(
                M=W_out, K=K, N=BLK,
                A_DRAM_ADDR=IM2COL_DRAM_ADDR, B_DRAM_ADDR=W_ADDR,
                OUTPUT_DRAM_ADDR=TEMP, C_DRAM_ADDR=B_ADDR, bias_mode="broadcast_N",
                gelu_enable=gelu_enable, gpr_M_reg=gpr + 3)

            # Scatter TEMP → output
            ue.accelerator_memory_to_sram(TEMP, SRAM_OT, W_out * BLK)
            ue.sram_to_accelerator_memory(
                SRAM_OT, 0, W_out * BLK,
                stride_bytes_per_chunk=BLK * _BPE,
                stride_jump_bytes=C * _BPE,
                general_reg_src=gpr + 2)

            # Advance bases
            ue.generate_instruction_add_imm(src_reg_idx=gpr + 1, immediate_value=ue_35bit_addr_shifter(W * C * _BPE), dst_reg_idx=gpr + 1)
            ue.generate_instruction_add_imm(src_reg_idx=gpr + 2, immediate_value=ue_35bit_addr_shifter(W_out * C * _BPE), dst_reg_idx=gpr + 2)

            body = ue.loop_end()
            assert body <= 256, f"dw_pbi_looped loop body {body} exceeds 256"

        # Boundary rows (top + bottom)
        boundary_rows = []
        if H_out >= 1:
            boundary_rows.append(0)
        if H_out >= 2:
            boundary_rows.append(H_out - 1)
        for h_out in sorted(set(boundary_rows)):
            _pbi_zero_dram(ue, IM2COL_DRAM_ADDR, W_out * K)
            _conv3x3_im2col_row_pbi(ue, INPUT_DRAM_ADDR, IM2COL_DRAM_ADDR, h_out,
                                    H, W, C, c_off, BLK, stride, gpr)
            ue.generate_instruction_add_set(dst_reg_idx=gpr, immediate_value=W_out)
            ue.matmat_mul_core(
                M=W_out, K=K, N=BLK,
                A_DRAM_ADDR=IM2COL_DRAM_ADDR, B_DRAM_ADDR=W_ADDR,
                OUTPUT_DRAM_ADDR=TEMP, C_DRAM_ADDR=B_ADDR, bias_mode="broadcast_N",
                gelu_enable=gelu_enable, gpr_M_reg=gpr)
            ue.accelerator_memory_to_sram(TEMP, 0, W_out * BLK)
            pbi_strided_copy(
                ue, gpr, src_base=TEMP,
                dst_base=OUTPUT_DRAM_ADDR + (h_out * W_out * C + c_off) * _BPE,
                count=W_out, copy_bytes=BLK * _BPE,
                src_stride=BLK * _BPE, dst_stride=C * _BPE)


def _window_dims(H: int, W: int, ws: int):
    pad_h = (ws - H % ws) % ws
    pad_w = (ws - W % ws) % ws
    nH, nW = (H + pad_h) // ws, (W + pad_w) // ws
    WIN_PAD = ((ws * ws + 63) // 64) * 64
    return nH, nW, WIN_PAD


def _window_row_span(wh: int, nW: int, full_w: int, rem_w: int, win_range):
    """Windows of window-row ``wh`` inside ``win_range=(w0, w1)`` (None = all).
    Returns (lo, n_full, has_rem): first column-window, how many FULL windows from lo, and
    whether the trailing partial window (column full_w) is included."""
    win_row = wh * nW
    w0, w1 = (0, win_row + nW) if win_range is None else win_range
    lo = max(w0 - win_row, 0)
    hi = min(w1 - win_row, nW)
    if lo >= hi:
        return lo, 0, False
    n_full = max(0, min(hi, full_w) - lo)
    has_rem = rem_w > 0 and lo <= full_w < hi
    return lo, n_full, has_rem


def window_partition_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                         H: int, W: int, C: int, ws: int, gpr: int = _PBI_GPR,
                         win_range: tuple | None = None):
    """(H*W, C) HWC -> (nH*nW, WIN_PAD, C) via PBI loops. Returns (nH, nW, WIN_PAD).
    ``win_range=(w0, w1)`` builds (and pre-zeros) only windows [w0, w1): one engine's share
    of a window-split region. The default is every window, exactly as before."""
    nH, nW, WIN_PAD = _window_dims(H, W, ws)
    cbe = C * _BPE
    full_w = W // ws
    rem_w = W - full_w * ws
    w0, w1 = (0, nH * nW) if win_range is None else win_range
    if w1 <= w0:
        return nH, nW, WIN_PAD
    _pbi_zero_dram(ue, OUTPUT_DRAM_ADDR + w0 * WIN_PAD * cbe, (w1 - w0) * WIN_PAD * C)
    for wh in range(nH):
        win_row = wh * nW
        lo, n_full, has_rem = _window_row_span(wh, nW, full_w, rem_w, win_range)
        if n_full == 0 and not has_rem:
            continue
        for dy in range(ws):
            src_h = wh * ws + dy
            if src_h >= H:
                continue
            row_src = INPUT_DRAM_ADDR + (src_h * W + lo * ws) * cbe
            row_dst = OUTPUT_DRAM_ADDR + ((win_row + lo) * WIN_PAD + dy * ws) * cbe
            if n_full >= 1:
                pbi_strided_copy(ue, gpr, src_base=row_src, dst_base=row_dst, count=n_full,
                                 copy_bytes=ws * cbe, src_stride=ws * cbe, dst_stride=WIN_PAD * cbe)
            if has_rem:
                src = INPUT_DRAM_ADDR + (src_h * W + full_w * ws) * cbe
                dst = OUTPUT_DRAM_ADDR + ((win_row + full_w) * WIN_PAD + dy * ws) * cbe
                pbi_strided_copy(ue, gpr, src_base=src, dst_base=dst, count=1,
                                 copy_bytes=rem_w * cbe, src_stride=rem_w * cbe, dst_stride=rem_w * cbe)
    return nH, nW, WIN_PAD


def window_reverse_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                       H: int, W: int, C: int, ws: int, nH: int, nW: int, WIN_PAD: int,
                       gpr: int = _PBI_GPR, win_range: tuple | None = None) -> None:
    """(nH*nW, WIN_PAD, C) -> (H*W, C). Inverse of window_partition_pbi (caller pre-zeros OUTPUT).
    ``win_range=(w0, w1)`` writes back only windows [w0, w1) (default: every window)."""
    cbe = C * _BPE
    full_w = W // ws
    rem_w = W - full_w * ws
    for wh in range(nH):
        win_row = wh * nW
        lo, n_full, has_rem = _window_row_span(wh, nW, full_w, rem_w, win_range)
        if n_full == 0 and not has_rem:
            continue
        for dy in range(ws):
            src_h = wh * ws + dy
            if src_h >= H:
                continue
            row_src = INPUT_DRAM_ADDR + ((win_row + lo) * WIN_PAD + dy * ws) * cbe
            row_dst = OUTPUT_DRAM_ADDR + (src_h * W + lo * ws) * cbe
            if n_full >= 1:
                pbi_strided_copy(ue, gpr, src_base=row_src, dst_base=row_dst, count=n_full,
                                 copy_bytes=ws * cbe, src_stride=WIN_PAD * cbe, dst_stride=ws * cbe)
            if has_rem:
                src = INPUT_DRAM_ADDR + ((win_row + full_w) * WIN_PAD + dy * ws) * cbe
                dst = OUTPUT_DRAM_ADDR + (src_h * W + full_w * ws) * cbe
                pbi_strided_copy(ue, gpr, src_base=src, dst_base=dst, count=1,
                                 copy_bytes=rem_w * cbe, src_stride=rem_w * cbe, dst_stride=rem_w * cbe)


def bf16_permute_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                     dim_0: int, dim_1: int, dim_2: int, gpr: int = _PBI_GPR,
                     d1_range: tuple | None = None) -> None:
    """(dim_0, dim_1, dim_2) -> (dim_1, dim_0, dim_2). Iterates the smaller of (dim_0,dim_1),
    PBI-counts the larger -> min(dim_0,dim_1) loops either orientation.

    ``d1_range=(i1_0, count)`` permutes only dim_1 indices [i1_0, i1_0+count) -- one engine's
    token rows of a (heads, tokens, hd) -> (tokens, heads, hd) merge. Only the dim_1 > dim_0
    orientation (one PBI loop per dim_0 index, counting dim_1) takes a range."""
    assert dim_2 % UE_VECTOR_SIZE == 0, f"dim_2={dim_2} must be a multiple of {UE_VECTOR_SIZE}"
    cb = dim_2 * _BPE
    if d1_range is not None:
        assert dim_1 > dim_0, "bf16_permute_pbi: d1_range needs dim_1 > dim_0"
        i1_0, count = d1_range
        if count <= 0:
            return
        for i0 in range(dim_0):
            pbi_strided_copy(ue, gpr, src_base=INPUT_DRAM_ADDR + (i0 * dim_1 + i1_0) * cb,
                             dst_base=OUTPUT_DRAM_ADDR + (i1_0 * dim_0 + i0) * cb, count=count,
                             copy_bytes=cb, src_stride=cb, dst_stride=dim_0 * cb)
        return
    if dim_1 <= dim_0:
        for i1 in range(dim_1):
            pbi_strided_copy(ue, gpr, src_base=INPUT_DRAM_ADDR + i1 * cb,
                             dst_base=OUTPUT_DRAM_ADDR + i1 * dim_0 * cb, count=dim_0,
                             copy_bytes=cb, src_stride=dim_1 * cb, dst_stride=cb)
    else:
        for i0 in range(dim_0):
            pbi_strided_copy(ue, gpr, src_base=INPUT_DRAM_ADDR + i0 * dim_1 * cb,
                             dst_base=OUTPUT_DRAM_ADDR + i0 * cb, count=dim_1,
                             copy_bytes=cb, src_stride=cb, dst_stride=dim_0 * cb)


def conv_transpose2d_2x2_pbi(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                             TEMP_DRAM_ADDR: int, WEIGHT_SLICES: list, BIAS_DRAM_ADDR: int,
                             H: int, W: int, C_in: int, C_out: int, gpr: int = _PBI_GPR) -> None:
    """ConvTranspose2d k=2 s=2: 4 slice matmuls (unchanged) + PBI scatter. OUTPUT pre-zeroed.
    Per (slice, input row): one pbi_strided_copy (src stride C_out, dst stride 2*C_out)."""
    cb = C_out * _BPE
    for s, (kh, kw) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        ue.matmat_mul_core(
            M=H * W, K=C_in, N=C_out,
            A_DRAM_ADDR=INPUT_DRAM_ADDR, B_DRAM_ADDR=WEIGHT_SLICES[s],
            OUTPUT_DRAM_ADDR=TEMP_DRAM_ADDR, C_DRAM_ADDR=BIAS_DRAM_ADDR,
            bias_mode="broadcast_N")
        for h_i in range(H):
            pbi_strided_copy(
                ue, gpr,
                src_base=TEMP_DRAM_ADDR + (h_i * W) * cb,
                dst_base=OUTPUT_DRAM_ADDR + ((2 * h_i + kh) * (2 * W) + kw) * cb,
                count=W, copy_bytes=cb, src_stride=cb, dst_stride=2 * cb)


def multihead_reshape_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int,
                            OUTPUT_DRAM_ADDR: int, TEMP_DRAM_ADDR: int,
                            seq_len: int, num_heads: int,
                            head_dim: int, head_dim_pad: int,
                            input_row_stride: int = None) -> None:
    """(seq_len, input_row_stride) → (num_heads, seq_len, head_dim_pad).
    input_row_stride defaults to num_heads*head_dim (packed); pass C_PAD when rows are wider."""
    if input_row_stride is None:
        input_row_stride = num_heads * head_dim
    if head_dim == head_dim_pad and input_row_stride == num_heads * head_dim:
        ue.bf16_permute_core(dim_0=seq_len, dim_1=num_heads, dim_2=head_dim,
                             INPUT_DRAM_ADDR=INPUT_DRAM_ADDR,
                             OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR)
    else:
        padded_dim = num_heads * head_dim_pad
        dram_zero_fill(ue, TEMP_DRAM_ADDR, seq_len * padded_dim)
        z_addr = ue.get_params_dram_addr()
        ue.allocate_params_dram(UE_VECTOR_SIZE * _BPE)
        ue.dma_write(DMA_DEVICE_H2C, z_addr,
                     torch.zeros(UE_VECTOR_SIZE, dtype=torch.bfloat16),
                     UE_VECTOR_SIZE * _BPE)
        for h in range(num_heads):
            for row in range(seq_len):
                src = INPUT_DRAM_ADDR + (row * input_row_stride + h * head_dim) * _BPE
                dst = TEMP_DRAM_ADDR + (row * padded_dim + h * head_dim_pad) * _BPE
                ue.accelerator_memory_to_sram(z_addr, 0x00000, UE_VECTOR_SIZE)
                ue.accelerator_memory_to_sram(src, 0x00000, head_dim)
                ue.sram_to_accelerator_memory(0x00000, dst, UE_VECTOR_SIZE)
        ue.bf16_permute_core(dim_0=seq_len, dim_1=num_heads, dim_2=head_dim_pad,
                             INPUT_DRAM_ADDR=TEMP_DRAM_ADDR,
                             OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR)


def multihead_merge_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int,
                          OUTPUT_DRAM_ADDR: int, TEMP_DRAM_ADDR: int,
                          seq_len: int, num_heads: int,
                          head_dim: int, head_dim_pad: int,
                          t0: int | None = None, n: int | None = None) -> None:
    """(num_heads, seq_len, head_dim_pad) → (seq_len, num_heads*head_dim).

    The pad lanes are dropped by a strided-read DMA (multihead_unpad_dma), not by
    the old (seq, heads*64) x (heads*64, heads*hd) selection matmul.

    ``t0``/``n`` merge only token rows [t0, t0+n): one engine's rows of a window-split
    region. That path calls the PBI permute directly (a worker engine is a plain
    UnifiedEngine without MobileSAM_UE's bf16_permute_core override)."""
    if t0 is not None:
        if n <= 0:
            return
        bf16_permute_pbi(ue, INPUT_DRAM_ADDR, TEMP_DRAM_ADDR, num_heads, seq_len,
                         head_dim_pad, d1_range=(t0, n))
        if head_dim == head_dim_pad:
            row = num_heads * head_dim
            dram_copy(ue, TEMP_DRAM_ADDR + t0 * row * _BPE, OUTPUT_DRAM_ADDR + t0 * row * _BPE,
                      n * row)
        else:
            multihead_unpad_dma(ue, TEMP_DRAM_ADDR, OUTPUT_DRAM_ADDR,
                                seq_len, num_heads, head_dim, head_dim_pad, t0=t0, n=n)
        return
    ue.bf16_permute_core(dim_0=num_heads, dim_1=seq_len, dim_2=head_dim_pad,
                         INPUT_DRAM_ADDR=INPUT_DRAM_ADDR,
                         OUTPUT_DRAM_ADDR=TEMP_DRAM_ADDR)
    if head_dim == head_dim_pad:
        total = seq_len * num_heads * head_dim
        dram_copy(ue, TEMP_DRAM_ADDR, OUTPUT_DRAM_ADDR, total)
    else:
        multihead_unpad_dma(ue, TEMP_DRAM_ADDR, OUTPUT_DRAM_ADDR,
                            seq_len, num_heads, head_dim, head_dim_pad)


def cross_attn_flash_single_head(ue: UnifiedEngine, head_dim: int,
                                  q_len: int, kv_len: int,
                                  Q_DRAM_ADDR: int, K_DRAM_ADDR: int,
                                  V_T_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                  SCORES_SCRATCH_ADDR: int,
                                  BIAS_DRAM_ADDR: int = None) -> None:
    assert q_len <= UE_FMAX_CONTEXT_SIZE
    assert head_dim % UE_VECTOR_SIZE == 0
    assert kv_len % UE_VECTOR_SIZE == 0
    K = head_dim
    N = kv_len
    N_chunk = min(N, (URAM_NEAR_FULL_ELEMENTS // K) // UE_VECTOR_SIZE * UE_VECTOR_SIZE)
    scores_sram = K * _BPE        # offset in URAM_A past the Q row
    for r in range(q_len):
        ue.accelerator_memory_to_sram(Q_DRAM_ADDR + r * K * _BPE, 0x00000, K)
        for j, n_take in ue.chunk_ranges(N, N_chunk):
            ue.accelerator_memory_to_sram(K_DRAM_ADDR + j * K * _BPE, 0x80000, n_take * K)
            ue.start_queue_for_bf16_matvec_operation(
                max_clear_en=1 if j == 0 else 0,
                fmax_context_addr=0,
                vector_sram_start_addr=0x00000,
                matrix_sram_start_addr=0x80000,
                output_sram_wb_addr=scores_sram + j * _BPE,
                K=K, N=n_take)
        ue.sram_to_accelerator_memory(scores_sram, SCORES_SCRATCH_ADDR + r * N * _BPE, N)
        if BIAS_DRAM_ADDR is not None:
            ue.accelerator_memory_to_sram(BIAS_DRAM_ADDR, 0x80000, N)
            ue.eltwise_add_core(scores_sram, 0x80000, scores_sram, N)
        ue.start_queue_for_bf16_softmax_operation(
            fmax_context_addr=0, vector_sram_start_addr=scores_sram,
            output_sram_wb_addr=scores_sram, N=N, epsilon=SOFTMAX_EPS)
        # P@V tile: load (v_take, N) of V^T into URAM_B. v_take*N must fit
        # URAM_NEAR_FULL_ELEMENTS. For kv_len=4096, head_dim=64 the whole
        # 64*4096=262144 overruns URAM (262080) into the scores region — tile
        # head_dim down (halving) until the V^T slab fits.
        v_chunk = head_dim
        while v_chunk * N > URAM_NEAR_FULL_ELEMENTS and v_chunk > 1:
            v_chunk //= 2
        out_sram = scores_sram + N * _BPE
        for v_col, v_take in ue.chunk_ranges(head_dim, v_chunk):
            ue.accelerator_memory_to_sram(
                V_T_DRAM_ADDR + v_col * N * _BPE, 0x80000, v_take * N)
            ue.start_queue_for_bf16_matvec_operation(
                max_clear_en=1 if v_col == 0 else 0,
                fmax_context_addr=1,
                vector_sram_start_addr=scores_sram,
                matrix_sram_start_addr=0x80000,
                output_sram_wb_addr=out_sram,
                K=N, N=v_take)
            ue.sram_to_accelerator_memory(
                out_sram, OUTPUT_DRAM_ADDR + r * head_dim * _BPE + v_col * _BPE, v_take)


def cross_attn_flash_single_head_pbi(ue: UnifiedEngine, head_dim: int,
                                     q_len: int, kv_len: int,
                                     Q_DRAM_ADDR: int, K_DRAM_ADDR: int,
                                     V_T_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                     gpr_loop: int,
                                     BIAS_DRAM_ADDR: int = None) -> None:
    """Hardware-loop version of cross_attn_flash_single_head for the i2t single-chunk
    case (kv_len fits one score chunk AND head_dim*kv_len fits one V slab — true for the
    decoder i2t: kv_len=64, head_dim=64). Emits the per-row body ONCE inside a PBI loop
    over q_len rows; only the Q-in and OUTPUT-out DRAM pointers advance (by head_dim*2).
    K / V^T / bias are window-shared (fixed addresses, reloaded each iter). Bit-exact with
    cross_attn_flash_single_head; collapses q_len unrolled row-bodies -> one body + loop.

    This is the unroll that dominated the decoder binary: i2t was 8 heads x 64 chunks x 64
    rows = 32768 inline row-bodies. With this it is 8 head-loops."""
    K = head_dim
    N = kv_len
    assert N % UE_VECTOR_SIZE == 0 and head_dim % UE_VECTOR_SIZE == 0
    assert N <= URAM_NEAR_FULL_ELEMENTS // K, \
        f"kv_len={N} needs >1 score chunk; PBI path is single-chunk only"
    assert head_dim * N <= URAM_NEAR_FULL_ELEMENTS, \
        f"head_dim*kv_len={head_dim*N} needs >1 V chunk; PBI path is single-chunk only"
    # NOTE: legacy caps q_len<=UE_FMAX_CONTEXT_SIZE for its batched scratch; this per-row
    # loop processes each row independently (max_clear_en per row) so q_len is unbounded.

    scores_sram = K * _BPE
    out_sram = scores_sram + N * _BPE
    gpr_qaddr = gpr_loop + 1   # runtime Q-row DRAM address (REG_REWRITE source)
    gpr_oaddr = gpr_loop + 2   # runtime OUT-row DRAM address
    row_stride = head_dim * _BPE

    # Per-row address advance uses register-computed addresses (general_reg_src) rather than
    # auto-advancing PBI pointers: the intervening fixed K/V/bias DMAs would otherwise bump
    # the PBI pointer descriptors and desync the row stride. We hold Q/OUT addresses in GPRs
    # and increment them explicitly each iteration — immune to the intervening DMAs.
    ue.generate_instruction_add_set(dst_reg_idx=gpr_loop, immediate_value=q_len)
    ue.generate_instruction_add_set(dst_reg_idx=gpr_qaddr,
                                    immediate_value=ue_35bit_addr_shifter(Q_DRAM_ADDR))
    ue.generate_instruction_add_set(dst_reg_idx=gpr_oaddr,
                                    immediate_value=ue_35bit_addr_shifter(OUTPUT_DRAM_ADDR))

    # loop_start allocates its counter register via alloc_isa_reg(); pin _isa_reg_counter
    # above our 3 GPRs so that allocation is the SAME register on every call. Without this,
    # 512 sequential calls each allocate a fresh register that eventually collides with
    # gpr_qaddr/gpr_oaddr -> corrupted addresses, NaN (only shows back-to-back, not isolated).
    ue.reset_inst_ptr_counter()
    ue._isa_reg_counter = gpr_loop + 3
    ue.loop_start(loop_cnt=q_len, gpr_loop_cnt=gpr_loop)
    # Q row [reg addr] -> URAM_A 0x00000
    ue.accelerator_memory_to_sram(
        accelerator_dram_address=0, sram_address=0x00000,
        element_size=head_dim, general_reg_src=gpr_qaddr)
    # K [fixed] -> URAM_B 0x80000 ; scores = Q @ K^T
    ue.accelerator_memory_to_sram(K_DRAM_ADDR, 0x80000, N * K)
    ue.start_queue_for_bf16_matvec_operation(
        max_clear_en=1, fmax_context_addr=0,
        vector_sram_start_addr=0x00000, matrix_sram_start_addr=0x80000,
        output_sram_wb_addr=scores_sram, K=K, N=N)
    if BIAS_DRAM_ADDR is not None:
        ue.accelerator_memory_to_sram(BIAS_DRAM_ADDR, 0x80000, N)
        ue.eltwise_add_core(scores_sram, 0x80000, scores_sram, N)
    ue.start_queue_for_bf16_softmax_operation(
        fmax_context_addr=0, vector_sram_start_addr=scores_sram,
        output_sram_wb_addr=scores_sram, N=N, epsilon=SOFTMAX_EPS)
    # V^T [fixed] -> URAM_B 0x80000 ; out = P @ V
    ue.accelerator_memory_to_sram(V_T_DRAM_ADDR, 0x80000, head_dim * N)
    ue.start_queue_for_bf16_matvec_operation(
        max_clear_en=1, fmax_context_addr=1,
        vector_sram_start_addr=scores_sram, matrix_sram_start_addr=0x80000,
        output_sram_wb_addr=out_sram, K=N, N=head_dim)
    # out row [reg addr]
    ue.sram_to_accelerator_memory(
        sram_address=out_sram, accelerator_dram_address=0,
        element_size=head_dim, general_reg_src=gpr_oaddr)
    # advance Q/OUT row addresses
    ue.generate_instruction_add_imm(gpr_qaddr, ue_35bit_addr_shifter(row_stride), gpr_qaddr)
    ue.generate_instruction_add_imm(gpr_oaddr, ue_35bit_addr_shifter(row_stride), gpr_oaddr)
    body = ue.loop_end()
    assert body <= 256, f"cross_attn_flash_single_head_pbi: loop body {body} exceeds 256"


def conv_transpose2d_2x2_dram(
    ue: UnifiedEngine,
    INPUT_DRAM_ADDR: int,
    OUTPUT_DRAM_ADDR: int,
    TEMP_DRAM_ADDR: int,
    WEIGHT_SLICES: list,   # list of 4 DRAM addrs: [(kh=0,kw=0),(kh=0,kw=1),(kh=1,kw=0),(kh=1,kw=1)]
    BIAS_DRAM_ADDR: int,
    H: int, W: int,
    C_in: int, C_out: int,
) -> None:
    """ConvTranspose2d kernel=2 stride=2, no padding, no overlap.

    Input:  (H*W, C_in)     stored row-major in INPUT_DRAM_ADDR
    Output: (2H*2W, C_out)  stored row-major in OUTPUT_DRAM_ADDR (must be pre-zeroed)
    TEMP:   (H*W, C_out)    scratch for per-slice matmul output

    C_out must already be padded to a multiple of 64 at the call site.
    Each of the 4 weight slices is (C_out, C_in) in DRAM.
    Bias (C_out,) is added in every slice matmul; since stride=kernel=2 each output pixel
    receives exactly one slice contribution, so bias is applied exactly once per pixel.
    """
    # --- PBI delegation (legacy body below retained but unreachable) ---
    if getattr(ue, "_dec_pbi_convt", True):
        return conv_transpose2d_2x2_pbi(ue, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, TEMP_DRAM_ADDR,
                                        WEIGHT_SLICES, BIAS_DRAM_ADDR, H, W, C_in, C_out)
    for s, (kh, kw) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        ue.matmat_mul_core(
            M=H * W, K=C_in, N=C_out,
            A_DRAM_ADDR=INPUT_DRAM_ADDR,
            B_DRAM_ADDR=WEIGHT_SLICES[s],
            OUTPUT_DRAM_ADDR=TEMP_DRAM_ADDR,
            C_DRAM_ADDR=BIAS_DRAM_ADDR,
            bias_mode="broadcast_N",
        )
        for i in range(H * W):
            h_i, w_i = i // W, i % W
            src     = TEMP_DRAM_ADDR + i * C_out * _BPE
            out_row = (2 * h_i + kh) * (2 * W) + (2 * w_i + kw)
            dst     = OUTPUT_DRAM_ADDR + out_row * C_out * _BPE
            ue.accelerator_memory_to_sram(src, 0x00000, C_out)
            ue.sram_to_accelerator_memory(0x00000, dst, C_out)

def conv2d_1x1_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                    WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                    H: int, W: int, C_in: int, C_out: int,
                    gelu_enable: bool = False, gpr_M_reg: int | None = None) -> None:
    """Conv2d(kernel=1) = matmul. HWC layout. Weight (C_out, C_in)."""
    ue.matmat_mul_core(
        M=H * W, K=C_in, N=C_out,
        A_DRAM_ADDR=INPUT_DRAM_ADDR, B_DRAM_ADDR=WEIGHT_DRAM_ADDR,
        OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
        C_DRAM_ADDR=BIAS_DRAM_ADDR, bias_mode="broadcast_N",
        gelu_enable=gelu_enable, gpr_M_reg=gpr_M_reg)


def conv2d_3x3_stride1_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                             IM2COL_DRAM_ADDR: int, WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                             ZERO_PAD_DRAM_ADDR: int,
                             H: int, W: int, C_in: int, C_out: int,
                             gelu_enable: bool = False, h_range: tuple | None = None) -> None:
    """Conv2d(kernel=3, stride=1, pad=1) via row-by-row im2col + matmul. HWC layout.
    Weight pre-reshaped (C_out, 9*C_in). C_in and C_out multiples of 64.
    IM2COL_DRAM needs W*9*C_in elements (reused per row).
    """
    # --- PBI delegation (legacy body below retained but unreachable) ---
    if getattr(ue, "_enc_pbi_conv", True):
        return conv2d_3x3_pbi(ue, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, IM2COL_DRAM_ADDR,
                              WEIGHT_DRAM_ADDR, BIAS_DRAM_ADDR, H, W, C_in, C_out,
                              stride=1, gelu_enable=gelu_enable, h_range=h_range)
    assert h_range is None, "h_range needs the PBI conv path (ENC_PBI_CONV=1)"
    K = 9 * C_in
    W_CHUNK = max(1, URAM_NEAR_FULL_ELEMENTS // K)
    for h in range(H):
        for w_start in range(0, W, W_CHUNK):
            w_end = min(w_start + W_CHUNK, W)
            w_count = w_end - w_start
            sram_off = 0
            for w in range(w_start, w_end):
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        nh, nw = h + dy, w + dx
                        patch_sram = sram_off + ((dy + 1) * 3 + (dx + 1)) * C_in * _BPE
                        if 0 <= nh < H and 0 <= nw < W:
                            ue.accelerator_memory_to_sram(
                                INPUT_DRAM_ADDR + (nh * W + nw) * C_in * _BPE,
                                patch_sram, C_in)
                        else:
                            ue.accelerator_memory_to_sram(ZERO_PAD_DRAM_ADDR, patch_sram, C_in)
                sram_off += K * _BPE
            ue.sram_to_accelerator_memory(0x00000, IM2COL_DRAM_ADDR, w_count * K)
            ue.matmat_mul_core(
                M=w_count, K=K, N=C_out,
                A_DRAM_ADDR=IM2COL_DRAM_ADDR,
                B_DRAM_ADDR=WEIGHT_DRAM_ADDR,
                OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR + (h * W + w_start) * C_out * _BPE,
                C_DRAM_ADDR=BIAS_DRAM_ADDR, bias_mode="broadcast_N",
                gelu_enable=gelu_enable)


def conv2d_3x3_stride2_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                             IM2COL_DRAM_ADDR: int, WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                             ZERO_PAD_DRAM_ADDR: int,
                             H_in: int, W_in: int, C_in: int, C_out: int,
                             gelu_enable: bool = False, h_range: tuple | None = None) -> None:
    """Conv2d(kernel=3, stride=2, pad=1) via row-by-row im2col + matmul. HWC layout.
    Weight pre-reshaped (C_out, 9*C_in). C_in and C_out multiples of 64.
    IM2COL_DRAM needs W_out*9*C_in elements (reused per row).
    """
    # --- PBI delegation (legacy body below retained but unreachable) ---
    if getattr(ue, "_enc_pbi_conv", True):
        return conv2d_3x3_pbi(ue, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, IM2COL_DRAM_ADDR,
                              WEIGHT_DRAM_ADDR, BIAS_DRAM_ADDR, H_in, W_in, C_in, C_out,
                              stride=2, gelu_enable=gelu_enable, h_range=h_range)
    assert h_range is None, "h_range needs the PBI conv path (ENC_PBI_CONV=1)"
    K = 9 * C_in
    H_out = (H_in - 1) // 2 + 1
    W_out = (W_in - 1) // 2 + 1
    W_CHUNK = max(1, URAM_NEAR_FULL_ELEMENTS // K)
    for h_out in range(H_out):
        h_in = h_out * 2
        for w_start in range(0, W_out, W_CHUNK):
            w_end = min(w_start + W_CHUNK, W_out)
            w_count = w_end - w_start
            sram_off = 0
            for w_out in range(w_start, w_end):
                w_in = w_out * 2
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        nh, nw = h_in + dy, w_in + dx
                        patch_sram = sram_off + ((dy + 1) * 3 + (dx + 1)) * C_in * _BPE
                        if 0 <= nh < H_in and 0 <= nw < W_in:
                            ue.accelerator_memory_to_sram(
                                INPUT_DRAM_ADDR + (nh * W_in + nw) * C_in * _BPE,
                                patch_sram, C_in)
                        else:
                            ue.accelerator_memory_to_sram(ZERO_PAD_DRAM_ADDR, patch_sram, C_in)
                sram_off += K * _BPE
            ue.sram_to_accelerator_memory(0x00000, IM2COL_DRAM_ADDR, w_count * K)
            ue.matmat_mul_core(
                M=w_count, K=K, N=C_out,
                A_DRAM_ADDR=IM2COL_DRAM_ADDR,
                B_DRAM_ADDR=WEIGHT_DRAM_ADDR,
                OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR + (h_out * W_out + w_start) * C_out * _BPE,
                C_DRAM_ADDR=BIAS_DRAM_ADDR, bias_mode="broadcast_N",
                gelu_enable=gelu_enable)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BIN_DIR = os.path.join(SCRIPT_DIR, "mobilesam_bin")
WEIGHTS = os.path.join(BIN_DIR, "mobile_sam.pt")
MOBILESAM_ARTIFACT_VERSION = 3  # 3: LayerNorm/softmax epsilon; 2: dynamic LayerNorm row-count + persistent operands

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

DEC_DIM     = 256          # token embed dim
DEC_HEADS   = 8            # attention heads
DEC_SA_HD   = 32           # self-attn head_dim  (internal_dim=256 / heads=8)
DEC_CA_HD   = 16           # cross-attn head_dim (internal_dim=128 / heads=8)
DEC_HD_PAD  = 64           # all head_dims padded to this (= UE_VECTOR_SIZE)
DEC_MLP_DIM = 2048         # MLP hidden dim (256 * 8)
DEC_LAYERS  = 2            # TwoWayTransformer layers
IMG_H = IMG_W = 64         # image feature map spatial size
GA          = IMG_H * IMG_W  # 4096 image tokens
NT          = 7            # 1 iou + 4 mask + 2 sparse (point + not-a-point pad)
NT_PAD      = 64           # token seq padded to multiple of UE_VECTOR_SIZE
BPE         = 2            # bytes per bf16 element

# Norm epsilons, from the official mobile_sam source the CPU oracles run
# (mobile_sam/modeling/{tiny_vit_sam,transformer,common}.py):
#   TinyViT attn.norm / mlp.norm and TwoWayTransformer norm1..4 / norm_final_attn:
#   nn.LayerNorm -> torch default eps 1e-5; neck and output_upscaling LayerNorm2d: eps=1e-6.
LN_EPS      = 1e-5
LN2D_EPS    = 1e-6
SOFTMAX_EPS = 1e-10         # 1/(eps + sum exp) on the LALU softmax

# Scale corrections: hw attention uses 1/sqrt(DEC_HD_PAD=64), but true scale is
# 1/sqrt(DEC_SA_HD=32) and 1/sqrt(DEC_CA_HD=16) respectively.
# Pre-multiply Q by this factor before calling flash_attention functions.
SA_SCALE_CORRECTION = math.sqrt(DEC_HD_PAD) / math.sqrt(DEC_SA_HD)  # sqrt(2)
CA_SCALE_CORRECTION = 1.0 / math.sqrt(DEC_CA_HD)  # 0.25 — raw matvec kernel, no internal sqrt scaling

ROW_CHUNK = UE_FMAX_CONTEXT_SIZE   # 64  (FMAX context depth for i2t chunking)

# ---------------------------------------------------------------------------
# Image encoder constants
# ---------------------------------------------------------------------------

ENC_IN_H = ENC_IN_W = 1024   # raw input image spatial size
ENC_C0   = 64                 # patch_embed output channels (real)
ENC_C0P  = 64                 # already 64-aligned, no extra padding needed
ENC_S0_H = ENC_S0_W = 256    # patch_embed output spatial (1024 / 2 / 2)

# C_in=3 padded to 64 for SRAM row alignment
ENC_CIN_PAD = 64
ENC_S0_C_EXP = 256   # Stage 0 MBConv expand dim (64 * 4)

# PatchMerging 0→1 and Stage 1 constants
ENC_S1_H = ENC_S1_W = 128   # spatial after PM 0→1
ENC_S1_C = 128               # channels after PM 0→1 (2 blocks of 64)
ENC_S1_WS       = 7          # window size
ENC_S1_PAD      = (ENC_S1_WS - ENC_S1_H % ENC_S1_WS) % ENC_S1_WS   # 5
ENC_S1_PH       = ENC_S1_H + ENC_S1_PAD   # 133
ENC_S1_NH       = ENC_S1_NW = ENC_S1_PH // ENC_S1_WS  # 19
ENC_S1_NWIN     = ENC_S1_NH * ENC_S1_NW   # 361
ENC_S1_WIN_REAL = ENC_S1_WS * ENC_S1_WS   # 49
ENC_S1_WIN_PAD  = 64
ENC_S1_HEADS    = 4
ENC_S1_HEAD_DIM = 32
ENC_S1_HEAD_PAD = 64
ENC_S1_MLP_HID  = 512

# PatchMerging 1→2 and Stage 2 constants
ENC_S2_H = ENC_S2_W = 64    # spatial after PM 1→2
ENC_S2_C = 160               # true channel count
ENC_S2_C_PAD = 192           # padded to next multiple of 64 (3×64)
ENC_S2_WS       = 14         # window size
ENC_S2_PAD      = (ENC_S2_WS - ENC_S2_H % ENC_S2_WS) % ENC_S2_WS   # 6
ENC_S2_PH       = ENC_S2_H + ENC_S2_PAD
ENC_S2_NH       = ENC_S2_NW = ENC_S2_PH // ENC_S2_WS
ENC_S2_NWIN     = ENC_S2_NH * ENC_S2_NW
ENC_S2_WIN_REAL = ENC_S2_WS * ENC_S2_WS   # 196
ENC_S2_WIN_PAD  = 256                      # next multiple of 64 ≥ 196
ENC_S2_HEADS    = 5
ENC_S2_HEAD_DIM = 32
ENC_S2_HEAD_PAD = 64
ENC_S2_MLP_HID  = 640

# PatchMerging 2→3 and Stage 3 constants
# PM23: stride=1, spatial stays 64×64, C: 160→320
ENC_S3_H = ENC_S3_W = 64    # spatial (unchanged by PM23 stride=1)
ENC_S3_C = 320               # 5×64, no padding needed
ENC_S3_WS       = 7
ENC_S3_PAD      = (ENC_S3_WS - ENC_S3_H % ENC_S3_WS) % ENC_S3_WS   # (7 - 64%7)%7 = 6
ENC_S3_PH       = ENC_S3_H + ENC_S3_PAD    # 70
ENC_S3_NH       = ENC_S3_NW = ENC_S3_PH // ENC_S3_WS   # 10
ENC_S3_NWIN     = ENC_S3_NH * ENC_S3_NW    # 100
ENC_S3_WIN_REAL = ENC_S3_WS * ENC_S3_WS    # 49
ENC_S3_WIN_PAD  = 64                        # next multiple of 64 ≥ 49
ENC_S3_HEADS    = 10
ENC_S3_HEAD_DIM = 32
ENC_S3_HEAD_PAD = 64
ENC_S3_MLP_HID  = 1280










# ---------------------------------------------------------------------------
# HW class
# ---------------------------------------------------------------------------

class MobileSAM_UE(UnifiedEngine):
    """MobileSAM mask decoder on the Unified Engine FPGA accelerator.

    Separation of compile and execute:
        prog = ue.compile_decoder()
        masks_hw, iou_hw = ue.run_decoder(prog, tokens_t, image_emb_t, image_pe_t, dense_t)

    Inputs (all bf16, batch=1):
        tokens_t    : (NT_PAD, 256) — pre-assembled token sequence (iou+mask+sparse), padded
        image_emb_t : (4096, 256)   — image embedding (H*W, C) HWC layout
        image_pe_t  : (4096, 256)   — image positional encoding
        dense_t     : (4096, 256)   — dense prompt (no_mask_embed broadcast)
    """

    # Single-engine map (the 1-engine program and every program image use exactly this).
    # Under --engines N > 1 the whole map shifts up past the engines' private windows.
    PARAMS_BASE = user_dma_core.DRAM_START_ADDR      # 0x80000000
    TENSOR_BASE = user_dma_core.DRAM_ACTIVATION_ADDR  # 0xB0000000
    PROGRAM_BASE = 0xE0000000
    MODEL_MAP_BYTES = 2 << 30                         # 0x80000000..0x100000000
    # Per-worker private window (512 MiB, model_multicore_layout): [ params | ISA | tensors ].
    # Worker params hold only the zero sources the PBI zero-fills allocate (a few MB); the ISA
    # slice holds that worker's encoder stream (~1/N of the encoder); the tensor slice holds
    # its private im2col / flash scratch (~14 MB) and the flash staging windows (~9 MB).
    WORKER_ISA_BYTES = 128 << 20
    WORKER_TENSOR_BYTES = 64 << 20

    def __init__(self, checkpoint_path: str, engines: int = 1):
        # Tensor region is ~700 MB (base 0xB0000000; the head-padded Q/K/V projection
        # buffers added ~42 MB on top of the old ~0xD7602780 end). Programs MUST sit above
        # the true tensor end: an earlier 0xD3000000 base put tensors ON TOP of the program
        # stream, which corrupted instructions at execute time (decoder PC into garbage,
        # IOU=0), and 0xD8000000 did the same once the buffers grew (S1B1 drift, S2B0 NaN).
        # compile_encoder asserts the two regions do not overlap. Programs (~55 MB) end
        # ~0xE3800000, well within 4 GB. MobileSAM_UE_Run MUST use the same base.
        assert engines >= 1, f"engines must be >= 1, got {engines}"
        self.NE = engines
        self._shard_active = False      # True only while compile_encoder emits the N-engine streams
        self.enc_worker_progs = []
        self._flags_cleared = False
        if engines == 1:
            super().__init__(program_dram_base=self.PROGRAM_BASE)
            windows = None
        else:
            # Multi-engine map: one 512 MiB private window per engine from address 0, then the
            # model's own 2 GiB map, shifted as a whole so every offset inside it is unchanged
            # (params, then tensors at +0x30000000, then programs at +0x60000000).
            windows, model_base = model_multicore_layout(engines, model_bytes=self.MODEL_MAP_BYTES)
            shift = model_base - self.PARAMS_BASE
            super().__init__(params_dram_base=self.PARAMS_BASE + shift,
                             tensor_dram_base=self.TENSOR_BASE + shift,
                             program_dram_base=self.PROGRAM_BASE + shift)
        self._model_end = self._params_dram_base + self.MODEL_MAP_BYTES
        # Scheduler BEFORE any upload: building the worker engines runs a DRAM self-test that
        # writes 16 KB at DRAM_START_ADDR (the scheduler guards it, and nothing of ours is in
        # DRAM yet either way). --engines 1 builds nothing: every helper below passes through.
        self.arena = None
        self.sched = None
        if engines > 1:
            self.arena = PrivateArena(engines, windows=windows,
                                      isa_bytes=self.WORKER_ISA_BYTES,
                                      tensor_bytes=self.WORKER_TENSOR_BYTES)
            self.sched = MultiEngineScheduler(
                self, num_engines=engines, arena=self.arena,
                allow_unaligned_rows=True, handshake="four_phase",
                region_rendezvous="master_worker", allow_more_than_two_engines=True)
            for _i, _w in enumerate(self.arena.regions):
                # Every private window must sit below the shared model map.
                assert _w.base + self.arena.stride <= self._params_dram_base, (
                    f"engine {_i} window 0x{_w.base:X} overlaps the model map at "
                    f"0x{self._params_dram_base:X}")
            _original_print(self.arena.describe())
            _original_print(f"  [layout] model map 0x{self._params_dram_base:X} (params) / "
                            f"0x{self._tensor_dram_base:X} (tensors) / "
                            f"0x{self._program_dram_base:X} (programs) .. 0x{self._model_end:X}")
        # No explicit init_unified_engine(): like every other model, construction
        # alone is enough (it skips the register dump, the destructive 16 KB DRAM
        # self-test and the hard-coded HW-version assert).
        sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.weight_init(sd)
        self._enc_init(sd)
        # Persistent operands for every dynamic encoder LayerNorm width. The
        # synced core expects gpr_M_reg to hold the actual row count and consumes
        # the mean's 1/N vector explicitly.
        _ln_widths = (ENC_S1_C, ENC_S2_C_PAD, ENC_S3_C, 256)
        self.LN_ZEROS_ADDRS = {
            n: self._alloc_param(torch.zeros(n, dtype=torch.bfloat16))
            for n in _ln_widths
        }
        self.LN_INV_N_ADDRS = {
            n: self._alloc_param(torch.full((n,), 1.0 / n, dtype=torch.bfloat16))
            for n in _ln_widths
        }
        del sd
        self.tensor_init()
        if self.sched is not None:
            self._register_per_engine()

    # ------------------------------------------------------------------
    # Multi-engine plumbing (--engines N). With N == 1 none of it emits anything:
    # _region() calls the body once on this engine with the full ranges, which is
    # exactly the original single-engine stream.
    # ------------------------------------------------------------------

    def _per_engine_scratch(self) -> list:
        """(name, primary address, bytes) of every encoder buffer a kernel WRITES as scratch
        inside a sharded region. Each engine needs its own copy: the conv im2col rows (+ the
        depthwise TEMP strip after them) and the flash-attention scratch. Sizes are the
        primary's own allocation sizes (_enc_init), so a worker copy is never smaller."""
        lc = max(1, URAM_NEAR_FULL_ELEMENTS // (9 * 64 + 64))
        dw = (lc * 9 * 64 + lc * 64) * _BPE
        neck = max(1, URAM_NEAR_FULL_ELEMENTS // (9 * 256)) * 9 * 256 * _BPE

        def fscr(nwin, hp, wpad):
            return nwin * (hp * wpad + wpad * wpad) * _BPE
        return [
            ("pe_im2col", self.PE_IM2COL,
             max(ENC_IN_W // 2, ENC_IN_W // 4) * 9 * max(ENC_CIN_PAD, ENC_C0P) * _BPE),
            ("s0_im2col", self.S0_IM2COL, dw),
            ("pm01_im2col", self.PM01_IM2COL_DRAM, dw),
            ("s1_lc_im2col", self.S1_LC_IM2COL, dw),
            ("pm12_im2col", self.PM12_IM2COL_DRAM, dw),
            ("s2_lc_im2col", self.S2_LC_IM2COL, dw),
            ("pm23_im2col", self.PM23_IM2COL_DRAM, dw),
            ("s3_lc_im2col", self.S3_LC_IM2COL, dw),
            ("neck_im2col", self.NECK_IM2COL_DRAM, neck),
            ("s1_fscr", self.S1_FLASH_SCRATCH, fscr(ENC_S1_NWIN, ENC_S1_HEAD_PAD, ENC_S1_WIN_PAD)),
            ("s2_fscr", self.S2_FLASH_SCRATCH, fscr(ENC_S2_NWIN, ENC_S2_HEAD_PAD, ENC_S2_WIN_PAD)),
            ("s3_fscr", self.S3_FLASH_SCRATCH, fscr(ENC_S3_NWIN, ENC_S3_HEAD_PAD, ENC_S3_WIN_PAD)),
        ]

    def _register_per_engine(self) -> None:
        """Private zero-filled copies of the written scratch for every worker (the primary
        keeps the model's buffers). Fresh HBM reads as NaN and kernels over-read into slack,
        so the copies are zeroed exactly like the model's own."""
        for name, addr, nbytes in self._per_engine_scratch():
            self.sched.register_per_engine(
                name, addr, nbytes, init_tensor=torch.zeros(nbytes // _BPE, dtype=torch.bfloat16))

    def _pe(self, name: str, addr: int, e: int) -> int:
        """Engine e's copy of a per-engine scratch buffer (the model's own address at N == 1)."""
        return self.sched.per_engine_addr(name, e) if self._shard_active else addr

    def _ne(self) -> int:
        """Engines taking part in the stream being emitted (1 outside compile_encoder:
        --debug-encode stepping, the decoder)."""
        return self.NE if self._shard_active else 1

    def _part(self, n: int, e: int) -> tuple:
        """Engine e's contiguous share (start, count) of n items, balanced to within one item.
        Every caller splits whole spatial rows or whole attention windows, so every row count
        it produces is a multiple of 64 matrix rows."""
        ne = self._ne()
        base, rem = divmod(n, ne)
        return e * base + min(e, rem), base + (1 if e < rem else 0)

    def _region(self, body, join: bool = True) -> None:
        """Replay ``body(ue, e)`` once per engine inside one master/worker round.

        The body emits on the engine it is handed (never ``self``), picks its own share with
        _part(), and reads weights / shared tables at their model addresses. ``join=True`` is
        a full fence: nothing after it runs until every engine finished the body. Engines with
        an empty share still take part in the round. At N == 1 (or outside compile_encoder)
        the body runs once on this engine with the full range: no extra instruction."""
        if not self._shard_active:
            body(self, 0)
            return
        self.sched.sharded_region(64 * self.NE,
                                  lambda ctx: body(ctx.unsafe_ue, ctx.engine_idx), join=join)

    # ------------------------------------------------------------------
    # DRAM helpers
    # ------------------------------------------------------------------

    def _alloc_param(self, tensor: torch.Tensor) -> int:
        t = tensor.to(torch.bfloat16).contiguous()
        addr = self.get_params_dram_addr()
        self.allocate_params_dram(t.numel() * BPE)
        self.dma_to_accelerator_memory(addr, t)
        return addr

    def _alloc_tensor(self, n_elements: int) -> int:
        return self.allocate_tensor_dram(n_elements * BPE)

    # ------------------------------------------------------------------
    # PBI overrides of core reshape/transpose ops (verified bit-exact in
    # user_hw_test.py). Subclass-level so every call site — decoder reshapes
    # AND the shared multihead_reshape/merge helpers — gets the hardware-loop
    # path with zero call-site changes.
    # ------------------------------------------------------------------
    def bf16_permute_core(self, dim_0: int, dim_1: int, dim_2: int,
                          INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int) -> None:
        if getattr(self, "_dec_pbi_reshape", True):
            bf16_permute_pbi(self, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, dim_0, dim_1, dim_2)
        else:
            super().bf16_permute_core(dim_0, dim_1, dim_2, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR)

    # bf16_transpose_core is inherited: the retired use_pbi=True fixed-shape PBI transpose was
    # removed from the base (only the static legacy path and a runtime-dynamic PBI path remain).
    # The legacy static transpose is bit-exact with the old PBI one, and it is the only safe choice
    # for the V^T transpose now emitted inside the replayed flash subroutine (a PBI transpose there
    # risks the back-to-back pointer-state wedge documented in flash_attention_batched_pbi).

    # ------------------------------------------------------------------
    # Weight init
    # ------------------------------------------------------------------

    def weight_init(self, sd: dict) -> None:
        md = "mask_decoder."
        self._sd = sd   # kept for --debug-decode CPU cross-checks (_dec_cpu_verify)

        # ---- Per-layer transformer weights (2 layers) ----
        self.dec_layer_weights = []
        for i in range(DEC_LAYERS):
            lp = md + f"transformer.layers.{i}."
            lw = {}

            # Self-attention: internal_dim=256, head_dim=32. Weights stay COMPACT
            # (256 rows); the projection matmul's strip write-back pads each head
            # 32 -> 64 on the way out (see _dec_proj_strip).
            for proj in ("q", "k", "v"):
                lw[f'sa_{proj}_w'] = self._alloc_param(
                    sd[lp + f"self_attn.{proj}_proj.weight"].to(torch.bfloat16))  # (256, 256)
                lw[f'sa_{proj}_b'] = self._alloc_param(
                    sd[lp + f"self_attn.{proj}_proj.bias"].to(torch.bfloat16))    # (256,)
            lw['sa_out_w'] = self._alloc_param(
                sd[lp + "self_attn.out_proj.weight"].to(torch.bfloat16))   # (256, 256)
            lw['sa_out_b'] = self._alloc_param(
                sd[lp + "self_attn.out_proj.bias"].to(torch.bfloat16))

            # Cross-attn t2i: internal_dim=128, head_dim=16. Compact (128 rows);
            # strip write-back pads 16 -> 64 per head.
            for proj in ("q", "k", "v"):
                lw[f't2i_{proj}_w'] = self._alloc_param(
                    sd[lp + f"cross_attn_token_to_image.{proj}_proj.weight"].to(torch.bfloat16))
                lw[f't2i_{proj}_b'] = self._alloc_param(
                    sd[lp + f"cross_attn_token_to_image.{proj}_proj.bias"].to(torch.bfloat16))
            lw['t2i_out_w'] = self._alloc_param(
                sd[lp + "cross_attn_token_to_image.out_proj.weight"].to(torch.bfloat16))
            lw['t2i_out_b'] = self._alloc_param(
                sd[lp + "cross_attn_token_to_image.out_proj.bias"].to(torch.bfloat16))

            # Cross-attn i2t: same dims as t2i, compact.
            for proj in ("q", "k", "v"):
                lw[f'i2t_{proj}_w'] = self._alloc_param(
                    sd[lp + f"cross_attn_image_to_token.{proj}_proj.weight"].to(torch.bfloat16))
                lw[f'i2t_{proj}_b'] = self._alloc_param(
                    sd[lp + f"cross_attn_image_to_token.{proj}_proj.bias"].to(torch.bfloat16))
            lw['i2t_out_w'] = self._alloc_param(
                sd[lp + "cross_attn_image_to_token.out_proj.weight"].to(torch.bfloat16))
            lw['i2t_out_b'] = self._alloc_param(
                sd[lp + "cross_attn_image_to_token.out_proj.bias"].to(torch.bfloat16))

            # Layer norms
            for n in range(1, 5):
                lw[f'norm{n}_w'] = self._alloc_param(
                    sd[lp + f"norm{n}.weight"].to(torch.bfloat16))
                lw[f'norm{n}_b'] = self._alloc_param(
                    sd[lp + f"norm{n}.bias"].to(torch.bfloat16))

            # MLP (lin1: 256→2048 + RELU, lin2: 2048→256)
            lw['mlp_lin1_w'] = self._alloc_param(
                sd[lp + "mlp.lin1.weight"].to(torch.bfloat16))   # (2048, 256)
            lw['mlp_lin1_b'] = self._alloc_param(
                sd[lp + "mlp.lin1.bias"].to(torch.bfloat16))
            lw['mlp_lin2_w'] = self._alloc_param(
                sd[lp + "mlp.lin2.weight"].to(torch.bfloat16))   # (256, 2048)
            lw['mlp_lin2_b'] = self._alloc_param(
                sd[lp + "mlp.lin2.bias"].to(torch.bfloat16))

            self.dec_layer_weights.append(lw)

        # ---- Final cross-attn (t2i) + norm_final_attn ----
        fp = md + "transformer.final_attn_token_to_image."
        # Final token-to-image attention: compact (128-row) Q/K/V like the per-layer
        # cross-attn weights -- it goes through the same _cross_attn_t2i strip projection.
        self.dec_final_attn = {}
        for proj in ("q", "k", "v"):
            self.dec_final_attn[f'{proj}_w'] = self._alloc_param(
                sd[fp + f"{proj}_proj.weight"].to(torch.bfloat16))   # (128, 256)
            self.dec_final_attn[f'{proj}_b'] = self._alloc_param(
                sd[fp + f"{proj}_proj.bias"].to(torch.bfloat16))     # (128,)
        self.dec_final_attn['out_w'] = self._alloc_param(
            sd[fp + "out_proj.weight"].to(torch.bfloat16))
        self.dec_final_attn['out_b'] = self._alloc_param(
            sd[fp + "out_proj.bias"].to(torch.bfloat16))
        nfa = md + "transformer.norm_final_attn."
        self.dec_final_norm = {
            'w': self._alloc_param(sd[nfa + "weight"].to(torch.bfloat16)),
            'b': self._alloc_param(sd[nfa + "bias"].to(torch.bfloat16)),
        }

        # ---- Attention biases (padding masks) ----
        # Self-attn: mask padded kv positions [NT:NT_PAD] with -inf
        sa_bias = torch.zeros(DEC_HEADS, NT_PAD, NT_PAD, dtype=torch.bfloat16)
        sa_bias[:, :, NT:] = float('-inf')
        self.DEC_SA_BIAS = self._alloc_param(sa_bias.reshape(-1))

        # i2t: per-row 1-D kv mask applied inside cross_attn_flash_single_head
        # masks padded token positions [NT:NT_PAD] in kv dim
        i2t_kv_mask = torch.zeros(NT_PAD, dtype=torch.bfloat16)
        i2t_kv_mask[NT:] = float('-inf')
        self.DEC_I2T_KV_MASK = self._alloc_param(i2t_kv_mask)

        # ---- Output upscaling ----
        # ConvTranspose2d(256→64, kernel=2, stride=2): weight (256, 64, 2, 2)
        # Decomposed into 4 sub-weights (C_out=64, C_in=256) for conv_transpose2d_2x2_dram
        w_up0 = sd[md + "output_upscaling.0.weight"].to(torch.bfloat16)  # (256, 64, 2, 2)
        self.DEC_UP0_W = []
        for ky in range(2):
            for kx in range(2):
                self.DEC_UP0_W.append(
                    self._alloc_param(w_up0[:, :, ky, kx].T.contiguous()))  # (64, 256)
        self.DEC_UP0_B = self._alloc_param(
            sd[md + "output_upscaling.0.bias"].to(torch.bfloat16))   # (64,)

        # LayerNorm2d(64) between the two ConvTranspose2d
        self.DEC_UP_LN_W = self._alloc_param(
            sd[md + "output_upscaling.1.weight"].to(torch.bfloat16))  # (64,)
        self.DEC_UP_LN_B = self._alloc_param(
            sd[md + "output_upscaling.1.bias"].to(torch.bfloat16))

        # ConvTranspose2d(64→32, kernel=2, stride=2): weight (64, 32, 2, 2)
        # Pad C_out 32→64 so matmul N is aligned
        w_up1 = sd[md + "output_upscaling.3.weight"].to(torch.bfloat16)  # (64, 32, 2, 2)
        self.DEC_UP1_W = []
        for ky in range(2):
            for kx in range(2):
                sub_raw = w_up1[:, :, ky, kx].T.contiguous()   # (32, 64)
                sub = torch.zeros(64, 64, dtype=torch.bfloat16)
                sub[:32] = sub_raw
                self.DEC_UP1_W.append(self._alloc_param(sub))  # (64, 64)
        b_raw = sd[md + "output_upscaling.3.bias"].to(torch.bfloat16)  # (32,)
        b_pad = torch.zeros(64, dtype=torch.bfloat16)
        b_pad[:32] = b_raw
        self.DEC_UP1_B = self._alloc_param(b_pad)

        # ---- Hypernetwork MLPs (4 × MLP3: 256→256→256→32) ----
        # layers.0: (256,256) relu, layers.1: (256,256) relu, layers.2: (32,256) linear
        self.dec_hyper_weights = []
        for m in range(4):
            hp = md + f"output_hypernetworks_mlps.{m}.layers."
            hw = {
                'l0_w': self._alloc_param(sd[hp + "0.weight"].to(torch.bfloat16)),
                'l0_b': self._alloc_param(sd[hp + "0.bias"].to(torch.bfloat16)),
                'l1_w': self._alloc_param(sd[hp + "1.weight"].to(torch.bfloat16)),
                'l1_b': self._alloc_param(sd[hp + "1.bias"].to(torch.bfloat16)),
            }
            w_raw = sd[hp + "2.weight"].to(torch.bfloat16)   # (32, 256)
            w_pad = torch.zeros(64, 256, dtype=torch.bfloat16)
            w_pad[:32] = w_raw
            hw['l2_w'] = self._alloc_param(w_pad)
            b_raw = sd[hp + "2.bias"].to(torch.bfloat16)
            b_pad = torch.zeros(64, dtype=torch.bfloat16)
            b_pad[:32] = b_raw
            hw['l2_b'] = self._alloc_param(b_pad)
            self.dec_hyper_weights.append(hw)

        # ---- IoU prediction head (MLP3: 256→256→256→4) ----
        ip = md + "iou_prediction_head.layers."
        iou_w = {
            'l0_w': self._alloc_param(sd[ip + "0.weight"].to(torch.bfloat16)),
            'l0_b': self._alloc_param(sd[ip + "0.bias"].to(torch.bfloat16)),
            'l1_w': self._alloc_param(sd[ip + "1.weight"].to(torch.bfloat16)),
            'l1_b': self._alloc_param(sd[ip + "1.bias"].to(torch.bfloat16)),
        }
        w_raw = sd[ip + "2.weight"].to(torch.bfloat16)   # (4, 256)
        w_pad = torch.zeros(64, 256, dtype=torch.bfloat16)
        w_pad[:4] = w_raw
        iou_w['l2_w'] = self._alloc_param(w_pad)
        b_raw = sd[ip + "2.bias"].to(torch.bfloat16)
        b_pad = torch.zeros(64, dtype=torch.bfloat16)
        b_pad[:4] = b_raw
        iou_w['l2_b'] = self._alloc_param(b_pad)
        self.dec_iou_weights = iou_w

        # GELU identity weight: used in output upscaling between ConvTranspose2d layers
        gelu_id_w = torch.eye(64, dtype=torch.bfloat16)
        self.GELU_ID_ADDR = self._alloc_param(gelu_id_w)

        print(f"  Params DRAM: {self.get_params_dram_usage() / 1024**2:.1f} MB")

    # ------------------------------------------------------------------
    # Tensor init
    # ------------------------------------------------------------------

    def tensor_init(self) -> None:
        # Input tensors (DMAed before each execution)
        self.TOKENS_DRAM    = self._alloc_tensor(NT_PAD * DEC_DIM)   # (64, 256) mutable tokens
        self.TOKENS_PE_DRAM = self._alloc_tensor(NT_PAD * DEC_DIM)   # (64, 256) constant token PE
        self.SRC_DRAM       = self._alloc_tensor(GA * DEC_DIM)        # (4096, 256) image src, mutable
        self.KEY_PE_DRAM    = self._alloc_tensor(GA * DEC_DIM)        # (4096, 256) image PE, constant

        # Temporaries for PE-added sequences
        self.Q_IN_DRAM   = self._alloc_tensor(NT_PAD * DEC_DIM)  # tokens + query_pe (for layer 1)
        self.SRC_PE_DRAM = self._alloc_tensor(GA * DEC_DIM)       # src + key_pe  (for t2i Q, i2t K)
        self.TOK_PE_DRAM = self._alloc_tensor(NT_PAD * DEC_DIM)   # tokens + query_pe (for i2t K/K_fin)

        # ---- Self-attention buffers (seq=64, head_dim=64) ----
        SA_PROJ = NT_PAD * DEC_HEADS * DEC_HD_PAD   # 64 * 512
        self.SA_Q_PROJ  = self._alloc_tensor(SA_PROJ)
        self.SA_K_PROJ  = self._alloc_tensor(SA_PROJ)
        self.SA_V_PROJ  = self._alloc_tensor(SA_PROJ)  # V from tokens (no PE)

        SA_HEADS = DEC_HEADS * NT_PAD * DEC_HD_PAD    # 8 * 64 * 64
        self.SA_Q_HEADS   = self._alloc_tensor(SA_HEADS)
        self.SA_K_HEADS   = self._alloc_tensor(SA_HEADS)
        self.SA_V_HEADS   = self._alloc_tensor(SA_HEADS)
        self.SA_ATTN_OUT  = self._alloc_tensor(SA_HEADS)
        # flash_attention_batched scratch: (head_dim * seq_len + seq_len^2) per head
        SA_SCRATCH = DEC_HEADS * (DEC_HD_PAD * NT_PAD + NT_PAD * NT_PAD)
        self.SA_SCRATCH   = self._alloc_tensor(SA_SCRATCH)
        self.SA_MERGE_TMP = self._alloc_tensor(SA_HEADS)    # permute temp for multihead_merge
        self.SA_MERGED    = self._alloc_tensor(NT_PAD * DEC_DIM)      # (64, 256) after unpad
        self.SA_OUT       = self._alloc_tensor(NT_PAD * DEC_DIM)      # after out_proj

        # ---- Cross-attn t2i: Q=tokens(64), K/V=image(4096), head_dim=64 ----
        self.T2I_Q_PROJ   = self._alloc_tensor(NT_PAD * DEC_HEADS * DEC_HD_PAD)   # (64, 512)
        self.T2I_K_PROJ   = self._alloc_tensor(GA * DEC_HEADS * DEC_HD_PAD)        # (4096, 512)
        self.T2I_V_PROJ   = self._alloc_tensor(GA * DEC_HEADS * DEC_HD_PAD)        # (4096, 512)
        self.T2I_Q_HEADS  = self._alloc_tensor(DEC_HEADS * NT_PAD * DEC_HD_PAD)    # (8, 64, 64)
        self.T2I_K_HEADS  = self._alloc_tensor(DEC_HEADS * GA * DEC_HD_PAD)        # (8, 4096, 64)
        self.T2I_V_HEADS  = self._alloc_tensor(DEC_HEADS * GA * DEC_HD_PAD)        # (8, 4096, 64)
        self.T2I_VT       = self._alloc_tensor(DEC_HEADS * DEC_HD_PAD * GA)        # (8, 64, 4096)
        self.T2I_ATTN_OUT = self._alloc_tensor(DEC_HEADS * NT_PAD * DEC_HD_PAD)    # (8, 64, 64)
        self.T2I_SCORES   = self._alloc_tensor(NT_PAD * GA)                         # scratch (64*4096)
        self.T2I_MERGE_TMP= self._alloc_tensor(DEC_HEADS * NT_PAD * DEC_HD_PAD)
        self.T2I_MERGED   = self._alloc_tensor(NT_PAD * DEC_HEADS * DEC_CA_HD)     # (64, 128)
        self.T2I_OUT      = self._alloc_tensor(NT_PAD * DEC_DIM)                    # (64, 256)

        # ---- Cross-attn i2t: Q=image(4096), K/V=tokens(64), head_dim=64 ----
        self.I2T_Q_PROJ   = self._alloc_tensor(GA * DEC_HEADS * DEC_HD_PAD)         # (4096, 512)
        self.I2T_K_PROJ   = self._alloc_tensor(NT_PAD * DEC_HEADS * DEC_HD_PAD)     # (64, 512)
        self.I2T_V_PROJ   = self._alloc_tensor(NT_PAD * DEC_HEADS * DEC_HD_PAD)     # (64, 512)
        self.I2T_Q_HEADS  = self._alloc_tensor(DEC_HEADS * GA * DEC_HD_PAD)         # (8, 4096, 64)
        self.I2T_K_HEADS  = self._alloc_tensor(DEC_HEADS * NT_PAD * DEC_HD_PAD)     # (8, 64, 64)
        self.I2T_V_HEADS  = self._alloc_tensor(DEC_HEADS * NT_PAD * DEC_HD_PAD)     # (8, 64, 64)
        self.I2T_VT       = self._alloc_tensor(DEC_HEADS * DEC_HD_PAD * NT_PAD)     # (8, 64, 64)
        self.I2T_ATTN_OUT = self._alloc_tensor(DEC_HEADS * GA * DEC_HD_PAD)         # (8, 4096, 64)
        self.I2T_SCORES   = self._alloc_tensor(GA * NT_PAD)                          # scratch (4096*64)
        self.I2T_MERGE_TMP= self._alloc_tensor(DEC_HEADS * GA * DEC_HD_PAD)
        self.I2T_MERGED   = self._alloc_tensor(GA * DEC_HEADS * DEC_CA_HD)          # (4096, 128)
        self.I2T_OUT      = self._alloc_tensor(GA * DEC_DIM)                         # (4096, 256)

        # ---- Norm + MLP scratch (token side) ----
        self.TOK_NORM = self._alloc_tensor(NT_PAD * DEC_DIM)
        self.MLP_MID  = self._alloc_tensor(NT_PAD * DEC_MLP_DIM)
        self.MLP_OUT  = self._alloc_tensor(NT_PAD * DEC_DIM)

        # ---- Norm scratch (image side, for norm4) ----
        self.SRC_NORM = self._alloc_tensor(GA * DEC_DIM)

        # ---- Output upscaling ----
        UP0_H = IMG_H * 2    # 128
        UP0_W = IMG_W * 2    # 128
        UP1_H = IMG_H * 4    # 256
        UP1_W = IMG_W * 4    # 256
        self.UP0_OUT    = self._alloc_tensor(UP0_H * UP0_W * 64)   # (128, 128, 64)
        self.UP0_SCATTER= self._alloc_tensor(GA * 64)               # scatter temp for conv_t2d
        self.UP_LN_OUT  = self._alloc_tensor(UP0_H * UP0_W * 64)   # (128, 128, 64)
        self.UP1_OUT    = self._alloc_tensor(UP1_H * UP1_W * 64)   # (256, 256, 64) padded C
        self.UP1_SCATTER= self._alloc_tensor(UP0_H * UP0_W * 64)   # scatter temp

        # ---- Hypernetwork + IoU scratch ----
        self.HYPER_MID1 = self._alloc_tensor(DEC_DIM)   # single-token MLP intermediate
        self.HYPER_MID2 = self._alloc_tensor(DEC_DIM)
        self.HYPER_OUT  = self._alloc_tensor(4 * 64)     # 4 mask outputs, 64 padded each
        self.IOU_MID1   = self._alloc_tensor(DEC_DIM)
        self.IOU_MID2   = self._alloc_tensor(DEC_DIM)
        self.IOU_OUT    = self._alloc_tensor(64)          # (1, 64) padded, real 4 values

        # ---- Final masks: (4, H*W) for H=W=256 ----
        self.MASK_OUT = self._alloc_tensor(4 * UP1_H * UP1_W)   # (4, 65536)

        print(f"  Tensor DRAM:  {self.get_tensor_dram_usage() / 1024**2:.1f} MB")

    # ------------------------------------------------------------------
    # Internal compile helpers
    # ------------------------------------------------------------------

    def _dec_proj_strip(self, M: int, src: int, w: int, b: int, dst: int, head_dim: int) -> None:
        """One decoder Q/K/V projection at its REAL width (N = DEC_HEADS*head_dim,
        compact weight), written head-padded: the matmul's strip write-back puts
        strip h (head h's head_dim columns) at column h*DEC_HD_PAD of a
        (M, DEC_HEADS*DEC_HD_PAD) row. The pad lanes of ``dst`` are never written;
        _zero_dec_proj_pads() clears them once per program."""
        stride_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(stride_reg, DEC_HEADS * DEC_HD_PAD)
        self.matmat_mul_core(
            M=M, K=DEC_DIM, N=DEC_HEADS * head_dim,
            A_DRAM_ADDR=src, B_DRAM_ADDR=w,
            OUTPUT_DRAM_ADDR=dst,
            C_DRAM_ADDR=b, bias_mode="broadcast_N",
            gpr_out_row_stride_reg=stride_reg,
            strip_cols=head_dim, strip_out_stride=DEC_HD_PAD,
        )
        self.release_isa_reg()

    def _zero_dec_proj_pads(self) -> None:
        """Zero every strip write-back destination once; the matmuls only ever
        touch the real lanes afterwards."""
        for addr, rows in ((self.SA_Q_PROJ, NT_PAD), (self.SA_K_PROJ, NT_PAD), (self.SA_V_PROJ, NT_PAD),
                           (self.T2I_Q_PROJ, NT_PAD), (self.T2I_K_PROJ, GA), (self.T2I_V_PROJ, GA),
                           (self.I2T_Q_PROJ, GA), (self.I2T_K_PROJ, NT_PAD), (self.I2T_V_PROJ, NT_PAD)):
            dram_zero_fill(self, addr, rows * DEC_HEADS * DEC_HD_PAD)

    def _self_attn(self, lw: dict, skip_pe: bool) -> None:
        """Compile one self-attention block on TOKENS_DRAM.

        If skip_pe: Q=K=TOKENS_DRAM (layer 0, no PE).
        If not skip_pe: Q=K=Q_IN_DRAM (TOKENS + TOKENS_PE, must be pre-computed).
        V always uses TOKENS_DRAM (without PE).
        Output: SA_OUT (NT_PAD, DEC_DIM).
        """
        q_src = self.TOKENS_DRAM if skip_pe else self.Q_IN_DRAM

        # Q, K projections from q_src; V projection from tokens (no PE)
        for proj, src_addr, dst_addr in [
            ('q', q_src,              self.SA_Q_PROJ),
            ('k', q_src,              self.SA_K_PROJ),
            ('v', self.TOKENS_DRAM,   self.SA_V_PROJ),
        ]:
            self._dec_proj_strip(NT_PAD, src_addr, lw[f'sa_{proj}_w'], lw[f'sa_{proj}_b'],
                                 dst_addr, DEC_SA_HD)

        # Reshape (NT_PAD, heads*hd_pad) → (heads, NT_PAD, hd_pad)
        # matmul already outputs interleaved padded layout; only permute needed
        for proj_addr, heads_addr in [
            (self.SA_Q_PROJ, self.SA_Q_HEADS),
            (self.SA_K_PROJ, self.SA_K_HEADS),
            (self.SA_V_PROJ, self.SA_V_HEADS),
        ]:
            self.bf16_permute_core(
                dim_0=NT_PAD, dim_1=DEC_HEADS, dim_2=DEC_HD_PAD,
                INPUT_DRAM_ADDR=proj_addr, OUTPUT_DRAM_ADDR=heads_addr,
            )

        # Pre-scale Q by SA_SCALE_CORRECTION so flash_attn (1/sqrt(64)) gives 1/sqrt(32)
        broadcast_mul_dram(self, self.SA_Q_HEADS,
                           SA_SCALE_CORRECTION,
                           DEC_HEADS * NT_PAD * DEC_HD_PAD)

        flash_attention_batched_pbi(
            self,
            num_batches=DEC_HEADS,
            head_dim=DEC_HD_PAD,
            seq_len=NT_PAD,
            Q_DRAM_ADDR=self.SA_Q_HEADS,
            K_DRAM_ADDR=self.SA_K_HEADS,
            V_DRAM_ADDR=self.SA_V_HEADS,
            OUTPUT_DRAM_ADDR=self.SA_ATTN_OUT,
            SCRATCH_DRAM_ADDR=self.SA_SCRATCH,
            ATTN_P_DRAM_ADDR=0,
            IDENTITY_TRANSPOSE_DRAM_ADDR=self.IDENTITY_DRAM,
            BIAS_DRAM_ADDR=self.DEC_SA_BIAS,
            _silent=True,
            softmax_epsilon=SOFTMAX_EPS,
        )

        # Merge (heads, NT_PAD, hd_pad) → (NT_PAD, 256) via permute + unpad matmul
        multihead_merge_dram(
            self,
            INPUT_DRAM_ADDR=self.SA_ATTN_OUT,
            OUTPUT_DRAM_ADDR=self.SA_MERGED,
            TEMP_DRAM_ADDR=self.SA_MERGE_TMP,
            seq_len=NT_PAD, num_heads=DEC_HEADS,
            head_dim=DEC_SA_HD, head_dim_pad=DEC_HD_PAD,
        )

        # out_proj: (NT_PAD, 256) @ (256, 256)^T + bias → (NT_PAD, 256)
        self.matmat_mul_core(
            M=NT_PAD, K=DEC_DIM, N=DEC_DIM,
            A_DRAM_ADDR=self.SA_MERGED,
            B_DRAM_ADDR=lw['sa_out_w'],
            OUTPUT_DRAM_ADDR=self.SA_OUT,
            C_DRAM_ADDR=lw['sa_out_b'],
            bias_mode="broadcast_N",
        )

    def _cross_attn_t2i(self, q_w: int, q_b: int, k_w: int, k_b: int,
                         v_w: int, v_b: int, out_w: int, out_b: int,
                         Q_SRC: int, KV_SRC: int, V_SRC: int,
                         q_len: int) -> None:
        """Token-to-image cross-attn. Output written to T2I_OUT.

        Q_SRC: (q_len, 256) — tokens (+ pe if applicable), pre-assembled
        KV_SRC: (4096, 256) — image src + key_pe  (for K)
        V_SRC:  (4096, 256) — image src without pe (for V)
        q_len: padded token count (NT_PAD = 64)
        """
        # Q/K/V proj at real N=128, written head-padded (q_len|4096, 512)
        self._dec_proj_strip(q_len, Q_SRC, q_w, q_b, self.T2I_Q_PROJ, DEC_CA_HD)
        self._dec_proj_strip(GA, KV_SRC, k_w, k_b, self.T2I_K_PROJ, DEC_CA_HD)
        self._dec_proj_strip(GA, V_SRC, v_w, v_b, self.T2I_V_PROJ, DEC_CA_HD)

        # Reshape → multi-head layout (permute only; matmul output already interleaved padded)
        self.bf16_permute_core(
            dim_0=q_len, dim_1=DEC_HEADS, dim_2=DEC_HD_PAD,
            INPUT_DRAM_ADDR=self.T2I_Q_PROJ, OUTPUT_DRAM_ADDR=self.T2I_Q_HEADS,
        )
        self.bf16_permute_core(
            dim_0=GA, dim_1=DEC_HEADS, dim_2=DEC_HD_PAD,
            INPUT_DRAM_ADDR=self.T2I_K_PROJ, OUTPUT_DRAM_ADDR=self.T2I_K_HEADS,
        )
        self.bf16_permute_core(
            dim_0=GA, dim_1=DEC_HEADS, dim_2=DEC_HD_PAD,
            INPUT_DRAM_ADDR=self.T2I_V_PROJ, OUTPUT_DRAM_ADDR=self.T2I_V_HEADS,
        )

        # Pre-scale Q: correction so combined scale = 1/sqrt(DEC_CA_HD=16)
        broadcast_mul_dram(self, self.T2I_Q_HEADS,
                           CA_SCALE_CORRECTION,
                           DEC_HEADS * q_len * DEC_HD_PAD)

        # Transpose V per head: (kv_len, hd_pad) → (hd_pad, kv_len)
        q_stride  = q_len * DEC_HD_PAD
        kv_stride = GA * DEC_HD_PAD
        for h in range(DEC_HEADS):
            self.bf16_transpose_core(
                M=GA, N=DEC_HD_PAD,
                INPUT_DRAM_ADDR=self.T2I_V_HEADS + h * kv_stride * BPE,
                OUTPUT_DRAM_ADDR=self.T2I_VT    + h * DEC_HD_PAD * GA * BPE,
            )

        # cross_attn_flash_single_head per head: q=64, kv=4096, hd=64
        for h in range(DEC_HEADS):
            cross_attn_flash_single_head(
                ue=self, head_dim=DEC_HD_PAD,
                q_len=q_len, kv_len=GA,
                Q_DRAM_ADDR     = self.T2I_Q_HEADS + h * q_stride  * BPE,
                K_DRAM_ADDR     = self.T2I_K_HEADS + h * kv_stride * BPE,
                V_T_DRAM_ADDR   = self.T2I_VT      + h * DEC_HD_PAD * GA * BPE,
                OUTPUT_DRAM_ADDR= self.T2I_ATTN_OUT+ h * q_stride  * BPE,
                SCORES_SCRATCH_ADDR=self.T2I_SCORES,
            )

        # Merge + unpad: (heads, q_len, hd_pad) → (q_len, heads*hd) = (64, 128)
        multihead_merge_dram(
            self,
            INPUT_DRAM_ADDR=self.T2I_ATTN_OUT,
            OUTPUT_DRAM_ADDR=self.T2I_MERGED,
            TEMP_DRAM_ADDR=self.T2I_MERGE_TMP,
            seq_len=q_len, num_heads=DEC_HEADS,
            head_dim=DEC_CA_HD, head_dim_pad=DEC_HD_PAD,
        )

        # out_proj: (q_len, 128) @ (256, 128)^T + bias → (q_len, 256)
        self.matmat_mul_core(
            M=q_len, K=DEC_HEADS * DEC_CA_HD, N=DEC_DIM,
            A_DRAM_ADDR=self.T2I_MERGED,
            B_DRAM_ADDR=out_w,
            OUTPUT_DRAM_ADDR=self.T2I_OUT,
            C_DRAM_ADDR=out_b,
            bias_mode="broadcast_N",
        )

    def _cross_attn_i2t(self, q_w: int, q_b: int, k_w: int, k_b: int,
                         v_w: int, v_b: int, out_w: int, out_b: int,
                         Q_SRC: int, KV_SRC: int, V_SRC: int) -> None:
        """Image-to-token cross-attn. Output written to I2T_OUT.

        Q_SRC: (4096, 256) — image src + key_pe
        KV_SRC: (NT_PAD, 256) — tokens + query_pe  (for K)
        V_SRC:  (NT_PAD, 256) — tokens without pe  (for V)
        """
        # Q/K/V proj at real N=128, written head-padded (4096|NT_PAD, 512)
        self._dec_proj_strip(GA, Q_SRC, q_w, q_b, self.I2T_Q_PROJ, DEC_CA_HD)
        self._dec_proj_strip(NT_PAD, KV_SRC, k_w, k_b, self.I2T_K_PROJ, DEC_CA_HD)
        self._dec_proj_strip(NT_PAD, V_SRC, v_w, v_b, self.I2T_V_PROJ, DEC_CA_HD)

        # Reshape → multi-head (permute only; matmul output already interleaved padded)
        self.bf16_permute_core(
            dim_0=GA, dim_1=DEC_HEADS, dim_2=DEC_HD_PAD,
            INPUT_DRAM_ADDR=self.I2T_Q_PROJ, OUTPUT_DRAM_ADDR=self.I2T_Q_HEADS,
        )
        self.bf16_permute_core(
            dim_0=NT_PAD, dim_1=DEC_HEADS, dim_2=DEC_HD_PAD,
            INPUT_DRAM_ADDR=self.I2T_K_PROJ, OUTPUT_DRAM_ADDR=self.I2T_K_HEADS,
        )
        self.bf16_permute_core(
            dim_0=NT_PAD, dim_1=DEC_HEADS, dim_2=DEC_HD_PAD,
            INPUT_DRAM_ADDR=self.I2T_V_PROJ, OUTPUT_DRAM_ADDR=self.I2T_V_HEADS,
        )

        # Pre-scale Q
        broadcast_mul_dram(self, self.I2T_Q_HEADS,
                           CA_SCALE_CORRECTION,
                           DEC_HEADS * GA * DEC_HD_PAD)

        # Transpose V per head: (NT_PAD, hd_pad) → (hd_pad, NT_PAD)
        q_stride  = GA    * DEC_HD_PAD
        kv_stride = NT_PAD * DEC_HD_PAD
        for h in range(DEC_HEADS):
            self.bf16_transpose_core(
                M=NT_PAD, N=DEC_HD_PAD,
                INPUT_DRAM_ADDR=self.I2T_V_HEADS + h * kv_stride * BPE,
                OUTPUT_DRAM_ADDR=self.I2T_VT     + h * DEC_HD_PAD * NT_PAD * BPE,
            )

        # cross_attn_flash_single_head_pbi: ONE hardware loop over all GA rows per head =
        # DEC_HEADS loops total (was 8 heads x 64 chunks = 512 unrolled bodies, 11.5 MB ->
        # ~5 KB). Validated bit-exact vs the chunked legacy in user_hw_test.mobilesam_i2t_em_test
        # (the EXACT 8-head pattern). The 512-chunk version NaN'd because >~32 PBI loops in one
        # program hit a hardware loop-count ceiling; one big loop per head stays well under it.
        for h in range(DEC_HEADS):
            cross_attn_flash_single_head_pbi(
                ue=self, head_dim=DEC_HD_PAD, q_len=GA, kv_len=NT_PAD,
                Q_DRAM_ADDR     = self.I2T_Q_HEADS  + h * q_stride  * BPE,
                K_DRAM_ADDR     = self.I2T_K_HEADS  + h * kv_stride * BPE,
                V_T_DRAM_ADDR   = self.I2T_VT       + h * DEC_HD_PAD * NT_PAD * BPE,
                OUTPUT_DRAM_ADDR= self.I2T_ATTN_OUT + h * q_stride  * BPE,
                gpr_loop        = 8,
                BIAS_DRAM_ADDR  = self.DEC_I2T_KV_MASK,
            )

        # Merge + unpad: (heads, 4096, hd_pad) → (4096, 128)
        multihead_merge_dram(
            self,
            INPUT_DRAM_ADDR=self.I2T_ATTN_OUT,
            OUTPUT_DRAM_ADDR=self.I2T_MERGED,
            TEMP_DRAM_ADDR=self.I2T_MERGE_TMP,
            seq_len=GA, num_heads=DEC_HEADS,
            head_dim=DEC_CA_HD, head_dim_pad=DEC_HD_PAD,
        )

        # out_proj: (4096, 128) @ (256, 128)^T + bias → (4096, 256)
        self.matmat_mul_core(
            M=GA, K=DEC_HEADS * DEC_CA_HD, N=DEC_DIM,
            A_DRAM_ADDR=self.I2T_MERGED,
            B_DRAM_ADDR=out_w,
            OUTPUT_DRAM_ADDR=self.I2T_OUT,
            C_DRAM_ADDR=out_b,
            bias_mode="broadcast_N",
        )

    # ------------------------------------------------------------------
    # Compile
    # ------------------------------------------------------------------

    def compile_decoder(self) -> int:
        """Compile the full mask decoder to a single instruction stream.

        Returns the program DRAM address.
        """
        self.start_capture()
        self._zero_dec_proj_pads()

        # === Step 0: src = image_emb + dense (written to SRC_DRAM before execute) ===
        # NOTE: image_emb + dense is computed CPU-side and DMAed into SRC_DRAM directly.
        # SRC_DRAM holds the result. KEY_PE_DRAM and TOKENS_PE_DRAM are constant.

        # === TwoWayTransformer: 2 layers ===
        for layer_i in range(DEC_LAYERS):
            lw = self.dec_layer_weights[layer_i]
            skip_pe = (layer_i == 0)

            # ---- Prepare q_in (tokens + query_pe if not skip_pe) ----
            if not skip_pe:
                eltwise_add_dram(self,
                    self.TOKENS_DRAM, self.TOKENS_PE_DRAM,
                    self.Q_IN_DRAM, NT_PAD * DEC_DIM)

            # ---- Self-attention on tokens ----
            self._self_attn(lw, skip_pe)

            # queries += SA_OUT  then norm1
            eltwise_add_dram(self,
                self.TOKENS_DRAM, self.SA_OUT,
                self.TOKENS_DRAM, NT_PAD * DEC_DIM)
            self.layer_norm_core_dram(
                M=NT_PAD, N=DEC_DIM,
                A_DRAM_ADDR=self.TOKENS_DRAM,
                OUTPUT_DRAM_ADDR=self.TOKENS_DRAM,
                GAMMA_DRAM_ADDR=lw['norm1_w'],
                BETA_DRAM_ADDR=lw['norm1_b'],
                epsilon=LN_EPS,
            )

            # ---- Cross-attn token→image ----
            # Q = tokens + query_pe  →  always add pe before t2i
            eltwise_add_dram(self,
                self.TOKENS_DRAM, self.TOKENS_PE_DRAM,
                self.Q_IN_DRAM, NT_PAD * DEC_DIM)
            # K/V source: src + key_pe (for K), src (for V)
            eltwise_add_dram(self,
                self.SRC_DRAM, self.KEY_PE_DRAM,
                self.SRC_PE_DRAM, GA * DEC_DIM)

            self._cross_attn_t2i(
                q_w=lw['t2i_q_w'], q_b=lw['t2i_q_b'],
                k_w=lw['t2i_k_w'], k_b=lw['t2i_k_b'],
                v_w=lw['t2i_v_w'], v_b=lw['t2i_v_b'],
                out_w=lw['t2i_out_w'], out_b=lw['t2i_out_b'],
                Q_SRC=self.Q_IN_DRAM,
                KV_SRC=self.SRC_PE_DRAM,
                V_SRC=self.SRC_DRAM,
                q_len=NT_PAD,
            )

            # queries += T2I_OUT  then norm2
            eltwise_add_dram(self,
                self.TOKENS_DRAM, self.T2I_OUT,
                self.TOKENS_DRAM, NT_PAD * DEC_DIM)
            self.layer_norm_core_dram(
                M=NT_PAD, N=DEC_DIM,
                A_DRAM_ADDR=self.TOKENS_DRAM,
                OUTPUT_DRAM_ADDR=self.TOKENS_DRAM,
                GAMMA_DRAM_ADDR=lw['norm2_w'],
                BETA_DRAM_ADDR=lw['norm2_b'],
                epsilon=LN_EPS,
            )

            # ---- MLP on tokens (relu) ----
            self.matmat_mul_core(
                M=NT_PAD, K=DEC_DIM, N=DEC_MLP_DIM,
                A_DRAM_ADDR=self.TOKENS_DRAM,
                B_DRAM_ADDR=lw['mlp_lin1_w'],
                OUTPUT_DRAM_ADDR=self.MLP_MID,
                C_DRAM_ADDR=lw['mlp_lin1_b'],
                bias_mode="broadcast_N",
                clamp_enable=True,
            )
            self.matmat_mul_core(
                M=NT_PAD, K=DEC_MLP_DIM, N=DEC_DIM,
                A_DRAM_ADDR=self.MLP_MID,
                B_DRAM_ADDR=lw['mlp_lin2_w'],
                OUTPUT_DRAM_ADDR=self.MLP_OUT,
                C_DRAM_ADDR=lw['mlp_lin2_b'],
                bias_mode="broadcast_N",
            )

            # queries += MLP_OUT  then norm3
            eltwise_add_dram(self,
                self.TOKENS_DRAM, self.MLP_OUT,
                self.TOKENS_DRAM, NT_PAD * DEC_DIM)
            self.layer_norm_core_dram(
                M=NT_PAD, N=DEC_DIM,
                A_DRAM_ADDR=self.TOKENS_DRAM,
                OUTPUT_DRAM_ADDR=self.TOKENS_DRAM,
                GAMMA_DRAM_ADDR=lw['norm3_w'],
                BETA_DRAM_ADDR=lw['norm3_b'],
                epsilon=LN_EPS,
            )

            # ---- Cross-attn image→token ----
            # Q_i2t = src + key_pe (already in SRC_PE_DRAM from above)
            # K_i2t = tokens + query_pe
            eltwise_add_dram(self,
                self.TOKENS_DRAM, self.TOKENS_PE_DRAM,
                self.TOK_PE_DRAM, NT_PAD * DEC_DIM)

            self._cross_attn_i2t(
                q_w=lw['i2t_q_w'], q_b=lw['i2t_q_b'],
                k_w=lw['i2t_k_w'], k_b=lw['i2t_k_b'],
                v_w=lw['i2t_v_w'], v_b=lw['i2t_v_b'],
                out_w=lw['i2t_out_w'], out_b=lw['i2t_out_b'],
                Q_SRC=self.SRC_PE_DRAM,
                KV_SRC=self.TOK_PE_DRAM,
                V_SRC=self.TOKENS_DRAM,
            )

            # keys += I2T_OUT  then norm4
            eltwise_add_dram(self,
                self.SRC_DRAM, self.I2T_OUT,
                self.SRC_DRAM, GA * DEC_DIM)
            self.layer_norm_core_dram(
                M=GA, N=DEC_DIM,
                A_DRAM_ADDR=self.SRC_DRAM,
                OUTPUT_DRAM_ADDR=self.SRC_DRAM,
                GAMMA_DRAM_ADDR=lw['norm4_w'],
                BETA_DRAM_ADDR=lw['norm4_b'],
                epsilon=LN_EPS,
            )

        # === Final cross-attn (token→image) + norm_final_attn ===
        fa = self.dec_final_attn

        eltwise_add_dram(self,
            self.TOKENS_DRAM, self.TOKENS_PE_DRAM,
            self.Q_IN_DRAM, NT_PAD * DEC_DIM)
        eltwise_add_dram(self,
            self.SRC_DRAM, self.KEY_PE_DRAM,
            self.SRC_PE_DRAM, GA * DEC_DIM)

        self._cross_attn_t2i(
            q_w=fa['q_w'], q_b=fa['q_b'],
            k_w=fa['k_w'], k_b=fa['k_b'],
            v_w=fa['v_w'], v_b=fa['v_b'],
            out_w=fa['out_w'], out_b=fa['out_b'],
            Q_SRC=self.Q_IN_DRAM,
            KV_SRC=self.SRC_PE_DRAM,
            V_SRC=self.SRC_DRAM,
            q_len=NT_PAD,
        )

        # queries += T2I_OUT  then norm_final_attn
        eltwise_add_dram(self,
            self.TOKENS_DRAM, self.T2I_OUT,
            self.TOKENS_DRAM, NT_PAD * DEC_DIM)
        self.layer_norm_core_dram(
            M=NT_PAD, N=DEC_DIM,
            A_DRAM_ADDR=self.TOKENS_DRAM,
            OUTPUT_DRAM_ADDR=self.TOKENS_DRAM,
            GAMMA_DRAM_ADDR=self.dec_final_norm['w'],
            BETA_DRAM_ADDR=self.dec_final_norm['b'],
            epsilon=LN_EPS,
        )
        # TOKENS_DRAM[0]   = hs (iou token)
        # TOKENS_DRAM[1:5] = mask tokens

        # === Output upscaling on SRC_DRAM (4096, 256) → (256, 256, 64→32) ===
        # ConvTranspose2d(256→64, 2×2): input (64,64,256) HWC, output (128,128,64) HWC
        dram_zero_fill(self, self.UP0_OUT, 128 * 128 * 64)
        conv_transpose2d_2x2_dram(
            self,
            INPUT_DRAM_ADDR=self.SRC_DRAM,
            OUTPUT_DRAM_ADDR=self.UP0_OUT,
            TEMP_DRAM_ADDR=self.UP0_SCATTER,
            WEIGHT_SLICES=self.DEC_UP0_W,
            BIAS_DRAM_ADDR=self.DEC_UP0_B,
            H=IMG_H, W=IMG_W, C_in=DEC_DIM, C_out=64,
        )

        # LayerNorm2d(64) on (128*128, 64): same as layer_norm_core_dram with no beta usage
        # LayerNorm2d normalizes over channel dim (C), not last dim—same as layer_norm_core_dram
        self.layer_norm_core_dram(
            M=128 * 128, N=64,
            A_DRAM_ADDR=self.UP0_OUT,
            OUTPUT_DRAM_ADDR=self.UP_LN_OUT,
            GAMMA_DRAM_ADDR=self.DEC_UP_LN_W,
            BETA_DRAM_ADDR=self.DEC_UP_LN_B,
            epsilon=LN2D_EPS,
        )

        # GELU in-place on UP_LN_OUT (128*128, 64) via identity matmul with gelu_enable
        self.matmat_mul_core(
            M=128 * 128, K=64, N=64,
            A_DRAM_ADDR=self.UP_LN_OUT,
            B_DRAM_ADDR=self.GELU_ID_ADDR,
            OUTPUT_DRAM_ADDR=self.UP_LN_OUT,
            gelu_enable=True,
        )

        # ConvTranspose2d(64→32 padded to 64, 2×2): (128,128,64) → (256,256,64)
        dram_zero_fill(self, self.UP1_OUT, 256 * 256 * 64)
        conv_transpose2d_2x2_dram(
            self,
            INPUT_DRAM_ADDR=self.UP_LN_OUT,
            OUTPUT_DRAM_ADDR=self.UP1_OUT,
            TEMP_DRAM_ADDR=self.UP1_SCATTER,
            WEIGHT_SLICES=self.DEC_UP1_W,
            BIAS_DRAM_ADDR=self.DEC_UP1_B,
            H=128, W=128, C_in=64, C_out=64,   # C_out=64 (real 32, padded)
        )
        # UP1_OUT: (256*256, 64) with real mask logit dim in [0:32]

        # === Hypernetwork MLPs: 4 mask tokens → (4, 32) hyper vectors ===
        for m in range(4):
            hw = self.dec_hyper_weights[m]
            tok_addr = self.TOKENS_DRAM + (1 + m) * DEC_DIM * BPE  # tokens[1+m]

            # l0: (1, 256) → (1, 256) relu
            self.matmat_mul_core(
                M=1, K=DEC_DIM, N=DEC_DIM,
                A_DRAM_ADDR=tok_addr,
                B_DRAM_ADDR=hw['l0_w'],
                OUTPUT_DRAM_ADDR=self.HYPER_MID1,
                C_DRAM_ADDR=hw['l0_b'], bias_mode="broadcast_N",
                clamp_enable=True,
            )
            # l1: (1, 256) → (1, 256) relu
            self.matmat_mul_core(
                M=1, K=DEC_DIM, N=DEC_DIM,
                A_DRAM_ADDR=self.HYPER_MID1,
                B_DRAM_ADDR=hw['l1_w'],
                OUTPUT_DRAM_ADDR=self.HYPER_MID2,
                C_DRAM_ADDR=hw['l1_b'], bias_mode="broadcast_N",
                clamp_enable=True,
            )
            # l2: (1, 256) → (1, 64) padded (real 32)
            self.matmat_mul_core(
                M=1, K=DEC_DIM, N=64,
                A_DRAM_ADDR=self.HYPER_MID2,
                B_DRAM_ADDR=hw['l2_w'],
                OUTPUT_DRAM_ADDR=self.HYPER_OUT + m * 64 * BPE,
                C_DRAM_ADDR=hw['l2_b'], bias_mode="broadcast_N",
            )

        # === Mask logits: hyper[m] (1, 64) @ up_flat (256*256, 64)^T → (1, 65536) ===
        UP_FLAT_ELEMS = 256 * 256   # 65536
        for m in range(4):
            self.matmat_mul_core(
                M=1, K=64, N=UP_FLAT_ELEMS,
                A_DRAM_ADDR=self.HYPER_OUT + m * 64 * BPE,
                B_DRAM_ADDR=self.UP1_OUT,
                OUTPUT_DRAM_ADDR=self.MASK_OUT + m * UP_FLAT_ELEMS * BPE,
            )

        # === IoU prediction head: tokens[0] → (1, 4) ===
        iw = self.dec_iou_weights
        iou_tok_addr = self.TOKENS_DRAM   # tokens[0] = iou token

        self.matmat_mul_core(
            M=1, K=DEC_DIM, N=DEC_DIM,
            A_DRAM_ADDR=iou_tok_addr,
            B_DRAM_ADDR=iw['l0_w'],
            OUTPUT_DRAM_ADDR=self.IOU_MID1,
            C_DRAM_ADDR=iw['l0_b'], bias_mode="broadcast_N",
            clamp_enable=True,
        )
        self.matmat_mul_core(
            M=1, K=DEC_DIM, N=DEC_DIM,
            A_DRAM_ADDR=self.IOU_MID1,
            B_DRAM_ADDR=iw['l1_w'],
            OUTPUT_DRAM_ADDR=self.IOU_MID2,
            C_DRAM_ADDR=iw['l1_b'], bias_mode="broadcast_N",
            clamp_enable=True,
        )
        self.matmat_mul_core(
            M=1, K=DEC_DIM, N=64,
            A_DRAM_ADDR=self.IOU_MID2,
            B_DRAM_ADDR=iw['l2_w'],
            OUTPUT_DRAM_ADDR=self.IOU_OUT,
            C_DRAM_ADDR=iw['l2_b'], bias_mode="broadcast_N",
        )

        self.stop_capture()
        self.generate_instruction_halt()

        prog_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog_addr)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()

        print(f"  Program: {self.get_program_dram_usage() / 1024**2:.1f} MB")
        return prog_addr

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    def preload_decoder_image(self, image_emb_t: torch.Tensor,
                              image_pe_t: torch.Tensor,
                              dense_t: torch.Tensor) -> None:
        """DMA image embedding + PE into DRAM once before an AMG loop."""
        src_t = (image_emb_t + dense_t).to(torch.bfloat16).contiguous()
        self.dma_to_accelerator_memory(self.SRC_DRAM,    src_t.flatten())
        self.dma_to_accelerator_memory(self.KEY_PE_DRAM, image_pe_t.to(torch.bfloat16).contiguous().flatten())

    def run_decoder_tokens(self, prog_addr: int, tokens_t: torch.Tensor,
                           timeout: float = 120.0):
        """Run decoder assuming image/PE already loaded via preload_decoder_image."""
        toks = tokens_t.to(torch.bfloat16).contiguous()
        self.dma_to_accelerator_memory(self.TOKENS_DRAM,    toks.flatten())
        self.dma_to_accelerator_memory(self.TOKENS_PE_DRAM, toks.flatten())
        _t0 = time.perf_counter()
        _stop_timer = False
        def _roll_timer():
            while not _stop_timer:
                _original_print(f"\r  Executing decoder: {time.perf_counter() - _t0:.1f}s", end="", flush=True)
                time.sleep(0.5)
        import threading as _th
        _timer = _th.Thread(target=_roll_timer, daemon=True)
        _timer.start()
        self.start_execute_from_dram(prog_addr)
        self.wait_queue(timeout)
        self.last_decoder_hw_us = self.report_latency_in_us()  # device latency counter of this run
        self.decoder_hw_us_log = getattr(self, "decoder_hw_us_log", []) + [self.last_decoder_hw_us]
        _stop_timer = True
        _timer.join()
        _original_print(f"\r  Executing decoder: {time.perf_counter() - _t0:.1f}s")
        masks = self.dma_from_accelerator_memory(self.MASK_OUT, (4, 256 * 256)).float().reshape(4, 256, 256)
        iou   = self.dma_from_accelerator_memory(self.IOU_OUT, (64,)).float()[:4]
        return masks, iou

    def run_decoder(self, prog_addr: int,
                    tokens_t: torch.Tensor,
                    image_emb_t: torch.Tensor,
                    image_pe_t: torch.Tensor,
                    dense_t: torch.Tensor,
                    timeout: float = 120.0):
        """Run the compiled mask decoder.

        Args:
            tokens_t    : (NT_PAD, 256) bf16 — assembled tokens, zero-padded to 64
            image_emb_t : (4096, 256)   bf16 — image embedding HWC
            image_pe_t  : (4096, 256)   bf16 — image positional encoding HWC
            dense_t     : (4096, 256)   bf16 — dense prompt

        Returns:
            masks_hw : (4, 256, 256) float32
            iou_hw   : (4,)          float32
        """
        # src = image_emb + dense (CPU-side, then DMA in)
        src_t = (image_emb_t + dense_t).to(torch.bfloat16).contiguous()

        self.dma_to_accelerator_memory(self.TOKENS_DRAM,    tokens_t.to(torch.bfloat16).contiguous().flatten())
        self.dma_to_accelerator_memory(self.TOKENS_PE_DRAM, tokens_t.to(torch.bfloat16).contiguous().flatten())
        self.dma_to_accelerator_memory(self.SRC_DRAM,       src_t.flatten())
        self.dma_to_accelerator_memory(self.KEY_PE_DRAM,    image_pe_t.to(torch.bfloat16).contiguous().flatten())

        _t0 = time.perf_counter()
        _stop_timer = False
        def _roll_timer():
            while not _stop_timer:
                _original_print(f"\r  Executing decoder: {time.perf_counter() - _t0:.1f}s", end="", flush=True)
                time.sleep(0.5)
        import threading as _th
        _timer = _th.Thread(target=_roll_timer, daemon=True)
        _timer.start()
        self.start_execute_from_dram(prog_addr)
        self.wait_queue(timeout)
        self.last_decoder_hw_us = self.report_latency_in_us()  # device latency counter of this run
        self.decoder_hw_us_log = getattr(self, "decoder_hw_us_log", []) + [self.last_decoder_hw_us]
        _stop_timer = True
        _timer.join()
        _original_print(f"\r  Executing decoder: {time.perf_counter() - _t0:.1f}s")

        # Read masks: (4, 65536) → (4, 256, 256)
        masks_hw = self.dma_from_accelerator_memory(
            self.MASK_OUT, (4, 256 * 256)
        ).float().reshape(4, 256, 256)

        # Read IoU: (1, 64) padded → real (4,)
        iou_hw = self.dma_from_accelerator_memory(self.IOU_OUT, (64,)).float()[:4]

        return masks_hw, iou_hw

    def _enc_init(self, sd):
        # ---- patch_embed conv 0: Conv2d_BN(3→32, ks=3, stride=2, pad=1) + GELU ----
        # BN-fold, then zero-pad C_in 3→64 and C_out 32→64 for HW alignment.
        w0 = sd["image_encoder.patch_embed.seq.0.c.weight"].float()   # (32, 3, 3, 3)
        w0_f, b0_f = _bn_fold(
            w0,
            sd["image_encoder.patch_embed.seq.0.bn.weight"].float(),
            sd["image_encoder.patch_embed.seq.0.bn.bias"].float(),
            sd["image_encoder.patch_embed.seq.0.bn.running_mean"].float(),
            sd["image_encoder.patch_embed.seq.0.bn.running_var"].float(),
        )
        # reshape to (C_out_pad, 9*C_in_pad) with per-neighbor interleaved padding.
        # im2col K layout: [neighbor0 × C_in_pad, neighbor1 × C_in_pad, ...]
        # so real channels for neighbor ki go at cols [ki*C_in_pad : ki*C_in_pad + C_in_real].
        w0_perm = w0_f.permute(0, 2, 3, 1)                            # (32, kH, kW, 3)
        w0_pad  = torch.zeros(ENC_C0P, 9 * ENC_CIN_PAD, dtype=torch.bfloat16)
        for kh in range(3):
            for kw in range(3):
                ki = kh * 3 + kw
                w0_pad[:32, ki * ENC_CIN_PAD : ki * ENC_CIN_PAD + 3] = w0_perm[:, kh, kw, :]
        b0_pad  = torch.zeros(ENC_C0P, dtype=torch.bfloat16)
        b0_pad[:32] = b0_f

        # ---- patch_embed conv 2: Conv2d_BN(32→64, ks=3, stride=2, pad=1) ----
        # Input C_in is padded 64 (from conv0 output), C_out=64 already aligned.
        w2 = sd["image_encoder.patch_embed.seq.2.c.weight"].float()   # (64, 32, 3, 3)
        w2_f, b2_f = _bn_fold(
            w2,
            sd["image_encoder.patch_embed.seq.2.bn.weight"].float(),
            sd["image_encoder.patch_embed.seq.2.bn.bias"].float(),
            sd["image_encoder.patch_embed.seq.2.bn.running_mean"].float(),
            sd["image_encoder.patch_embed.seq.2.bn.running_var"].float(),
        )
        # C_in=32 → padded to ENC_C0P=64 per neighbor block
        w2_perm = w2_f.permute(0, 2, 3, 1)                            # (64, kH, kW, 32)
        w2_pad  = torch.zeros(ENC_C0P, 9 * ENC_C0P, dtype=torch.bfloat16)
        for kh in range(3):
            for kw in range(3):
                ki = kh * 3 + kw
                w2_pad[:64, ki * ENC_C0P : ki * ENC_C0P + 32] = w2_perm[:, kh, kw, :]
        b2_pad  = b2_f.to(torch.bfloat16)

        # ---- DRAM allocations ----
        # params
        self.PE_W0_DRAM  = self.allocate_params_dram(ENC_C0P * 9 * ENC_CIN_PAD * _BPE, "pe_w0")
        self.PE_B0_DRAM  = self.allocate_params_dram(ENC_C0P * _BPE,                   "pe_b0")
        self.PE_W2_DRAM  = self.allocate_params_dram(ENC_C0P * 9 * ENC_C0P * _BPE,    "pe_w2")
        self.PE_B2_DRAM  = self.allocate_params_dram(ENC_C0P * _BPE,                   "pe_b2")
        self.PE_ZERO_DRAM = self.allocate_params_dram(ENC_CIN_PAD * _BPE,              "pe_zero")

        # activations: input image padded to (H*W, ENC_CIN_PAD), inter, output
        PE_H, PE_W = ENC_IN_H, ENC_IN_W
        PE_H1 = PE_H // 2; PE_W1 = PE_W // 2   # after conv0: 512×512
        PE_H2 = PE_H1 // 2; PE_W2 = PE_W1 // 2 # after conv2: 256×256

        self.PE_IN_DRAM   = self.allocate_tensor_dram(PE_H * PE_W * ENC_CIN_PAD * _BPE,  "pe_in")
        self.PE_MID_DRAM  = self.allocate_tensor_dram(PE_H1 * PE_W1 * ENC_C0P * _BPE,   "pe_mid")
        self.PE_OUT_DRAM  = self.allocate_tensor_dram(PE_H2 * PE_W2 * ENC_C0P * _BPE,   "pe_out")
        self.PE_IM2COL    = self.allocate_tensor_dram(
            max(PE_W1, PE_W2) * 9 * max(ENC_CIN_PAD, ENC_C0P) * _BPE, "pe_im2col")

        # upload weights
        self.dma_to_accelerator_memory(self.PE_W0_DRAM, w0_pad.reshape(-1))
        self.dma_to_accelerator_memory(self.PE_B0_DRAM, b0_pad)
        self.dma_to_accelerator_memory(self.PE_W2_DRAM, w2_pad.reshape(-1))
        self.dma_to_accelerator_memory(self.PE_B2_DRAM, b2_pad)
        self.dma_to_accelerator_memory(self.PE_ZERO_DRAM, torch.zeros(ENC_CIN_PAD, dtype=torch.bfloat16))

        # 64×64 identity matrix for in-place GELU pass
        identity = torch.eye(ENC_C0P, dtype=torch.bfloat16)
        self.IDENTITY_DRAM = self.allocate_params_dram(ENC_C0P * ENC_C0P * _BPE, "identity64")
        self.dma_to_accelerator_memory(self.IDENTITY_DRAM, identity.reshape(-1))

        # ---- Stage 0 MBConv shared zero pad (256 channels) ----
        self.S0_ZERO_DRAM = self.allocate_params_dram(ENC_S0_C_EXP * _BPE, "s0_zero")
        self.dma_to_accelerator_memory(self.S0_ZERO_DRAM,
                                       torch.zeros(ENC_S0_C_EXP, dtype=torch.bfloat16))
        # Zero row for depthwise boundary padding: W*BLK zeros (one full input row, one channel block)
        self.S0_ZERO_ROW_DRAM = self.allocate_params_dram(ENC_S0_W * 64 * _BPE, "s0_zero_row")
        self.dma_to_accelerator_memory(self.S0_ZERO_ROW_DRAM,
                                       torch.zeros(ENC_S0_W * 64, dtype=torch.bfloat16))

        # Stage 0 activations: (256*256, 256) expand buffer, (256*256, 64) output
        self.S0_EXP_DRAM = self.allocate_tensor_dram(
            ENC_S0_H * ENC_S0_W * ENC_S0_C_EXP * _BPE, "s0_exp")
        _dw_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9 * 64 + 64))
        self.S0_IM2COL   = self.allocate_tensor_dram(
            (_dw_chunk * 9 * 64 + _dw_chunk * 64) * _BPE, "s0_im2col")

        def _load_s0_conv1(bi):
            pfx = f"image_encoder.layers.0.blocks.{bi}.conv1"
            w = sd[f"{pfx}.c.weight"].float()   # (256, 64, 1, 1)
            wf, bf = _bn_fold(w, sd[f"{pfx}.bn.weight"].float(),
                               sd[f"{pfx}.bn.bias"].float(),
                               sd[f"{pfx}.bn.running_mean"].float(),
                               sd[f"{pfx}.bn.running_var"].float())
            # 1×1 conv: weight is already (C_out, C_in) after reshape
            w_flat = wf.reshape(ENC_S0_C_EXP, ENC_C0P).to(torch.bfloat16)
            w_addr = self.allocate_params_dram(w_flat.numel() * _BPE, f"s0b{bi}c1w")
            b_addr = self.allocate_params_dram(ENC_S0_C_EXP * _BPE,  f"s0b{bi}c1b")
            self.dma_to_accelerator_memory(w_addr, w_flat.reshape(-1))
            self.dma_to_accelerator_memory(b_addr, bf.to(torch.bfloat16))
            return w_addr, b_addr

        self.S0B0_C1W, self.S0B0_C1B = _load_s0_conv1(0)

        # Stage 0 Block 0 conv2: depthwise 3×3 (256→256) + GELU
        def _load_s0_conv2(bi):
            pfx = f"image_encoder.layers.0.blocks.{bi}.conv2"
            w = sd[f"{pfx}.c.weight"].float()   # (256, 1, 3, 3)
            wf, bf = _bn_fold(w, sd[f"{pfx}.bn.weight"].float(),
                               sd[f"{pfx}.bn.bias"].float(),
                               sd[f"{pfx}.bn.running_mean"].float(),
                               sd[f"{pfx}.bn.running_var"].float())
            # build 4 block-diagonal matrices (64, 9*64), stored contiguously
            W_bd = torch.zeros(4, 64, 9 * 64, dtype=torch.bfloat16)
            for blk in range(4):
                for c in range(64):
                    c_abs = blk * 64 + c
                    for ki in range(9):
                        W_bd[blk, c, ki * 64 + c] = wf[c_abs, 0, ki // 3, ki % 3]
            w_addr = self.allocate_params_dram(W_bd.numel() * _BPE, f"s0b{bi}c2w")
            b_addr = self.allocate_params_dram(ENC_S0_C_EXP * _BPE,  f"s0b{bi}c2b")
            self.dma_to_accelerator_memory(w_addr, W_bd.reshape(-1))
            self.dma_to_accelerator_memory(b_addr, bf.to(torch.bfloat16))
            return w_addr, b_addr

        self.S0B0_C2W, self.S0B0_C2B = _load_s0_conv2(0)

        # Stage 0 Block 0 conv3: 1×1 project (256→64)
        def _load_s0_conv3(bi):
            pfx = f"image_encoder.layers.0.blocks.{bi}.conv3"
            w = sd[f"{pfx}.c.weight"].float()   # (64, 256, 1, 1)
            wf, bf = _bn_fold(w, sd[f"{pfx}.bn.weight"].float(),
                               sd[f"{pfx}.bn.bias"].float(),
                               sd[f"{pfx}.bn.running_mean"].float(),
                               sd[f"{pfx}.bn.running_var"].float())
            w_flat = wf.reshape(ENC_C0P, ENC_S0_C_EXP).to(torch.bfloat16)
            w_addr = self.allocate_params_dram(w_flat.numel() * _BPE, f"s0b{bi}c3w")
            b_addr = self.allocate_params_dram(ENC_C0P * _BPE,        f"s0b{bi}c3b")
            self.dma_to_accelerator_memory(w_addr, w_flat.reshape(-1))
            self.dma_to_accelerator_memory(b_addr, bf.to(torch.bfloat16))
            return w_addr, b_addr

        self.S0B0_C3W, self.S0B0_C3B = _load_s0_conv3(0)
        self.S0B1_C1W, self.S0B1_C1B = _load_s0_conv1(1)
        self.S0B1_C2W, self.S0B1_C2B = _load_s0_conv2(1)
        self.S0B1_C3W, self.S0B1_C3B = _load_s0_conv3(1)

        # ---- PatchMerging 0→1: (256×256,64) → (128×128,128) ----
        # conv1: 1×1 (64→128) + GELU
        pm01_pfx = "image_encoder.layers.0.downsample"
        pm01_w1 = sd[f"{pm01_pfx}.conv1.c.weight"].float()  # (128, 64, 1, 1)
        pm01_w1f, pm01_b1f = _bn_fold(
            pm01_w1, sd[f"{pm01_pfx}.conv1.bn.weight"].float(),
            sd[f"{pm01_pfx}.conv1.bn.bias"].float(),
            sd[f"{pm01_pfx}.conv1.bn.running_mean"].float(),
            sd[f"{pm01_pfx}.conv1.bn.running_var"].float())
        # (128, 64): already aligned, use as-is
        pm01_w1_flat = pm01_w1f.reshape(ENC_S1_C, ENC_C0P).to(torch.bfloat16)

        # conv2: dw 3×3 stride2 (128→128) + GELU; C=128 = 2 blocks of 64
        pm01_w2 = sd[f"{pm01_pfx}.conv2.c.weight"].float()  # (128, 1, 3, 3)
        pm01_w2f, pm01_b2f = _bn_fold(
            pm01_w2, sd[f"{pm01_pfx}.conv2.bn.weight"].float(),
            sd[f"{pm01_pfx}.conv2.bn.bias"].float(),
            sd[f"{pm01_pfx}.conv2.bn.running_mean"].float(),
            sd[f"{pm01_pfx}.conv2.bn.running_var"].float())
        PM01_NBLK = ENC_S1_C // 64   # 2
        W_pm01_bd = torch.zeros(PM01_NBLK, 64, 9 * 64, dtype=torch.bfloat16)
        for blk in range(PM01_NBLK):
            for c in range(64):
                c_abs = blk * 64 + c
                for ki in range(9):
                    W_pm01_bd[blk, c, ki * 64 + c] = pm01_w2f[c_abs, 0, ki // 3, ki % 3]

        # conv3: 1×1 (128→128) — no GELU
        pm01_w3 = sd[f"{pm01_pfx}.conv3.c.weight"].float()  # (128, 128, 1, 1)
        pm01_w3f, pm01_b3f = _bn_fold(
            pm01_w3, sd[f"{pm01_pfx}.conv3.bn.weight"].float(),
            sd[f"{pm01_pfx}.conv3.bn.bias"].float(),
            sd[f"{pm01_pfx}.conv3.bn.running_mean"].float(),
            sd[f"{pm01_pfx}.conv3.bn.running_var"].float())
        pm01_w3_flat = pm01_w3f.reshape(ENC_S1_C, ENC_S1_C).to(torch.bfloat16)

        # upload PM01 weights
        def _ap(t, tag):
            a = self.allocate_params_dram(t.numel() * _BPE, tag)
            self.dma_to_accelerator_memory(a, t.reshape(-1))
            return a

        self.PM01_W1_DRAM = _ap(pm01_w1_flat, "pm01_w1")
        self.PM01_B1_DRAM = _ap(pm01_b1f.to(torch.bfloat16), "pm01_b1")
        self.PM01_W2_DRAM = _ap(W_pm01_bd, "pm01_w2")
        self.PM01_B2_DRAM = _ap(pm01_b2f.to(torch.bfloat16), "pm01_b2")
        self.PM01_W3_DRAM = _ap(pm01_w3_flat, "pm01_w3")
        self.PM01_B3_DRAM = _ap(pm01_b3f.to(torch.bfloat16), "pm01_b3")
        self.PM01_ZERO_DRAM = _ap(torch.zeros(ENC_S1_C, dtype=torch.bfloat16), "pm01_zero")

        # depthwise output buffer: (256×256, 256)
        self.S0_DW_DRAM = self.allocate_tensor_dram(
            ENC_S0_H * ENC_S0_W * ENC_S0_C_EXP * _BPE, "s0_dw")
        # conv3 + residual output: (256×256, 64) — reuse PE_OUT_DRAM after patch_embed is done
        # allocate a separate S0_OUT_DRAM to hold block 0 output before block 1 input
        self.S0B0_OUT_DRAM = self.allocate_tensor_dram(
            ENC_S0_H * ENC_S0_W * ENC_C0P * _BPE, "s0b0_out")
        self.S0B1_OUT_DRAM = self.allocate_tensor_dram(
            ENC_S0_H * ENC_S0_W * ENC_C0P * _BPE, "s0b1_out")

        # PM01 activation buffers
        # conv1 out: (256×256, 128)
        self.PM01_EXP_DRAM = self.allocate_tensor_dram(
            ENC_S0_H * ENC_S0_W * ENC_S1_C * _BPE, "pm01_exp")
        # conv2 out: (128×128, 128)
        self.PM01_DW_DRAM = self.allocate_tensor_dram(
            ENC_S1_H * ENC_S1_W * ENC_S1_C * _BPE, "pm01_dw")
        # conv3 out: (128×128, 128)
        self.PM01_OUT_DRAM = self.allocate_tensor_dram(
            ENC_S1_H * ENC_S1_W * ENC_S1_C * _BPE, "pm01_out")
        # im2col scratch for PM01 depthwise (128-channel, stride-2)
        _pm01_dw_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9 * 64 + 64))
        self.PM01_IM2COL_DRAM = self.allocate_tensor_dram(
            (_pm01_dw_chunk * 9 * 64 + _pm01_dw_chunk * 64) * _BPE, "pm01_im2col")

        # ---- Stage 1: 2× TinyViTBlock (128×128, C=128, heads=4, ws=7) ----
        # Precompute ab_idxs for relative position bias
        _ws = ENC_S1_WS; _N = _ws * _ws
        _pts = list(itertools.product(range(_ws), range(_ws)))
        _offsets = {}; _idxs = []
        for p1 in _pts:
            for p2 in _pts:
                off = (abs(p1[0]-p2[0]), abs(p1[1]-p2[1]))
                if off not in _offsets: _offsets[off] = len(_offsets)
                _idxs.append(_offsets[off])
        _ab_idxs = torch.tensor(_idxs).view(_N, _N)

        def _load_s1_block(bi):
            pfx = f"image_encoder.layers.1.blocks.{bi}"
            # attn norm
            an_g = sd[f"{pfx}.attn.norm.weight"].to(torch.bfloat16)
            an_b = sd[f"{pfx}.attn.norm.bias"].to(torch.bfloat16)
            # qkv: split into W_q, W_k, W_v each (C, C)
            qkv_w = sd[f"{pfx}.attn.qkv.weight"].float()   # (384, 128)
            qkv_b = sd[f"{pfx}.attn.qkv.bias"].float()     # (384,)
            W3 = qkv_w.reshape(ENC_S1_HEADS, 3, ENC_S1_HEAD_DIM, ENC_S1_C)  # (4,3,32,128)
            b3 = qkv_b.reshape(ENC_S1_HEADS, 3, ENC_S1_HEAD_DIM)
            W_q = W3[:, 0].reshape(ENC_S1_C, ENC_S1_C).to(torch.bfloat16)
            W_k = W3[:, 1].reshape(ENC_S1_C, ENC_S1_C).to(torch.bfloat16)
            W_v = W3[:, 2].reshape(ENC_S1_C, ENC_S1_C).to(torch.bfloat16)
            b_q = b3[:, 0].reshape(ENC_S1_C).to(torch.bfloat16)
            b_k = b3[:, 1].reshape(ENC_S1_C).to(torch.bfloat16)
            b_v = b3[:, 2].reshape(ENC_S1_C).to(torch.bfloat16)
            # relative position bias: (heads, WIN_REAL, WIN_REAL) → pad to (heads, WIN_PAD, WIN_PAD)
            ab = sd[f"{pfx}.attn.attention_biases"].float()  # (4, 49)
            bias_real = ab[:, _ab_idxs]   # (4, 49, 49)
            bias_pad = torch.full((ENC_S1_HEADS, ENC_S1_WIN_PAD, ENC_S1_WIN_PAD),
                                  float('-inf'), dtype=torch.float32)
            bias_pad[:, :_N, :_N] = bias_real
            bias_pad[:, :_N, _N:] = float('-inf')
            bias_pad[:, _N:, :]   = 0.0
            bias_pad = bias_pad.to(torch.bfloat16)
            # proj
            proj_w = sd[f"{pfx}.attn.proj.weight"].to(torch.bfloat16)   # (128, 128)
            proj_b = sd[f"{pfx}.attn.proj.bias"].to(torch.bfloat16)     # (128,)
            # local_conv: depthwise 3×3, BN-fold, block-diagonal
            lc_w = sd[f"{pfx}.local_conv.c.weight"].float()  # (128, 1, 3, 3)
            lc_wf, lc_bf = _bn_fold(
                lc_w, sd[f"{pfx}.local_conv.bn.weight"].float(),
                sd[f"{pfx}.local_conv.bn.bias"].float(),
                sd[f"{pfx}.local_conv.bn.running_mean"].float(),
                sd[f"{pfx}.local_conv.bn.running_var"].float())
            _nblk = ENC_S1_C // 64
            W_lc = torch.zeros(_nblk, 64, 9*64, dtype=torch.bfloat16)
            for blk in range(_nblk):
                for c in range(64):
                    c_abs = blk * 64 + c
                    for ki in range(9):
                        W_lc[blk, c, ki*64+c] = lc_wf[c_abs, 0, ki//3, ki%3]
            # mlp norm + fc1 + fc2
            mn_g = sd[f"{pfx}.mlp.norm.weight"].to(torch.bfloat16)
            mn_b = sd[f"{pfx}.mlp.norm.bias"].to(torch.bfloat16)
            fc1_w = sd[f"{pfx}.mlp.fc1.weight"].to(torch.bfloat16)   # (512, 128)
            fc1_b = sd[f"{pfx}.mlp.fc1.bias"].to(torch.bfloat16)     # (512,)
            fc2_w = sd[f"{pfx}.mlp.fc2.weight"].to(torch.bfloat16)   # (128, 512)
            fc2_b = sd[f"{pfx}.mlp.fc2.bias"].to(torch.bfloat16)     # (128,)
            # upload
            d = {}
            d["an_g"]   = _ap(an_g, f"s1b{bi}_an_g")
            d["an_b"]   = _ap(an_b, f"s1b{bi}_an_b")
            d["W_q"]    = _ap(W_q,  f"s1b{bi}_Wq")
            d["b_q"]    = _ap(b_q,  f"s1b{bi}_bq")
            d["W_k"]    = _ap(W_k,  f"s1b{bi}_Wk")
            d["b_k"]    = _ap(b_k,  f"s1b{bi}_bk")
            d["W_v"]    = _ap(W_v,  f"s1b{bi}_Wv")
            d["b_v"]    = _ap(b_v,  f"s1b{bi}_bv")
            d["bias"]   = _ap(bias_pad, f"s1b{bi}_bias")
            d["proj_w"] = _ap(proj_w, f"s1b{bi}_projw")
            d["proj_b"] = _ap(proj_b, f"s1b{bi}_projb")
            d["lc_w"]   = _ap(W_lc, f"s1b{bi}_lcw")
            d["lc_b"]   = _ap(lc_bf.to(torch.bfloat16), f"s1b{bi}_lcb")
            d["lc_zero"]= _ap(torch.zeros(ENC_S1_C, dtype=torch.bfloat16), f"s1b{bi}_lczero")
            d["mn_g"]   = _ap(mn_g, f"s1b{bi}_mn_g")
            d["mn_b"]   = _ap(mn_b, f"s1b{bi}_mn_b")
            d["fc1_w"]  = _ap(fc1_w, f"s1b{bi}_fc1w")
            d["fc1_b"]  = _ap(fc1_b, f"s1b{bi}_fc1b")
            d["fc2_w"]  = _ap(fc2_w, f"s1b{bi}_fc2w")
            d["fc2_b"]  = _ap(fc2_b, f"s1b{bi}_fc2b")
            return d

        self.S1B = [_load_s1_block(0), _load_s1_block(1)]

        # Stage 1 activation buffers (shared across both blocks)
        _NTOK = ENC_S1_NWIN * ENC_S1_WIN_PAD   # 361*64 = 23104
        _HW1  = ENC_S1_H * ENC_S1_W            # 16384
        self.S1_WIN_DRAM    = self.allocate_tensor_dram(_NTOK * ENC_S1_C * _BPE,           "s1_win")
        # Q/K/V projections land HEAD-PADDED, (NTOK, heads*HEAD_PAD): the matmul's strip
        # write-back puts each head's 32 real lanes at the start of its 64-lane slot.
        _QKV_BUF = _NTOK * ENC_S1_HEADS * ENC_S1_HEAD_PAD
        self.S1_Q_DRAM      = self.allocate_tensor_dram(_QKV_BUF * _BPE,                   "s1_q")
        self.S1_K_DRAM      = self.allocate_tensor_dram(_QKV_BUF * _BPE,                   "s1_k")
        self.S1_V_DRAM      = self.allocate_tensor_dram(_QKV_BUF * _BPE,                   "s1_v")
        # after multihead split: (heads, NTOK, HEAD_PAD)
        _HEAD_BUF = ENC_S1_HEADS * _NTOK * ENC_S1_HEAD_PAD
        self.S1_Q_HEAD_DRAM = self.allocate_tensor_dram(_HEAD_BUF * _BPE,                  "s1_q_head")
        self.S1_K_HEAD_DRAM = self.allocate_tensor_dram(_HEAD_BUF * _BPE,                  "s1_k_head")
        self.S1_V_HEAD_DRAM = self.allocate_tensor_dram(_HEAD_BUF * _BPE,                  "s1_v_head")
        self.S1_ATTN_DRAM   = self.allocate_tensor_dram(_HEAD_BUF * _BPE,                  "s1_attn")
        # scratch for flash attention: scratch_stride = HEAD_PAD*WIN_PAD + WIN_PAD*WIN_PAD = 8192
        _SCRATCH = ENC_S1_NWIN * (ENC_S1_HEAD_PAD*ENC_S1_WIN_PAD + ENC_S1_WIN_PAD**2)
        self.S1_FLASH_SCRATCH = self.allocate_tensor_dram(_SCRATCH * _BPE,                 "s1_fscr")
        # multihead reshape/merge temp: (NTOK, heads*HEAD_PAD)
        self.S1_MH_TEMP     = self.allocate_tensor_dram(_NTOK * ENC_S1_HEADS * ENC_S1_HEAD_PAD * _BPE, "s1_mh_tmp")
        self.S1_MERGED_DRAM = self.allocate_tensor_dram(_NTOK * ENC_S1_C * _BPE,           "s1_merged")
        self.S1_PROJ_DRAM   = self.allocate_tensor_dram(_NTOK * ENC_S1_C * _BPE,           "s1_proj")
        self.S1_REV_DRAM    = self.allocate_tensor_dram(_HW1  * ENC_S1_C * _BPE,           "s1_rev")
        # local_conv im2col scratch
        _lc_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9*64 + 64))
        self.S1_LC_IM2COL   = self.allocate_tensor_dram((_lc_chunk*9*64 + _lc_chunk*64)*_BPE, "s1_lc_im2col")
        self.S1_LN_DRAM     = self.allocate_tensor_dram(_NTOK * ENC_S1_C * _BPE,           "s1_ln")
        self.S1_MLP_FC1_DRAM= self.allocate_tensor_dram(_HW1 * ENC_S1_MLP_HID * _BPE,     "s1_fc1")
        # block outputs: (HW, C)
        self.S1B0_OUT_DRAM  = self.allocate_tensor_dram(_HW1 * ENC_S1_C * _BPE,            "s1b0_out")
        self.S1B1_OUT_DRAM  = self.allocate_tensor_dram(_HW1 * ENC_S1_C * _BPE,            "s1b1_out")

        # ---- PatchMerging 1→2: (128×128,128) → (64×64,160) padded to 192 ----
        # C=160 is not a multiple of 64; pad all weights/buffers to C_PAD=192 throughout PM12+S2.
        pm12_pfx = "image_encoder.layers.1.downsample"
        _C_in = ENC_S1_C; _C_real = ENC_S2_C; _CP = ENC_S2_C_PAD  # 128, 160, 192

        pm12_w1 = sd[f"{pm12_pfx}.conv1.c.weight"].float()   # (160,128,1,1)
        pm12_w1f, pm12_b1f = _bn_fold(
            pm12_w1, sd[f"{pm12_pfx}.conv1.bn.weight"].float(),
            sd[f"{pm12_pfx}.conv1.bn.bias"].float(),
            sd[f"{pm12_pfx}.conv1.bn.running_mean"].float(),
            sd[f"{pm12_pfx}.conv1.bn.running_var"].float())
        # pad output dim 160→192: zero rows for channels 160-191
        W_pm12_w1 = torch.zeros(_CP, _C_in, dtype=torch.bfloat16)
        W_pm12_w1[:_C_real] = pm12_w1f.reshape(_C_real, _C_in).to(torch.bfloat16)
        B_pm12_b1 = torch.zeros(_CP, dtype=torch.bfloat16)
        B_pm12_b1[:_C_real] = pm12_b1f.to(torch.bfloat16)

        pm12_w2 = sd[f"{pm12_pfx}.conv2.c.weight"].float()   # (160,1,3,3)
        pm12_w2f, pm12_b2f = _bn_fold(
            pm12_w2, sd[f"{pm12_pfx}.conv2.bn.weight"].float(),
            sd[f"{pm12_pfx}.conv2.bn.bias"].float(),
            sd[f"{pm12_pfx}.conv2.bn.running_mean"].float(),
            sd[f"{pm12_pfx}.conv2.bn.running_var"].float())
        # 3 blocks of 64; last block channels 160-191 get zero weights
        PM12_NBLK = _CP // 64   # 3
        W_pm12_bd = torch.zeros(PM12_NBLK, 64, 9 * 64, dtype=torch.bfloat16)
        for blk in range(PM12_NBLK):
            for c in range(64):
                c_abs = blk * 64 + c
                if c_abs < _C_real:
                    for ki in range(9):
                        W_pm12_bd[blk, c, ki * 64 + c] = pm12_w2f[c_abs, 0, ki // 3, ki % 3]
        B_pm12_b2 = torch.zeros(_CP, dtype=torch.bfloat16)
        B_pm12_b2[:_C_real] = pm12_b2f.to(torch.bfloat16)

        pm12_w3 = sd[f"{pm12_pfx}.conv3.c.weight"].float()   # (160,160,1,1)
        pm12_w3f, pm12_b3f = _bn_fold(
            pm12_w3, sd[f"{pm12_pfx}.conv3.bn.weight"].float(),
            sd[f"{pm12_pfx}.conv3.bn.bias"].float(),
            sd[f"{pm12_pfx}.conv3.bn.running_mean"].float(),
            sd[f"{pm12_pfx}.conv3.bn.running_var"].float())
        # pad (160,160)→(192,192): real weights in top-left, zeros elsewhere
        W_pm12_w3 = torch.zeros(_CP, _CP, dtype=torch.bfloat16)
        W_pm12_w3[:_C_real, :_C_real] = pm12_w3f.reshape(_C_real, _C_real).to(torch.bfloat16)
        B_pm12_b3 = torch.zeros(_CP, dtype=torch.bfloat16)
        B_pm12_b3[:_C_real] = pm12_b3f.to(torch.bfloat16)

        self.PM12_W1_DRAM  = _ap(W_pm12_w1,                              "pm12_w1")
        self.PM12_B1_DRAM  = _ap(B_pm12_b1,                              "pm12_b1")
        self.PM12_W2_DRAM  = _ap(W_pm12_bd,                              "pm12_w2")
        self.PM12_B2_DRAM  = _ap(B_pm12_b2,                              "pm12_b2")
        self.PM12_W3_DRAM  = _ap(W_pm12_w3,                              "pm12_w3")
        self.PM12_B3_DRAM  = _ap(B_pm12_b3,                              "pm12_b3")
        self.PM12_ZERO_DRAM= _ap(torch.zeros(_CP, dtype=torch.bfloat16), "pm12_zero")

        # PM12 activation buffers — all use C_PAD=192
        _HW2 = ENC_S2_H * ENC_S2_W
        self.PM12_EXP_DRAM = self.allocate_tensor_dram(_HW1 * _CP * _BPE,  "pm12_exp")   # (128×128,192)
        self.PM12_DW_DRAM  = self.allocate_tensor_dram(_HW2 * _CP * _BPE,  "pm12_dw")    # (64×64,192)
        self.PM12_OUT_DRAM = self.allocate_tensor_dram(_HW2 * _CP * _BPE,  "pm12_out")   # (64×64,192)
        _pm12_dw_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9 * 64 + 64))
        self.PM12_IM2COL_DRAM = self.allocate_tensor_dram(
            (_pm12_dw_chunk * 9 * 64 + _pm12_dw_chunk * 64) * _BPE, "pm12_im2col")

        # ---- Stage 2: 6× TinyViTBlock (64×64, C=160 padded to 192, heads=5, ws=14) ----
        import math as _math
        _S2_LN_SCALE = _math.sqrt(ENC_S2_C / ENC_S2_C_PAD)   # sqrt(160/192)
        _CP2 = ENC_S2_C_PAD    # 192
        _C2  = ENC_S2_C        # 160
        _HD2 = ENC_S2_HEAD_DIM # 32
        _HP2 = ENC_S2_HEAD_PAD # 64
        _H2  = ENC_S2_HEADS    # 5
        _N2  = ENC_S2_WS * ENC_S2_WS  # 196

        _pts2 = list(itertools.product(range(ENC_S2_WS), range(ENC_S2_WS)))
        _offsets2 = {}; _idxs2 = []
        for _p1 in _pts2:
            for _p2 in _pts2:
                _o = (abs(_p1[0]-_p2[0]), abs(_p1[1]-_p2[1]))
                if _o not in _offsets2: _offsets2[_o] = len(_offsets2)
                _idxs2.append(_offsets2[_o])
        _ab_idxs2 = torch.tensor(_idxs2).view(_N2, _N2)

        def _pad_s2_w(w_raw, out_dim=_CP2, in_dim=_CP2):
            w = torch.zeros(out_dim, in_dim, dtype=torch.bfloat16)
            w[:w_raw.shape[0], :w_raw.shape[1]] = w_raw.to(torch.bfloat16)
            return w

        def _load_s2_block(bi):
            pfx = f"image_encoder.layers.2.blocks.{bi}"
            # attn norm — gamma scaled by sqrt(160/192) to correct LN RMS with 32 zero-padded channels
            an_g = torch.zeros(_CP2, dtype=torch.bfloat16)
            an_g[:_C2] = (sd[f"{pfx}.attn.norm.weight"].float() * _S2_LN_SCALE).to(torch.bfloat16)
            an_b = torch.zeros(_CP2, dtype=torch.bfloat16)
            an_b[:_C2] = sd[f"{pfx}.attn.norm.bias"].to(torch.bfloat16)
            # qkv: (480, 160) → split W_q/W_k/W_v each padded (192, 192)
            qkv_w = sd[f"{pfx}.attn.qkv.weight"].float()   # (480, 160)
            qkv_b = sd[f"{pfx}.attn.qkv.bias"].float()     # (480,)
            W3 = qkv_w.reshape(_H2, 3, _HD2, _C2)
            b3 = qkv_b.reshape(_H2, 3, _HD2)
            W_q = _pad_s2_w(W3[:, 0].reshape(_C2, _C2))
            W_k = _pad_s2_w(W3[:, 1].reshape(_C2, _C2))
            W_v = _pad_s2_w(W3[:, 2].reshape(_C2, _C2))
            def _pad_b2(b_raw):
                b = torch.zeros(_CP2, dtype=torch.bfloat16)
                b[:_C2] = b_raw.reshape(_C2).to(torch.bfloat16)
                return b
            b_q = _pad_b2(b3[:, 0])
            b_k = _pad_b2(b3[:, 1])
            b_v = _pad_b2(b3[:, 2])
            # attention bias: (5, num_unique) → padded (5, WIN_PAD, WIN_PAD)
            ab = sd[f"{pfx}.attn.attention_biases"].float()
            bias_real = ab[:, _ab_idxs2]   # (5, 196, 196)
            bias_pad = torch.full((_H2, ENC_S2_WIN_PAD, ENC_S2_WIN_PAD), float('-inf'), dtype=torch.float32)
            bias_pad[:, :_N2, :_N2] = bias_real
            bias_pad[:, :_N2, _N2:] = float('-inf')
            bias_pad[:, _N2:, :]    = 0.0
            bias_pad = bias_pad.to(torch.bfloat16)
            # proj: (160,160) → (192,192)
            proj_w = _pad_s2_w(sd[f"{pfx}.attn.proj.weight"].float().reshape(_C2, _C2))
            proj_b = _pad_b2(sd[f"{pfx}.attn.proj.bias"].float())
            # local_conv: (160,1,3,3) → 3 blocks of 64 (last block all-zero)
            lc_w = sd[f"{pfx}.local_conv.c.weight"].float()
            lc_wf, lc_bf = _bn_fold(
                lc_w, sd[f"{pfx}.local_conv.bn.weight"].float(),
                sd[f"{pfx}.local_conv.bn.bias"].float(),
                sd[f"{pfx}.local_conv.bn.running_mean"].float(),
                sd[f"{pfx}.local_conv.bn.running_var"].float())
            _nblk2 = _CP2 // 64   # 3
            W_lc = torch.zeros(_nblk2, 64, 9*64, dtype=torch.bfloat16)
            for blk in range(_nblk2):
                for c in range(64):
                    c_abs = blk*64 + c
                    if c_abs < _C2:
                        for ki in range(9):
                            W_lc[blk, c, ki*64+c] = lc_wf[c_abs, 0, ki//3, ki%3]
            # mlp norm — gamma scaled
            mn_g = torch.zeros(_CP2, dtype=torch.bfloat16)
            mn_g[:_C2] = (sd[f"{pfx}.mlp.norm.weight"].float() * _S2_LN_SCALE).to(torch.bfloat16)
            mn_b = torch.zeros(_CP2, dtype=torch.bfloat16)
            mn_b[:_C2] = sd[f"{pfx}.mlp.norm.bias"].to(torch.bfloat16)
            # fc1: (640,160) → (640,192): zeros for input cols 160-191
            fc1_w = torch.zeros(ENC_S2_MLP_HID, _CP2, dtype=torch.bfloat16)
            fc1_w[:, :_C2] = sd[f"{pfx}.mlp.fc1.weight"].to(torch.bfloat16)
            fc1_b = sd[f"{pfx}.mlp.fc1.bias"].to(torch.bfloat16)   # (640,)
            # fc2: (160,640) → (192,640): zeros for output rows 160-191
            fc2_w = torch.zeros(_CP2, ENC_S2_MLP_HID, dtype=torch.bfloat16)
            fc2_w[:_C2, :] = sd[f"{pfx}.mlp.fc2.weight"].to(torch.bfloat16)
            fc2_b = torch.zeros(_CP2, dtype=torch.bfloat16)
            fc2_b[:_C2] = sd[f"{pfx}.mlp.fc2.bias"].to(torch.bfloat16)
            d = {}
            d["an_g"]    = _ap(an_g,  f"s2b{bi}_an_g")
            d["an_b"]    = _ap(an_b,  f"s2b{bi}_an_b")
            d["W_q"]     = _ap(W_q,   f"s2b{bi}_Wq")
            d["b_q"]     = _ap(b_q,   f"s2b{bi}_bq")
            d["W_k"]     = _ap(W_k,   f"s2b{bi}_Wk")
            d["b_k"]     = _ap(b_k,   f"s2b{bi}_bk")
            d["W_v"]     = _ap(W_v,   f"s2b{bi}_Wv")
            d["b_v"]     = _ap(b_v,   f"s2b{bi}_bv")
            d["bias"]    = _ap(bias_pad, f"s2b{bi}_bias")
            d["proj_w"]  = _ap(proj_w,  f"s2b{bi}_projw")
            d["proj_b"]  = _ap(proj_b,  f"s2b{bi}_projb")
            d["lc_w"]    = _ap(W_lc,  f"s2b{bi}_lcw")
            d["lc_b"]    = _ap(lc_bf.to(torch.bfloat16), f"s2b{bi}_lcb")
            d["lc_zero"] = _ap(torch.zeros(_CP2, dtype=torch.bfloat16), f"s2b{bi}_lczero")
            d["mn_g"]    = _ap(mn_g,  f"s2b{bi}_mn_g")
            d["mn_b"]    = _ap(mn_b,  f"s2b{bi}_mn_b")
            d["fc1_w"]   = _ap(fc1_w, f"s2b{bi}_fc1w")
            d["fc1_b"]   = _ap(fc1_b, f"s2b{bi}_fc1b")
            d["fc2_w"]   = _ap(fc2_w, f"s2b{bi}_fc2w")
            d["fc2_b"]   = _ap(fc2_b, f"s2b{bi}_fc2b")
            return d

        self.S2B = [_load_s2_block(bi) for bi in range(6)]

        # Stage 2 activation buffers (shared across all 6 blocks)
        _NTOK2 = ENC_S2_NWIN * ENC_S2_WIN_PAD   # 25 * 256 = 6400
        _HW2   = ENC_S2_H * ENC_S2_W             # 4096
        _HEAD_BUF2 = ENC_S2_HEADS * _NTOK2 * ENC_S2_HEAD_PAD  # 5*6400*64
        self.S2_WIN_DRAM     = self.allocate_tensor_dram(_NTOK2 * _CP2 * _BPE,   "s2_win")
        # Q/K/V projections land head-padded (NTOK, 5*64=320) via the strip write-back.
        _QKV_BUF2 = _NTOK2 * ENC_S2_HEADS * ENC_S2_HEAD_PAD
        self.S2_Q_DRAM       = self.allocate_tensor_dram(_QKV_BUF2 * _BPE,       "s2_q")
        self.S2_K_DRAM       = self.allocate_tensor_dram(_QKV_BUF2 * _BPE,       "s2_k")
        self.S2_V_DRAM       = self.allocate_tensor_dram(_QKV_BUF2 * _BPE,       "s2_v")
        self.S2_Q_HEAD_DRAM  = self.allocate_tensor_dram(_HEAD_BUF2 * _BPE,      "s2_q_head")
        self.S2_K_HEAD_DRAM  = self.allocate_tensor_dram(_HEAD_BUF2 * _BPE,      "s2_k_head")
        self.S2_V_HEAD_DRAM  = self.allocate_tensor_dram(_HEAD_BUF2 * _BPE,      "s2_v_head")
        self.S2_ATTN_DRAM    = self.allocate_tensor_dram(_HEAD_BUF2 * _BPE,      "s2_attn")
        _SCRATCH2 = ENC_S2_NWIN * (ENC_S2_HEAD_PAD * ENC_S2_WIN_PAD + ENC_S2_WIN_PAD ** 2)
        self.S2_FLASH_SCRATCH = self.allocate_tensor_dram(_SCRATCH2 * _BPE,      "s2_fscr")
        self.S2_MH_TEMP      = self.allocate_tensor_dram(_NTOK2 * ENC_S2_HEADS * ENC_S2_HEAD_PAD * _BPE, "s2_mh_tmp")
        self.S2_UNPAD_TMP    = self.allocate_tensor_dram(_NTOK2 * ENC_S2_C * _BPE, "s2_unpad_tmp")  # (NTOK, 160) compact
        self.S2_MERGED_DRAM  = self.allocate_tensor_dram(_NTOK2 * _CP2 * _BPE,   "s2_merged")
        self.S2_PROJ_DRAM    = self.allocate_tensor_dram(_NTOK2 * _CP2 * _BPE,   "s2_proj")
        self.S2_REV_DRAM     = self.allocate_tensor_dram(_HW2   * _CP2 * _BPE,   "s2_rev")
        _lc2_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9*64 + 64))
        self.S2_LC_IM2COL    = self.allocate_tensor_dram((_lc2_chunk*9*64 + _lc2_chunk*64)*_BPE, "s2_lc_im2col")
        self.S2_LN_DRAM      = self.allocate_tensor_dram(_HW2   * _CP2 * _BPE,   "s2_ln")
        self.S2_MLP_FC1_DRAM = self.allocate_tensor_dram(_HW2   * ENC_S2_MLP_HID * _BPE, "s2_fc1")
        for _bi in range(6):
            setattr(self, f"S2B{_bi}_OUT_DRAM",
                    self.allocate_tensor_dram(_HW2 * _CP2 * _BPE, f"s2b{_bi}_out"))

        # ---- PatchMerging 2→3: (64×64, 160 padded to 192) → (64×64, 320) ----
        # stride=1: no spatial downsampling; 320 = 5×64, no output padding needed
        pm23_pfx = "image_encoder.layers.2.downsample"
        _C23_in  = ENC_S2_C      # 160
        _C23_inp = ENC_S2_C_PAD  # 192 (actual buffer width)
        _C23_out = ENC_S3_C      # 320

        pm23_w1 = sd[f"{pm23_pfx}.conv1.c.weight"].float()   # (320, 160, 1, 1)
        pm23_w1f, pm23_b1f = _bn_fold(
            pm23_w1, sd[f"{pm23_pfx}.conv1.bn.weight"].float(),
            sd[f"{pm23_pfx}.conv1.bn.bias"].float(),
            sd[f"{pm23_pfx}.conv1.bn.running_mean"].float(),
            sd[f"{pm23_pfx}.conv1.bn.running_var"].float())
        # pad input dim 160→192: zeros for cols 160-191
        W_pm23_w1 = torch.zeros(_C23_out, _C23_inp, dtype=torch.bfloat16)
        W_pm23_w1[:, :_C23_in] = pm23_w1f.reshape(_C23_out, _C23_in).to(torch.bfloat16)
        B_pm23_b1 = pm23_b1f.to(torch.bfloat16)   # (320,)

        pm23_w2 = sd[f"{pm23_pfx}.conv2.c.weight"].float()   # (320, 1, 3, 3) dw
        pm23_w2f, pm23_b2f = _bn_fold(
            pm23_w2, sd[f"{pm23_pfx}.conv2.bn.weight"].float(),
            sd[f"{pm23_pfx}.conv2.bn.bias"].float(),
            sd[f"{pm23_pfx}.conv2.bn.running_mean"].float(),
            sd[f"{pm23_pfx}.conv2.bn.running_var"].float())
        _pm23_nblk = _C23_out // 64   # 5
        W_pm23_bd = torch.zeros(_pm23_nblk, 64, 9*64, dtype=torch.bfloat16)
        for blk in range(_pm23_nblk):
            for c in range(64):
                c_abs = blk*64 + c
                for ki in range(9):
                    W_pm23_bd[blk, c, ki*64+c] = pm23_w2f[c_abs, 0, ki//3, ki%3]
        B_pm23_b2 = pm23_b2f.to(torch.bfloat16)   # (320,)

        pm23_w3 = sd[f"{pm23_pfx}.conv3.c.weight"].float()   # (320, 320, 1, 1)
        pm23_w3f, pm23_b3f = _bn_fold(
            pm23_w3, sd[f"{pm23_pfx}.conv3.bn.weight"].float(),
            sd[f"{pm23_pfx}.conv3.bn.bias"].float(),
            sd[f"{pm23_pfx}.conv3.bn.running_mean"].float(),
            sd[f"{pm23_pfx}.conv3.bn.running_var"].float())
        W_pm23_w3 = pm23_w3f.reshape(_C23_out, _C23_out).to(torch.bfloat16)
        B_pm23_b3 = pm23_b3f.to(torch.bfloat16)

        self.PM23_W1_DRAM  = _ap(W_pm23_w1,                               "pm23_w1")
        self.PM23_B1_DRAM  = _ap(B_pm23_b1,                               "pm23_b1")
        self.PM23_W2_DRAM  = _ap(W_pm23_bd,                               "pm23_w2")
        self.PM23_B2_DRAM  = _ap(B_pm23_b2,                               "pm23_b2")
        self.PM23_W3_DRAM  = _ap(W_pm23_w3,                               "pm23_w3")
        self.PM23_B3_DRAM  = _ap(B_pm23_b3,                               "pm23_b3")
        self.PM23_ZERO_DRAM= _ap(torch.zeros(_C23_out, dtype=torch.bfloat16), "pm23_zero")

        # PM23 activation buffers (stride=1: all (HW2, 320))
        self.PM23_EXP_DRAM = self.allocate_tensor_dram(_HW2 * _C23_out * _BPE, "pm23_exp")
        self.PM23_DW_DRAM  = self.allocate_tensor_dram(_HW2 * _C23_out * _BPE, "pm23_dw")
        self.PM23_OUT_DRAM = self.allocate_tensor_dram(_HW2 * _C23_out * _BPE, "pm23_out")
        _pm23_dw_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9*64 + 64))
        self.PM23_IM2COL_DRAM = self.allocate_tensor_dram(
            (_pm23_dw_chunk*9*64 + _pm23_dw_chunk*64)*_BPE, "pm23_im2col")

        # ---- Stage 3: 2× TinyViTBlock (64×64, C=320, heads=10, ws=7) ----
        # C=320=5×64, no padding needed anywhere
        _C3 = ENC_S3_C   # 320

        _ws3 = ENC_S3_WS; _N3 = _ws3 * _ws3
        _pts3 = list(itertools.product(range(_ws3), range(_ws3)))
        _offsets3 = {}; _idxs3 = []
        for _p1 in _pts3:
            for _p2 in _pts3:
                _o = (abs(_p1[0]-_p2[0]), abs(_p1[1]-_p2[1]))
                if _o not in _offsets3: _offsets3[_o] = len(_offsets3)
                _idxs3.append(_offsets3[_o])
        _ab_idxs3 = torch.tensor(_idxs3).view(_N3, _N3)

        def _load_s3_block(bi):
            pfx = f"image_encoder.layers.3.blocks.{bi}"
            an_g = sd[f"{pfx}.attn.norm.weight"].to(torch.bfloat16)
            an_b = sd[f"{pfx}.attn.norm.bias"].to(torch.bfloat16)
            qkv_w = sd[f"{pfx}.attn.qkv.weight"].float()   # (960, 320)
            qkv_b = sd[f"{pfx}.attn.qkv.bias"].float()     # (960,)
            W3 = qkv_w.reshape(ENC_S3_HEADS, 3, ENC_S3_HEAD_DIM, _C3)
            b3 = qkv_b.reshape(ENC_S3_HEADS, 3, ENC_S3_HEAD_DIM)
            W_q = W3[:, 0].reshape(_C3, _C3).to(torch.bfloat16)
            W_k = W3[:, 1].reshape(_C3, _C3).to(torch.bfloat16)
            W_v = W3[:, 2].reshape(_C3, _C3).to(torch.bfloat16)
            b_q = b3[:, 0].reshape(_C3).to(torch.bfloat16)
            b_k = b3[:, 1].reshape(_C3).to(torch.bfloat16)
            b_v = b3[:, 2].reshape(_C3).to(torch.bfloat16)
            ab = sd[f"{pfx}.attn.attention_biases"].float()
            bias_real = ab[:, _ab_idxs3]   # (10, 49, 49)
            bias_pad = torch.full((ENC_S3_HEADS, ENC_S3_WIN_PAD, ENC_S3_WIN_PAD),
                                  float('-inf'), dtype=torch.float32)
            bias_pad[:, :_N3, :_N3] = bias_real
            bias_pad[:, :_N3, _N3:] = float('-inf')
            bias_pad[:, _N3:, :]    = 0.0
            bias_pad = bias_pad.to(torch.bfloat16)
            proj_w = sd[f"{pfx}.attn.proj.weight"].to(torch.bfloat16)   # (320, 320)
            proj_b = sd[f"{pfx}.attn.proj.bias"].to(torch.bfloat16)
            lc_w = sd[f"{pfx}.local_conv.c.weight"].float()  # (320, 1, 3, 3)
            lc_wf, lc_bf = _bn_fold(
                lc_w, sd[f"{pfx}.local_conv.bn.weight"].float(),
                sd[f"{pfx}.local_conv.bn.bias"].float(),
                sd[f"{pfx}.local_conv.bn.running_mean"].float(),
                sd[f"{pfx}.local_conv.bn.running_var"].float())
            _nblk3 = _C3 // 64   # 5
            W_lc = torch.zeros(_nblk3, 64, 9*64, dtype=torch.bfloat16)
            for blk in range(_nblk3):
                for c in range(64):
                    c_abs = blk*64 + c
                    for ki in range(9):
                        W_lc[blk, c, ki*64+c] = lc_wf[c_abs, 0, ki//3, ki%3]
            mn_g = sd[f"{pfx}.mlp.norm.weight"].to(torch.bfloat16)
            mn_b = sd[f"{pfx}.mlp.norm.bias"].to(torch.bfloat16)
            fc1_w = sd[f"{pfx}.mlp.fc1.weight"].to(torch.bfloat16)   # (1280, 320)
            fc1_b = sd[f"{pfx}.mlp.fc1.bias"].to(torch.bfloat16)
            fc2_w = sd[f"{pfx}.mlp.fc2.weight"].to(torch.bfloat16)   # (320, 1280)
            fc2_b = sd[f"{pfx}.mlp.fc2.bias"].to(torch.bfloat16)
            d = {}
            d["an_g"]    = _ap(an_g,  f"s3b{bi}_an_g")
            d["an_b"]    = _ap(an_b,  f"s3b{bi}_an_b")
            d["W_q"]     = _ap(W_q,   f"s3b{bi}_Wq")
            d["b_q"]     = _ap(b_q,   f"s3b{bi}_bq")
            d["W_k"]     = _ap(W_k,   f"s3b{bi}_Wk")
            d["b_k"]     = _ap(b_k,   f"s3b{bi}_bk")
            d["W_v"]     = _ap(W_v,   f"s3b{bi}_Wv")
            d["b_v"]     = _ap(b_v,   f"s3b{bi}_bv")
            d["bias"]    = _ap(bias_pad, f"s3b{bi}_bias")
            d["proj_w"]  = _ap(proj_w, f"s3b{bi}_projw")
            d["proj_b"]  = _ap(proj_b, f"s3b{bi}_projb")
            d["lc_w"]    = _ap(W_lc,  f"s3b{bi}_lcw")
            d["lc_b"]    = _ap(lc_bf.to(torch.bfloat16), f"s3b{bi}_lcb")
            d["lc_zero"] = _ap(torch.zeros(_C3, dtype=torch.bfloat16), f"s3b{bi}_lczero")
            d["mn_g"]    = _ap(mn_g,  f"s3b{bi}_mn_g")
            d["mn_b"]    = _ap(mn_b,  f"s3b{bi}_mn_b")
            d["fc1_w"]   = _ap(fc1_w, f"s3b{bi}_fc1w")
            d["fc1_b"]   = _ap(fc1_b, f"s3b{bi}_fc1b")
            d["fc2_w"]   = _ap(fc2_w, f"s3b{bi}_fc2w")
            d["fc2_b"]   = _ap(fc2_b, f"s3b{bi}_fc2b")
            return d

        self.S3B = [_load_s3_block(0), _load_s3_block(1)]

        # Stage 3 activation buffers
        _NTOK3 = ENC_S3_NWIN * ENC_S3_WIN_PAD    # 100 * 64 = 6400
        _HW3   = ENC_S3_H * ENC_S3_W             # 4096
        _HEAD_BUF3 = ENC_S3_HEADS * _NTOK3 * ENC_S3_HEAD_PAD  # 10*6400*64
        self.S3_WIN_DRAM     = self.allocate_tensor_dram(_NTOK3 * _C3 * _BPE,    "s3_win")
        # Q/K/V projections land head-padded (NTOK, 10*64) via the strip write-back.
        _QKV_BUF3 = _NTOK3 * ENC_S3_HEADS * ENC_S3_HEAD_PAD
        self.S3_Q_DRAM       = self.allocate_tensor_dram(_QKV_BUF3 * _BPE,       "s3_q")
        self.S3_K_DRAM       = self.allocate_tensor_dram(_QKV_BUF3 * _BPE,       "s3_k")
        self.S3_V_DRAM       = self.allocate_tensor_dram(_QKV_BUF3 * _BPE,       "s3_v")
        self.S3_Q_HEAD_DRAM  = self.allocate_tensor_dram(_HEAD_BUF3 * _BPE,      "s3_q_head")
        self.S3_K_HEAD_DRAM  = self.allocate_tensor_dram(_HEAD_BUF3 * _BPE,      "s3_k_head")
        self.S3_V_HEAD_DRAM  = self.allocate_tensor_dram(_HEAD_BUF3 * _BPE,      "s3_v_head")
        self.S3_ATTN_DRAM    = self.allocate_tensor_dram(_HEAD_BUF3 * _BPE,      "s3_attn")
        _SCRATCH3 = ENC_S3_NWIN * (ENC_S3_HEAD_PAD * ENC_S3_WIN_PAD + ENC_S3_WIN_PAD ** 2)
        self.S3_FLASH_SCRATCH = self.allocate_tensor_dram(_SCRATCH3 * _BPE,      "s3_fscr")
        self.S3_MH_TEMP      = self.allocate_tensor_dram(_NTOK3 * ENC_S3_HEADS * ENC_S3_HEAD_PAD * _BPE, "s3_mh_tmp")
        self.S3_MERGED_DRAM  = self.allocate_tensor_dram(_NTOK3 * _C3 * _BPE,    "s3_merged")
        self.S3_PROJ_DRAM    = self.allocate_tensor_dram(_NTOK3 * _C3 * _BPE,    "s3_proj")
        self.S3_REV_DRAM     = self.allocate_tensor_dram(_HW3   * _C3 * _BPE,    "s3_rev")
        _lc3_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9*64 + 64))
        self.S3_LC_IM2COL    = self.allocate_tensor_dram((_lc3_chunk*9*64 + _lc3_chunk*64)*_BPE, "s3_lc_im2col")
        self.S3_LN_DRAM      = self.allocate_tensor_dram(_HW3   * _C3 * _BPE,    "s3_ln")
        self.S3_MLP_FC1_DRAM = self.allocate_tensor_dram(_HW3   * ENC_S3_MLP_HID * _BPE, "s3_fc1")
        self.S3B0_OUT_DRAM   = self.allocate_tensor_dram(_HW3   * _C3 * _BPE,    "s3b0_out")
        self.S3B1_OUT_DRAM   = self.allocate_tensor_dram(_HW3   * _C3 * _BPE,    "s3b1_out")

        # Shared ATTN_P buffer for PBI flash attention (sized for S2 max: 256² × 2 bytes)
        self.FLASH_ATTN_P_DRAM = self.allocate_tensor_dram(ENC_S2_WIN_PAD * ENC_S2_WIN_PAD * _BPE, "flash_attn_p")

        # ---- Neck: Conv1x1(320→256) → LN → Conv3x3(256→256) → LN ----
        _NECK_C_IN  = ENC_S3_C   # 320
        _NECK_C_OUT = 256        # multiple of 64 ✓
        _NECK_HW    = ENC_S3_H * ENC_S3_W  # 4096

        neck_c1_w  = sd["image_encoder.neck.0.weight"].reshape(_NECK_C_OUT, _NECK_C_IN).to(torch.bfloat16)
        neck_ln1_g = sd["image_encoder.neck.1.weight"].to(torch.bfloat16)
        neck_ln1_b = sd["image_encoder.neck.1.bias"].to(torch.bfloat16)
        # neck.2: (256, 256, 3, 3) → (256, 9*256)
        neck_c3_w  = sd["image_encoder.neck.2.weight"].permute(0, 2, 3, 1).reshape(_NECK_C_OUT, 9 * _NECK_C_OUT).to(torch.bfloat16)
        neck_ln2_g = sd["image_encoder.neck.3.weight"].to(torch.bfloat16)
        neck_ln2_b = sd["image_encoder.neck.3.bias"].to(torch.bfloat16)

        self.NECK_C1_W   = _ap(neck_c1_w,                                          "neck_c1_w")
        self.NECK_LN1_G  = _ap(neck_ln1_g,                                         "neck_ln1_g")
        self.NECK_LN1_B  = _ap(neck_ln1_b,                                         "neck_ln1_b")
        self.NECK_C3_W   = _ap(neck_c3_w,                                          "neck_c3_w")
        self.NECK_LN2_G  = _ap(neck_ln2_g,                                         "neck_ln2_g")
        self.NECK_LN2_B  = _ap(neck_ln2_b,                                         "neck_ln2_b")
        self.NECK_ZERO   = _ap(torch.zeros(_NECK_C_OUT, dtype=torch.bfloat16),     "neck_zero")

        # Activation buffers
        self.NECK_BUF1_DRAM  = self.allocate_tensor_dram(_NECK_HW * _NECK_C_OUT * _BPE, "neck_buf1")
        self.NECK_OUT_DRAM   = self.allocate_tensor_dram(_NECK_HW * _NECK_C_OUT * _BPE, "neck_out")
        _neck_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // (9 * _NECK_C_OUT))
        self.NECK_IM2COL_DRAM = self.allocate_tensor_dram(
            _neck_chunk * 9 * _NECK_C_OUT * _BPE, "neck_im2col")

    def _alloc_param(self, t: torch.Tensor) -> int:
        addr = self.allocate_params_dram(t.numel() * _BPE)
        self.dma_to_accelerator_memory(addr, t.reshape(-1))
        return addr



    def _stage_cfg(self, stage: int) -> dict:
        """Geometry + buffers of one TinyViT stage, for _run_vit_block.

        C is the BUFFER width (LayerNorm N, window/residual/conv channels, proj K=N, MLP K/N);
        QKV_N is the real Q/K/V projection width (HEADS x HEAD_DIM: S2 keeps 160 real lanes in
        its 192-wide rows)."""
        if stage == 1:
            return dict(H=ENC_S1_H, W=ENC_S1_W, C=ENC_S1_C, QKV_N=ENC_S1_C, WS=ENC_S1_WS,
                        NH=ENC_S1_NH, NW=ENC_S1_NW, NWIN=ENC_S1_NWIN, WPAD=ENC_S1_WIN_PAD,
                        HEADS=ENC_S1_HEADS, HD=ENC_S1_HEAD_DIM, HP=ENC_S1_HEAD_PAD,
                        HID=ENC_S1_MLP_HID, s2_merge=False,
                        LN=self.S1_LN_DRAM, WIN=self.S1_WIN_DRAM,
                        Q=self.S1_Q_DRAM, K=self.S1_K_DRAM, V=self.S1_V_DRAM,
                        QH=self.S1_Q_HEAD_DRAM, KH=self.S1_K_HEAD_DRAM, VH=self.S1_V_HEAD_DRAM,
                        ATTN=self.S1_ATTN_DRAM, FSCR=("s1_fscr", self.S1_FLASH_SCRATCH),
                        MH_TEMP=self.S1_MH_TEMP, UNPAD=None, MERGED=self.S1_MERGED_DRAM,
                        PROJ=self.S1_PROJ_DRAM, REV=self.S1_REV_DRAM,
                        LC=("s1_lc_im2col", self.S1_LC_IM2COL), FC1=self.S1_MLP_FC1_DRAM)
        if stage == 2:
            return dict(H=ENC_S2_H, W=ENC_S2_W, C=ENC_S2_C_PAD, QKV_N=ENC_S2_C, WS=ENC_S2_WS,
                        NH=ENC_S2_NH, NW=ENC_S2_NW, NWIN=ENC_S2_NWIN, WPAD=ENC_S2_WIN_PAD,
                        HEADS=ENC_S2_HEADS, HD=ENC_S2_HEAD_DIM, HP=ENC_S2_HEAD_PAD,
                        HID=ENC_S2_MLP_HID, s2_merge=True,
                        LN=self.S2_LN_DRAM, WIN=self.S2_WIN_DRAM,
                        Q=self.S2_Q_DRAM, K=self.S2_K_DRAM, V=self.S2_V_DRAM,
                        QH=self.S2_Q_HEAD_DRAM, KH=self.S2_K_HEAD_DRAM, VH=self.S2_V_HEAD_DRAM,
                        ATTN=self.S2_ATTN_DRAM, FSCR=("s2_fscr", self.S2_FLASH_SCRATCH),
                        MH_TEMP=self.S2_MH_TEMP, UNPAD=self.S2_UNPAD_TMP,
                        MERGED=self.S2_MERGED_DRAM,
                        PROJ=self.S2_PROJ_DRAM, REV=self.S2_REV_DRAM,
                        LC=("s2_lc_im2col", self.S2_LC_IM2COL), FC1=self.S2_MLP_FC1_DRAM)
        assert stage == 3, stage
        return dict(H=ENC_S3_H, W=ENC_S3_W, C=ENC_S3_C, QKV_N=ENC_S3_C, WS=ENC_S3_WS,
                    NH=ENC_S3_NH, NW=ENC_S3_NW, NWIN=ENC_S3_NWIN, WPAD=ENC_S3_WIN_PAD,
                    HEADS=ENC_S3_HEADS, HD=ENC_S3_HEAD_DIM, HP=ENC_S3_HEAD_PAD,
                    HID=ENC_S3_MLP_HID, s2_merge=False,
                    LN=self.S3_LN_DRAM, WIN=self.S3_WIN_DRAM,
                    Q=self.S3_Q_DRAM, K=self.S3_K_DRAM, V=self.S3_V_DRAM,
                    QH=self.S3_Q_HEAD_DRAM, KH=self.S3_K_HEAD_DRAM, VH=self.S3_V_HEAD_DRAM,
                    ATTN=self.S3_ATTN_DRAM, FSCR=("s3_fscr", self.S3_FLASH_SCRATCH),
                    MH_TEMP=self.S3_MH_TEMP, UNPAD=None, MERGED=self.S3_MERGED_DRAM,
                    PROJ=self.S3_PROJ_DRAM, REV=self.S3_REV_DRAM,
                    LC=("s3_lc_im2col", self.S3_LC_IM2COL), FC1=self.S3_MLP_FC1_DRAM)

    def _run_s1_block(self, w: dict, INPUT_DRAM: int, OUTPUT_DRAM: int,
                      gpr_ntok: int = None, gpr_hw: int = None,
                      gpr_flash: int = None, gpr_pbi: int = None) -> None:
        """Stage-1 TinyViTBlock (128x128, C=128, 4 heads, ws=7)."""
        self._run_vit_block(self._stage_cfg(1), w, INPUT_DRAM, OUTPUT_DRAM,
                            gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_pbi=gpr_pbi)

    def _run_s2_block(self, w: dict, INPUT_DRAM: int, OUTPUT_DRAM: int,
                      gpr_ntok: int = None, gpr_hw: int = None,
                      gpr_flash: int = None, gpr_pbi: int = None) -> None:
        """Stage-2 TinyViTBlock: C=160 padded to 192, 5 heads, ws=14."""
        self._run_vit_block(self._stage_cfg(2), w, INPUT_DRAM, OUTPUT_DRAM,
                            gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_pbi=gpr_pbi)

    def _run_s3_block(self, w: dict, INPUT_DRAM: int, OUTPUT_DRAM: int,
                      gpr_ntok: int = None, gpr_hw: int = None,
                      gpr_flash: int = None, gpr_pbi: int = None) -> None:
        """Stage-3 TinyViTBlock: C=320, 10 heads, ws=7. No padding needed."""
        self._run_vit_block(self._stage_cfg(3), w, INPUT_DRAM, OUTPUT_DRAM,
                            gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_pbi=gpr_pbi)

    def _run_vit_block(self, cfg: dict, w: dict, INPUT_DRAM: int, OUTPUT_DRAM: int,
                       gpr_ntok: int = None, gpr_hw: int = None, gpr_pbi: int = None) -> None:
        """One TinyViTBlock: attn -> residual -> local_conv -> mlp+residual.

        Five rounds; at --engines 1 they run back to back on this engine and emit the original
        single-engine stream op for op. Under N engines:

          R1  rows   attn LayerNorm (+ pre-zero this engine's REV rows)
          R2  windows  zero Q/K/V, window partition, Q/K/V proj, head split, Q scale, flash,
                       head merge, proj, window reverse -- all on THIS engine's windows, so
                       the whole attention chain needs no rendezvous inside it
          R3  rows   attention residual            (reverse wrote windows, not rows: fence)
          R4  rows   local 3x3 depthwise conv      (reads a one-row halo of R3's output)
          R5  rows   MLP LayerNorm, fc1, fc2, residual (overwrites rows R4 read as halo)

        "rows" = whole spatial rows (H split over the engines: W pixels each, a multiple of 64
        matrix rows); "windows" = whole attention windows (NWIN split over the engines)."""
        H, W, C = cfg["H"], cfg["W"], cfg["C"]
        HW = H * W
        NWIN, WPAD = cfg["NWIN"], cfg["WPAD"]
        HEADS, HD, HP = cfg["HEADS"], cfg["HD"], cfg["HP"]
        QKV_N, HID = cfg["QKV_N"], cfg["HID"]
        NTOK = NWIN * WPAD
        QROW = HEADS * HP                       # head-padded Q/K/V row (elements)
        head_stride = NTOK * HP * _BPE          # one head of the (heads, NTOK, HP) buffers
        sharded = self._shard_active
        LN, WIN, REV, PROJ, MERGED, FC1 = (cfg["LN"], cfg["WIN"], cfg["REV"], cfg["PROJ"],
                                           cfg["MERGED"], cfg["FC1"])

        def _rows(e):          # this engine's pixel rows: (first pixel, pixel count)
            h0, nh = self._part(H, e)
            return h0 * W, nh * W

        def _set_ntok(ue, n):
            if gpr_ntok is not None:
                ue._isa_reg_counter = gpr_ntok + 1
                ue.reset_inst_ptr_counter()
                ue.generate_instruction_add_set(dst_reg_idx=gpr_ntok, immediate_value=n)

        def _set_hw(ue, n):
            if gpr_hw is not None:
                ue._isa_reg_counter = gpr_hw + 1
                ue.reset_inst_ptr_counter()
                ue.generate_instruction_add_set(dst_reg_idx=gpr_hw, immediate_value=n)

        def _ln_hw(ue, src, dst, g, b, p0, n):
            _reg = gpr_hw if gpr_hw is not None else 14
            ue._isa_reg_counter = _reg + 1
            ue.reset_inst_ptr_counter()
            ue.generate_instruction_add_set(dst_reg_idx=_reg, immediate_value=n)
            ue.layer_norm_core_dram(M=n, N=C, A_DRAM_ADDR=src + p0 * C * _BPE,
                OUTPUT_DRAM_ADDR=dst + p0 * C * _BPE, GAMMA_DRAM_ADDR=g, BETA_DRAM_ADDR=b,
                gpr_M_reg=_reg, ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[C],
                INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[C],
                # epsilon_n = real channel count: S2 runs 160 real channels in 192-wide rows
                # with gamma pre-scaled by sqrt(160/192), so lalu_a = 160 * eps keeps the
                # effective epsilon at LN_EPS for the real channels.
                epsilon=LN_EPS, epsilon_n=QKV_N)

        # ---- R1: attn norm ----
        def r1(ue, e):
            p0, n = _rows(e)
            if n == 0:
                return
            _ln_hw(ue, INPUT_DRAM, LN, w["an_g"], w["an_b"], p0, n)
            if sharded:
                # REV is pre-zeroed before the window reverse. Single-engine does it right
                # before the reverse; split by windows the reverse writes scattered pixel
                # runs, so the rows are zeroed here, a full fence earlier.
                dram_zero_fill(ue, REV + p0 * C * _BPE, n * C)
        self._region(r1)

        # ---- R2: the attention chain on this engine's windows ----
        def r2(ue, e):
            w0, nw = self._part(NWIN, e)
            if nw == 0:
                return
            t0, nt = w0 * WPAD, nw * WPAD

            def _qkv_strip(src, K_in, Wt, b, dst):
                """Q/K/V projection at the REAL width N=QKV_N (for the channel-padded weights
                only the first QKV_N rows/bias lanes are read), written head-padded
                (NTOK, HEADS*HP) by the matmul's strip write-back: strip h (head h's HD columns)
                lands at column h*HP. ``dst`` pad lanes are zeroed below."""
                _set_ntok(ue, nt)
                stride_reg = ue.alloc_isa_reg()
                ue.generate_instruction_add_set(stride_reg, QROW)
                ue.matmat_mul_core(M=nt, K=K_in, N=QKV_N,
                                   A_DRAM_ADDR=src + t0 * K_in * _BPE, B_DRAM_ADDR=Wt,
                                   OUTPUT_DRAM_ADDR=dst + t0 * QROW * _BPE,
                                   C_DRAM_ADDR=b, bias_mode="broadcast_N",
                                   gpr_M_reg=gpr_ntok,
                                   gpr_out_row_stride_reg=stride_reg,
                                   strip_cols=HD, strip_out_stride=HP)
                ue.release_isa_reg()

            for _dst in (cfg["Q"], cfg["K"], cfg["V"]):
                dram_zero_fill(ue, _dst + t0 * QROW * _BPE, nt * QROW)

            window_partition_dram(ue, LN, WIN, H, W, C, cfg["WS"],
                                  **({"win_range": (w0, w0 + nw)} if sharded else {}))

            _qkv_strip(WIN, C, w["W_q"], w["b_q"], cfg["Q"])
            _qkv_strip(WIN, C, w["W_k"], w["b_k"], cfg["K"])
            _qkv_strip(WIN, C, w["W_v"], w["b_v"], cfg["V"])

            for _src, _dst in ((cfg["Q"], cfg["QH"]), (cfg["K"], cfg["KH"]), (cfg["V"], cfg["VH"])):
                multihead_split_heads_pbi(ue, _src, _dst, NTOK, HEADS, HP, gpr_pbi, t0=t0, n=nt)
            if not sharded:
                broadcast_mul_dram(ue, cfg["QH"], SA_SCALE_CORRECTION, HEADS * NTOK * HP)
            else:
                for h in range(HEADS):
                    broadcast_mul_dram(ue, cfg["QH"] + h * head_stride + t0 * HP * _BPE,
                                       SA_SCALE_CORRECTION, nt * HP)

            fscr_name, fscr_addr = cfg["FSCR"]
            for h in range(HEADS):
                off = h * head_stride + t0 * HP * _BPE
                flash_attention_batched_pbi(
                    ue, num_batches=nw, head_dim=HP, seq_len=WPAD,
                    Q_DRAM_ADDR=cfg["QH"] + off,
                    K_DRAM_ADDR=cfg["KH"] + off,
                    V_DRAM_ADDR=cfg["VH"] + off,
                    OUTPUT_DRAM_ADDR=cfg["ATTN"] + off,
                    SCRATCH_DRAM_ADDR=self._pe(fscr_name, fscr_addr, e),
                    ATTN_P_DRAM_ADDR=0,
                    IDENTITY_TRANSPOSE_DRAM_ADDR=self.IDENTITY_DRAM,
                    BIAS_DRAM_ADDR=w["bias"] + h * WPAD * WPAD * _BPE,
                    bias_shared=True, _silent=True, softmax_epsilon=SOFTMAX_EPS)

            if not cfg["s2_merge"]:
                multihead_merge_dram(ue, cfg["ATTN"], MERGED, cfg["MH_TEMP"],
                                     NTOK, HEADS, HD, HP,
                                     **({"t0": t0, "n": nt} if sharded else {}))
            else:
                if not sharded:
                    ue.bf16_permute_core(dim_0=HEADS, dim_1=NTOK, dim_2=HP,
                                         INPUT_DRAM_ADDR=cfg["ATTN"],
                                         OUTPUT_DRAM_ADDR=cfg["MH_TEMP"])
                else:
                    bf16_permute_pbi(ue, cfg["ATTN"], cfg["MH_TEMP"], HEADS, NTOK, HP,
                                     d1_range=(t0, nt))
                # Drop the head pad lanes by DMA: (NTOK, 5*64) -> compact (NTOK, 160), then
                # re-pitch to the channel-padded (NTOK, 192) rows proj_w contracts over
                # (K=C). The 32 pad columns must be ZERO (not stale), so MERGED is cleared
                # first; the PBI row copy writes only the 160 real lanes.
                multihead_unpad_dma(ue, cfg["MH_TEMP"], cfg["UNPAD"],
                                    NTOK, HEADS, HD, HP, t0=t0, n=nt)
                dram_zero_fill(ue, MERGED + t0 * C * _BPE, nt * C)
                pbi_strided_copy(ue, gpr_pbi,
                                 src_base=cfg["UNPAD"] + t0 * QKV_N * _BPE,
                                 dst_base=MERGED + t0 * C * _BPE,
                                 count=nt, copy_bytes=QKV_N * _BPE,
                                 src_stride=QKV_N * _BPE, dst_stride=C * _BPE)

            # proj
            _set_ntok(ue, nt)
            ue.matmat_mul_core(M=nt, K=C, N=C,
                               A_DRAM_ADDR=MERGED + t0 * C * _BPE, B_DRAM_ADDR=w["proj_w"],
                               OUTPUT_DRAM_ADDR=PROJ + t0 * C * _BPE,
                               C_DRAM_ADDR=w["proj_b"], bias_mode="broadcast_N",
                               gpr_M_reg=gpr_ntok)

            if not sharded:
                dram_zero_fill(ue, REV, HW * C)
            window_reverse_dram(ue, PROJ, REV, H, W, C, cfg["WS"],
                                cfg["NH"], cfg["NW"], WPAD,
                                **({"win_range": (w0, w0 + nw)} if sharded else {}))
        self._region(r2)

        # ---- R3: attention residual ----
        def r3(ue, e):
            p0, n = _rows(e)
            if n == 0:
                return
            off = p0 * C * _BPE
            eltwise_add_dram(ue, INPUT_DRAM + off, REV + off, OUTPUT_DRAM + off, n * C)
            # debug bisect (stage 2 only): snapshot post-attention-residual (A) before
            # local_conv overwrites the flow. REV keeps post-local-conv (B) to the end.
            if cfg["s2_merge"] and getattr(self, "_s2_dbg_a", None):
                ue.accelerator_memcpy(OUTPUT_DRAM + off, self._s2_dbg_a + off, n * C * _BPE)
        self._region(r3)

        # ---- R4: local conv (depthwise 3x3) ----
        lc_name, lc_addr = cfg["LC"]

        def r4(ue, e):
            h0, nh = self._part(H, e)
            if nh == 0:
                return
            conv2d_3x3_dw_dram(ue, OUTPUT_DRAM, REV, self._pe(lc_name, lc_addr, e),
                               w["lc_w"], w["lc_b"], w["lc_zero"], H, W, C,
                               **({"h_range": (h0, h0 + nh)} if sharded else {}))
        self._region(r4)

        # ---- R5: MLP + residual ----
        def r5(ue, e):
            p0, n = _rows(e)
            if n == 0:
                return
            _ln_hw(ue, REV, OUTPUT_DRAM, w["mn_g"], w["mn_b"], p0, n)
            _set_hw(ue, n)
            ue.matmat_mul_core(M=n, K=C, N=HID,
                               A_DRAM_ADDR=OUTPUT_DRAM + p0 * C * _BPE, B_DRAM_ADDR=w["fc1_w"],
                               OUTPUT_DRAM_ADDR=FC1 + p0 * HID * _BPE,
                               C_DRAM_ADDR=w["fc1_b"], bias_mode="broadcast_N",
                               gelu_enable=True, gpr_M_reg=gpr_hw)
            _set_hw(ue, n)
            ue.matmat_mul_core(M=n, K=HID, N=C,
                               A_DRAM_ADDR=FC1 + p0 * HID * _BPE, B_DRAM_ADDR=w["fc2_w"],
                               OUTPUT_DRAM_ADDR=OUTPUT_DRAM + p0 * C * _BPE,
                               C_DRAM_ADDR=w["fc2_b"], bias_mode="broadcast_N",
                               gpr_M_reg=gpr_hw)
            off = p0 * C * _BPE
            eltwise_add_dram(ue, REV + off, OUTPUT_DRAM + off, OUTPUT_DRAM + off, n * C)
        self._region(r5)

    def compile_encoder(self) -> int:
        """Compile all encoder instructions into a single DRAM program. Returns prog addr."""
        assert self._tensor_dram_addr <= self._program_dram_base, (
            f"tensor region end 0x{self._tensor_dram_addr:X} overlaps the program base "
            f"0x{self._program_dram_base:X}: raise program_dram_base in MobileSAM_UE "
            f"(and MobileSAM_UE_Run)")
        self.start_capture()
        if self.sched is not None:
            # Every encoder kernel has a row-range form only on the PBI paths.
            for flag in ("_enc_pbi_conv", "_enc_pbi_dw", "_enc_pbi_win", "_dec_pbi_reshape"):
                assert getattr(self, flag, True), (
                    f"--engines {self.NE}: {flag}=False (legacy path) has no multi-engine "
                    f"split; unset the ENC_PBI_*/DEC_PBI_RESHAPE override or use --engines 1")
            self.sched.begin_program()
            self._shard_active = True
        try:
            # GPR 1: Stage-0 M=ENC_S0_H*ENC_S0_W=65536 (1x1 convs + identity matmuls)
            # GPR 2: Stage 1-3 NTOK (window tokens)
            # GPR 3: Stage 1-3 HW (spatial after window merge)
            # GPR 4: flash attention bucket index (1=seq64, 4=seq256)
            # GPR 5: PBI loop counter for multihead_reshape_dram_pbi
            # Under N engines every engine uses the SAME register numbers, each primed with its
            # own row count right before use (the _set_* helpers move the register counter
            # above them, so nothing a kernel allocates lands on a live one).
            gpr_s0    = self.alloc_isa_reg()
            gpr_ntok  = self.alloc_isa_reg()
            gpr_hw    = self.alloc_isa_reg()
            gpr_flash = self.alloc_isa_reg()
            gpr_pbi   = self.alloc_isa_reg()
            if self.sched is not None:
                # begin_program reset each worker's counter to 1: reserve the same fixed
                # registers there, and give the workers the primary's kernel-path flags
                # (the PBI helpers read them off the engine they emit on).
                for wk in self.sched.workers:
                    wk._isa_reg_counter = self._isa_reg_counter
                    for flag in ("_enc_pbi_conv", "_enc_pbi_dw", "_enc_pbi_win",
                                 "_conv_mreg", "_dw_mreg"):
                        setattr(wk, flag, getattr(self, flag, True))
            self._encoder_ops(lambda: None, gpr_s0=gpr_s0, gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_flash=gpr_flash, gpr_pbi=gpr_pbi)
            if self.sched is not None:
                self.enc_worker_progs = self.sched.finalize()   # closes the last round, HALTs
                self._check_worker_bounds()
        except Exception:
            if self.sched is not None:
                self.sched.abort_program()
            raise
        finally:
            self._shard_active = False
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()
        self._check_program_bounds()
        return prog

    def _check_program_bounds(self) -> None:
        """The primary's programs must end inside the model map (multi-engine: below the top
        of the shifted 2 GiB map; single-engine: below 0x100000000, as before)."""
        end = self.get_program_dram_addr()
        assert end <= self._model_end, (
            f"program region end 0x{end:X} runs past the model map end 0x{self._model_end:X}")

    def _check_worker_bounds(self) -> None:
        """Each worker's compile-time params (PBI zero sources) and tensors (private scratch,
        flash staging) must stay inside its own window slices. finalize() already checks the
        ISA slice."""
        for i, wk in enumerate(self.sched.workers, start=1):
            r = self.arena.region(i)
            p_end = wk.get_params_dram_addr()
            t_end = wk.get_tensor_dram_addr()
            assert p_end <= r.weight_limit, (
                f"worker {i} params end 0x{p_end:X} runs into its ISA slice 0x{r.weight_limit:X}")
            assert t_end <= r.tensor_base + self.arena.tensor_bytes, (
                f"worker {i} tensors end 0x{t_end:X} run past its tensor slice "
                f"0x{r.tensor_base:X}+0x{self.arena.tensor_bytes:X}")

    def software_reset(self, run_dram_self_test: bool = True):
        """Reset pulse only. The base-class version re-runs init_unified_engine()
        (register dump, destructive 16 KB DRAM self-test, hard-coded HW-version
        assert); no other model does that, and MobileSAM only needs the reset to
        clear stale PBI/loop/queue state between programs."""
        self.write_reg32(user_dma_core.UE_QUEUE_CTRL_ADDR, 0x80008000)
        self.wait_queue(1.0)
        self._inst_id = 0

    def execute_encoder(self, prog: int, image_t: torch.Tensor):
        """Execute pre-compiled encoder program. Result lands in self.NECK_OUT_DRAM."""
        # Clear stale device state (PBI pointers, loop/queue regs) left by a prior
        # program before running. DRAM (weights + this program) persists across a
        # soft reset, so this is safe to do after they are staged. Without it the
        # encoder's many back-to-back PBI sections intermittently emit NaN/Inf that
        # depend on whatever the device ran last (see "buggy NaN on consecutive run").
        self.software_reset()
        if self.sched is not None:
            # The workers run the same back-to-back PBI sections: give them the same
            # reset pulse (register write only -- no DRAM self-test), then clear every
            # engine's rendezvous flag so the first round cannot pass on a stale level.
            for wk in self.sched.workers:
                wk.write_reg32(user_dma_core.UE_QUEUE_CTRL_ADDR, 0x80008000)
                wk.wait_queue(1.0)
                wk._inst_id = 0
            self.sched.preclear_flags()
        img_hwc = image_t[0].permute(1, 2, 0).contiguous()
        img_pad = torch.zeros(ENC_IN_H * ENC_IN_W, ENC_CIN_PAD, dtype=torch.bfloat16)
        img_pad[:, :3] = img_hwc.reshape(-1, 3)
        self.dma_to_accelerator_memory(self.PE_IN_DRAM, img_pad.reshape(-1))
        _t0 = time.perf_counter()
        _stop_timer = False
        def _roll_timer():
            while not _stop_timer:
                _original_print(f"\r  Executing encoder: {time.perf_counter() - _t0:.1f}s", end="", flush=True)
                time.sleep(0.5)
        import threading as _th
        _timer = _th.Thread(target=_roll_timer, daemon=True)
        _timer.start()
        if self.sched is not None:
            self.sched.start_workers(self.enc_worker_progs)   # workers first, every run
        self.start_execute_from_dram(prog)
        self.wait_queue(600.0)
        self.last_encoder_hw_us = self.report_latency_in_us()  # device latency counter of this run
        if self.sched is not None:
            # Every engine must be done before any readback (the primary's last round
            # already waited for them; this also surfaces a worker that never halted).
            for _i, wk in enumerate(self.sched.workers, start=1):
                wk.wait_queue(600.0)
                assert not wk.is_queue_busy(), f"encoder: worker engine {_i} did not halt"
        _stop_timer = True
        _timer.join()
        _original_print(f"\r  Executing encoder: {time.perf_counter() - _t0:.1f}s")
        if self.sched is not None:
            # The sharded encoder is checked stage by stage against the CPU golden (>= 40 dB,
            # MOBILESAM_SNR_GATE) on every run: --debug-encode's stepping runs single-engine
            # and cannot see a sharding bug.
            self.check_encoder_stages()
            return
        _HW1 = ENC_S1_H * ENC_S1_W
        _HW2 = ENC_S2_H * ENC_S2_W
        _HW3 = ENC_S3_H * ENC_S3_W
        _CP2 = ENC_S2_C_PAD
        self._assert_no_nan("S1B0", self.S1B0_OUT_DRAM, _HW1 * ENC_S1_C)
        self._assert_no_nan("S1B1", self.S1B1_OUT_DRAM, _HW1 * ENC_S1_C)
        for _bi in range(6):
            _buf = getattr(self, f"S2B{_bi}_OUT_DRAM")
            self._assert_no_nan(f"S2B{_bi}", _buf, _HW2 * _CP2)
        self._assert_no_nan("S3B0", self.S3B0_OUT_DRAM, _HW3 * ENC_S3_C)
        self._assert_no_nan("S3B1", self.S3B1_OUT_DRAM, _HW3 * ENC_S3_C)
        self._assert_no_nan("NECK", self.NECK_OUT_DRAM, _HW3 * 256)

    def check_encoder_stages(self) -> None:
        """NaN/Inf check + CPU-golden SNR gate (>= 40 dB, _golden_check) of every end-of-stage
        buffer of ONE full encoder run. Each buffer below is written once per run and never
        reused, so after the run it still holds that stage's output. Uses the debug_encode
        labels, which are the ones mapped to cpu_golden.npz keys."""
        _HW0 = ENC_S0_H * ENC_S0_W
        _HW1 = ENC_S1_H * ENC_S1_W
        _HW2 = ENC_S2_H * ENC_S2_W
        _HW3 = ENC_S3_H * ENC_S3_W
        _CP2 = ENC_S2_C_PAD
        checks = [
            ("patch_embed conv2 (PE_OUT)", self.PE_OUT_DRAM, _HW0 * ENC_C0P),
            ("S0B0_OUT", self.S0B0_OUT_DRAM, _HW0 * ENC_C0P),
            ("S0B1_OUT", self.S0B1_OUT_DRAM, _HW0 * ENC_C0P),
            ("PM01_OUT", self.PM01_OUT_DRAM, _HW1 * ENC_S1_C),
            ("S1B0_OUT", self.S1B0_OUT_DRAM, _HW1 * ENC_S1_C),
            ("S1B1_OUT", self.S1B1_OUT_DRAM, _HW1 * ENC_S1_C),
            ("PM12_OUT", self.PM12_OUT_DRAM, _HW2 * _CP2),
        ]
        checks += [(f"S2B{_bi}_OUT", getattr(self, f"S2B{_bi}_OUT_DRAM"), _HW2 * _CP2)
                   for _bi in range(6)]
        checks += [
            ("PM23_OUT", self.PM23_OUT_DRAM, _HW3 * ENC_S3_C),
            ("S3B0_OUT", self.S3B0_OUT_DRAM, _HW3 * ENC_S3_C),
            ("S3B1_OUT", self.S3B1_OUT_DRAM, _HW3 * ENC_S3_C),
            ("neck_conv2+ln2", self.NECK_OUT_DRAM, _HW3 * 256),
        ]
        for label, addr, n in checks:
            self._assert_no_nan(label, addr, n)

    def encode(self, image_t: torch.Tensor):
        """Compile + execute in one call — single instruction stream."""
        prog = self.compile_encoder()
        self.execute_encoder(prog, image_t)

    # ------------------------------------------------------------------
    # Debug: step through encoder stage by stage, assert no NaNs
    # ------------------------------------------------------------------

    def _compile_run(self, ops_fn, image_t: torch.Tensor | None = None, timeout: float = 120.0) -> None:
        """Compile ops_fn() as a single program, execute, wait."""
        self.reset_isa_reg_counter()
        self.start_capture()
        ops_fn()
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()
        if image_t is not None:
            img_hwc = image_t[0].permute(1, 2, 0).contiguous()
            img_pad = torch.zeros(ENC_IN_H * ENC_IN_W, ENC_CIN_PAD, dtype=torch.bfloat16)
            img_pad[:, :3] = img_hwc.reshape(-1, 3)
            self.dma_to_accelerator_memory(self.PE_IN_DRAM, img_pad.reshape(-1))
        self.start_execute_from_dram(prog)
        self.wait_queue(timeout)

    def _read_tensor(self, addr: int, n_elements: int) -> torch.Tensor:
        """DMA-read n_elements bf16 values from addr."""
        buf = bytearray(n_elements * 2)
        self.dma_read(DMA_DEVICE_C2H, addr, buf, len(buf))
        return user_dma_core.tensor_from_le_bytes(buf, torch.bfloat16)

    def _assert_no_nan(self, label: str, addr: int, n_elements: int,
                       shape: tuple | None = None) -> None:
        t = self._read_tensor(addr, n_elements)
        n_nan = torch.isnan(t).sum().item()
        n_inf = torch.isinf(t).sum().item()
        if n_nan > 0 or n_inf > 0:
            if shape is not None:
                tv = t.reshape(shape)
                nan_mask = torch.isnan(tv).any(dim=-1)
                positions = nan_mask.nonzero(as_tuple=False)
                _original_print(f"  NaN rows: {positions.squeeze(-1).tolist()[:20]} ({len(positions)}/{shape[0]} total)")
            finite = t[torch.isfinite(t)]
            max_abs_str = f"{finite.abs().max().item():.4f}" if finite.numel() > 0 else "all-NaN"
            assert False, (
                f"NaN/Inf after {label}: {n_nan} NaNs, {n_inf} Infs "
                f"(max_abs={max_abs_str})"
            )
        _original_print(f"  [OK] {label}: max_abs={t.abs().max().item():.4f}")
        self._golden_check(label, t)

    # label -> cpu_golden.npz key (only end-of-block checkpoints have a golden)
    _GOLDEN_LABEL_MAP = {
        "patch_embed conv2 (PE_OUT)": "patch_embed",
        "S0B0_OUT": "S0B0", "S0B1_OUT": "S0B1", "PM01_OUT": "PM01",
        "S1B0_OUT": "S1B0", "S1B1_OUT": "S1B1", "PM12_OUT": "PM12",
        "S2B0_OUT": "S2B0", "S2B1_OUT": "S2B1", "S2B2_OUT": "S2B2",
        "S2B3_OUT": "S2B3", "S2B4_OUT": "S2B4", "S2B5_OUT": "S2B5",
        "PM23_OUT": "PM23", "S3B0_OUT": "S3B0", "S3B1_OUT": "S3B1",
        "neck_conv2+ln2": "neck",
        "S2B0 post-attn-residual": "S2B0_attn", "S2B0 post-local-conv": "S2B0_lc",
        "S0B1 c1(conv1+gelu)": "S0B1_c1", "S0B1 c2(conv2+gelu)": "S0B1_c2",
    }

    def _golden_check(self, label: str, t: torch.Tensor) -> None:
        """If cpu_golden.npz exists, print HW-vs-CPU SNR for this stage.
        HW S2 buffers are channel-padded (C_pad=192 vs true 160); slice to the
        golden's true C so the comparison is apples-to-apples."""
        key = self._GOLDEN_LABEL_MAP.get(label)
        if key is None:
            return
        if not hasattr(self, "_golden"):
            _gp = os.path.join(SCRIPT_DIR, "cpu_golden.npz")
            self._golden = dict(np.load(_gp)) if os.path.exists(_gp) else {}
        if key not in self._golden:
            return
        g = torch.from_numpy(self._golden[key]).float()  # (M, C_true)
        M, C_true = g.shape
        hw = t.float().reshape(M, -1)[:, :C_true]         # drop channel padding
        snr = calculate_snr(g.flatten(), hw.flatten())
        _GATE = 40.0  # bf16 noise floor; below = HW diverges from CPU reference
        flag = "" if snr >= _GATE else "   <<< DIVERGES"
        _original_print(f"       golden[{key}] SNR={snr:6.2f} dB"
                        f"  (cpu max_abs={g.abs().max().item():.4f}){flag}")
        # SNR gate is DEFAULT-ON: a run must NOT pass while diverging from the CPU
        # reference. Set MOBILESAM_SNR_GATE=0 only to survey all stages in one run.
        if os.environ.get("MOBILESAM_SNR_GATE", "1") != "0" and snr < _GATE:
            assert False, (
                f"SNR gate FAILED at {label} (golden[{key}]): {snr:.2f} dB "
                f"< {_GATE} dB -- HW diverges from CPU reference. This is "
                f"corruption, not just a NaN. First divergence localizes the bug.")

    def _inject_golden(self, key: str, addr: int, c_pad: int) -> None:
        """Overwrite a DRAM buffer with the CPU golden tensor (channel-padded to
        c_pad with zeros), so the next stage runs from a clean input. Used to
        isolate a single op's error from inherited upstream drift.
        Enabled when env MOBILESAM_INJECT contains `key`."""
        want = os.environ.get("MOBILESAM_INJECT", "")
        if key not in want.split(","):
            return
        if not hasattr(self, "_golden"):
            _gp = os.path.join(SCRIPT_DIR, "cpu_golden.npz")
            self._golden = dict(np.load(_gp)) if os.path.exists(_gp) else {}
        g = torch.from_numpy(self._golden[key]).float()  # (M, C_true)
        M, c_true = g.shape
        buf = torch.zeros(M, c_pad, dtype=torch.bfloat16)
        buf[:, :c_true] = g.bfloat16()
        self.dma_to_accelerator_memory(addr, buf.flatten())
        _original_print(f"       [INJECT] golden[{key}] -> 0x{addr:x} "
                        f"(M={M}, C {c_true}->{c_pad})")

    def debug_encode(self, image_t: torch.Tensor) -> None:
        """Run encoder stage-by-stage, asserting no NaNs at each checkpoint."""
        _original_print("debug_encode: stepping through encoder ...")

        # conv0 (patch embed, first stride-2)
        self._compile_run(lambda: conv2d_3x3_stride2_dram(
            self, self.PE_IN_DRAM, self.PE_MID_DRAM, self.PE_IM2COL,
            self.PE_W0_DRAM, self.PE_B0_DRAM, self.PE_ZERO_DRAM,
            ENC_IN_H, ENC_IN_W, ENC_CIN_PAD, ENC_C0P, gelu_enable=True),
            image_t=image_t)
        self._assert_no_nan("patch_embed conv0 (PE_MID)", self.PE_MID_DRAM,
                            (ENC_IN_H // 2) * (ENC_IN_W // 2) * ENC_C0P,
                            shape=(ENC_IN_H // 2, ENC_IN_W // 2, ENC_C0P))

        # zero PE_OUT_DRAM before conv2 so stale DRAM can't masquerade as NaN
        self.dma_to_accelerator_memory(
            self.PE_OUT_DRAM,
            torch.zeros(ENC_S0_H * ENC_S0_W * ENC_C0P, dtype=torch.bfloat16))

        # conv2 (patch embed, second stride-2)
        self._compile_run(lambda: conv2d_3x3_stride2_dram(
            self, self.PE_MID_DRAM, self.PE_OUT_DRAM, self.PE_IM2COL,
            self.PE_W2_DRAM, self.PE_B2_DRAM, self.PE_ZERO_DRAM,
            ENC_IN_H // 2, ENC_IN_W // 2, ENC_C0P, ENC_C0P))
        self._assert_no_nan("patch_embed conv2 (PE_OUT)", self.PE_OUT_DRAM,
                            ENC_S0_H * ENC_S0_W * ENC_C0P,
                            shape=(ENC_S0_H, ENC_S0_W, ENC_C0P))

        # Stage 0 Block 0 — pre-zero all output/intermediate buffers to flush stale NaN
        for addr, n in [
            (self.S0_EXP_DRAM,    ENC_S0_H * ENC_S0_W * ENC_S0_C_EXP),
            (self.S0_DW_DRAM,     ENC_S0_H * ENC_S0_W * ENC_S0_C_EXP),
            (self.S0B0_OUT_DRAM,  ENC_S0_H * ENC_S0_W * ENC_C0P),
        ]:
            self.dma_to_accelerator_memory(addr, torch.zeros(n, dtype=torch.bfloat16))

        def _s0b0():
            conv2d_1x1_dram(self, self.PE_OUT_DRAM, self.S0_EXP_DRAM,
                            self.S0B0_C1W, self.S0B0_C1B,
                            ENC_S0_H, ENC_S0_W, ENC_C0P, ENC_S0_C_EXP, gelu_enable=True)
            conv2d_3x3_dw_dram(self, self.S0_EXP_DRAM, self.S0_DW_DRAM, self.S0_IM2COL,
                               self.S0B0_C2W, self.S0B0_C2B, self.S0_ZERO_DRAM,
                               ENC_S0_H, ENC_S0_W, ENC_S0_C_EXP, gelu_enable=True)
            conv2d_1x1_dram(self, self.S0_DW_DRAM, self.S0B0_OUT_DRAM,
                            self.S0B0_C3W, self.S0B0_C3B,
                            ENC_S0_H, ENC_S0_W, ENC_S0_C_EXP, ENC_C0P)
            eltwise_add_dram(self, self.PE_OUT_DRAM, self.S0B0_OUT_DRAM,
                             self.S0B0_OUT_DRAM, ENC_S0_H * ENC_S0_W * ENC_C0P)
            self.matmat_mul_core(
                M=ENC_S0_H * ENC_S0_W, K=ENC_C0P, N=ENC_C0P,
                A_DRAM_ADDR=self.S0B0_OUT_DRAM, B_DRAM_ADDR=self.IDENTITY_DRAM,
                OUTPUT_DRAM_ADDR=self.S0B0_OUT_DRAM, gelu_enable=True)
        self._compile_run(_s0b0)
        self._assert_no_nan("S0B0_OUT", self.S0B0_OUT_DRAM, ENC_S0_H * ENC_S0_W * ENC_C0P)

        # Stage 0 Block 1
        def _s0b1():
            conv2d_1x1_dram(self, self.S0B0_OUT_DRAM, self.S0_EXP_DRAM,
                            self.S0B1_C1W, self.S0B1_C1B,
                            ENC_S0_H, ENC_S0_W, ENC_C0P, ENC_S0_C_EXP, gelu_enable=True)
            conv2d_3x3_dw_dram(self, self.S0_EXP_DRAM, self.S0_DW_DRAM, self.S0_IM2COL,
                               self.S0B1_C2W, self.S0B1_C2B, self.S0_ZERO_DRAM,
                               ENC_S0_H, ENC_S0_W, ENC_S0_C_EXP, gelu_enable=True)
            conv2d_1x1_dram(self, self.S0_DW_DRAM, self.S0B1_OUT_DRAM,
                            self.S0B1_C3W, self.S0B1_C3B,
                            ENC_S0_H, ENC_S0_W, ENC_S0_C_EXP, ENC_C0P)
            eltwise_add_dram(self, self.S0B0_OUT_DRAM, self.S0B1_OUT_DRAM,
                             self.S0B1_OUT_DRAM, ENC_S0_H * ENC_S0_W * ENC_C0P)
            self.matmat_mul_core(
                M=ENC_S0_H * ENC_S0_W, K=ENC_C0P, N=ENC_C0P,
                A_DRAM_ADDR=self.S0B1_OUT_DRAM, B_DRAM_ADDR=self.IDENTITY_DRAM,
                OUTPUT_DRAM_ADDR=self.S0B1_OUT_DRAM, gelu_enable=True)
        self._compile_run(_s0b1)
        # MBConv sub-op bisect: S0_EXP=conv1+gelu(c1), S0_DW=conv2+gelu(c2) survive to here.
        self._golden_check("S0B1 c1(conv1+gelu)",
                           self._read_tensor(self.S0_EXP_DRAM, ENC_S0_H * ENC_S0_W * ENC_S0_C_EXP))
        self._golden_check("S0B1 c2(conv2+gelu)",
                           self._read_tensor(self.S0_DW_DRAM, ENC_S0_H * ENC_S0_W * ENC_S0_C_EXP))
        self._assert_no_nan("S0B1_OUT", self.S0B1_OUT_DRAM, ENC_S0_H * ENC_S0_W * ENC_C0P)

        # PatchMerging 0→1
        def _pm01():
            conv2d_1x1_dram(self, self.S0B1_OUT_DRAM, self.PM01_EXP_DRAM,
                            self.PM01_W1_DRAM, self.PM01_B1_DRAM,
                            ENC_S0_H, ENC_S0_W, ENC_C0P, ENC_S1_C, gelu_enable=True)
            conv2d_3x3_dw_stride2_dram(
                self, self.PM01_EXP_DRAM, self.PM01_DW_DRAM, self.PM01_IM2COL_DRAM,
                self.PM01_W2_DRAM, self.PM01_B2_DRAM, self.PM01_ZERO_DRAM,
                ENC_S0_H, ENC_S0_W, ENC_S1_C, gelu_enable=True)
            conv2d_1x1_dram(self, self.PM01_DW_DRAM, self.PM01_OUT_DRAM,
                            self.PM01_W3_DRAM, self.PM01_B3_DRAM,
                            ENC_S1_H, ENC_S1_W, ENC_S1_C, ENC_S1_C)
        self._compile_run(_pm01)
        self._assert_no_nan("PM01_OUT", self.PM01_OUT_DRAM, ENC_S1_H * ENC_S1_W * ENC_S1_C)

        # Stage 1 blocks
        def _s1_lambda(i, _in, _out):
            _gpr_pbi = self.alloc_isa_reg()
            self._run_s1_block(self.S1B[i], _in, _out, gpr_pbi=_gpr_pbi)
            self.release_isa_reg()
        for bi, (inp, out, label) in enumerate([
            (self.PM01_OUT_DRAM, self.S1B0_OUT_DRAM, "S1B0_OUT"),
            (self.S1B0_OUT_DRAM, self.S1B1_OUT_DRAM, "S1B1_OUT"),
        ]):
            self._compile_run(lambda i=bi, _in=inp, _out=out: _s1_lambda(i, _in, _out))
            self._assert_no_nan(label, out, ENC_S1_H * ENC_S1_W * ENC_S1_C)

        # PatchMerging 1→2
        _CP = ENC_S2_C_PAD
        def _pm12():
            conv2d_1x1_dram(self, self.S1B1_OUT_DRAM, self.PM12_EXP_DRAM,
                            self.PM12_W1_DRAM, self.PM12_B1_DRAM,
                            ENC_S1_H, ENC_S1_W, ENC_S1_C, _CP, gelu_enable=True)
            conv2d_3x3_dw_stride2_dram(self, self.PM12_EXP_DRAM, self.PM12_DW_DRAM,
                                       self.PM12_IM2COL_DRAM,
                                       self.PM12_W2_DRAM, self.PM12_B2_DRAM, self.PM12_ZERO_DRAM,
                                       ENC_S1_H, ENC_S1_W, _CP, gelu_enable=True)
            conv2d_1x1_dram(self, self.PM12_DW_DRAM, self.PM12_OUT_DRAM,
                            self.PM12_W3_DRAM, self.PM12_B3_DRAM,
                            ENC_S2_H, ENC_S2_W, _CP, _CP, gelu_enable=False)
        self._compile_run(_pm12)
        self._assert_no_nan("PM12_OUT", self.PM12_OUT_DRAM, ENC_S2_H * ENC_S2_W * _CP)
        self._inject_golden("PM12", self.PM12_OUT_DRAM, _CP)

        # Stage 2 blocks
        # S2B0 step-by-step
        _w2 = self.S2B[0]; _in2 = self.PM12_OUT_DRAM
        _HW2 = ENC_S2_H * ENC_S2_W; _NTOK2 = ENC_S2_NWIN * ENC_S2_WIN_PAD
        _HP2 = ENC_S2_HEAD_PAD; _HD2 = ENC_S2_HEAD_DIM

        def _s2b0_ln():
            _original_print(f"  [DBG] _s2b0_ln: HW2={_HW2} CP={_CP} GPR14={_HW2}")
            self._isa_reg_counter = 15; self.reset_inst_ptr_counter()
            self.generate_instruction_add_set(dst_reg_idx=14, immediate_value=_HW2)
            self.layer_norm_core_dram(M=_HW2, N=_CP, A_DRAM_ADDR=_in2,
                OUTPUT_DRAM_ADDR=self.S2_LN_DRAM, GAMMA_DRAM_ADDR=_w2["an_g"],
                BETA_DRAM_ADDR=_w2["an_b"], gpr_M_reg=14,
                ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[_CP],
                INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[_CP],
                epsilon=LN_EPS, epsilon_n=ENC_S2_C)   # 160 real of 192 (see _run_vit_block)
        self._compile_run(_s2b0_ln)
        self._assert_no_nan("S2B0 attn_ln", self.S2_LN_DRAM, _HW2 * _CP, shape=(_HW2, _CP))

        self._compile_run(lambda: window_partition_dram(
            self, self.S2_LN_DRAM, self.S2_WIN_DRAM, ENC_S2_H, ENC_S2_W, _CP, ENC_S2_WS))
        self._assert_no_nan("S2B0 win_part", self.S2_WIN_DRAM, _NTOK2 * _CP)

        _QKV2 = _NTOK2 * ENC_S2_HEADS * _HP2
        def _s2b0_qkv():
            for proj, dst in [("W_q","S2_Q_DRAM"),("W_k","S2_K_DRAM"),("W_v","S2_V_DRAM")]:
                dram_zero_fill(self, getattr(self, dst), _QKV2)
                stride_reg = self.alloc_isa_reg()
                self.generate_instruction_add_set(stride_reg, ENC_S2_HEADS * _HP2)
                self.matmat_mul_core(M=_NTOK2, K=_CP, N=ENC_S2_C,
                    A_DRAM_ADDR=self.S2_WIN_DRAM, B_DRAM_ADDR=_w2[proj],
                    OUTPUT_DRAM_ADDR=getattr(self, dst),
                    C_DRAM_ADDR=_w2[proj.replace("W_","b_")], bias_mode="broadcast_N",
                    gpr_out_row_stride_reg=stride_reg,
                    strip_cols=_HD2, strip_out_stride=_HP2)
                self.release_isa_reg()
        self._compile_run(_s2b0_qkv)
        self._assert_no_nan("S2B0 Q", self.S2_Q_DRAM, _QKV2)
        self._assert_no_nan("S2B0 K", self.S2_K_DRAM, _QKV2)
        self._assert_no_nan("S2B0 V", self.S2_V_DRAM, _QKV2)

        def _s2b0_flash():
            _gpr_pbi = self.alloc_isa_reg()
            for src, dst in [(self.S2_Q_DRAM, self.S2_Q_HEAD_DRAM),
                              (self.S2_K_DRAM, self.S2_K_HEAD_DRAM),
                              (self.S2_V_DRAM, self.S2_V_HEAD_DRAM)]:
                multihead_split_heads_pbi(self, src, dst, _NTOK2, ENC_S2_HEADS, _HP2, _gpr_pbi)
            broadcast_mul_dram(self, self.S2_Q_HEAD_DRAM, SA_SCALE_CORRECTION,
                               ENC_S2_HEADS * _NTOK2 * _HP2)
            _hs = ENC_S2_NWIN * ENC_S2_WIN_PAD * _HP2 * _BPE
            for h in range(ENC_S2_HEADS):
                flash_attention_batched_pbi(
                    self, num_batches=ENC_S2_NWIN, head_dim=_HP2,
                    seq_len=ENC_S2_WIN_PAD,
                    Q_DRAM_ADDR=self.S2_Q_HEAD_DRAM + h*_hs,
                    K_DRAM_ADDR=self.S2_K_HEAD_DRAM + h*_hs,
                    V_DRAM_ADDR=self.S2_V_HEAD_DRAM + h*_hs,
                    OUTPUT_DRAM_ADDR=self.S2_ATTN_DRAM + h*_hs,
                    SCRATCH_DRAM_ADDR=self.S2_FLASH_SCRATCH,
                    ATTN_P_DRAM_ADDR=0,
                    IDENTITY_TRANSPOSE_DRAM_ADDR=self.IDENTITY_DRAM,
                    BIAS_DRAM_ADDR=_w2["bias"] + h*ENC_S2_WIN_PAD*ENC_S2_WIN_PAD*_BPE,
                    bias_shared=True, _silent=True, softmax_epsilon=SOFTMAX_EPS)
        self._compile_run(_s2b0_flash)
        self._assert_no_nan("S2B0 attn_out", self.S2_ATTN_DRAM, ENC_S2_HEADS * _NTOK2 * _HP2)

        def _s2_lambda(i, _in, _out):
            _gpr_pbi = self.alloc_isa_reg()
            self._run_s2_block(self.S2B[i], _in, _out, gpr_pbi=_gpr_pbi)
            self.release_isa_reg()
        # sub-op bisect: capture A=post-attn-residual into a debug buffer; B=post-local-conv
        # survives in S2_REV_DRAM. Both HxW-order (192 cols), golden-compared after the run.
        self._s2_dbg_a = self.allocate_tensor_dram(_HW2 * _CP * _BPE)
        self._compile_run(lambda: _s2_lambda(0, _in2, self.S2B0_OUT_DRAM))
        self._golden_check("S2B0 post-attn-residual",
                           self._read_tensor(self._s2_dbg_a, _HW2 * _CP))
        self._golden_check("S2B0 post-local-conv",
                           self._read_tensor(self.S2_REV_DRAM, _HW2 * _CP))
        self._s2_dbg_a = None

        # ---- window-order sub-op bisect, EDGE-PAD TOKENS MASKED OUT ----
        # 9/25 S2 windows contain 64->70 spatial-pad positions (HW=0 there, golden=beta);
        # those are cropped by window_reverse, so we compare ONLY real (in-64x64) tokens.
        if not hasattr(self, "_golden"):
            _gp = os.path.join(SCRIPT_DIR, "cpu_golden.npz")
            self._golden = dict(np.load(_gp)) if os.path.exists(_gp) else {}
        _WS2 = ENC_S2_WS * ENC_S2_WS  # 196
        _HD2 = ENC_S2_HEAD_DIM
        _wh = (torch.arange(ENC_S2_NWIN) // ENC_S2_NW)[:, None]
        _ww = (torch.arange(ENC_S2_NWIN) %  ENC_S2_NW)[:, None]
        _tr = (torch.arange(_WS2) // ENC_S2_WS)[None, :]
        _tc = (torch.arange(_WS2) %  ENC_S2_WS)[None, :]
        _rmask = ((_wh * ENC_S2_WS + _tr) < ENC_S2_H) & ((_ww * ENC_S2_WS + _tc) < ENC_S2_W)

        def _win_read(addr, c_true):  # (nwin,196,c_true), real tokens only applied by caller
            return self._read_tensor(addr, _NTOK2 * _CP).float().reshape(
                ENC_S2_NWIN, ENC_S2_WIN_PAD, _CP)[:, :_WS2, :c_true]

        def _rpt(name, g, hw):  # g,hw: (nwin,196,ct) — mask to real tokens, SNR
            _snr = calculate_snr(g[_rmask].flatten(), hw[_rmask].flatten())
            _f = "" if _snr >= 40 else "   <<< DIVERGES"
            _original_print(f"       golden[{name}] SNR={_snr:6.2f} dB{_f}")

        if "S2B0_norm" in self._golden:
            _rpt("S2B0_norm (LN+part)", torch.from_numpy(self._golden["S2B0_norm"]).float(),
                 _win_read(self.S2_WIN_DRAM, ENC_S2_C))
        if "S2B0_q" in self._golden:
            _gq = torch.from_numpy(self._golden["S2B0_q"]).float()
            _rpt("S2B0_q (qkv out)", _gq, _win_read(self.S2_Q_DRAM, ENC_S2_C))
            _qh = self._read_tensor(self.S2_Q_HEAD_DRAM, ENC_S2_HEADS * _NTOK2 * _HP2).float()
            _qh = _qh.reshape(ENC_S2_HEADS, ENC_S2_NWIN, ENC_S2_WIN_PAD, _HP2)[:, :, :_WS2, :_HD2]
            _gqh = (_gq.reshape(ENC_S2_NWIN, _WS2, ENC_S2_HEADS, _HD2).permute(2, 0, 1, 3)
                    * SA_SCALE_CORRECTION)
            _snr = calculate_snr(_gqh[:, _rmask].flatten(), _qh[:, _rmask].flatten())
            _f = "" if _snr >= 40 else "   <<< DIVERGES"
            _original_print(f"       golden[S2B0_qhead (reshaped)] SNR={_snr:6.2f} dB{_f}")
        if "S2B0_merged" in self._golden:
            _gm = torch.from_numpy(self._golden["S2B0_merged"]).float()
            _atn = self._read_tensor(self.S2_ATTN_DRAM, ENC_S2_HEADS * _NTOK2 * _HP2).float()
            _atn = _atn.reshape(ENC_S2_HEADS, ENC_S2_NWIN, ENC_S2_WIN_PAD, _HP2)[:, :, :_WS2, :_HD2]
            _gph = _gm.reshape(ENC_S2_NWIN, _WS2, ENC_S2_HEADS, _HD2).permute(2, 0, 1, 3)
            _snr = calculate_snr(_gph[:, _rmask].flatten(), _atn[:, _rmask].flatten())
            _f = "" if _snr >= 40 else "   <<< DIVERGES"
            _original_print(f"       golden[S2B0_flashout (per-head)] SNR={_snr:6.2f} dB{_f}")
            _rpt("S2B0_merged (pre-proj)", _gm, _win_read(self.S2_MERGED_DRAM, ENC_S2_C))
        if "S2B0_proj" in self._golden:
            _rpt("S2B0_proj (post-proj)", torch.from_numpy(self._golden["S2B0_proj"]).float(),
                 _win_read(self.S2_PROJ_DRAM, ENC_S2_C))
        self._assert_no_nan("S2B0_OUT", self.S2B0_OUT_DRAM, _HW2 * _CP)

        _s2_io = [
            (self.S2B0_OUT_DRAM, self.S2B1_OUT_DRAM, "S2B1_OUT"),
            (self.S2B1_OUT_DRAM, self.S2B2_OUT_DRAM, "S2B2_OUT"),
            (self.S2B2_OUT_DRAM, self.S2B3_OUT_DRAM, "S2B3_OUT"),
            (self.S2B3_OUT_DRAM, self.S2B4_OUT_DRAM, "S2B4_OUT"),
            (self.S2B4_OUT_DRAM, self.S2B5_OUT_DRAM, "S2B5_OUT"),
        ]
        for bi, (_in, _out, label) in enumerate(_s2_io, start=1):
            self._compile_run(lambda i=bi, _i=_in, _o=_out: _s2_lambda(i, _i, _o))
            self._assert_no_nan(label, _out, ENC_S2_H * ENC_S2_W * _CP)

        # PatchMerging 2→3
        _C23 = ENC_S3_C
        def _pm23():
            conv2d_1x1_dram(self, self.S2B5_OUT_DRAM, self.PM23_EXP_DRAM,
                            self.PM23_W1_DRAM, self.PM23_B1_DRAM,
                            ENC_S2_H, ENC_S2_W, _CP, _C23, gelu_enable=True)
            conv2d_3x3_dw_dram(self, self.PM23_EXP_DRAM, self.PM23_DW_DRAM, self.PM23_IM2COL_DRAM,
                               self.PM23_W2_DRAM, self.PM23_B2_DRAM, self.PM23_ZERO_DRAM,
                               ENC_S2_H, ENC_S2_W, _C23, gelu_enable=True)
            conv2d_1x1_dram(self, self.PM23_DW_DRAM, self.PM23_OUT_DRAM,
                            self.PM23_W3_DRAM, self.PM23_B3_DRAM,
                            ENC_S2_H, ENC_S2_W, _C23, _C23, gelu_enable=False)
        self._compile_run(_pm23)
        self._assert_no_nan("PM23_OUT", self.PM23_OUT_DRAM, ENC_S2_H * ENC_S2_W * _C23)

        # Stage 3 blocks
        def _s3_lambda(i, _in, _out):
            _gpr_pbi = self.alloc_isa_reg()
            self._run_s3_block(self.S3B[i], _in, _out, gpr_pbi=_gpr_pbi)
            self.release_isa_reg()
        for bi, (_in, _out, label) in enumerate([
            (self.PM23_OUT_DRAM, self.S3B0_OUT_DRAM, "S3B0_OUT"),
            (self.S3B0_OUT_DRAM, self.S3B1_OUT_DRAM, "S3B1_OUT"),
        ]):
            self._compile_run(lambda i=bi, _i=_in, _o=_out: _s3_lambda(i, _i, _o))
            self._assert_no_nan(label, _out, ENC_S3_H * ENC_S3_W * ENC_S3_C)

        # Neck
        _NECK_C_IN  = ENC_S3_C
        _NECK_C_OUT = 256
        _NECK_H    = ENC_S3_H
        _NECK_W    = ENC_S3_W
        _NECK_HW    = _NECK_H * _NECK_W
        def _neck_matmul_ln():
            self.matmat_mul_core(
                M=_NECK_HW, K=_NECK_C_IN, N=_NECK_C_OUT,
                A_DRAM_ADDR=self.S3B1_OUT_DRAM, B_DRAM_ADDR=self.NECK_C1_W,
                OUTPUT_DRAM_ADDR=self.NECK_BUF1_DRAM)
            self._isa_reg_counter = 15; self.reset_inst_ptr_counter()
            self.generate_instruction_add_set(dst_reg_idx=14, immediate_value=_NECK_HW)
            self.layer_norm_core_dram(
                M=_NECK_HW, N=_NECK_C_OUT,
                A_DRAM_ADDR=self.NECK_BUF1_DRAM, OUTPUT_DRAM_ADDR=self.NECK_BUF1_DRAM,
                GAMMA_DRAM_ADDR=self.NECK_LN1_G, BETA_DRAM_ADDR=self.NECK_LN1_B,
                gpr_M_reg=14, ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[_NECK_C_OUT],
                INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[_NECK_C_OUT],
                epsilon=LN2D_EPS)
        self._compile_run(_neck_matmul_ln)
        self._assert_no_nan("neck_conv1+ln1", self.NECK_BUF1_DRAM, _NECK_HW * _NECK_C_OUT)

        def _neck_conv_ln():
            conv2d_3x3_stride1_dram(
                self,
                INPUT_DRAM_ADDR=self.NECK_BUF1_DRAM,
                OUTPUT_DRAM_ADDR=self.NECK_OUT_DRAM,
                IM2COL_DRAM_ADDR=self.NECK_IM2COL_DRAM,
                WEIGHT_DRAM_ADDR=self.NECK_C3_W,
                BIAS_DRAM_ADDR=self.NECK_ZERO,
                ZERO_PAD_DRAM_ADDR=self.NECK_ZERO,
                H=_NECK_H, W=_NECK_W, C_in=_NECK_C_OUT, C_out=_NECK_C_OUT,
            )
            self._isa_reg_counter = 15; self.reset_inst_ptr_counter()
            self.generate_instruction_add_set(dst_reg_idx=14, immediate_value=_NECK_HW)
            self.layer_norm_core_dram(
                M=_NECK_HW, N=_NECK_C_OUT,
                A_DRAM_ADDR=self.NECK_OUT_DRAM, OUTPUT_DRAM_ADDR=self.NECK_OUT_DRAM,
                GAMMA_DRAM_ADDR=self.NECK_LN2_G, BETA_DRAM_ADDR=self.NECK_LN2_B,
                gpr_M_reg=14, ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[_NECK_C_OUT],
                INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[_NECK_C_OUT],
                epsilon=LN2D_EPS)
        self._compile_run(_neck_conv_ln)
        self._assert_no_nan("neck_conv2+ln2", self.NECK_OUT_DRAM, _NECK_HW * _NECK_C_OUT)

        _original_print("debug_encode: all checkpoints passed ✓")

    def _dec_cpu_verify(self, label: str) -> None:
        """Pad-removal operand checks: recompute on the host from DRAM readbacks.
          * strip-projection write: dst == place_strips(src @ W^T + b)   (head_dim -> 64 slots)
          * DMA unpad:              MERGED == permute(ATTN_OUT)[:, :, :head_dim]
        Each SNR is against the HW's OWN inputs, so it isolates the op from upstream drift."""
        sd = getattr(self, "_sd", None)
        if sd is None or not (label.endswith(".self_attn") or label.endswith(".t2i") or label.endswith(".i2t")):
            return
        li = int(label[1])
        lp = f"mask_decoder.transformer.layers.{li}."

        def rd(addr, rows, cols):
            return self._read_tensor(addr, rows * cols).float().reshape(rows, cols)

        def place(y, hd):   # (M, heads*hd) -> (M, heads*64) with each head at the start of its slot
            M = y.shape[0]
            out = torch.zeros(M, DEC_HEADS, DEC_HD_PAD)
            out[:, :, :hd] = y.reshape(M, DEC_HEADS, hd)
            return out.reshape(M, DEC_HEADS * DEC_HD_PAD)

        def unpad(attn, seq, hd):   # (heads, seq, 64) head-major -> (seq, heads*hd)
            return attn.reshape(DEC_HEADS, seq, DEC_HD_PAD).permute(1, 0, 2)[:, :, :hd].reshape(seq, DEC_HEADS * hd)

        def snr(name, ref, hw):
            v = calculate_snr(ref.flatten(), hw.flatten())
            _original_print(f"       cpu-check {label}/{name}: SNR={v:6.2f} dB{'' if v >= 40 else '   <<< DIVERGES'}")

        W = lambda k: sd[lp + k].float()

        def block(pfx, tag, xq, xk, xv, hd, kv_mask_from, bufs):
            """Whole attention block on the host from the HW's inputs. bufs =
            (Q_PROJ, K_PROJ, V_PROJ, ATTN_OUT, MERGED, OUT, nq, nkv)."""
            Qp, Kp, Vp, AO, MG, OUT, nq, nkv = bufs
            proj = lambda x, p: x @ W(pfx + f"{p}_proj.weight").T + W(pfx + f"{p}_proj.bias")
            q, k, v = proj(xq, "q"), proj(xk, "k"), proj(xv, "v")
            for p, y, dst, rows in (("q", q, Qp, nq), ("k", k, Kp, nkv), ("v", v, Vp, nkv)):
                snr(f"{tag}_{p.upper()}_PROJ(strip)", place(y, hd), rd(dst, rows, DEC_HEADS * DEC_HD_PAD))
            qh = q.reshape(nq, DEC_HEADS, hd).permute(1, 0, 2)
            kh = k.reshape(nkv, DEC_HEADS, hd).permute(1, 0, 2)
            vh = v.reshape(nkv, DEC_HEADS, hd).permute(1, 0, 2)
            sc = qh @ kh.transpose(1, 2) / math.sqrt(hd)
            if kv_mask_from is not None:
                sc[:, :, kv_mask_from:] = float("-inf")
            o = torch.softmax(sc, dim=-1) @ vh                      # (heads, nq, hd)
            hw_attn = rd(AO, DEC_HEADS * nq, DEC_HD_PAD).reshape(DEC_HEADS, nq, DEC_HD_PAD)
            snr(f"{tag}_ATTN_OUT(kernel)", o, hw_attn[:, :, :hd])
            merged = o.permute(1, 0, 2).reshape(nq, DEC_HEADS * hd)
            hw_merged = rd(MG, nq, DEC_HEADS * hd)
            snr(f"{tag}_MERGED(unpad, vs HW attn)", unpad(hw_attn, nq, hd), hw_merged)
            snr(f"{tag}_MERGED(vs cpu block)", merged, hw_merged)
            out_ref_hw = hw_merged @ W(pfx + "out_proj.weight").T + W(pfx + "out_proj.bias")
            snr(f"{tag}_OUT(out_proj of HW merged)", out_ref_hw, rd(OUT, nq, DEC_DIM))
            snr(f"{tag}_OUT(vs cpu block)", merged @ W(pfx + "out_proj.weight").T + W(pfx + "out_proj.bias"),
                rd(OUT, nq, DEC_DIM))

        if label.endswith(".self_attn"):
            q_src = self.TOKENS_DRAM if li == 0 else self.Q_IN_DRAM
            xq = rd(q_src, NT_PAD, DEC_DIM); xv = rd(self.TOKENS_DRAM, NT_PAD, DEC_DIM)
            block("self_attn.", "SA", xq, xq, xv, DEC_SA_HD, NT,
                  (self.SA_Q_PROJ, self.SA_K_PROJ, self.SA_V_PROJ, self.SA_ATTN_OUT, self.SA_MERGED, self.SA_OUT, NT_PAD, NT_PAD))
        elif label.endswith(".t2i"):
            xq = rd(self.Q_IN_DRAM, NT_PAD, DEC_DIM); xk = rd(self.SRC_PE_DRAM, GA, DEC_DIM); xv = rd(self.SRC_DRAM, GA, DEC_DIM)
            block("cross_attn_token_to_image.", "T2I", xq, xk, xv, DEC_CA_HD, None,
                  (self.T2I_Q_PROJ, self.T2I_K_PROJ, self.T2I_V_PROJ, self.T2I_ATTN_OUT, self.T2I_MERGED, self.T2I_OUT, NT_PAD, GA))
        else:
            xq = rd(self.SRC_PE_DRAM, GA, DEC_DIM); xk = rd(self.TOK_PE_DRAM, NT_PAD, DEC_DIM); xv = rd(self.TOKENS_DRAM, NT_PAD, DEC_DIM)
            block("cross_attn_image_to_token.", "I2T", xq, xk, xv, DEC_CA_HD, NT,
                  (self.I2T_Q_PROJ, self.I2T_K_PROJ, self.I2T_V_PROJ, self.I2T_ATTN_OUT, self.I2T_MERGED, self.I2T_OUT, GA, NT_PAD))

    def debug_decode(self, tokens_t: torch.Tensor) -> None:
        """Run the mask decoder stage-by-stage as isolated programs, checkpointing
        every intermediate buffer. Assumes preload_decoder_image() already ran so
        SRC_DRAM/KEY_PE_DRAM hold the image embedding + PE. Each stage is compiled
        and executed on its own (fresh device state between, like debug_encode), so a
        clean pass here = correct logic and the single-stream program is the problem;
        a failing stage = a real bug in that op.

        Replays compile_decoder()'s EXACT op sequence — do not let the two drift."""
        _original_print("debug_decode: stepping through decoder ...")
        _dump = os.path.join(SCRIPT_DIR, "hw_decoder_inputs.npz")
        np.savez(_dump,
                 neck=self._read_tensor(self.NECK_OUT_DRAM, GA * DEC_DIM).float().reshape(GA, DEC_DIM).numpy(),
                 src=self._read_tensor(self.SRC_DRAM, GA * DEC_DIM).float().reshape(GA, DEC_DIM).numpy(),
                 key_pe=self._read_tensor(self.KEY_PE_DRAM, GA * DEC_DIM).float().reshape(GA, DEC_DIM).numpy(),
                 tokens=tokens_t.float().numpy())
        _original_print(f"  dumped HW decoder inputs -> {_dump}")
        toks = tokens_t.to(torch.bfloat16).contiguous()
        self.dma_to_accelerator_memory(self.TOKENS_DRAM,    toks.flatten())
        self.dma_to_accelerator_memory(self.TOKENS_PE_DRAM, toks.flatten())

        _rows = []

        _dump_dir = os.environ.get("MOBILESAM_DUMP")
        if _dump_dir:
            os.makedirs(_dump_dir, exist_ok=True)

        def _step(label, fn, checks):
            self._compile_run(fn)
            for nm, addr, n, *rest in checks:
                t = self._read_tensor(addr, n)
                if _dump_dir:
                    np.save(os.path.join(_dump_dir, f"{label}__{nm}.npy"), t.float().numpy())
                nn = torch.isnan(t).sum().item()
                ni = torch.isinf(t).sum().item()
                fin = t[torch.isfinite(t)]
                mx = f"{fin.abs().max().item():.4f}" if fin.numel() else "all-bad"
                tag = "OK " if nn == 0 and ni == 0 else "BAD"
                rowinfo = ""
                if rest and (nn or ni):  # rest[0] = row width → report bad row indices
                    width = rest[0]
                    bad = (~torch.isfinite(t.reshape(-1, width))).any(dim=1).nonzero().squeeze(-1).tolist()
                    rowinfo = f"  bad_rows={bad[:6]}{'…' if len(bad) > 6 else ''} ({len(bad)})"
                _original_print(f"  [{tag}] {label}/{nm}: nans={nn} infs={ni}/{n} max_abs={mx}{rowinfo}")
                _rows.append((f"{label}/{nm}", nn, ni))

        _NTD = NT_PAD * DEC_DIM
        _GAD = GA * DEC_DIM
        _HHD = DEC_HEADS * DEC_HD_PAD
        self._compile_run(self._zero_dec_proj_pads)

        _step_inner = _step

        def _step(label, fn, checks):
            _step_inner(label, fn, checks)
            self._dec_cpu_verify(label)

        for layer_i in range(DEC_LAYERS):
            lw = self.dec_layer_weights[layer_i]
            skip_pe = (layer_i == 0)
            L = f"L{layer_i}"

            if not skip_pe:
                _step(f"{L}.q_in", lambda: eltwise_add_dram(
                    self, self.TOKENS_DRAM, self.TOKENS_PE_DRAM, self.Q_IN_DRAM, _NTD),
                    [("Q_IN", self.Q_IN_DRAM, _NTD)])

            _step(f"{L}.self_attn", lambda lw=lw, skip_pe=skip_pe: self._self_attn(lw, skip_pe),
                  [("SA_Q_PROJ", self.SA_Q_PROJ, NT_PAD * _HHD, _HHD),
                   ("SA_Q_HEADS", self.SA_Q_HEADS, _HHD * NT_PAD),
                   ("SA_ATTN_OUT", self.SA_ATTN_OUT, DEC_HEADS * NT_PAD * DEC_HD_PAD),
                   ("SA_MERGED", self.SA_MERGED, _NTD),
                   ("SA_OUT", self.SA_OUT, _NTD)])

            _step(f"{L}.add1", lambda: eltwise_add_dram(
                self, self.TOKENS_DRAM, self.SA_OUT, self.TOKENS_DRAM, _NTD),
                [("TOKENS", self.TOKENS_DRAM, _NTD, DEC_DIM)])
            _step(f"{L}.norm1", lambda lw=lw: self.layer_norm_core_dram(
                M=NT_PAD, N=DEC_DIM, A_DRAM_ADDR=self.TOKENS_DRAM, OUTPUT_DRAM_ADDR=self.TOKENS_DRAM,
                GAMMA_DRAM_ADDR=lw['norm1_w'], BETA_DRAM_ADDR=lw['norm1_b'], epsilon=LN_EPS),
                [("TOKENS", self.TOKENS_DRAM, _NTD, DEC_DIM)])

            def _t2i(lw=lw):
                eltwise_add_dram(self, self.TOKENS_DRAM, self.TOKENS_PE_DRAM, self.Q_IN_DRAM, _NTD)
                eltwise_add_dram(self, self.SRC_DRAM, self.KEY_PE_DRAM, self.SRC_PE_DRAM, _GAD)
                self._cross_attn_t2i(q_w=lw['t2i_q_w'], q_b=lw['t2i_q_b'], k_w=lw['t2i_k_w'], k_b=lw['t2i_k_b'],
                    v_w=lw['t2i_v_w'], v_b=lw['t2i_v_b'], out_w=lw['t2i_out_w'], out_b=lw['t2i_out_b'],
                    Q_SRC=self.Q_IN_DRAM, KV_SRC=self.SRC_PE_DRAM, V_SRC=self.SRC_DRAM, q_len=NT_PAD)
            _step(f"{L}.t2i", _t2i,
                  [("T2I_Q_HEADS", self.T2I_Q_HEADS, _HHD * NT_PAD),
                   ("T2I_VT", self.T2I_VT, DEC_HEADS * DEC_HD_PAD * GA),
                   ("T2I_ATTN_OUT", self.T2I_ATTN_OUT, DEC_HEADS * NT_PAD * DEC_HD_PAD),
                   ("T2I_MERGED", self.T2I_MERGED, NT_PAD * DEC_HEADS * DEC_CA_HD),
                   ("T2I_OUT", self.T2I_OUT, _NTD)])

            _step(f"{L}.add2", lambda: eltwise_add_dram(
                self, self.TOKENS_DRAM, self.T2I_OUT, self.TOKENS_DRAM, _NTD),
                [("TOKENS", self.TOKENS_DRAM, _NTD, DEC_DIM)])
            _step(f"{L}.norm2", lambda lw=lw: self.layer_norm_core_dram(
                M=NT_PAD, N=DEC_DIM, A_DRAM_ADDR=self.TOKENS_DRAM, OUTPUT_DRAM_ADDR=self.TOKENS_DRAM,
                GAMMA_DRAM_ADDR=lw['norm2_w'], BETA_DRAM_ADDR=lw['norm2_b'], epsilon=LN_EPS),
                [("TOKENS", self.TOKENS_DRAM, _NTD, DEC_DIM)])

            def _mlp(lw=lw):
                self.matmat_mul_core(M=NT_PAD, K=DEC_DIM, N=DEC_MLP_DIM, A_DRAM_ADDR=self.TOKENS_DRAM,
                    B_DRAM_ADDR=lw['mlp_lin1_w'], OUTPUT_DRAM_ADDR=self.MLP_MID, C_DRAM_ADDR=lw['mlp_lin1_b'],
                    bias_mode="broadcast_N", clamp_enable=True)
                self.matmat_mul_core(M=NT_PAD, K=DEC_MLP_DIM, N=DEC_DIM, A_DRAM_ADDR=self.MLP_MID,
                    B_DRAM_ADDR=lw['mlp_lin2_w'], OUTPUT_DRAM_ADDR=self.MLP_OUT, C_DRAM_ADDR=lw['mlp_lin2_b'],
                    bias_mode="broadcast_N")
            _step(f"{L}.mlp", _mlp, [("MLP_MID", self.MLP_MID, NT_PAD * DEC_MLP_DIM),
                                     ("MLP_OUT", self.MLP_OUT, _NTD)])

            def _add_norm3(lw=lw):
                eltwise_add_dram(self, self.TOKENS_DRAM, self.MLP_OUT, self.TOKENS_DRAM, _NTD)
                self.layer_norm_core_dram(M=NT_PAD, N=DEC_DIM, A_DRAM_ADDR=self.TOKENS_DRAM,
                    OUTPUT_DRAM_ADDR=self.TOKENS_DRAM, GAMMA_DRAM_ADDR=lw['norm3_w'], BETA_DRAM_ADDR=lw['norm3_b'],
                    epsilon=LN_EPS)
            _step(f"{L}.add+norm3", _add_norm3, [("TOKENS", self.TOKENS_DRAM, _NTD)])

            def _i2t(lw=lw):
                eltwise_add_dram(self, self.TOKENS_DRAM, self.TOKENS_PE_DRAM, self.TOK_PE_DRAM, _NTD)
                self._cross_attn_i2t(q_w=lw['i2t_q_w'], q_b=lw['i2t_q_b'], k_w=lw['i2t_k_w'], k_b=lw['i2t_k_b'],
                    v_w=lw['i2t_v_w'], v_b=lw['i2t_v_b'], out_w=lw['i2t_out_w'], out_b=lw['i2t_out_b'],
                    Q_SRC=self.SRC_PE_DRAM, KV_SRC=self.TOK_PE_DRAM, V_SRC=self.TOKENS_DRAM)
            _step(f"{L}.i2t", _i2t,
                  [("I2T_ATTN_OUT", self.I2T_ATTN_OUT, DEC_HEADS * GA * DEC_HD_PAD),
                   ("I2T_MERGED", self.I2T_MERGED, GA * DEC_HEADS * DEC_CA_HD),
                   ("I2T_OUT", self.I2T_OUT, _GAD)])

            def _add_norm4(lw=lw):
                eltwise_add_dram(self, self.SRC_DRAM, self.I2T_OUT, self.SRC_DRAM, _GAD)
                self.layer_norm_core_dram(M=GA, N=DEC_DIM, A_DRAM_ADDR=self.SRC_DRAM,
                    OUTPUT_DRAM_ADDR=self.SRC_DRAM, GAMMA_DRAM_ADDR=lw['norm4_w'], BETA_DRAM_ADDR=lw['norm4_b'],
                    epsilon=LN_EPS)
            _step(f"{L}.add+norm4", _add_norm4, [("SRC", self.SRC_DRAM, _GAD)])

        fa = self.dec_final_attn
        def _final(fa=fa):
            eltwise_add_dram(self, self.TOKENS_DRAM, self.TOKENS_PE_DRAM, self.Q_IN_DRAM, _NTD)
            eltwise_add_dram(self, self.SRC_DRAM, self.KEY_PE_DRAM, self.SRC_PE_DRAM, _GAD)
            self._cross_attn_t2i(q_w=fa['q_w'], q_b=fa['q_b'], k_w=fa['k_w'], k_b=fa['k_b'],
                v_w=fa['v_w'], v_b=fa['v_b'], out_w=fa['out_w'], out_b=fa['out_b'],
                Q_SRC=self.Q_IN_DRAM, KV_SRC=self.SRC_PE_DRAM, V_SRC=self.SRC_DRAM, q_len=NT_PAD)
            eltwise_add_dram(self, self.TOKENS_DRAM, self.T2I_OUT, self.TOKENS_DRAM, _NTD)
            self.layer_norm_core_dram(M=NT_PAD, N=DEC_DIM, A_DRAM_ADDR=self.TOKENS_DRAM,
                OUTPUT_DRAM_ADDR=self.TOKENS_DRAM, GAMMA_DRAM_ADDR=self.dec_final_norm['w'],
                BETA_DRAM_ADDR=self.dec_final_norm['b'], epsilon=LN_EPS)
        _step("final_attn", _final, [("T2I_OUT", self.T2I_OUT, _NTD),
                                     ("TOKENS", self.TOKENS_DRAM, _NTD)])

        def _upscale():
            dram_zero_fill(self, self.UP0_OUT, 128 * 128 * 64)
            conv_transpose2d_2x2_dram(self, INPUT_DRAM_ADDR=self.SRC_DRAM, OUTPUT_DRAM_ADDR=self.UP0_OUT,
                TEMP_DRAM_ADDR=self.UP0_SCATTER, WEIGHT_SLICES=self.DEC_UP0_W, BIAS_DRAM_ADDR=self.DEC_UP0_B,
                H=IMG_H, W=IMG_W, C_in=DEC_DIM, C_out=64)
            self.layer_norm_core_dram(M=128 * 128, N=64, A_DRAM_ADDR=self.UP0_OUT,
                OUTPUT_DRAM_ADDR=self.UP_LN_OUT, GAMMA_DRAM_ADDR=self.DEC_UP_LN_W, BETA_DRAM_ADDR=self.DEC_UP_LN_B,
                epsilon=LN2D_EPS)
            self.matmat_mul_core(M=128 * 128, K=64, N=64, A_DRAM_ADDR=self.UP_LN_OUT,
                B_DRAM_ADDR=self.GELU_ID_ADDR, OUTPUT_DRAM_ADDR=self.UP_LN_OUT, gelu_enable=True)
            dram_zero_fill(self, self.UP1_OUT, 256 * 256 * 64)
            conv_transpose2d_2x2_dram(self, INPUT_DRAM_ADDR=self.UP_LN_OUT, OUTPUT_DRAM_ADDR=self.UP1_OUT,
                TEMP_DRAM_ADDR=self.UP1_SCATTER, WEIGHT_SLICES=self.DEC_UP1_W, BIAS_DRAM_ADDR=self.DEC_UP1_B,
                H=128, W=128, C_in=64, C_out=64)
        _step("upscale", _upscale, [("UP0_OUT", self.UP0_OUT, 128 * 128 * 64),
                                    ("UP_LN_OUT", self.UP_LN_OUT, 128 * 128 * 64),
                                    ("UP1_OUT", self.UP1_OUT, 256 * 256 * 64)])

        def _hyper():
            for m in range(4):
                hw = self.dec_hyper_weights[m]
                tok_addr = self.TOKENS_DRAM + (1 + m) * DEC_DIM * BPE
                self.matmat_mul_core(M=1, K=DEC_DIM, N=DEC_DIM, A_DRAM_ADDR=tok_addr, B_DRAM_ADDR=hw['l0_w'],
                    OUTPUT_DRAM_ADDR=self.HYPER_MID1, C_DRAM_ADDR=hw['l0_b'], bias_mode="broadcast_N", clamp_enable=True)
                self.matmat_mul_core(M=1, K=DEC_DIM, N=DEC_DIM, A_DRAM_ADDR=self.HYPER_MID1, B_DRAM_ADDR=hw['l1_w'],
                    OUTPUT_DRAM_ADDR=self.HYPER_MID2, C_DRAM_ADDR=hw['l1_b'], bias_mode="broadcast_N", clamp_enable=True)
                self.matmat_mul_core(M=1, K=DEC_DIM, N=64, A_DRAM_ADDR=self.HYPER_MID2, B_DRAM_ADDR=hw['l2_w'],
                    OUTPUT_DRAM_ADDR=self.HYPER_OUT + m * 64 * BPE, C_DRAM_ADDR=hw['l2_b'], bias_mode="broadcast_N")
        _step("hyper", _hyper, [("HYPER_OUT", self.HYPER_OUT, 4 * 64)])

        def _mask():
            UP_FLAT_ELEMS = 256 * 256
            for m in range(4):
                self.matmat_mul_core(M=1, K=64, N=UP_FLAT_ELEMS, A_DRAM_ADDR=self.HYPER_OUT + m * 64 * BPE,
                    B_DRAM_ADDR=self.UP1_OUT, OUTPUT_DRAM_ADDR=self.MASK_OUT + m * UP_FLAT_ELEMS * BPE)
        _step("mask", _mask, [("MASK_OUT", self.MASK_OUT, 4 * 256 * 256)])

        def _iou():
            iw = self.dec_iou_weights
            self.matmat_mul_core(M=1, K=DEC_DIM, N=DEC_DIM, A_DRAM_ADDR=self.TOKENS_DRAM, B_DRAM_ADDR=iw['l0_w'],
                OUTPUT_DRAM_ADDR=self.IOU_MID1, C_DRAM_ADDR=iw['l0_b'], bias_mode="broadcast_N", clamp_enable=True)
            self.matmat_mul_core(M=1, K=DEC_DIM, N=DEC_DIM, A_DRAM_ADDR=self.IOU_MID1, B_DRAM_ADDR=iw['l1_w'],
                OUTPUT_DRAM_ADDR=self.IOU_MID2, C_DRAM_ADDR=iw['l1_b'], bias_mode="broadcast_N", clamp_enable=True)
            self.matmat_mul_core(M=1, K=DEC_DIM, N=64, A_DRAM_ADDR=self.IOU_MID2, B_DRAM_ADDR=iw['l2_w'],
                OUTPUT_DRAM_ADDR=self.IOU_OUT, C_DRAM_ADDR=iw['l2_b'], bias_mode="broadcast_N")
        _step("iou", _iou, [("IOU_OUT", self.IOU_OUT, 64)])

        # SA_Q_PROJ/SA_Q_HEADS carry NaN/Inf only in the head-dim pad columns
        # (head_dim 32→64), written by matmat_mul_core into the pad slots. Self-attn
        # discards them: the QK·V flash masks padded KV and multihead_merge unpads to
        # the real 32 dims, so SA_ATTN_OUT onward is clean. Benign — not a failure.
        _benign = ("SA_Q_PROJ", "SA_Q_HEADS")
        _bad = [r[0] for r in _rows if (r[1] or r[2]) and not any(b in r[0] for b in _benign)]
        if _bad:
            assert False, f"debug_decode: NaN/Inf first at {_bad[0]} ({len(_bad)} bad checkpoints): {_bad[:8]}"
        _original_print("debug_decode: all checkpoints passed ✓")

    # ------------------------------------------------------------------
    # Binary dump (for run_from_bin)
    # ------------------------------------------------------------------

    def dump_params_to_file(self, bin_dir: str):
        """Dump params + tensor layout to bin_dir/params.bin + params.json."""
        os.makedirs(bin_dir, exist_ok=True)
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
        # Tensor offsets relative to tensor DRAM base (re-allocated by run_from_bin)
        tensor_ofs = {
            "pe_in": self.PE_IN_DRAM - self._tensor_dram_base,
            "tokens": self.TOKENS_DRAM - self._tensor_dram_base,
            "tokens_pe": self.TOKENS_PE_DRAM - self._tensor_dram_base,
            "src": self.SRC_DRAM - self._tensor_dram_base,
            "key_pe": self.KEY_PE_DRAM - self._tensor_dram_base,
            "neck_out": self.NECK_OUT_DRAM - self._tensor_dram_base,
            "mask_out": self.MASK_OUT - self._tensor_dram_base,
            "iou_out": self.IOU_OUT - self._tensor_dram_base,
        }
        tensor_sizes = {
            "pe_in": ENC_IN_H * ENC_IN_W * ENC_CIN_PAD * BPE,
            "tokens": NT_PAD * DEC_DIM * BPE,
            "tokens_pe": NT_PAD * DEC_DIM * BPE,
            "src": GA * DEC_DIM * BPE,
            "key_pe": GA * DEC_DIM * BPE,
            "neck_out": 4096 * 256 * BPE,
            "mask_out": 4 * 65536 * BPE,
            "iou_out": 64 * BPE,
        }
        with open(meta_path, "w") as f:
            json.dump({"artifact_version": MOBILESAM_ARTIFACT_VERSION,
                       "size": total, "tensors": tensor_ofs,
                       "tensor_sizes": tensor_sizes}, f)
        _original_print(f"  Params: {total / 1024**2:.1f} MB → {bin_path}")

    def dump_programs_to_file(self, enc_prog_addr: int, dec_prog_addr: int, bin_dir: str):
        """Read encoder+decoder programs from DRAM and save to bin_dir/programs.bin + programs.json.

        Program sizes are inferred from sequential DRAM layout
        (encoder compiled first, decoder second).
        """
        assert self.NE == 1, "programs.bin is a single-engine image (no worker programs)"
        os.makedirs(bin_dir, exist_ok=True)
        bin_path = os.path.join(bin_dir, "programs.bin")
        meta_path = os.path.join(bin_dir, "programs.json")
        total_usage = self.get_program_dram_usage()
        enc_size = dec_prog_addr - enc_prog_addr
        dec_size = total_usage - enc_size
        programs = [
            ("encoder", enc_prog_addr, enc_size),
            ("decoder", dec_prog_addr, dec_size),
        ]
        # "flops": counted theoretical FLOPs per program, so a run from bins can report them.
        manifest = {"artifact_version": MOBILESAM_ARTIFACT_VERSION, "engines": int(self.NE), "programs": {},
                    "flops": dict(getattr(self, "program_flops", {}) or {})}
        all_bytes = bytearray()
        CHUNK = 1 * 1024 * 1024
        for name, addr, size in programs:
            offset_in_file = len(all_bytes)
            remaining = size
            while remaining > 0:
                sz = min(CHUNK, remaining)
                buf = bytearray(sz)
                self.dma_read(DMA_DEVICE_C2H, addr + (size - remaining), buf, sz)
                all_bytes.extend(buf)
                remaining -= sz
            manifest["programs"][name] = {"offset": offset_in_file, "size": size}
        with open(bin_path, "wb") as f:
            f.write(all_bytes)
        with open(meta_path, "w") as f:
            json.dump(manifest, f)
        _sz = len(all_bytes)
        _sz_str = f"{_sz/1024**3:.2f} GB" if _sz >= 1024**3 else f"{_sz/1024**2:.1f} MB"
        _original_print(f"  Programs: {_sz_str} ({_sz} bytes) → {bin_path}")

    def _encoder_ops(self, flush, gpr_s0: int = None,
                     gpr_ntok: int = None, gpr_hw: int = None, gpr_flash: int = None,
                     gpr_pbi: int = None):
        """All encoder instruction ops.

        Every op runs inside a _region(): at --engines 1 the bodies run back to back on this
        engine with the full ranges (the original single-engine stream, op for op). Under N
        engines each body is replayed per engine on its own share -- whole output rows for
        convs / norms / matmuls / residuals, whole windows for attention (_run_vit_block) --
        and each region ends in a full fence. A fence is needed wherever the next op reads
        rows another engine wrote (3x3 conv halos, window partition) or overwrites rows
        another engine still reads; the regions below are cut exactly there."""
        sharded = self._shard_active
        _C0, _EXP = ENC_C0P, ENC_S0_C_EXP

        def _set_s0(ue, n):
            if gpr_s0 is not None:
                ue._isa_reg_counter = gpr_s0 + 1
                ue.reset_inst_ptr_counter()
                ue.generate_instruction_add_set(
                    dst_reg_idx=gpr_s0, immediate_value=n)

        def _hr(n_rows, e):
            """kwargs restricting a 3x3 conv to engine e's output rows (none at N == 1)."""
            if not sharded:
                return {}
            h0, nh = self._part(n_rows, e)
            return {"h_range": (h0, h0 + nh)}

        # conv0: (1024×1024, 64) → (512×512, 64)  [Conv-BN-GELU]
        def _conv0(ue, e):
            conv2d_3x3_stride2_dram(
                ue, self.PE_IN_DRAM, self.PE_MID_DRAM, self._pe("pe_im2col", self.PE_IM2COL, e),
                self.PE_W0_DRAM, self.PE_B0_DRAM, self.PE_ZERO_DRAM,
                ENC_IN_H, ENC_IN_W, ENC_CIN_PAD, ENC_C0P, gelu_enable=True,
                **_hr(ENC_IN_H // 2, e))
        self._region(_conv0)

        # conv2: (512×512, 64) → (256×256, 64)  [Conv-BN]   (reads conv0's row halo)
        def _conv2(ue, e):
            conv2d_3x3_stride2_dram(
                ue, self.PE_MID_DRAM, self.PE_OUT_DRAM, self._pe("pe_im2col", self.PE_IM2COL, e),
                self.PE_W2_DRAM, self.PE_B2_DRAM, self.PE_ZERO_DRAM,
                ENC_IN_H // 2, ENC_IN_W // 2, ENC_C0P, ENC_C0P,
                **_hr(ENC_S0_H, e))
        self._region(_conv2)

        flush()

        # ---- Stage 0: 2× MBConv ----
        _s0_blocks = [
            (self.PE_OUT_DRAM, self.S0B0_OUT_DRAM,
             self.S0B0_C1W, self.S0B0_C1B, self.S0B0_C2W, self.S0B0_C2B, self.S0B0_C3W, self.S0B0_C3B),
            (self.S0B0_OUT_DRAM, self.S0B1_OUT_DRAM,
             self.S0B1_C1W, self.S0B1_C1B, self.S0B1_C2W, self.S0B1_C2B, self.S0B1_C3W, self.S0B1_C3B),
        ]
        for _in, _out, c1w, c1b, c2w, c2b, c3w, c3b in _s0_blocks:
            # conv1: 1×1 expand (256×256, 64) → (256×256, 256) + GELU   [own pixel rows]
            def _c1(ue, e, _in=_in, c1w=c1w, c1b=c1b):
                h0, nh = self._part(ENC_S0_H, e)
                if nh == 0:
                    return
                p0 = h0 * ENC_S0_W
                _set_s0(ue, nh * ENC_S0_W)
                conv2d_1x1_dram(ue, _in + p0 * _C0 * _BPE, self.S0_EXP_DRAM + p0 * _EXP * _BPE,
                                c1w, c1b,
                                nh, ENC_S0_W, _C0, _EXP,
                                gelu_enable=True, gpr_M_reg=gpr_s0)
            self._region(_c1)

            # conv2: depthwise 3×3 + GELU (reads conv1's row halo), conv3: 1×1 project,
            # residual add, GELU via identity matmul -- all on this engine's rows.
            def _c2(ue, e, _in=_in, _out=_out, c2w=c2w, c2b=c2b, c3w=c3w, c3b=c3b):
                h0, nh = self._part(ENC_S0_H, e)
                if nh == 0:
                    return
                p0, n = h0 * ENC_S0_W, nh * ENC_S0_W
                conv2d_3x3_dw_dram(
                    ue, self.S0_EXP_DRAM, self.S0_DW_DRAM,
                    self._pe("s0_im2col", self.S0_IM2COL, e),
                    c2w, c2b, self.S0_ZERO_DRAM,
                    ENC_S0_H, ENC_S0_W, _EXP, gelu_enable=True,
                    gpr_M_reg=gpr_s0, ZERO_ROW_DRAM_ADDR=self.S0_ZERO_ROW_DRAM,
                    **_hr(ENC_S0_H, e))
                flush()
                _set_s0(ue, n)
                conv2d_1x1_dram(ue, self.S0_DW_DRAM + p0 * _EXP * _BPE, _out + p0 * _C0 * _BPE,
                                c3w, c3b,
                                nh, ENC_S0_W, _EXP, _C0,
                                gpr_M_reg=gpr_s0)
                # residual add + GELU via identity matmul
                off = p0 * _C0 * _BPE
                eltwise_add_dram(ue, _in + off, _out + off, _out + off, n * _C0)
                _set_s0(ue, n)
                ue.matmat_mul_core(
                    M=n, K=_C0, N=_C0,
                    A_DRAM_ADDR=_out + off,
                    B_DRAM_ADDR=self.IDENTITY_DRAM,
                    OUTPUT_DRAM_ADDR=_out + off,
                    gelu_enable=True, gpr_M_reg=gpr_s0)
            self._region(_c2)
            flush()

        # ---- PatchMerging 0→1 ----
        def _pm01_c1(ue, e):
            h0, nh = self._part(ENC_S0_H, e)
            if nh == 0:
                return
            p0 = h0 * ENC_S0_W
            _set_s0(ue, nh * ENC_S0_W)
            conv2d_1x1_dram(ue, self.S0B1_OUT_DRAM + p0 * _C0 * _BPE,
                            self.PM01_EXP_DRAM + p0 * ENC_S1_C * _BPE,
                            self.PM01_W1_DRAM, self.PM01_B1_DRAM,
                            nh, ENC_S0_W, _C0, ENC_S1_C,
                            gelu_enable=True, gpr_M_reg=gpr_s0)
        self._region(_pm01_c1)

        def _pm01_c23(ue, e):
            h0, nh = self._part(ENC_S1_H, e)          # stride-2 output rows
            if nh == 0:
                return
            p0 = h0 * ENC_S1_W
            conv2d_3x3_dw_stride2_dram(
                ue, self.PM01_EXP_DRAM, self.PM01_DW_DRAM,
                self._pe("pm01_im2col", self.PM01_IM2COL_DRAM, e),
                self.PM01_W2_DRAM, self.PM01_B2_DRAM, self.PM01_ZERO_DRAM,
                ENC_S0_H, ENC_S0_W, ENC_S1_C, gelu_enable=True,
                gpr_M_reg=gpr_s0, **_hr(ENC_S1_H, e))
            conv2d_1x1_dram(ue, self.PM01_DW_DRAM + p0 * ENC_S1_C * _BPE,
                            self.PM01_OUT_DRAM + p0 * ENC_S1_C * _BPE,
                            self.PM01_W3_DRAM, self.PM01_B3_DRAM,
                            nh, ENC_S1_W, ENC_S1_C, ENC_S1_C)
        self._region(_pm01_c23)
        flush()

        # ---- Stage 1: 2× TinyViTBlock ----
        self._run_s1_block(self.S1B[0], self.PM01_OUT_DRAM, self.S1B0_OUT_DRAM, gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_flash=gpr_flash, gpr_pbi=gpr_pbi)
        flush()
        self._run_s1_block(self.S1B[1], self.S1B0_OUT_DRAM, self.S1B1_OUT_DRAM, gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_flash=gpr_flash, gpr_pbi=gpr_pbi)
        flush()

        # ---- PatchMerging 1→2 ----
        _CP  = ENC_S2_C_PAD

        def _pm12_c1(ue, e):
            h0, nh = self._part(ENC_S1_H, e)
            if nh == 0:
                return
            p0 = h0 * ENC_S1_W
            conv2d_1x1_dram(ue, self.S1B1_OUT_DRAM + p0 * ENC_S1_C * _BPE,
                            self.PM12_EXP_DRAM + p0 * _CP * _BPE,
                            self.PM12_W1_DRAM, self.PM12_B1_DRAM,
                            nh, ENC_S1_W, ENC_S1_C, _CP, gelu_enable=True)
        self._region(_pm12_c1)

        def _pm12_c23(ue, e):
            h0, nh = self._part(ENC_S2_H, e)          # stride-2 output rows
            if nh == 0:
                return
            p0 = h0 * ENC_S2_W
            conv2d_3x3_dw_stride2_dram(ue, self.PM12_EXP_DRAM, self.PM12_DW_DRAM,
                                       self._pe("pm12_im2col", self.PM12_IM2COL_DRAM, e),
                                       self.PM12_W2_DRAM, self.PM12_B2_DRAM, self.PM12_ZERO_DRAM,
                                       ENC_S1_H, ENC_S1_W, _CP, gelu_enable=True,
                                       **_hr(ENC_S2_H, e))
            conv2d_1x1_dram(ue, self.PM12_DW_DRAM + p0 * _CP * _BPE,
                            self.PM12_OUT_DRAM + p0 * _CP * _BPE,
                            self.PM12_W3_DRAM, self.PM12_B3_DRAM,
                            nh, ENC_S2_W, _CP, _CP, gelu_enable=False)
        self._region(_pm12_c23)
        flush()

        # ---- Stage 2: 6× TinyViTBlock ----
        _s2_io = [
            (self.PM12_OUT_DRAM, self.S2B0_OUT_DRAM),
            (self.S2B0_OUT_DRAM, self.S2B1_OUT_DRAM),
            (self.S2B1_OUT_DRAM, self.S2B2_OUT_DRAM),
            (self.S2B2_OUT_DRAM, self.S2B3_OUT_DRAM),
            (self.S2B3_OUT_DRAM, self.S2B4_OUT_DRAM),
            (self.S2B4_OUT_DRAM, self.S2B5_OUT_DRAM),
        ]
        for _bi, (_in, _out) in enumerate(_s2_io):
            self._run_s2_block(self.S2B[_bi], _in, _out, gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_flash=gpr_flash, gpr_pbi=gpr_pbi)
            flush()

        # ---- PatchMerging 2→3 ----
        _C23 = ENC_S3_C

        def _pm23_c1(ue, e):
            h0, nh = self._part(ENC_S2_H, e)
            if nh == 0:
                return
            p0 = h0 * ENC_S2_W
            conv2d_1x1_dram(ue, self.S2B5_OUT_DRAM + p0 * _CP * _BPE,
                            self.PM23_EXP_DRAM + p0 * _C23 * _BPE,
                            self.PM23_W1_DRAM, self.PM23_B1_DRAM,
                            nh, ENC_S2_W, _CP, _C23, gelu_enable=True)
        self._region(_pm23_c1)

        def _pm23_c23(ue, e):
            h0, nh = self._part(ENC_S2_H, e)
            if nh == 0:
                return
            p0 = h0 * ENC_S2_W
            conv2d_3x3_dw_dram(ue, self.PM23_EXP_DRAM, self.PM23_DW_DRAM,
                               self._pe("pm23_im2col", self.PM23_IM2COL_DRAM, e),
                               self.PM23_W2_DRAM, self.PM23_B2_DRAM, self.PM23_ZERO_DRAM,
                               ENC_S2_H, ENC_S2_W, _C23, gelu_enable=True,
                               **_hr(ENC_S2_H, e))
            conv2d_1x1_dram(ue, self.PM23_DW_DRAM + p0 * _C23 * _BPE,
                            self.PM23_OUT_DRAM + p0 * _C23 * _BPE,
                            self.PM23_W3_DRAM, self.PM23_B3_DRAM,
                            nh, ENC_S2_W, _C23, _C23, gelu_enable=False)
        self._region(_pm23_c23)
        flush()

        # ---- Stage 3: 2× TinyViTBlock ----
        self._run_s3_block(self.S3B[0], self.PM23_OUT_DRAM, self.S3B0_OUT_DRAM, gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_flash=gpr_flash, gpr_pbi=gpr_pbi)
        flush()
        self._run_s3_block(self.S3B[1], self.S3B0_OUT_DRAM, self.S3B1_OUT_DRAM, gpr_ntok=gpr_ntok, gpr_hw=gpr_hw, gpr_flash=gpr_flash, gpr_pbi=gpr_pbi)
        flush()

        # ---- Neck ----
        _NECK_C_IN  = ENC_S3_C    # 320
        _NECK_C_OUT = 256
        _NECK_H = _NECK_W = ENC_S3_H   # 64

        def _neck_ln(ue, buf, g, b, p0, n):
            ue._isa_reg_counter = gpr_hw + 1
            ue.reset_inst_ptr_counter()
            ue.generate_instruction_add_set(dst_reg_idx=gpr_hw, immediate_value=n)
            ue.layer_norm_core_dram(
                M=n, N=_NECK_C_OUT,
                A_DRAM_ADDR=buf + p0 * _NECK_C_OUT * _BPE,
                OUTPUT_DRAM_ADDR=buf + p0 * _NECK_C_OUT * _BPE,
                GAMMA_DRAM_ADDR=g,
                BETA_DRAM_ADDR=b,
                gpr_M_reg=gpr_hw,
                ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[_NECK_C_OUT],
                INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[_NECK_C_OUT],
                epsilon=LN2D_EPS,   # neck.1 / neck.3 are LayerNorm2d(eps=1e-6)
            )

        # neck.0: Conv1x1(320→256), no bias; neck.1: LayerNorm2d(256) over channels per pixel
        def _neck_a(ue, e):
            h0, nh = self._part(_NECK_H, e)
            if nh == 0:
                return
            p0, n = h0 * _NECK_W, nh * _NECK_W
            ue.matmat_mul_core(
                M=n, K=_NECK_C_IN, N=_NECK_C_OUT,
                A_DRAM_ADDR=self.S3B1_OUT_DRAM + p0 * _NECK_C_IN * _BPE,
                B_DRAM_ADDR=self.NECK_C1_W,
                OUTPUT_DRAM_ADDR=self.NECK_BUF1_DRAM + p0 * _NECK_C_OUT * _BPE,
            )
            _neck_ln(ue, self.NECK_BUF1_DRAM, self.NECK_LN1_G, self.NECK_LN1_B, p0, n)
        self._region(_neck_a)
        flush()

        # neck.2: Conv3x3(256→256, pad=1), no bias (reads neck.1's row halo); neck.3: LayerNorm2d
        def _neck_b(ue, e):
            h0, nh = self._part(_NECK_H, e)
            if nh == 0:
                return
            p0, n = h0 * _NECK_W, nh * _NECK_W
            conv2d_3x3_stride1_dram(
                ue,
                INPUT_DRAM_ADDR=self.NECK_BUF1_DRAM,
                OUTPUT_DRAM_ADDR=self.NECK_OUT_DRAM,
                IM2COL_DRAM_ADDR=self._pe("neck_im2col", self.NECK_IM2COL_DRAM, e),
                WEIGHT_DRAM_ADDR=self.NECK_C3_W,
                BIAS_DRAM_ADDR=self.NECK_ZERO,
                ZERO_PAD_DRAM_ADDR=self.NECK_ZERO,
                H=_NECK_H, W=_NECK_W, C_in=_NECK_C_OUT, C_out=_NECK_C_OUT,
                **_hr(_NECK_H, e),
            )
            _neck_ln(ue, self.NECK_OUT_DRAM, self.NECK_LN2_G, self.NECK_LN2_B, p0, n)
        self._region(_neck_b)
        flush()






# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _assemble_tokens(checkpoint_path: str, sparse_t: torch.Tensor) -> torch.Tensor:
    """Build (NT_PAD, 256) padded token tensor from iou+mask weights + sparse prompt.

    sparse_t: (2, 256) bf16 — [point_token, not-a-point-pad] from prompt_encoder.
    """
    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    iou_tok   = sd["mask_decoder.iou_token.weight"].to(torch.bfloat16)    # (1, 256)
    mask_toks = sd["mask_decoder.mask_tokens.weight"].to(torch.bfloat16)  # (4, 256)

    tokens = torch.zeros(NT_PAD, DEC_DIM, dtype=torch.bfloat16)
    tokens[0]   = iou_tok[0]
    tokens[1:5] = mask_toks
    tokens[5:7] = sparse_t.to(torch.bfloat16).reshape(2, DEC_DIM)
    return tokens


def conv2d_3x3_dw_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                        IM2COL_DRAM_ADDR: int, WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                        ZERO_PAD_DRAM_ADDR: int,
                        H: int, W: int, C: int,
                        gelu_enable: bool = False,
                        gpr_M_reg: int | None = None,
                        ZERO_ROW_DRAM_ADDR: int | None = None,
                        h_range: tuple | None = None) -> None:
    """Depthwise Conv2d(kernel=3, stride=1, pad=1, groups=C). HWC layout.
    C must be a multiple of 64. Block-diagonal matmul per 64-channel block.
    If ZERO_ROW_DRAM_ADDR is provided (W*64 zeros), uses the fast full-row SRAM approach:
    loads 3 input rows to SRAM per output row and does 9 strided scatter writes to build
    im2col — reducing Python DMA calls by ~128x vs the per-pixel approach.
    """
    # --- PBI delegation (legacy body below retained but unreachable) ---
    if getattr(ue, "_enc_pbi_dw", True):
        return conv2d_3x3_dw_pbi(ue, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, IM2COL_DRAM_ADDR,
                                 WEIGHT_DRAM_ADDR, BIAS_DRAM_ADDR, H, W, C,
                                 stride=1, gelu_enable=gelu_enable, h_range=h_range)
    assert h_range is None, "h_range needs the PBI depthwise path (ENC_PBI_DW=1)"
    BLK = 64
    K   = 9 * BLK
    n_blocks = C // BLK

    if ZERO_ROW_DRAM_ADDR is not None:
        # ---- Fast path: full-row SRAM approach ----
        # SRAM layout (elements, not bytes):
        #   [0          : W*BLK]      row h-1
        #   [W*BLK      : 2*W*BLK]   row h
        #   [2*W*BLK    : 3*W*BLK]   row h+1
        #   [3*W*BLK    : 4*W*BLK]   TEMP_OUT (output scatter)
        #   [4*W*BLK    : 4*W*BLK+BLK]  zero pixel (permanent, for boundary writes)
        W_BLK_B = W * BLK * _BPE          # bytes per row in SRAM
        SRAM_ROWS = [0, W_BLK_B, 2 * W_BLK_B]
        SRAM_TEMP = 3 * W_BLK_B
        SRAM_ZERO = 4 * W_BLK_B           # permanent zero pixel slot
        TEMP_OUT  = IM2COL_DRAM_ADDR + W * K * _BPE  # DRAM temp after im2col

        # Load one BLK zero pixel into SRAM once (reused for all boundary writes)
        ue.accelerator_memory_to_sram(ZERO_PAD_DRAM_ADDR, SRAM_ZERO, BLK)

        for blk in range(n_blocks):
            c_off  = blk * BLK
            W_ADDR = WEIGHT_DRAM_ADDR + blk * BLK * K * _BPE
            B_ADDR = BIAS_DRAM_ADDR   + c_off * _BPE

            for h in range(H):
                # Load 3 input rows (use ZERO_ROW for out-of-bounds h)
                for dy_i, dy in enumerate((-1, 0, 1)):
                    nh = h + dy
                    if 0 <= nh < H:
                        src = INPUT_DRAM_ADDR + nh * W * C * _BPE + c_off * _BPE
                    else:
                        src = ZERO_ROW_DRAM_ADDR
                    ue.accelerator_memory_to_sram(src, SRAM_ROWS[dy_i], W * BLK)

                # Build im2col via 9 strided scatter writes (one per patch position)
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        ki = (dy + 1) * 3 + (dx + 1)
                        sram_row = SRAM_ROWS[dy + 1]
                        # valid output column range where input col w+dx is in-bounds
                        w0 = max(0, -dx)          # first valid output col
                        w1 = min(W, W - dx)       # exclusive last
                        w_valid = w1 - w0

                        # zero-write for the one boundary pixel (if any)
                        if dx == -1:
                            ue.sram_to_accelerator_memory(
                                SRAM_ZERO,
                                IM2COL_DRAM_ADDR + 0 * K * _BPE + ki * BLK * _BPE, BLK)
                        elif dx == 1:
                            ue.sram_to_accelerator_memory(
                                SRAM_ZERO,
                                IM2COL_DRAM_ADDR + (W - 1) * K * _BPE + ki * BLK * _BPE, BLK)

                        # strided scatter: input pixels w0..w1-1 → im2col rows w0..w1-1
                        # source SRAM: sram_row + max(0,dx)*BLK*_BPE  (first input pixel = w0+dx)
                        ue.sram_to_accelerator_memory(
                            sram_row + max(0, dx) * BLK * _BPE,
                            IM2COL_DRAM_ADDR + w0 * K * _BPE + ki * BLK * _BPE,
                            w_valid * BLK,
                            stride_bytes_per_chunk=BLK * _BPE,
                            stride_jump_bytes=K * _BPE)

                # Matmul: (W, K) × (K, BLK) → TEMP_OUT (W, BLK)
                if gpr_M_reg is not None:
                    ue._isa_reg_counter = gpr_M_reg + 1
                    ue.reset_inst_ptr_counter()
                    ue.generate_instruction_add_set(dst_reg_idx=gpr_M_reg, immediate_value=W)
                ue.matmat_mul_core(
                    M=W, K=K, N=BLK,
                    A_DRAM_ADDR=IM2COL_DRAM_ADDR,
                    B_DRAM_ADDR=W_ADDR,
                    OUTPUT_DRAM_ADDR=TEMP_OUT,
                    C_DRAM_ADDR=B_ADDR, bias_mode="broadcast_N",
                    gelu_enable=gelu_enable,
                    gpr_M_reg=gpr_M_reg)

                # Scatter output: (W, BLK) → OUTPUT with channel stride C
                ue.accelerator_memory_to_sram(TEMP_OUT, SRAM_TEMP, W * BLK)
                ue.sram_to_accelerator_memory(
                    SRAM_TEMP,
                    OUTPUT_DRAM_ADDR + h * W * C * _BPE + c_off * _BPE,
                    W * BLK,
                    stride_bytes_per_chunk=BLK * _BPE,
                    stride_jump_bytes=C * _BPE)
        return

    # ---- Fallback: per-pixel approach (no ZERO_ROW_DRAM provided) ----
    W_CHUNK = max(1, URAM_NEAR_FULL_ELEMENTS // (K + BLK))
    for blk in range(n_blocks):
        c_off  = blk * BLK
        W_ADDR = WEIGHT_DRAM_ADDR + blk * BLK * K * _BPE
        B_ADDR = BIAS_DRAM_ADDR   + c_off * _BPE
        TEMP_OUT = IM2COL_DRAM_ADDR + W_CHUNK * K * _BPE
        for h in range(H):
            for w_start in range(0, W, W_CHUNK):
                w_end   = min(w_start + W_CHUNK, W)
                w_count = w_end - w_start
                sram_off = 0
                for w in range(w_start, w_end):
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            nh, nw = h + dy, w + dx
                            patch_sram = sram_off + ((dy + 1) * 3 + (dx + 1)) * BLK * _BPE
                            if 0 <= nh < H and 0 <= nw < W:
                                ue.accelerator_memory_to_sram(
                                    INPUT_DRAM_ADDR + (nh * W + nw) * C * _BPE + c_off * _BPE,
                                    patch_sram, BLK)
                            else:
                                ue.accelerator_memory_to_sram(ZERO_PAD_DRAM_ADDR, patch_sram, BLK)
                    sram_off += K * _BPE
                ue.sram_to_accelerator_memory(0x00000, IM2COL_DRAM_ADDR, w_count * K)
                if gpr_M_reg is not None:
                    ue._isa_reg_counter = gpr_M_reg + 1
                    ue.reset_inst_ptr_counter()
                    ue.generate_instruction_add_set(dst_reg_idx=gpr_M_reg, immediate_value=w_count)
                ue.matmat_mul_core(
                    M=w_count, K=K, N=BLK,
                    A_DRAM_ADDR=IM2COL_DRAM_ADDR,
                    B_DRAM_ADDR=W_ADDR,
                    OUTPUT_DRAM_ADDR=TEMP_OUT,
                    C_DRAM_ADDR=B_ADDR, bias_mode="broadcast_N",
                    gelu_enable=gelu_enable,
                    gpr_M_reg=gpr_M_reg)
                ue.accelerator_memory_to_sram(TEMP_OUT, 0x00000, w_count * BLK)
                ue.sram_to_accelerator_memory(
                    0x00000,
                    OUTPUT_DRAM_ADDR + (h * W + w_start) * C * _BPE + c_off * _BPE,
                    w_count * BLK,
                    stride_bytes_per_chunk=BLK * _BPE,
                    stride_jump_bytes=C * _BPE)


def conv2d_3x3_dw_stride2_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                IM2COL_DRAM_ADDR: int, WEIGHT_DRAM_ADDR: int, BIAS_DRAM_ADDR: int,
                                ZERO_PAD_DRAM_ADDR: int,
                                H_in: int, W_in: int, C: int,
                                gelu_enable: bool = False,
                                gpr_M_reg: int | None = None,
                                h_range: tuple | None = None) -> None:
    """Depthwise Conv2d(kernel=3, stride=2, pad=1, groups=C). HWC layout.
    C must be a multiple of 64. Block-diagonal matmul + strided scatter, same as
    conv2d_3x3_dw_dram but with stride=2 in the spatial gather loop.
    gpr_M_reg: if set, collapses the matmul M-unroll via PBI hw for-loop.
    """
    # --- PBI delegation (legacy body below retained but unreachable) ---
    if getattr(ue, "_enc_pbi_dw", True):
        return conv2d_3x3_dw_pbi(ue, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, IM2COL_DRAM_ADDR,
                                 WEIGHT_DRAM_ADDR, BIAS_DRAM_ADDR, H_in, W_in, C,
                                 stride=2, gelu_enable=gelu_enable, h_range=h_range)
    assert h_range is None, "h_range needs the PBI depthwise path (ENC_PBI_DW=1)"
    BLK = 64
    K   = 9 * BLK
    H_out = (H_in - 1) // 2 + 1
    W_out = (W_in - 1) // 2 + 1
    W_CHUNK = max(1, URAM_NEAR_FULL_ELEMENTS // (K + BLK))
    n_blocks = C // BLK
    for blk in range(n_blocks):
        c_off  = blk * BLK
        W_ADDR = WEIGHT_DRAM_ADDR + blk * BLK * K * _BPE
        B_ADDR = BIAS_DRAM_ADDR   + c_off * _BPE
        TEMP_OUT = IM2COL_DRAM_ADDR + W_CHUNK * K * _BPE
        for h_out in range(H_out):
            h_in = h_out * 2
            for w_start in range(0, W_out, W_CHUNK):
                w_end   = min(w_start + W_CHUNK, W_out)
                w_count = w_end - w_start
                sram_off = 0
                for w_out in range(w_start, w_end):
                    w_in = w_out * 2
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            nh, nw = h_in + dy, w_in + dx
                            patch_sram = sram_off + ((dy + 1) * 3 + (dx + 1)) * BLK * _BPE
                            if 0 <= nh < H_in and 0 <= nw < W_in:
                                ue.accelerator_memory_to_sram(
                                    INPUT_DRAM_ADDR + (nh * W_in + nw) * C * _BPE + c_off * _BPE,
                                    patch_sram, BLK)
                            else:
                                ue.accelerator_memory_to_sram(ZERO_PAD_DRAM_ADDR, patch_sram, BLK)
                    sram_off += K * _BPE
                ue.sram_to_accelerator_memory(0x00000, IM2COL_DRAM_ADDR, w_count * K)
                if gpr_M_reg is not None:
                    ue._isa_reg_counter = gpr_M_reg + 1
                    ue.reset_inst_ptr_counter()
                    ue.generate_instruction_add_set(dst_reg_idx=gpr_M_reg, immediate_value=w_count)
                ue.matmat_mul_core(
                    M=w_count, K=K, N=BLK,
                    A_DRAM_ADDR=IM2COL_DRAM_ADDR,
                    B_DRAM_ADDR=W_ADDR,
                    OUTPUT_DRAM_ADDR=TEMP_OUT,
                    C_DRAM_ADDR=B_ADDR, bias_mode="broadcast_N",
                    gelu_enable=gelu_enable,
                    gpr_M_reg=gpr_M_reg)
                ue.accelerator_memory_to_sram(TEMP_OUT, 0x00000, w_count * BLK)
                ue.sram_to_accelerator_memory(
                    0x00000,
                    OUTPUT_DRAM_ADDR + (h_out * W_out + w_start) * C * _BPE + c_off * _BPE,
                    w_count * BLK,
                    stride_bytes_per_chunk=BLK * _BPE,
                    stride_jump_bytes=C * _BPE)


def window_partition_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                          H: int, W: int, C: int, ws: int,
                          win_range: tuple | None = None) -> tuple:
    """(H*W, C) HWC → (nH*nW, WIN_PAD, C). Returns (nH, nW, WIN_PAD)."""
    # --- PBI delegation (legacy body below retained but unreachable) ---
    if getattr(ue, "_enc_pbi_win", True):
        return window_partition_pbi(ue, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, H, W, C, ws,
                                    win_range=win_range)
    assert win_range is None, "win_range needs the PBI window path (ENC_PBI_WIN=1)"
    pad_h  = (ws - H % ws) % ws
    pad_w  = (ws - W % ws) % ws
    pH, pW = H + pad_h, W + pad_w
    nH, nW = pH // ws, pW // ws
    WIN_REAL = ws * ws
    WIN_PAD  = ((WIN_REAL + 63) // 64) * 64
    total_out = nH * nW * WIN_PAD * C
    chunk = min(URAM_NEAR_FULL_ELEMENTS, total_out)
    z_addr = ue.get_params_dram_addr()
    ue.allocate_params_dram(chunk * _BPE)
    ue.dma_write(DMA_DEVICE_H2C, z_addr, torch.zeros(chunk, dtype=torch.bfloat16), chunk * _BPE)
    ue.accelerator_memory_to_sram(z_addr, 0x00000, chunk)
    offset = 0
    while offset < total_out:
        take = min(chunk, total_out - offset)
        ue.sram_to_accelerator_memory(0x00000, OUTPUT_DRAM_ADDR + offset * _BPE, take)
        offset += take
    for wh in range(nH):
        for ww in range(nW):
            win_idx = wh * nW + ww
            for dy in range(ws):
                src_h = wh * ws + dy
                if src_h >= H:
                    continue
                src_w    = ww * ws
                actual_w = min(ws, W - src_w)
                if actual_w <= 0:
                    continue
                n_elem   = actual_w * C
                src_dram = INPUT_DRAM_ADDR + (src_h * W + src_w) * C * _BPE
                dst_dram = OUTPUT_DRAM_ADDR + (win_idx * WIN_PAD + dy * ws) * C * _BPE
                ue.accelerator_memory_to_sram(src_dram, 0x00000, n_elem)
                ue.sram_to_accelerator_memory(0x00000, dst_dram, n_elem)
    return nH, nW, WIN_PAD


def window_reverse_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                        H: int, W: int, C: int, ws: int, nH: int, nW: int, WIN_PAD: int,
                        win_range: tuple | None = None) -> None:
    """(nH*nW, WIN_PAD, C) → (H*W, C). Clips boundary windows."""
    # --- PBI delegation (legacy body below retained but unreachable) ---
    if getattr(ue, "_enc_pbi_win", True):
        return window_reverse_pbi(ue, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, H, W, C, ws, nH, nW, WIN_PAD,
                                  win_range=win_range)
    assert win_range is None, "win_range needs the PBI window path (ENC_PBI_WIN=1)"
    for wh in range(nH):
        for ww in range(nW):
            win_idx = wh * nW + ww
            for dy in range(ws):
                src_h    = wh * ws + dy
                if src_h >= H:
                    continue
                src_w    = ww * ws
                actual_w = min(ws, W - src_w)
                if actual_w <= 0:
                    continue
                n_elem   = actual_w * C
                src_dram = INPUT_DRAM_ADDR + (win_idx * WIN_PAD + dy * ws) * C * _BPE
                dst_dram = OUTPUT_DRAM_ADDR + (src_h * W + src_w) * C * _BPE
                ue.accelerator_memory_to_sram(src_dram, 0x00000, n_elem)
                ue.sram_to_accelerator_memory(0x00000, dst_dram, n_elem)


def _bn_fold(w_conv, bn_w, bn_b, bn_mean, bn_var, eps=1e-5):
    """Fold BatchNorm into conv weight and bias at load time.

    Returns (w_fused, b_fused) where:
      w_fused[c] = w_conv[c] * (bn_w[c] / sqrt(bn_var[c] + eps))
      b_fused[c] = bn_b[c]   - bn_mean[c] * bn_w[c] / sqrt(bn_var[c] + eps)
    """
    scale = bn_w / (bn_var + eps).sqrt()                        # (C_out,)
    w_fused = w_conv * scale[:, None, None, None]               # broadcast over kH,kW,C_in
    b_fused = bn_b - bn_mean * scale
    return w_fused.to(torch.bfloat16), b_fused.to(torch.bfloat16)
def main():
    parser = argparse.ArgumentParser(description="MobileSAM mask decoder accelerator test")
    parser.add_argument("--dev",   default="xdma0", help="DMA device name (default: xdma0)")
    parser.add_argument("--device", type=str, default="kintex7", help='FPGA board profile (kintex7, rk, puzhi, bittware, bittware_256, alveo, efinix).')
    parser.add_argument("--point", nargs=2, type=int, metavar=("X", "Y"),
                        default=[512, 512],
                        help="Single-point inference: encode image, run decoder for this point, save best mask")
    parser.add_argument("--debug-encode", action="store_true",
                        help="Step through encoder stage-by-stage, asserting no NaNs at each checkpoint")
    parser.add_argument("--debug-decode", action="store_true",
                        help="Step through decoder stage-by-stage, asserting no NaNs at each checkpoint")
    parser.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                        help="Skip compile; load params.bin + programs.bin from mobilesam_bin/ "
                             "(error if missing or stale). Default: rebuild params and recompile.")
    parser.add_argument("--engines", default="1", metavar="N|max",
                        help="engines the image encoder is sharded across (default 1 = the "
                             "single-engine program; 'max' = every core HW_INFO reports). "
                             "The mask decoder always runs on engine 0.")
    args = parser.parse_args()

    set_dma_device("efinix" if args.device == "efinix" else args.dev)
    global DMA_DEVICE_H2C, DMA_DEVICE_C2H
    DMA_DEVICE_H2C = user_dma_core.DMA_DEVICE_H2C
    DMA_DEVICE_C2H = user_dma_core.DMA_DEVICE_C2H
    user_dma_core.configure_clock_from_hardware()
    _original_print(f"FPGA profile: device={args.device}")
    _original_print(user_dma_core.hardware_info_summary())

    # HW_INFO is the authority on how many cores the bitstream has: a worker that does not
    # exist never raises its flag and the primary spins forever at the first barrier.
    _cores = user_dma_core.ANDROMEDA_CORE_COUNT
    if str(args.engines).lower() == "max":
        assert _cores is not None, "--engines max: HW_INFO reports no core count"
        engines = int(_cores)
    else:
        engines = int(args.engines)
    assert engines >= 1, f"--engines {engines}: need at least 1"
    assert _cores is None or engines <= int(_cores), \
        f"--engines {engines} but the bitstream reports {_cores} core(s)"
    if engines > 1 and args.run_from_bin:
        _original_print(f"ERROR: --run-from-bin supports --engines 1 only: the dumped image "
                        f"(params.bin + programs.bin) holds the single-engine encoder and no "
                        f"worker programs. Drop --run-from-bin to compile for {engines} engines.")
        sys.exit(1)
    if engines > 1:
        from multi_engine_decode import reset_engine_queues
        reset_engine_queues(engines)
    _original_print(f"  Encoder engines: {engines}")

    if not os.path.exists(WEIGHTS):
        import urllib.request
        _original_print(f"Weights not found, downloading to {WEIGHTS} …")
        os.makedirs(BIN_DIR, exist_ok=True)
        urllib.request.urlretrieve(
            "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt",
            WEIGHTS,
        )
        _original_print("  Download complete.")

    _original_print("MobileSAM — HW test")
    _original_print(f"  Device: {user_dma_core.DMA_DEVICE_H2C}  clock={user_dma_core.CLOCK_CYCLE_TIME_NS:.4f} ns")

    # ---- Inputs ----
    from PIL import Image as _PIL_Image
    import numpy as _np
    _img = _PIL_Image.open(os.path.join(SCRIPT_DIR, "../../test_samples/vette.jpg")).convert("RGB")
    _img_orig_wh = _img.size
    _img = _img.resize((ENC_IN_W, ENC_IN_H), _PIL_Image.BILINEAR)
    _img_arr = torch.from_numpy(_np.array(_img)).float().permute(2, 0, 1) / 255.0
    image_t  = _img_arr.unsqueeze(0).bfloat16()

    # Load checkpoint weights directly (no mobile_sam package needed)
    _ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    _gauss = _ckpt["prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"]
    dense_t = _ckpt["prompt_encoder.no_mask_embed.weight"].reshape(1, DEC_DIM).expand(GA, -1).bfloat16().contiguous()
    # Positional encoding (PositionEmbeddingRandom.forward equivalent)
    _tmp = torch.ones(IMG_H, IMG_W)
    _gy = (_tmp.cumsum(dim=0) - 0.5) / IMG_H
    _gx = (_tmp.cumsum(dim=1) - 0.5) / IMG_W
    _coords = 2 * torch.stack([_gx, _gy], dim=-1) - 1
    _pe_raw = 2 * math.pi * (_coords @ _gauss)
    _pe = torch.cat([torch.sin(_pe_raw), torch.cos(_pe_raw)], dim=-1)
    image_pe_t = _pe.permute(2, 0, 1)[None][0].permute(1, 2, 0).reshape(GA, DEC_DIM).bfloat16()

    # ---- Compile or load from bins ----
    def _artifacts_current() -> bool:
        required = ("params.bin", "params.json", "programs.bin", "programs.json")
        if not all(os.path.exists(os.path.join(BIN_DIR, name)) for name in required):
            return False
        try:
            with open(os.path.join(BIN_DIR, "params.json")) as f:
                params_meta = json.load(f)
            with open(os.path.join(BIN_DIR, "programs.json")) as f:
                programs_meta = json.load(f)
        except (OSError, ValueError):
            return False
        return (params_meta.get("artifact_version") == MOBILESAM_ARTIFACT_VERSION
                and programs_meta.get("artifact_version") == MOBILESAM_ARTIFACT_VERSION
                and programs_meta.get("engines", 1) == 1)

    bins_exist = args.run_from_bin
    if bins_exist and not _artifacts_current():
        _original_print(f"ERROR: --run-from-bin: {BIN_DIR} params/programs missing or stale "
                        f"(artifact_version != {MOBILESAM_ARTIFACT_VERSION}); run without --run-from-bin first")
        sys.exit(1)
    if bins_exist:
        _original_print("\nLoading from pre-compiled bins …")
        from mobilesam_run_from_bin import MobileSAM_UE_Run
        ue = MobileSAM_UE_Run()
        ue.load_params()
        with open(os.path.join(BIN_DIR, "params.json")) as f:
            _pm = json.load(f)
        _tb = ue._tensor_dram_base
        # Set all tensor attrs the rest of the flow expects
        # (some names omit the _DRAM suffix, handle those explicitly)
        for name, ofs in _pm["tensors"].items():
            attr = "MASK_OUT" if name == "mask_out" else \
                   "IOU_OUT" if name == "iou_out" else \
                   name.upper() + "_DRAM"
            setattr(ue, attr, _tb + ofs)
        ue.pe_in_dram = ue.PE_IN_DRAM
        progs = ue.load_programs()
        enc_prog = progs["encoder"]
        dec_prog = progs["decoder"]
        try:   # counted FLOPs of the cached programs ({} for bins dumped before the count existed)
            with open(os.path.join(BIN_DIR, "programs.json")) as f:
                ue.program_flops = dict(json.load(f).get("flops") or {})
        except (OSError, ValueError):
            ue.program_flops = {}
        # Stitch on the decoder interface methods the rest of the flow expects
        import types
        def _preload(self, image_emb_t, image_pe_t, dense_t):
            src_t = (image_emb_t + dense_t).to(torch.bfloat16).contiguous()
            self.dma_to_accelerator_memory(self.SRC_DRAM, src_t.flatten())
            self.dma_to_accelerator_memory(self.KEY_PE_DRAM, image_pe_t.flatten())
        def _run_dec(self, prog_addr, tokens_t, timeout=120.0):
            toks = tokens_t.to(torch.bfloat16).contiguous()
            self.dma_to_accelerator_memory(self.TOKENS_DRAM, toks.flatten())
            self.dma_to_accelerator_memory(self.TOKENS_PE_DRAM, toks.flatten())
            _t0 = time.perf_counter()
            _stop_timer = False
            def _roll_timer():
                while not _stop_timer:
                    _original_print(f"\r  Executing decoder: {time.perf_counter() - _t0:.1f}s", end="", flush=True)
                    time.sleep(0.5)
            import threading as _th
            _timer = _th.Thread(target=_roll_timer, daemon=True)
            _timer.start()
            self.start_execute_from_dram(prog_addr)
            self.wait_queue(timeout)
            self.last_decoder_hw_us = self.report_latency_in_us()  # device latency counter of this run
            self.decoder_hw_us_log = getattr(self, "decoder_hw_us_log", []) + [self.last_decoder_hw_us]
            _stop_timer = True
            _timer.join()
            _original_print(f"\r  Executing decoder: {time.perf_counter() - _t0:.1f}s")
            masks = self.dma_from_accelerator_memory(self.MASK_OUT, (4, 256*256)).float().reshape(4,256,256)
            iou = self.dma_from_accelerator_memory(self.IOU_OUT, (64,)).float()[:4]
            return masks, iou
        ue.preload_decoder_image = types.MethodType(_preload, ue)
        ue.run_decoder_tokens = types.MethodType(_run_dec, ue)
        _original_print("  Loaded from bins.")
    else:
        # IMPORTANT: create both UE objects first (params+tensors alloc), THEN compile.
        # Both share the same physical DRAM. If we compiled enc before creating ue,
        # ue's __init__ param allocs would overwrite enc's compiled programs.
        _original_print("\nCompiling … (this will take a moment...)")
        import threading as _th
        _t0 = time.perf_counter()
        _stop_timer = False
        def _roll_timer():
            while not _stop_timer:
                _original_print(f"\r  Elapsed: {time.perf_counter() - _t0:.1f}s", end="", flush=True)
                time.sleep(0.2)
        _timer = _th.Thread(target=_roll_timer, daemon=True)
        _timer.start()
        ue = MobileSAM_UE(WEIGHTS, engines=engines)
        ue._dec_pbi_reshape = os.environ.get("DEC_PBI_RESHAPE", "1") == "1"
        ue._dec_pbi_convt = os.environ.get("DEC_PBI_CONVT", "1") == "1"
        # conv/dw PBI proven correct on hardware (user_hw_test: 54-55 dB at model
        # scale, model _pbi_zero_dram zeroing, back-to-back in one program). Default
        # ON; set ENC_PBI_CONV/DW=0 to fall back to legacy for A/B bisecting.
        ue._enc_pbi_conv = os.environ.get("ENC_PBI_CONV", "1") == "1"
        ue._enc_pbi_dw = os.environ.get("ENC_PBI_DW", "1") == "1"
        ue._enc_pbi_win = os.environ.get("ENC_PBI_WIN", "1") == "1"
        ue._dw_mreg = os.environ.get("DW_MREG", "1") == "1"
        ue._conv_mreg = os.environ.get("CONV_MREG", "1") == "1"
        _original_print(f"  [bisect] reshape={ue._dec_pbi_reshape} convt={ue._dec_pbi_convt} "
                        f"conv={ue._enc_pbi_conv} dw={ue._enc_pbi_dw} win={ue._enc_pbi_win}")
        _flop_meter = _install_flop_meter(ue)
        if ue.sched is not None:
            # Workers emit their shards of the encoder: count their FLOPs into the same meter
            # so "encoder" stays the whole model's work, not engine 0's share.
            for _wk in ue.sched.workers:
                _install_flop_meter(_wk, _flop_meter)
        _f0 = _flop_meter["flops"]
        enc_prog = ue.compile_encoder()
        _f1 = _flop_meter["flops"]
        _original_print(f"\r  Encoder: 1 program x {ue.NE} engine(s)  ({time.perf_counter() - _t0:.1f}s)")
        dec_prog = ue.compile_decoder()
        ue._check_program_bounds()
        ue.program_flops = {"encoder": int(_f1 - _f0), "decoder": int(_flop_meter["flops"] - _f1)}
        _stop_timer = True
        _timer.join()
        _original_print(f"  Decoder: done  ({time.perf_counter() - _t0:.1f}s total)")

        # ---- Save bins ----
        if ue.NE > 1:
            # The dump-DRAM image is single-engine only (no worker programs or worker
            # windows in it); leave any existing --engines 1 image untouched.
            _original_print(f"\nNot saving bins: --engines {ue.NE} (the run-from-bin image "
                            f"is single-engine only)")
        else:
            _original_print("\nSaving bins …")
            ue.dump_params_to_file(BIN_DIR)
            ue.dump_programs_to_file(enc_prog, dec_prog, BIN_DIR)
            _original_print("  Done saving bins.")

    def _test_result(decoded_text: str, output: str, extra: dict = None) -> str:
        """TEST_RESULT line. hw_s is the device latency counter read after each program run, gflop the
        theoretical FLOPs counted while the program was compiled (kept in programs.json for runs from
        bins); the decoder stage covers every decoder run of this invocation."""
        flops = getattr(ue, "program_flops", {}) or {}
        enc_us = getattr(ue, "last_encoder_hw_us", None)
        dec_log = getattr(ue, "decoder_hw_us_log", [])
        enc_f, dec_f = flops.get("encoder"), flops.get("decoder")
        result = {"decoded_text": decoded_text}
        result.update(_shared_report(
            {"image": "test_samples/vette.jpg",
             "size": f"{_img_orig_wh[0]}x{_img_orig_wh[1]}, resized to {ENC_IN_W}x{ENC_IN_H}"},
            getattr(ue, "NE", 1),
            [("image_encoder", enc_us / 1e6 if enc_us is not None else None,
              enc_f / 1e9 if enc_f is not None else None),
             (f"mask_decoder_x{len(dec_log)}", sum(dec_log) / 1e6 if dec_log else None,
              dec_f * len(dec_log) / 1e9 if (dec_f is not None and dec_log) else None)]))
        result["output"] = output
        result["decoder_runs"] = len(dec_log)
        result["from_bin"] = bool(bins_exist)
        result["dram_weight_regions"] = [[getattr(ue, "_params_dram_base", 0), getattr(ue, "_next_params_dram_addr", 0)]]
        result.update(extra or {})
        return "TEST_RESULT:" + json.dumps(result)

    if args.debug_encode:
        if bins_exist:
            _original_print("--debug-encode requires a fresh compile (drop --run-from-bin and re-run)")
        elif ue.NE > 1:
            # debug_encode steps single-engine programs and cannot see a sharding bug: run the
            # sharded encoder once and gate every end-of-stage buffer against the CPU golden.
            ue.execute_encoder(enc_prog, image_t)
        else:
            ue.software_reset()
            ue.debug_encode(image_t)
        return

    if args.debug_decode:
        if bins_exist:
            _original_print("--debug-decode requires a fresh compile (drop --run-from-bin and re-run)")
            return
        px, py = args.point
        _pw = _get_prompt_weights()
        coord = torch.tensor([[float(px), float(py)]])
        sparse_tok = _amg_encode_point(coord, _pw)
        tokens_t = _assemble_tokens(WEIGHTS, sparse_tok)
        ue.execute_encoder(enc_prog, image_t)  # software_reset + clean encoder
        image_emb_t = ue.dma_from_accelerator_memory(ue.NECK_OUT_DRAM, (GA, DEC_DIM)).bfloat16()
        assert torch.isnan(image_emb_t).sum().item() == 0, "encoder output NaN — fix encoder first"
        ue.software_reset()
        ue.preload_decoder_image(image_emb_t, image_pe_t, dense_t)
        ue.debug_decode(tokens_t)
        return

    if args.point:
        px, py = args.point
        _original_print(f"\nSingle-point inference at ({px}, {py}) …")
        from PIL import Image as _PIL
        import numpy as _np
        _pw = _get_prompt_weights()
        coord = torch.tensor([[float(px), float(py)]])
        sparse_tok = _amg_encode_point(coord, _pw)  # (2, 256)
        tokens_t = _assemble_tokens(WEIGHTS, sparse_tok)

        t_enc = time.perf_counter()
        ue.execute_encoder(enc_prog, image_t)
        _original_print(f"  HW encoder done in {time.perf_counter() - t_enc:.2f}s")
        image_emb_t = ue.dma_from_accelerator_memory(ue.NECK_OUT_DRAM, (GA, DEC_DIM)).bfloat16()
        _n_nan = torch.isnan(image_emb_t).sum().item()
        _n_inf = torch.isinf(image_emb_t).sum().item()
        assert _n_nan == 0 and _n_inf == 0, f"Encoder output (NECK_OUT) has {_n_nan} NaNs and {_n_inf} Infs — NaN is in encoder"
        ue.preload_decoder_image(image_emb_t, image_pe_t, dense_t)
        t_dec = time.perf_counter()
        masks_hw, iou_hw = ue.run_decoder_tokens(dec_prog, tokens_t)
        _original_print(f"  HW decoder done in {time.perf_counter() - t_dec:.3f}s")
        best = iou_hw.argmax().item()
        _original_print(f"  HW  IOU: {[round(x,4) for x in iou_hw.tolist()]}  best={best}")

        def _save_point_overlay(mask_256, path, color):
            mask_1024 = _np.array(_PIL.fromarray(mask_256).resize((1024, 1024), _PIL.NEAREST))
            img = image_t[0].float().permute(1, 2, 0).numpy()
            img = ((img - img.min()) / (img.max() - img.min() + 1e-6) * 255).astype(_np.uint8)
            overlay = img.copy().astype(_np.float32)
            overlay[mask_1024] = overlay[mask_1024] * 0.4 + _np.array(color, dtype=_np.float32) * 0.6
            overlay = overlay.astype(_np.uint8)
            for dy in range(-6, 7):
                for dx in range(-6, 7):
                    if abs(dy) + abs(dx) <= 6:
                        ry, rx = _np.clip(py + dy, 0, 1023), _np.clip(px + dx, 0, 1023)
                        overlay[ry, rx] = [255, 50, 50]
            _PIL.fromarray(overlay).save(path)
            _original_print(f"  Saved {path}")

        _save_point_overlay((masks_hw[best] > _MASK_THRESHOLD).cpu().numpy(), "mask_point.png", [0, 255, 100])
        _mask_px = int((masks_hw[best] > _MASK_THRESHOLD).sum().item())
        _original_print(_test_result(
            f"mask_iou={iou_hw[best]:.4f}",
            f"point ({px}, {py}): best mask #{best} of 4, predicted IoU {iou_hw[best]:.4f}, "
            f"{_mask_px} of {256 * 256} mask pixels set; saved mask_point.png",
            {"point": [px, py], "mask_iou": round(float(iou_hw[best]), 4),
             "iou_all": [round(float(x), 4) for x in iou_hw.tolist()], "mask_pixels": _mask_px}))
        return

    # ---- Execute (HW encoder + AMG decoder) ----
    _original_print("\nExecuting …")
    t0 = time.perf_counter()
    ue.execute_encoder(enc_prog, image_t)
    _original_print(f"  HW encoder done in {time.perf_counter() - t0:.2f}s")
    if hasattr(ue, 'S3B1_OUT_DRAM'):
        s3b1_t = ue.dma_from_accelerator_memory(ue.S3B1_OUT_DRAM,
                     (ENC_S3_H * ENC_S3_W, ENC_S3_C)).bfloat16().float()
        _original_print(f"  S3B1_OUT:    mean={s3b1_t.mean():.4f} std={s3b1_t.std():.4f} "
                        f"min={s3b1_t.min():.4f} max={s3b1_t.max():.4f}")
    image_emb_t = ue.dma_from_accelerator_memory(ue.NECK_OUT_DRAM, (GA, DEC_DIM)).bfloat16()
    _original_print(f"  NECK_OUT:    mean={image_emb_t.float().mean():.4f} std={image_emb_t.float().std():.4f} "
                    f"min={image_emb_t.float().min():.4f} max={image_emb_t.float().max():.4f}")
    n_nan = torch.isnan(image_emb_t).sum().item()
    n_inf = torch.isinf(image_emb_t).sum().item()
    assert n_nan == 0 and n_inf == 0, f"Encoder output (NECK_OUT) has {n_nan} NaNs and {n_inf} Infs — NaN is in encoder"
    _original_print("Running HW AMG …")
    t0 = time.perf_counter()
    hw_masks = _amg_run_hw(ue, dec_prog, image_emb_t, image_pe_t, dense_t, _get_prompt_weights(), points_per_side=4)
    _original_print(f"  {len(hw_masks)} masks in {time.perf_counter() - t0:.2f}s")

    # ---- Overlays ----
    _original_print("\nSaving overlays …")
    _save_amg_overlay(image_t, hw_masks,  "mask_hw.png")
    _original_print(_test_result(f"{len(hw_masks)} masks",
                                 f"automatic mask generation (4x4 point grid): {len(hw_masks)} masks kept; "
                                 f"saved mask_hw.png", {"n_masks": len(hw_masks)}))


# ---------------------------------------------------------------------------
# AMG helpers
# ---------------------------------------------------------------------------

_AMG_POINTS_PER_SIDE = 16
_MASK_THRESHOLD      = 0.0
_PRED_IOU_THRESH     = 0.88
_STABILITY_THRESH    = 0.95
_STABILITY_OFFSET    = 1.0
_BOX_NMS_THRESH      = 0.7


def _amg_grid_points(points_per_side: int, img_size: int = 1024):
    step = 1.0 / points_per_side
    return torch.tensor([
        [int((x + 0.5) * step * img_size), int((y + 0.5) * step * img_size)]
        for y in range(points_per_side) for x in range(points_per_side)
    ], dtype=torch.float32)   # (N, 2)


def _amg_encode_point(coord_xy: torch.Tensor, pw: dict) -> torch.Tensor:
    """Build (2, 256) bf16 tokens for one foreground point. Uses prompt weights dict."""
    pts = coord_xy.reshape(1, 1, 2).float() + 0.5
    lbs = torch.ones(1, 1, dtype=torch.long)
    # Pad with a not-a-point (SAM always appends this when no boxes)
    pad_pt = torch.zeros(1, 1, 2)
    pad_lb = -torch.ones(1, 1, dtype=torch.long)
    pts = torch.cat([pts, pad_pt], dim=1)
    lbs = torch.cat([lbs, pad_lb], dim=1)
    # Positional encoding via forward_with_coords
    coords = pts.clone()
    coords[:, :, 0] /= 1024.0
    coords[:, :, 1] /= 1024.0
    coords = 2 * coords - 1
    pe = coords @ pw["gauss_matrix"]  # (1, 2, 128)
    pe = 2 * math.pi * pe
    point_embedding = torch.cat([torch.sin(pe), torch.cos(pe)], dim=-1)  # (1, 2, 256)
    # Apply point embeddings (labels: 1=foreground, -1=not-a-point)
    nap = (lbs == -1)[0]  # (2,) — squeeze batch dim for boolean indexing
    fg = (lbs == 1)[0]    # (2,)
    point_embedding[:, nap, :] = 0.0
    point_embedding[:, nap, :] += pw["not_a_point"]
    point_embedding[:, fg, :] += pw["point_1"]
    return point_embedding[0].bfloat16()  # (2, 256)


def _amg_filter_and_nms(all_logits: list, all_iou: list, orig_hw, scaled_hw,
                         pred_iou_thresh=_PRED_IOU_THRESH, stab_thresh=_STABILITY_THRESH,
                         tag=""):
    """Concat, filter by IOU + stability, NMS. Returns list of bool np arrays at orig_hw."""
    import numpy as _np
    from PIL import Image as _PIL

    logits     = torch.cat(all_logits, 0)   # (N*4, 256, 256)
    iou_scores = torch.cat(all_iou,    0)   # (N*4,)

    if tag:
        _original_print(f"  [{tag}] IOU scores: min={iou_scores.min():.3f} max={iou_scores.max():.3f} "
                        f"mean={iou_scores.mean():.3f} >thresh={(iou_scores > pred_iou_thresh).sum().item()}/{len(iou_scores)}")

    keep = iou_scores > pred_iou_thresh
    logits, iou_scores = logits[keep], iou_scores[keep]

    hi   = (logits > (_MASK_THRESHOLD + _STABILITY_OFFSET)).float().sum(-1).sum(-1)
    lo   = (logits > (_MASK_THRESHOLD - _STABILITY_OFFSET)).float().sum(-1).sum(-1)
    stab = hi / (lo + 1e-6)
    keep = stab >= stab_thresh
    logits, iou_scores = logits[keep], iou_scores[keep]

    if tag:
        _original_print(f"  [{tag}] after stability filter: {logits.shape[0]} masks remain")

    if logits.shape[0] == 0:
        return []

    sh, sw = scaled_hw
    oh, ow = orig_hw
    masks_bin  = logits > _MASK_THRESHOLD
    masks_crop = masks_bin[:, :sh, :sw]
    masks_orig = torch.stack([
        torch.from_numpy(_np.array(
            _PIL.fromarray(m.cpu().numpy()).resize((ow, oh), _PIL.NEAREST)
        )) for m in masks_crop
    ])

    # box NMS
    n = masks_orig.shape[0]
    boxes = torch.zeros(n, 4)
    for i, m in enumerate(masks_orig):
        ys, xs = torch.where(m)
        if len(ys):
            boxes[i] = torch.tensor([xs.min(), ys.min(), xs.max(), ys.max()], dtype=torch.float32)
    kept_idx = nms(boxes, iou_scores.cpu(), _BOX_NMS_THRESH)
    return [masks_orig[i].numpy() for i in kept_idx]


def _amg_run_hw(ue: 'MobileSAM_UE', dec_prog: int,
                image_emb_t: torch.Tensor, image_pe_t: torch.Tensor, dense_t: torch.Tensor,
                pw: dict, points_per_side: int = _AMG_POINTS_PER_SIDE):
    """HW AMG: encoder output already in NECK_OUT_DRAM. Runs decoder per grid point."""
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    iou_tok   = sd["mask_decoder.iou_token.weight"].to(torch.bfloat16)
    mask_toks = sd["mask_decoder.mask_tokens.weight"].to(torch.bfloat16)

    ue.preload_decoder_image(image_emb_t, image_pe_t, dense_t)
    grid = _amg_grid_points(points_per_side)
    all_logits, all_iou = [], []
    for coord in grid:
        point_tok = _amg_encode_point(coord, pw)  # (2, 256)
        tokens_t  = torch.zeros(NT_PAD, DEC_DIM, dtype=torch.bfloat16)
        tokens_t[0]   = iou_tok[0]
        tokens_t[1:5] = mask_toks
        tokens_t[5:7] = point_tok
        masks, iou = ue.run_decoder_tokens(dec_prog, tokens_t)
        all_logits.append(masks)   # (4, 256, 256)
        all_iou.append(iou)        # (4,)
    return _amg_filter_and_nms(all_logits, all_iou,
                                orig_hw=(1024, 1024), scaled_hw=(256, 256),
                                pred_iou_thresh=0.7, stab_thresh=0.85, tag="HW")


def _save_amg_overlay(image_t: torch.Tensor, masks: list, path: str) -> None:
    """Overlay all AMG masks on image_t (1,3,H,W bf16), save to path."""
    import numpy as _np
    from PIL import Image as _PIL

    img = image_t[0].float().permute(1, 2, 0).numpy()
    img = ((img - img.min()) / (img.max() - img.min() + 1e-6) * 255).astype(_np.uint8)
    overlay = img.copy().astype(_np.float32)
    rng = _np.random.default_rng(42)
    for m in masks:
        color = rng.integers(60, 255, 3).astype(_np.float32)
        overlay[m] = overlay[m] * 0.4 + color * 0.6
    _PIL.fromarray(overlay.astype(_np.uint8)).save(path)
    _original_print(f"  {path}  ({len(masks)} masks)")


if __name__ == "__main__":
    main()
