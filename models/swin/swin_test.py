#!/usr/bin/env python3
"""
Swin-Large (patch4, window12, 384, in22k) inference on accelerator.

  - Config from swin_config.json; weights from a single bin (see below).
  - Forward pass: patch embedding → 4 encoder stages → layernorm → pool → classifier.
  - Each stage: N windowed self-attention layers + patch merging (except last stage).

Weights:
  - Default: swin_bin/weights_swin_hf.bin (generated from HF model if missing).

Usage:
  python swin_test.py
  python swin_test.py --image path/to/image.jpg
  python swin_test.py --dev xdma0 [--device kintex7] [--cycle 5.15]
  python swin_test.py --run-from-bin   # reuse swin_bin/params.bin + programs.bin
  python swin_test.py --engines 8      # shard over 8 engines (N or max; no swin_bin/ image written)

Every run repacks params from weights_swin_hf.bin and recompiles, then dumps
swin_bin/params.bin + programs.bin (params carry the layout the program embeds, so
they are regenerated together). --run-from-bin loads both instead and fails if
they are missing or stale.

Fixed layout: swin_test.py, swin_config.json, and swin_bin/ live in the same folder.
  user_dma_core.py is two folders up (repo root); that directory is added to sys.path.
"""

import builtins
import json
import math
import os
import sys
import warnings
warnings.filterwarnings("ignore", message=".*torchao.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageClassification
from huggingface_hub import snapshot_download

_original_print = builtins.print
_SILENT_MODE = False

def quiet_print(*args, **kwargs):
    if _SILENT_MODE:
        return
    _original_print(*args, **kwargs)

builtins.print = quiet_print

import nn_lib
from multi_engine_shard import MultiEngineScheduler, PrivateArena, model_multicore_layout
import user_dma_core
import ue_sram
from user_dma_core import (
    DMA_DEVICE_H2C, DMA_DEVICE_C2H, DRAM_INSTRUCTION_ADDR, UE_VECTOR_SIZE, URAM_NEAR_FULL_ELEMENTS, INSTRUCTION_SIZE_BYTES, ue_35bit_addr_shifter,
    set_dma_device, UnifiedEngine,
)

# ---------------------------------------------------------------------------
# HF module-layout compatibility (transformers renamed/reshaped Swin submodules
# between versions: nested SwinAttention.self.query vs flattened q_proj, etc.)
# ---------------------------------------------------------------------------

def _first_attr(obj, names):
    """Return the first attribute of `obj` present among `names`."""
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    raise AttributeError(
        f"{type(obj).__name__} has none of {names}; "
        f"available: {[n for n, _ in obj.named_children()]}"
    )


def _find_module_with(root, attr):
    """Find `root` or the first descendant module owning attribute `attr`."""
    if hasattr(root, attr):
        return root
    for _, m in root.named_modules():
        if hasattr(m, attr):
            return m
    raise AttributeError(
        f"No submodule of {type(root).__name__} defines '{attr}'"
    )


# ---------------------------------------------------------------------------
# Helper ops (built on top of UnifiedEngine primitives)
# ---------------------------------------------------------------------------

def bf16_patching_core(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                       weight_dram_addrs: list[int],
                       C: int = 3, H: int = 384, W: int = 384,
                       patch_h: int = 4, patch_w: int = 4,
                       K: int = 768, N: int = 192,
                       row_range: tuple[int, int] | None = None) -> int:
    """BF16 patching core: extract patches from CHW image and project with bf16 weights.

    ``row_range=(r0, r1)`` emits only patch rows r0..r1-1 (one engine's share); the
    default is every patch row, exactly as before.

    Same gather logic as patching_core but uses bf16 dot product (weight in URAM_B)
    instead of quantized dot product (weight streamed from DRAM).

    The image is divided into (H/patch_h) x (W/patch_w) patches. Patches along W
    are grouped by len(weight_dram_addrs), each with its own (N, K) bf16 weight.
    patches_per_group * patch_w must equal UE_VECTOR_SIZE (64).

    Each group's input is C*patch_h URAM_A rows of 64 elements. Each patch in the
    group occupies patch_w=4 columns within those rows. The weight for patch p
    selects and projects those columns.

    Args:
        ue: UnifiedEngine instance (must be in capture mode)
        INPUT_DRAM_ADDR: CHW image in DRAM (C x H x W, bf16)
        OUTPUT_DRAM_ADDR: output (n_patches_h * n_patches_w, N, bf16)
        weight_dram_addrs: list of patches_per_group DRAM addrs, each (N, K) bf16
        C, H, W: image dimensions
        patch_h, patch_w: patch size
        K: weight inner dim = C * patch_h * UE_VECTOR_SIZE
        N: output dim per patch

    Returns total flops.
    """
    from user_dma_core import (URAM_START_ADDR, URAM_HALFWAY_ADDR, URAM_SECTION)

    bytes_per_element = 2
    patches_per_group = len(weight_dram_addrs)
    n_patches_h = H // patch_h
    n_patches_w = W // patch_w
    n_groups_w = n_patches_w // patches_per_group

    assert patches_per_group * patch_w == UE_VECTOR_SIZE, \
        f"patches_per_group*patch_w={patches_per_group * patch_w} must equal UE_VECTOR_SIZE={UE_VECTOR_SIZE}"
    assert n_patches_w % patches_per_group == 0
    assert K == C * patch_h * UE_VECTOR_SIZE

    input_bytes_per_uram_row = UE_VECTOR_SIZE * bytes_per_element  # 128 bytes
    output_row_uram_addr = URAM_HALFWAY_ADDR
    # Weight rows per URAM_B load: all N on a full bank; on a reduced bank a multiple of
    # 64 rows that fits (the matvec output stays row-aligned).
    if N * K <= ue_sram.bank_elements():
        n_step = N
    else:
        n_step = ue_sram.bank_elements() // K // UE_VECTOR_SIZE * UE_VECTOR_SIZE
        assert n_step > 0, f"patch embed: one 64-row weight slice (K={K}) does not fit URAM_B"
    r0, r1 = (0, n_patches_h) if row_range is None else row_range
    batch_output_dram_addr = (OUTPUT_DRAM_ADDR
                              + r0 * n_groups_w * patches_per_group * N * bytes_per_element)

    total_flops = 0

    for p_i in range(r0, r1):
        for p_j in range(n_groups_w):
            # Gather: load C*patch_h URAM_A rows from image
            patch_offset_bytes = (p_i * patch_h * W + p_j * patches_per_group * patch_w) * bytes_per_element

            for channel in range(C):
                for row_idx in range(patch_h):
                    uram_addr = URAM_START_ADDR + channel * patch_h + row_idx
                    src_dram = (INPUT_DRAM_ADDR
                                + channel * H * W * bytes_per_element
                                + row_idx * W * bytes_per_element
                                + patch_offset_bytes)
                    ue.ue_memcpy_from_dram(src_dram, input_bytes_per_uram_row, 0,
                                           uram_addr, URAM_SECTION.URAM_A.value)

            # Project: for each patch in group, load weight to URAM_B, bf16 matvec
            output_sram_base = output_row_uram_addr * UE_VECTOR_SIZE * bytes_per_element
            for p in range(patches_per_group):
                # Weight (N, K) is resident in URAM_B. When it does not fit the live bank
                # (reduced SRAM depth) it is loaded and projected in N slices of whole rows;
                # on a full bank n_step == N (one load + one matvec, as before).
                for n0 in range(0, N, n_step):
                    n_take = min(n_step, N - n0)
                    # Load weight rows [n0, n0 + n_take) of (N, K) into URAM_B
                    ue.accelerator_memory_to_sram(
                        accelerator_dram_address=weight_dram_addrs[p] + n0 * K * bytes_per_element,
                        sram_address=0x80000,  # URAM_B start
                        element_size=n_take * K,
                    )

                    # BF16 matvec: input vector in URAM_A (C*patch_h rows = K/64 rows),
                    # weight matrix in URAM_B (n_take rows of K elements each).
                    # Output n_take elements of this patch's N.
                    out_sram = output_sram_base + (p * N + n0) * bytes_per_element
                    ue.start_queue_for_bf16_matvec_operation(
                        max_clear_en=0,
                        fmax_context_addr=0,
                        vector_sram_start_addr=0x00000,  # URAM_A start: input
                        matrix_sram_start_addr=0x80000,   # URAM_B start: weight
                        output_sram_wb_addr=out_sram,
                        K=K,
                        N=n_take,
                    )
                total_flops += 2 * N * K

            # Write all patches_per_group * N outputs to DRAM
            ue.sram_to_accelerator_memory(
                sram_address=output_row_uram_addr * UE_VECTOR_SIZE * bytes_per_element,
                accelerator_dram_address=batch_output_dram_addr,
                element_size=patches_per_group * N,
            )
            batch_output_dram_addr += patches_per_group * N * bytes_per_element

    return total_flops


def _window_rows_per_chunk(window_size: int, row_elements: int) -> int:
    """Window rows staged in URAM_A at once: the whole window when it fits the live bank
    (always on a full bank), else as many whole rows as fit."""
    cap = ue_sram.near_full_elements()
    if window_size * row_elements <= cap:
        return window_size
    rows = cap // row_elements
    assert rows > 0, f"one window row ({row_elements} elements) does not fit URAM_A"
    return rows


def window_partition_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                          H: int, W: int, C: int, window_size: int,
                          win_range: tuple[int, int] | None = None) -> None:
    """Rearrange (H, W, C) -> (num_windows, window_size*window_size, C) in DRAM.

    Each window is a contiguous (window_size*window_size, C) block in the output.
    Gathers rows from the spatial layout using strided DMA.

    Data layout assumption: input is row-major (H, W, C) in DRAM.
    ``win_range=(w0, w1)`` emits only windows w0..w1-1 (row-major window index; one
    engine's share); the default is every window, in the same order as before.
    """
    bytes_per_element = 2
    num_windows_h = H // window_size
    num_windows_w = W // window_size
    window_row_bytes = window_size * C * bytes_per_element  # one window-row: window_size pixels * C channels
    input_row_stride = W * C * bytes_per_element            # full spatial row in input
    window_elements = window_size * window_size * C         # total elements per window

    row_elements = window_size * C          # elements in one window row
    rows_per_chunk = _window_rows_per_chunk(window_size, row_elements)
    w0, w1 = (0, num_windows_h * num_windows_w) if win_range is None else win_range
    output_offset = w0 * window_elements * bytes_per_element
    for w_idx in range(w0, w1):
        wh, ww = divmod(w_idx, num_windows_w)
        # Top-left corner of this window in input DRAM
        window_src = INPUT_DRAM_ADDR + (wh * window_size * W + ww * window_size) * C * bytes_per_element

        # Read each window row individually into contiguous SRAM slots, then write the
        # rows out contiguously; a whole window at once unless it does not fit URAM_A.
        for g0 in range(0, window_size, rows_per_chunk):
            g1 = min(g0 + rows_per_chunk, window_size)
            for row in range(g0, g1):
                row_src = window_src + row * input_row_stride
                row_sram = (row - g0) * row_elements * bytes_per_element
                ue.accelerator_memory_to_sram(
                    accelerator_dram_address=row_src,
                    sram_address=row_sram,
                    element_size=row_elements,
                )
            # Contiguous write to output
            ue.sram_to_accelerator_memory(
                sram_address=0x00000,
                accelerator_dram_address=OUTPUT_DRAM_ADDR + output_offset + g0 * row_elements * bytes_per_element,
                element_size=(g1 - g0) * row_elements,
            )
        output_offset += window_elements * bytes_per_element


def window_reverse_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                        H: int, W: int, C: int, window_size: int,
                        win_range: tuple[int, int] | None = None) -> None:
    """Rearrange (num_windows, window_size*window_size, C) -> (H, W, C) in DRAM.

    Inverse of window_partition_dram. Reads each window contiguously from input,
    then strided-writes rows back to their spatial positions. ``win_range`` as in
    window_partition_dram.
    """
    bytes_per_element = 2
    num_windows_h = H // window_size
    num_windows_w = W // window_size
    window_row_bytes = window_size * C * bytes_per_element
    output_row_stride = W * C * bytes_per_element
    window_elements = window_size * window_size * C

    row_elements = window_size * C
    rows_per_chunk = _window_rows_per_chunk(window_size, row_elements)
    w0, w1 = (0, num_windows_h * num_windows_w) if win_range is None else win_range
    input_offset = w0 * window_elements * bytes_per_element
    for w_idx in range(w0, w1):
        wh, ww = divmod(w_idx, num_windows_w)
        # Top-left corner of this window in output DRAM
        window_dst = OUTPUT_DRAM_ADDR + (wh * window_size * W + ww * window_size) * C * bytes_per_element

        # Contiguous read of the window from input (whole window unless it does not fit
        # URAM_A), then write each window row individually to its spatial position
        for g0 in range(0, window_size, rows_per_chunk):
            g1 = min(g0 + rows_per_chunk, window_size)
            ue.accelerator_memory_to_sram(
                accelerator_dram_address=INPUT_DRAM_ADDR + input_offset + g0 * row_elements * bytes_per_element,
                sram_address=0x00000,
                element_size=(g1 - g0) * row_elements,
            )
            for row in range(g0, g1):
                row_sram = (row - g0) * row_elements * bytes_per_element
                row_dst = window_dst + row * output_row_stride
                ue.sram_to_accelerator_memory(
                    sram_address=row_sram,
                    accelerator_dram_address=row_dst,
                    element_size=row_elements,
                )
        input_offset += window_elements * bytes_per_element


def cyclic_shift_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                      H: int, W: int, C: int, shift_h: int, shift_w: int,
                      row_range: tuple[int, int] | None = None) -> None:
    """Cyclic shift (torch.roll) of (H, W, C) tensor in DRAM.

    Shifts by (-shift_h, -shift_w): rows [shift_h:] go first, then rows [:shift_h].
    Within each row, columns [shift_w:] go first, then columns [:shift_w].

    Implemented as two contiguous copies per row (right part, then left part).
    """
    bytes_per_element = 2
    row_bytes = W * C * bytes_per_element
    right_cols = W - shift_w
    left_cols = shift_w
    right_bytes = right_cols * C * bytes_per_element
    left_bytes = left_cols * C * bytes_per_element

    for dst_row in (range(H) if row_range is None else range(*row_range)):   # dst rows
        src_row = (dst_row + shift_h) % H
        src_row_addr = INPUT_DRAM_ADDR + src_row * row_bytes

        dst_row_addr = OUTPUT_DRAM_ADDR + dst_row * row_bytes

        # Copy columns [shift_w:] -> columns [0:right_cols]
        ue.accelerator_memory_to_sram(
            accelerator_dram_address=src_row_addr + shift_w * C * bytes_per_element,
            sram_address=0x00000,
            element_size=right_cols * C,
        )
        ue.sram_to_accelerator_memory(
            sram_address=0x00000,
            accelerator_dram_address=dst_row_addr,
            element_size=right_cols * C,
        )

        # Copy columns [0:shift_w] -> columns [right_cols:]
        ue.accelerator_memory_to_sram(
            accelerator_dram_address=src_row_addr,
            sram_address=0x00000,
            element_size=left_cols * C,
        )
        ue.sram_to_accelerator_memory(
            sram_address=0x00000,
            accelerator_dram_address=dst_row_addr + right_bytes,
            element_size=left_cols * C,
        )
def patch_merging_gather_dram(ue: UnifiedEngine, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                              H: int, W: int, C: int,
                              row_range: tuple[int, int] | None = None) -> None:
    """Gather 2x2 spatial neighbors and concatenate along C.

    Input:  (H, W, C) in DRAM
    Output: (H/2, W/2, 4*C) in DRAM

    For each 2x2 block, the 4 elements are concatenated:
      [x[0::2,0::2], x[1::2,0::2], x[0::2,1::2], x[1::2,1::2]] along last dim.
    """
    bytes_per_element = 2
    H2 = H // 2
    W2 = W // 2
    input_row_bytes = W * C * bytes_per_element
    output_row_bytes = W2 * 4 * C * bytes_per_element

    # Four quadrants: (row_offset, col_offset) within each 2x2 block
    quadrants = [(0, 0), (1, 0), (0, 1), (1, 1)]

    for out_row in (range(H2) if row_range is None else range(*row_range)):   # output rows
        for q_idx, (dr, dc) in enumerate(quadrants):
            src_row = out_row * 2 + dr
            # Gather every other column from this row: columns dc, dc+2, dc+4, ...
            # Each element is C wide. Stride: read C elements, skip 2*C elements.
            src_addr = INPUT_DRAM_ADDR + src_row * input_row_bytes + dc * C * bytes_per_element

            ue.accelerator_memory_to_sram(
                accelerator_dram_address=src_addr,
                sram_address=0x00000,
                element_size=W2 * C,
                stride_bytes_per_chunk=C * bytes_per_element,
                stride_jump_bytes=2 * C * bytes_per_element,
            )

            # Write into output: each output position is 4*C wide, this quadrant fills
            # a C-sized slice at offset q_idx*C within each 4*C output element.
            # Output for this row: (W2, 4*C), we need to scatter C elements every 4*C.
            dst_addr = OUTPUT_DRAM_ADDR + out_row * output_row_bytes + q_idx * C * bytes_per_element

            ue.sram_to_accelerator_memory(
                sram_address=0x00000,
                accelerator_dram_address=dst_addr,
                element_size=W2 * C,
                stride_bytes_per_chunk=C * bytes_per_element,
                stride_jump_bytes=4 * C * bytes_per_element,
            )
def dram_zero_fill(ue: UnifiedEngine, DRAM_ADDR: int, num_elements: int) -> None:
    """Fill a DRAM region with zeros using SRAM as staging buffer."""
    bytes_per_element = 2

    # Write zeros to SRAM once (full URAM_A). The zero source lives in a tensor-DRAM
    # buffer that tensor_init() rewrites on EVERY construction (ZEROS_DRAM). It must
    # not be a compile-time params allocation: dump_params() runs before compile, so
    # such a chunk never lands in params.bin and a run-from-bin pass on poisoned DRAM
    # would "zero-fill" with garbage (CI caught this as swin -> 'circle').
    chunk_elems = min(URAM_NEAR_FULL_ELEMENTS, num_elements)
    zeros_dram = getattr(ue, "ZEROS_DRAM", None)
    if zeros_dram is None:
        zeros = torch.zeros(chunk_elems, dtype=torch.bfloat16)
        zeros_dram = ue.get_params_dram_addr()
        ue.allocate_params_dram(chunk_elems * bytes_per_element)
        ue.dma_write(DMA_DEVICE_H2C, zeros_dram, zeros, chunk_elems * bytes_per_element)
    ue.accelerator_memory_to_sram(
        accelerator_dram_address=zeros_dram,
        sram_address=0x00000,
        element_size=chunk_elems,
    )

    # Write zeros from SRAM to destination DRAM in chunks
    offset = 0
    while offset < num_elements:
        take = min(chunk_elems, num_elements - offset)
        ue.sram_to_accelerator_memory(
            sram_address=0x00000,
            accelerator_dram_address=DRAM_ADDR + offset * bytes_per_element,
            element_size=take,
        )
        offset += take


def _pbi_set_on(ue: UnifiedEngine, gpr: int, val: int) -> None:
    """Prime GPR for a PBI core call (matmul or layer-norm) on ``ue``. Drops the register
    counter to gpr + 1, so prime any register above it again right before its use."""
    ue._isa_reg_counter = gpr + 1
    ue.reset_inst_ptr_counter()
    ue.generate_instruction_add_set(dst_reg_idx=gpr, immediate_value=val)


def pbi_strided_copy(ue: UnifiedEngine, gpr: int,
                     src_base: int, dst_base: int, count: int,
                     copy_bytes: int, src_stride: int, dst_stride: int) -> None:
    """Capture ONE pointer-based-iteration (PBI) loop copying ``count`` blocks.

    Each iteration DMAs ``copy_bytes`` bytes src->dst, then advances the source
    pointer by ``src_stride`` and the destination pointer by ``dst_stride``. The
    captured program holds no static ``count`` — ``gpr`` is primed with the trip
    count and the hardware loop reads it at execute time. This replaces an
    N-iteration Python-unrolled copy with a ~5-instruction captured body.

    HW rules honoured:
      * exactly TWO advancing PBI pointers (limit is 3; 4+ corrupt — see
        qwen-vl rope PBI note). Composes freely with the legacy flash path.
      * ``copy_bytes`` must fit one SRAM staging row.
      * when ``dst_stride > copy_bytes`` (writing into a padded slot) the caller
        MUST pre-zero ``dst`` so the untouched pad bytes stay zero.

    Strides must be uniform across all ``count`` iterations (single PBI_MODE_INC
    delta per pointer); decompose non-uniform copies before calling.
    """
    if copy_bytes <= 0 or copy_bytes % 2 != 0:
        raise ValueError(f"pbi_strided_copy: copy_bytes must be a positive even (bf16) byte count, got {copy_bytes}")
    if copy_bytes > ue_sram.near_full_elements() * 2:
        raise ValueError(
            f"pbi_strided_copy: copy_bytes={copy_bytes} exceeds one staging row "
            f"({ue_sram.near_full_elements() * 2} bytes)")
    if count < 1:
        raise ValueError(f"pbi_strided_copy: count must be >=1, got {count}")

    # Prime the trip count and reset the inst-ptr allocator before alloc_inst_ptr
    # (same ordering/semantics as Swin_UnifiedEngine._pbi_set and the matmul/LN PBI
    # cores). The loop counter register is taken from gpr+1 by loop_start.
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


def multihead_permute(ue: UnifiedEngine,
                      INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                      num_windows: int, wa: int, num_heads: int,
                      head_dim_pad: int, wa_pad: int,
                      gpr_pbi: int,
                      win_range: tuple[int, int] | None = None) -> None:
    """Reshape Q/K/V from the (already head-padded) projection layout to the
    multi-head attention layout.

    Input:  (num_windows * wa, num_heads * head_dim_pad) in INPUT_DRAM_ADDR
            i.e. (num_windows, wa, num_heads, head_dim_pad) row-major. The
            projection matmul's strip write-back put each head's head_dim real
            lanes at the start of its head_dim_pad slot (pad lanes zero), so the
            old scatter step (head_dim -> head_dim_pad) is gone.
    Output: (num_windows * num_heads, wa_pad, head_dim_pad) in OUTPUT_DRAM_ADDR
            i.e. per-head, per-window attention blocks with padding

    Per window: transpose (wa, num_heads, head_dim_pad) -> per-head padded blocks
    (num_heads, wa_pad, head_dim_pad) directly, with NO bf16_permute_core. For a
    fixed output head h, source rows sit at a uniform stride of
    num_heads*head_dim_pad, so the gather collapses to one small PBI loop per
    head. Rows wa..wa_pad-1 stay zero (OUTPUT pre-zeroed by the caller).
    """
    bytes_per_element = 2
    row_width = num_heads * head_dim_pad          # elements per padded input row
    input_window_stride = wa * row_width * bytes_per_element
    output_head_stride = wa_pad * head_dim_pad * bytes_per_element  # per (window, head) block
    head_bytes = head_dim_pad * bytes_per_element

    for w in (range(num_windows) if win_range is None else range(*win_range)):
        input_base = INPUT_DRAM_ADDR + w * input_window_stride
        out_window_base = OUTPUT_DRAM_ADDR + w * num_heads * output_head_stride
        for h in range(num_heads):
            pbi_strided_copy(
                ue, gpr_pbi,
                src_base=input_base + h * head_bytes,
                dst_base=out_window_base + h * output_head_stride,
                count=wa,
                copy_bytes=head_bytes,
                src_stride=row_width * bytes_per_element,
                dst_stride=head_bytes,
            )


# ---------------------------------------------------------------------------
# Config / helpers
# ---------------------------------------------------------------------------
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


def _install_flop_meter(ue, shared: dict | None = None) -> dict:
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
    Pass the primary's meter as ``shared`` when installing on a worker engine: the engines
    emit one at a time, so one shared count sums the work of every engine's stream.
    """
    meter = getattr(ue, "_flop_meter", None)
    if meter is not None:
        return meter
    meter = shared if shared is not None else {"flops": 0, "depth": 0, "loops": [], "runtime_loops": 0}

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


def _parse_offset(val) -> int:
    """Parse offset/size from JSON: int or hex string like '0x24000000'."""
    if isinstance(val, str):
        return int(val, 0)
    return int(val)
# ---------------------------------------------------------------------------
# Weight binary generation
# ---------------------------------------------------------------------------
def _ensure_hf_model(script_dir: str, cfg: dict):
    """Download HF model if not present. Returns (model, model_dir)."""
    paths = cfg["paths"]
    model_dir = os.path.join(script_dir, paths["hf_model_dir"])
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        snapshot_download(repo_id=paths["hf_model_repo"], local_dir=model_dir,
                          ignore_patterns=["*.h5", "*.ot", "*.msgpack"])
    model = AutoModelForImageClassification.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=None)
    model.eval()
    return model, model_dir
def weight_bin_generate(output_path: str | None = None, config_path: str | None = None) -> str:
    """Generate weights_swin_hf.bin from HuggingFace model per swin_config.json layout.
    Returns the path to the written file."""
    cfg = Swin_UnifiedEngine.load_config(config_path=config_path, script_dir=SCRIPT_DIR)
    paths = cfg["paths"]
    out_path = output_path or os.path.join(SCRIPT_DIR, paths["weights_bin"])
    model, model_dir = _ensure_hf_model(SCRIPT_DIR, cfg)

    # TODO: extract and pack weights per config layout
    # - patch embedding: projection weight (192, 48) + bias (192,) + layernorm
    # - per stage, per layer:
    #     - attention: Q/K/V weights+biases, output projection weight+bias
    #     - relative position bias table
    #     - MLP: expand weight+bias (dim, dim*4), contract weight+bias (dim*4, dim)
    #     - layernorm: 2x gamma+beta per layer
    # - patch merging (3x): norm gamma+beta, reduction weight
    # - final layernorm gamma+beta
    # - classifier weight+bias

    raise NotImplementedError("weight_bin_generate")


# ---------------------------------------------------------------------------
# Swin Unified Engine
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DRAM partition over 4 GB address space:
#   2 GB params  /  1 GB activations  /  1 GB programs
# ---------------------------------------------------------------------------
# Softmax guard on the LALU RECIP: 1 / (eps + sum(exp)). A fully masked row gives 0, not NaN.
SOFTMAX_EPS = 1e-10

SWIN_PARAMS_BASE  = 0x00000000   # 0.0 GB — 1 GB for weights, biases, norms, unpad/pool weights
SWIN_TENSOR_BASE  = 0x40000000   # 1.0 GB — 1 GB for intermediate activations, scratch buffers
SWIN_PROGRAM_BASE = 0x80000000   # 2.0 GB — 2 GB for compiled instruction programs


class Swin_UnifiedEngine(UnifiedEngine):
    ARTIFACT_VERSION = 4  # 4: LayerNorm epsilon (LALU param_a); 3: dynamic LayerNorm row-count + persistent zeros/1-N operands
    """Swin-Large on Unified Engine FPGA accelerator."""

    # --- Architecture constants (Swin-Large patch4-window12-384-in22k) ---
    IMAGE_SIZE      = 384
    PATCH_SIZE      = 4
    NUM_CHANNELS    = 3
    EMBED_DIM       = 192
    DEPTHS          = [2, 2, 18, 2]          # layers per stage
    NUM_HEADS       = [6, 12, 24, 48]        # heads per stage
    WINDOW_SIZE     = 12
    MLP_RATIO       = 4.0
    HEAD_DIM        = 32                      # constant across all stages
    NUM_STAGES      = 4
    GRID_SIZE       = IMAGE_SIZE // PATCH_SIZE  # 96

    # Per-stage derived dims
    STAGE_DIMS      = [192, 384, 768, 1536]
    STAGE_SPATIAL   = [96, 48, 24, 12]
    WINDOW_AREA     = 144

    # --engines N > 1: the whole single-engine map (params / tensors / programs, 1 GiB each)
    # moves as one block above the engines' private windows, so every offset inside it is
    # unchanged. Each worker window is [ params | ISA | tensors ]: the worker params hold
    # nothing today (dram_zero_fill reads the shared ZEROS_DRAM), the tensor slice holds the
    # worker's private flash staging / scratch (~1.4 MB), the rest is its ISA slice.
    MODEL_MAP_BYTES = 3 << 30
    WORKER_PARAMS_BYTES = 32 << 20
    WORKER_TENSOR_BYTES = 32 << 20

    def __init__(self, script_dir: str = SCRIPT_DIR, weights_bin: str | None = None,
                 run_from_bin: bool = False, engines: int = 1):
        assert engines >= 1, f"engines must be >= 1, got {engines}"
        assert engines == 1 or not run_from_bin, (
            "--run-from-bin replays the single-engine image only (no worker programs in it)")
        self.NE = engines
        self._shard_active = False     # True only while compile_full_fused emits the N streams
        self.worker_progs = []
        self._flags_cleared = False
        self.arena = None
        self.sched = None
        if engines == 1:
            super().__init__(params_dram_base=SWIN_PARAMS_BASE,
                             tensor_dram_base=SWIN_TENSOR_BASE,
                             program_dram_base=SWIN_PROGRAM_BASE)
        else:
            windows, model_base = model_multicore_layout(engines, model_bytes=self.MODEL_MAP_BYTES)
            shift = model_base - SWIN_PARAMS_BASE
            super().__init__(params_dram_base=SWIN_PARAMS_BASE + shift,
                             tensor_dram_base=SWIN_TENSOR_BASE + shift,
                             program_dram_base=SWIN_PROGRAM_BASE + shift)
            # Scheduler BEFORE any upload: building a worker engine runs the 16 KB DRAM
            # self-test at DRAM_START_ADDR, which may land inside the shifted model map.
            stride = windows[0][1]
            isa_bytes = stride - self.WORKER_PARAMS_BYTES - self.WORKER_TENSOR_BYTES
            self.arena = PrivateArena(engines, windows=windows, isa_bytes=isa_bytes,
                                      tensor_bytes=self.WORKER_TENSOR_BYTES)
            self.sched = MultiEngineScheduler(
                self, num_engines=engines, arena=self.arena,
                allow_unaligned_rows=True, handshake="four_phase",
                region_rendezvous="master_worker", allow_more_than_two_engines=True)
            for _i, _w in enumerate(self.arena.regions):
                assert _w.base + self.arena.stride <= self._params_dram_base, (
                    f"engine {_i} window 0x{_w.base:X} overlaps the model map at "
                    f"0x{self._params_dram_base:X}")
            for _wk in self.sched.workers:
                # Swin's fused stream is large: flush worker programs in bounded DMA writes too.
                _wk.write_captured_instructions_to_dram = (
                    lambda start_addr=DRAM_INSTRUCTION_ADDR, chunk_bytes=None, _ue=_wk:
                    Swin_UnifiedEngine.write_captured_instructions_to_dram(
                        _ue, start_addr, chunk_bytes=chunk_bytes or self.DMA_CHUNK_BYTES))
            _original_print(self.arena.describe())
            _original_print(f"  [layout] model map 0x{self._params_dram_base:X} (params) / "
                            f"0x{self._tensor_dram_base:X} (tensors) / "
                            f"0x{self._program_dram_base:X} (programs) .. "
                            f"0x{self._params_dram_base + self.MODEL_MAP_BYTES:X}")
        self._model_end = self._params_dram_base + self.MODEL_MAP_BYTES
        cfg = self.load_config(script_dir=script_dir)
        self.cfg = cfg
        # HF SwinConfig.layer_norm_eps (microsoft/swin-large-patch4-window12-384-in22k: 1e-5),
        # mirrored in swin_config.json model.layer_norm_eps; used by every Swin nn.LayerNorm.
        self.LN_EPS = float(cfg["model"].get("layer_norm_eps", 1e-5))
        self.script_dir = script_dir
        self.weights_bin = weights_bin or os.path.join(script_dir, cfg["paths"]["weights_bin"])

        # params.bin holds compile-time layout: only reuse it with --run-from-bin,
        # together with programs.bin; otherwise repack from the weights bin.
        self.params_from_bin = self.load_params() if run_from_bin else False
        if run_from_bin and not self.params_from_bin:
            raise SystemExit(f"--run-from-bin: swin_bin/params.bin missing or stale in {script_dir}; "
                             f"run without --run-from-bin first")
        if not self.params_from_bin:
            self.weight_init()
            if engines == 1:
                self.dump_params()     # the program image is single-engine only
        self.tensor_init()
        if self.sched is not None:
            self._register_per_engine()
            for _wk in self.sched.workers:
                # Shared, read-only zero source (rewritten by tensor_init on every
                # construction): without it dram_zero_fill would allocate one per worker.
                _wk.ZEROS_DRAM = self.ZEROS_DRAM

    @staticmethod
    def load_config(config_path: str | None = None, script_dir: str | None = None) -> dict:
        """Load swin_config.json, resolve offsets into _weight_defs."""
        sd = script_dir or SCRIPT_DIR
        cp = config_path or os.path.join(sd, "swin_config.json")
        with open(cp) as f:
            cfg = json.load(f)

        # TODO: build _weight_defs from regions / non_layer_regions
        cfg["_weight_defs"] = {}
        return cfg

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    ALIGN = 64  # UE_VECTOR_SIZE

    @staticmethod
    def pad_dim(x: int) -> int:
        return ((x + 63) // 64) * 64

    DMA_CHUNK_BYTES = 1 * 1024 * 1024  # 1 MB chunks for large DMA writes

    def write_captured_instructions_to_dram(
        self,
        start_addr: int = DRAM_INSTRUCTION_ADDR,
        chunk_bytes: int | None = None,
    ) -> int:
        """Write captured ISA to DRAM, optionally using bounded DMA writes.

        This model-local override keeps Swin compatible with shared-library
        versions whose base method does not yet accept ``chunk_bytes``. Swin's
        fused program is large enough that a single DMA write can fail.
        """
        if not self.capture_buffer:
            print("Warning: No captured instructions to write. Capture buffer is empty.")
            return 0
        if self.capture_count == 0:
            print("Warning: No captured instructions to write. Capture count is 0.")
            return 0

        self.pad_capture_to_64b_boundary()
        total_bytes = self.capture_count * INSTRUCTION_SIZE_BYTES
        instructions_bytes = b"".join(
            inst.get_bytes() for inst in self.capture_buffer)

        print(
            f"Writing {self.capture_count} captured instructions "
            f"({total_bytes} bytes) to DRAM at 0x{start_addr:x}...")
        if chunk_bytes is None or chunk_bytes <= 0:
            bytes_written = self.dma_write(
                DMA_DEVICE_H2C, start_addr, instructions_bytes, total_bytes)
        else:
            bytes_written = 0
            offset = 0
            while offset < total_bytes:
                size = min(chunk_bytes, total_bytes - offset)
                written = self.dma_write(
                    DMA_DEVICE_H2C,
                    start_addr + offset,
                    instructions_bytes[offset:offset + size],
                    size,
                )
                if written != size:
                    bytes_written += written
                    break
                bytes_written += written
                offset += size

        if bytes_written == total_bytes:
            print(
                f"Successfully wrote {bytes_written} bytes "
                f"({self.capture_count} instructions) to DRAM")
        else:
            print(
                f"Warning: Expected to write {total_bytes} bytes, "
                f"but only wrote {bytes_written} bytes")
        return bytes_written

    def _pbi_set(self, gpr: int, val: int) -> None:
        """Prime GPR for a PBI core call (matmul or layer-norm)."""
        _pbi_set_on(self, gpr, val)

    # ------------------------------------------------------------------
    # Multi-engine helpers (--engines N). At N == 1 every one passes straight through.
    # ------------------------------------------------------------------

    def _per_engine_scratch(self) -> list:
        """(name, primary address, bytes) of every buffer the flash path writes as SCRATCH
        (the same addresses for every window): the static subroutine's staging buffers, its
        score/V^T scratch and the ATTN_P buffer. Every other written buffer is indexed by
        token or window, so engines write disjoint slices of it."""
        hd_pad = self.pad_dim(self.HEAD_DIM)
        wa_pad = self.pad_dim(self.WINDOW_AREA)
        out = []
        for s, st in enumerate(self.stage_tensors):
            for key, n in (("attn_scratch", (2 * hd_pad + wa_pad) * wa_pad),
                           ("attn_p", wa_pad * wa_pad),
                           ("flash_stage_q", wa_pad * hd_pad), ("flash_stage_k", wa_pad * hd_pad),
                           ("flash_stage_v", wa_pad * hd_pad), ("flash_stage_o", wa_pad * hd_pad),
                           ("flash_stage_bias", wa_pad * wa_pad)):
                out.append((f"s{s}_{key}", st[key], n * 2))
        return out

    def _register_per_engine(self) -> None:
        """Zero-filled private copies of the flash scratch for every worker (the primary keeps
        the model's buffers): fresh HBM reads as NaN and kernels over-read into slack."""
        for name, addr, nbytes in self._per_engine_scratch():
            self.sched.register_per_engine(
                name, addr, nbytes, init_tensor=torch.zeros(nbytes // 2, dtype=torch.bfloat16))

    def _pe(self, s: int, key: str, e: int) -> int:
        """Engine e's copy of stage s's flash scratch buffer ``key`` (model address at N == 1)."""
        addr = self.stage_tensors[s][key]
        return self.sched.per_engine_addr(f"s{s}_{key}", e) if self._shard_active else addr

    def _ne(self) -> int:
        return self.NE if self._shard_active else 1

    def _part(self, n: int, e: int) -> tuple:
        """Engine e's contiguous share (start, count) of n items, balanced to within one.
        With more engines than items the trailing engines get (.., 0): they emit nothing
        but still take part in the round."""
        base, rem = divmod(n, self._ne())
        return e * base + min(e, rem), base + (1 if e < rem else 0)

    def _rows64(self, M: int, e: int) -> tuple:
        """Engine e's share (t0, n) of M token rows in whole 64-row blocks; only the engine
        holding the last block gets a partial one (M = 144 at stage 3)."""
        b0, nb = self._part((M + 63) // 64, e)
        if nb == 0:
            return 0, 0
        t0 = b0 * 64
        return t0, min(M, (b0 + nb) * 64) - t0

    def _region(self, body) -> None:
        """Replay ``body(ue, e)`` once per engine inside one master/worker round that ends in
        a full fence (every engine finishes the body before anything after it starts). The
        body emits on the engine it is handed, never on self. At N == 1 it runs once on this
        engine with the full range: no extra instruction."""
        if not self._shard_active:
            body(self, 0)
            return
        self.sched.sharded_region(64 * self.NE,
                                  lambda ctx: body(ctx.unsafe_ue, ctx.engine_idx), join=True)

    def _check_program_bounds(self) -> None:
        end = self.get_program_dram_addr()
        assert end <= self._model_end, (
            f"program region end 0x{end:X} runs past the model map end 0x{self._model_end:X}")

    def _check_worker_bounds(self) -> None:
        """Each worker's compile-time params and tensors must stay inside its own window
        slices (finalize() already checks the ISA slice)."""
        for i, wk in enumerate(self.sched.workers, start=1):
            r = self.arena.region(i)
            p_end = wk.get_params_dram_addr()
            t_end = wk.get_tensor_dram_addr()
            assert p_end <= r.weight_limit, (
                f"worker {i} params end 0x{p_end:X} runs into its ISA slice 0x{r.weight_limit:X}")
            assert t_end <= r.tensor_base + self.arena.tensor_bytes, (
                f"worker {i} tensors end 0x{t_end:X} run past its tensor slice "
                f"0x{r.tensor_base:X}+0x{self.arena.tensor_bytes:X}")

    def _alloc_param(self, tensor: torch.Tensor) -> int:
        """Allocate params DRAM, write bf16 tensor. Returns DRAM address."""
        t = tensor.to(torch.bfloat16).contiguous()
        addr = self.get_params_dram_addr()
        nbytes = t.numel() * 2
        self.allocate_params_dram(nbytes)
        self.dma_to_accelerator_memory(addr, t)
        return addr

    def _alloc_tensor(self, num_elements: int) -> int:
        """Allocate tensor DRAM buffer. Returns DRAM address."""
        return self.allocate_tensor_dram(num_elements * 2)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def weight_init(self) -> None:
        """Load HF model weights to DRAM."""
        model, model_dir = _ensure_hf_model(self.script_dir, self.cfg)
        swin = model.swin  # SwinModel inside SwinForImageClassification

        bpe = 2
        pad = self.pad_dim

        # ---- Pre-encoder: patch embedding via bf16_patching_core ----
        patch_proj = swin.embeddings.patch_embeddings.projection
        P = self.PATCH_SIZE       # 4
        C = self.NUM_CHANNELS     # 3
        N = self.EMBED_DIM        # 192
        patches_per_group = UE_VECTOR_SIZE // P  # 16
        K_patch = C * P * UE_VECTOR_SIZE          # 768 (weight inner dim)

        # Original weight: (N, C*P*P) = (192, 48)
        w = patch_proj.weight.data.to(torch.bfloat16)
        if w.dim() == 4:
            w = w.reshape(N, -1)  # (192, 48)

        # Build 16 sparse weight matrices, one per patch position in group.
        # Each is (N, K_patch) = (192, 768) bf16.
        # For patch p, the real data in each URAM row is at columns [p*P : p*P+P].
        # So weight_p[n, row*64 + p*P + pw] = original_w[n, row*P + pw]
        # where row = c*patch_h + ph, row*P + pw indexes into the 48-element patch.
        self.PATCH_EMBED_WEIGHT_ADDRS = []
        for p in range(patches_per_group):
            w_sparse = torch.zeros(N, K_patch, dtype=torch.bfloat16)
            for row in range(C * P):  # 12 URAM rows
                for pw in range(P):   # 4 elements per row per patch
                    # Source: original weight column = row * P + pw (0..47)
                    # Dest: sparse weight column = row * 64 + p * P + pw
                    w_sparse[:, row * UE_VECTOR_SIZE + p * P + pw] = w[:, row * P + pw]
            self.PATCH_EMBED_WEIGHT_ADDRS.append(self._alloc_param(w_sparse))

        # Bias: added after patching via matmul with bias, or separate broadcast
        # For now store it — we'll add it after patching_core output
        b_padded = torch.zeros(N, dtype=torch.bfloat16)
        if patch_proj.bias is not None:
            b_padded[:N] = patch_proj.bias.data.to(torch.bfloat16)
        self.PATCH_EMBED_BIAS = self._alloc_param(b_padded)

        # Patch embedding LayerNorm
        ln = swin.embeddings.norm
        self.PATCH_EMBED_LN_GAMMA = self._alloc_param(ln.weight.data)
        self.PATCH_EMBED_LN_BETA = self._alloc_param(ln.bias.data)

        # ---- Encoder: per-stage, per-layer weights ----
        # self.encoder_weights[stage][layer] = dict of DRAM addresses
        self.encoder_weights = []
        for s in range(self.NUM_STAGES):
            dim = self.STAGE_DIMS[s]
            num_heads = self.NUM_HEADS[s]
            head_dim = self.HEAD_DIM
            ws = self.WINDOW_SIZE
            window_area = ws * ws  # 144
            window_area_pad = pad(window_area)  # 192
            head_dim_pad = pad(head_dim)  # 64
            mlp_dim = int(dim * self.MLP_RATIO)

            stage_weights = []
            hf_stage = swin.encoder.layers[s]
            for l in range(self.DEPTHS[s]):
                block = hf_stage.blocks[l]
                lw = {}

                # Pre-attention LayerNorm
                lw['ln_before_gamma'] = self._alloc_param(block.layernorm_before.weight.data)
                lw['ln_before_beta'] = self._alloc_param(block.layernorm_before.bias.data)

                # Q/K/V weights + biases (dim, dim) — already 64-aligned for all stages.
                # HF layout varies by transformers version: older/classic nests the
                # projections under SwinAttention.self (query/key/value); newer flattens
                # them onto SwinAttention (q_proj/k_proj/v_proj). Support both.
                attn = block.attention
                attn_self = getattr(attn, 'self', attn)
                qkv = [(n, _first_attr(attn_self, cands)) for n, cands in
                       (('q', ('query', 'q_proj')),
                        ('k', ('key', 'k_proj')),
                        ('v', ('value', 'v_proj')))]
                for name, proj in qkv:
                    lw[f'{name}_weight'] = self._alloc_param(proj.weight.data)
                    lw[f'{name}_bias'] = self._alloc_param(proj.bias.data)

                # Relative position bias: precompute (num_heads, window_area, window_area)
                # then pad to (num_heads, window_area_pad, window_area_pad)
                # Tile for all windows: (num_windows * num_heads, wa_pad, wa_pad)
                # Layout matches flash_attention_batched_pbi: batch b = (w * num_heads + h)
                # gets bias at offset b * wa_pad * wa_pad. Since all windows share
                # the same per-head bias, we tile num_windows copies.
                # transformers>=5 nests these under the SwinRelativePositionBias submodule.
                rpb_owner = _find_module_with(attn, 'relative_position_bias_table')
                rel_pos_bias_table = rpb_owner.relative_position_bias_table  # (529, num_heads)
                rel_pos_index = rpb_owner.relative_position_index  # flat (window_area*window_area,)
                rpb = rel_pos_bias_table[rel_pos_index.view(-1)].view(window_area, window_area, num_heads)
                rpb = rpb.permute(2, 0, 1).contiguous().to(torch.bfloat16)  # (num_heads, 144, 144)
                # Pad to (num_heads, 192, 192) with -100 in padding positions
                # so padded key positions get exp(-100) ≈ 0 after softmax
                rpb_padded = torch.full((num_heads, window_area_pad, window_area_pad), -100.0, dtype=torch.bfloat16)
                rpb_padded[:, :window_area, :window_area] = rpb
                # Tile: (num_windows * num_heads, wa_pad, wa_pad)
                nw = (self.STAGE_SPATIAL[s] // self.WINDOW_SIZE) ** 2
                rpb_tiled = rpb_padded.unsqueeze(0).expand(nw, -1, -1, -1).reshape(
                    nw * num_heads, window_area_pad, window_area_pad).contiguous()
                lw['rel_pos_bias'] = self._alloc_param(rpb_tiled)

                # Output projection (attention) — transformers>=5: SwinAttention.o_proj
                out_proj = (attn.o_proj if hasattr(attn, 'o_proj')
                            else attn.output.dense)
                lw['out_proj_weight'] = self._alloc_param(out_proj.weight.data)
                lw['out_proj_bias'] = self._alloc_param(out_proj.bias.data)

                # Pre-MLP LayerNorm
                lw['ln_after_gamma'] = self._alloc_param(block.layernorm_after.weight.data)
                lw['ln_after_beta'] = self._alloc_param(block.layernorm_after.bias.data)

                # MLP expand: (mlp_dim, dim) — transformers>=5: SwinMLP.fc1
                fc1 = (block.mlp.fc1 if hasattr(block, 'mlp')
                       else block.intermediate.dense)
                lw['mlp_expand_weight'] = self._alloc_param(fc1.weight.data)
                lw['mlp_expand_bias'] = self._alloc_param(fc1.bias.data)

                # MLP contract: (dim, mlp_dim) — transformers>=5: SwinMLP.fc2
                fc2 = (block.mlp.fc2 if hasattr(block, 'mlp')
                       else block.output.dense)
                lw['mlp_contract_weight'] = self._alloc_param(fc2.weight.data)
                lw['mlp_contract_bias'] = self._alloc_param(fc2.bias.data)

                stage_weights.append(lw)
            self.encoder_weights.append(stage_weights)

        # ---- Encoder: patch merging weights (stages 0, 1, 2 only — no merge after stage 3) ----
        self.patch_merge_weights = []
        for s in range(self.NUM_STAGES - 1):
            dim = self.STAGE_DIMS[s]
            ds = swin.encoder.layers[s].downsample
            pmw = {}
            pmw['norm_gamma'] = self._alloc_param(ds.norm.weight.data)   # (4*dim,)
            pmw['norm_beta']  = self._alloc_param(ds.norm.bias.data)     # (4*dim,)
            pmw['reduction']  = self._alloc_param(ds.reduction.weight.data)  # (2*dim, 4*dim)
            self.patch_merge_weights.append(pmw)

        # ---- Post-encoder ----
        # Final LayerNorm weights → params DRAM
        self.POST_ENCODER_LN_GAMMA = self._alloc_param(swin.layernorm.weight.data)  # (1536,)
        self.POST_ENCODER_LN_BETA  = self._alloc_param(swin.layernorm.bias.data)    # (1536,)

        # Persistent operands for every LayerNorm width used by the encoder.
        # Dynamic LayerNorm consumes 1/N explicitly; zeros are also supplied
        # explicitly so programs.bin never depends on compile-time allocations
        # made after params.bin was dumped.
        ln_widths = sorted({self.EMBED_DIM, *self.STAGE_DIMS,
                            *(4 * d for d in self.STAGE_DIMS[:-1])})
        self.LN_ZEROS_ADDRS = {
            n: self._alloc_param(torch.zeros(n, dtype=torch.bfloat16))
            for n in ln_widths
        }
        self.LN_INV_N_ADDRS = {
            n: self._alloc_param(torch.full((n,), 1.0 / n, dtype=torch.bfloat16))
            for n in ln_widths
        }

        # Classifier weights → device DRAM
        # matmat_mul_core computes A @ B^T, so B is stored as (N, K) = (num_labels, 1536)
        # which is exactly the HF layout. Pad N to 64-aligned for AXI stride alignment.
        cls_w = model.classifier.weight.data.to(torch.bfloat16)  # (num_labels, 1536)
        cls_b = model.classifier.bias.data.to(torch.bfloat16)    # (num_labels,)
        self.NUM_LABELS = cls_w.shape[0]
        self.NUM_LABELS_PAD = self.pad_dim(self.NUM_LABELS)
        cls_w_pad = torch.zeros(self.NUM_LABELS_PAD, cls_w.shape[1], dtype=torch.bfloat16)
        cls_w_pad[:self.NUM_LABELS, :] = cls_w
        cls_b_pad = torch.zeros(self.NUM_LABELS_PAD, dtype=torch.bfloat16)
        cls_b_pad[:self.NUM_LABELS] = cls_b
        self.CLASSIFIER_WEIGHT_DRAM = self._alloc_param(cls_w_pad.contiguous())  # (num_labels_pad, 1536)
        self.CLASSIFIER_BIAS_DRAM = self._alloc_param(cls_b_pad)                 # (num_labels_pad,)

        del model  # free CPU memory

    def tensor_init(self) -> None:
        """Allocate intermediate DRAM buffers for forward pass."""
        bpe = 2
        pad = self.pad_dim

        # ---- Pre-encoder tensors ----
        M_patches = self.GRID_SIZE * self.GRID_SIZE  # 9216
        N_embed = self.EMBED_DIM  # 192
        C = self.NUM_CHANNELS
        H = W = self.IMAGE_SIZE  # 384

        self.IMAGE_DRAM = self._alloc_tensor(C * H * W)           # CHW input image
        self.PATCH_OUTPUT_DRAM = self._alloc_tensor(M_patches * N_embed)  # patching_core output
        self.EMBED_OUTPUT_DRAM = self._alloc_tensor(M_patches * N_embed)  # after LN

        # ---- Encoder tensors (per-stage scratch, reused across layers) ----
        self.stage_tensors = []
        for s in range(self.NUM_STAGES):
            dim = self.STAGE_DIMS[s]
            spatial = self.STAGE_SPATIAL[s]
            num_heads = self.NUM_HEADS[s]
            num_windows = (spatial // self.WINDOW_SIZE) ** 2
            wa = self.WINDOW_AREA         # 144
            wa_pad = pad(wa)              # 192
            hd_pad = pad(self.HEAD_DIM)   # 64
            mlp_dim = int(dim * self.MLP_RATIO)
            M = spatial * spatial   # total tokens
            total_batches = num_windows * num_heads

            st = {}
            # Layer input/output (spatial layout, reinterpreted as needed)
            st['layer_input'] = self._alloc_tensor(M * dim)
            st['ln_output'] = self._alloc_tensor(M * dim)

            # Windowed layout
            st['windowed'] = self._alloc_tensor(num_windows * wa * dim)
            st['shifted'] = self._alloc_tensor(M * dim)      # forward cyclic shift output (step 2)
            st['win_reverse'] = self._alloc_tensor(M * dim)  # window reverse output (step 10)

            # Q/K/V after projection (windowed flat), HEAD-PADDED: the projection's
            # strip write-back lands each head's HEAD_DIM lanes at the start of its
            # hd_pad slot, so rows are num_heads*hd_pad wide. Pad lanes are zeroed
            # once per stage in compile and never written again.
            st['q_proj'] = self._alloc_tensor(num_windows * wa * num_heads * hd_pad)
            st['k_proj'] = self._alloc_tensor(num_windows * wa * num_heads * hd_pad)
            st['v_proj'] = self._alloc_tensor(num_windows * wa * num_heads * hd_pad)

            # Q/K/V after permute to multi-head: (total_batches, wa_pad, hd_pad)
            st['q_heads'] = self._alloc_tensor(total_batches * wa_pad * hd_pad)
            st['k_heads'] = self._alloc_tensor(total_batches * wa_pad * hd_pad)
            st['v_heads'] = self._alloc_tensor(total_batches * wa_pad * hd_pad)

            # Attention output: (total_batches, wa_pad, hd_pad)
            st['attn_output'] = self._alloc_tensor(total_batches * wa_pad * hd_pad)
            # Shared scratch for the staged unified_attention_core subroutine, reused per
            # window. Its layout is V^T (hd_pad*wa_pad) + full score matrix (wa_pad*wa_pad) +
            # scaled_q (wa_pad*hd_pad) = (2*hd_pad + wa_pad) * wa_pad elements.
            scratch_shared = (2 * hd_pad + wa_pad) * wa_pad
            st['attn_scratch'] = self._alloc_tensor(scratch_shared)
            # Shared ATTN_P buffer (unused by legacy flash; kept for call compat)
            st['attn_p'] = self._alloc_tensor(wa_pad * wa_pad)
            # Fixed staging buffers: the shared flash subroutine reads/writes these; each window
            # is memcpy'd in/out around the call (no PBI address-injection -> no back-to-back wedge).
            st['flash_stage_q'] = self._alloc_tensor(wa_pad * hd_pad)
            st['flash_stage_k'] = self._alloc_tensor(wa_pad * hd_pad)
            st['flash_stage_v'] = self._alloc_tensor(wa_pad * hd_pad)
            st['flash_stage_o'] = self._alloc_tensor(wa_pad * hd_pad)
            # Per-window relative-position bias slice (rel_pos_bias is tiled per batch).
            st['flash_stage_bias'] = self._alloc_tensor(wa_pad * wa_pad)

            # After inverse permute, pad lanes dropped in the same copy: (num_windows * wa, dim)
            st['attn_unpadded'] = self._alloc_tensor(num_windows * wa * dim)

            # Output projection result
            st['out_proj'] = self._alloc_tensor(num_windows * wa * dim)

            # Residual / MLP
            st['residual1'] = self._alloc_tensor(M * dim)
            st['mlp_ln'] = self._alloc_tensor(M * dim)
            st['mlp_mid'] = self._alloc_tensor(M * mlp_dim)
            st['mlp_out'] = self._alloc_tensor(M * dim)

            # Patch merging scratch: (spatial/2 * spatial/2, 4*dim) — only for stages 0-2
            if s < self.NUM_STAGES - 1:
                next_M = (spatial // 2) * (spatial // 2)
                st['merge_buf'] = self._alloc_tensor(next_M * 4 * dim)

            self.stage_tensors.append(st)

        # ---- Post-encoder tensors ----
        final_M = self.STAGE_SPATIAL[3] ** 2  # 12*12 = 144
        final_C = self.STAGE_DIMS[3]           # 1536
        self.FINAL_LN_OUTPUT_DRAM = self._alloc_tensor(final_M * final_C)
        self.POOLED_OUTPUT_DRAM = self._alloc_tensor(1 * final_C)              # (1, 1536) avg pooled
        self.CLASSIFIER_OUTPUT_DRAM = self._alloc_tensor(1 * self.pad_dim(self.NUM_LABELS))  # (1, num_labels_pad)

        # 64x64 bf16 identity for the legacy flash-attention I @ V^T pass. Not a
        # learned weight: it lives in a dedicated tensor-DRAM buffer (so nothing else
        # overwrites it) and is re-written here on every construction, keeping it out
        # of params.bin. Deterministic allocation order ⇒ stable address across
        # compile and bin-load runs.
        self.IDENTITY_64_DRAM = self._alloc_tensor(UE_VECTOR_SIZE * UE_VECTOR_SIZE)
        self.dma_to_accelerator_memory(
            self.IDENTITY_64_DRAM,
            torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16).contiguous(),
        )
        # Zero source for dram_zero_fill(): same contract as IDENTITY_64_DRAM -- a fixed
        # tensor-DRAM buffer rewritten on every construction, so a program loaded from
        # bin finds real zeros here even on poisoned DRAM.
        self.ZEROS_DRAM = self._alloc_tensor(URAM_NEAR_FULL_ELEMENTS)
        self.dma_to_accelerator_memory(
            self.ZEROS_DRAM,
            torch.zeros(URAM_NEAR_FULL_ELEMENTS, dtype=torch.bfloat16),
        )

    # ------------------------------------------------------------------
    # Program compilation
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Bin dump / load (params + programs)
    # ------------------------------------------------------------------

    def dump_params(self):
        """Dump entire params DRAM to swin_bin/params.bin + params.json."""
        bin_dir = os.path.join(self.script_dir, "swin_bin")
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
        with open(meta_path, "w") as f:
            json.dump({"artifact_version": self.ARTIFACT_VERSION,
                       "size": total, "num_labels": self.NUM_LABELS}, f)
        _original_print(f"  Params dumped: {total / 1024**2:.1f} MB → {bin_path}")

    def load_params(self) -> bool:
        """Load params DRAM from bin. Returns True if loaded, False if not found."""
        bin_dir = os.path.join(self.script_dir, "swin_bin")
        bin_path = os.path.join(bin_dir, "params.bin")
        meta_path = os.path.join(bin_dir, "params.json")
        if not os.path.exists(bin_path) or not os.path.exists(meta_path):
            return False
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("artifact_version") != self.ARTIFACT_VERSION:
            _original_print("  Params artifact is stale; rebuilding.")
            return False
        total = meta["size"]
        self.NUM_LABELS = meta["num_labels"]
        self.NUM_LABELS_PAD = self.pad_dim(self.NUM_LABELS)
        CHUNK = 1 * 1024 * 1024
        with open(bin_path, "rb") as f:
            offset = 0
            while offset < total:
                data = f.read(min(CHUNK, total - offset))
                self.dma_write(DMA_DEVICE_H2C, self._params_dram_base + offset, data, len(data))
                offset += len(data)
        self.allocate_params_dram(total)
        _original_print(f"  Params loaded: {total / 1024**2:.1f} MB from bin")
        return True

    def dump_programs(self, program_addr: int):
        """Dump compiled program to swin_bin/programs.bin + programs.json."""
        assert self.NE == 1, "programs.bin is a single-engine image (no worker programs)"
        bin_dir = os.path.join(self.script_dir, "swin_bin")
        os.makedirs(bin_dir, exist_ok=True)
        bin_path = os.path.join(bin_dir, "programs.bin")
        meta_path = os.path.join(bin_dir, "programs.json")
        size = self.get_program_dram_usage()
        buf = bytearray(size)
        self.dma_read(DMA_DEVICE_C2H, program_addr, buf, size)
        with open(bin_path, "wb") as f:
            f.write(buf)
        with open(meta_path, "w") as f:
            # "flops": the program's counted theoretical FLOPs, so a run from bin can report them.
            json.dump({"artifact_version": self.ARTIFACT_VERSION, "engines": int(self.NE),
                       "size": size, "flops": getattr(self, "program_flops", None)}, f)
        _original_print(f"  Program dumped: {size / 1024**2:.1f} MB → {bin_path}")

    def load_programs(self) -> int | None:
        """Load compiled program from bin. Returns program DRAM addr or None if not found."""
        bin_dir = os.path.join(self.script_dir, "swin_bin")
        bin_path = os.path.join(bin_dir, "programs.bin")
        meta_path = os.path.join(bin_dir, "programs.json")
        if not os.path.exists(bin_path) or not os.path.exists(meta_path):
            return None
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("artifact_version") != self.ARTIFACT_VERSION:
            _original_print("  Program artifact is stale; rebuilding.")
            return None
        if meta.get("engines", 1) != 1 or self.NE != 1:
            raise SystemExit(
                f"swin_bin/programs.bin is a {meta.get('engines', 1)}-engine image and this run "
                f"uses {self.NE} engine(s): the image holds the single-engine program only. "
                f"Rebuild it with swin_test.py --engines 1")
        with open(bin_path, "rb") as f:
            data = f.read()
        self.program_flops = meta.get("flops")  # None for a bin dumped before the count existed
        addr = self.get_program_dram_addr()
        self.dma_write(DMA_DEVICE_H2C, addr, data, len(data))
        self.allocate_program_dram(len(data))
        _original_print(f"  Program loaded: {len(data) / 1024**2:.1f} MB from bin")
        return addr

    # ------------------------------------------------------------------
    # Fully-fused: pre_encoder + encoder + post_encoder in one stream
    # ------------------------------------------------------------------

    def compile_full_fused(self) -> int:
        """Compile the entire forward pass as a single instruction stream.

        pre_encoder (patch embed + bias + LN)
        → encoder (all 4 stages, 24 layers + 3 patch merges)
        → post_encoder (final LN + avg pool matmul + classifier matmul w/ HW argmax)

        Returns a single program DRAM address (the primary's; under --engines N the worker
        programs land in self.worker_progs).

        Under --engines N every step is a master/worker round ending in a full fence:
          * token rows (whole 64-row blocks): LayerNorms, residuals, MLP, patch-merge
            LN + reduction; patch embed in pairs of patch rows (192 tokens);
          * spatial rows: cyclic shifts, patch-merge gather (pure DMA, any row count);
          * whole attention windows: partition, Q/K/V, head permute, Q scale, flash,
            inverse permute, output projection, window reverse -- all window-local;
          * engine 0 only: final LN + avg pool + classifier (144 tokens, M = 1 argmax).
        Engines with an empty share (stage 3 has one window) still join every round.
        """
        pad = self.pad_dim
        final_M = self.STAGE_SPATIAL[3] ** 2   # 144
        final_C = self.STAGE_DIMS[3]            # 1536

        if self.sched is not None and os.environ.get("SWIN_SMOKE"):
            raise SystemExit(f"SWIN_SMOKE is single-engine only (--engines {self.NE})")

        self.start_capture()

        if os.environ.get("SWIN_SMOKE") == "halt":
            # Bare program: nothing but a HALT. Tests program start/load + halt opcode.
            print("SWIN_SMOKE=halt: emitting a halt-only program")
            self.generate_instruction_halt()
            self.stop_capture()
            pa = self.get_program_dram_addr()
            self.write_captured_instructions_to_dram(pa, chunk_bytes=self.DMA_CHUNK_BYTES)
            self.allocate_program_dram(self.get_capture_instruction_size_bytes())
            self.clear_capture_buffer()
            return pa

        if self.sched is not None:
            self.sched.begin_program()
            self._shard_active = True
        try:
            done = self._emit_forward(pad, final_M, final_C)
            if done is not None:          # SWIN_SMOKE early halt (single-engine only)
                return done
            if self.sched is not None:
                self.worker_progs = self.sched.finalize()   # closes the last round, HALTs workers
                self._check_worker_bounds()
        except Exception:
            if self.sched is not None:
                self.sched.abort_program()
            raise
        finally:
            self._shard_active = False

        # HALT must be the LAST captured instruction so the HW stops at the end of
        # the program; emitting it after stop_capture() (as before) left it out of the
        # captured buffer entirely, so execution ran off into garbage DRAM and the
        # queue never went idle (wait_queue timed out → stale argmax).
        self.generate_instruction_halt()
        self.stop_capture()

        prog_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog_addr, chunk_bytes=self.DMA_CHUNK_BYTES)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()
        self._check_program_bounds()

        return prog_addr

    def _emit_forward(self, pad, final_M: int, final_C: int):
        """Emit pre-encoder, encoder and post-encoder (see compile_full_fused). Returns the
        program address only when a SWIN_SMOKE early halt finished the program."""
        gpr_mm = self.alloc_isa_reg()   # matmul M (= spatial^2 per stage)
        gpr_ln = self.alloc_isa_reg()   # LayerNorm runtime row count
        gpr_pbi = self.alloc_isa_reg()  # PBI strided-copy trip count (permute loops)
        gpr_qkv_stride = self.alloc_isa_reg()  # Q/K/V strip write-back row pitch; re-primed per use
        if self.sched is not None:
            # begin_program reset every worker's register counter to 1: reserve the same
            # fixed register numbers there (each engine primes them with its own counts).
            for wk in self.sched.workers:
                wk._isa_reg_counter = self._isa_reg_counter

        # ================================================================
        # PRE-ENCODER: patch extraction + bias + LayerNorm
        # ================================================================
        M_pre = self.GRID_SIZE * self.GRID_SIZE  # 9216
        N_pre = self.EMBED_DIM                    # 192
        C = self.NUM_CHANNELS
        H = W = self.IMAGE_SIZE
        P = self.PATCH_SIZE
        K_patch = C * P * UE_VECTOR_SIZE          # 768
        n_pr = self.GRID_SIZE                     # 96 patch rows of 96 tokens

        def _pre_encoder(ue, e):
            # Pairs of patch rows: 192 tokens = 3 whole 64-row blocks per pair.
            p0, npairs = self._part(n_pr // 2, e)
            if npairs == 0:
                return
            r0, r1 = 2 * p0, 2 * (p0 + npairs)
            t0, n = r0 * n_pr, (r1 - r0) * n_pr
            bf16_patching_core(
                ue,
                INPUT_DRAM_ADDR=self.IMAGE_DRAM,
                OUTPUT_DRAM_ADDR=self.PATCH_OUTPUT_DRAM,
                weight_dram_addrs=self.PATCH_EMBED_WEIGHT_ADDRS,
                C=C, H=H, W=W,
                patch_h=P, patch_w=P,
                K=K_patch, N=N_pre,
                row_range=None if (r0, r1) == (0, n_pr) else (r0, r1),
            )

            # Bias add
            ue.accelerator_memory_to_sram(
                accelerator_dram_address=self.PATCH_EMBED_BIAS,
                sram_address=0x80000,
                element_size=N_pre,
            )
            chunk_size = min(ue_sram.near_full_elements() // N_pre, n)
            for i in range(t0, t0 + n, chunk_size):
                m_take = min(chunk_size, t0 + n - i)
                ue.accelerator_memory_to_sram(
                    accelerator_dram_address=self.PATCH_OUTPUT_DRAM + i * N_pre * 2,
                    sram_address=0x00000,
                    element_size=m_take * N_pre,
                )
                for j in range(m_take):
                    ue.eltwise_add_core(
                        vector_A_sram_start_addr=0x00000 + j * N_pre * 2,
                        vector_B_sram_start_addr=0x80000,
                        vector_C_sram_wb_addr=0x00000 + j * N_pre * 2,
                        element_size=N_pre,
                    )
                ue.sram_to_accelerator_memory(
                    sram_address=0x00000,
                    accelerator_dram_address=self.PATCH_OUTPUT_DRAM + i * N_pre * 2,
                    element_size=m_take * N_pre,
                )

            # Patch embedding LayerNorm
            ue.layer_norm_core_dram(
                epsilon=self.LN_EPS,
                M=n, N=N_pre,
                A_DRAM_ADDR=self.PATCH_OUTPUT_DRAM + t0 * N_pre * 2,
                OUTPUT_DRAM_ADDR=self.EMBED_OUTPUT_DRAM + t0 * N_pre * 2,
                GAMMA_DRAM_ADDR=self.PATCH_EMBED_LN_GAMMA,
                BETA_DRAM_ADDR=self.PATCH_EMBED_LN_BETA,
                ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[N_pre],
            )

        self._region(_pre_encoder)

        # ---- smoke-test finalizer: emit halt + write program early, for fast
        # localization of the execution hang. Set SWIN_SMOKE=patch (halt right after
        # patch embed) or SWIN_SMOKE=L<n> (halt after n encoder layer-iterations).
        def _finalize_smoke():
            self.generate_instruction_halt()
            self.stop_capture()
            pa = self.get_program_dram_addr()
            self.write_captured_instructions_to_dram(pa, chunk_bytes=self.DMA_CHUNK_BYTES)
            self.allocate_program_dram(self.get_capture_instruction_size_bytes())
            self.clear_capture_buffer()
            return pa
        _smoke = os.environ.get("SWIN_SMOKE")
        if _smoke == "patch":
            print("SWIN_SMOKE=patch: halting after patch embed")
            return _finalize_smoke()
        _smoke_layers = int(_smoke[1:]) if (_smoke and _smoke.startswith("L")) else None
        _layer_iter = 0

        def _residual(ue, A, B, OUT, el0, n_el):
            """OUT = A + B over elements [el0, el0 + n_el), in URAM-sized chunks."""
            chunk_elems = min(ue_sram.near_full_elements(), n_el)
            for offset in range(el0, el0 + n_el, chunk_elems):
                take = min(chunk_elems, el0 + n_el - offset)
                ue.accelerator_memory_to_sram(
                    accelerator_dram_address=A + offset * 2,
                    sram_address=0x00000,
                    element_size=take,
                )
                ue.accelerator_memory_to_sram(
                    accelerator_dram_address=B + offset * 2,
                    sram_address=0x80000,
                    element_size=take,
                )
                ue.eltwise_add_core(
                    vector_A_sram_start_addr=0x00000,
                    vector_B_sram_start_addr=0x80000,
                    vector_C_sram_wb_addr=0x00000,
                    element_size=take,
                )
                ue.sram_to_accelerator_memory(
                    sram_address=0x00000,
                    accelerator_dram_address=OUT + offset * 2,
                    element_size=take,
                )

        # ================================================================
        # ENCODER: all stages, layers, and patch merges
        # ================================================================
        for s in range(self.NUM_STAGES):
            dim = self.STAGE_DIMS[s]
            spatial = self.STAGE_SPATIAL[s]
            num_heads = self.NUM_HEADS[s]
            num_windows = (spatial // self.WINDOW_SIZE) ** 2
            wa = self.WINDOW_AREA
            wa_pad = pad(wa)
            hd_pad = pad(self.HEAD_DIM)
            mlp_dim = int(dim * self.MLP_RATIO)
            M = spatial * spatial
            total_batches = num_windows * num_heads
            st = self.stage_tensors[s]
            head_dim = self.HEAD_DIM
            proj_win_elems = wa * num_heads * hd_pad      # head-padded Q/K/V rows of one window
            heads_win_elems = num_heads * wa_pad * hd_pad  # one window's (head, wa_pad, hd_pad) blocks

            # Strip write-back destinations: zero once per stage so the head pad
            # lanes (never written by the matmul) are zero for every layer.
            def _zero_proj(ue, e):
                w0, nw = self._part(num_windows, e)
                if nw == 0:
                    return
                for proj_addr in (st['q_proj'], st['k_proj'], st['v_proj']):
                    dram_zero_fill(ue, proj_addr + w0 * proj_win_elems * 2, nw * proj_win_elems)
            self._region(_zero_proj)

            for l in range(self.DEPTHS[s]):
                lw = self.encoder_weights[s][l]
                shift_size = 0 if l % 2 == 0 else self.WINDOW_SIZE // 2
                layer_input_addr = self.EMBED_OUTPUT_DRAM if (s == 0 and l == 0) else st['layer_input']
                partition_src = st['shifted'] if shift_size > 0 else st['ln_output']
                attn_spatial_addr = st['ln_output'] if shift_size > 0 else st['win_reverse']

                # --- 1. Pre-attention LayerNorm (token rows) ---
                def _ln_before(ue, e):
                    t0, n = self._rows64(M, e)
                    if n == 0:
                        return
                    _pbi_set_on(ue, gpr_ln, n)
                    ue.layer_norm_core_dram(
                        epsilon=self.LN_EPS,
                        M=n, N=dim,
                        A_DRAM_ADDR=layer_input_addr + t0 * dim * 2,
                        OUTPUT_DRAM_ADDR=st['ln_output'] + t0 * dim * 2,
                        GAMMA_DRAM_ADDR=lw['ln_before_gamma'],
                        BETA_DRAM_ADDR=lw['ln_before_beta'],
                        gpr_M_reg=gpr_ln,
                        ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[dim],
                        INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[dim],
                    )
                self._region(_ln_before)

                # --- 2. Cyclic shift (odd layers only; destination rows) ---
                if shift_size > 0:
                    def _shift(ue, e):
                        r0, nr = self._part(spatial, e)
                        if nr == 0:
                            return
                        cyclic_shift_dram(ue,
                            INPUT_DRAM_ADDR=st['ln_output'],
                            OUTPUT_DRAM_ADDR=st['shifted'],
                            H=spatial, W=spatial, C=dim,
                            shift_h=shift_size, shift_w=shift_size,
                            row_range=None if nr == spatial else (r0, r0 + nr))
                    self._region(_shift)

                # --- 3-10. Windowed attention: everything is local to a window ---
                def _attention(ue, e):
                    w0, nw = self._part(num_windows, e)
                    if nw == 0:
                        return
                    win_range = None if nw == num_windows else (w0, w0 + nw)

                    # --- 3. Window partition ---
                    window_partition_dram(ue,
                        INPUT_DRAM_ADDR=partition_src,
                        OUTPUT_DRAM_ADDR=st['windowed'],
                        H=spatial, W=spatial, C=dim,
                        window_size=self.WINDOW_SIZE,
                        win_range=win_range)

                    # --- 4. Q/K/V projections (real N = dim, head-padded write-back) ---
                    # strip write-back: N/HEAD_DIM strips of HEAD_DIM columns, strip h
                    # written at column h*hd_pad, row pitch num_heads*hd_pad. Each head's
                    # real lanes land at the start of its 64-lane slot with no copy.
                    M_win = nw * wa
                    a_off = w0 * wa * dim * 2              # this engine's window rows, dim wide
                    p_off = w0 * proj_win_elems * 2        # ... head-padded
                    h_off = w0 * heads_win_elems * 2       # ... per-head blocks
                    h_elems = nw * heads_win_elems
                    for name, out_addr in [('q', st['q_proj']), ('k', st['k_proj']), ('v', st['v_proj'])]:
                        # Register convention in this file: _pbi_set / pbi_strided_copy drop
                        # _isa_reg_counter to gpr+1 and every GPR is re-primed right before use,
                        # since matmul temporaries (auto K/N regs etc.) are allocated from the
                        # counter and overwrite whatever sits above it. So: prime M, then leave
                        # the counter ABOVE the stride register and prime it too.
                        _pbi_set_on(ue, gpr_mm, M_win)
                        ue._isa_reg_counter = max(ue._isa_reg_counter, gpr_qkv_stride + 1)
                        ue.generate_instruction_add_set(dst_reg_idx=gpr_qkv_stride,
                                                        immediate_value=num_heads * hd_pad)
                        ue.matmat_mul_core(
                            M=M_win, K=dim, N=dim,
                            A_DRAM_ADDR=st['windowed'] + a_off,
                            B_DRAM_ADDR=lw[f'{name}_weight'],
                            OUTPUT_DRAM_ADDR=out_addr + p_off,
                            C_DRAM_ADDR=lw[f'{name}_bias'],
                            bias_mode="broadcast_N",
                            gpr_M_reg=gpr_mm,
                            gpr_out_row_stride_reg=gpr_qkv_stride,
                            strip_cols=head_dim, strip_out_stride=hd_pad,
                        )

                    # --- 5. Zero-fill + permute Q/K/V to multi-head ---
                    for proj_addr, heads_addr in [
                        (st['q_proj'], st['q_heads']),
                        (st['k_proj'], st['k_heads']),
                        (st['v_proj'], st['v_heads']),
                    ]:
                        dram_zero_fill(ue, heads_addr + h_off, h_elems)
                        multihead_permute(ue,
                            INPUT_DRAM_ADDR=proj_addr,
                            OUTPUT_DRAM_ADDR=heads_addr,
                            num_windows=num_windows, wa=wa, num_heads=num_heads,
                            head_dim_pad=hd_pad, wa_pad=wa_pad,
                            gpr_pbi=gpr_pbi,
                            win_range=win_range)

                    # --- 5b. Pre-scale Q ---
                    scale_correction = math.sqrt(hd_pad) / math.sqrt(head_dim)
                    q_el0 = h_off // 2
                    chunk_size_q = ue_sram.near_full_elements()
                    for offset in range(q_el0, q_el0 + h_elems, chunk_size_q):
                        take = min(chunk_size_q, q_el0 + h_elems - offset)
                        ue.accelerator_memory_to_sram(
                            accelerator_dram_address=st['q_heads'] + offset * 2,
                            sram_address=0x00000,
                            element_size=take,
                        )
                        ue.broadcast_mul(
                            scalar=scale_correction,
                            sram_start_addr=0x00000,
                            sram_wb_addr=0x00000,
                            element_size=take,
                        )
                        ue.sram_to_accelerator_memory(
                            sram_address=0x00000,
                            accelerator_dram_address=st['q_heads'] + offset * 2,
                            element_size=take,
                        )

                    # --- 6. Flash attention: static subroutine + per-window staging ---
                    # The staging buffers / scratch are this engine's private copies; the
                    # rel-pos bias is tiled per (window, head) batch, so it takes the same
                    # batch offset as Q/K/V/O.
                    n_batches = nw * num_heads
                    dram_zero_fill(ue, st['attn_output'] + h_off, h_elems)
                    _fm = getattr(ue, "_flop_meter", None)  # TEST_RESULT accounting only
                    _fm_before = _fm["flops"] if _fm is not None else 0
                    nn_lib.flash_attention_batched_pbi(ue,
                        num_batches=n_batches,
                        head_dim=hd_pad,
                        seq_len=wa_pad,
                        Q_DRAM_ADDR=st['q_heads'] + h_off,
                        K_DRAM_ADDR=st['k_heads'] + h_off,
                        V_DRAM_ADDR=st['v_heads'] + h_off,
                        OUTPUT_DRAM_ADDR=st['attn_output'] + h_off,
                        SCRATCH_DRAM_ADDR=self._pe(s, 'attn_scratch', e),
                        ATTN_P_DRAM_ADDR=self._pe(s, 'attn_p', e),
                        IDENTITY_TRANSPOSE_DRAM_ADDR=self.IDENTITY_64_DRAM,
                        BIAS_DRAM_ADDR=lw['rel_pos_bias'] + w0 * num_heads * wa_pad * wa_pad * 2,
                        STAGE_Q_DRAM_ADDR=self._pe(s, 'flash_stage_q', e),
                        STAGE_K_DRAM_ADDR=self._pe(s, 'flash_stage_k', e),
                        STAGE_V_DRAM_ADDR=self._pe(s, 'flash_stage_v', e),
                        STAGE_O_DRAM_ADDR=self._pe(s, 'flash_stage_o', e),
                        STAGE_BIAS_DRAM_ADDR=self._pe(s, 'flash_stage_bias', e),
                        _silent=True,
                        gpr_M_reg=gpr_mm,
                        softmax_epsilon=SOFTMAX_EPS,
                    )
                    if _fm is not None:
                        # The attention body is captured once as a subroutine and called once per
                        # window-head batch, so its FLOPs run n_batches times.
                        _fm["flops"] += (_fm["flops"] - _fm_before) * (n_batches - 1)

                    # --- 7+8. Inverse permute AND unpad (fused) ---
                    # Transpose per-head attention blocks (num_heads, wa_pad, hd_pad) back to
                    # token-major (wa, num_heads, head_dim), dropping BOTH the wa_pad row
                    # padding and the hd_pad lane padding in the same copy: each iteration
                    # moves only the head's HEAD_DIM real lanes (64 B, whole DMA beats) from
                    # a hd_pad-pitched source row into a dim-pitched destination row. One
                    # PBI loop per head, no intermediate buffer, and no selection matmul
                    # (the old step 8 burned a (M, num_heads*64) x (64*num_heads, dim)
                    # matmul per layer just to drop zero lanes).
                    src_row_bytes = hd_pad * 2
                    real_bytes = head_dim * 2
                    dst_row_bytes = dim * 2
                    for w in range(w0, w0 + nw):
                        src_window = st['attn_output'] + w * num_heads * wa_pad * hd_pad * 2
                        dst_window = st['attn_unpadded'] + w * wa * dim * 2
                        for h in range(num_heads):
                            pbi_strided_copy(
                                ue, gpr_pbi,
                                src_base=src_window + h * wa_pad * hd_pad * 2,
                                dst_base=dst_window + h * real_bytes,
                                count=wa,
                                copy_bytes=real_bytes,
                                src_stride=src_row_bytes,
                                dst_stride=dst_row_bytes,
                            )

                    # --- 9. Output projection ---
                    _pbi_set_on(ue, gpr_mm, M_win)
                    ue.matmat_mul_core(
                        M=M_win, K=dim, N=dim,
                        A_DRAM_ADDR=st['attn_unpadded'] + a_off,
                        B_DRAM_ADDR=lw['out_proj_weight'],
                        OUTPUT_DRAM_ADDR=st['out_proj'] + a_off,
                        C_DRAM_ADDR=lw['out_proj_bias'],
                        bias_mode="broadcast_N",
                        gpr_M_reg=gpr_mm,
                    )

                    # --- 10. Window reverse ---
                    window_reverse_dram(ue,
                        INPUT_DRAM_ADDR=st['out_proj'],
                        OUTPUT_DRAM_ADDR=st['win_reverse'],
                        H=spatial, W=spatial, C=dim,
                        window_size=self.WINDOW_SIZE,
                        win_range=win_range)
                self._region(_attention)

                # --- 11. Reverse cyclic shift (odd layers only; destination rows) ---
                if shift_size > 0:
                    def _unshift(ue, e):
                        r0, nr = self._part(spatial, e)
                        if nr == 0:
                            return
                        cyclic_shift_dram(ue,
                            INPUT_DRAM_ADDR=st['win_reverse'],
                            OUTPUT_DRAM_ADDR=st['ln_output'],
                            H=spatial, W=spatial, C=dim,
                            shift_h=spatial - shift_size, shift_w=spatial - shift_size,
                            row_range=None if nr == spatial else (r0, r0 + nr))
                    self._region(_unshift)

                # --- 12-16. Residual, pre-MLP LN, MLP, residual (token rows) ---
                def _mlp(ue, e):
                    t0, n = self._rows64(M, e)
                    if n == 0:
                        return
                    # --- 12. Residual add 1 ---
                    _residual(ue, layer_input_addr, attn_spatial_addr, st['residual1'],
                              t0 * dim, n * dim)

                    # --- 13. Pre-MLP LayerNorm ---
                    _pbi_set_on(ue, gpr_ln, n)
                    ue.layer_norm_core_dram(
                        epsilon=self.LN_EPS,
                        M=n, N=dim,
                        A_DRAM_ADDR=st['residual1'] + t0 * dim * 2,
                        OUTPUT_DRAM_ADDR=st['mlp_ln'] + t0 * dim * 2,
                        GAMMA_DRAM_ADDR=lw['ln_after_gamma'],
                        BETA_DRAM_ADDR=lw['ln_after_beta'],
                        gpr_M_reg=gpr_ln,
                        ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[dim],
                        INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[dim],
                    )

                    # --- 14. MLP expand ---
                    _pbi_set_on(ue, gpr_mm, n)
                    ue.matmat_mul_core(
                        M=n, K=dim, N=mlp_dim,
                        A_DRAM_ADDR=st['mlp_ln'] + t0 * dim * 2,
                        B_DRAM_ADDR=lw['mlp_expand_weight'],
                        OUTPUT_DRAM_ADDR=st['mlp_mid'] + t0 * mlp_dim * 2,
                        C_DRAM_ADDR=lw['mlp_expand_bias'],
                        bias_mode="broadcast_N",
                        gelu_enable=True,
                        gpr_M_reg=gpr_mm,
                    )

                    # --- 15. MLP contract ---
                    _pbi_set_on(ue, gpr_mm, n)
                    ue.matmat_mul_core(
                        M=n, K=mlp_dim, N=dim,
                        A_DRAM_ADDR=st['mlp_mid'] + t0 * mlp_dim * 2,
                        B_DRAM_ADDR=lw['mlp_contract_weight'],
                        OUTPUT_DRAM_ADDR=st['mlp_out'] + t0 * dim * 2,
                        C_DRAM_ADDR=lw['mlp_contract_bias'],
                        bias_mode="broadcast_N",
                        gpr_M_reg=gpr_mm,
                    )

                    # --- 16. Residual add 2 ---
                    _residual(ue, st['residual1'], st['mlp_out'], st['layer_input'],
                              t0 * dim, n * dim)
                self._region(_mlp)

                _layer_iter += 1
                if _smoke_layers is not None and _layer_iter >= _smoke_layers:
                    print(f"SWIN_SMOKE=L{_smoke_layers}: halting after {_layer_iter} layer-iteration(s)")
                    return _finalize_smoke()

            # ---- Patch merging (after all layers in stages 0-2) ----
            if s < self.NUM_STAGES - 1:
                pmw = self.patch_merge_weights[s]
                next_spatial = spatial // 2
                next_M = next_spatial * next_spatial
                next_dim = dim * 2

                def _merge_gather(ue, e):
                    r0, nr = self._part(next_spatial, e)   # output rows
                    if nr == 0:
                        return
                    patch_merging_gather_dram(ue,
                        INPUT_DRAM_ADDR=st['layer_input'],
                        OUTPUT_DRAM_ADDR=st['merge_buf'],
                        H=spatial, W=spatial, C=dim,
                        row_range=None if nr == next_spatial else (r0, r0 + nr))
                self._region(_merge_gather)

                def _merge_reduce(ue, e):
                    t0, n = self._rows64(next_M, e)
                    if n == 0:
                        return
                    _pbi_set_on(ue, gpr_ln, n)
                    ue.layer_norm_core_dram(
                        epsilon=self.LN_EPS,
                        M=n, N=4 * dim,
                        A_DRAM_ADDR=st['merge_buf'] + t0 * 4 * dim * 2,
                        OUTPUT_DRAM_ADDR=st['merge_buf'] + t0 * 4 * dim * 2,
                        GAMMA_DRAM_ADDR=pmw['norm_gamma'],
                        BETA_DRAM_ADDR=pmw['norm_beta'],
                        gpr_M_reg=gpr_ln,
                        ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[4 * dim],
                        INV_N_DRAM_ADDR=self.LN_INV_N_ADDRS[4 * dim],
                    )

                    _pbi_set_on(ue, gpr_mm, n)
                    ue.matmat_mul_core(
                        M=n, K=4 * dim, N=next_dim,
                        A_DRAM_ADDR=st['merge_buf'] + t0 * 4 * dim * 2,
                        B_DRAM_ADDR=pmw['reduction'],
                        OUTPUT_DRAM_ADDR=self.stage_tensors[s + 1]['layer_input'] + t0 * next_dim * 2,
                        gpr_M_reg=gpr_mm,
                    )
                self._region(_merge_reduce)

        # ================================================================
        # POST-ENCODER: final LN + avg pool + classifier (all on HW)
        # ================================================================
        # Engine 0 only: 144 tokens, and the classifier's HW argmax is read off engine 0.
        def _post_encoder(ue, e):
            if e != 0:
                return
            # Final LayerNorm
            ue.layer_norm_core_dram(
                epsilon=self.LN_EPS,
                M=final_M, N=final_C,
                A_DRAM_ADDR=self.stage_tensors[3]['layer_input'],
                OUTPUT_DRAM_ADDR=self.FINAL_LN_OUTPUT_DRAM,
                GAMMA_DRAM_ADDR=self.POST_ENCODER_LN_GAMMA,
                BETA_DRAM_ADDR=self.POST_ENCODER_LN_BETA,
                ZEROS_DRAM_ADDR=self.LN_ZEROS_ADDRS[final_C],
            )

            # Avg pool via eltwise accumulation: sum all 144 rows, then scale by 1/144
            # (matmul can't be used here because LN output layout doesn't match B = (N, K))
            dram_zero_fill(ue, self.POOLED_OUTPUT_DRAM, final_C)
            for row in range(final_M):
                ue.accelerator_memory_to_sram(
                    accelerator_dram_address=self.FINAL_LN_OUTPUT_DRAM + row * final_C * 2,
                    sram_address=0x00000,
                    element_size=final_C,
                )
                ue.accelerator_memory_to_sram(
                    accelerator_dram_address=self.POOLED_OUTPUT_DRAM,
                    sram_address=0x80000,
                    element_size=final_C,
                )
                ue.eltwise_add_core(
                    vector_A_sram_start_addr=0x00000,
                    vector_B_sram_start_addr=0x80000,
                    vector_C_sram_wb_addr=0x80000,
                    element_size=final_C,
                )
                ue.sram_to_accelerator_memory(
                    sram_address=0x80000,
                    accelerator_dram_address=self.POOLED_OUTPUT_DRAM,
                    element_size=final_C,
                )
            # Scale by 1/144
            ue.accelerator_memory_to_sram(
                accelerator_dram_address=self.POOLED_OUTPUT_DRAM,
                sram_address=0x00000,
                element_size=final_C,
            )
            ue.broadcast_mul(
                scalar=1.0 / final_M,
                sram_start_addr=0x00000,
                sram_wb_addr=0x00000,
                element_size=final_C,
            )
            ue.sram_to_accelerator_memory(
                sram_address=0x00000,
                accelerator_dram_address=self.POOLED_OUTPUT_DRAM,
                element_size=final_C,
            )

            # Classifier: (1, 1536) @ (num_labels_pad, 1536)^T + bias -> (1, num_labels_pad)
            # matmat_mul_core computes A @ B^T; B stored as (N, K) = (num_labels_pad, 1536)
            # HW argmax is computed automatically for M=1 matmul
            # Padded positions have zero weight+bias so they won't win argmax
            ue.matmat_mul_core(
                M=1, K=final_C, N=self.NUM_LABELS_PAD,
                A_DRAM_ADDR=self.POOLED_OUTPUT_DRAM,
                B_DRAM_ADDR=self.CLASSIFIER_WEIGHT_DRAM,
                OUTPUT_DRAM_ADDR=self.CLASSIFIER_OUTPUT_DRAM,
                C_DRAM_ADDR=self.CLASSIFIER_BIAS_DRAM,
                bias_mode="broadcast_N",
            )
        self._region(_post_encoder)
        return None

    def run_full_fused(self, pixel_values: torch.Tensor, program_addr: int, timeout: float = 900.0) -> int:
        """Run the fully-fused forward pass. Returns predicted class index (from HW argmax)."""
        image_chw = pixel_values.squeeze(0).to(torch.bfloat16)
        self.dma_to_accelerator_memory(self.IMAGE_DRAM, image_chw.contiguous().flatten())
        if self.sched is not None:
            if not self._flags_cleared:
                self.sched.preclear_flags()   # recovers engines a killed run left spinning; clears stale flags
                self._flags_cleared = True
            self.sched.start_workers(self.worker_progs)   # workers first, every run
        self.start_execute_from_dram(program_addr)
        self.wait_queue(timeout)
        self.last_inference_hw_us = self.report_latency_in_us()  # device latency counter of this program
        if self.sched is not None:
            # The primary's last round already waited for every worker; this also surfaces
            # a worker that never halted.
            for _i, wk in enumerate(self.sched.workers, start=1):
                wk.wait_queue(timeout)
                assert not wk.is_queue_busy(), f"swin: worker engine {_i} did not halt"
        return self.get_arg_max_index()


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(image_path: str) -> torch.Tensor:
    """Load and preprocess image for Swin-Large-384. Returns (1, 3, 384, 384)."""
    image = Image.open(image_path).convert("RGB").resize((384, 384), Image.Resampling.BILINEAR)
    img_t = torch.from_numpy(np.array(image)).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (img_t - mean) / std


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Swin-Large accelerator inference.")
    parser.add_argument("--image", type=str, default=None, help="Path to input image")
    parser.add_argument("--dev", type=str, default="xdma0", help="DMA device (default: xdma0)")
    parser.add_argument("--device", type=str, default="kintex7", help='FPGA board profile (kintex7, rk, puzhi, bittware, bittware_256, alveo, efinix).')
    parser.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                        help="Skip params packing and compile; load params.bin + programs.bin from swin_bin/ "
                             "(error if missing or stale). Default: repack and recompile.")
    parser.add_argument("--engines", default="1", metavar="N|max",
                        help="engines the forward pass is sharded across (default 1 = the "
                             "single-engine program; 'max' = every core HW_INFO reports)")
    args = parser.parse_args()

    global _SILENT_MODE
    _SILENT_MODE = True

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
        _original_print(f"ERROR: --run-from-bin supports --engines 1 only: swin_bin/ holds the "
                        f"single-engine program and no worker programs. Drop --run-from-bin to "
                        f"compile for {engines} engines.")
        sys.exit(1)
    if engines > 1:
        from multi_engine_decode import reset_engine_queues
        reset_engine_queues(engines)
    _original_print(f"  Engines: {engines}")

    # Load image
    image_path = args.image or os.path.join(SCRIPT_DIR, "../../test_samples/vette.jpg")
    pixel_values = preprocess_image(image_path)

    _original_print(f"Swin-Large-384 on {DMA_DEVICE_H2C}")

    # Create engine (loads weights from bin or HF model)
    import time as _time
    t0 = _time.perf_counter()
    ue = Swin_UnifiedEngine(script_dir=SCRIPT_DIR, run_from_bin=args.run_from_bin,
                            engines=engines)
    flop_meter = _install_flop_meter(ue)
    if ue.sched is not None:
        # Workers emit their shares of the program: count them into the same meter so the
        # reported FLOPs stay the whole model's work, not engine 0's share.
        for _wk in ue.sched.workers:
            _install_flop_meter(_wk, flop_meter)
    t_weights = _time.perf_counter()
    _original_print(f"  Weights: {t_weights - t0:.3f}s")

    # Load or compile program
    import threading

    def _progress_timer(label, start_time, stop_event):
        while not stop_event.wait(1.0):
            elapsed = _time.perf_counter() - start_time
            _original_print(f"\r  {label} ({elapsed:.0f}s)", end="", flush=True)

    prog_addr = ue.load_programs() if args.run_from_bin else None
    if prog_addr is None:
        if args.run_from_bin:
            _original_print("ERROR: --run-from-bin: swin_bin/programs.bin missing or stale; "
                            "run without --run-from-bin first")
            sys.exit(1)
        stop_c = threading.Event()
        timer_c = threading.Thread(target=_progress_timer,
            args=("Compiling (this will take some time, swin has a lot of batched operations)", t_weights, stop_c), daemon=True)
        timer_c.start()
        flops_before = flop_meter["flops"]
        prog_addr = ue.compile_full_fused()
        ue.program_flops = int(flop_meter["flops"] - flops_before)
        stop_c.set()
        timer_c.join()
        if ue.NE == 1:
            ue.dump_programs(prog_addr)
        else:
            _original_print(f"\n  Not saving swin_bin/: --engines {ue.NE} (the program image "
                            f"is single-engine only)")
    t_compile = _time.perf_counter()
    _original_print(f"\r  Compile: {t_compile - t_weights:.3f}s")

    t_exec_start = _time.perf_counter()
    stop = threading.Event()
    timer = threading.Thread(target=_progress_timer, args=("Executing", t_exec_start, stop), daemon=True)
    timer.start()

    predicted_idx = ue.run_full_fused(pixel_values, prog_addr)

    stop.set()
    timer.join()
    t_exec = _time.perf_counter()
    _original_print(f"\r  Executing: {t_exec - t_exec_start:.3f}s")

    # Look up label
    model, _ = _ensure_hf_model(SCRIPT_DIR, ue.cfg)
    id2label = model.config.id2label
    del model

    label = id2label.get(predicted_idx, str(predicted_idx))
    _original_print(f"\n  Image: {image_path}")
    _original_print(f"  Prediction: {label!r} (class {predicted_idx})")

    import json as _json
    # One fused program = one stage. hw_s is the device latency counter read after the run,
    # gflop the theoretical FLOPs counted while that program was compiled (or stored in
    # programs.json by the run that compiled it).
    try:
        with Image.open(image_path) as _im:
            _w0, _h0 = _im.size
        _orig = f"{_w0}x{_h0}"
    except Exception:
        _orig = "unknown size"
    _flops = getattr(ue, "program_flops", None)
    result = {"decoded_text": label}
    result.update(_shared_report(
        {"image": image_path, "size": f"{_orig}, resized to 384x384"}, ue.NE,
        [("full_fused", ue.last_inference_hw_us / 1e6, _flops / 1e9 if _flops is not None else None)]))
    result["output"] = f"top-1: {label} (class {predicted_idx})"
    result["predicted_class"] = int(predicted_idx)
    result["wall_exec_s"] = round(t_exec - t_exec_start, 3)
    result["dram_weight_regions"] = [[getattr(ue, "_params_dram_base", 0), getattr(ue, "_next_params_dram_addr", 0)]]
    _original_print(f"TEST_RESULT: {_json.dumps(result)}")


if __name__ == "__main__":
    main()
