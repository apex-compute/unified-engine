"""
Core DMA/engine ops: constants, register definitions, instruction-level APIs.

This module provides:
- Register address and constant definitions (USER_BASE_ADDR, UE_*_ADDR, etc.)
- Enums: UE_MODE, TYPE, URAM_SECTION, LALU_MODE, etc.
- Instructions, DeviceTensor, UnifiedEngine
- Low-level ops: ue_arithmetic_op, wait_queue, dma_read/dma_write, user_read_reg32, etc.
- High-level engine APIs built on them (eltwise_add, matmat_mul, ...)
- ``ue_35bit_addr_shifter()``: byte DRAM address to 35-bit word address for UE registers / captured instructions

For tests and bf16 helpers (precompute_freqs_cis, calculate_snr, generic_tests),
use user_dma_tests_bf16 or the combined user_dma_ops.

Usage:
    from user_dma_core import UnifiedEngine, UE_MODE, DRAM_ACTIVATION_ADDR, ue_35bit_addr_shifter
    ue = UnifiedEngine(device='cpu')
    handler = ue.eltwise_add(size, input_a_dram_addr, input_b_dram_addr, output_dram_addr)
    result = handler(vec1, vec2)
"""

from re import U
import struct
import errno
import os
import sys
import fcntl
import time
from typing import Callable, Optional, Tuple
from enum import IntEnum
import numpy as np
import torch
import math

import pcie_lock
if __package__:
    from .storage_format import (
        StorageFormat, TensorFormats, UE_TENSOR_FORMATS_ADDR, as_storage_format,
    )
    from . import engine_config
    from .engine_config import (UE_VECTOR_SIZE, UE_VECTOR_SHIFT, UE_ROW_BYTES,
                                UE_ROW_BYTE_SHIFT, URAM_ROWS, URAM_BANK_BYTES,
                                URAM_B_BASE)
    from .andromeda_hw_info import (
        HardwareInfo,
        INT2_VECTOR_SIZE,
        LEGACY_VECTOR_SIZE,
        MAX_FREQUENCY_MHZ_Q8,
        UE_HW_INFO_ADDR,
        decode_hardware_info,
        format_hardware_info,
        hardware_profile_word,
    )
else:  # Direct execution from pcie_utils/.
    from storage_format import (
        StorageFormat, TensorFormats, UE_TENSOR_FORMATS_ADDR, as_storage_format,
    )
    import engine_config
    from engine_config import (UE_VECTOR_SIZE, UE_VECTOR_SHIFT, UE_ROW_BYTES,
                               UE_ROW_BYTE_SHIFT, URAM_ROWS, URAM_BANK_BYTES,
                               URAM_B_BASE)
    from andromeda_hw_info import (
        HardwareInfo,
        INT2_VECTOR_SIZE,
        LEGACY_VECTOR_SIZE,
        MAX_FREQUENCY_MHZ_Q8,
        UE_HW_INFO_ADDR,
        decode_hardware_info,
        format_hardware_info,
        hardware_profile_word,
    )

# Register address definitions (matches andromeda.c)
# User device base address (AXI-Lite BAR mapping)
AXI_LITE_TRANSLATION_OFFSET = 0x00000000
UE_0_BASE_ADDR = 0x02000000
# Register address offsets
UE_START_ADDR = 0x00000000
UE_FPGA_VERSION_ADDR = 0x00000000
UE_ISA_CTRL = 0x00000004  # Reserved for ISA debug
UE_DRAM_ADDR = 0x00000008  # Unified DMA address (bits [63:32])
UE_DMA_LENGTH_ADDR = 0x0000000C
UE_CONTROL_ADDR = 0x00000010
UE_STATUS_ADDR = 0x00000014
UE_URAM_LENGTH_ADDR = 0x00000020
UE_URAM_WRITEBACK_ADDR = 0x00000024
UE_LATENCY_COUNT_ADDR = 0x00000030
UE_DRAM_URAM_CTRL_ADDR = 0x00000034
UE_LALU_HYPERPARAMETERS_ADDR = 0x00000038  # lalu_a [15:0], lalu_b [31:16], encoded in formats.params
UE_URAM_ROW_SIZE_ADDR = 0x00000040
UE_LALU_INST_ADDR = 0x00000048
UE_SCALAR_ADDR = 0x00000050
UE_QUEUE_CTRL_ADDR = 0x00000054
UE_URAM_LENGTH_ADDR_Z = 0x0000005C
UE_BIAS_ADDER_EN_ADDR = 0x00000060
UE_URAM_WB_PADDING_ADDR = 0x00000064
UE_BROADCAST_MODE_ADDR = 0x00000068
UE_INSTRUCTION_CTL_ADDR = 0x00000070
UE_TOTAL_BYTES_PER_STRIDE = 0x00000074
UE_INSTRUCTION_ADDR = 0x00000078
UE_TOTAL_STRIDE_BYTES = 0x0000007C
UE_FMAX_CONTEXT_ADDR = 0x00000080
UE_TRACE_BRAM_ADDR = 0x00000084  # read pointer or write pointer depending on access
UE_TRACE_BRAM_DATA = 0x00000088  # read data from trace BRAM
UE_ARGMAX1_INDEX = 0x0000008C
UE_ARGMAX2_INDEX = 0x00000090
UE_ARGMAX3_INDEX = 0x00000094
UE_ARGMAX4_INDEX = 0x00000098
UE_INT_REG = 0x0000009C  # bits [1:0] interrupt cause; write clears latch (axi_lite_*_module.sv)
# CONV2D / MAXPOOL geometry side registers (axi_reg_map_pkg.sv, matches andromeda.c).
# Write-only staging registers latched by the queue at op decode, so they are
# per-LAUNCH state, not per-descriptor: every CONV2D/MAXPOOL descriptor that
# decodes while a program runs uses the geometry most recently written here.
UE_CONV_GEOM_ADDR = 0x0000006C     # [11:0] out_w, [23:12] out_h, [30:24] CT
UE_CONV_CTRL_ADDR = 0x000000A4     # [3:0] kernel_w, [7:4] kernel_h, [23:8] oc_count
UE_CONV_STRIDE_ADDR = 0x000000A8   # [11:0] row_stride, [23:12] col_stride
UE_CONV_PIXSTEP_ADDR = 0x000000AC  # [11:0] pix_col_step, [23:12] pix_row_step
# UE_HW_INFO_ADDR is imported from andromeda_hw_info.py.
# Backward compatibility: primary argmax readout (same as andromeda.c UE_ARGMAX1_INDEX)
UE_ARGMAX_INDEX = UE_ARGMAX1_INDEX
UE_LAST_REG_ADDR = UE_HW_INFO_ADDR  # last readable AXI-Lite offset for init scan

# queue_state_module.sv int_cause / andromeda.c INT_CAUSE_*
INT_CAUSE_NONE = 0
INT_CAUSE_SWI = 1
INT_CAUSE_HALT = 2

# Populated only by configure_clock_from_hardware(); there are no software defaults.
CLOCK_CYCLE_TIME_NS: Optional[float] = None
CORE_CLOCK_FREQ_HZ: Optional[float] = None
HW_INFO_RAW: Optional[int] = None
_DEFAULT_TENSOR_FORMATS = TensorFormats()
QUEUE_MODE_ENABLED: Optional[bool] = None
ANDROMEDA_CORE_COUNT: Optional[int] = None
AVAILABLE_DRAM_SIZE_GB: Optional[int] = None
# HW prescales PIPELINE_COUNTER (0x30): one count = 16 aclk cycles
# (pipeline_counter_module.sv CLK_DIV). Multiply readouts by this to get cycles.
UE_PIPELINE_COUNTER_CLK_DIV = 16
UE_PEAK_GFLOPS: Optional[float] = None
UE_TRACE_SIZE = 8192
UE_AXI_DATA_WIDTH_BITS: Optional[int] = None
# wait_queue() timeouts are given for an engine clock of at least this; on a
# slower image they stretch by WAIT_QUEUE_REFERENCE_CLOCK_HZ / CORE_CLOCK_FREQ_HZ
# (kintex7_closed_timing at 100.3 MHz: 2.5x), so the same programs fit.
WAIT_QUEUE_REFERENCE_CLOCK_HZ = 250_000_000.0


def _clock_period_ns_from_frequency_hz(frequency_hz: float) -> float:
    """Validate a hardware clock register value and convert Hz to ns."""
    max_frequency_hz = MAX_FREQUENCY_MHZ_Q8 / 256.0 * 1_000_000.0
    if not 0.0 < frequency_hz <= max_frequency_hz:
        raise RuntimeError(
            f"Invalid Andromeda core clock value {frequency_hz} Hz; program a bitstream "
            f"that implements HW_INFO register 0x{UE_HW_INFO_ADDR:04x}."
        )
    return 1_000_000_000.0 / frequency_hz


def _apply_hardware_info(info: HardwareInfo) -> float:
    """Validate lane geometry, then update timing, topology, and AXI globals."""
    global CLOCK_CYCLE_TIME_NS, UE_PEAK_GFLOPS, CORE_CLOCK_FREQ_HZ
    global HW_INFO_RAW, QUEUE_MODE_ENABLED, ANDROMEDA_CORE_COUNT, AVAILABLE_DRAM_SIZE_GB, UE_AXI_DATA_WIDTH_BITS
    if info.vector_size != UE_VECTOR_SIZE:
        raise RuntimeError(
            f"HW_INFO reports {info.vector_size} lanes but the host is configured for "
            f"ANDROMEDA_VECTOR_SIZE={UE_VECTOR_SIZE}. Select a matching FPGA image."
        )
    clock_period_ns = _clock_period_ns_from_frequency_hz(info.frequency_hz)
    _apply_sram_size(info.sram_size_code)
    CLOCK_CYCLE_TIME_NS = clock_period_ns
    UE_PEAK_GFLOPS = (2 * UE_VECTOR_SIZE / 1000.0) / clock_period_ns
    CORE_CLOCK_FREQ_HZ = info.frequency_hz
    HW_INFO_RAW = info.raw
    QUEUE_MODE_ENABLED = info.queue_mode
    ANDROMEDA_CORE_COUNT = info.core_count
    AVAILABLE_DRAM_SIZE_GB = info.dram_size_gb
    UE_AXI_DATA_WIDTH_BITS = info.axi_data_width_bits
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None) if module is not None else None
        if namespace is not None and "UE_AXI_DATA_WIDTH_BITS" in namespace:
            namespace["UE_AXI_DATA_WIDTH_BITS"] = info.axi_data_width_bits
    return clock_period_ns

# ---------------------------------------------------------------------------
# AXI beat width is populated exclusively from the HW_INFO register. There is
# deliberately no board-name mapping, environment override, or software default.
# Data DMA start addresses follow the ISA 8-byte DRAM unit; the master
# floor-aligns AxADDR to the beat and realigns the payload. Contiguous
# ``dma_length`` may be any positive byte count (partial final-beat WSTRB on
# write, pad-mask on read). Stride start is the same 8-byte ISA unit; chunk
# and jump still need a beat multiple so every row keeps the same start_off.
# Instruction DMA stays 32-byte aligned.
#
#   width_bits | beat_bytes | beat_bf16_elems
#   -----------+------------+----------------
#      256     |     32     |       16
#      512     |     64     |       32
#
# Use these helpers instead of recomputing ``UE_AXI_DATA_WIDTH_BITS // 8`` (or
# ``// 16``) at each call site so the 256-vs-512 behavior lives in one place.
# ---------------------------------------------------------------------------

def ue_axi_beat_bytes_for(width_bits: int) -> int:
    """AXI beat size in bytes for an explicit width (32 @256-bit, 64 @512-bit)."""
    return width_bits // 8


def ue_axi_beat_bf16_elems_for(width_bits: int) -> int:
    """AXI beat size in bf16 elements for an explicit width (16 @256-bit, 32 @512-bit)."""
    return max(1, width_bits // 16)


def _require_axi_data_width_bits() -> int:
    if UE_AXI_DATA_WIDTH_BITS is None:
        raise RuntimeError(
            "HW_INFO has not been read; call configure_clock_from_hardware() "
            "after set_dma_device() before using AXI-dependent APIs"
        )
    return UE_AXI_DATA_WIDTH_BITS


def ue_axi_beat_bytes() -> int:
    """AXI beat size in bytes for the live ``UE_AXI_DATA_WIDTH_BITS``."""
    return ue_axi_beat_bytes_for(_require_axi_data_width_bits())


def ue_axi_beat_bf16_elems() -> int:
    """AXI beat size in bf16 elements for the live ``UE_AXI_DATA_WIDTH_BITS``."""
    return ue_axi_beat_bf16_elems_for(_require_axi_data_width_bits())


def ue_round_up_to_axi_beat_bytes(nbytes: int) -> int:
    """Round ``nbytes`` up to the next AXI-beat multiple (beat = :func:`ue_axi_beat_bytes`)."""
    beat = ue_axi_beat_bytes()
    return ((nbytes + beat - 1) // beat) * beat


def ue_round_up_to_axi_beat_elems(nelems: int) -> int:
    """Round ``nelems`` (bf16 elements) up to the next AXI-beat multiple (beat = :func:`ue_axi_beat_bf16_elems`)."""
    beat = ue_axi_beat_bf16_elems()
    return ((nelems + beat - 1) // beat) * beat


def ue_assert_axi_beat_aligned_bytes(nbytes: int, what: str, hint: str = "") -> None:
    """Assert ``nbytes`` lands on an AXI-beat boundary; ``what`` names the caller for the message."""
    beat = ue_axi_beat_bytes()
    assert nbytes % beat == 0, (
        f"{what}: {nbytes} bytes is not a multiple of the {beat}-byte AXI beat "
        f"(UE_AXI_DATA_WIDTH_BITS={UE_AXI_DATA_WIDTH_BITS})" + (f"; {hint}" if hint else "")
    )


ISA_DRAM_ALIGN_BYTES = 8


def ue_assert_isa_dram_aligned(addr: int, what: str, hint: str = "") -> None:
    """Assert ``addr`` is a legal ISA DRAM address (8-byte units)."""
    assert addr % ISA_DRAM_ALIGN_BYTES == 0, (
        f"{what}: address 0x{addr:x} is not {ISA_DRAM_ALIGN_BYTES}-byte aligned "
        f"(ISA DRAM unit)" + (f"; {hint}" if hint else "")
    )


def ue_assert_stride_dma(addr: int, chunk: int, jump: int, what: str,
                         *, length: Optional[int] = None) -> None:
    """Stride start is ISA 8-byte; transfers contain complete AXI-aligned chunks."""
    if chunk == 0:
        return
    ue_assert_isa_dram_aligned(addr, f"{what}: dram addr")
    ue_assert_axi_beat_aligned_bytes(chunk, f"{what}: stride_bytes_per_chunk")
    if jump:
        ue_assert_axi_beat_aligned_bytes(
            jump, f"{what}: stride_jump_bytes",
            hint="jump must stay beat-aligned so each row keeps the same start_off",
        )
        if length is not None:
            assert length % chunk == 0, (
                f"{what}: dma_length {length} must be a multiple of "
                f"stride_bytes_per_chunk {chunk}; partial final stride chunks "
                "are not supported"
            )


# Strided-DMA descriptor field widths (see :meth:`UnifiedEngine.ue_op_descriptor`):
# stride_bytes_per_chunk rides ``output_size`` — w[4][31:28] (low 4 bits),
# w[5][11:0], and the extension at descriptor bit 247 (w[7][23]) — 17 bits
# total. stride_jump_bytes rides ``scalar`` — w[5][31:26] (low 6) plus
# w[6][14:0] — 21 bits total. Both are range-checked before packing.
UE_STRIDE_CHUNK_MAX_BYTES = (1 << 17) - 1
UE_STRIDE_JUMP_MAX_BYTES = (1 << 21) - 1

#: Bias+scratch ceiling for the dense VAE attention path
#: (:meth:`UnifiedEngine.run_vae_attention_block`). The score matrix is
#: O(seq^2), so the footprint grows quadratically in the pixel count: ~75 MB at
#: the SD 512x512 mid-block (seq=4096) but ~1.1 GB at SDXL 1024x1024
#: (seq=16384), over half the board's 2 GB. Past this the answer is a tiled /
#: streaming-softmax attention, not a bigger allocation.
VAE_ATTENTION_MAX_FOOTPRINT_MB = 256


def ue_assert_stride_fields_fit(stride_bytes_per_chunk: int, stride_jump_bytes: int,
                                what: str, hint: str = "") -> None:
    """Assert the strided-DMA parameters fit their descriptor fields.

    These fields are masked when packed, so reject oversized values before
    descriptor construction rather than silently scattering to wrong addresses.
    """
    assert 0 <= stride_bytes_per_chunk <= UE_STRIDE_CHUNK_MAX_BYTES, (
        f"{what}: stride_bytes_per_chunk={stride_bytes_per_chunk} does not fit the "
        f"17-bit descriptor field (max {UE_STRIDE_CHUNK_MAX_BYTES}); it would be masked to "
        f"{stride_bytes_per_chunk & UE_STRIDE_CHUNK_MAX_BYTES} and silently corrupt the transfer"
        + (f"; {hint}" if hint else "")
    )
    assert 0 <= stride_jump_bytes <= UE_STRIDE_JUMP_MAX_BYTES, (
        f"{what}: stride_jump_bytes={stride_jump_bytes} does not fit the 21-bit descriptor "
        f"field (max {UE_STRIDE_JUMP_MAX_BYTES}); it would be masked to "
        f"{stride_jump_bytes & UE_STRIDE_JUMP_MAX_BYTES} and silently corrupt the transfer"
        + (f"; {hint}" if hint else "")
    )
    # The write FSM's sub-beat stride merge path is not built in current
    # boards. Chunk and jump must be whole AXI beats; the high-level memcpy
    # helpers already assert this, and descriptor builders must too.
    if UE_AXI_DATA_WIDTH_BITS is not None:
        beat = ue_axi_beat_bytes()
        if stride_bytes_per_chunk:
            assert stride_bytes_per_chunk % beat == 0, (
                f"{what}: stride_bytes_per_chunk={stride_bytes_per_chunk} is not a "
                f"multiple of the {beat}-byte AXI beat; sub-beat strides are not "
                "supported" + (f"; {hint}" if hint else "")
            )
        if stride_jump_bytes:
            assert stride_jump_bytes % beat == 0, (
                f"{what}: stride_jump_bytes={stride_jump_bytes} is not a multiple "
                f"of the {beat}-byte AXI beat; sub-beat strides are not supported"
                + (f"; {hint}" if hint else "")
            )


# LARGEST SINGLE os.write()/os.read() ON AN XDMA CHAR DEVICE.
#
# For every call the XDMA driver (Xilinx dma_ip_drivers 2020.2.2, loaded on the
# lab hosts) runs char_sgdma_map_user_buf_to_sgl(), which allocates the array
# of page pointers for the whole buffer with
#     kcalloc(pages_nr, sizeof(struct page *), GFP_KERNEL)
# That array must be PHYSICALLY CONTIGUOUS: 8 bytes per 4 KiB page. A user
# buffer is rarely page aligned, so a 64 MiB chunk spans 16,385 pages and
# needs just over 128 KiB: an order-6 allocation. The kernel treats order > 3
# as "costly": it tries a little compaction and then gives up, and write()
# returns ENOMEM -- with 100+ GB of page cache that could be reclaimed. That
# is the "Cannot allocate memory" of #1409. p2's kernel log has it for both
# failed nights (2026-11-14 13:27Z flux2_klein_4b, 11-19 12:58Z qwen3_4b):
#     python3: page allocation failure: order:6, mode:...(GFP_KERNEL|...)
#       char_sgdma_map_user_buf_to_sgl+0x72 [xdma]
#     xdma:char_sgdma_map_user_buf_to_sgl: pages OOM.
# It depends on fragmentation (Vivado, large model loads), hence intermittent.
#
# The same log has order:7 failures in xdma_init_request() (16 bytes per page
# for the request's descriptor list) on nights that passed: that allocation
# falls back to vmalloc, so it only warns.
#
# 4 MiB keeps BOTH allocations at order <= 3 (1,025 pages: 8.2 KiB -> order 2,
# and 16.4 KiB -> order 3), which the kernel does not give up on. Throughput
# is the same as with 64 MiB (measured on p2 kintex7: ~1.3 GiB/s write,
# ~0.5 GiB/s read for 4, 8, 16 and 64 MiB).
# All ENOMEM paths in the driver run before the transfer is submitted, so
# nothing reaches the card; _dma_chunked() still halves the chunk and retries
# if one is ever seen. UE_DMA_MAX_CHUNK_MB overrides the starting size.
DMA_MAX_CHUNK_BYTES = int(os.environ.get("UE_DMA_MAX_CHUNK_MB", "4")) * 1024 * 1024
if DMA_MAX_CHUNK_BYTES <= 0:
    raise ValueError("UE_DMA_MAX_CHUNK_MB must be a positive number of MiB")
# Smallest chunk an ENOMEM retry shrinks to (2 KiB page array, one page), and
# how many ENOMEMs in a row at that size before the transfer is given up.
DMA_MIN_CHUNK_BYTES = min(1024 * 1024, DMA_MAX_CHUNK_BYTES)
DMA_ENOMEM_RETRIES_AT_MIN = 5


def _dma_chunked(fd: int, address: int, total: int, xfer: Callable[[int, int], int],
                 what: str, device: str) -> int:
    """Run one large XDMA transfer as a sequence of seek + xfer(offset, length).

    xfer(offset, length) does one os.write()/os.read() of up to `length` bytes
    for buffer offset `offset` and returns the byte count. The file position
    is set before every chunk: the XDMA char device takes the card address
    from it and does NOT advance it, so relying on the implicit advance would
    put every chunk on top of the first one.

    ENOMEM (see DMA_MAX_CHUNK_BYTES) halves the chunk and retries the same
    offset, down to DMA_MIN_CHUNK_BYTES; re-sending a chunk is idempotent.
    """
    chunk = DMA_MAX_CHUNK_BYTES
    enomem_at_min = 0
    warned = False
    done = 0
    while done < total:
        want = min(chunk, total - done)
        os.lseek(fd, address + done, os.SEEK_SET)
        try:
            n = xfer(done, want)
        except OSError as e:
            if e.errno == errno.ENOMEM:
                if chunk > DMA_MIN_CHUNK_BYTES:
                    chunk = max(DMA_MIN_CHUNK_BYTES, chunk // 2)
                else:
                    enomem_at_min += 1
                    if enomem_at_min > DMA_ENOMEM_RETRIES_AT_MIN:
                        raise OSError(
                            e.errno,
                            f"{what} {device} failed after {done} of {total} bytes, "
                            f"at DRAM 0x{address + done:X}: {e.strerror} on "
                            f"{DMA_ENOMEM_RETRIES_AT_MIN + 1} tries with "
                            f"{DMA_MIN_CHUNK_BYTES} B chunks") from e
                    time.sleep(0.05 * enomem_at_min)
                if not warned:
                    print(f"{what} {device}: ENOMEM for a {want} B chunk at DRAM "
                          f"0x{address + done:X}; retrying with chunks of at most {chunk} B",
                          file=sys.stderr)
                    warned = True
                continue
            raise OSError(
                e.errno,
                f"{what} {device} failed after {done} of {total} bytes, at DRAM "
                f"0x{address + done:X} (chunk {want} B): {e.strerror}") from e
        if n <= 0:
            raise OSError(
                errno.EIO,
                f"{what} {device} moved 0 bytes at DRAM 0x{address + done:X} "
                f"with {total - done} of {total} bytes left")
        enomem_at_min = 0
        done += n
    return done

# DMA device paths (can be overridden by command-line argument)
DMA_DEVICE_H2C = "/dev/xdma0_h2c_0"
DMA_DEVICE_C2H = "/dev/xdma0_c2h_0"
DMA_DEVICE_USER = "/dev/xdma0_user"  # AXI-Lite user interface for register access

# ==========================================================================
# BYTE ORDER
# ==========================================================================
# The engine is little-endian: DRAM holds little-endian bf16/int words, and
# the H2C/C2H devices copy bytes verbatim, so DMA data must be little-endian
# on every host. The user device is different: the XDMA driver reads and
# writes registers with ioread32/iowrite32 and copies the u32 to user space,
# so pread/pwrite on it carry CPU-native words. Pack registers with
# REG32_FORMAT and DMA words with '<'.
HOST_IS_LITTLE_ENDIAN = sys.byteorder == "little"
REG32_FORMAT = "=I"


def tensor_le_uint8(tensor: torch.Tensor) -> torch.Tensor:
    """Flat little-endian uint8 view of a tensor (a swapped copy on big-endian hosts)."""
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    elem = tensor.element_size()
    if HOST_IS_LITTLE_ENDIAN or elem == 1:
        return raw
    return raw.view(-1, elem).flip(1).reshape(-1)


def tensor_le_bytes(tensor: torch.Tensor) -> bytes:
    """Little-endian bytes of a tensor, for weight bins and DMA payloads."""
    return tensor_le_uint8(tensor).numpy().tobytes()


def tensor_from_le_bytes(raw, dtype: torch.dtype) -> torch.Tensor:
    """Decode little-endian bytes (DRAM or a weight bin) into a new 1-D tensor."""
    if len(raw) == 0:
        return torch.empty(0, dtype=dtype)
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    _swap_le_inplace(data, torch.empty((), dtype=dtype).element_size(), len(data))
    return data.view(dtype)


def _swap_le_inplace(raw: torch.Tensor, elem: int, nbytes: int) -> None:
    """Convert the first nbytes of a flat uint8 tensor between LE and native order."""
    if HOST_IS_LITTLE_ENDIAN or elem == 1:
        return
    whole = (nbytes // elem) * elem
    words = raw[:whole].view(-1, elem)
    words.copy_(words.flip(1))


def dma_payload(buffer, size: int):
    """Bytes that dma_write sends for a tensor, int, ndarray or bytes-like buffer."""
    if isinstance(buffer, torch.Tensor):
        # Present contiguous tensor storage directly to write(2). This
        # avoids materialising a second, potentially hundreds-of-MiB
        # Python ``bytes`` object for every activation upload.
        # Big-endian hosts get a byte-swapped copy instead.
        return memoryview(tensor_le_uint8(buffer).numpy()).cast('B')[:size]
    if isinstance(buffer, int):
        # DRAM words are little-endian whatever the host order.
        return (buffer & ((1 << (8 * size)) - 1)).to_bytes(
            size, byteorder='little', signed=False)
    if isinstance(buffer, (bytes, bytearray)):
        # Raw bytes are already in DRAM order.
        return memoryview(buffer)[:size]
    if isinstance(buffer, np.ndarray):
        le = np.ascontiguousarray(buffer).astype(
            buffer.dtype.newbyteorder('<'), copy=False)
        return memoryview(le.reshape(-1).view(np.uint8))[:size]
    return bytes(buffer)[:size]


def dma_copy_into(buffer, data_bytes, size: int) -> None:
    """Copy bytes read from DRAM into the dma_read destination buffer."""
    if isinstance(buffer, torch.Tensor):
        # DMA is a byte-exact transfer. Copy directly into writable
        # contiguous CPU tensor storage rather than expanding every
        # uint16 into a Python tuple and constructing another tensor.
        # Large YOLO readbacks spend hundreds of milliseconds in
        # that tuple conversion despite no numerical conversion
        # being required.
        if buffer.device.type == 'cpu' and buffer.is_contiguous():
            target = buffer.detach().reshape(-1).view(torch.uint8)
            take = min(len(data_bytes), target.numel(), size)
            memoryview(target.numpy())[:take] = data_bytes[:take]
            _swap_le_inplace(target, buffer.element_size(), take)
        else:
            # ``reshape(-1)`` may allocate for a non-contiguous
            # destination, in which case copying into that reshape
            # would silently leave ``buffer`` unchanged. Stage the
            # raw bytes in a contiguous CPU tensor and copy the
            # logical tensor back instead. Initialising from the
            # destination also preserves bytes beyond a short read.
            staged = buffer.detach().cpu().contiguous()
            target = staged.reshape(-1).view(torch.uint8)
            take = min(len(data_bytes), target.numel(), size)
            memoryview(target.numpy())[:take] = data_bytes[:take]
            _swap_le_inplace(target, staged.element_size(), take)
            with torch.no_grad():
                buffer.copy_(staged.to(buffer.device))
    elif hasattr(buffer, '__setitem__'):
        # For other buffer types, copy bytes directly
        buffer[:len(data_bytes)] = data_bytes


# ==========================================================================
# ONE PROCESS PER BOARD
# ==========================================================================
# Two runs on one FPGA do not fail cleanly -- they interleave DMA and AXI-Lite
# writes and corrupt each other's results, which reads downstream as a flaky
# test rather than as contention. The CI workflow has always taken an flock,
# but it did so in bash around the whole step, so anything started by hand
# (a model script, a bare user_hw_test.py) walked straight past it.
#
# This claims the board here instead, at the point every caller goes through.
# It is advisory at the OS level -- `dd` on the char device still wins -- but
# nothing in this repo reaches the hardware without passing through
# set_dma_device() or read_hardware_info(), so in practice it is complete.
#
# The lock is keyed on the DEVICE (xdma0 vs xdma1), not the host: one machine
# can carry two independent boards and they should run concurrently.
#
# flock is deliberate: the kernel drops it when the holder dies, so a crashed
# run never leaves a stale lock behind. Nothing needs cleaning up by hand.
#
# A busy board WAITS rather than failing on contact. CI has an hour of synthesis
# already sunk by the time it gets here, so dying because someone opened a shell
# on the board wastes far more than the wait does. Ten minutes, then it gives up
# loudly -- long enough to ride out a normal test run, short enough that a
# forgotten python REPL does not hold a lab host all afternoon. Set
# UE_DEVICE_LOCK_WAIT=0 to fail immediately instead.
DEVICE_LOCK_DIR = "/tmp"
DEVICE_LOCK_DISABLE_ENV = "UE_ALLOW_SHARED_DEVICE"
# Per-board marker exported to child processes; see claim_dma_device().
DEVICE_LOCK_INHERIT_ENV_PREFIX = "UE_DEVICE_LOCK_HELD_"
DEVICE_LOCK_WAIT_ENV = "UE_DEVICE_LOCK_WAIT"
DEVICE_LOCK_WAIT_SECONDS = 600.0      # 10 minutes

_DEVICE_LOCK_FD: Optional[int] = None
_DEVICE_LOCK_NAME: Optional[str] = None
_DMA_DEVICE_NAME: Optional[str] = None


def _device_lock_path(device_name: str) -> str:
    return os.path.join(DEVICE_LOCK_DIR, f"pcie_dev_{device_name}.lock")


def _current_device_name() -> str:
    """Return the logical device name used to configure the DMA paths."""
    if _DMA_DEVICE_NAME is not None:
        return _DMA_DEVICE_NAME
    base = os.path.basename(DMA_DEVICE_USER)
    return base[:-len("_user")] if base.endswith("_user") else base


def _device_lock_inherit_env(device_name: str) -> str:
    return f"{DEVICE_LOCK_INHERIT_ENV_PREFIX}{device_name}"


def _inherited_device_lock_holder(device_name: str) -> Optional[int]:
    """PID of a LIVE ancestor holding ``device_name``, from the environment.

    A test harness claims the board, then runs each model as a subprocess on
    that same board (model_auto_test.py poisons DRAM, then Popen()s the model
    with the same --dev). flock is per open file description, so the child does
    not inherit the parent's lock -- it opens the file itself and blocks on it.
    The whole process tree then waits for a lock its own parent will never drop:
    nightly run 36846050434 sat 600s on "xdma1 is busy (pid=... user=github
    cmd=model_auto_test.py --dev xdma1 --verbose)" -- its own harness -- and
    failed at the first model.

    So the claim is recorded in the environment, which subprocess DOES pass on,
    and a descendant treats the board as already held rather than fighting for
    it. The PID is checked for liveness so a stale variable in an exported
    environment cannot wave a later, unrelated process through.
    """
    raw = os.environ.get(_device_lock_inherit_env(device_name))
    if not raw:
        return None
    try:
        pid = int(raw)
    except ValueError:
        return None
    try:
        os.kill(pid, 0)          # liveness only; signal 0 delivers nothing
    except ProcessLookupError:
        return None
    except PermissionError:
        return pid               # alive, owned by another user
    return pid


def release_dma_device() -> None:
    """Drop the board lock, if this process holds one."""
    global _DEVICE_LOCK_FD, _DEVICE_LOCK_NAME
    if _DEVICE_LOCK_FD is not None:
        try:
            fcntl.flock(_DEVICE_LOCK_FD, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(_DEVICE_LOCK_FD)
        except OSError:
            pass
    if _DEVICE_LOCK_NAME is not None:
        # Only clear the marker we set ourselves: a descendant that releases
        # must not convince its siblings the board is free while the ancestor
        # still holds the flock.
        env = _device_lock_inherit_env(_DEVICE_LOCK_NAME)
        if os.environ.get(env) == str(os.getpid()):
            os.environ.pop(env, None)
    _DEVICE_LOCK_FD = None
    _DEVICE_LOCK_NAME = None


def claim_dma_device(device_name: Optional[str] = None,
                     wait_seconds: Optional[float] = None) -> None:
    """Take the exclusive lock on ``device_name``, waiting if it is busy.

    Waits up to ``wait_seconds`` (default :data:`DEVICE_LOCK_WAIT_SECONDS`, or
    ``UE_DEVICE_LOCK_WAIT``) and raises naming the holder if the board is still
    busy at the deadline. Pass 0 to fail on contact.

    Idempotent for the board already held, so the many call sites that
    re-enter set_dma_device()/read_hardware_info() cost nothing. Switching
    boards releases the previous one.

    Set ``UE_ALLOW_SHARED_DEVICE=1`` to bypass -- for deliberately running two
    processes against one board, which is a debugging move, not a normal one.
    """
    global _DEVICE_LOCK_FD, _DEVICE_LOCK_NAME
    if os.environ.get(DEVICE_LOCK_DISABLE_ENV):
        return
    if device_name is None:
        device_name = _current_device_name()
    if _DEVICE_LOCK_NAME == device_name and _DEVICE_LOCK_FD is not None:
        return
    if _DEVICE_LOCK_NAME is not None:
        release_dma_device()
    holder_pid = _inherited_device_lock_holder(device_name)
    if holder_pid is not None:
        # An ancestor in this process tree already owns the board. Taking the
        # flock here would deadlock against it (see
        # _inherited_device_lock_holder); the tree holds ONE claim and the
        # harness is responsible for not running two of its own children on the
        # board at once, which it already guarantees by running them in series.
        print(f"[device-lock] {device_name} already held by this process tree "
              f"(pid {holder_pid}); continuing without a second claim",
              flush=True)
        return

    path = _device_lock_path(device_name)

    def _refusal(board: str, waited: float, holder: str, lock: str) -> str:
        return (f"{board} is still in use after waiting {waited:.0f}s"
                + (f" -- {holder}" if holder else "")
                + f".\n  Two processes on one board corrupt each other's "
                f"DMA, so this run stops rather than sharing it.\n"
                f"  Wait for that run to finish, or pick the other board "
                f"with --dev.\n"
                f"  Lock: {lock}  ({DEVICE_LOCK_WAIT_ENV}=<seconds> to "
                f"change the wait, 0 to fail on contact; "
                f"{DEVICE_LOCK_DISABLE_ENV}=1 only if you truly want them "
                f"to share)")

    # The lock every process on the host takes for this board, rescans
    # included (pcie_lock.py): same file, protocol and holder annotation.
    fd = pcie_lock.acquire(device_name, wait_seconds, _refusal, path)
    _DEVICE_LOCK_FD = fd
    _DEVICE_LOCK_NAME = device_name
    # Children inherit os.environ through subprocess, so this is what lets a
    # harness hand the board to the model processes it spawns.
    os.environ[_device_lock_inherit_env(device_name)] = str(os.getpid())


def _resolve_efinix_dma_device(device_name: str) -> str:
    dma_device = os.environ.get("EFINIX_DMA_DEVICE")
    if dma_device is not None:
        if not (dma_device.startswith("pcie_dma") and dma_device[8:].isdigit()):
            raise ValueError(f"Invalid EFINIX_DMA_DEVICE: {dma_device!r}")
        return dma_device

    default_bdfs = {"efinix": "0000:02:00.0", "efinix_m2": "0000:81:00.0"}
    pcie_bdf = os.environ.get("EFINIX_PCIE_BDF", default_bdfs[device_name])
    edma_class = "/sys/class/edma"
    if os.path.isdir(edma_class):
        for entry in os.listdir(edma_class):
            if not (entry.startswith("pcie_dma") and entry.endswith("_user")):
                continue
            device_path = os.path.realpath(os.path.join(edma_class, entry, "device"))
            if os.path.basename(device_path) == pcie_bdf:
                return entry.removesuffix("_user")
    raise RuntimeError(f"No pcie_dma device is mapped to Efinix PCIe BDF {pcie_bdf}")


def set_dma_device(device_name: str, base_addr: Optional[int] = None) -> None:
    """Set DMA device paths and an optional AXI-Lite base address.

    Also rebinds the names in any module that imported them by value
    (``from user_dma_core import DMA_DEVICE_H2C``), so callers that took the
    pre-set_dma_device snapshot still see the right device. Without this,
    models split across xdma0/xdma1 — methods on UnifiedEngine read the live
    module global (correct), while bare references in the model file read the
    stale import snapshot (wrong).
    """
    import sys as _sys
    global DMA_DEVICE_H2C, DMA_DEVICE_C2H, DMA_DEVICE_USER, UE_0_BASE_ADDR
    global _DMA_DEVICE_NAME
    global CLOCK_CYCLE_TIME_NS, HW_INFO_RAW
    old_identity = (DMA_DEVICE_USER, UE_0_BASE_ADDR)
    old_h2c, old_c2h, old_user = DMA_DEVICE_H2C, DMA_DEVICE_C2H, DMA_DEVICE_USER
    if device_name in ("efinix", "efinix_m2"):
        dma_device = _resolve_efinix_dma_device(device_name)
        DMA_DEVICE_H2C = f"/dev/{dma_device}_htc_0"
        DMA_DEVICE_C2H = f"/dev/{dma_device}_cth_0"
        DMA_DEVICE_USER = f"/dev/{dma_device}_user"
        UE_0_BASE_ADDR = 0x00000000 if base_addr is None else int(base_addr)
    else:
        DMA_DEVICE_H2C = f"/dev/{device_name}_h2c_0"
        DMA_DEVICE_C2H = f"/dev/{device_name}_c2h_0"
        DMA_DEVICE_USER = f"/dev/{device_name}_user"
        if base_addr is not None:
            UE_0_BASE_ADDR = int(base_addr)
    if old_identity != (DMA_DEVICE_USER, UE_0_BASE_ADDR):
        CLOCK_CYCLE_TIME_NS = None
        HW_INFO_RAW = None
    _DMA_DEVICE_NAME = device_name
    # Claim the board before probing. A real selection must discover depth
    # even when the caller supplies an explicit clock period to UnifiedEngine.
    claim_dma_device()
    if os.path.exists(DMA_DEVICE_USER):
        _apply_sram_size(read_hardware_info().sram_size_code)
    else:
        _apply_sram_size(0)
    for _mod in list(_sys.modules.values()):
        if _mod is None or _mod is _sys.modules[__name__]:
            continue
        # Probe via __dict__ to avoid triggering lazy ``__getattr__`` hooks (e.g.
        # transformers.models.* prints a deprecation warning for any name access).
        _md = getattr(_mod, "__dict__", None)
        if _md is None:
            continue
        for _name, _old, _new in (("DMA_DEVICE_H2C", old_h2c, DMA_DEVICE_H2C),
                                  ("DMA_DEVICE_C2H", old_c2h, DMA_DEVICE_C2H),
                                  ("DMA_DEVICE_USER", old_user, DMA_DEVICE_USER)):
            if _md.get(_name) == _old:
                try:
                    setattr(_mod, _name, _new)
                except Exception:
                    pass


_DRAM_OVERRIDE_ANNOUNCED = False


def _dram_size_override_code() -> Optional[int]:
    """Decode ``UE_FORCE_DRAM_SIZE_GB`` into a HW_INFO DRAM size code.

    Escape hatch for boards whose bitstream reports a stale DRAM size in
    HW_INFO. The register stays the default source; this only applies when the
    environment variable is set, and it does not widen the 32-bit DMA address.
    """
    value = os.environ.get("UE_FORCE_DRAM_SIZE_GB")
    if value is None or value == "":
        return None
    gib = int(value, 0)
    code = 0
    encoded = 2
    while encoded < gib and code < 7:
        encoded *= 2
        code += 1
    if encoded != gib:
        raise RuntimeError(
            f"UE_FORCE_DRAM_SIZE_GB={value!r} is not an encodable DRAM size "
            f"(must be 2, 4, 8, ... up to 256 GiB)"
        )
    return code


def read_hardware_info() -> HardwareInfo:
    """Read and decode the Andromeda hardware-info register."""
    global _DRAM_OVERRIDE_ANNOUNCED
    # Every entry point reads HW_INFO before it does anything else, so this is
    # the backstop for callers that never called set_dma_device().
    claim_dma_device()
    fd = os.open(DMA_DEVICE_USER, os.O_RDONLY)
    try:
        offset = UE_0_BASE_ADDR + UE_HW_INFO_ADDR - AXI_LITE_TRANSLATION_OFFSET
        raw = os.pread(fd, 4, offset)
    finally:
        os.close(fd)
    if len(raw) != 4:
        raise OSError(f"Short read from {DMA_DEVICE_USER} HW_INFO register: expected 4 bytes, got {len(raw)}")
    raw_value = struct.unpack(REG32_FORMAT, raw)[0]
    override_code = _dram_size_override_code()
    if override_code is not None:
        patched = (raw_value & ~(0x7 << 26)) | (override_code << 26)
        if patched != raw_value and not _DRAM_OVERRIDE_ANNOUNCED:
            print(f"WARNING: UE_FORCE_DRAM_SIZE_GB overrides HW_INFO DRAM size: "
                  f"0x{raw_value:08x} -> 0x{patched:08x} ({2 << override_code} GiB)")
            _DRAM_OVERRIDE_ANNOUNCED = True
        raw_value = patched
    return decode_hardware_info(raw_value)


def configured_hardware_info() -> HardwareInfo:
    """Return the last register-derived HW_INFO, failing if no read succeeded."""
    if HW_INFO_RAW is None:
        raise RuntimeError("HW_INFO register has not been read successfully")
    return decode_hardware_info(HW_INFO_RAW)


def hardware_info_summary() -> str:
    """Format the last successfully read HW_INFO value for logs and summaries."""
    return format_hardware_info(configured_hardware_info())


def read_core_clock_frequency_hz() -> float:
    """Compatibility helper returning the clock decoded from HW_INFO."""
    return read_hardware_info().frequency_hz


def configure_clock_from_hardware() -> float:
    """Read HW_INFO and configure timing, topology, and AXI calculations."""
    return _apply_hardware_info(read_hardware_info())

# Constants
# Captured decoder instruction line size (matches Vitis ``decoder_inst_t`` / ``INSTRUCTION_SIZE_BYTES``).
INSTRUCTION_SIZE_BYTES = 32
UE_FMAX_CONTEXT_SIZE = 64
SCALE_BRAM_ELEMENTS = 8192
# Quantizer output scales use a separate narrow-write QBRAM (10-bit address).
QBRAM_ELEMENTS = 1024
# GroupNorm live-accumulator budget in URAM lines (see plan_group_norm): the
# stats pass keeps 2 slot-blocks in URAM_A and 3 in URAM_B, so 1024 lines per
# block clears both 4096-line banks with room to spare.
GROUP_NORM_SLOT_LINES = 1024
# Max bf16 additions any GroupNorm accumulator absorbs before being flushed to
# DRAM and re-zeroed; the host finishes the sum in float64. Accumulation error
# grows like sqrt(depth), so this caps it regardless of tensor size.
GROUP_NORM_MAX_ACC_DEPTH = 32
SCALE_BRAM_SIZE_BYTES = SCALE_BRAM_ELEMENTS * 2
BIAS_BRAM_ELEMENTS = 8192
BIAS_BRAM_SIZE_BYTES = BIAS_BRAM_ELEMENTS * 2
DRAM_START_ADDR = 0x80000000 # 0 GB
DRAM_ACTIVATION_ADDR = 0xB0000000 # 512 MB reserved for intermediate results
DRAM_INSTRUCTION_ADDR = 0xD0000000  # 256*3 MB reserved for instructions

# UE DRAM / instruction fields use a 35-bit word address = byte address >> 3 (see andromeda.c, decoder inst words).
UE_WORD_ADDR_BITS = 35
UE_WORD_ADDR_MASK = (1 << UE_WORD_ADDR_BITS) - 1


def ue_35bit_addr_shifter(byte_addr: int) -> int:
    """Byte address to 35-bit UE word address (same as ``byte_addr >> 3`` in hardware)."""
    return (int(byte_addr) >> 3) & UE_WORD_ADDR_MASK


# URAM size in bytes
URAM_START_ADDR = 0x000
URAM_HALFWAY_ADDR = URAM_ROWS // 2
URAM_END_ADDR = URAM_ROWS - 1
URAM_HALF_WAY_SIZE = URAM_HALFWAY_ADDR * UE_ROW_BYTES
URAM_0XF00_SIZE = (URAM_ROWS * 15 // 16) * UE_ROW_BYTES
URAM_NEAR_FULL_ADDR = URAM_END_ADDR
URAM_NEAR_FULL_SIZE = URAM_NEAR_FULL_ADDR * UE_VECTOR_SIZE * 2
URAM_HALF_ELEMENTS = URAM_HALFWAY_ADDR * UE_VECTOR_SIZE
URAM_NEAR_FULL_ELEMENTS = URAM_NEAR_FULL_ADDR * UE_VECTOR_SIZE
URAM_FULL_ELEMENTS = URAM_ROWS * UE_VECTOR_SIZE
# Near-full element count of the physical bank, independent of half_uram_size.
# Tests draw random payloads at this size and slice them to
# URAM_NEAR_FULL_ELEMENTS, so a half-URAM run consumes the same RNG stream as a
# full run and the HW-test SNR comparison sees identical inputs.
URAM_HW_NEAR_FULL_ELEMENTS = (engine_config.URAM_HW_ROWS - 1) * UE_VECTOR_SIZE


def _apply_sram_size(reported_code: int) -> None:
    hw_rows = 2048 if _DMA_DEVICE_NAME in ("efinix", "efinix_m2") and UE_VECTOR_SIZE == 128 else 4096
    size_code = max(reported_code, engine_config.requested_sram_size_code())
    rows = hw_rows >> size_code
    if (rows, hw_rows) != (URAM_ROWS, engine_config.URAM_HW_ROWS):
        _configure_uram_geometry(rows, hw_rows)


def ue_dot_z_rows() -> int:
    """Largest B tile that fits both the bank and the 12-bit dot-product span."""
    if URAM_BANK_BYTES < URAM_B_BASE:
        # Reduced-depth RTL discards a trailing DMA flush at the bank boundary.
        # With a full bitstream in emulation the flush lands in the unused half.
        return min(0xfff, URAM_ROWS)
    return min(0xfff, URAM_NEAR_FULL_ELEMENTS // UE_VECTOR_SIZE)


def _configure_uram_geometry(rows: int, hw_rows: int = None) -> None:
    """Apply board-specific activation-RAM capacity and refresh imported globals.

    ``rows`` is the usable depth per bank and ``hw_rows`` sets the bank address stride.
    """
    global URAM_ROWS, URAM_BANK_BYTES, URAM_B_BASE
    global URAM_HALFWAY_ADDR, URAM_END_ADDR, URAM_HALF_WAY_SIZE, URAM_0XF00_SIZE
    global URAM_NEAR_FULL_ADDR, URAM_NEAR_FULL_SIZE
    global URAM_HALF_ELEMENTS, URAM_NEAR_FULL_ELEMENTS, URAM_FULL_ELEMENTS
    global URAM_HW_NEAR_FULL_ELEMENTS

    names = (
        "URAM_ROWS", "URAM_BANK_BYTES", "URAM_B_BASE", "URAM_HALFWAY_ADDR",
        "URAM_END_ADDR", "URAM_HALF_WAY_SIZE", "URAM_0XF00_SIZE",
        "URAM_NEAR_FULL_ADDR", "URAM_NEAR_FULL_SIZE", "URAM_HALF_ELEMENTS",
        "URAM_NEAR_FULL_ELEMENTS", "URAM_FULL_ELEMENTS", "URAM_HW_NEAR_FULL_ELEMENTS",
    )
    old_values = {name: globals()[name] for name in names}

    hw_rows = rows if hw_rows is None else hw_rows
    engine_config.configure_uram_rows(rows, hw_rows)
    if rows != hw_rows:
        print(f"Activation SRAM: driver uses {rows} of {hw_rows} rows per URAM bank "
              f"({rows * UE_ROW_BYTES // 1024} KiB of {hw_rows * UE_ROW_BYTES // 1024} KiB)")
    URAM_HW_NEAR_FULL_ELEMENTS = (hw_rows - 1) * UE_VECTOR_SIZE
    URAM_ROWS = engine_config.URAM_ROWS
    URAM_BANK_BYTES = engine_config.URAM_BANK_BYTES
    URAM_B_BASE = engine_config.URAM_B_BASE
    URAM_HALFWAY_ADDR = rows // 2
    URAM_END_ADDR = rows - 1
    URAM_HALF_WAY_SIZE = URAM_HALFWAY_ADDR * UE_ROW_BYTES
    URAM_0XF00_SIZE = (rows * 15 // 16) * UE_ROW_BYTES
    URAM_NEAR_FULL_ADDR = URAM_END_ADDR
    URAM_NEAR_FULL_SIZE = URAM_NEAR_FULL_ADDR * UE_ROW_BYTES
    URAM_HALF_ELEMENTS = URAM_HALFWAY_ADDR * UE_VECTOR_SIZE
    URAM_NEAR_FULL_ELEMENTS = URAM_NEAR_FULL_ADDR * UE_VECTOR_SIZE
    URAM_FULL_ELEMENTS = rows * UE_VECTOR_SIZE

    new_values = {name: globals()[name] for name in names}
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace is None:
            continue
        for name in names:
            if namespace.get(name) == old_values[name]:
                namespace[name] = new_values[name]

    engine_cls = globals().get("UnifiedEngine")
    if engine_cls is not None:
        engine_cls.ELTWISE_DYN_CHUNK_LOG2 = URAM_NEAR_FULL_ELEMENTS.bit_length() - 1
        engine_cls.ELTWISE_DYN_CHUNK_ELEMS = 1 << engine_cls.ELTWISE_DYN_CHUNK_LOG2
        engine_cls.ELTWISE_DYN_CHUNK_ROWS = engine_cls.ELTWISE_DYN_CHUNK_ELEMS // UE_VECTOR_SIZE
        engine_cls.ELTWISE_DYN_CHUNK_BYTES = engine_cls.ELTWISE_DYN_CHUNK_ELEMS * 2


# Apply the offline SRAM selection at import. Some entry points skip
# set_dma_device(), and those would otherwise run with the full URAM.
_apply_sram_size(0)
# Mode definitions
class UE_MODE(IntEnum):
    DOT_PRODUCT = 0
    EXP = 1
    ELTWISE_MUL = 2
    MAXPOOL = 3   # HW opcode 3 (was ROPE, a SW-only constant that never reached HDL)
    ROPE = 3      # legacy alias — RoPE is SW-composed from ELTWISE_MUL/ADD, not a HW mode
    ELTWISE_ADD = 4
    RMS = 5
    MUL_BROADCAST = 6
    BF16_DOT_PRODUCT = 7
    URAM_DRAM_WRITEBACK = 8
    QUANTIZE = 9
    ADD_BROADCAST = 10
    ADD_REDUCE = 11
    DEQUANTIZE = 12
    ELTWISE_SUB = 13
    CONV2D = 14   # 4'hE — native FLOAT16 or quantized weights, sliding-window walker
    MEMCPY_FROM_DRAM = 15

class TYPE(IntEnum):
    FLOAT16 = 4  # Host-only native CONV type; lowered to wire 0 with CTRL[30]=1, CTRL[29]=0.
    # Adaptive block-scale formats. For IF4/IF8 the INT vs FP variant is
    # encoded in the sign bit of each block's 16-bit scale: negative scale ->
    # INT path, positive scale -> FP path. The hardware always uses |scale|
    # as the effective multiplier.
    INT2 = 0  # ternary: 00=0, 01=+1, 11=-1; 10 reserved
    IF8 = 1   # 8-bit: sign=1 -> INT8, sign=0 -> FP8 E4M3
    # TQ4 (TurboQuant 4-bit): 4-bit index into a 16-entry programmable 16-bit
    # codebook latched from URAM-B[0] at dma_start.
    #
    # Hardware constraint: per-block scales must be POSITIVE. Unlike
    # IF4/IF8 where the scale sign bit selects the FP-vs-INT variant, for
    # TQ4 the same sign bit (``quant_datatype``) gates which data path the
    # 4-bit nibble takes inside compute_unit.vhdl. Only the
    # ``quant_datatype = '0'`` branch routes the nibble into ``fp_data``,
    # which is what feeds ``tq4_to_bf19``. Under a negative scale the
    # nibble is steered into the INT4 path and the codebook lookup reads
    # entry 0 for every element, so callers must keep the scale sign
    # bit clear.
    TQ4 = 2   # 4-bit: codebook[idx] * scale (scale must be positive)
    IF4 = 3   # 4-bit: sign=1 -> INT4, sign=0 -> FP4 E2M1

def ue_weight_bits(data_type: TYPE) -> int:
    """Packed weight width; numeric format IDs match the two-bit RTL field."""
    try:
        return {TYPE.INT2: 2, TYPE.IF4: 4, TYPE.TQ4: 4, TYPE.IF8: 8}[TYPE(data_type)]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Unsupported weight data type {data_type!r}") from exc


def ue_weight_bytes(element_count: int, data_type: TYPE) -> int:
    """Exact packed byte count, rejecting incomplete bytes and unsupported INT2 builds."""
    if data_type == TYPE.INT2 and UE_VECTOR_SIZE != INT2_VECTOR_SIZE:
        raise ValueError("INT2 requires a 128-lane bitstream (ANDROMEDA_VECTOR_SIZE=128)")
    bits = ue_weight_bits(data_type)
    if element_count < 0 or (element_count * bits) % 8:
        raise ValueError("Packed weight element count must occupy complete bytes")
    return element_count * bits // 8


class URAM_SECTION(IntEnum):
    URAM_A = 0
    URAM_B = 1

class URAM_WRITE_SRC(IntEnum):
    URAM_WRITE_BACK = 0
    URAM_DRAM = 1
    URAM_MICROBLAZE = 2
    URAM_WB_DISABLE = 3

class LALU_MODE(IntEnum):
    BYPASS = 0
    ACT = 1
    ACT_NO_X = 2
    MODE_RECIP = 3
    MODE_RSQRT = 4
    CLAMP = 5       # max(a, min(x, b))
    LOG = 6         # log(max(a, min(x, b)))

# LALU activation hyperparameters (bf16 values for UE_LALU_HYPERPARAMETERS register)
# Activation function (a+x)*sigmoid(-bx)
# gelu: x*sigmoid(1.702x)
# Set ACT
LALU_ACT_GELU_A = 0x0000
LALU_ACT_GELU_B = 0xbfd9   # -1.702
# silu: x*sigmoid(x)
# Set ACT
LALU_ACT_SILU_A = 0x0000
LALU_ACT_SILU_B = 0xbf80   # -1.0 in bf16
# sigmoid: sigmoid(x)
# Set ACT_NO_X
LALU_ACT_SIGMOID_A = 0x3f80  # 1.0 in bf16
LALU_ACT_SIGMOID_B = 0xbf80  # -1.0 in bf16
# clamp(x, 0, +inf) — equivalent to ReLU
LALU_CLAMP_RELU_A = 0x0000   # 0.0 in bf16
LALU_CLAMP_RELU_B = 0x7f80   # +inf in bf16
# log(clamp(x, 1e-3, +inf)) — keeps argument strictly positive
LALU_LOG_A = 0x3a83          # ~1e-3 in bf16
LALU_LOG_B = 0x7f80          # +inf in bf16

class MEMCPY_TYPE(IntEnum):
    URAM = 0
    BRAM = 1
    BIAS_BRAM = 2
    SCALE_BRAM = 3
class BROADCAST_MODE(IntEnum):
    LALU_RESULT = 0
    LALU_RESULT_NEGATE = 1
    FMAX_NEGATE = 2
    SCALAR_IN_REG = 3

# Writeback padding constants
WB_PADDING_ZERO = 0     # 0x0000
WB_PADDING_NEG_INF = 1  # 0xFF80

# ISA instruction type constants (matching queue_state_module.sv / andromeda.c)
INSTRUCTION_UE_OP = 0x0
INSTRUCTION_JUMP = 0x1
INSTRUCTION_REG_ALU_PREFETCH = 0x2
INSTRUCTION_FLAG = 0x4
INSTRUCTION_UE_PBI = 0x5
INSTRUCTION_PBI_SET_PREFETCH = 0x6
INSTRUCTION_REG_ALU_NONPREFETCH = 0x7
INSTRUCTION_SWI = 0x8
INSTRUCTION_HALT = 0x9
INSTRUCTION_NOP = 0xA
INSTRUCTION_PBI_SET_NONPREFETCH = 0xB
INSTRUCTION_CONFIG = 0xC

CONFIG_SUBTYPE_CONV = 0x0
CONV_GEOMETRY_LIVE_CSR = "live-csr-v1"
CONV_GEOMETRY_QUEUE_CONFIG = "queue-config-v1"

# Compatibility aliases for existing compiler call sites.
INSTRUCTION_REG_ALU = INSTRUCTION_REG_ALU_PREFETCH
INSTRUCTION_PBI_SET = INSTRUCTION_PBI_SET_PREFETCH

# PBI mode constants (match queue_state_module.sv)
PBI_MODE_INIT = 0
PBI_MODE_INC  = 1
PBI_MODE_REG  = 2

class PBI_FIELD(IntEnum):
    """Field selector for PBI_MODE_REG (pbi_field_select, inst_descriptor[23:20]).
    Matches the next_* assigns in queue_state_module.sv."""
    DRAM_ADDR            = 0  # next_dram_addr              [31:0]  — bits [31:0]   of pointer row
    DMA_LENGTH           = 1  # next_dma_length             [31:0]  — bits [63:32]
    OUTPUT_SIZE          = 2  # next_output_size            [16:0]  — bits [80:64]
    URAM_ROW_SIZE        = 3  # next_uram_row_size          [11:0]  — bits [92:81]
    URAM_START_ADDR_Y    = 4  # next_uram_start_addr_y      [11:0]  — bits [104:93]
    URAM_START_ADDR_Z    = 5  # next_uram_start_addr_z      [11:0]  — bits [116:105]
    URAM_WRITEB_ADDR     = 6  # next_uram_writeb_addr       [11:0]  — bits [128:117]
    URAM_ROW_SIZE_Z      = 7  # next_uram_row_size_z        [11:0]  — bits [140:129]
    URAM_MEMCPY_DST_ADDR = 8  # next_uram_memcpy_dst_addr   [11:0]  — bits [152:141]
    FMX_CONTEXT          = 9  # next_fmx_context            [5:0]   — bits [158:153]
    URAM_ROW_STRIDE_Z    = 10 # next_uram_row_stride_z_pbi  [11:0]  — bits [170:159]; delta=inst_uram_row_stride_z
    LALU_SCALAR_OR_STRIDE_JUMP = 11 # shared descriptor/PBI field; interpretation follows UE mode
    LALU_SCALAR          = 11 # arithmetic interpretation; delta=inst_lalu_scalar
    STRIDE_JUMP          = 11 # memcpy/writeback interpretation

# FLAG instruction mode constants
FLAG_MODE_SET         = 0  # Assert this engine's flag (signal busy)
FLAG_MODE_CLEAR       = 1  # De-assert this engine's flag (signal done)
FLAG_MODE_CHECK_SET   = 2  # Spin-wait until target engine's flag is 1
FLAG_MODE_CHECK_CLEAR = 3  # Spin-wait until target engine's flag is 0
FLAG_MODE_CHECK       = FLAG_MODE_CHECK_SET  # legacy alias

# JUMP mode constants (match queue_state_module.sv / andromeda.c)
JUMP_MODE_ABSOLUTE = 0
JUMP_MODE_REG_ABS  = 1  # unconditional absolute jump to regfile_rdata2 (rst_reg_idx)
JUMP_MODE_JNZ = 2  # absolute if reg != 0
JUMP_MODE_JZ = 3   # absolute if reg == 0
JUMP_MODE_RELATIVE = 4  # inst cache read ptr -= immediate[9:0]
JUMP_MODE_RELA_JNZ = 5
JUMP_MODE_RELA_JZ = 6
JUMP_MODE_REG_RELA = 7  # unconditional relative jump: read ptr -= regfile_rdata2[9:0]

# Register ALU sub-modes (isa_mode[3:0]; queue_state_module.sv ALU_MODE_*)
ALU_MODE_INC     = 0   # dst = src + 1
ALU_MODE_DEC     = 1   # dst = src - 1
ALU_MODE_ADD_REG = 2   # dst = src1 + src2
ALU_MODE_ADD_IMM = 3   # dst = src + immediate
ALU_MODE_SET     = 4   # dst = immediate
ALU_MODE_MIN     = 5   # dst = min(src1, src2), unsigned
ALU_MODE_SUB     = 6   # dst = src1 - src2
# 7, 8: reserved (former single-cycle MUL16_REG / MUL16_IMM; removed from RTL)
ALU_MODE_SHR       = 9   # dst = signed(src) >>> imm[4:0], arithmetic right shift
ALU_MODE_SHL       = 10  # dst = src << imm[4:0], logical left shift
ALU_MODE_MUL32_REG = 11  # dst = (src * rst)[31:0], pipelined 3-cycle (int_mult_pipe)
ALU_MODE_MUL32_IMM = 12  # dst = (src * imm[15:0])[31:0], pipelined 3-cycle; imm zero-extended from 16 bits
ALU_MODE_DIV_REG   = 13  # dst = src / rst, sequential 32-cycle (int_divider)
ALU_MODE_MUL_SHL   = 14  # dst = ((src * rst)[31:0]) << imm[4:0], fused mul+shift (int_mult_pipe)
ALU_MODE_MUL_SHR   = 15  # dst = ((src * rst)[31:0]) >> imm[4:0], fused mul+shift (int_mult_pipe)
ALU_MODE_MUL_IMM   = ALU_MODE_MUL32_IMM  # alias: reg×imm multiply targets MUL32_IMM (matches queue_state_module.sv)

# Register file indices
REGFILE_R0_ZERO = 0       # Zero register (always 0)
REGFILE_R1_LOOP = 1       # Loop counter
REGFILE_R2_DRAM_ADDR = 2  # DRAM address register
REGFILE_R3_RES = 3        # Result register

# Decoder instruction capture constants
MAX_DECODER_INSTRUCTIONS = 768 * 1024 * 1024 // 32

def _inst_desc_bits(w: list, lo: int, hi: int) -> int:
    """inst_descriptor[hi:lo] inclusive (Verilog indices), from eight LE words (queue_state_module.sv)."""
    val = 0
    for b in range(lo, hi + 1):
        val |= ((w[b // 32] >> (b % 32)) & 1) << (b - lo)
    return val


class Instructions:
    """
    256-bit instruction descriptor (32 bytes); layout matches Vivado/hdl/queue_state_module.sv
    inst_descriptor[255:0] (w[k] = [32k+31 : 32k], LE words).
    """
    def __init__(self):
        # 8 words of 32 bits each = 256 bits = 32 bytes
        self.words = [0] * 8

    def get_bytes(self) -> bytes:
        """Convert instruction to bytes (32 bytes total)"""
        result = bytearray(32)
        for i in range(8):
            # Pack each 32-bit word as little-endian
            word_bytes = struct.pack('<I', self.words[i] & 0xFFFFFFFF)
            result[i*4:(i+1)*4] = word_bytes
        return bytes(result)

    def __repr__(self):
        return f"Instructions(words=[{', '.join(f'0x{w:08X}' for w in self.words)}])"


def validate_conv2d_geometry_words(
        words: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Validate raw ``UE_CONV_*`` words in GEOM/CTRL/STRIDE/PIXSTEP order."""
    if len(words) != 4:
        raise ValueError(f"expected four CONV geometry words, got {len(words)}")
    geom, ctrl, stride, pixstep = (int(value) for value in words)
    if any(value < 0 or value > 0xFFFFFFFF
           for value in (geom, ctrl, stride, pixstep)):
        raise ValueError("CONV geometry words must be unsigned 32-bit values")
    out_w = geom & 0xFFF
    out_h = (geom >> 12) & 0xFFF
    geom_hi = (geom >> 24) & 0xFF
    kernel_w = ctrl & 0xF
    kernel_h = (ctrl >> 4) & 0xF
    count = (ctrl >> 8) & 0xFFFF
    gather = bool(ctrl & (1 << 31))
    row_stride = stride & 0xFFF
    col_stride = (stride >> 12) & 0xFFF
    pix_col_step = pixstep & 0xFFF
    pix_row_step = (pixstep >> 12) & 0xFFF
    chunks = (pixstep >> 24) & 0x7
    if not all((out_w, out_h, geom_hi, kernel_w, kernel_h, count,
                row_stride, col_stride, pix_col_step, pix_row_step)):
        raise ValueError("CONV geometry dimensions, counts, and steps must be non-zero")
    if ctrl & (1 << 29) and (UE_VECTOR_SIZE != INT2_VECTOR_SIZE or not ctrl & (1 << 30)):
        raise ValueError("CONV INT2 weight flag requires weight reuse and 128 lanes")
    if ctrl & 0x1F000000:
        raise ValueError(f"CONV CTRL reserved bits are non-zero: {ctrl:#010x}")
    if stride & 0xFF000000:
        raise ValueError(f"CONV STRIDE reserved bits are non-zero: {stride:#010x}")
    if pixstep & 0xF8000000:
        raise ValueError(f"CONV PIXSTEP reserved bits are non-zero: {pixstep:#010x}")
    if gather:
        if not 1 <= chunks <= 4:
            raise ValueError(f"gather chunks={chunks} exceeds the four RTL patch buffers")
        expected_chunks = (
            kernel_h * kernel_w * geom_hi + UE_VECTOR_SIZE - 1
        ) // UE_VECTOR_SIZE
        if chunks != expected_chunks:
            raise ValueError(
                f"gather chunks={chunks} != ceil(Kh*Kw*C/{UE_VECTOR_SIZE})={expected_chunks}")
        if count * chunks > 0xFFFF:
            raise ValueError(
                f"gather oc_count*chunks={count * chunks} exceeds 65535")
    elif geom & (1 << 31) or chunks:
        raise ValueError("channels mode requires CT<=127 and a zero chunks field")
    return geom, ctrl, stride, pixstep


def pack_conv2d_geometry_words(*, out_w: int, out_h: int, ct: int,
                               kernel_w: int, kernel_h: int, oc_count: int,
                               row_stride: int, col_stride: int,
                               pix_col_step: int, pix_row_step: int,
                               gather: bool = False, c_in: Optional[int] = None,
                               blocks_per_pixel: Optional[int] = None,
                               chunks: Optional[int] = None,
                               weight_reuse: bool = False,
                               int2_weights: bool = False) -> tuple[int, int, int, int]:
    """Pack logical CONV/MAXPOOL geometry into the four hardware words."""
    if not 1 <= kernel_w <= 15 or not 1 <= kernel_h <= 15:
        raise ValueError(f"kernel {kernel_h}x{kernel_w} exceeds the 4-bit fields")
    if not 0 < out_w <= 0xFFF or not 0 < out_h <= 0xFFF:
        raise ValueError(f"output {out_h}x{out_w} exceeds the 12-bit fields")
    for name, value in (("row_stride", row_stride), ("col_stride", col_stride),
                        ("pix_col_step", pix_col_step), ("pix_row_step", pix_row_step)):
        if not 0 < value <= 0xFFF:
            raise ValueError(f"{name}={value} exceeds the 12-bit field")
    if gather:
        if c_in is None or not 0 < c_in <= 0xFF:
            raise ValueError(f"gather c_in={c_in} exceeds the 8-bit field")
        if chunks is None or not 1 <= chunks <= 4:
            raise ValueError(f"gather chunks={chunks} exceeds the four RTL patch buffers")
        expected_chunks = (
            kernel_h * kernel_w * c_in + UE_VECTOR_SIZE - 1
        ) // UE_VECTOR_SIZE
        if chunks != expected_chunks:
            raise ValueError(
                f"gather chunks={chunks} != ceil(Kh*Kw*C/{UE_VECTOR_SIZE})={expected_chunks}")
        if blocks_per_pixel is None or not 0 < blocks_per_pixel <= 0xFFFF:
            raise ValueError(f"blocks_per_pixel={blocks_per_pixel} exceeds the 16-bit field")
        expected_ct = (c_in + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        if ct != expected_ct:
            raise ValueError(f"gather ct={ct} is inconsistent with c_in={c_in}")
        if blocks_per_pixel != oc_count * chunks:
            raise ValueError(
                f"blocks_per_pixel={blocks_per_pixel} != oc_count*chunks={oc_count * chunks}")
        geom_hi, count = c_in, oc_count
        ctrl31, chunks_field = 1 << 31, chunks << 24
    else:
        if not 0 < ct <= 0x7F:
            raise ValueError(f"ct={ct} exceeds the 7-bit field")
        if not 0 < oc_count <= 0xFFFF:
            raise ValueError(f"oc_count={oc_count} exceeds the 16-bit field")
        geom_hi, count, ctrl31, chunks_field = ct, oc_count, 0, 0
    return validate_conv2d_geometry_words((
        (geom_hi << 24) | (out_h << 12) | out_w,
        ctrl31 | (int(weight_reuse) << 30) | (int(int2_weights) << 29) | (count << 8) | (kernel_h << 4) | kernel_w,
        (col_stride << 12) | row_stride,
        chunks_field | (pix_row_step << 12) | pix_col_step,
    ))

class DeviceTensor:
    """
    Tensor wrapper with FPGA DRAM address tracking for DMA cache optimization.

    For inputs: Skip H2C DMA if data is already synced at target address.
    For outputs: Lazy C2H DMA - only fetch when to_cpu() called or data accessed.
    """

    def __init__(self, shape: torch.Size, ue: 'UnifiedEngine', dram_addr: Optional[int] = None, data: Optional[torch.Tensor] = None, *, dtype=None):
        self._ue = ue
        self.storage_format = as_storage_format(
            dtype if dtype is not None else data.dtype if data is not None else torch.bfloat16)
        if data is not None:
            ue._validate_storage_tensor(data, storage_format=self.storage_format)
        self._data = data
        self._shape = shape
        self.dram_addr = dram_addr
        self.on_fpga_dram = dram_addr is not None
        self.on_host_dram = data is not None
        self.synced = False

    @property
    def dtype(self):
        return self.storage_format.dtype

    @property
    def data(self) -> torch.Tensor:
        """Get tensor data. For outputs, triggers DMA fetch if not yet fetched."""
        if self.on_host_dram:
            print(f"Data is on host DRAM and is synced" if self.synced else "Data is on host DRAM and is not synced")
            return self._data
        else:
            if self.on_fpga_dram:
                if self.dram_addr is not None:
                    print(f"Data is on FPGA DRAM at {hex(self.dram_addr)} and size is {self.size_bytes()} bytes")
                    self._data = torch.zeros(self.get_num_elements(), dtype=self.dtype)
                    self._ue.dma_read(self._ue.c2h_device, self.dram_addr, self._data, self.size_bytes())
                    self._data = self._data.reshape(self._shape)
                    self.on_host_dram = True
                    self.synced = True
                    return self._data
                else:
                    print(f"Data is on FPGA DRAM but no DRAM address set")
                    raise ValueError("Data is on FPGA DRAM but no DRAM address set")
            else:
                print(f"Data is neither on FPGA DRAM nor on host DRAM")
                raise ValueError("Data is neither on FPGA DRAM nor on host DRAM")

    @data.setter
    def data(self, value: torch.Tensor):
        self._ue._validate_storage_tensor(value, storage_format=self.storage_format)
        self._data = value
        self.on_host_dram = True
        self.on_fpga_dram = False
        self.synced = False

    def sync(self, dram_addr: Optional[int] = None) -> None:
        """Mark as synced at address (call after DMA write)."""
        if dram_addr is not None:
            if self._data is None:
                self.data # fetch data from FPGA DRAM
            self._ue._validate_storage_tensor(self._data, storage_format=self.storage_format)
            self.dram_addr = dram_addr # new address
            self._ue.dma_write(self._ue.h2c_device, dram_addr, self._data, self.size_bytes())
        else:
            print(f"Data is on host DRAM")
            self.on_fpga_dram = False
            self.on_host_dram = True
            self.synced = True

        self.synced = True

    def invalidate(self) -> None:
        """Mark as stale (call after host modification)."""
        self.synced = False

    def needs_dma(self, dram_addr: int) -> bool:
        """Check if H2C DMA is needed to reach the given address."""
        return self.dram_addr != dram_addr or (self.on_host_dram and not self.synced)

    def get_num_elements(self) -> int:
        """Get number of elements in a tensor."""
        if len(self._shape) == 1:
            return self._shape[0]
        elif len(self._shape) == 2:
            return self._shape[0] * self._shape[1]
        elif len(self._shape) == 3:
            return self._shape[0] * self._shape[1] * self._shape[2]
        else:
            raise ValueError(f"Invalid shape: {self._shape}")

    def size_bytes(self) -> int:
        """Get storage size: both supported tensor formats use two bytes."""
        if len(self._shape) == 1:
            return self._shape[0] * 2
        elif len(self._shape) == 2:
            return self._shape[0] * self._shape[1] * 2
        elif len(self._shape) == 3:
            return self._shape[0] * self._shape[1] * self._shape[2] * 2
        else:
            raise ValueError(f"Invalid shape: {self._shape}")

    def where_is_data(self):
        """Check if data is on device (synced) and not yet fetched to host."""
        if not self.synced:
            print(f"Data is not synced")
            if self.on_fpga_dram:
                print(f"Data is on FPGA DRAM at {hex(self.dram_addr)}")
            if self.on_host_dram:
                print(f"Data is on host DRAM")
        else:
            print(f"Data is on FPGA DRAM at {hex(self.dram_addr)} and host DRAM")

    def to_cpu(self) -> torch.Tensor:
        """Return tensor on host (triggers DMA fetch if on FPGA DRAM)."""
        return self.data

class UnifiedEngine:
    """
    Compile operations for the BF19 compute engine.

    Tensors default to BF16. Pass ``formats=TensorFormats(...)``
    to select each input/output boundary without changing engine state. A/B
    identify the logical inputs of core APIs (physical URAM operands in low-level
    descriptors). Transpose uses A for input and B for its identity. Norms use B
    for gamma/beta/inv-N/mask vectors; RoPE uses B for cos/sin and swap identity.
    Intermediate tensor writes use ``formats.output`` and subsequent reads carry
    that type explicitly. Attention accepts additional V/scratch/identity types.
    BF19 FMAX, reciprocal, accumulators, and 21-bit scalars never change format.
    """
    def __init__(self,
                 BASE_ADDR: Optional[int] = None,
                 device: str = 'cpu',
                 params_dram_base: int = DRAM_START_ADDR,
                 program_dram_base: int = DRAM_INSTRUCTION_ADDR,
                 tensor_dram_base: int = DRAM_ACTIVATION_ADDR,
                 clock_period_ns: float = None,
                 device_name: Optional[str] = None,
                 init_unified_engine: bool = False,
                 conv_geometry_mode: str = CONV_GEOMETRY_LIVE_CSR):
        self.device = device
        if device_name is not None:
            set_dma_device(device_name)
        # Snapshot the live DMA device paths so the engine is bound to one FPGA
        # for its lifetime; prefer self.h2c_device/self.c2h_device/self.user_device
        # over module-level constants in new code.
        self.h2c_device = DMA_DEVICE_H2C
        self.c2h_device = DMA_DEVICE_C2H
        self.user_device = DMA_DEVICE_USER
        self._user_fd: Optional[int] = None
        if BASE_ADDR is None:
            BASE_ADDR = UE_0_BASE_ADDR

        # Hardware state (no simulation - uses actual DMA)
        # Note: DRAM/URAM/BRAM are accessed via DMA, not stored locally

        # Latency tracking
        self.latency_count = 0

        # Decoder instruction capture state
        self.capture_buffer: list[Instructions] = []
        self.capture_count = 0
        self.is_capture_on = False

        # Incremental memory allocation tracking for auto-allocation.
        self._params_dram_base = params_dram_base
        self._program_dram_base = program_dram_base
        self._tensor_dram_base = tensor_dram_base
        self._next_params_dram_addr = self._params_dram_base
        self._next_program_dram_addr = self._program_dram_base
        self._tensor_dram_addr = self._tensor_dram_base
        self._tensor_dram_peak = self._tensor_dram_base
        # ISA register and instruction pointer allocation tracking
        self._isa_reg_counter = 1      # Register 0 is hard-wired zero
        self._inst_ptr_counter = 1     # Allocation starts from 1; 15 pointers (1-15) available

        # Optional key-value address registry for tests/utilities.
        self._dram_addresses: dict[str, int] = {}
        self._rms_epsilon_constants: dict[tuple[int, float], int] = {}

        self._inst_id = 0
        # During capture: LIFO stack of
        # (counter_reg, body_start_inst_id, relative, program_dram_addr)
        # per nested loop_start/loop_end.
        self._capture_loop_stack: list[tuple[int, int, bool, int]] = []
        # Byte address of the last write_captured_instructions_to_dram();
        # generate_trace uses this as capture_buffer[0]'s DRAM base.
        self._last_program_write_addr: Optional[int] = None
        # Every successful program DRAM write: (start_byte, padded inst list).
        # Dynamic PBI runs write a main body then a preamble that abs-jumps
        # into it; TRACE replay needs both images plus the execute start addr.
        self._program_images: list[tuple[int, list]] = []
        self._last_execute_addr: Optional[int] = None
        # Most recently handled capture-time CONV/MAXPOOL geometry. Legacy mode
        # uses it to enforce one live-CSR value; queued mode records it only for
        # diagnostics and emits CONFIG at every operation site.
        self._capture_conv_geometry: Optional[tuple] = None
        if conv_geometry_mode not in (
                CONV_GEOMETRY_LIVE_CSR, CONV_GEOMETRY_QUEUE_CONFIG):
            raise ValueError(f"unsupported conv_geometry_mode={conv_geometry_mode!r}")
        self.conv_geometry_mode = conv_geometry_mode
        # Preserve the existing API override while using HW_INFO as the default
        # source when the caller does not provide a period explicitly.
        if clock_period_ns is None and CLOCK_CYCLE_TIME_NS is None:
            configure_clock_from_hardware()
        self._clock_period_ns = clock_period_ns if clock_period_ns is not None else CLOCK_CYCLE_TIME_NS

        self._base_addr = BASE_ADDR
        # Cache the stamped FPGA version lazily so ordinary engine construction
        # retains main's non-destructive default.
        self.hw_version: Optional[int] = None

        # Initialize. OFF by default: init_unified_engine() dumps every register
        # and runs a DRAM read/write self-test at the HARDCODED DRAM_START_ADDR,
        # which ignores params_dram_base and so stomps 16 KB there for EVERY
        # engine ever constructed. Pass init_unified_engine=True only where that
        # probe is the point (see software_reset_test).
        if init_unified_engine:
            self.init_unified_engine()
        else:
            # init_unified_engine() used to run on EVERY construction, and its
            # DRAM self-test drew one torch.randint(8192, uint16) from the global
            # torch RNG. Now that the self-test is gated off, consume an identical
            # throwaway draw so the global RNG stream advances exactly as before.
            # This keeps every downstream test case's random test data byte-for-
            # byte unchanged. Must match init_unified_engine()'s draw exactly
            # (shape, dtype, device).
            torch.randint(0x0000, 0xFFFF, (8192,), dtype=torch.uint16, device=self.device)

    @staticmethod
    def _align_up(value: int, align_bytes: int) -> int:
        if align_bytes <= 1:
            return value
        return ((value + align_bytes - 1) // align_bytes) * align_bytes

    def _resolve_tensor_formats(self, formats=None) -> TensorFormats:
        if formats is None:
            return _DEFAULT_TENSOR_FORMATS
        if not isinstance(formats, TensorFormats):
            raise TypeError("formats must be a TensorFormats instance")
        return formats

    def _resolve_attention_formats(self, formats, v_format, scratch_format, identity_format,
                                   q_pre_scaled=False):
        formats = self._resolve_tensor_formats(formats)
        v_format = formats.a if v_format is None else as_storage_format(v_format)
        scratch_format = StorageFormat.FP16 if scratch_format is None else as_storage_format(scratch_format)
        identity_format = formats.a if identity_format is None else as_storage_format(identity_format)
        scaled_q_format = (formats.a if q_pre_scaled or scratch_format == StorageFormat.BF16
                           else StorageFormat.FP16)
        return formats, v_format, scratch_format, identity_format, scaled_q_format

    def _validate_storage_tensor(self, buffer, *, storage_format=None) -> None:
        """Validate typed tensor storage without converting or reinterpreting data."""
        if not isinstance(buffer, torch.Tensor):
            raise TypeError("Expected a BF16 or FP16 torch tensor")
        actual = as_storage_format(buffer.dtype)
        if storage_format is not None and actual != as_storage_format(storage_format):
            raise TypeError(f"Expected {as_storage_format(storage_format).dtype}, got {buffer.dtype}")

    def configure_tensor_formats(self, formats: TensorFormats) -> None:
        """Set formats in the full manual CSR map; queued ops carry their own flags."""
        formats = self._resolve_tensor_formats(formats)
        self.user_write_reg32(UE_TENSOR_FORMATS_ADDR, formats.bits)

    def float_to_storage(self, value: float, storage_format=None) -> int:
        """Encode a 16-bit scalar; raw 21-bit scalars remain BF19."""
        storage = StorageFormat.BF16 if storage_format is None else as_storage_format(storage_format)
        return storage.encode_scalar(value)

    def _storage_constant(self, bf16_bits: int, value: float, storage_format=None) -> int:
        # Preserve hand-encoded BF16 constants and their historical truncation.
        storage = StorageFormat.BF16 if storage_format is None else as_storage_format(storage_format)
        return bf16_bits if storage == StorageFormat.BF16 else storage.encode_scalar(value)

    def _matmul_activation(self, gelu, silu, sigmoid, clamp, log, lower, upper,
                           *, formats: Optional[TensorFormats] = None):
        """One storage-format boundary for all static/dynamic DOT epilogues."""
        formats = self._resolve_tensor_formats(formats)
        if gelu:
            return LALU_MODE.ACT, 0, self._storage_constant(LALU_ACT_GELU_B, -1.702, storage_format=formats.params)
        if silu:
            return LALU_MODE.ACT, 0, self._storage_constant(LALU_ACT_SILU_B, -1.0, storage_format=formats.params)
        if sigmoid:
            return (LALU_MODE.ACT_NO_X, self.float_to_storage(1.0, storage_format=formats.params),
                    self._storage_constant(LALU_ACT_SIGMOID_B, -1.0, storage_format=formats.params))
        if clamp:
            return LALU_MODE.CLAMP, self.float_to_storage(lower, storage_format=formats.params), self.float_to_storage(upper, storage_format=formats.params)
        if log:
            floor = (self.float_to_storage(lower, storage_format=formats.params) if lower > 0
                     else self._storage_constant(LALU_LOG_A, 0.001, storage_format=formats.params))
            return LALU_MODE.LOG, floor, self.float_to_storage(float("inf"), storage_format=formats.params)
        return LALU_MODE.BYPASS, 0, 0

    def define_dram_address(self, key: str, address: int):
        """Define or override a named DRAM address."""
        self._dram_addresses[key] = address

    def get_dram_address(self, key: str) -> int:
        """Fetch a named DRAM address."""
        assert key in self._dram_addresses, f"Unknown DRAM address key: {key}"
        return self._dram_addresses[key]

    def allocate_params_dram(self, size_bytes: int, label: Optional[str] = None, align_bytes: int = 64) -> int:
        """
        Allocate memory from the params DRAM region incrementally.

        Args:
            size_bytes: Number of bytes to allocate
        """
        self._next_params_dram_addr = self._align_up(self._next_params_dram_addr, align_bytes)
        params_dram_addr = self._next_params_dram_addr
        self._next_params_dram_addr += size_bytes
        if label is not None:
            self._dram_addresses[label] = params_dram_addr
        return params_dram_addr

    def allocate_program_dram(self, size_bytes: int, label: Optional[str] = None, align_bytes: int = 64) -> int:
        """
        Allocate memory from the program/instruction DRAM region incrementally.

        Both the start address and the allocation length are rounded up to
        ``align_bytes`` (default 64 B = 512 bits) so that consecutive program
        regions keep every instruction PC aligned for the RTL fetch lane.

        Args:
            size_bytes: Number of bytes to allocate
        """
        self._next_program_dram_addr = self._align_up(self._next_program_dram_addr, align_bytes)
        program_dram_addr = self._next_program_dram_addr
        self._next_program_dram_addr += self._align_up(size_bytes, align_bytes)
        if label is not None:
            self._dram_addresses[label] = program_dram_addr
        return program_dram_addr

    def get_params_dram_addr(self) -> int:
        return self._next_params_dram_addr

    def get_program_dram_addr(self) -> int:
        return self._next_program_dram_addr

    def get_params_dram_usage(self) -> int:
        """Get the total params DRAM memory used so far."""
        return self._next_params_dram_addr - self._params_dram_base

    def get_program_dram_usage(self) -> int:
        """Get the total program DRAM memory used so far."""
        return self._next_program_dram_addr - self._program_dram_base

    def reset_params_dram_addr(self):
        self._next_params_dram_addr = self._params_dram_base
        self._rms_epsilon_constants.clear()

    def reset_program_dram_addr(self):
        self._next_program_dram_addr = self._program_dram_base

    def load_program_instructions_from_file(self, bin_path: str) -> tuple[int, int]:
        """Load a raw instruction bitstream into program DRAM.

        Uses :meth:`allocate_program_dram` (64 B–aligned reservation) and host-to-card DMA.
        On success, :meth:`get_program_dram_addr` is the next free aligned byte after the image,
        consistent with further ``allocate_program_dram`` / capture flush helpers.

        Returns:
            ``(start_addr, file_size_bytes)`` where ``file_size_bytes`` is the file length in bytes.

        Raises:
            RuntimeError: If the DMA write does not transfer the full file.
        """
        with open(bin_path, "rb") as f:
            data = f.read()
        size_bytes = len(data)
        if size_bytes % INSTRUCTION_SIZE_BYTES:
            raise ValueError("Instruction file length must be a multiple of 32 bytes")
        start_addr = self.allocate_program_dram(size_bytes)
        written = self.dma_write(self.h2c_device, start_addr, data, size_bytes)
        if written != size_bytes:
            raise RuntimeError(
                f"load_program_instructions_from_file({bin_path!r}): DMA wrote {written} of "
                f"{size_bytes} bytes to program DRAM {start_addr:#x}"
            )
        print(f"    Loaded {size_bytes} bytes program instructions to DRAM at 0x{start_addr:x}")
        return start_addr, size_bytes

    def allocate_tensor_dram(self, size_bytes: int, label: Optional[str] = None, align_bytes: int = 64) -> int:
        """Allocate memory from the tensor DRAM region incrementally."""
        self._tensor_dram_addr = self._align_up(self._tensor_dram_addr, align_bytes)
        tensor_dram_addr = self._tensor_dram_addr
        self._tensor_dram_addr += size_bytes
        self._tensor_dram_peak = max(self._tensor_dram_peak, self._tensor_dram_addr)
        if label is not None:
            self._dram_addresses[label] = tensor_dram_addr
        return tensor_dram_addr

    def get_tensor_dram_usage(self) -> int:
        """Get the total tensor DRAM memory used so far."""
        return self._tensor_dram_addr - self._tensor_dram_base

    def reset_tensor_dram_addr(self):
        self._tensor_dram_addr = self._tensor_dram_base

    def get_tensor_dram_addr(self) -> int:
        return self._tensor_dram_addr

    def reset_isa_reg_counter(self) -> None:
        """Reset the ISA register allocation counter (register 0 is reserved)."""
        self._isa_reg_counter = 1

    def release_isa_reg(self) -> None:
        """Release the last allocated ISA register by decrementing the counter."""
        if self._isa_reg_counter > 1:
            self._isa_reg_counter -= 1

    def alloc_isa_reg(self) -> int:
        """
        Allocate the next available general-purpose ISA register (1-63).
        Register 0 is hard-wired zero.

        Returns:
            The allocated register index (1-63).
        """
        if self._isa_reg_counter > 63:
            raise ValueError("Exceeded maximum number of general registers (63)")

        reg_idx = self._isa_reg_counter
        self._isa_reg_counter += 1
        return reg_idx

    def reset_inst_ptr_counter(self) -> None:
        """Reset the instruction pointer allocation counter."""
        self._inst_ptr_counter = 1

    def release_inst_ptr(self, idx: int) -> None:
        """Release the last allocated instruction pointer by decrementing the counter."""
        if self._inst_ptr_counter > 1:
            self._inst_ptr_counter -= 1

    def alloc_inst_ptr(self) -> int:
        """
        Allocate the next available instruction pointer (1-15).

        Returns:
            The allocated instruction pointer index (1-15).
        """
        if self._inst_ptr_counter > 15:
            raise ValueError("Exceeded maximum number of instruction pointers (15)")

        idx = self._inst_ptr_counter
        self._inst_ptr_counter += 1
        return idx

    def chunk_ranges(self, total: int, chunk_size: int):
        """Yield (start_index, chunk_size) for each chunk. Last chunk may be smaller."""
        start = 0
        while start < total:
            take = min(chunk_size, total - start)
            yield start, take
            start += take

    def get_arg_max_index(self, rank: int = 1) -> int:
        """Get the rank-th argmax index tracked by the Unified Engine (1..4)."""
        argmax_reg_by_rank = {
            1: UE_ARGMAX1_INDEX,
            2: UE_ARGMAX2_INDEX,
            3: UE_ARGMAX3_INDEX,
            4: UE_ARGMAX4_INDEX,
        }
        if rank not in argmax_reg_by_rank:
            raise ValueError(f"rank={rank} must be in [1, 4]")
        return self.read_reg32(argmax_reg_by_rank[rank])

    def clear_inst_id(self) -> None:
        """Reset the instruction ID counter to 0 for the next capture session."""
        self._inst_id = 0

    def isa_add_set_core(self, dst_reg_idx: int, immediate_value: int, timeout_s: float = 10.0) -> None:
        """Emit and execute a one-instruction program that sets an ISA register to an immediate value.

        Sequence: clear_inst_id → start_capture → ADD SET → stop_capture → HALT →
        write to program DRAM → execute → wait_queue.
        """
        self.clear_inst_id()
        self.start_capture()
        self.generate_instruction_add_set(dst_reg_idx, immediate_value)
        self.stop_capture()
        self.generate_instruction_halt()
        program_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(program_addr)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()
        self.start_execute_from_dram(program_addr)
        self.wait_queue(timeout_s)

    def write_captured_instructions_to_file(self, start_addr: int, filename: str = "captured_instructions.bin") -> None:
        """Serialize the current capture buffer to a binary file on disk.

        ``start_addr`` is unused (kept for call-site compatibility); ``filename`` is the output path.
        Prints a summary line on success; warns and returns early if the buffer is empty.
        """
        if not hasattr(self, 'capture_buffer') or not self.capture_buffer:
            print("Warning: No captured instructions to write to file.")
            return
        all_instructions_bytes = bytearray()
        for inst in self.capture_buffer:
            all_instructions_bytes.extend(inst.get_bytes())
        with open(filename, "wb") as f:
            f.write(all_instructions_bytes)
        print(f"Successfully wrote {len(self.capture_buffer)} captured instructions ({len(all_instructions_bytes)} bytes) to {filename}")

    def get_hardware_version(self) -> int:
        """Return the cached FPGA build stamp, reading only its BAR register."""
        hw_version = getattr(self, "hw_version", None)
        if hw_version is None:
            hw_version = self.user_read_reg32(UE_FPGA_VERSION_ADDR)
        hw_version = int(hw_version) & 0xFFFFFFFF
        self.hw_version = hw_version
        return hw_version


    def init_unified_engine(self, *, run_dram_self_test: bool = True):
        """Initialize register-visible engine state.

        ``run_dram_self_test=False`` skips the destructive 16 KiB H2C/C2H
        probe at :data:`DRAM_START_ADDR`.  Register discovery and hardware
        initialization still run.  The default preserves the historical
        initialization behavior for existing callers.
        """
        # Test user device register access first
        print(f"{DMA_DEVICE_USER} register access...")
        hw_version = self.get_hardware_version()
        print(f"HW version via user device: 0x{hw_version & 0xFFFFFFFF:08x}")
        assert hw_version == 0x53e544df, f"HW version mismatch: got 0x{hw_version & 0xFFFFFFFF:08x}, expected 0x53e544df. Please update FPGA with update_53e544df.bin from the repo root using ./update_fpga.sh (released images: https://github.com/apex-compute/unified-engine/releases)"
        if getattr(self, "conv_geometry_mode", CONV_GEOMETRY_LIVE_CSR) == CONV_GEOMETRY_QUEUE_CONFIG:
            # Convolution images have independent build stamps from the legacy
            # release. Explicit queue-CONFIG selection opts into that contract;
            # HW_INFO validates transport/topology, not individual ISA features.
            # The caller must still select an image with compatible CONV/CONFIG.
            if hw_version in (0, 0xFFFFFFFF):
                raise RuntimeError(
                    f"Invalid FPGA build stamp 0x{hw_version:08x} for queue-CONFIG convolution")
            info = decode_hardware_info(self.user_read_reg32(UE_HW_INFO_ADDR))
            if not info.queue_mode:
                raise RuntimeError(
                    "Queue-CONFIG convolution requires queue mode in HW_INFO "
                    f"(got 0x{info.raw:08x})")
        # Non-CONFIG callers retain Andromeda's build-independent policy.
        # A stamped version identifies a build, not a universal release ABI.

        addr = UE_START_ADDR # first reg address offset
        while addr <= UE_LAST_REG_ADDR: # last reg address
            value = self.user_read_reg32(addr)
            if value != 0xdeadbeef:
                print(f"address 0x{addr:08x} = 0x{value & 0xFFFFFFFF:08x}")
            addr += 4

        # DRAM read/write test. Some direct-bin runtimes need reset and HW_INFO
        # initialization without any unaccounted model-arena DMA, so keep the
        # historical probe as the default but make it explicitly skippable.
        if run_dram_self_test:
            print("FPGA DRAM read/write test")
            number_of_elements = 8192
            test_data = torch.randint(
                0x0000, 0xFFFF, (number_of_elements,),
                dtype=torch.uint16, device=self.device)
            self.dma_write(
                DMA_DEVICE_H2C, DRAM_START_ADDR,
                test_data, number_of_elements * 2)
            test_read_data = torch.zeros(
                (number_of_elements,), dtype=torch.uint16, device=self.device)
            self.dma_read(
                DMA_DEVICE_C2H, DRAM_START_ADDR,
                test_read_data, number_of_elements * 2)
            if torch.allclose(test_read_data, test_data, atol=0):
                print("Dram read/write test passed")
            else:
                print("Dram read/write test failed")
        else:
            print("FPGA DRAM read/write test skipped")

        # Initialize Unified Engine hardware
        # Pipeline latency delays are now derived internally by the hardware
        # (delay ctrl regs removed at 0x1C/0x44/0x4C, andromeda commit ff8543ade)
        print("init_unified_engine()")
        print("Unified Engine initialization completed successfully!")

    def write_reg32(self, address: int, value: int):
        """Write 32-bit register using AXI-Lite user interface"""
        self.user_write_reg32(address, value)

    def read_reg32(self, address: int) -> int:
        """Read 32-bit register using AXI-Lite user interface"""
        return self.user_read_reg32(address)

    def _get_user_fd(self) -> int:
        """Return one lazily opened AXI-Lite descriptor for this engine."""
        if self._user_fd is None:
            self._user_fd = os.open(self.user_device, os.O_RDWR)
        return self._user_fd

    def __del__(self):
        fd = getattr(self, "_user_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def user_write_reg32(self, address: int, value: int):
        """
        Write 32-bit register via /dev/xdma0_user (AXI-Lite interface)

        Args:
            address: Register address (absolute, will subtract USER_BASE_ADDR)
            value: 32-bit value to write
        """
        try:
            fd = self._get_user_fd()
            # Subtract base address to get offset within the BAR
            offset = address + self._base_addr - AXI_LITE_TRANSLATION_OFFSET
            data_bytes = struct.pack(REG32_FORMAT, value & 0xFFFFFFFF)
            # Use pwrite to write at offset (device doesn't support lseek)
            os.pwrite(fd, data_bytes, offset)
        except PermissionError as e:
            print(f"Permission denied: {self.user_device}")
            print(f"  Error: {e}")
            print(f"  Run with sudo or: sudo chmod 666 {self.user_device}")
        except FileNotFoundError as e:
            print(f"Device not found: {self.user_device}")
            print(f"  Error: {e}")
            print(f"  Ensure XDMA driver is loaded")
        except OSError as e:
            print(f"user_write_reg32 error: {e}")

    def user_read_reg32(self, address: int) -> int:
        """
        Read 32-bit register via /dev/xdma0_user (AXI-Lite interface)

        Args:
            address: Register address (absolute, will subtract USER_BASE_ADDR)

        Returns:
            32-bit register value, or 0 on error
        """
        try:
            fd = self._get_user_fd()
            # Subtract base address to get offset within the BAR
            offset = address + self._base_addr - AXI_LITE_TRANSLATION_OFFSET
            # Use pread to read at offset (device doesn't support lseek)
            data_bytes = os.pread(fd, 4, offset)
            if len(data_bytes) == 4:
                return struct.unpack(REG32_FORMAT, data_bytes)[0]
            return 0
        except PermissionError as e:
            print(f"Permission denied: {self.user_device}")
            print(f"  Error: {e}")
            print(f"  Run with sudo or: sudo chmod 666 {self.user_device}")
            return 0
        except FileNotFoundError as e:
            print(f"Device not found: {self.user_device}")
            print(f"  Error: {e}")
            print(f"  Ensure XDMA driver is loaded")
            return 0
        except OSError as e:
            print(f"user_read_reg32 error: {e}")
            return 0

    def is_queue_busy(self) -> bool:
        """Check if queue is busy by reading hardware register"""
        if self.is_capture_on:
            return False
        queue_reg = self.read_reg32(UE_QUEUE_CTRL_ADDR)
        # axi_top.sv UE_QUEUE_FIFO_DATA: queue_busy is bit [8].
        return ((queue_reg >> 8) & 0x1) == 1

    def wait_queue(self, timeout_seconds: float = 5.0, poll_interval_seconds: float = 0.001):
        """
        Wait for queue to finish

        Args:
            timeout_seconds: Maximum time to wait in seconds at an engine clock of
                WAIT_QUEUE_REFERENCE_CLOCK_HZ or more; scaled up on slower clocks.
            poll_interval_seconds: Delay between status reads. The 1 ms default avoids
                adding up to 10 ms of completion-detection latency to every decoded token.

        Raises:
            TimeoutError: The queue remains busy, with a best-effort register snapshot.
        """
        if CORE_CLOCK_FREQ_HZ:
            timeout_seconds *= max(1.0, WAIT_QUEUE_REFERENCE_CLOCK_HZ / CORE_CLOCK_FREQ_HZ)
        start_time = time.monotonic()
        iteration = 0

        while self.is_queue_busy():
            time.sleep(poll_interval_seconds)
            iteration += 1

            # Check timeout
            elapsed = time.monotonic() - start_time
            if elapsed >= timeout_seconds:
                # The queue can finish during the final polling interval.
                if not self.is_queue_busy():
                    self._halt_seen_wall_s = time.perf_counter()
                    return
                # Raise rather than print and return: model decoders suppress prints
                # and would otherwise consume stale results after an unfinished run.
                details = []
                program_start = getattr(self, "_last_execute_addr", None)
                if program_start is not None:
                    details.append(f"program_start=0x{program_start:x}")
                core_base = getattr(self, "_base_addr", None)
                if core_base is not None:
                    details.append(f"core_base=0x{core_base:x}")
                registers = [
                    ("queue_ctrl", UE_QUEUE_CTRL_ADDR),
                    ("retired_instructions", UE_INSTRUCTION_CTL_ADDR),
                    ("instruction_start_8b", UE_INSTRUCTION_ADDR),
                    ("trace_write_ptr", UE_TRACE_BRAM_ADDR),
                    ("interrupt_cause", UE_INT_REG),
                ]
                if QUEUE_MODE_ENABLED is False:
                    # These live DMA registers are absent from the queue-only map.
                    registers.extend([
                        ("dma_addr_8b", UE_DRAM_ADDR),
                        ("dma_length_bytes", UE_DMA_LENGTH_ADDR),
                        ("dma_compute_status", UE_STATUS_ADDR),
                    ])
                for name, address in registers:
                    try:
                        details.append(f"{name}=0x{self.read_reg32(address):08x}")
                    except Exception as error:
                        details.append(f"{name}=unavailable({type(error).__name__})")
                raise TimeoutError(
                    f"wait_queue() timed out after {elapsed:.3f} seconds "
                    f"({iteration} polls); " + ", ".join(details)
                )
        self._halt_seen_wall_s = time.perf_counter()

    def dma_write(self, device: str, address: int, buffer, size: int) -> int:
        """
        DMA write function (Host to Card)

        Args:
            device: Device path (e.g., DMA_DEVICE_H2C)
            address: Target address
            buffer: Data to write (torch.Tensor, int, or bytes-like)
            size: Size in bytes to write

        Returns:
            Number of bytes written, or -1 if the device cannot be opened.

        Raises:
            OSError: the transfer itself failed or came up short. This is not
                reported as -1: a caller that ignores the return value would
                then run against DRAM that was never written.
        """
        try:
            data_bytes = dma_payload(buffer, size)

            # Open device file
            try:
                fd = os.open(device, os.O_RDWR)
            except PermissionError as e:
                print(f"Permission denied: {device}")
                print(f"  Error: {e}")
                print(f"  Device is owned by root. Solutions:")
                print(f"  1. Run with sudo: sudo python script.py")
                print(f"  2. Change device permissions: sudo chmod 666 {device}")
                print(f"  3. Create udev rule to set permissions automatically")
                return -1
            except FileNotFoundError as e:
                print(f"Device not found: {device}")
                print(f"  Error: {e}")
                print(f"  Solution: Ensure the DMA device driver is loaded")
                return -1
            except OSError as e:
                print(f"Failed to open device {device}: {e}")
                return -1

            try:
                # CHUNKED, AND A FAILED OR SHORT WRITE RAISES.
                #
                # This used to be one os.write() of the whole buffer. A 1.8 GB
                # qwen3_4b weight load then failed with ENOMEM (see
                # DMA_MAX_CHUNK_BYTES); the error was printed and returned as
                # -1, the loader ignored it, the model ran on the random
                # poison model_auto_test had just written to DRAM, and CI
                # reported "did not find 'x = 2'" 48 minutes later (andromeda
                # run 39031696086). Chunks keep each mapping small, and
                # stopping here is better than plausible but wrong results.
                # On a failure DRAM is partially written.
                view = memoryview(data_bytes)
                return _dma_chunked(
                    fd, address, len(view),
                    lambda off, n: os.write(fd, view[off:off + n]),
                    "dma_write to", device)
            finally:
                os.close(fd)

        except Exception as e:
            print(f"dma_write error: {e}")
            raise

    def dma_read(self, device: str, address: int, buffer, size: int) -> int:
        """
        DMA read function (Card to Host)

        Args:
            device: Device path (e.g., DMA_DEVICE_C2H)
            address: Source address
            buffer: Buffer to read into (torch.Tensor or mutable buffer)
            size: Size in bytes to read

        Returns:
            Number of bytes read, or -1 if the device cannot be opened.

        Raises:
            OSError: the transfer itself failed or came up short, for the same
                reason as dma_write.
        """
        try:
            # Open device file
            try:
                fd = os.open(device, os.O_RDWR)
            except PermissionError as e:
                print(f"Permission denied: {device}")
                print(f"  Error: {e}")
                print(f"  Device is owned by root. Solutions:")
                print(f"  1. Run with sudo: sudo python script.py")
                print(f"  2. Change device permissions: sudo chmod 666 {device}")
                print(f"  3. Create udev rule to set permissions automatically")
                return -1
            except FileNotFoundError as e:
                print(f"Device not found: {device}")
                print(f"  Error: {e}")
                print(f"  Solution: Ensure the DMA device driver is loaded")
                return -1
            except OSError as e:
                print(f"Failed to open device {device}: {e}")
                return -1

            try:
                # Chunked with a seek per chunk, like dma_write: one huge read
                # pins one huge mapping, and the file position is not advanced.
                data_bytes = bytearray(size)
                view = memoryview(data_bytes)

                def _read(off: int, n: int) -> int:
                    chunk = os.read(fd, n)
                    view[off:off + len(chunk)] = chunk
                    return len(chunk)

                done = _dma_chunked(fd, address, size, _read, "dma_read from", device)

                dma_copy_into(buffer, data_bytes, size)

                return done
            finally:
                os.close(fd)

        except Exception as e:
            print(f"dma_read error: {e}")
            raise

    @staticmethod
    def _check_half_uram_rows(inst_type, pbi_mode, is_memcpy_mode, uram_bram,
                              a_start, b_start, wb_addr, dst_addr) -> None:
        """Under half_uram_size, reject absolute URAM rows the bank does not have.

        A half-size bank (RTL_HALF_URAM) drops the top row bit, so a row at or
        above URAM_ROWS silently aliases a lower row. Only absolute fields are
        checked: UE_OP descriptors and PBI_SET INIT rows. PBI increments carry
        deltas, and runtime pointer arithmetic is not visible here.
        """
        absolute = int(inst_type) == int(INSTRUCTION_UE_OP) or (
            int(inst_type) in (int(INSTRUCTION_PBI_SET_PREFETCH), int(INSTRUCTION_PBI_SET_NONPREFETCH))
            and int(pbi_mode) == PBI_MODE_INIT)
        if not absolute:
            return
        rows = {"uram_a_start_addr": a_start, "uram_b_start_addr": b_start, "uram_wb_addr": wb_addr}
        if is_memcpy_mode and int(uram_bram) == int(MEMCPY_TYPE.URAM):
            rows["uram_dst_addr"] = dst_addr
        for name, row in rows.items():
            if not 0 <= int(row) < URAM_ROWS:
                raise ValueError(f"Activation SRAM: {name}={row} is outside the {URAM_ROWS}-row bank")

    def ue_op_descriptor(
        self,
        inst_type: int = INSTRUCTION_UE_OP,
        inst_pointer_idx: Optional[int] = None,
        pbi_mode: int = PBI_MODE_INIT,
        pbi_field_select: PBI_FIELD = PBI_FIELD.DRAM_ADDR,
        broadcast_mode: int = 0,
        max_clear_en: int = 0,
        stride_z: int = 1,
        lalu_a: int = 0,
        lalu_b: int = 0,
        lalu_mode: int = LALU_MODE.BYPASS.value,
        scalar: int = 0,
        uram_bram: int = 0,
        uram_section: int = URAM_SECTION.URAM_A.value,
        uram_dst_addr: int = 0,
        dram_to_uram_cpy_start: int = 0,
        uram_wb_addr: int = 0,
        uram_write_src: int = URAM_WRITE_SRC.URAM_WRITE_BACK.value,
        mode: UE_MODE = UE_MODE.ELTWISE_ADD,
        data_type: int = TYPE.IF4.value,
        uram_a_start_addr: int = 0,
        uram_b_start_addr: int = 0,
        uram_length: int = 0,
        dma_start_addr: int = 0,
        dma_length: int = 0,
        output_size: int = 0,
        bias_adder_en: int = 0,
        stride_bytes_per_chunk: int = 0,
        stride_jump_bytes: int = 0,
        wb_padding_select: int = WB_PADDING_ZERO,
        general_reg_src: Optional[int] = None,
        fmax_context_addr: int = 0,
        pbi_stride_en: bool = False,
        *, formats: Optional[TensorFormats] = None,
    ) -> None:
        """
        Shared 256b instruction descriptor compiler (queue replay / capture).

        Callers: :meth:`ue_memcpy_from_dram`, :meth:`ue_memcpy_to_dram`, and :meth:`ue_arithmetic_op`
        (compute modes only; ``ue_arithmetic_op`` rejects memcpy modes).

        Instruction index ``w[0][7:0]`` is taken from :attr:`_inst_id`, then :attr:`_inst_id` is
        incremented (same pattern as :meth:`ue_isa_descriptor` for ISA ops).

        Mode groups:
        - memcpy modes: ``UE_MODE.MEMCPY_FROM_DRAM`` and ``UE_MODE.URAM_DRAM_WRITEBACK``.
        - arithmetic modes: all remaining compute-centric queue ops.

        ``inst_type`` (``w[0][11:8]``): default ``INSTRUCTION_UE_OP`` (0); use ``INSTRUCTION_PBI_SET`` for pointer-row updates.
        For ``INSTRUCTION_PBI_SET``, ``inst_pointer_idx`` fills ``w[0][15:12]``, ``pbi_mode`` fills
        ``w[0][19:16]``, and ``pbi_field_select`` fills ``w[0][23:20]``.
        ``pbi_mode=PBI_MODE_REG`` is only valid with ``INSTRUCTION_PBI_SET`` (used by
        :meth:`generate_instruction_pbi_inc` when a GPR override is requested): the field
        selected by ``pbi_field_select`` is written **directly** from general register
        ``general_reg_src`` (``w[0][29:24]``) — its descriptor delta is discarded — while every
        other field still takes the increment path (row + descriptor delta).

        ``general_reg_src`` is valid only for a ``PBI_MODE_REG`` pointer-field update.
        """

        formats = self._resolve_tensor_formats(formats)
        uram_start = int((mode != UE_MODE.DOT_PRODUCT) and
                        (mode != UE_MODE.URAM_DRAM_WRITEBACK) and
                        (mode != UE_MODE.DEQUANTIZE) and
                        (mode != UE_MODE.MEMCPY_FROM_DRAM) and
                        (mode != UE_MODE.CONV2D))
        uram_bram_wb_start = int(mode == UE_MODE.URAM_DRAM_WRITEBACK)
        # CONV2D streams weights on the X-stream exactly like DOT_PRODUCT, so it
        # asserts dma_start (not uram_start); MAXPOOL is URAM-only and rides the
        # eltwise uram_start default above (mirrors start_queue in andromeda.c).
        dma_start = int((mode == UE_MODE.DOT_PRODUCT) or (mode == UE_MODE.DEQUANTIZE) or
                        (mode == UE_MODE.CONV2D))
        uram_length_z = dma_length // UE_VECTOR_SIZE  # BF16 matrix span in vector rows

        if not 0 <= int(data_type) <= 3:
            raise ValueError("data_type must fit the two-bit instruction field; use the CONV helper for FLOAT16")

        wb_padding_control = 0
        if mode == UE_MODE.BF16_DOT_PRODUCT or mode == UE_MODE.DOT_PRODUCT:
            if max_clear_en == 1:
                wb_padding_control |= (1 << 1)
            if mode == UE_MODE.BF16_DOT_PRODUCT:
                wb_padding_control |= ((wb_padding_select & 1) << 0)

        if self.capture_buffer is not None and self.capture_count < MAX_DECODER_INSTRUCTIONS:
            tid = self._inst_id
            inst = Instructions()
            w = inst.words
            for i in range(8):
                w[i] = 0

            # PBI_SET descriptors seed the pointer row, including field 8
            # (URAM_MEMCPY_DST_ADDR), regardless of the dummy UE mode used by the
            # set instruction itself. Encode their tail with the memcpy layout so
            # generate_instruction_pbi_init(..., uram_dst_addr=...) is not lost.
            is_pbi_set = int(inst_type) == int(INSTRUCTION_PBI_SET)
            is_memcpy_mode = is_pbi_set or mode in (
                UE_MODE.MEMCPY_FROM_DRAM, UE_MODE.URAM_DRAM_WRITEBACK
            )
            if URAM_ROWS < engine_config.URAM_HW_ROWS:
                self._check_half_uram_rows(
                    inst_type, pbi_mode, is_memcpy_mode, uram_bram,
                    uram_a_start_addr, uram_b_start_addr, uram_wb_addr, uram_dst_addr)
            # For UE_PBI the stride-z delta must be 0; the actual uram_row_stride_z comes from
            # pointer-row field 10. The descriptor stride_z for UE_OP is used as-is.
            if int(inst_type) == int(INSTRUCTION_UE_PBI):
                stride_z = 0
            if pbi_stride_en:
                assert int(inst_type) == int(INSTRUCTION_UE_PBI), \
                    "pbi_stride_en is only valid for UE_PBI instructions"
            stride_en = 1 if (stride_jump_bytes > 0 or pbi_stride_en) else 0
            if stride_en:
                # Both fields are masked below; without this the overflow is
                # silent and shows up as scrambled data, not as an error.
                ue_assert_stride_fields_fit(
                    stride_bytes_per_chunk, stride_jump_bytes, "ue_op_descriptor")
            output_size = stride_bytes_per_chunk if (stride_en and stride_bytes_per_chunk > 0) else output_size
            scalar = stride_jump_bytes if stride_en else scalar

            # [7:0] inst_id; [11:8] inst_type; [15:12] inst_ptr; [19:16] pbi_mode for PBI_SET; [31:16] lalu_a otherwise
            w[0] = ((tid & 0xFF) |
                    ((inst_type & 0xF) << 8) |
                    (((inst_pointer_idx or 0) & 0xF) << 12))
            # PBI_SET: [19:16] pointer_mode, [23:20] field_select; [29:24] pbi_general_reg_idx when PBI_MODE_REG.
            # Other types: [31:16] = lalu_a.
            if int(inst_type) == int(INSTRUCTION_PBI_SET):
                w[0] |= (int(pbi_mode) & 0xF) << 16
                w[0] |= (int(pbi_field_select) & 0xF) << 20
                if int(pbi_mode) == PBI_MODE_REG:
                    assert general_reg_src is not None, "general_reg_src is required for PBI_MODE_REG"
                    w[0] |= (int(general_reg_src) & 0x3F) << 24
            else:
                w[0] |= ((lalu_a & 0xFFFF) << 16)
            w[1] = ue_35bit_addr_shifter(dma_start_addr)
            w[2] = dma_length
            w[3] = ((uram_length & 0xFFF) |
                        ((uram_length_z & 0xFFF) << 12) |
                        (((uram_a_start_addr & 0xFFF) << 24)))
            w[4] = ((((uram_a_start_addr >> 8) & 0xF)) |
                        (((uram_b_start_addr & 0xFFF) << 4)) |
                        (((uram_wb_addr & 0xFFF) << 16)) |
                        (((output_size & 0xF) << 28)))
            w[5] = ((((output_size >> 4) & 0xFFF)) |
                        (((mode.value & 0xF) << 12)) |
                        (((uram_section & 1) << 16)) |
                        (((uram_write_src & 3) << 17)) |
                        (((dma_start & 1) << 19)) |
                        (((uram_start & 1) << 20)) |
                        (((data_type & 3) << 21)) |
                        (((lalu_mode & 7) << 23)) |
                        (((scalar & 0x3F) << 26)))
            fmx = fmax_context_addr & 0x3F
            w[6] = ((((scalar >> 6) & 0x7FFF)) |
                    (((wb_padding_control & 1) << 15)) |
                    (((max_clear_en & 1) << 16)) |
                    (((bias_adder_en & 1) << 17)) |
                    (((stride_z & 0xFFF) << 18)) |
                    (((stride_en & 1) << 30)) |
                    (((fmx & 1) << 31)))

            if is_memcpy_mode:
                w[7] = ((((dram_to_uram_cpy_start & 1) << 7)) |
                            (((uram_bram & 3) << 8)) |
                            (((uram_dst_addr & 0xFFF) << 10)) |
                            (((uram_bram_wb_start & 1) << 22)))
            else:
                w[7] = ((((fmx >> 1) & 0x1F)) |
                            (((broadcast_mode & 3) << 5)) |
                            (((lalu_b & 0xFFFF) << 7)))
            # Descriptor bit 247 extends output_size without shifting the
            # legacy [246:0] layout. It is consumed as a stride chunk MSB;
            # compute operations continue to use output_size[15:0].
            w[7] |= ((output_size >> 16) & 0x1) << 23
            # One format bit per storage boundary; DMA and PBI pointer updates
            # copy bytes/addresses and never reinterpret tensor contents.
            if not is_memcpy_mode:
                w[7] |= formats.bits << 24

            self.capture_buffer.append(inst)
            self.capture_count += 1
            self._inst_id = tid + 1

    def ue_memcpy_from_dram(self, dram_src_addr: int, memcpy_length_bytes: int,
                            memcpy_type: int, uram_dst_addr: int,
                            uram_type: int,
                            stride_bytes_per_chunk: int = 0,
                            stride_jump_bytes: int = 0,
                            inst_pointer_idx: Optional[int] = None,
                            pbi_stride_en: bool = False,
                            ):
        """
        Memory copy from DRAM to URAM/BRAM. Emits the UE descriptor via :meth:`ue_op_descriptor` only.

        Direct AXI register programming for immediate execution has been removed; use instruction
        capture and replay from DRAM (or another path that programs the UE) to run the transfer.

        Args:
            dram_src_addr: Source address in DRAM
            memcpy_length_bytes: Number of bytes to copy (contiguous: any positive
                byte count; stride chunk and jump still need an AXI-beat multiple;
                stride length must contain complete chunks; stride start is
                ISA 8-byte and may be mid-beat)
            memcpy_type: Type of memory (MEMCPY_TYPE.URAM, BRAM, BIAS_BRAM, SCALE_BRAM)
            uram_dst_addr: Destination address in URAM (only meaningful for URAM type)
            uram_type: URAM section (URAM_SECTION.URAM_A or URAM_B, only meaningful for URAM type)
            stride_bytes_per_chunk: Bytes to copy per stride (0 = no stride mode)
            stride_jump_bytes: Distance in bytes between start of consecutive copies in DRAM
            inst_pointer_idx: when nonzero, emit PBI-style memcpy (pointer-backed registers are incremented by the immediate value specified in the instruction).
            pbi_stride_en: Enable stride for a PBI memcpy whose chunk and jump
                values are already stored in the pointer row.
        """
        if stride_bytes_per_chunk != 0 and inst_pointer_idx is None:
            ue_assert_stride_dma(
                dram_src_addr, stride_bytes_per_chunk, stride_jump_bytes,
                "ue_memcpy_from_dram", length=memcpy_length_bytes)
        if inst_pointer_idx is not None:
            inst_type = INSTRUCTION_UE_PBI
            encoded_dram_addr = dram_src_addr
        else:
            inst_type = INSTRUCTION_UE_OP
            encoded_dram_addr = dram_src_addr
        self.ue_op_descriptor(
            inst_type=inst_type,
            inst_pointer_idx=inst_pointer_idx,
            broadcast_mode=0,
            max_clear_en=0,
            stride_z=0,
            lalu_a=0,
            lalu_b=0,
            lalu_mode=0,
            scalar=0,
            uram_bram=int(memcpy_type),
            uram_section=int(uram_type),
            uram_dst_addr=uram_dst_addr,
            dram_to_uram_cpy_start=1,
            uram_wb_addr=0,
            uram_write_src=URAM_WRITE_SRC.URAM_DRAM.value,
            mode=UE_MODE.MEMCPY_FROM_DRAM,
            data_type=0,
            uram_a_start_addr=0,
            uram_b_start_addr=0,
            uram_length=0,
            dma_start_addr=encoded_dram_addr,
            dma_length=memcpy_length_bytes,
            output_size=0,
            bias_adder_en=0,
            stride_bytes_per_chunk=stride_bytes_per_chunk,
            stride_jump_bytes=stride_jump_bytes,
            fmax_context_addr=0,
            pbi_stride_en=pbi_stride_en,
        )

    def ue_memcpy_to_dram(self, memcpy_type: int, uram_type: int,
                         uram_src_addr: int, dram_dst_addr: int,
                         memcpy_length_bytes: int,
                         stride_bytes_per_chunk: int = 0,
                         stride_jump_bytes: int = 0,
                         inst_pointer_idx: Optional[int] = None,
                         pbi_stride_en: bool = False,
                         ):
        """
        Copy URAM or quantizer output scales to DRAM via :meth:`ue_op_descriptor`.

        ``SCALE_BRAM`` reads QBRAM from entry zero. Its hardware length comes
        from the descriptor's count of 16-bit scales, rounded to whole AXI beats.
        This helper requires a whole-beat length and aligned destination so
        the transfer cannot exceed the caller's requested allocation. Pad the
        destination allocation/read length when fewer scales are needed.
        QBRAM holds 1,024 scales and wraps on longer quantization operations.
        To retain every scale, tile at no more than 65,536 input elements and
        read the scales before launching the next tile.

        Supports stride mode: When stride parameters are provided, the DMA will write
        data in strides to non-contiguous DRAM locations.

        Args:
            memcpy_type: MEMCPY_TYPE.URAM or MEMCPY_TYPE.SCALE_BRAM for QBRAM
            uram_type: URAM section (URAM_SECTION.URAM_A or URAM_B)
            uram_src_addr: Source address in URAM
            dram_dst_addr: Destination address in DRAM
            memcpy_length_bytes: Total bytes to copy (contiguous: any positive
                byte count; stride mode: ``stride_bytes_per_chunk`` and
                ``stride_jump_bytes`` must still be AXI-beat multiples, and
                the length must contain complete chunks. Start
                address is ISA 8-byte and may be mid-beat. Prefer multiples of
                UE_ROW_BYTES when staging through full URAM rows, but it is not required
                for contiguous DMA)
            stride_bytes_per_chunk: Bytes to write per stride (0 = no stride mode)
            stride_jump_bytes: Distance in bytes between start of consecutive writes in DRAM
                              (0 = contiguous, use stride_bytes_per_chunk for the jump)
            inst_pointer_idx: when nonzero, emit PBI-style memcpy (pointer-backed registers are incremented by the immediate value specified in the instruction).

        Example (stride writeback):
            # Write 2 rows (128 bytes each) with 256 byte gaps between them in DRAM
            # Row 0 -> DRAM[0:128], Row 1 -> DRAM[256:384]
            ue.set_stride_mode(128, 256, enable=True)  # Enable stride mode first
            ue.ue_memcpy_to_dram(MEMCPY_TYPE.URAM, URAM_A, 0, dst_addr, 256,
                                 stride_bytes_per_chunk=128, stride_jump_bytes=256)
            ue.wait_queue()
            ue.clear_stride_mode()
        """
        scale_count = 0
        if int(memcpy_type) == int(MEMCPY_TYPE.SCALE_BRAM):
            if uram_src_addr != 0 or uram_type != 0:
                raise ValueError("QBRAM readback starts at source zero")
            if (stride_bytes_per_chunk or stride_jump_bytes or pbi_stride_en
                    or inst_pointer_idx is not None):
                raise ValueError("QBRAM readback requires a literal contiguous transfer")
            beat_bytes = ue_axi_beat_bytes()
            if (memcpy_length_bytes <= 0 or memcpy_length_bytes % beat_bytes
                    or dram_dst_addr % beat_bytes):
                raise ValueError("QBRAM readback length and destination must be AXI-beat aligned")
            scale_count = memcpy_length_bytes // 2
            if scale_count > QBRAM_ELEMENTS:
                raise ValueError(f"QBRAM readback exceeds {QBRAM_ELEMENTS} scale elements")
        if stride_bytes_per_chunk != 0 and inst_pointer_idx is None:
            ue_assert_stride_dma(
                dram_dst_addr, stride_bytes_per_chunk, stride_jump_bytes,
                "ue_memcpy_to_dram", length=memcpy_length_bytes)
        if inst_pointer_idx is not None:
            inst_type = INSTRUCTION_UE_PBI
            encoded_dram_addr = dram_dst_addr
        else:
            inst_type = INSTRUCTION_UE_OP
            encoded_dram_addr = dram_dst_addr
        self.ue_op_descriptor(
            inst_type=inst_type,
            inst_pointer_idx=inst_pointer_idx,
            broadcast_mode=0,
            max_clear_en=0,
            stride_z=1,
            lalu_a=0,
            lalu_b=0,
            lalu_mode=0,
            scalar=0,
            uram_bram=int(memcpy_type),
            uram_section=int(uram_type),
            uram_dst_addr=0,
            dram_to_uram_cpy_start=0,
            uram_wb_addr=0,
            uram_write_src=0,
            mode=UE_MODE.URAM_DRAM_WRITEBACK,
            data_type=0,
            uram_a_start_addr=uram_src_addr,
            uram_b_start_addr=uram_src_addr,
            uram_length=scale_count,
            dma_start_addr=encoded_dram_addr,
            dma_length=memcpy_length_bytes,
            output_size=0,
            bias_adder_en=0,
            stride_bytes_per_chunk=stride_bytes_per_chunk,
            stride_jump_bytes=stride_jump_bytes,
            pbi_stride_en=pbi_stride_en,
        )

    def stride_mode_memcpy_benchmark(self,
                     input_dram_addr: int,
                     output_dram_addr: int,
                     stride_bytes_per_chunk: int,
                     stride_jump_bytes: int,
                     memcpy_length_bytes: int,
                     program_dram_addr: Optional[int] = None) -> Callable[[torch.Tensor], torch.Tensor]:
        """
        Run stride mode memcpy operation using the captured instruction stream.
        """
        bytes_per_element = 2
        total_size = stride_jump_bytes * memcpy_length_bytes // stride_bytes_per_chunk
        print(f"total_size: {total_size}")

        # Start instruction capture
        self.start_capture()

        remaining_bytes = memcpy_length_bytes
        aligned_max_chunk_bytes = (URAM_NEAR_FULL_SIZE // stride_bytes_per_chunk) * stride_bytes_per_chunk
        input_dram_addr_offset = input_dram_addr
        output_dram_addr_offset = output_dram_addr
        while remaining_bytes > 0:
            chunk_bytes = min(remaining_bytes, aligned_max_chunk_bytes)

            stride_enabled_way = True
            if stride_enabled_way:
                self.ue_memcpy_from_dram(
                    input_dram_addr_offset,
                    chunk_bytes,
                    MEMCPY_TYPE.URAM,
                    URAM_START_ADDR,
                    URAM_SECTION.URAM_A.value,
                    stride_bytes_per_chunk=stride_bytes_per_chunk,
                    stride_jump_bytes=stride_jump_bytes,
                )
                self.wait_queue()

                self.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value, URAM_SECTION.URAM_A.value, URAM_START_ADDR, output_dram_addr_offset, chunk_bytes)
                self.wait_queue()
            else:
                print(f"memcpy_length_bytes: {memcpy_length_bytes}")
                print(f"stride_bytes_per_chunk: {stride_bytes_per_chunk}")
                print(f"stride_jump_bytes: {stride_jump_bytes}")
                for i in range(memcpy_length_bytes // stride_bytes_per_chunk):
                    self.ue_memcpy_from_dram(input_dram_addr_offset + i * stride_jump_bytes, stride_bytes_per_chunk, MEMCPY_TYPE.URAM, URAM_START_ADDR + (i * stride_bytes_per_chunk) // UE_VECTOR_SIZE, URAM_SECTION.URAM_A.value)
                    self.wait_queue()

                self.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value, URAM_SECTION.URAM_A.value, URAM_START_ADDR, output_dram_addr_offset, memcpy_length_bytes)
                self.wait_queue()

            remaining_bytes -= chunk_bytes
            input_dram_addr_offset += chunk_bytes * stride_jump_bytes // stride_bytes_per_chunk
            output_dram_addr_offset += chunk_bytes
        # Finish capture and write instruction stream to DRAM
        self.stop_capture()
        self.generate_instruction_halt()

        if program_dram_addr is None:
            program_dram_addr = self.get_program_dram_addr()
            print(f"Using program DRAM address: {program_dram_addr}")
            program_size_bytes = self.write_captured_instructions_to_dram(program_dram_addr)
            self.allocate_program_dram(program_size_bytes)
        else:
            print(f"Using provided program DRAM address: {program_dram_addr}")
            self.write_captured_instructions_to_dram(program_dram_addr)

        def handler(matrix):
            """
            Run permute operation using the captured instruction stream.
            takes matrix dimension (dim_0, dim_1, dim_2) and return (dim_1, dim_0, dim_2)
            """
            # Extract tensor data and check if DMA can be skipped
            if isinstance(matrix, DeviceTensor):
                matrix_data = matrix._data  # Use _data to avoid triggering fetch
                skip_dma = not matrix.needs_dma(input_dram_addr)
                if skip_dma:
                    print(f"[DMA cache hit] Skipping input DMA to {hex(input_dram_addr)}")
                else:
                    print(f"[DMA write] Writing input matrix to {hex(input_dram_addr)}")
            else:
                matrix_data = matrix
                skip_dma = False
                print(f"Please consider using DeviceTensor for DMA cache optimization")

            # Validate input
            if not skip_dma and not isinstance(matrix, DeviceTensor):
                self._validate_storage_tensor(matrix_data)
            copied_dtype = matrix.dtype if isinstance(matrix, DeviceTensor) else matrix_data.dtype

            # Write input matrix to DRAM (skip if DeviceTensor already synced)
            if skip_dma:
                print(f"[DMA cache hit] Skipping input DMA to {hex(input_dram_addr)}")
            else:
                if isinstance(matrix, DeviceTensor):
                    matrix.sync(input_dram_addr) # sync the data to the FPGA DRAM
                else:
                    self.dma_write(self.h2c_device, input_dram_addr, matrix_data.flatten(), total_size)

            # Start executing from DRAM and wait for completion
            self.start_execute_from_dram(program_dram_addr)
            self.wait_queue()
            self.report_timing_and_instruction_count()
            # tranpose is elemental access for each element 1 ops per element
            _gflops, _ = self.report_flop_rate_gflops(memcpy_length_bytes / bytes_per_element)
            print(f"flops: {_gflops:.3f} GFLOPS")

            if isinstance(matrix, DeviceTensor):
                return DeviceTensor((memcpy_length_bytes // stride_bytes_per_chunk, stride_bytes_per_chunk // bytes_per_element), ue=self, dram_addr=output_dram_addr, dtype=copied_dtype)
            else:
                return DeviceTensor((memcpy_length_bytes // stride_bytes_per_chunk, stride_bytes_per_chunk // bytes_per_element), ue=self, dram_addr=output_dram_addr, dtype=copied_dtype).data

        return handler

    def ue_arithmetic_op(self, broadcast_mode: int, max_clear_en: int, stride_z: int,
                   lalu_a: int, lalu_b: int, lalu_mode: int, scalar: int,
                   uram_section: int, uram_dst_addr: int,
                   uram_wb_addr: int,
                   uram_write_src: int, mode: UE_MODE, data_type: int,
                   uram_a_start_addr: int, uram_b_start_addr: int,
                   uram_length: int, dma_start_addr: int, dma_length: int,
                   output_size: int, bias_adder_en: int = 0,
                   stride_bytes_per_chunk: int = 0, stride_jump_bytes: int = 0,
                   wb_padding_select: int = WB_PADDING_ZERO,
                   fmax_context_addr: int = 0,
                   inst_pointer_idx: Optional[int] = None,
                   *, formats: Optional[TensorFormats] = None,
                   ) -> Optional[torch.Tensor]:
        """
        Emit a non-memcpy UE operation as a 256-bit descriptor via :meth:`ue_op_descriptor`.
        Pairs with :meth:`ue_memcpy_from_dram` / :meth:`ue_memcpy_to_dram` for memcpy modes.

        inst_pointer_idx: when nonzero, emit PBI-style UE op (pointer-backed registers are incremented by the immediate value specified in the instruction).

        Returns:
            None (legacy API; no tensor result)
        """
        formats = self._resolve_tensor_formats(formats)
        if mode == UE_MODE.URAM_DRAM_WRITEBACK or mode == UE_MODE.MEMCPY_FROM_DRAM:
            raise ValueError(
                "ue_arithmetic_op does not handle memcpy modes; use ue_memcpy_from_dram() or ue_memcpy_to_dram()"
            )
        inst_type = INSTRUCTION_UE_PBI if inst_pointer_idx is not None else INSTRUCTION_UE_OP
        self.ue_op_descriptor(
            inst_type=inst_type,
            inst_pointer_idx=inst_pointer_idx,
            broadcast_mode=broadcast_mode,
            max_clear_en=max_clear_en,
            stride_z=stride_z,
            lalu_a=lalu_a,
            lalu_b=lalu_b,
            lalu_mode=lalu_mode,
            scalar=scalar,
            uram_bram=MEMCPY_TYPE.URAM.value,
            uram_section=uram_section,
            uram_dst_addr=uram_dst_addr,
            dram_to_uram_cpy_start=0,
            uram_wb_addr=uram_wb_addr,
            uram_write_src=uram_write_src,
            mode=mode,
            data_type=data_type,
            uram_a_start_addr=uram_a_start_addr,
            uram_b_start_addr=uram_b_start_addr,
            uram_length=uram_length,
            dma_start_addr=dma_start_addr,
            dma_length=dma_length,
            output_size=output_size,
            bias_adder_en=bias_adder_en,
            stride_bytes_per_chunk=stride_bytes_per_chunk,
            stride_jump_bytes=stride_jump_bytes,
            wb_padding_select=wb_padding_select,
            fmax_context_addr=fmax_context_addr,
            formats=formats,
        )
        return None

    def dma_to_accelerator_memory(self, dma_address: int, data: torch.Tensor) -> None:
        """DMA data from host memory to accelerator memory"""
        self._validate_storage_tensor(data)
        self.dma_write(self.h2c_device, dma_address, data, data.numel() * 2) # 2 bytes per element

    def dma_from_accelerator_memory(self, dma_address: int, shape: torch.Size, *, dtype=None) -> torch.Tensor:
        """DMA data from accelerator memory to host memory"""
        data = torch.zeros(shape, dtype=torch.bfloat16 if dtype is None else as_storage_format(dtype).dtype).flatten()
        self.dma_read(self.c2h_device, dma_address, data, data.numel() * 2) # 2 bytes per element
        return data.reshape(shape)

    def sram_address_to_uram_address(self, sram_address: int, transfer_bytes: int = 0) -> Tuple[int, int]:
        """Convert a synthetic SRAM byte address to its bank and vector row."""
        # Bank select follows the physical bank boundary (URAM_B_BASE), which
        # half_uram_size does not move.
        if sram_address < 0 or sram_address >= 2 * URAM_B_BASE:
            raise ValueError(f"SRAM address {sram_address:#x} is outside both URAM banks")
        if sram_address % UE_ROW_BYTES:
            raise ValueError(f"SRAM address must be aligned to {UE_ROW_BYTES} bytes")
        bank, offset = divmod(sram_address, URAM_B_BASE)
        if offset >= URAM_BANK_BYTES or (URAM_BANK_BYTES < URAM_B_BASE
                                         and offset + transfer_bytes > URAM_BANK_BYTES):
            raise ValueError(f"SRAM address {sram_address:#x}, {transfer_bytes} bytes, exceeds "
                             f"{URAM_SECTION(bank).name} capacity of {URAM_BANK_BYTES} bytes")
        return URAM_SECTION(bank), offset // UE_ROW_BYTES

    # -------------------------------------------------------------------------
    # Wrappers for UE eltwise and broadcast ops (wrap ue_arithmetic_op with fixed mode)
    # Used by user_dma_ops.py eltwise_op, eltwise_add, eltwise_mul, broadcast_op.
    # -------------------------------------------------------------------------

    def accelerator_memory_to_scale_sram(self, accelerator_dram_address: int, element_size: int) -> None:
        """DMA data from accelerator memory to scale SRAM"""
        element_size_bytes = element_size * 2
        self.ue_memcpy_from_dram(accelerator_dram_address, element_size_bytes, MEMCPY_TYPE.BRAM.value, 0, 0)

    def accelerator_memory_to_sram(
        self,
        accelerator_dram_address: int,
        sram_address: int,
        element_size: int,
        stride_bytes_per_chunk: int = 0,
        stride_jump_bytes: int = 0,
        inst_pointer_idx: Optional[int] = None,
        memcpy_length_bytes: Optional[int] = None,
        general_reg_src: Optional[int] = None,
    ) -> None:
        """
        DMA data from accelerator memory to SRAM (URAM).

        Default (``inst_pointer_idx == 0``): ``accelerator_dram_address`` is the absolute DRAM
        source address; transfer size is ``memcpy_length_bytes`` if given, else ``element_size * 2``
        bytes (bf16 elements).

        Pointer mode (``inst_pointer_idx != 0``): emit a PBI-backed memcpy. The first length field
        in the descriptor is ``accelerator_dram_address`` (DRAM pointer **increment** / delta in
        bytes, not an absolute address). The second is ``memcpy_length_bytes`` if given, else
        ``element_size * 2``. **You must issue** :meth:`generate_instruction_pbi_init` first for
        the same pointer index so base address and length live in the pointer row.

        ``general_reg_src`` builds that PBI sequence internally and sources the
        DRAM base from the named GPR. For a strided register-based read, the
        chunk and jump values are stored in that same pointer row because
        UE_PBI execution sources both fields from the row, not from descriptor
        immediates.

        """
        nbytes = element_size * 2 if memcpy_length_bytes is None else memcpy_length_bytes
        uram_type, uram_start_addr = self.sram_address_to_uram_address(
            sram_address, nbytes if inst_pointer_idx is None else 0)
        if stride_bytes_per_chunk != 0 and inst_pointer_idx is None:
            ue_assert_stride_dma(
                accelerator_dram_address, stride_bytes_per_chunk, stride_jump_bytes,
                "accelerator_memory_to_sram", length=nbytes)
        if general_reg_src is not None:
            if inst_pointer_idx is not None:
                raise ValueError("general_reg_src and inst_pointer_idx are mutually exclusive")
            pbi_stride_en = stride_jump_bytes > 0
            if pbi_stride_en:
                ue_assert_stride_fields_fit(
                    stride_bytes_per_chunk, stride_jump_bytes,
                    "accelerator_memory_to_sram")
            ptr = self.alloc_inst_ptr()
            try:
                self.generate_instruction_pbi_init(
                    dma_length=nbytes,
                    output_size=stride_bytes_per_chunk if pbi_stride_en else 0,
                    uram_dst_addr=uram_start_addr,
                    stride_jump=stride_jump_bytes if pbi_stride_en else 0,
                    inst_pointer_idx=ptr)
                self.generate_instruction_pbi_inc(
                    inst_pointer_idx=ptr, pbi_field_select=PBI_FIELD.DRAM_ADDR,
                    general_reg_src=general_reg_src)
                self.ue_memcpy_from_dram(
                    0, 0, MEMCPY_TYPE.URAM.value, 0, uram_type.value,
                    inst_pointer_idx=ptr, pbi_stride_en=pbi_stride_en)
            finally:
                self.release_inst_ptr(ptr)
            return
        self.ue_memcpy_from_dram(
            accelerator_dram_address,
            nbytes,
            MEMCPY_TYPE.URAM.value,
            uram_start_addr,
            uram_type.value,
            stride_bytes_per_chunk=stride_bytes_per_chunk,
            stride_jump_bytes=stride_jump_bytes,
            inst_pointer_idx=inst_pointer_idx,
        )

    def sram_to_accelerator_memory(
        self,
        sram_address: int,
        accelerator_dram_address: int,
        element_size: int,
        stride_bytes_per_chunk: int = 0,
        stride_jump_bytes: int = 0,
        inst_pointer_idx: Optional[int] = None,
        memcpy_length_bytes: Optional[int] = None,
        general_reg_src: Optional[int] = None,
    ) -> None:
        """
        DMA data from SRAM (URAM) to accelerator memory.

        Default (``inst_pointer_idx == 0``): ``accelerator_dram_address`` is the absolute DRAM
        destination; transfer size is ``memcpy_length_bytes`` if given, else ``element_size * 2``.

        Pointer mode (``inst_pointer_idx != 0``): ``accelerator_dram_address`` is the DRAM pointer
        **increment** for the writeback descriptor field; length is ``memcpy_length_bytes`` if
        given, else ``element_size * 2``. **Requires** a prior :meth:`generate_instruction_pbi_init`
        for that pointer index.

        """
        nbytes = element_size * 2 if memcpy_length_bytes is None else memcpy_length_bytes
        uram_type, uram_start_addr = self.sram_address_to_uram_address(
            sram_address, nbytes if inst_pointer_idx is None else 0)
        if stride_bytes_per_chunk != 0 and inst_pointer_idx is None:
            ue_assert_stride_dma(
                accelerator_dram_address, stride_bytes_per_chunk, stride_jump_bytes,
                "sram_to_accelerator_memory", length=nbytes)
        if general_reg_src is not None:
            if inst_pointer_idx is not None:
                raise ValueError("general_reg_src and inst_pointer_idx are mutually exclusive")
            ptr = self.alloc_inst_ptr()
            try:
                self.generate_instruction_pbi_init(
                    dma_length=nbytes, uram_a_start_addr=uram_start_addr,
                    uram_b_start_addr=uram_start_addr, inst_pointer_idx=ptr)
                self.generate_instruction_pbi_inc(
                    inst_pointer_idx=ptr, pbi_field_select=PBI_FIELD.DRAM_ADDR,
                    general_reg_src=general_reg_src)
                self.ue_memcpy_to_dram(
                    MEMCPY_TYPE.URAM.value, uram_type.value, 0, 0, 0,
                    inst_pointer_idx=ptr)
            finally:
                self.release_inst_ptr(ptr)
            return
        self.ue_memcpy_to_dram(
            MEMCPY_TYPE.URAM.value,
            uram_type.value,
            uram_start_addr,
            accelerator_dram_address,
            nbytes,
            stride_bytes_per_chunk=stride_bytes_per_chunk,
            stride_jump_bytes=stride_jump_bytes,
            inst_pointer_idx=inst_pointer_idx,
        )

    def accelerator_memcpy(
        self,
        dram_src_addr: int,
        dram_dst_addr: int,
        size_in_bytes: int,
        gr_src_addr: Optional[int] = None,
        gr_dst_addr: Optional[int] = None,
    ) -> None:
        """DRAM-to-DRAM copy via URAM[0] as a temporary staging buffer.

        If ``gr_src_addr`` is provided the source address is taken from ISA register
        ``gr_src_addr`` at runtime and ``dram_src_addr`` is ignored (pass 0).
        If ``gr_dst_addr`` is provided the destination address is taken from ISA register
        ``gr_dst_addr`` at runtime and ``dram_dst_addr`` is ignored (pass 0).
        """
        if size_in_bytes < 0:
            raise ValueError("DRAM copy length must be nonnegative")
        # The full-depth configuration reserves its final row for the DMA flush.
        tile = ue_dot_z_rows() * UE_ROW_BYTES
        offsets = range(0, max(1, size_in_bytes), tile)
        if (gr_src_addr is None and gr_dst_addr is None
                and dram_src_addr < dram_dst_addr < dram_src_addr + size_in_bytes):
            offsets = reversed(offsets)

        # Register operands hold word addresses. Reuse one temporary for the
        # read and write cursors, leaving both caller-owned registers intact.
        temp = None
        if size_in_bytes > tile and (gr_src_addr is not None or gr_dst_addr is not None):
            temp = self.alloc_isa_reg()

        def address(base, register, offset):
            if register is None:
                return base + offset, None
            if offset == 0:
                return 0, register
            self.generate_instruction_add_imm(register, offset >> 3, temp)
            return 0, temp

        try:
            for offset in offsets:
                length = min(tile, size_in_bytes - offset)
                source, read_reg = address(dram_src_addr, gr_src_addr, offset)
                self.accelerator_memory_to_sram(
                    source, 0, 0, memcpy_length_bytes=length, general_reg_src=read_reg)
                destination, write_reg = address(dram_dst_addr, gr_dst_addr, offset)
                self.sram_to_accelerator_memory(
                    0, destination, 0, memcpy_length_bytes=length, general_reg_src=write_reg)
        finally:
            if temp is not None:
                self.release_isa_reg()

    def accelerator_memory_to_bias_sram(
        self,
        accelerator_dram_address: int,
        element_size: int,
        inst_pointer_idx: Optional[int] = None,
    ) -> None:
        """Copy from accelerator DRAM to bias BRAM. element_size is in elements (bf16 = 2 bytes per element).

        ``inst_pointer_idx``: when provided, emit PBI-style memcpy (pointer-backed increment).
        """
        size_bytes = element_size * 2
        assert size_bytes <= BIAS_BRAM_SIZE_BYTES, f"size_bytes={size_bytes} must be less than or equal to BIAS_BRAM_SIZE_BYTES={BIAS_BRAM_SIZE_BYTES}"
        self.ue_memcpy_from_dram(
            accelerator_dram_address,
            size_bytes,
            MEMCPY_TYPE.BIAS_BRAM.value,
            0,
            0,
            inst_pointer_idx=inst_pointer_idx,
        )

    # Element-wise operations ---------------------------------------------------
    def start_queue_eltwise(
        self,
        mode: UE_MODE,
        uram_a_start_addr: int,
        uram_b_start_addr: int,
        uram_wb_addr: int,
        uram_section: int,
        row_size: int,
        inst_pointer_idx: Optional[int] = None,
        *, formats: Optional[TensorFormats] = None,
    ) -> Optional[torch.Tensor]:
        """
        Start queue for element-wise op: ELTWISE_ADD, ELTWISE_MUL, or ELTWISE_SUB.
        Wraps :meth:`ue_arithmetic_op` with standard eltwise parameters.

        ``inst_pointer_idx`` is forwarded when provided (PBI / UE_OP_REG path); default ``None`` keeps
        prior behavior.
        """
        formats = self._resolve_tensor_formats(formats)
        if mode not in (UE_MODE.ELTWISE_ADD, UE_MODE.ELTWISE_MUL, UE_MODE.ELTWISE_SUB):
            raise ValueError(f"Invalid eltwise mode: {mode}. Use ELTWISE_ADD, ELTWISE_MUL, or ELTWISE_SUB.")
        self.ue_arithmetic_op(
            0,  # broadcast_mode
            0,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.BYPASS.value,  # lalu_mode
            0,  # scalar (not used)
            uram_section,
            0,  # uram_dst_addr
            uram_wb_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # uram_write_src
            mode,
            0,  # data_type
            uram_a_start_addr,
            uram_b_start_addr,
            row_size,
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            inst_pointer_idx=inst_pointer_idx,
            formats=formats,
        )

    def eltwise_add_core(self, vector_A_sram_start_addr: int, vector_B_sram_start_addr: int, vector_C_sram_wb_addr: int,
                                element_size: int,
                                *, formats: Optional[TensorFormats] = None) -> Optional[torch.Tensor]:
        """Start queue for element-wise add. Wraps ue_arithmetic_op with UE_MODE.ELTWISE_ADD."""
        formats = self._resolve_tensor_formats(formats)
        row_size = (element_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        vector_A_uram_type, vector_A_uram_start_addr = self.sram_address_to_uram_address(vector_A_sram_start_addr)
        vector_B_uram_type, vector_B_uram_start_addr = self.sram_address_to_uram_address(vector_B_sram_start_addr)
        assert vector_A_uram_type != vector_B_uram_type, "vector_A_sram_start_addr and vector_B_sram_start_addr must be in the different URAMs"
        if vector_A_uram_type == URAM_SECTION.URAM_A:
            uram_a_start_addr = vector_A_uram_start_addr
            uram_b_start_addr = vector_B_uram_start_addr
        else:
            formats = formats.with_formats(a=formats.b, b=formats.a)
            uram_a_start_addr = vector_B_uram_start_addr
            uram_b_start_addr = vector_A_uram_start_addr
        uram_wb_type, uram_wb_addr = self.sram_address_to_uram_address(vector_C_sram_wb_addr)
        self.start_queue_eltwise(
            UE_MODE.ELTWISE_ADD,
            uram_a_start_addr, uram_b_start_addr,
            uram_wb_addr, uram_wb_type.value, row_size,
            formats=formats,
        )

    def eltwise_mul_core(self, vector_A_sram_start_addr: int, vector_B_sram_start_addr: int, vector_C_sram_wb_addr: int,
                                element_size: int,
                                *, formats: Optional[TensorFormats] = None) -> Optional[torch.Tensor]:
        """Start queue for element-wise multiply. Wraps ue_arithmetic_op with UE_MODE.ELTWISE_MUL."""
        formats = self._resolve_tensor_formats(formats)
        row_size = (element_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        vector_A_uram_type, vector_A_uram_start_addr = self.sram_address_to_uram_address(vector_A_sram_start_addr)
        vector_B_uram_type, vector_B_uram_start_addr = self.sram_address_to_uram_address(vector_B_sram_start_addr)
        assert vector_A_uram_type != vector_B_uram_type, "vector_A_sram_start_addr and vector_B_sram_start_addr must be in the different URAMs"
        if vector_A_uram_type == URAM_SECTION.URAM_A:
            uram_a_start_addr = vector_A_uram_start_addr
            uram_b_start_addr = vector_B_uram_start_addr
        else:
            formats = formats.with_formats(a=formats.b, b=formats.a)
            uram_a_start_addr = vector_B_uram_start_addr
            uram_b_start_addr = vector_A_uram_start_addr
        uram_wb_type, uram_wb_addr = self.sram_address_to_uram_address(vector_C_sram_wb_addr)
        self.start_queue_eltwise(
            UE_MODE.ELTWISE_MUL,
            uram_a_start_addr, uram_b_start_addr,
            uram_wb_addr, uram_wb_type.value, row_size,
            formats=formats,
        )

    def eltwise_sub_core(self, vector_A_sram_start_addr: int, vector_B_sram_start_addr: int, vector_C_sram_wb_addr: int,
                                element_size: int,
                                *, formats: Optional[TensorFormats] = None) -> Optional[torch.Tensor]:
        """Start queue for element-wise subtract (A - B). Wraps ue_arithmetic_op with UE_MODE.ELTWISE_SUB.

        A must live in URAM_A and B in URAM_B (order matters: SUB is non-commutative).
        """
        formats = self._resolve_tensor_formats(formats)
        row_size = (element_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        vector_A_uram_type, vector_A_uram_start_addr = self.sram_address_to_uram_address(vector_A_sram_start_addr)
        vector_B_uram_type, vector_B_uram_start_addr = self.sram_address_to_uram_address(vector_B_sram_start_addr)
        assert vector_A_uram_type == URAM_SECTION.URAM_A, \
            "eltwise_sub_core: minuend (vector_A) must be in URAM_A"
        assert vector_B_uram_type == URAM_SECTION.URAM_B, \
            "eltwise_sub_core: subtrahend (vector_B) must be in URAM_B"
        uram_wb_type, uram_wb_addr = self.sram_address_to_uram_address(vector_C_sram_wb_addr)
        self.start_queue_eltwise(
            UE_MODE.ELTWISE_SUB,
            vector_A_uram_start_addr, vector_B_uram_start_addr,
            uram_wb_addr, uram_wb_type.value, row_size,
            formats=formats,
        )

    def _validate_addr_gprs(self, fn: str, gpr_M_reg: Optional[int], addr_gprs: dict) -> None:
        """Shared validation for optional gpr_*_addr params: each must be a GPR index 1..63,
        distinct from ``gpr_M_reg`` (the row-count register) and from each other. ``None`` entries
        (literal-address fallback) are skipped. ``addr_gprs`` maps param-name -> reg-or-None."""
        for _name, _reg in addr_gprs.items():
            if _reg is None:
                continue
            if not (1 <= _reg <= 63):
                raise ValueError(f"{fn}: {_name} must be a GPR index 1..63, got {_reg}")
            if gpr_M_reg is not None and _reg == gpr_M_reg:
                raise ValueError(
                    f"{fn}: {_name}={_reg} collides with gpr_M_reg={gpr_M_reg}; address GPRs "
                    "must be distinct from the row-count GPR"
                )
        _provided = [_r for _r in addr_gprs.values() if _r is not None]
        if len(set(_provided)) != len(_provided):
            raise ValueError(f"{fn}: address GPRs must be distinct from each other, got {addr_gprs}")

    def _pbi_override_dram_base_from_gpr(self, inst_pointer_idx: int, gpr_addr_reg: int) -> None:
        """Emit one PBI_MODE_REG override that replaces PBI pointer ``inst_pointer_idx``'s
        DRAM_ADDR base with the **word** address (``byte_addr >> 3``) held in ISA GPR
        ``gpr_addr_reg``.

        Must be emitted once, AFTER the pointer's ``generate_instruction_pbi_init`` and BEFORE
        the hardware loop, so the in-loop ``PBI_INC`` row strides still advance from the
        GPR-sourced base. This is the shared mechanism that lets a single captured program serve
        any DRAM placement (caller re-primes the GPR before each replay). The +0 INC deltas leave
        every other pointer field untouched; only DRAM_ADDR is overridden.
        """
        self.generate_instruction_pbi_inc(
            dram_shared_addr=0,
            dma_length=0,
            output_size=0,
            uram_length=0,
            uram_a_start_addr=0,
            uram_b_start_addr=0,
            uram_wb_addr=0,
            uram_dst_addr=0,
            fmax_context_addr=0,
            inst_pointer_idx=inst_pointer_idx,
            general_reg_src=gpr_addr_reg,
            pbi_field_select=PBI_FIELD.DRAM_ADDR,
        )

    def eltwise_core_dram(
        self,
        M: int,
        N: int,
        dram_a: int,
        dram_b: Optional[int],
        dram_out: int,
        mode: UE_MODE,
        gpr_M_reg: Optional[int] = None,
        scalar: float = None,
        gpr_a_addr: Optional[int] = None,
        gpr_b_addr: Optional[int] = None,
        gpr_out_addr: Optional[int] = None,
        gpr_N_reg: Optional[int] = None,
        gpr_scalar_reg: Optional[int] = None,
        *, formats: Optional[TensorFormats] = None,
    ) -> int:
        """Dispatches to the dynamic core when any runtime register is supplied.

        - Any runtime dimension, address, or scalar GPR: :meth:`eltwise_core_dram_dynamic` —
          runtime **M and N**, all modes (vector ELTWISE_ADD/MUL/SUB and broadcast MUL/ADD_BROADCAST).
          Missing M/N registers are allocated and seeded from the compile-time values.
        - No runtime GPRs (default): :meth:`eltwise_core_dram_legacy` — compile-time ``m_chunk``
          tiling, no GPR needed.

        Vector modes (ELTWISE_ADD/MUL/SUB): ``dram_b`` required, ``scalar`` ignored.
        Broadcast modes (MUL_BROADCAST/ADD_BROADCAST): ``scalar`` required, ``dram_b`` must be None.

        ``gpr_a_addr`` / ``gpr_b_addr`` / ``gpr_out_addr`` (dynamic path only) optionally source each
        DRAM base from a GPR (word address, ``byte >> 3``) so one captured program serves any
        placement. They require ``gpr_M_reg`` to be set. ``gpr_scalar_reg`` (MUL_BROADCAST only)
        writes shared PBI field 11, interpreted as ``lalu_scalar`` by arithmetic UE_PBI.

        Returns ``M * N`` (one flop per output element).
        """
        formats = self._resolve_tensor_formats(formats)
        if any(r is not None for r in (gpr_M_reg, gpr_N_reg, gpr_a_addr, gpr_b_addr,
                                       gpr_out_addr, gpr_scalar_reg)):
            seeded_regs = []
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_M_reg)
                self.generate_instruction_add_set(gpr_M_reg, M)
            if gpr_N_reg is None:
                gpr_N_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_N_reg)
                self.generate_instruction_add_set(gpr_N_reg, N)
            result = self.eltwise_core_dram_dynamic(
                M=M, N=N,
                dram_a=dram_a, dram_b=dram_b, dram_out=dram_out,
                mode=mode, scalar=scalar,
                gpr_M_reg=gpr_M_reg, gpr_N_reg=gpr_N_reg,
                gpr_a_addr=gpr_a_addr,
                gpr_b_addr=gpr_b_addr,
                gpr_out_addr=gpr_out_addr,
                gpr_scalar_reg=gpr_scalar_reg,
                formats=formats,
            )
            for _ in seeded_regs:
                self.release_isa_reg()
            return result
        return self.eltwise_core_dram_legacy(
            M=M, N=N,
            dram_a=dram_a, dram_b=dram_b, dram_out=dram_out,
            mode=mode, scalar=scalar,
            formats=formats,
        )


    def eltwise_core_dram_legacy(
        self,
        M: int,
        N: int,
        dram_a: int,
        dram_b: Optional[int],
        dram_out: int,
        mode: UE_MODE,
        scalar: float = None,
        *, formats: Optional[TensorFormats] = None,
    ) -> int:
        """
        Element-wise op on ``[M, N]`` tensors in DRAM with compile-time vertical tiling.

        Vector modes (ELTWISE_ADD/MUL/SUB): ``dram_b`` required. Tiles are Python-unrolled
        (no ISA loop, no jumps).
        Broadcast modes (MUL_BROADCAST/ADD_BROADCAST): ``scalar`` required, ``dram_b`` None.
        Each row is loaded to URAM_A and the scalar broadcast is applied in-place.

        **Staging (fixed):** A at ``0x00000`` (URAM_A), B at ``URAM_B_BASE`` (URAM_B) for vector modes.
        """
        formats = self._resolve_tensor_formats(formats)
        _VECTOR_MODES = (UE_MODE.ELTWISE_ADD, UE_MODE.ELTWISE_MUL, UE_MODE.ELTWISE_SUB)
        _BROADCAST_MODES = (UE_MODE.MUL_BROADCAST, UE_MODE.ADD_BROADCAST)
        fn = "eltwise_core_dram_legacy"
        if mode not in _VECTOR_MODES + _BROADCAST_MODES:
            raise ValueError(f"{fn}: unsupported mode {mode!r}")
        is_broadcast = mode in _BROADCAST_MODES
        if is_broadcast:
            if scalar is None:
                raise ValueError(f"{fn}: scalar required for {mode!r}")
            if dram_b is not None:
                raise ValueError(f"{fn}: dram_b must be None for broadcast modes")
        else:
            if dram_b is None:
                raise ValueError(f"{fn}: dram_b required for {mode!r}")
        if M < 1 or N < 1:
            raise ValueError(f"{fn}: require M>=1 and N>=1, got M={M}, N={N}")
        if N % UE_VECTOR_SIZE != 0:
            raise ValueError(f"{fn}: N must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}, got N={N}")
        if N > URAM_NEAR_FULL_ELEMENTS:
            raise ValueError(
                f"{fn}: N={N} exceeds near-full URAM row ({URAM_NEAR_FULL_ELEMENTS} BF16 slots)."
            )

        def _emit_tile(elements: int) -> None:
            if mode == UE_MODE.ELTWISE_ADD:
                self.eltwise_add_core(0x00000, URAM_B_BASE, 0x00000, elements, formats=formats)
            elif mode == UE_MODE.ELTWISE_MUL:
                self.eltwise_mul_core(0x00000, URAM_B_BASE, 0x00000, elements, formats=formats)
            elif mode == UE_MODE.ELTWISE_SUB:
                self.eltwise_sub_core(0x00000, URAM_B_BASE, 0x00000, elements, formats=formats)
            elif mode == UE_MODE.MUL_BROADCAST:
                self.broadcast_mul(scalar=scalar, sram_start_addr=0x00000,
                                   sram_wb_addr=0x00000, element_size=elements,
                                   formats=formats)
            else:  # ADD_BROADCAST
                self.broadcast_add(scalar=scalar, sram_start_addr=0x00000, sram_wb_addr=0x00000, element_size=elements, formats=formats)

        m_chunk = URAM_NEAR_FULL_ELEMENTS // N
        if m_chunk < 1:
            raise ValueError(
                f"{fn}: N={N} too large; need at least one row within URAM_NEAR_FULL_ELEMENTS={URAM_NEAR_FULL_ELEMENTS}."
            )

        for i, m_take in self.chunk_ranges(M, m_chunk):
            byte_off = i * N * 2
            elements = m_take * N
            self.accelerator_memory_to_sram(
                accelerator_dram_address=dram_a + byte_off,
                sram_address=0x00000,
                element_size=elements,
            )
            if not is_broadcast:
                self.accelerator_memory_to_sram(
                    accelerator_dram_address=dram_b + byte_off,
                    sram_address=URAM_B_BASE,
                    element_size=elements,
                )
            _emit_tile(elements)
            self.sram_to_accelerator_memory(
                sram_address=0x00000,
                accelerator_dram_address=dram_out + byte_off,
                element_size=elements,
            )

        return M * N

    def eltwise_core_dram_pbi(
        self,
        M: int,
        N: int,
        dram_a: int,
        dram_b: Optional[int],
        dram_out: int,
        mode: UE_MODE,
        gpr_M_reg: int,
        scalar: float = None,
        gpr_a_addr: Optional[int] = None,
        gpr_b_addr: Optional[int] = None,
        gpr_out_addr: Optional[int] = None,
        gpr_scalar_reg: Optional[int] = None,
    ) -> int:
        # DEPRECATED REFERENCE ONLY: deliberately unreachable, even under ``python -O``.
        raise RuntimeError("eltwise_core_dram_pbi is deprecated; use eltwise_core_dram_dynamic")
        """
        PBI BF16 element-wise op on ``[M, N]`` DRAM tensors (**no vertical tiling**).

        ``gpr_scalar_reg`` (broadcast modes only): GPR holding the bf16 bit-pattern of a **runtime**
        broadcast scalar. Software initializes a complete compute pointer row and writes this GPR
        to shared field 11 using ``PBI_FIELD.LALU_SCALAR``; the broadcast is a normal UE_PBI.
        ``None`` uses the baked immediate ``scalar``.

        Vector modes (ELTWISE_ADD/MUL/SUB): ``dram_b`` required. Loads A→URAM_A, B→URAM_B,
        applies op, stores result.
        Broadcast modes (MUL_BROADCAST/ADD_BROADCAST): ``scalar`` required, ``dram_b`` must be
        None. Loads A→URAM_A, applies scalar broadcast in-place, stores result. No ptr_b allocated.

        Loads/processes/stores **one row per ISA iteration**: ``dma_length = N * 2`` bytes per PBI op,
        DRAM strides ``row_bytes`` each iteration via hardware loop counters (:meth:`loop_start` /
        :meth:`loop_end`). An abs-jump anchor is emitted before the loop so the rel-JNZ from
        ``loop_end`` always lands within the 512-instruction i-cache window.
        No ``m_chunk`` / remnant tail path unlike :meth:`eltwise_core_dram`.

        Requires ``N <= URAM_NEAR_FULL_ELEMENTS`` so one row fits staging.

        **Staging (fixed):** A at ``0x00000``, B at ``URAM_B_BASE``, output reuses A.

        **Batch dimension / M (dynamic, required):**
        ``gpr_M_reg`` is a **required** GPR index 1..15 holding the runtime row count. Caller
        must prime that register beforehand (typically with ``ADD_SET``). The hardware loop
        runs for whatever value that register holds at execute time; ``M`` is still required
        as a compile-time argument purely for FLOPs accounting / asserts — the captured
        program contains no static reference to ``M``.

        **DRAM base addresses (optional dynamic):**
        ``gpr_a_addr`` / ``gpr_b_addr`` / ``gpr_out_addr`` are optional GPR indices (1..63). When
        a GPR is provided, the corresponding pointer's **base** is sourced from that register at
        execute time instead of the ``dram_a`` / ``dram_b`` / ``dram_out`` literal, so a single
        captured program can be replayed against any DRAM placement by re-priming the GPR before
        each replay. The GPR must hold the **word** address (``byte_addr >> 3``, the PBI
        DRAM_ADDR format — same convention as :meth:`matmat_mul_core_dynamic`). Mechanism: a
        one-shot ``PBI_MODE_REG`` override (``PBI_FIELD.DRAM_ADDR``) emitted once after the
        pointer init replaces the literal base with the GPR value; the in-loop ``PBI_INC`` row
        strides still advance it. When a GPR is ``None`` the literal base is used and **no extra
        instruction is emitted** (byte-for-byte identical to the legacy captured program). The
        per-iteration row stride (``N*2``) stays a compile-time immediate; only the base moves.

        Returns:
            ``M * N`` (one flop per output BF16 element). Since ``M`` is FLOPs-accounting only,
            callers feeding this to :meth:`report_flop_rate_gflops` should pass the realized
            row count separately if it differs from the compile-time ``M``.
        """
        fn = "eltwise_core_dram_pbi"
        _VECTOR_MODES = (UE_MODE.ELTWISE_ADD, UE_MODE.ELTWISE_MUL, UE_MODE.ELTWISE_SUB)
        _BROADCAST_MODES = (UE_MODE.MUL_BROADCAST, UE_MODE.ADD_BROADCAST)
        if mode not in _VECTOR_MODES + _BROADCAST_MODES:
            raise ValueError(
                f"{fn}: mode must be ELTWISE_ADD/MUL/SUB or MUL_BROADCAST/ADD_BROADCAST, got {mode!r}"
            )
        is_broadcast = mode in _BROADCAST_MODES
        if is_broadcast:
            if scalar is None:
                raise ValueError(f"{fn}: scalar required for {mode!r}")
            if dram_b is not None:
                raise ValueError(f"{fn}: dram_b must be None for broadcast modes, got {dram_b:#x}")
        else:
            if dram_b is None:
                raise ValueError(f"{fn}: dram_b required for {mode!r}")
        if M < 1 or N < 1:
            raise ValueError(f"{fn}: require M>=1 and N>=1, got M={M}, N={N}")
        if N % UE_VECTOR_SIZE != 0:
            raise ValueError(
                f"{fn}: N must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}, got N={N}"
            )
        if N > URAM_NEAR_FULL_ELEMENTS:
            raise ValueError(
                f"{fn}: N={N} exceeds URAM_NEAR_FULL_ELEMENTS={URAM_NEAR_FULL_ELEMENTS}; "
                "one row must fit staging."
            )
        if not (1 <= gpr_M_reg <= 15):
            raise ValueError(
                f"{fn}: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}"
            )
        self._validate_addr_gprs(fn, gpr_M_reg, {"gpr_a_addr": gpr_a_addr})
        self._validate_addr_gprs(fn, gpr_M_reg, {"gpr_b_addr": gpr_b_addr})
        self._validate_addr_gprs(fn, gpr_M_reg, {"gpr_out_addr": gpr_out_addr})
        if gpr_scalar_reg is not None:
            if mode != UE_MODE.MUL_BROADCAST:
                raise ValueError(f"{fn}: gpr_scalar_reg is only supported for MUL_BROADCAST, got {mode!r}")
            if not (1 <= gpr_scalar_reg <= 63):
                raise ValueError(f"{fn}: gpr_scalar_reg must be a GPR index 1..63, got {gpr_scalar_reg}")

        row_bytes = N * 2
        ptr_scalar = None  # complete UE_PBI compute row for a runtime broadcast scale

        def _emit_row() -> None:
            if mode == UE_MODE.ELTWISE_ADD:
                self.eltwise_add_core(0x00000, URAM_B_BASE, 0x00000, N)
            elif mode == UE_MODE.ELTWISE_MUL:
                self.eltwise_mul_core(0x00000, URAM_B_BASE, 0x00000, N)
            elif mode == UE_MODE.ELTWISE_SUB:
                self.eltwise_sub_core(0x00000, URAM_B_BASE, 0x00000, N)
            elif mode == UE_MODE.MUL_BROADCAST:
                if ptr_scalar is None:
                    self.broadcast_mul(scalar=scalar, sram_start_addr=0x00000,
                                       sram_wb_addr=0x00000, element_size=N)
                else:
                    # All runtime state is already in ptr_scalar. Zero descriptor fields are PBI
                    # increments, so the pointer row remains unchanged across loop iterations.
                    self.broadcast_mul(scalar=0.0, sram_start_addr=0x00000,
                                       sram_wb_addr=0x00000, element_size=0,
                                       inst_pointer_idx=ptr_scalar)
            else:  # ADD_BROADCAST
                self.broadcast_add(scalar=scalar, sram_start_addr=0x00000, sram_wb_addr=0x00000, element_size=N)

        _, a_uram_row = self.sram_address_to_uram_address(0x00000)
        _, b_uram_row = self.sram_address_to_uram_address(URAM_B_BASE)
        _, out_uram_row = self.sram_address_to_uram_address(0x00000)

        ptr_a = self.alloc_inst_ptr()
        ptr_b = self.alloc_inst_ptr() if not is_broadcast else None
        ptr_out = self.alloc_inst_ptr()

        self.generate_instruction_pbi_init(
            dram_shared_addr=dram_a,
            dma_length=row_bytes,
            output_size=0,
            uram_length=0,
            uram_a_start_addr=0,
            uram_b_start_addr=0,
            uram_wb_addr=0,
            uram_dst_addr=a_uram_row,
            fmax_context_addr=0,
            inst_pointer_idx=ptr_a,
        )
        if ptr_b is not None:
            self.generate_instruction_pbi_init(
                dram_shared_addr=dram_b,
                dma_length=row_bytes,
                output_size=0,
                uram_length=0,
                uram_a_start_addr=0,
                uram_b_start_addr=0,
                uram_wb_addr=0,
                uram_dst_addr=b_uram_row,
                fmax_context_addr=0,
                inst_pointer_idx=ptr_b,
            )
        self.generate_instruction_pbi_init(
            dram_shared_addr=dram_out,
            dma_length=row_bytes,
            output_size=0,
            uram_length=0,
            uram_a_start_addr=out_uram_row,
            uram_b_start_addr=out_uram_row,
            uram_wb_addr=0,
            uram_dst_addr=0,
            fmax_context_addr=0,
            inst_pointer_idx=ptr_out,
        )

        # Optional: override each pointer's BASE from an ISA GPR (word address = byte >> 3) so
        # one captured program serves any DRAM placement. PBI_MODE_REG replaces the DRAM_ADDR
        # field with the GPR value once here (before the loop); the in-loop PBI_INC row strides
        # still advance the pointer. Emitted only for the GPRs the caller supplied, so the
        # all-None case captures a byte-for-byte identical program to before.
        _gpr_pairs = [(ptr_a, gpr_a_addr), (ptr_out, gpr_out_addr)]
        if ptr_b is not None:
            _gpr_pairs.append((ptr_b, gpr_b_addr))
        for _ptr_idx, _gpr_addr in _gpr_pairs:
            if _gpr_addr is not None:
                self._pbi_override_dram_base_from_gpr(_ptr_idx, _gpr_addr)

        # Runtime broadcast scale: initialize a complete arithmetic pointer row. Field 11 is the
        # LALU scalar for UE_PBI arithmetic modes; field 10 supplies the Y-row stride.
        if ptr_scalar is None and gpr_scalar_reg is not None:
            ptr_scalar = self.alloc_inst_ptr()
            self.generate_instruction_pbi_init(
                uram_length=N // UE_VECTOR_SIZE,
                uram_a_start_addr=a_uram_row,
                uram_wb_addr=out_uram_row,
                uram_row_stride_z=1,
                inst_pointer_idx=ptr_scalar,
            )
            self.generate_instruction_pbi_inc(
                general_reg_src=gpr_scalar_reg,
                pbi_field_select=PBI_FIELD.LALU_SCALAR,
                inst_pointer_idx=ptr_scalar,
            )

        # Abs-jump anchor: reloads i-cache so the RELA_JNZ from loop_end() lands within
        # the 512-instruction window.
        program_dram_start_addr = self.get_program_dram_addr()
        cur_inst_count = self.capture_count
        self.generate_instruction_jump_abs(
            ue_35bit_addr_shifter(
                program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES
            )
        )
        self.loop_start(loop_cnt=M, gpr_loop_cnt=gpr_M_reg)

        self.accelerator_memory_to_sram(
            accelerator_dram_address=row_bytes,
            sram_address=0x00000,
            element_size=0,
            inst_pointer_idx=ptr_a,
        )
        if ptr_b is not None:
            self.accelerator_memory_to_sram(
                accelerator_dram_address=row_bytes,
                sram_address=URAM_B_BASE,
                element_size=0,
                inst_pointer_idx=ptr_b,
            )
        _emit_row()
        self.sram_to_accelerator_memory(
            sram_address=0x00000,
            accelerator_dram_address=row_bytes,
            element_size=0,
            inst_pointer_idx=ptr_out,
        )

        outer_loop_size = self.loop_end()
        assert outer_loop_size <= 256, (
            f"{fn}: outer loop body {outer_loop_size} instructions exceeds i-cache budget 256"
        )

        if ptr_scalar is not None:
            self.release_inst_ptr(ptr_scalar)
        self.release_inst_ptr(ptr_out)
        if ptr_b is not None:
            self.release_inst_ptr(ptr_b)
        self.release_inst_ptr(ptr_a)

        return M * N

    # Flat-chunk geometry for eltwise_core_dram_dynamic: an [M, N] element-wise op on contiguous
    # row-major tensors is a 1-D op on M*N elements, so it is tiled into compile-time-sized chunks
    # (fast plain compute + batched DMA) with a runtime-sized tail. Power of two so the runtime
    # chunk count is a shift of M*N, not a divide.
    # Largest power-of-two tile below the 12-bit row-count ceiling. At 128
    # lanes this is 262144 elements (512 KiB) per bank, or 2048 vector rows.
    ELTWISE_DYN_CHUNK_LOG2 = URAM_NEAR_FULL_ELEMENTS.bit_length() - 1
    ELTWISE_DYN_CHUNK_ELEMS = 1 << ELTWISE_DYN_CHUNK_LOG2
    ELTWISE_DYN_CHUNK_ROWS = ELTWISE_DYN_CHUNK_ELEMS // UE_VECTOR_SIZE
    ELTWISE_DYN_CHUNK_BYTES = ELTWISE_DYN_CHUNK_ELEMS * 2

    def eltwise_core_dram_dynamic(
        self,
        M: int,
        N: int,
        dram_a: int,
        dram_b: Optional[int],
        dram_out: int,
        mode: UE_MODE,
        gpr_M_reg: int,
        gpr_N_reg: int,
        scalar: float = None,
        gpr_a_addr: Optional[int] = None,
        gpr_b_addr: Optional[int] = None,
        gpr_out_addr: Optional[int] = None,
        gpr_scalar_reg: Optional[int] = None,
        *, formats: Optional[TensorFormats] = None,
    ) -> int:
        """Element-wise op on ``[M, N]`` with **both M and N runtime**, chunk-tiled for speed.

        Because the tensors are contiguous row-major and element-wise ops have no row structure,
        the ``[M, N]`` problem is executed as a flat ``M*N``-element stream: ``total = M*N`` full
        :attr:`ELTWISE_DYN_CHUNK_ELEMS`-element chunks run in a runtime hardware loop
        (``total >> CHUNK_LOG2`` trips) where each chunk is ONE batched DMA in, ONE **plain**
        compute op with compile-time chunk dims (identical descriptor to the legacy fast path),
        and ONE batched DMA out — so full chunks run at legacy speed. The sub-chunk tail
        (``total & (CHUNK-1)``, always a multiple of UE_VECTOR_SIZE since N is) runs once after the loop with
        its DMA lengths and compute row-size sourced from registers via PBI field overrides.

        The vector-mode tail compute is emitted **UE_PBI** via a URAM-only compute pointer
        (element-wise modes are PBI-safe; only reductions are not). The one bitstream-gated feature is
        ``gpr_scalar_reg`` (runtime MUL_BROADCAST scale), which rides shared PBI field 11
        (a set-once scalar pointer); without that bitstream it falls back to the baked ``scalar``. The
        runtime-scalar broadcast uses UE_PBI for both full chunks and the tail. The tail's
        compute row count is its actual length, so it does not touch stale rows beyond the tensor.

        Vector modes (ELTWISE_ADD/MUL/SUB): ``dram_b`` required. Broadcast modes
        (MUL_BROADCAST/ADD_BROADCAST): ``scalar`` required, ``dram_b`` must be ``None``.
        ``gpr_M_reg`` 1..15, ``gpr_N_reg`` 1..63 (distinct), caller-primed via ADD_SET; runtime N
        must be a multiple of UE_VECTOR_SIZE. ``gpr_a/b/out_addr`` optionally source the DRAM bases from GPRs
        (word addr = ``byte >> 3``). ``M``/``N`` literals are template/FLOPs only.

        Live PBI pointers: A-load, B-load (vector only), writeback, compute — ≤4, with ≤3 used
        inside the loop body (the compute pointer is only dispatched in the loop for the
        runtime-scalar broadcast variant).
        """
        formats = self._resolve_tensor_formats(formats)
        fn = "eltwise_core_dram_dynamic"
        _VECTOR_MODES = (UE_MODE.ELTWISE_ADD, UE_MODE.ELTWISE_MUL, UE_MODE.ELTWISE_SUB)
        _BROADCAST_MODES = (UE_MODE.MUL_BROADCAST, UE_MODE.ADD_BROADCAST)
        if mode not in _VECTOR_MODES + _BROADCAST_MODES:
            raise ValueError(f"{fn}: mode must be ELTWISE_ADD/MUL/SUB or MUL_BROADCAST/ADD_BROADCAST, got {mode!r}")
        is_broadcast = mode in _BROADCAST_MODES
        if is_broadcast:
            if scalar is None:
                raise ValueError(f"{fn}: scalar required for {mode!r}")
            if dram_b is not None:
                raise ValueError(f"{fn}: dram_b must be None for broadcast modes")
        else:
            if dram_b is None:
                raise ValueError(f"{fn}: dram_b required for {mode!r}")
        if M < 1 or N < 1:
            raise ValueError(f"{fn}: require M>=1 and N>=1, got M={M}, N={N}")
        if N % UE_VECTOR_SIZE != 0:
            raise ValueError(f"{fn}: N must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}, got N={N}")
        if gpr_M_reg is None or not (1 <= gpr_M_reg <= 15):
            raise ValueError(f"{fn}: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}")
        if gpr_N_reg is None or not (1 <= gpr_N_reg <= 63):
            raise ValueError(f"{fn}: gpr_N_reg must be a GPR index 1..63, got {gpr_N_reg}")
        if gpr_M_reg == gpr_N_reg:
            raise ValueError(f"{fn}: gpr_M_reg/gpr_N_reg must be distinct")
        for _nm, _rg in (("gpr_a_addr", gpr_a_addr), ("gpr_b_addr", gpr_b_addr), ("gpr_out_addr", gpr_out_addr)):
            self._validate_addr_gprs(fn, gpr_M_reg, {_nm: _rg})
            if _rg is not None and _rg == gpr_N_reg:
                raise ValueError(f"{fn}: {_nm}={_rg} collides with gpr_N_reg={gpr_N_reg}")
        if gpr_scalar_reg is not None:
            if mode != UE_MODE.MUL_BROADCAST:
                raise ValueError(f"{fn}: gpr_scalar_reg is only supported for MUL_BROADCAST, got {mode!r}")
            if not (1 <= gpr_scalar_reg <= 63):
                raise ValueError(f"{fn}: gpr_scalar_reg must be a GPR index 1..63, got {gpr_scalar_reg}")
        assert self.is_capture_on, f"{fn}() requires active capture"

        CHUNK_LOG2 = self.ELTWISE_DYN_CHUNK_LOG2
        CHUNK_ELEMS = self.ELTWISE_DYN_CHUNK_ELEMS
        CHUNK_ROWS = self.ELTWISE_DYN_CHUNK_ROWS
        CHUNK_BYTES = self.ELTWISE_DYN_CHUNK_BYTES

        SRAM_A = 0x00000
        SRAM_B = URAM_B_BASE
        _, a_uram_row = self.sram_address_to_uram_address(SRAM_A)
        _, b_uram_row = self.sram_address_to_uram_address(SRAM_B)
        # Template tail (descriptor fallback values only; runtime values come from registers).
        template_total = M * N
        template_tail = template_total & (CHUNK_ELEMS - 1)
        template_chunks = template_total >> CHUNK_LOG2

        _alloc_list = []
        def _alloc():
            r = self.alloc_isa_reg(); _alloc_list.append(r); return r

        total_reg      = _alloc()  # M*N elements
        n_chunks_reg   = _alloc()  # total >> CHUNK_LOG2 (full-chunk trips)
        tail_rows_reg  = _alloc()  # (total mod CHUNK)/lanes (tail compute URAM_ROW_SIZE; 0 iff no tail)
        tail_bytes_reg = _alloc()  # (total mod CHUNK)*2 (tail DMA length)
        chunk_rows_reg = _alloc()  # constant CHUNK_ROWS (populates the compute pointer's row size)
        zb_reg         = _alloc() if not is_broadcast else None  # constant b-operand URAM row
        # UE_PBI broadcasts source their Y-row stride from pointer field 10.
        one_reg        = _alloc() if is_broadcast else None

        self.generate_instruction_mul32_reg(total_reg, gpr_M_reg, gpr_N_reg)
        self.generate_instruction_shr(n_chunks_reg, total_reg, CHUNK_LOG2)
        self.generate_instruction_shl(tail_rows_reg, n_chunks_reg, CHUNK_LOG2)       # n_chunks*CHUNK
        self.generate_instruction_reg_sub(tail_rows_reg, total_reg, tail_rows_reg)   # tail elements
        self.generate_instruction_shl(tail_bytes_reg, tail_rows_reg, 1)              # tail*2 bytes
        self.generate_instruction_shr(tail_rows_reg, tail_rows_reg, UE_VECTOR_SHIFT)               # tail/lanes rows
        self.generate_instruction_add_set(chunk_rows_reg, CHUNK_ROWS)
        if zb_reg is not None:
            self.generate_instruction_add_set(zb_reg, b_uram_row)
        if one_reg is not None:
            self.generate_instruction_add_set(one_reg, 1)

        def _set(ptr, field, reg):
            self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)

        # DMA pointers: base + baked chunk auto-advance (pointer-mode DMA advances its DRAM cursor
        # by the in-op increment after each transfer — same HW-validated pattern as
        # eltwise_core_dram_pbi). Optional GPR base override replaces the literal base one-shot.
        ptr_a = self.alloc_inst_ptr()
        ptr_b = self.alloc_inst_ptr() if not is_broadcast else None
        ptr_out = self.alloc_inst_ptr()
        ptr_comp = self.alloc_inst_ptr()
        self.generate_instruction_pbi_init(dram_shared_addr=dram_a, dma_length=CHUNK_BYTES,
                                           uram_dst_addr=a_uram_row, inst_pointer_idx=ptr_a)
        if gpr_a_addr is not None:
            self._pbi_override_dram_base_from_gpr(ptr_a, gpr_a_addr)
        if ptr_b is not None:
            self.generate_instruction_pbi_init(dram_shared_addr=dram_b, dma_length=CHUNK_BYTES,
                                               uram_dst_addr=b_uram_row, inst_pointer_idx=ptr_b)
            if gpr_b_addr is not None:
                self._pbi_override_dram_base_from_gpr(ptr_b, gpr_b_addr)
        self.generate_instruction_pbi_init(dram_shared_addr=dram_out, dma_length=CHUNK_BYTES,
                                           uram_a_start_addr=a_uram_row, uram_b_start_addr=a_uram_row,
                                           inst_pointer_idx=ptr_out)
        if gpr_out_addr is not None:
            self._pbi_override_dram_base_from_gpr(ptr_out, gpr_out_addr)

        # URAM-only compute pointer: read A row 0 (Y), B band (Z, vector modes), write back to A
        # row 0; row size = CHUNK_ROWS for the loop, re-set to the tail rows after it. Used by the
        # tail compute (runtime row size) and by vector full chunks; broadcast full chunks avoid it.
        self.generate_instruction_pbi_init(
            inst_pointer_idx=ptr_comp,
            lalu_scalar=(self.float_to_storage(scalar, storage_format=formats.scalar) if is_broadcast else 0),
        )
        _set(ptr_comp, PBI_FIELD.URAM_START_ADDR_Y, 0)   # reg 0 = hardwired zero (A row 0)
        if zb_reg is not None:
            _set(ptr_comp, PBI_FIELD.URAM_START_ADDR_Z, zb_reg)
        _set(ptr_comp, PBI_FIELD.URAM_WRITEB_ADDR, 0)    # A row 0
        _set(ptr_comp, PBI_FIELD.URAM_ROW_SIZE, chunk_rows_reg)
        if one_reg is not None:
            # A multi-row UE_PBI broadcast must advance Y rather than re-read row 0.
            _set(ptr_comp, PBI_FIELD.URAM_ROW_STRIDE_Z, one_reg)
        if gpr_scalar_reg is not None:
            # For arithmetic UE_PBI, shared pointer field 11 is interpreted as lalu_scalar.
            _set(ptr_comp, PBI_FIELD.LALU_SCALAR, gpr_scalar_reg)

        def _emit_compute(rows: int, elems: int, pbi_tail: bool) -> None:
            """One chunk/tail compute. Full chunks are plain baked ops (fast path); the vector-mode
            and all broadcast operations that need runtime pointer state use UE_PBI via ptr_comp."""
            if not is_broadcast:
                if pbi_tail:
                    self.start_queue_eltwise(mode, a_uram_row, b_uram_row, a_uram_row,
                                             URAM_SECTION.URAM_A.value, rows, inst_pointer_idx=ptr_comp, formats=formats)
                else:
                    self.start_queue_eltwise(mode, a_uram_row, b_uram_row, a_uram_row,
                                             URAM_SECTION.URAM_A.value, rows, formats=formats)
            elif mode == UE_MODE.MUL_BROADCAST:
                if gpr_scalar_reg is not None:
                    # ptr_comp supplies row size, Y/WB addresses, stride and runtime scalar. The
                    # descriptor contributes zero increments so the pointer remains set-once.
                    self.broadcast_mul(scalar=0.0, sram_start_addr=SRAM_A, sram_wb_addr=SRAM_A,
                                       element_size=0, inst_pointer_idx=ptr_comp,
                                       formats=formats)
                elif pbi_tail:
                    # Baked scale, runtime tail size: UE_PBI via ptr_comp (stride_z=1 via field-10).
                    self.broadcast_mul(scalar=0.0, sram_start_addr=SRAM_A, sram_wb_addr=SRAM_A,
                                       element_size=0, inst_pointer_idx=ptr_comp,
                                       formats=formats)
                else:
                    # Full chunk, baked scale: plain baked broadcast (fast path).
                    self.broadcast_mul(scalar=scalar, sram_start_addr=SRAM_A, sram_wb_addr=SRAM_A,
                                       element_size=elems, formats=formats)
            else:  # ADD_BROADCAST
                self.broadcast_add(scalar=scalar, sram_start_addr=SRAM_A, sram_wb_addr=SRAM_A,
                                   element_size=elems,
                                   inst_pointer_idx=ptr_comp if pbi_tail else None, formats=formats)

        program_dram_start_addr = self.get_program_dram_addr()

        # ---- full chunks (skipped entirely when total < CHUNK) ----
        patch_loop = self._emit_forward_skip_jz(n_chunks_reg, program_dram_start_addr)
        cur_inst_count = self.capture_count
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES))
        self.loop_start(loop_cnt=template_chunks, gpr_loop_cnt=n_chunks_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=CHUNK_BYTES, sram_address=SRAM_A,
                                        element_size=0, inst_pointer_idx=ptr_a)
        if ptr_b is not None:
            self.accelerator_memory_to_sram(accelerator_dram_address=CHUNK_BYTES, sram_address=SRAM_B,
                                            element_size=0, inst_pointer_idx=ptr_b)
        _emit_compute(CHUNK_ROWS, CHUNK_ELEMS, pbi_tail=False)
        self.sram_to_accelerator_memory(sram_address=SRAM_A, accelerator_dram_address=CHUNK_BYTES,
                                        element_size=0, inst_pointer_idx=ptr_out)
        loop_size = self.loop_end()
        assert loop_size <= 256, f"{fn}: chunk loop body {loop_size} exceeds i-cache budget 256"
        patch_loop()

        # ---- runtime tail (skipped when total is a multiple of CHUNK) ----
        patch_tail = self._emit_forward_skip_jz(tail_rows_reg, program_dram_start_addr)
        _set(ptr_a, PBI_FIELD.DMA_LENGTH, tail_bytes_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_A,
                                        element_size=0, inst_pointer_idx=ptr_a)
        if ptr_b is not None:
            _set(ptr_b, PBI_FIELD.DMA_LENGTH, tail_bytes_reg)
            self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_B,
                                            element_size=0, inst_pointer_idx=ptr_b)
        _set(ptr_comp, PBI_FIELD.URAM_ROW_SIZE, tail_rows_reg)
        _emit_compute(max(template_tail // UE_VECTOR_SIZE, 1), max(template_tail, UE_VECTOR_SIZE), pbi_tail=True)
        _set(ptr_out, PBI_FIELD.DMA_LENGTH, tail_bytes_reg)
        self.sram_to_accelerator_memory(sram_address=SRAM_A, accelerator_dram_address=0,
                                        element_size=0, inst_pointer_idx=ptr_out)
        patch_tail()

        self.release_inst_ptr(ptr_comp)
        self.release_inst_ptr(ptr_out)
        if ptr_b is not None:
            self.release_inst_ptr(ptr_b)
        self.release_inst_ptr(ptr_a)
        for _ in _alloc_list:
            self.release_isa_reg()
        return M * N

    # Broadcast operations ------------------------------------------------------
    def start_queue_broadcast(self, mode: UE_MODE, broadcast_mode: BROADCAST_MODE,
                              uram_src_start_addr: int, uram_wb_start_addr: int,
                              element_size: int, scalar: float = None,
                              inst_pointer_idx: Optional[int] = None,
                              *, formats: Optional[TensorFormats] = None) -> Optional[torch.Tensor]:
        """
        Start queue for broadcast op: MUL_BROADCAST or ADD_BROADCAST.
        scalar: 16-bit scalar encoded in ``formats.scalar`` (use ``float_to_storage``).
        Wraps ue_arithmetic_op with BROADCAST_MODE.SCALAR_IN_REG.

        ``inst_pointer_idx`` emits a normal UE_PBI operation. The pointer row supplies the complete
        compute state, including field 11 interpreted as ``lalu_scalar``; descriptor values are PBI
        increments, so callers normally pass zero-valued fields for a set-once compute pointer.
        """
        formats = self._resolve_tensor_formats(formats)
        if mode not in (UE_MODE.MUL_BROADCAST, UE_MODE.ADD_BROADCAST):
            raise ValueError(f"Invalid broadcast mode: {mode}. Use MUL_BROADCAST or ADD_BROADCAST.")

        if broadcast_mode == BROADCAST_MODE.SCALAR_IN_REG:
            assert scalar is not None, "scalar must be provided for SCALAR_IN_REG broadcast mode"

        uram_src_type, uram_src_start_addr = self.sram_address_to_uram_address(uram_src_start_addr)
        assert uram_src_type ==  URAM_SECTION.URAM_A, "uram_src_start_addr must be in URAM_A"

        uram_wb_type, uram_wb_addr = self.sram_address_to_uram_address(uram_wb_start_addr)

        row_size = (element_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE # round up to the nearest multiple of UE_VECTOR_SIZE

        self.ue_arithmetic_op(
            broadcast_mode.value,  # broadcast_mode
            0,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.BYPASS.value,  # lalu_mode
            self.float_to_storage(scalar, storage_format=formats.scalar) if scalar is not None else self.float_to_bf19(1.0),
            uram_wb_type.value,
            0,  # uram_dst_addr
            uram_wb_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # uram_write_src
            mode,
            0,  # data_type (unused by vector broadcasts)
            uram_src_start_addr,
            0,  # uram_b_start_addr (not used for broadcast)
            row_size,
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            inst_pointer_idx=inst_pointer_idx,
            formats=formats,
        )

    def broadcast_mul(self, scalar: float,
                            sram_start_addr: int, sram_wb_addr: int,
                            element_size: int, inst_pointer_idx: Optional[int] = None,
                            *, formats: Optional[TensorFormats] = None) -> Optional[torch.Tensor]:
        """Start queue for broadcast multiply. Wraps ue_arithmetic_op with UE_MODE.MUL_BROADCAST.
        ``inst_pointer_idx`` emits UE_PBI; pointer field 11 is interpreted as ``lalu_scalar``.
        The BF19 product is converted to the selected output storage format."""
        formats = self._resolve_tensor_formats(formats)
        self.start_queue_broadcast(
            UE_MODE.MUL_BROADCAST, BROADCAST_MODE.SCALAR_IN_REG,
            sram_start_addr, sram_wb_addr, element_size, scalar, inst_pointer_idx=inst_pointer_idx,
            formats=formats,
        )

    def broadcast_add(self, scalar: float,
                            sram_start_addr: int, sram_wb_addr: int,
                            element_size: int, inst_pointer_idx: Optional[int] = None,
                            *, formats: Optional[TensorFormats] = None) -> Optional[torch.Tensor]:
        """Start queue for broadcast add. Wraps ue_arithmetic_op with UE_MODE.ADD_BROADCAST.
        ``inst_pointer_idx``: emit UE_PBI via that pointer (runtime URAM dims; scalar stays the
        baked descriptor immediate)."""
        formats = self._resolve_tensor_formats(formats)
        self.start_queue_broadcast(
            UE_MODE.ADD_BROADCAST, BROADCAST_MODE.SCALAR_IN_REG,
            sram_start_addr, sram_wb_addr, element_size, scalar, inst_pointer_idx=inst_pointer_idx,
            formats=formats,
        )

    def exp_core(self, vector_sram_start_addr: int, output_sram_wb_addr: int,
                 element_size: int,
                 *, formats: Optional[TensorFormats] = None) -> None:
        """Apply ``exp`` independently to every lane in an URAM_A tensor.

        ``EXP`` is often driven through :meth:`start_queue_for_bf16_softmax_operation`,
        where its scalar leg also reduces the row and feeds reciprocal into the
        following broadcast.  The wide result itself is already a normal
        64-lane ``alu_out`` value, though, so element-wise users only need EXP
        with a zero addend and LALU bypass.
        """
        formats = self._resolve_tensor_formats(formats)
        vector_uram_type, vector_uram_start_addr = \
            self.sram_address_to_uram_address(vector_sram_start_addr)
        assert vector_uram_type == URAM_SECTION.URAM_A, \
            "exp_core: input must live in URAM_A"
        output_uram_type, output_uram_start_addr = \
            self.sram_address_to_uram_address(output_sram_wb_addr)
        row_size = (element_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        self.ue_arithmetic_op(
            BROADCAST_MODE.SCALAR_IN_REG.value,
            0,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.BYPASS.value,
            self.float_to_storage(0.0, storage_format=formats.scalar),  # exp(x + 0)
            output_uram_type.value,
            0,  # uram_dst_addr
            output_uram_start_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            UE_MODE.EXP,
            0,  # data_type
            vector_uram_start_addr,
            0,  # uram_b_start_addr (EXP's second operand is broadcast)
            row_size,
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            formats=formats,
        )

    def start_queue_for_dot_product_operation(self, max_clear_en: int, fmax_context_addr: int, vector_sram_start_addr: int, output_sram_wb_addr: int,
                                            K: int, N: int, dma_start_addr: int,
                                            data_type: TYPE = TYPE.IF4, bias_enable: bool = False, lalu_mode: LALU_MODE = LALU_MODE.BYPASS,
                                            lalu_a: int = 0, lalu_b: int = 0,
                                            *, formats: Optional[TensorFormats] = None) -> None:
        """Start queue for dot product operation. Matrix data streams from DRAM via DMA.
        Args:
            max_clear_en: clear max accumulator (1 on first chunk, 0 on subsequent)
            vector_sram_start_addr: SRAM address of the vector in URAM_A
            output_sram_wb_addr: SRAM address for output writeback
            K: inner dimension (vector length), must be a multiple of UE_VECTOR_SIZE
            N: outer dimension (matrix height), must be a multiple of UE_VECTOR_SIZE
            dma_start_addr: DRAM address where matrix data starts
            data_type: quantization data type (e.g. TYPE.IF4.value)
            lalu_mode: LALU mode value (e.g. LALU_MODE.ACT)
            lalu_scalar: scalar for LALU operation
        """
        formats = self._resolve_tensor_formats(formats)
        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_start_addr)
        assert vector_uram_type == URAM_SECTION.URAM_A, f"vector_sram_start_addr must be in URAM_A hex(vector_uram_start_addr)={hex(vector_uram_start_addr)}"
        output_uram_type, output_uram_start_addr = self.sram_address_to_uram_address(output_sram_wb_addr)

        assert K % UE_VECTOR_SIZE == 0, f"K={K} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"

        dma_length = ue_weight_bytes(N * K, data_type)

        self.ue_arithmetic_op(
            0,  # broadcast_mode
            max_clear_en,  # clear_max_en
            1,  # stride_z
            lalu_a,  # lalu_a
            lalu_b,  # lalu_b
            lalu_mode.value,  # lalu_mode
            0,  # lalu_scalar
            output_uram_type.value,  # uram_section
            0,  # uram_dst_addr
            output_uram_start_addr,  # uram_wb_addr
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # uram_write_src
            UE_MODE.DOT_PRODUCT,  # mode
            data_type,  # data_type
            vector_uram_start_addr,  # uram_a_start_addr
            0,  # uram_b_start_addr (not used, matrix streams from DMA)
            K // UE_VECTOR_SIZE,  # bram_length
            dma_start_addr,  # dma_start_addr
            dma_length,  # dma_length
            N,  # output_size
            bias_adder_en=bias_enable,
            fmax_context_addr=fmax_context_addr,
            formats=formats,
        )


    # Compute engine operations --------------------------------------------------
    def start_queue_for_bf16_matvec_operation(
        self,
        max_clear_en: int,
        fmax_context_addr: int,
        vector_sram_start_addr: int,
        matrix_sram_start_addr: int,
        output_sram_wb_addr: int,
        K: int,
        N: int,
        bias_enable: bool = False,
        lalu_mode: LALU_MODE = LALU_MODE.BYPASS,
        stride_z: int = UE_VECTOR_SIZE,
        lalu_a: int = 0,
        lalu_b: int = 0,
        lalu_scalar: int = 0,
        inst_pointer_idx: Optional[int] = None,
        *, formats: Optional[TensorFormats] = None,
    ) -> None:
        """Start a matvec operation with independently selected input and output formats.
        Args:
            max_clear_en: max_clear_en
            fmax_context_addr: fmax_context_addr
            vector_sram_start_addr: vector_sram_start_addr
            matrix_sram_start_addr: matrix_sram_start_addr
            output_sram_wb_addr: output_sram_wb_addr
            K: K
            N: N
            inst_pointer_idx: when nonzero, emit PBI-style UE op (pointer-backed registers are incremented by the immediate value specified in the instruction).
        """
        formats = self._resolve_tensor_formats(formats)
        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_start_addr)
        matrix_uram_type, matrix_uram_start_addr = self.sram_address_to_uram_address(matrix_sram_start_addr)
        assert vector_uram_type ==  URAM_SECTION.URAM_A, f"vector_sram_start_addr must be in URAM_A hex(vector_uram_start_addr)={hex(vector_uram_start_addr)}"
        assert matrix_uram_type ==  URAM_SECTION.URAM_B, f"matrix_sram_start_addr must be in URAM_B hex(matrix_uram_start_addr)={hex(matrix_uram_start_addr)}"
        output_uram_type, output_uram_start_addr = self.sram_address_to_uram_address(output_sram_wb_addr)

        assert K % UE_VECTOR_SIZE == 0, f"K={K} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"

        # TODO: support non-aligned writes
        #assert N % UE_VECTOR_SIZE == 0, f"N={N} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"

        stride_in_rows = stride_z // UE_VECTOR_SIZE
        self.ue_arithmetic_op(
            0,  # broadcast_mode (not used for bf16 matvec operation)
            max_clear_en,  # max_clear_en
            stride_in_rows,  # stride_z
            lalu_a,  # lalu_a
            lalu_b,  # lalu_b
            lalu_mode.value,  # lalu_mode
            lalu_scalar,
            output_uram_type.value,
            0,  # uram_dst_addr
            output_uram_start_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # uram_write_src
            UE_MODE.BF16_DOT_PRODUCT,
            0,
            vector_uram_start_addr,
            matrix_uram_start_addr,  # uram_b_start_addr (not used for compute)
            K // UE_VECTOR_SIZE,
            0,  # dma_start_addr
            K * N if stride_in_rows == 1 else N * stride_z,  # dma_length
            N,  # output_size
            bias_adder_en=bias_enable,
            fmax_context_addr=fmax_context_addr,
            inst_pointer_idx=inst_pointer_idx,
            formats=formats,
        )

    # Compute engine operations --------------------------------------------------
    def start_queue_for_bf16_softmax_operation(self, fmax_context_addr: int, vector_sram_start_addr: int, output_sram_wb_addr: int, N: int,
                                               *, formats: Optional[TensorFormats] = None) -> None:
        """Start queue for compute engine. Wraps ue_arithmetic_op with UE_MODE.
        Args:
            fmax_context_addr: fmax_context_addr
            vector_sram_start_addr: vector_sram_start_addr
            output_sram_wb_addr: output_sram_wb_addr
            N: N
        """
        formats = self._resolve_tensor_formats(formats)
        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_start_addr)
        assert vector_uram_type ==  URAM_SECTION.URAM_A, f"vector_sram_start_addr must be in URAM_A hex(vector_uram_start_addr)={hex(vector_sram_start_addr)}"

        if N % UE_VECTOR_SIZE != 0:
            print(f"Warning: N must be a multiple of UE_VECTOR_SIZE, got {N}. Rounding up to the nearest multiple of UE_VECTOR_SIZE")

        row_size = (N + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE # round up to the nearest multiple of UE_VECTOR_SIZE

        # Store FP16 exponentials in-place while reducing their BF19 values.
        self.ue_arithmetic_op(
            BROADCAST_MODE.FMAX_NEGATE.value,  # broadcast_mode
            0,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.MODE_RECIP.value,  # lalu_mode: 1/sum
            self.float_to_bf19(1.0),  # scalar: 1.0 in bf19 format
            vector_uram_type.value,
            0,  # uram_dst_addr
            vector_uram_start_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # FP16 exponentials replace logits
            UE_MODE.EXP,
            0,  # data_type (unused by ordinary EXP)
            vector_uram_start_addr,
            0,  # uram_b_start_addr (not used for this compute)
            row_size,
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            fmax_context_addr=fmax_context_addr,
            formats=formats.with_formats(output=StorageFormat.FP16),
        )

        output_uram_type, output_uram_addr = self.sram_address_to_uram_address(output_sram_wb_addr)
        self.ue_arithmetic_op(
            broadcast_mode=BROADCAST_MODE.LALU_RESULT.value,
            max_clear_en=0, stride_z=1, lalu_a=0, lalu_b=0,
            lalu_mode=LALU_MODE.BYPASS.value, scalar=0,
            uram_section=output_uram_type.value, uram_dst_addr=0,
            uram_wb_addr=output_uram_addr,
            uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            mode=UE_MODE.MUL_BROADCAST, data_type=0,
            uram_a_start_addr=vector_uram_start_addr, uram_b_start_addr=0,
            uram_length=row_size, dma_start_addr=0, dma_length=0, output_size=0,
            formats=formats.with_formats(a=StorageFormat.FP16),
        )

    def start_queue_for_bf16_rms_mean(self, vector_sram_start_addr: int, N: int,
                                      *, bias_adder_en: bool = False,
                                      formats: Optional[TensorFormats] = None) -> None:
        """
        Start queue for RMS mean operation. Wraps ue_arithmetic_op with UE_MODE.
        Args:
            vector_uram_start_addr: vector_uram_start_addr
            N: number of elements in the vector
            bias_adder_en: add bias BRAM element zero to the complete sum before
                RSQRT; callers must preload N * epsilon for epsilon-aware RMSNorm.
        """
        formats = self._resolve_tensor_formats(formats)
        row_size = (N + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE

        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_start_addr)
        assert vector_uram_type == URAM_SECTION.URAM_A, f"vector_uram_start_addr must be in URAM_A, got {hex(vector_uram_start_addr)}"

        self.ue_arithmetic_op(
            0,  # broadcast_mode
            0,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.MODE_RSQRT.value,  # lalu_mode gets sqrt(N) / sqrt(sum(x_i^2))
            self.float_to_bf19(float(math.sqrt(N))),  # BF19 scalar (sqrt(N))
            vector_uram_type.value,  # uram_section
            0,  # uram_dst_addr
            0,  # uram_wb_addr (no writeback, result in LALU)
            URAM_WRITE_SRC.URAM_WB_DISABLE.value,  # uram_write_src
            UE_MODE.RMS,  # mode
            0,  # data_type
            vector_uram_start_addr,  # uram_a_start_addr (x_i)
            0,  # uram_b_start_addr (not used)
            row_size,  # uram_length
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            formats=formats,
            bias_adder_en=int(bias_adder_en),
        )

    def start_queue_for_bf16_layer_norm_mean(self, vector_sram_start_addr: int, zeros_sram_start_addr: int, N: int,
                                             *, formats: Optional[TensorFormats] = None) -> None:
        """
        Start queue for layer norm mean operation. Wraps ue_arithmetic_op with UE_MODE.
        Args:
            vector_sram_start_addr: vector_sram_start_addr
            zeros_sram_start_addr: zeros_sram_start_addr
            N: number of elements in the vector
        """
        formats = self._resolve_tensor_formats(formats)
        row_size = (N + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE

        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_start_addr)
        zeros_uram_type, zeros_uram_start_addr = self.sram_address_to_uram_address(zeros_sram_start_addr)
        assert vector_uram_type == URAM_SECTION.URAM_A, f"vector_uram_start_addr must be in URAM_A, got {hex(vector_uram_start_addr)}"
        assert zeros_uram_type == URAM_SECTION.URAM_B, f"zeros_uram_start_addr must be in URAM_B, got {hex(zeros_uram_start_addr)}"

        self.ue_arithmetic_op(
            0,  # broadcast_mode
            0,  # clear_max_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.MODE_RECIP.value,  # lalu_mode (computes 1/sum)
            self.float_to_bf19(float(N)),  # BF19 scalar (n)
            vector_uram_type.value,  # uram_section
            0,  # uram_dst_addr
            0,  # uram_wb_addr (no writeback, result in LALU)
            URAM_WRITE_SRC.URAM_WB_DISABLE.value,  # NO WRITEBACK
            UE_MODE.ADD_REDUCE,  # mode
            0,  # data_type not used
            vector_uram_start_addr,  # uram_a_start_addr
            zeros_uram_start_addr,  # uram_b_start_addr, zeros vector
            row_size,  # uram_length (row_size)
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            formats=formats,
        )

    # SRAM only version of rms norm core
    def rms_norm_core(self, vector_sram_start_addr: int, output_sram_wb_addr: int, N: int, gamma_sram_start_addr: int = None,
                      *, formats: Optional[TensorFormats] = None) -> None:
        """ Core RMS norm: normalizes vector x -> x / rms(x).
        Args:
            vector_sram_start_addr: SRAM address of input vector (must be URAM_A: 0x00000-0x7FFFF)
            output_sram_wb_addr: SRAM address for normalized output
            gamma_sram_start_addr: SRAM address for gamma
            beta_sram_start_addr: SRAM address for beta
            N: number of elements
        """

        formats = self._resolve_tensor_formats(formats)
        self.start_queue_for_bf16_rms_mean(vector_sram_start_addr, N, formats=formats)
        self.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT, vector_sram_start_addr, output_sram_wb_addr, N, formats=formats) # use 1/rms(x) result from LALU
        if gamma_sram_start_addr is not None:
            self.eltwise_mul_core(output_sram_wb_addr, gamma_sram_start_addr, output_sram_wb_addr, N, formats=formats.with_formats(a=formats.output))


    def rms_norm_core_dram_pbi(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, GAMMA_DRAM_ADDR: int, gpr_M_reg: int,
                               gpr_a_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None, gpr_gamma_addr: Optional[int] = None) -> int:
        # DEPRECATED REFERENCE ONLY: deliberately unreachable, even under ``python -O``.
        raise RuntimeError("rms_norm_core_dram_pbi is deprecated; use rms_norm_core_dram_dynamic")
        """
        Core RMS norm: normalizes vector x -> x / rms(x).

        **No M-direction tiling:** Outer ``loop_start`` uses **two PBI pointer rows** only—input row
        DMA and output row writeback—with consecutive DRAM stride ``N * 2``. RMS, broadcast scale,
        and gamma multiply reuse the same fixed-SRAM sequence as :meth:`rms_norm_core` (no UE PBI
        pointers).

        **Batch dimension / M (dynamic, required):**
        ``gpr_M_reg`` is a **required** GPR index 1..15 holding the runtime row count. Caller must
        prime that register beforehand (typically with ``ADD_SET``). The hardware loop runs for
        whatever value that register holds at execute time; ``M`` is still required as a
        compile-time argument purely for FLOPs accounting / asserts — the captured program contains
        no static reference to ``M``.

        **DRAM base addresses (optional dynamic):** ``gpr_a_addr`` (input rows), ``gpr_out_addr``
        (output rows) and ``gpr_gamma_addr`` (gamma vector) are optional GPR indices (1..63). When
        given, that base is sourced from the GPR (word address = ``byte >> 3``) instead of the
        literal, so one captured program serves any placement. Input/output are looped PBI pointers
        (PBI_MODE_REG override); the legacy dynamic gamma preload is no longer supported. ``None`` → literal,
        no extra instruction. See :meth:`eltwise_core_dram_pbi`.

        Caller must have start_capture() active.
        """
        assert M >= 1, "rms_norm_core_dram_pbi() requires M >= 1"
        if not (1 <= gpr_M_reg <= 15):
            raise ValueError(f"rms_norm_core_dram_pbi: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}")
        self._validate_addr_gprs("rms_norm_core_dram_pbi", gpr_M_reg, {
            "gpr_a_addr": gpr_a_addr, "gpr_out_addr": gpr_out_addr, "gpr_gamma_addr": gpr_gamma_addr,
        })

        vector_sram_addr = 0x00000
        gamma_sram_addr = URAM_B_BASE

        self.accelerator_memory_to_sram(accelerator_dram_address=GAMMA_DRAM_ADDR,
                                        sram_address=gamma_sram_addr,
                                        element_size=N,
                                        general_reg_src=gpr_gamma_addr)

        assert self.is_capture_on, "rms_norm_core_dram_pbi() requires active capture"
        assert N % UE_VECTOR_SIZE == 0, f"rms_norm_core_dram_pbi() requires N to be a multiple of UE_VECTOR_SIZE, got N={N}"
        if N > URAM_NEAR_FULL_ELEMENTS:
            raise ValueError(
                f"rms_norm_core_dram_pbi: N={N} exceeds URAM_NEAR_FULL_ELEMENTS={URAM_NEAR_FULL_ELEMENTS} "
                "(one row must fit staging)."
            )

        bytes_per_element = 2
        row_bytes = N * bytes_per_element

        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_addr)
        gamma_uram_type, _ = self.sram_address_to_uram_address(gamma_sram_addr)
        assert vector_uram_type == URAM_SECTION.URAM_A, f"vector_sram_addr must be in URAM_A, got {hex(vector_sram_addr)}"
        assert gamma_uram_type == URAM_SECTION.URAM_B, f"gamma_sram_addr must be in URAM_B, got {hex(gamma_sram_addr)}"

        row_load_ptr = self.alloc_inst_ptr()
        row_store_ptr = self.alloc_inst_ptr()

        self.generate_instruction_pbi_init(
            dram_shared_addr=A_DRAM_ADDR,
            dma_length=row_bytes,
            output_size=0,
            uram_length=0,
            uram_a_start_addr=0,
            uram_b_start_addr=0,
            uram_wb_addr=0,
            uram_dst_addr=vector_uram_start_addr,
            fmax_context_addr=0,
            inst_pointer_idx=row_load_ptr,
        )
        self.generate_instruction_pbi_init(
            dram_shared_addr=OUTPUT_DRAM_ADDR,
            dma_length=row_bytes,
            output_size=0,
            uram_length=0,
            uram_a_start_addr=vector_uram_start_addr,
            uram_b_start_addr=vector_uram_start_addr,
            uram_wb_addr=0,
            uram_dst_addr=0,
            fmax_context_addr=0,
            inst_pointer_idx=row_store_ptr,
        )

        # Optional: source the input/output pointer bases from GPRs (word addr) once before the loop.
        if gpr_a_addr is not None:
            self._pbi_override_dram_base_from_gpr(row_load_ptr, gpr_a_addr)
        if gpr_out_addr is not None:
            self._pbi_override_dram_base_from_gpr(row_store_ptr, gpr_out_addr)

        program_dram_start_addr = self.get_program_dram_addr()
        cur_inst_count = self.capture_count
        jump_target_word_addr = ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES
        )
        self.generate_instruction_jump_abs(jump_target_word_addr)
        self.loop_start(loop_cnt=M, gpr_loop_cnt=gpr_M_reg)

        self.accelerator_memory_to_sram(
            accelerator_dram_address=row_bytes,
            sram_address=vector_sram_addr,
            element_size=0,
            inst_pointer_idx=row_load_ptr,
        )

        self.start_queue_for_bf16_rms_mean(vector_sram_addr, N)
        self.start_queue_broadcast(
            UE_MODE.MUL_BROADCAST,
            BROADCAST_MODE.LALU_RESULT,
            vector_sram_addr,
            vector_sram_addr,
            N,
        )
        self.eltwise_mul_core(vector_sram_addr, gamma_sram_addr, vector_sram_addr, N)

        self.sram_to_accelerator_memory(
            sram_address=vector_sram_addr,
            accelerator_dram_address=row_bytes,
            element_size=0,
            inst_pointer_idx=row_store_ptr,
        )

        outer_loop_size = self.loop_end()
        m_src = f"GPR[{gpr_M_reg}]" if gpr_M_reg is not None else str(M)
        print(f"RMS norm PBI outer loop body size: {outer_loop_size} (one row × trips={m_src}, N={N})")
        assert outer_loop_size <= 256, (
            f"Outer loop body size {outer_loop_size} is greater than i-cache size of 256 instructions"
        )

        self.release_inst_ptr(row_store_ptr)
        self.release_inst_ptr(row_load_ptr)

        total_flops = 3 * M * N + M * N  # RMS + gamma mul
        return total_flops

    def rms_norm_core_dram_dynamic(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, GAMMA_DRAM_ADDR: int,
                                   gpr_M_reg: int, gpr_N_reg: int, gpr_sqrt_n_reg: int, gpr_rms_scale_reg: Optional[int] = None,
                                   gpr_a_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                                   gpr_gamma_addr: Optional[int] = None,
                                   *, formats: Optional[TensorFormats] = None) -> int:
        """RMS norm — runtime M (batch) and runtime ``sqrt(N)`` scalar, N baked at capture (chunk-tiled).

        Batches up to ``U = min(URAM_A capacity, 16)`` rows per DMA transfer and runs the per-row
        compute (RMS-mean -> broadcast scale -> gamma multiply) as PLAIN (non-PBI) software-unrolled
        ops at compile-time SRAM offsets; only the two DMA pointers (``row_load_ptr`` /
        ``row_store_ptr``) are PBI. The outer loop is a ``reg_min``-clamped while(remaining) over
        chunks of ``U`` rows; the last partial chunk computes all ``U`` rows but only stores
        ``rows_take``, so tail waste is at most ``U-1`` rows once per call. Batching the DMA and
        keeping compute plain (no per-row PBI overrides) are both required to match legacy throughput.

        **N is baked at capture, not runtime:** ``gpr_N_reg`` is accepted and validated for signature
        compatibility, but the runtime hidden_size at execute time must equal the capture-time ``N``.
        Callers needing a different N must re-capture (norms are captured once per model config, so
        this is free in practice). Non-vector-aligned hidden_size is served by host-side zero padding (see
        below); the padded length is what gets baked.

        **``sqrt(N)`` is a runtime scalar sourced from a GPR (fully dynamic N):**
        RMS = ``x * sqrt(N) / sqrt(sum(x^2)) * gamma``. The RSQRT scalar is read at execute time from
        ``gpr_sqrt_n_reg`` (caller-primed with ``float_to_bf19(sqrt(real_N))`` — the ISA has no
        on-device sqrt) through a complete RMS PBI row whose shared field 11 is initialized from
        ``gpr_sqrt_n_reg`` using ``PBI_FIELD.LALU_SCALAR``. Per-row RSQRT operations are normal
        UE_PBI operations whose descriptor deltas advance and wrap the pointer's Y address. sqrt(N)
        rides the RSQRT scalar
        (like legacy :meth:`start_queue_for_bf16_rms_mean`), so the caller uploads a **plain** gamma —
        no ``gamma*sqrt(N)`` re-rounding. ``gpr_rms_scale_reg`` is ignored (signature compat).

        ``gpr_M_reg`` (1..15, loop count), ``gpr_N_reg`` (1..63, signature compat), and
        ``gpr_sqrt_n_reg`` (1..63, = ``float_to_bf19(sqrt(real_N))``) are required and caller-primed.
        ``M`` / ``N`` are template / FLOPs-accounting only. ``gpr_a_addr`` / ``gpr_out_addr`` /
        ``gpr_gamma_addr`` optionally source the input / output / gamma DRAM bases from GPRs
        (word addr = ``byte >> 3``). Requires ``N`` a multiple of ``UE_VECTOR_SIZE`` and one row to
        fit URAM staging.

        **Non-vector-aligned hidden_size** is served by host-side zero padding: the reduce is
        ``sum(x^2)``, which doesn't depend on the reduce length, so the caller pads the row to a
        multiple of UE_VECTOR_SIZE with zeros, captures with the padded length as ``N``, primes ``gpr_sqrt_n_reg``
        with the *unpadded* ``sqrt(real_N)`` scalar, and slices the real columns out of the output.
        (LayerNorm can't fold the mean this way — its mean-centering makes pad lanes contaminate the
        variance — so it keeps the ``inv_n`` mask-vector path.) See ``rms_norm_core_dram_dynamic_test``
        in user_hw_test.py.
        """
        formats = self._resolve_tensor_formats(formats)
        fn = "rms_norm_core_dram_dynamic"
        assert M >= 1 and N >= 1, f"{fn}: require M>=1 and N>=1"
        if N % UE_VECTOR_SIZE != 0:
            raise ValueError(f"{fn}: N must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}, got N={N}")
        if N > URAM_NEAR_FULL_ELEMENTS:
            raise ValueError(f"{fn}: N={N} exceeds URAM_NEAR_FULL_ELEMENTS={URAM_NEAR_FULL_ELEMENTS} (one row must fit staging)")
        # gpr_rms_scale_reg is deprecated/ignored; gpr_M_reg / gpr_N_reg / gpr_sqrt_n_reg are the
        # required runtime registers (sqrt(N) is now a runtime scalar read from gpr_sqrt_n_reg).
        for _nm, _rg, _hi in (("gpr_M_reg", gpr_M_reg, 15), ("gpr_N_reg", gpr_N_reg, 63),
                              ("gpr_sqrt_n_reg", gpr_sqrt_n_reg, 63)):
            if _rg is None or not (1 <= _rg <= _hi):
                raise ValueError(f"{fn}: {_nm} must be a GPR index 1..{_hi}, got {_rg}")
        if len({gpr_M_reg, gpr_N_reg, gpr_sqrt_n_reg}) != 3:
            raise ValueError(f"{fn}: gpr_M_reg/gpr_N_reg/gpr_sqrt_n_reg must be distinct")
        self._validate_addr_gprs(fn, gpr_M_reg, {
            "gpr_a_addr": gpr_a_addr, "gpr_out_addr": gpr_out_addr, "gpr_gamma_addr": gpr_gamma_addr,
        })
        for _nm, _rg in (("gpr_a_addr", gpr_a_addr), ("gpr_out_addr", gpr_out_addr), ("gpr_gamma_addr", gpr_gamma_addr)):
            if _rg is not None and _rg in (gpr_N_reg, gpr_sqrt_n_reg):
                raise ValueError(f"{fn}: {_nm}={_rg} collides with gpr_N_reg/gpr_sqrt_n_reg")
        assert self.is_capture_on, f"{fn}() requires active capture"

        vector_sram_addr = 0x00000   # URAM_A
        gamma_sram_addr = URAM_B_BASE    # URAM_B
        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_addr)
        gamma_uram_type, _gamma_uram_row = self.sram_address_to_uram_address(gamma_sram_addr)
        assert vector_uram_type == URAM_SECTION.URAM_A, f"vector_sram_addr must be in URAM_A, got {hex(vector_sram_addr)}"
        assert gamma_uram_type == URAM_SECTION.URAM_B, f"gamma_sram_addr must be in URAM_B, got {hex(gamma_sram_addr)}"

        # N baked at capture (compile-time strides); M is runtime via the reg_min while-loop below.
        bytes_per_element = 2
        row_bytes = N * bytes_per_element            # compile-time
        row_size = N // UE_VECTOR_SIZE               # compile-time URAM rows per token
        # sqrt(N) is a RUNTIME scalar read from gpr_sqrt_n_reg via a set-once scalar pointer (below),
        # not baked here — so the same host value serves any (padded/real) N without re-rounding.

        # Unroll factor U: rows processed per outer iteration, bounded by URAM_A staging capacity,
        # capped at 16 so the unrolled body stays under the i-cache window, AND capped at the template
        # M so a small-M caller doesn't over-compute. The compute loop software-unrolls U rows and the
        # last chunk always computes U rows but stores only rows_take, so if U > (real M) the surplus
        # rows are wasted compute. Decode calls this with M=1 (single token); without the M cap U=16
        # would compute 16 rows per RMS for 1 real row (~16x waste, 6 RMS/layer x 26 layers = the
        # decode perf regression). M is the template row count; the runtime count still rides gpr_M_reg,
        # so this only sets the unroll granularity and never changes correctness for a larger runtime M
        # (the reg_min chunk loop just runs more chunks).
        U = max(1, min(URAM_NEAR_FULL_ADDR // row_size, 16, M))

        self.accelerator_memory_to_sram(accelerator_dram_address=GAMMA_DRAM_ADDR,
                                        sram_address=gamma_sram_addr, element_size=N, general_reg_src=gpr_gamma_addr)

        _alloc_list = []
        def _alloc():
            r = self.alloc_isa_reg(); _alloc_list.append(r); return r
        remaining_reg = _alloc()   # rows not yet processed
        rows_take_reg = _alloc()   # min(remaining, U) -- this chunk's row count
        dma_len_reg   = _alloc()   # rows_take*row_bytes (chunk DMA length, load and store)
        u_reg         = _alloc()   # U literal (reg_min clamp)
        # dma_len = rows_take * row_bytes: a 1-cycle SHL when row_bytes is a power of two (the common
        # case), else a mul32 (rare non-pow2 host-padded N).
        row_bytes_is_pow2 = (row_bytes & (row_bytes - 1)) == 0
        row_bytes_shift = (row_bytes.bit_length() - 1) if row_bytes_is_pow2 else 0
        rowb_reg = None if row_bytes_is_pow2 else _alloc()
        if rowb_reg is not None:
            self.generate_instruction_add_set(rowb_reg, row_bytes)
        self.generate_instruction_add_set(u_reg, U)

        row_load_ptr = self.alloc_inst_ptr()
        row_store_ptr = self.alloc_inst_ptr()
        rms_ptr = self.alloc_inst_ptr()   # complete UE_PBI state for the runtime-scalar RMS op
        # Both DMA pointers auto-increment their DRAM cursor by the full-chunk stride U*row_bytes each
        # transfer, so no per-chunk DRAM_ADDR set is needed (the last partial chunk over-advances by
        # the unused tail, harmlessly, since the loop exits right after). DMA_LENGTH is set per chunk.
        chunk_stride = U * row_bytes
        self.generate_instruction_pbi_init(dram_shared_addr=A_DRAM_ADDR, dma_length=chunk_stride,
                                           uram_dst_addr=vector_uram_start_addr, inst_pointer_idx=row_load_ptr)
        self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, dma_length=chunk_stride,
                                           uram_a_start_addr=vector_uram_start_addr,
                                           uram_b_start_addr=vector_uram_start_addr, inst_pointer_idx=row_store_ptr)
        self.generate_instruction_pbi_init(
            uram_length=row_size,
            uram_a_start_addr=vector_uram_start_addr,
            inst_pointer_idx=rms_ptr,
        )
        # Optional dynamic DRAM bases: override the pointer bases once (auto-inc then walks from there).
        if gpr_a_addr is not None:
            self._pbi_override_dram_base_from_gpr(row_load_ptr, gpr_a_addr)
        if gpr_out_addr is not None:
            self._pbi_override_dram_base_from_gpr(row_store_ptr, gpr_out_addr)

        def _set(ptr, field, reg):
            self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)

        # Arithmetic UE_PBI interprets shared field 11 as lalu_scalar.
        _set(rms_ptr, PBI_FIELD.LALU_SCALAR, gpr_sqrt_n_reg)

        def _dma_len():
            if row_bytes_is_pow2:
                self.generate_instruction_shl(dma_len_reg, rows_take_reg, row_bytes_shift)
            else:
                self.generate_instruction_mul32_reg(dma_len_reg, rows_take_reg, rowb_reg)

        output_a_formats = formats.with_formats(a=formats.output)

        def _rms_row(sram, row_idx):
            # RMS-mean is UE_PBI so its complete pointer row supplies the runtime scalar and URAM
            # state. The descriptor's Y field is the post-op pointer increment; the final row wraps
            # the pointer to row zero for the next hardware-loop iteration.
            # 3 ops per row: RMS-mean (RSQRT scalar=sqrt(N) ->
            # sqrt(N)/sqrt(sum(x^2)) = 1/rms), broadcast scale by that LALU result, gamma multiply.
            # Caller uploads a plain gamma -- no gamma*sqrt(N) re-rounding.
            y_delta = row_size if row_idx < U - 1 else -((U - 1) * row_size)
            self.ue_arithmetic_op(
                0, 0, 0, 0, 0, LALU_MODE.MODE_RSQRT.value, 0,
                URAM_SECTION.URAM_A.value, 0, 0, URAM_WRITE_SRC.URAM_WB_DISABLE.value,
                UE_MODE.RMS, 0, y_delta, 0, 0, 0, 0, 0,
                inst_pointer_idx=rms_ptr, formats=formats)
            self.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT, sram, sram, N, formats=formats)
            self.eltwise_mul_core(sram, gamma_sram_addr, sram, N, formats=output_a_formats)

        # ===== outer chunk loop (2 live PBI pointers: row_load_ptr, row_store_ptr) =====
        program_dram_start_addr = self.get_program_dram_addr()
        cur_inst_count = self.capture_count
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES))

        self.generate_instruction_add_imm(src_reg_idx=gpr_M_reg, immediate_value=0, dst_reg_idx=remaining_reg)
        self.generate_instruction_reg_min(rows_take_reg, remaining_reg, u_reg)
        body_start_inst_cnt = self.capture_count

        # Batched DMA load: rows_take rows in ONE transfer into SRAM rows [0, rows_take). The pointer
        # auto-advances by chunk_stride (=U*row_bytes) for the next chunk.
        _dma_len()
        _set(row_load_ptr, PBI_FIELD.DMA_LENGTH, dma_len_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=chunk_stride, sram_address=vector_sram_addr, element_size=0, inst_pointer_idx=row_load_ptr)

        # Unrolled plain per-row compute over all U slots. Only rows [0, rows_take) hold real data
        # and only they are stored below; slots [rows_take, U) compute on stale SRAM and are dropped.
        for j in range(U):
            _rms_row(vector_sram_addr + j * row_bytes, j)

        # Batched DMA store: rows_take rows in ONE transfer (dma_len_reg unchanged since the load).
        _set(row_store_ptr, PBI_FIELD.DMA_LENGTH, dma_len_reg)
        self.sram_to_accelerator_memory(sram_address=vector_sram_addr, accelerator_dram_address=chunk_stride, element_size=0, inst_pointer_idx=row_store_ptr)

        # Recompute the next chunk's row count (DRAM cursors auto-advanced via the DMA pointers).
        self.generate_instruction_reg_sub(remaining_reg, remaining_reg, rows_take_reg)
        self.generate_instruction_reg_min(rows_take_reg, remaining_reg, u_reg)

        outer_loop_size = self.capture_count - body_start_inst_cnt + 2
        self.generate_instruction_jump_rela_jnz(outer_loop_size, remaining_reg)

        print(f"RMS norm dynamic (chunk-tiled) outer loop body size: {outer_loop_size} "
              f"(U={U} rows/chunk × ceil(M/U) chunks, M=GPR[{gpr_M_reg}], N={N} compile-time addr, "
              f"sqrt(N)=GPR[{gpr_sqrt_n_reg}] runtime, 3 PBI pointers)")
        assert outer_loop_size <= 256, f"{fn}: outer loop body {outer_loop_size} exceeds i-cache budget 256"

        self.release_inst_ptr(rms_ptr)
        self.release_inst_ptr(row_store_ptr)
        self.release_inst_ptr(row_load_ptr)
        for _ in range(len(_alloc_list)):
            self.release_isa_reg()

        return 3 * M * N + M * N  # RMS + gamma mul

    def rms_norm_core_dram_legacy(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, GAMMA_DRAM_ADDR: int,
                                  *, formats: Optional[TensorFormats] = None) -> None:
        """
        Legacy RMS-norm DRAM path that emits one software-unrolled row op sequence per row.
        """
        formats = self._resolve_tensor_formats(formats)
        vector_sram_addr = 0x00000
        gamma_sram_addr = URAM_B_BASE

        self.accelerator_memory_to_sram(accelerator_dram_address=GAMMA_DRAM_ADDR,
                                        sram_address=gamma_sram_addr,
                                        element_size=N)

        chunk_size = min(URAM_NEAR_FULL_ELEMENTS // N, M)
        print(f"Chunk size: {chunk_size} for M={M}, N={N}")
        assert chunk_size >= 1 and chunk_size <= M, f"chunk_size={chunk_size} must be greater than 0 and less than M={M}"

        for i, m_take in self.chunk_ranges(M, chunk_size):
            self.accelerator_memory_to_sram(accelerator_dram_address=A_DRAM_ADDR + i * N * 2,
                                            sram_address=vector_sram_addr,
                                            element_size=m_take * N)
            for j in range(m_take):
                self.rms_norm_core(vector_sram_addr + j * N * 2, vector_sram_addr + j * N * 2, N, gamma_sram_addr, formats=formats)

            self.sram_to_accelerator_memory(sram_address=vector_sram_addr,
                                            accelerator_dram_address=OUTPUT_DRAM_ADDR + i * N * 2,
                                            element_size=m_take * N)

        # Total Theoretical FLOPS: 3 * M * N + M * N (gamma)
        total_flops = 3 * M * N + M * N # exp(x), sum(x), broadcast_mul, eltwise_mul(gamma)
        return total_flops

    def rms_norm_core_dram_epsilon(self, M: int, N: int, A_DRAM_ADDR: int,
                                   OUTPUT_DRAM_ADDR: int, GAMMA_DRAM_ADDR: int,
                                   epsilon: float = 1e-6) -> int:
        """Capture row-wise ``x * rsqrt(mean(x**2) + epsilon) * gamma``.

        Adds ``N * epsilon`` once, after the complete squared-sum reduction and
        before LALU RSQRT, using the existing bias adder. The RSQRT scalar is
        ``sqrt(N)``. Constants and gamma use BF16 storage, with the normal BF19
        reduction/LALU arithmetic and BF16 intermediate writebacks; this is the
        epsilon-aware formula, not a promise of FP32-identical results. Gamma is
        the learned multiplier directly (there is no implicit addition of one).

        M and N are capture-time dimensions. N must be a whole number of engine
        vectors and fit one URAM bank. Input and output may be the same matrix.
        Like weight upload, the first call for an (N, epsilon) pair performs a
        host DMA write of a cached 64-byte constant in the params allocator.
        The captured program reloads that constant into bias BRAM on every call,
        so intervening operations may freely use bias BRAM. All URAM staging and
        bias BRAM contents are scratch. Existing epsilon-free helpers are unchanged.
        """
        if not isinstance(M, int) or M < 1:
            raise ValueError("rms_norm_core_dram_epsilon: M must be a positive integer")
        if not isinstance(N, int) or N < UE_VECTOR_SIZE or N % UE_VECTOR_SIZE:
            raise ValueError(
                f"rms_norm_core_dram_epsilon: N must be a positive multiple of {UE_VECTOR_SIZE}")
        if N > URAM_NEAR_FULL_ELEMENTS:
            raise ValueError("rms_norm_core_dram_epsilon: N must fit one URAM bank")
        epsilon = float(epsilon)
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("rms_norm_core_dram_epsilon: epsilon must be finite and nonnegative")

        bias = torch.tensor(N * epsilon, dtype=torch.bfloat16)
        if not torch.isfinite(bias).item() or (epsilon > 0 and bias.item() == 0):
            raise ValueError("rms_norm_core_dram_epsilon: N * epsilon is outside BF16 range")
        key = (N, epsilon)
        bias_dram_addr = self._rms_epsilon_constants.get(key)
        if bias_dram_addr is None:
            # One full beat on either supported AXI width. Only element zero is
            # consumed, because each row RMS operation resets the bias address.
            constant = torch.zeros(32, dtype=torch.bfloat16)
            constant[0] = bias
            bias_dram_addr = self.allocate_params_dram(64, align_bytes=64)
            written = self.dma_write(self.h2c_device, bias_dram_addr, constant, 64)
            if written != 64:
                raise RuntimeError(
                    f"RMS epsilon constant DMA wrote {written} of 64 bytes at {bias_dram_addr:#x}")
            self._rms_epsilon_constants[key] = bias_dram_addr

        self.accelerator_memory_to_bias_sram(bias_dram_addr, 32)
        self.accelerator_memory_to_sram(GAMMA_DRAM_ADDR, URAM_B_BASE, N)
        chunk_size = min(URAM_NEAR_FULL_ELEMENTS // N, M)
        for row_start, rows_take in self.chunk_ranges(M, chunk_size):
            self.accelerator_memory_to_sram(A_DRAM_ADDR + row_start * N * 2, 0, rows_take * N)
            for row in range(rows_take):
                row_sram_addr = row * N * 2
                self.start_queue_for_bf16_rms_mean(row_sram_addr, N, bias_adder_en=True)
                self.start_queue_broadcast(
                    UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                    row_sram_addr, row_sram_addr, N)
                self.eltwise_mul_core(row_sram_addr, URAM_B_BASE, row_sram_addr, N)
            self.sram_to_accelerator_memory(
                0, OUTPUT_DRAM_ADDR + row_start * N * 2, rows_take * N)
        return 4 * M * N

    # rms_norm dram version of rms norm core
    def rms_norm_core_dram(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, GAMMA_DRAM_ADDR: int,
                           gpr_M_reg: Optional[int] = None, gpr_N_reg: Optional[int] = None,
                           gpr_rms_scale_reg: Optional[int] = None,
                           gpr_a_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                           gpr_gamma_addr: Optional[int] = None,
                           gpr_sqrt_n_reg: Optional[int] = None,
                           *, formats: Optional[TensorFormats] = None) -> int:
        """RMS norm DRAM entrypoint; dispatches on whether any runtime register is supplied:

        - **Any** of ``gpr_M_reg`` / ``gpr_N_reg`` / ``gpr_sqrt_n_reg`` (or a GPR DRAM base):
          :meth:`rms_norm_core_dram_dynamic` — runtime **M** and a runtime ``sqrt(N)`` RSQRT scalar.
          Any dimension register not supplied is auto-allocated and seeded from the compile-time
          ``M`` / ``N`` (mirrors :meth:`matmat_mul_core`), so a ``gpr_M_reg``-only call — the former
          PBI decode contract — transparently runs the dynamic core with ``N`` / ``sqrt(N)`` baked
          into registers. ``gpr_rms_scale_reg`` is deprecated/ignored. (The PBI tier is retired:
          the dynamic core subsumes runtime-M with baked N.)
        - **No** GPRs (default): :meth:`rms_norm_core_dram_legacy` — compile-time ``chunk_size`` tiling.

        ``gpr_a_addr`` / ``gpr_out_addr`` / ``gpr_gamma_addr`` (dynamic path) optionally source the
        input / output / gamma DRAM bases from GPRs (word addr).
        """
        formats = self._resolve_tensor_formats(formats)
        if any(r is not None for r in (gpr_M_reg, gpr_N_reg, gpr_sqrt_n_reg,
                                       gpr_a_addr, gpr_out_addr, gpr_gamma_addr)):
            # Any runtime register -> the dynamic core (it subsumes the retired PBI path). The missing
            # dimension registers are auto-allocated and seeded from the compile-time M / N, so a
            # caller supplying only gpr_M_reg still runs dynamic. gpr_rms_scale_reg: compat, ignored.
            _seeded = []
            if gpr_N_reg is None:
                gpr_N_reg = self.alloc_isa_reg(); _seeded.append(gpr_N_reg)
                self.generate_instruction_add_set(gpr_N_reg, N)
            if gpr_sqrt_n_reg is None:
                gpr_sqrt_n_reg = self.alloc_isa_reg(); _seeded.append(gpr_sqrt_n_reg)
                self.generate_instruction_add_set(gpr_sqrt_n_reg, self.float_to_bf19(float(N ** 0.5)))
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg(); _seeded.append(gpr_M_reg)
                self.generate_instruction_add_set(gpr_M_reg, M)
            result = self.rms_norm_core_dram_dynamic(
                M=M, N=N, A_DRAM_ADDR=A_DRAM_ADDR, OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR, GAMMA_DRAM_ADDR=GAMMA_DRAM_ADDR,
                gpr_M_reg=gpr_M_reg, gpr_N_reg=gpr_N_reg, gpr_sqrt_n_reg=gpr_sqrt_n_reg,
                gpr_rms_scale_reg=gpr_rms_scale_reg,
                gpr_a_addr=gpr_a_addr, gpr_out_addr=gpr_out_addr, gpr_gamma_addr=gpr_gamma_addr,
                formats=formats,
            )
            for _ in _seeded:
                self.release_isa_reg()
            return result

        return self.rms_norm_core_dram_legacy(
            M=M,
            N=N,
            A_DRAM_ADDR=A_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
            GAMMA_DRAM_ADDR=GAMMA_DRAM_ADDR,
            formats=formats,
        )

    # we need a layer norm core that takes in a vector and outputs a vector
    def layer_norm_core(self, vector_sram_start_addr: int, output_sram_wb_addr: int, N: int, zeros_sram_start_addr: int = None, input_gamma_sram_start_addr: int = None, input_beta_sram_start_addr: int = None,
                        *, formats: Optional[TensorFormats] = None) -> None:
        """
        Core layer norm: normalizes vector x -> x / rms(x).
        Args:
            M: number of rows in the input matrix
            N: number of columns in the input matrix
            vector_sram_start_addr: vector_sram_start_addr
            output_sram_wb_addr: output_sram_wb_addr
            N: number of elements
            input_gamma_sram_start_addr: input_gamma_sram_start_addr
            input_beta_sram_start_addr: input_beta_sram_start_addr
        """

        formats = self._resolve_tensor_formats(formats)
        self.start_queue_for_bf16_layer_norm_mean(vector_sram_start_addr, zeros_sram_start_addr, N, formats=formats)
        self.start_queue_broadcast(UE_MODE.ADD_BROADCAST, BROADCAST_MODE.LALU_RESULT_NEGATE, vector_sram_start_addr, output_sram_wb_addr, N, formats=formats) # use 1/rms(x) result from LALU
        self.start_queue_for_bf16_rms_mean(output_sram_wb_addr, N, formats=formats.with_formats(a=formats.output))
        self.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT, output_sram_wb_addr, output_sram_wb_addr, N, formats=formats.with_formats(a=formats.output)) # use 1/rms(x) result from LALU
        if input_gamma_sram_start_addr is not None:
            self.eltwise_mul_core(output_sram_wb_addr, input_gamma_sram_start_addr, output_sram_wb_addr, N, formats=formats.with_formats(a=formats.output))
        if input_beta_sram_start_addr is not None:
            self.eltwise_add_core(output_sram_wb_addr, input_beta_sram_start_addr, output_sram_wb_addr, N, formats=formats.with_formats(a=formats.output))


    def layer_norm_core_dram_pbi(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                 GAMMA_DRAM_ADDR: int = None, BETA_DRAM_ADDR: int = None,
                                 gpr_M_reg: int = None, ZEROS_DRAM_ADDR: int = None,
                                 gpr_a_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                                 gpr_gamma_addr: Optional[int] = None, gpr_beta_addr: Optional[int] = None) -> int:
        # DEPRECATED REFERENCE ONLY: deliberately unreachable, even under ``python -O``.
        raise RuntimeError("layer_norm_core_dram_pbi is deprecated; use layer_norm_core_dram_dynamic")
        """PBI-backed layer norm.  Matches the legacy's chunk-tiled DMA granularity so performance
        is on par, while the captured program shrinks from ~M*6 instructions to ~chunk_size*6+4.

        **DMA chunk tiling (key to performance):**
        The legacy path loads ``chunk_size = min(URAM_NEAR_FULL_ELEMENTS // N, M)`` rows per DMA
        call to amortise per-transfer overhead.  This PBI path does the same: each loop iteration
        loads ``chunk_size`` rows in a single DMA, Python-unrolls ``chunk_size`` ``layer_norm_core``
        calls at different URAM_A offsets, then stores ``chunk_size`` rows in a single DMA.

        **Batch dimension (gpr_M_reg):**
        ``gpr_M_reg`` is a GPR index 1..15.  The caller must prime it with the number of **chunks**
        ``M // chunk_size``, *not* with ``M`` directly.  ``chunk_size`` is
        ``min(URAM_NEAR_FULL_ELEMENTS // N, M)``; both the caller and this function compute it from
        the same formula so they agree.  ``M`` itself is only used for FLOPs accounting and the
        ``M % chunk_size == 0`` assertion.

        Caller must have start_capture() active.
        """
        assert M >= 1, "layer_norm_core_dram_pbi() requires M >= 1"
        if not (1 <= gpr_M_reg <= 15):
            raise ValueError(f"layer_norm_core_dram_pbi: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}")
        self._validate_addr_gprs("layer_norm_core_dram_pbi", gpr_M_reg, {
            "gpr_a_addr": gpr_a_addr, "gpr_out_addr": gpr_out_addr,
            "gpr_gamma_addr": gpr_gamma_addr, "gpr_beta_addr": gpr_beta_addr,
        })
        if gpr_gamma_addr is not None and GAMMA_DRAM_ADDR is None:
            raise ValueError("layer_norm_core_dram_pbi: gpr_gamma_addr given but GAMMA_DRAM_ADDR is None")
        if gpr_beta_addr is not None and BETA_DRAM_ADDR is None:
            raise ValueError("layer_norm_core_dram_pbi: gpr_beta_addr given but BETA_DRAM_ADDR is None")
        assert self.is_capture_on, "layer_norm_core_dram_pbi() requires active capture"
        assert N % UE_VECTOR_SIZE == 0, f"layer_norm_core_dram_pbi() requires N to be a multiple of {UE_VECTOR_SIZE}, got N={N}"
        if N > URAM_NEAR_FULL_ELEMENTS:
            raise ValueError(
                f"layer_norm_core_dram_pbi: N={N} exceeds URAM_NEAR_FULL_ELEMENTS={URAM_NEAR_FULL_ELEMENTS} "
                "(one row must fit in URAM_A staging)."
            )

        bpe = 2
        row_bytes = N * bpe

        # ops_per_row: number of ISA instructions layer_norm_core emits for one row.
        # 4 queue ops (mean, subtract, rms, scale) + 1 per optional param.
        ops_per_row = 4 + (1 if GAMMA_DRAM_ADDR is not None else 0) + (1 if BETA_DRAM_ADDR is not None else 0)
        # I-cache is 256 instructions.  Loop body = 1 (pbi_load) + chunk_size*ops_per_row
        # + 1 (pbi_store) + 2 (loop_end add_dec + jump) = chunk_size*ops_per_row + 4.
        max_chunk_from_icache = (256 - 4) // ops_per_row

        # Largest divisor of M that satisfies both the URAM capacity and the i-cache limit.
        ideal = min(URAM_NEAR_FULL_ELEMENTS // N, M, max_chunk_from_icache)
        chunk_size = ideal
        while M % chunk_size != 0:
            chunk_size -= 1  # guaranteed to terminate; M % 1 == 0 always
        n_chunks    = M // chunk_size
        chunk_bytes = chunk_size * row_bytes

        # URAM_A: chunk_size input/output rows per iteration
        # URAM_B: zeros | gamma (opt) | beta (opt) — static, loaded once before the loop
        vector_sram_addr = 0x00000
        zeros_sram_addr  = URAM_B_BASE
        params_sram_addr = zeros_sram_addr + N * bpe

        gamma_sram_addr = None
        beta_sram_addr  = None

        if ZEROS_DRAM_ADDR is not None:
            zeros_dram_addr = ZEROS_DRAM_ADDR          # caller-supplied shared zeros buffer
        else:
            zeros_dram_addr = self.get_params_dram_addr()
            self.allocate_params_dram(N * bpe)
            self.dma_write(DMA_DEVICE_H2C, zeros_dram_addr, torch.zeros(N, dtype=torch.bfloat16), N * bpe)

        self.accelerator_memory_to_sram(accelerator_dram_address=zeros_dram_addr,
                                        sram_address=zeros_sram_addr, element_size=N)

        if GAMMA_DRAM_ADDR is not None:
            gamma_sram_addr = params_sram_addr
            self.accelerator_memory_to_sram(accelerator_dram_address=GAMMA_DRAM_ADDR,
                                            sram_address=gamma_sram_addr, element_size=N,
                                            general_reg_src=gpr_gamma_addr)
            params_sram_addr += N * bpe

        if BETA_DRAM_ADDR is not None:
            beta_sram_addr = params_sram_addr
            self.accelerator_memory_to_sram(accelerator_dram_address=BETA_DRAM_ADDR,
                                            sram_address=beta_sram_addr, element_size=N,
                                            general_reg_src=gpr_beta_addr)
            params_sram_addr += N * bpe

        _, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_addr)

        row_load_ptr  = self.alloc_inst_ptr()
        row_store_ptr = self.alloc_inst_ptr()

        # PBI load: one call advances by chunk_bytes, loading chunk_size rows into URAM_A.
        self.generate_instruction_pbi_init(
            dram_shared_addr=A_DRAM_ADDR,
            dma_length=chunk_bytes,
            output_size=0, uram_length=0,
            uram_a_start_addr=0, uram_b_start_addr=0, uram_wb_addr=0,
            uram_dst_addr=vector_uram_start_addr,
            fmax_context_addr=0,
            inst_pointer_idx=row_load_ptr,
        )
        # PBI store: reads chunk_size rows from URAM_A (lines 0..chunk_size*N/lanes-1).
        self.generate_instruction_pbi_init(
            dram_shared_addr=OUTPUT_DRAM_ADDR,
            dma_length=chunk_bytes,
            output_size=0, uram_length=0,
            uram_a_start_addr=vector_uram_start_addr,
            uram_b_start_addr=vector_uram_start_addr,
            uram_wb_addr=0, uram_dst_addr=0, fmax_context_addr=0,
            inst_pointer_idx=row_store_ptr,
        )

        # Optional: source the input/output pointer bases from GPRs (word addr) once before the loop.
        if gpr_a_addr is not None:
            self._pbi_override_dram_base_from_gpr(row_load_ptr, gpr_a_addr)
        if gpr_out_addr is not None:
            self._pbi_override_dram_base_from_gpr(row_store_ptr, gpr_out_addr)

        program_dram_start_addr = self.get_program_dram_addr()
        cur_inst_count = self.capture_count
        jump_target_word_addr = ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES
        )
        self.generate_instruction_jump_abs(jump_target_word_addr)
        # gpr_M_reg holds n_chunks (primed by caller with M // chunk_size).
        self.loop_start(loop_cnt=n_chunks, gpr_loop_cnt=gpr_M_reg)

        # Load chunk_size rows in one DMA.
        self.accelerator_memory_to_sram(
            accelerator_dram_address=chunk_bytes,
            sram_address=vector_sram_addr,
            element_size=0,
            inst_pointer_idx=row_load_ptr,
        )

        # Python-unroll chunk_size layer_norm_core calls at consecutive URAM_A offsets.
        # This mirrors what the legacy inner loop does after loading the chunk.
        for j in range(chunk_size):
            row_sram = vector_sram_addr + j * row_bytes
            self.layer_norm_core(
                vector_sram_start_addr=row_sram,
                output_sram_wb_addr=row_sram,
                N=N,
                zeros_sram_start_addr=zeros_sram_addr,
                input_gamma_sram_start_addr=gamma_sram_addr,
                input_beta_sram_start_addr=beta_sram_addr,
            )

        # Store chunk_size rows in one DMA.
        self.sram_to_accelerator_memory(
            sram_address=vector_sram_addr,
            accelerator_dram_address=chunk_bytes,
            element_size=0,
            inst_pointer_idx=row_store_ptr,
        )

        outer_loop_size = self.loop_end()
        print(f"Layer norm PBI outer loop body size: {outer_loop_size} "
            f"({chunk_size} rows/chunk × {n_chunks} chunks=GPR[{gpr_M_reg}], N={N})"
        )
        assert outer_loop_size <= 256, (
            f"Outer loop body {outer_loop_size} instructions exceeds i-cache limit of 256"
        )

        self.release_inst_ptr(row_store_ptr)
        self.release_inst_ptr(row_load_ptr)

        total_flops = 5 * M * N
        if gamma_sram_addr is not None:
            total_flops += M * N
        if beta_sram_addr is not None:
            total_flops += M * N
        return total_flops

    def layer_norm_core_dram_dynamic(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                     gpr_M_reg: int, gpr_N_reg: int, gpr_sqrt_n_reg: int,
                                     gpr_n_scale_reg: Optional[int] = None,
                                     gpr_rms_scale_reg: Optional[int] = None,
                                     GAMMA_DRAM_ADDR: int = None, BETA_DRAM_ADDR: int = None, ZEROS_DRAM_ADDR: int = None,
                                     INV_N_DRAM_ADDR: int = None, MASK_DRAM_ADDR: Optional[int] = None,
                                     gpr_a_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                                     gpr_gamma_addr: Optional[int] = None, gpr_beta_addr: Optional[int] = None,
                                     gpr_invn_addr: Optional[int] = None, gpr_mask_addr: Optional[int] = None,
                                     *, formats: Optional[TensorFormats] = None) -> int:
        """Layer norm with runtime M, runtime ``sqrt(N)`` scalar, N baked at capture.

        Chunk-tiled, like :meth:`rms_norm_core_dram_dynamic`: batches up to
        ``U = min(URAM_A capacity, 16)`` rows per DMA and runs the full per-row LayerNorm sequence
        (mean prescale+reduce -> subtract -> optional mask -> rms -> scale -> optional gamma/beta) as
        PLAIN (non-PBI) software-unrolled ops at compile-time SRAM offsets; only the two DMA pointers
        (``load_ptr``/``store_ptr``) are PBI. Each unrolled row gets its own scratch row-group (past
        the U staged vector rows) so the prescale/reduce pairs stay independent across rows.

        **No runtime LALU scalars — both N-dependent scalars are folded away:**

          * **mean** ``= sum(x)/N``: prescale ``xn = x*inv_n`` into a per-row scratch region (so
            ``x`` survives at its slot for the subtract with no copy), then ``ADD_REDUCE(xn)`` +
            ``RECIP(scalar=1.0)`` (``ADD_REDUCE`` swaps the LALU operands so reduce=numerator,
            scalar=denominator -> mean/1). ``inv_n`` (every element = ``1/N``) is uploaded by the
            caller (``INV_N_DRAM_ADDR``), like gamma. **Both instructions must be plain (non-PBI):**
            ``ADD_REDUCE_MODE``'s LALU operand-swap mux in ``accelerator_wrapper.sv`` only works
            through a plain ``INSTRUCTION_UE_OP`` — driving it through a PBI pointer produces garbage
            (confirmed on HW). Correctness when a replay's runtime N is smaller than the compile-time
            N depends on ``inv_n`` being zero out to the compile-time N, not just the nearest vector boundary.
          * **1/std** ``= sqrt(N)/sqrt(sum(centered^2))``: the ``RSQRT`` scalar is a **runtime**
            value read from ``gpr_sqrt_n_reg`` (caller-primed with ``float_to_bf19(sqrt(real_N))``) via
            a complete RMS PBI row whose shared field 11 is initialized using
            ``PBI_FIELD.LALU_SCALAR``. Every per-row RSQRT is a normal UE_PBI operation. The caller
            uploads a **plain**
            gamma, exactly as in :meth:`rms_norm_core_dram_dynamic`. The **mean** ``1/N`` is still
            delivered as the ``inv_n`` vector (already runtime — the host uploads the right ``1/N``;
            its bf16 rounding is second-order).

        ``gpr_sqrt_n_reg`` (1..63) = ``float_to_bf19(sqrt(real_N))`` is required. ``gpr_n_scale_reg`` /
        ``gpr_rms_scale_reg`` are ignored (kept only for signature compatibility).

        Preloads (zeros/inv_n/gamma/beta/mask into URAM_B) are issued as plain non-PBI DMAs, not
        chained ``pbi_init`` reconfigures of one pointer: ``pbi_init``'s ``PBI_SET`` is prefetchable
        (gated only on compute-engine busy, not on a DMA still draining), so a later preload's
        ``pbi_init`` can race ahead of an earlier preload's still-in-flight DMA and silently corrupt
        it (confirmed on HW). Dynamic preloads use the serialized one-shot PBI helpers.

        Only two PBI pointers (load_ptr, store_ptr) are live — all compute is plain — well under the
        hardware's live-PBI-pointer limit, see [[dynamic-core-pbi-pointer-limit]].

        ``gpr_M_reg`` (1..15) and ``gpr_N_reg`` (1..63) are required and caller-primed.
        ``GAMMA_DRAM_ADDR`` / ``BETA_DRAM_ADDR`` are optional; ``INV_N_DRAM_ADDR`` is **required**
        (the ``1/N`` vector). ``gpr_*_addr`` optionally source DRAM bases from GPRs. ``N`` a multiple
        of ``UE_VECTOR_SIZE`` and ``<= 65536`` (so the inv_n/zeros/gamma/beta bands fit URAM_B and the
        vector fits URAM_A); ``<= 51200`` when ``MASK_DRAM_ADDR`` is given (the mask band needs
        URAM_B room too).

        **Non-vector-aligned hidden_size** is served by host-side zero padding to ``padded_N`` (a
        multiple of UE_VECTOR_SIZE), same idea as :meth:`rms_norm_core_dram_dynamic`, plus one extra wrinkle:
        mean-centering means plain zero-padding alone contaminates both the mean (pad lanes still get
        counted by a naive ``1/padded_N``) and the variance (subtracting the mean turns pad lanes'
        value from 0 into ``-mean``, leaking into the RMS reduce). Both are neutralized without any
        RTL change:

          * The mean contamination is fixed by also zero-padding ``inv_n`` itself: real lanes carry
            ``1/N`` (the true, un-padded N), pad lanes carry ``0``, so ``xn = x*inv_n`` is already
            exactly 0 in the pad lanes.
          * The variance contamination is fixed by ``MASK_DRAM_ADDR``, a caller-uploaded 0/1 vector
            (``1`` for the ``N`` real lanes, ``0`` for the pad lanes). After subtracting the mean
            (which reintroduces ``-mean`` in the pad lanes), the body multiplies by this mask before
            the RMS reduce, re-zeroing the pad lanes.

        ``MASK_DRAM_ADDR`` is optional; omitting it reproduces the exact instruction sequence for
        vector-aligned callers. Gamma/beta pad lanes don't need special handling: after masking they're
        exactly 0 through the gamma multiply, and the caller slices ``[:N]`` off the output anyway.
        """
        formats = self._resolve_tensor_formats(formats)
        fn = "layer_norm_core_dram_dynamic"
        assert M >= 1 and N >= 1, f"{fn}: require M>=1 and N>=1"
        if N % UE_VECTOR_SIZE != 0:
            raise ValueError(f"{fn}: N must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}, got N={N}")
        # 4 (or 5 with a mask) bands share URAM_B's rows in use: 1024 (800) of a full
        # bank, half that under half_uram_size.
        BAND_ROWS = (800 if MASK_DRAM_ADDR is not None else 1024) * URAM_ROWS // 4096
        max_N_for_bands = BAND_ROWS * UE_VECTOR_SIZE
        if N > max_N_for_bands:
            raise ValueError(f"{fn}: N={N} exceeds {max_N_for_bands} (inv_n/zeros/gamma/beta{'/mask' if MASK_DRAM_ADDR is not None else ''} URAM_B bands must fit)")
        if N > URAM_NEAR_FULL_ELEMENTS:
            raise ValueError(f"{fn}: N={N} exceeds URAM_NEAR_FULL_ELEMENTS={URAM_NEAR_FULL_ELEMENTS} (vector must fit URAM_A staging)")
        if INV_N_DRAM_ADDR is None:
            raise ValueError(f"{fn}: INV_N_DRAM_ADDR is required (the 1/N vector; caller uploads a length-N tensor of value 1/N)")
        if GAMMA_DRAM_ADDR is None:
            raise ValueError(f"{fn}: GAMMA_DRAM_ADDR is required (the per-row gamma multiply is always "
                             "emitted; pass a plain ones vector for a no-gamma layer norm)")
        # gpr_n_scale_reg / gpr_rms_scale_reg are deprecated/ignored. gpr_M_reg / gpr_N_reg /
        # gpr_sqrt_n_reg are the required runtime registers (sqrt(N) is a runtime RSQRT scalar).
        for _nm, _rg, _hi in (("gpr_M_reg", gpr_M_reg, 15), ("gpr_N_reg", gpr_N_reg, 63),
                              ("gpr_sqrt_n_reg", gpr_sqrt_n_reg, 63)):
            if _rg is None or not (1 <= _rg <= _hi):
                raise ValueError(f"{fn}: {_nm} must be a GPR index 1..{_hi}, got {_rg}")
        if len({gpr_M_reg, gpr_N_reg, gpr_sqrt_n_reg}) != 3:
            raise ValueError(f"{fn}: gpr_M_reg/gpr_N_reg/gpr_sqrt_n_reg must be distinct")
        if gpr_gamma_addr is not None and GAMMA_DRAM_ADDR is None:
            raise ValueError(f"{fn}: gpr_gamma_addr given but GAMMA_DRAM_ADDR is None")
        if gpr_beta_addr is not None and BETA_DRAM_ADDR is None:
            raise ValueError(f"{fn}: gpr_beta_addr given but BETA_DRAM_ADDR is None")
        if gpr_mask_addr is not None and MASK_DRAM_ADDR is None:
            raise ValueError(f"{fn}: gpr_mask_addr given but MASK_DRAM_ADDR is None")
        self._validate_addr_gprs(fn, gpr_M_reg, {
            "gpr_a_addr": gpr_a_addr, "gpr_out_addr": gpr_out_addr,
            "gpr_gamma_addr": gpr_gamma_addr, "gpr_beta_addr": gpr_beta_addr, "gpr_invn_addr": gpr_invn_addr,
            "gpr_mask_addr": gpr_mask_addr,
        })
        for _nm, _rg in (("gpr_a_addr", gpr_a_addr), ("gpr_out_addr", gpr_out_addr),
                         ("gpr_gamma_addr", gpr_gamma_addr), ("gpr_beta_addr", gpr_beta_addr),
                         ("gpr_invn_addr", gpr_invn_addr), ("gpr_mask_addr", gpr_mask_addr)):
            if _rg is not None and _rg in (gpr_N_reg, gpr_sqrt_n_reg):
                raise ValueError(f"{fn}: {_nm}={_rg} collides with gpr_N_reg/gpr_sqrt_n_reg")
        assert self.is_capture_on, f"{fn}() requires active capture"

        # N baked at capture, M runtime (see class docstring). The mean stays a plain ADD_REDUCE
        # (broken via PBI — see [[pbi-hazards-add-reduce-and-preload-race]]).
        #
        # URAM_A: U vector row-groups [0, U*N/lanes) + one shared SCRATCH row-group (prescale output, so x
        # survives for the subtract). URAM_B bands: zeros@0, gamma@1*BAND_ROWS, beta@2*BAND_ROWS,
        # inv_n@3*BAND_ROWS, mask(optional)@4*BAND_ROWS.
        Z_ZEROS, Z_GAMMA, Z_BETA, Z_INV_N = 0, BAND_ROWS, 2 * BAND_ROWS, 3 * BAND_ROWS
        Z_MASK = 4 * BAND_ROWS if MASK_DRAM_ADDR is not None else None
        vector_sram_addr = 0x00000
        zeros_sram_addr  = URAM_B_BASE
        gamma_sram_addr  = URAM_B_BASE + Z_GAMMA * UE_VECTOR_SIZE * 2
        beta_sram_addr   = URAM_B_BASE + Z_BETA * UE_VECTOR_SIZE * 2
        invn_sram_addr   = URAM_B_BASE + Z_INV_N * UE_VECTOR_SIZE * 2
        mask_sram_addr   = URAM_B_BASE + Z_MASK * UE_VECTOR_SIZE * 2 if Z_MASK is not None else None
        _, vector_uram_row = self.sram_address_to_uram_address(vector_sram_addr)

        bytes_per_element = 2
        row_bytes = N * bytes_per_element            # compile-time
        MAX_ROWS = N // UE_VECTOR_SIZE               # compile-time URAM rows per token / mean row_size
        # std's sqrt(N) is a RUNTIME RSQRT scalar read from gpr_sqrt_n_reg via a set-once scalar
        # pointer (below), not baked here. The caller primes it with float_to_bf19(sqrt(real_N)) — the
        # UNPADDED size (the RMS reduce sums centered^2 over the padded row but the mask zeroes pad
        # lanes, so the sqrt factor must use real_N), and uploads a plain gamma.

        # Unroll factor U: U vector row-groups + U per-row scratch row-groups must fit URAM_A; capped
        # at 16 so the unrolled body stays under the i-cache window, AND capped at the template M so a
        # small-M caller doesn't over-compute (the last chunk always computes U rows but stores only
        # rows_take, so U > real M wastes compute — see rms_norm_core_dram_dynamic). M is the template
        # row count; the runtime count rides gpr_M_reg, so the cap only sets the unroll granularity and
        # never changes correctness for a larger runtime M. Each unrolled row gets its own scratch
        # (SCRATCH_BASE + j*MAX_ROWS) rather than sharing one, since a shared scratch would be a WAR
        # hazard between row j's reduce and row j+1's prescale (URAM addresses aren't hazard-tracked
        # the way the single LALU register is).
        U = max(1, min(URAM_NEAR_FULL_ADDR // MAX_ROWS // 2, 16, M))
        SCRATCH_BASE = vector_uram_row + U * MAX_ROWS  # per-row prescale scratch, past all U vector rows

        _alloc_list = []
        def _alloc():
            r = self.alloc_isa_reg(); _alloc_list.append(r); return r

        remaining_reg = _alloc()   # rows not yet processed
        rows_take_reg = _alloc()   # min(remaining, U) -- this chunk's row count
        dma_len_reg   = _alloc()   # rows_take*row_bytes (chunk DMA length, load and store)
        u_reg         = _alloc()   # U literal (reg_min clamp)
        # dma_len = rows_take * row_bytes: a 1-cycle SHL when row_bytes is a power of two (the common
        # case), else a mul32 (rare non-pow2 host-padded N).
        row_bytes_is_pow2 = (row_bytes & (row_bytes - 1)) == 0
        row_bytes_shift = (row_bytes.bit_length() - 1) if row_bytes_is_pow2 else 0
        rowb_reg = None if row_bytes_is_pow2 else _alloc()
        if rowb_reg is not None:
            self.generate_instruction_add_set(rowb_reg, row_bytes)
        self.generate_instruction_add_set(u_reg, U)

        def _set(ptr, field, reg):
            self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)

        def _dma_len():
            if row_bytes_is_pow2:
                self.generate_instruction_shl(dma_len_reg, rows_take_reg, row_bytes_shift)
            else:
                self.generate_instruction_mul32_reg(dma_len_reg, rows_take_reg, rowb_reg)

        load_ptr  = self.alloc_inst_ptr()
        store_ptr = self.alloc_inst_ptr()
        rms_ptr = self.alloc_inst_ptr()   # complete UE_PBI state for the runtime-scalar RMS op

        # --- one-shot pre-loop loads of zeros / inv_n / gamma / beta / mask into URAM_B ---
        if ZEROS_DRAM_ADDR is not None:
            zeros_dram_addr = ZEROS_DRAM_ADDR
        else:
            zeros_dram_addr = self.get_params_dram_addr()
            self.allocate_params_dram(N * 2)
            self.dma_write(self.h2c_device, zeros_dram_addr, torch.zeros(N, dtype=formats.b.dtype), N * 2)

        # Plain (non-PBI) DMA preloads — see [[pbi-hazards-add-reduce-and-preload-race]] (chained
        # pbi_init reconfigures can race ahead of a still-draining DMA).
        def _preload(dram_addr, sram_addr, gpr_base):
            self.accelerator_memory_to_sram(
                accelerator_dram_address=(0 if gpr_base is not None else dram_addr),
                sram_address=sram_addr, element_size=N, general_reg_src=gpr_base)

        _preload(zeros_dram_addr, zeros_sram_addr, None)
        _preload(INV_N_DRAM_ADDR, invn_sram_addr, gpr_invn_addr)
        if GAMMA_DRAM_ADDR is not None:
            _preload(GAMMA_DRAM_ADDR, gamma_sram_addr, gpr_gamma_addr)
        if BETA_DRAM_ADDR is not None:
            _preload(BETA_DRAM_ADDR, beta_sram_addr, gpr_beta_addr)
        if MASK_DRAM_ADDR is not None:
            _preload(MASK_DRAM_ADDR, mask_sram_addr, gpr_mask_addr)

        # load_ptr / store_ptr: ONE batched transfer of rows_take rows per chunk. Both auto-increment
        # their DRAM cursor by the full-chunk stride U*row_bytes each transfer, so no per-chunk
        # DRAM_ADDR set is needed. DMA_LENGTH (actual transfer size) is set per chunk.
        chunk_stride = U * row_bytes
        self.generate_instruction_pbi_init(dram_shared_addr=A_DRAM_ADDR, dma_length=chunk_stride,
                                           uram_dst_addr=vector_uram_row, inst_pointer_idx=load_ptr)
        self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, dma_length=chunk_stride,
                                           uram_a_start_addr=vector_uram_row,
                                           uram_b_start_addr=vector_uram_row, inst_pointer_idx=store_ptr)
        # Optional dynamic DRAM bases: override the pointer bases once (auto-inc then walks from there).
        if gpr_a_addr is not None:
            self._pbi_override_dram_base_from_gpr(load_ptr, gpr_a_addr)
        if gpr_out_addr is not None:
            self._pbi_override_dram_base_from_gpr(store_ptr, gpr_out_addr)

        self.generate_instruction_pbi_init(
            uram_length=MAX_ROWS,
            uram_a_start_addr=vector_uram_row,
            inst_pointer_idx=rms_ptr,
        )
        # Arithmetic UE_PBI interprets shared field 11 as lalu_scalar.
        _set(rms_ptr, PBI_FIELD.LALU_SCALAR, gpr_sqrt_n_reg)

        output_a_formats = formats.with_formats(a=formats.output)

        def _ln_row(sram, scratch_row, row_idx):
            # Full per-row LayerNorm as PLAIN ops at a compile-time SRAM offset. mean via inv_n
            # prescale into this row's SCRATCH (x survives at `sram`) + ADD_REDUCE(scratch) +
            # RECIP(1.0); then subtract mean, optional mask, rms-of-centered (RSQRT scalar=sqrt(real_N),
            # so sqrt(N) rides the scalar like legacy and gamma is plain), scale, optional gamma/beta.
            _, urow = self.sram_address_to_uram_address(sram)
            self.ue_arithmetic_op(
                0, 0, 1, 0, 0, LALU_MODE.BYPASS.value, 0, URAM_SECTION.URAM_A.value,
                0, scratch_row, URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                UE_MODE.ELTWISE_MUL, 0, urow, Z_INV_N, MAX_ROWS, 0, 0, 0, formats=formats)
            self.ue_arithmetic_op(
                0, 0, 1, 0, 0, LALU_MODE.MODE_RECIP.value, self.float_to_bf19(1.0), URAM_SECTION.URAM_A.value,
                0, 0, URAM_WRITE_SRC.URAM_WB_DISABLE.value,
                UE_MODE.ADD_REDUCE, 0, scratch_row, Z_ZEROS, MAX_ROWS, 0, 0, 0, formats=output_a_formats)
            self.start_queue_broadcast(UE_MODE.ADD_BROADCAST, BROADCAST_MODE.LALU_RESULT_NEGATE, sram, sram, N, formats=formats)
            if MASK_DRAM_ADDR is not None:
                self.eltwise_mul_core(sram, mask_sram_addr, sram, N, formats=output_a_formats)
            # RSQRT is a normal UE_PBI arithmetic operation. Its pointer supplies the complete RMS
            # state and runtime scalar; the descriptor advances Y, wrapping after the final row.
            y_delta = MAX_ROWS if row_idx < U - 1 else -((U - 1) * MAX_ROWS)
            self.ue_arithmetic_op(
                0, 0, 0, 0, 0, LALU_MODE.MODE_RSQRT.value, 0,
                URAM_SECTION.URAM_A.value,
                0, 0, URAM_WRITE_SRC.URAM_WB_DISABLE.value,
                UE_MODE.RMS, 0, y_delta, 0, 0, 0, 0, 0,
                inst_pointer_idx=rms_ptr, formats=output_a_formats)
            self.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT, sram, sram, N, formats=output_a_formats)
            if GAMMA_DRAM_ADDR is not None:
                self.eltwise_mul_core(sram, gamma_sram_addr, sram, N, formats=output_a_formats)
            if BETA_DRAM_ADDR is not None:
                self.eltwise_add_core(sram, beta_sram_addr, sram, N, formats=output_a_formats)

        # ===== outer chunk loop (2 live PBI pointers: load_ptr, store_ptr) =====
        program_dram_start_addr = self.get_program_dram_addr()
        cur_inst_count = self.capture_count
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES))

        self.generate_instruction_add_imm(src_reg_idx=gpr_M_reg, immediate_value=0, dst_reg_idx=remaining_reg)
        self.generate_instruction_reg_min(rows_take_reg, remaining_reg, u_reg)
        body_start_inst_cnt = self.capture_count

        # Batched DMA load: rows_take rows in ONE transfer into SRAM rows [0, rows_take). The pointer
        # auto-advances by chunk_stride (=U*row_bytes) for the next chunk.
        _dma_len()
        _set(load_ptr, PBI_FIELD.DMA_LENGTH, dma_len_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=chunk_stride, sram_address=vector_sram_addr, element_size=0, inst_pointer_idx=load_ptr)

        # Unrolled plain per-row LayerNorm over all U slots; only rows [0, rows_take) are stored.
        for j in range(U):
            _ln_row(vector_sram_addr + j * row_bytes, SCRATCH_BASE + j * MAX_ROWS, j)

        # Batched DMA store: rows_take rows in ONE transfer.
        _set(store_ptr, PBI_FIELD.DMA_LENGTH, dma_len_reg)
        self.sram_to_accelerator_memory(sram_address=vector_sram_addr, accelerator_dram_address=chunk_stride, element_size=0, inst_pointer_idx=store_ptr)

        # Recompute the next chunk's row count (DRAM cursors auto-advanced via the DMA pointers).
        self.generate_instruction_reg_sub(remaining_reg, remaining_reg, rows_take_reg)
        self.generate_instruction_reg_min(rows_take_reg, remaining_reg, u_reg)

        outer_loop_size = self.capture_count - body_start_inst_cnt + 2
        self.generate_instruction_jump_rela_jnz(outer_loop_size, remaining_reg)

        print(f"Layer norm dynamic (chunk-tiled) outer loop body size: {outer_loop_size} "
              f"(U={U} rows/chunk × ceil(M/U) chunks, M=GPR[{gpr_M_reg}], N={N} compile-time addr, "
              f"sqrt(N)=GPR[{gpr_sqrt_n_reg}] runtime, 3 PBI pointers)")
        assert outer_loop_size <= 256, f"{fn}: outer loop body {outer_loop_size} exceeds i-cache budget 256"

        self.release_inst_ptr(rms_ptr)
        self.release_inst_ptr(store_ptr)
        self.release_inst_ptr(load_ptr)
        for _ in range(len(_alloc_list)):
            self.release_isa_reg()

        total_flops = 5 * M * N
        if GAMMA_DRAM_ADDR is not None:
            total_flops += M * N
        if BETA_DRAM_ADDR is not None:
            total_flops += M * N
        return total_flops

    def layer_norm_core_dram_legacy(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                     GAMMA_DRAM_ADDR: int = None, BETA_DRAM_ADDR: int = None,
                                     ZEROS_DRAM_ADDR: int = None,
                                     *, formats: Optional[TensorFormats] = None) -> int:
        """
        Legacy layer norm DRAM path: compile-time chunk-tiled, M-unrolled.
        """
        formats = self._resolve_tensor_formats(formats)
        zeros_sram_addr = URAM_B_BASE

        if ZEROS_DRAM_ADDR is not None:
            zeros_dram_addr = ZEROS_DRAM_ADDR          # caller-supplied shared zeros buffer
        else:
            zeros_dram_addr = self.get_params_dram_addr()
            self.allocate_params_dram(N * 2)
            self.dma_write(self.h2c_device, zeros_dram_addr, torch.zeros(N, dtype=formats.b.dtype), N * 2)

        # These are small enough to fit in URAM_B, the layout zeros + gamma + beta
        self.accelerator_memory_to_sram(accelerator_dram_address=zeros_dram_addr,
                                        sram_address=zeros_sram_addr,
                                        element_size=N)
        params_sram_addr = zeros_sram_addr + N * 2

        gamma_sram_addr = None
        beta_sram_addr = None

        if GAMMA_DRAM_ADDR is not None:
            gamma_sram_addr = params_sram_addr
            self.accelerator_memory_to_sram(accelerator_dram_address=GAMMA_DRAM_ADDR,
                                        sram_address=gamma_sram_addr,
                                        element_size=N)
            params_sram_addr += N * 2

        if BETA_DRAM_ADDR is not None:
            beta_sram_addr = params_sram_addr
            self.accelerator_memory_to_sram(accelerator_dram_address=BETA_DRAM_ADDR,
                                        sram_address=beta_sram_addr,
                                        element_size=N)
            params_sram_addr += N * 2

        chunk_size = min(URAM_NEAR_FULL_ELEMENTS // N, M)
        print(f"Chunk size: {chunk_size} for M={M}, N={N}")
        assert chunk_size >= 1 and chunk_size <= M, f"chunk_size={chunk_size} must be greater than 0 and less than M={M}"

        vector_sram_addr = 0x00000

        for i, m_take in self.chunk_ranges(M, chunk_size):
            self.accelerator_memory_to_sram(accelerator_dram_address=A_DRAM_ADDR + i * N * 2,
                                        sram_address=vector_sram_addr,
                                        element_size=m_take * N)

            for j in range(m_take):
                self.layer_norm_core(vector_sram_addr + j * N * 2, vector_sram_addr + j * N * 2, N, zeros_sram_addr, gamma_sram_addr, beta_sram_addr, formats=formats)

            self.sram_to_accelerator_memory(sram_address=vector_sram_addr,
                                            accelerator_dram_address=OUTPUT_DRAM_ADDR + i * N * 2,
                                            element_size=m_take * N)

        # Total Theoretical FLOPS:
        total_flops = 5 * M * N # mean(N), subtract(N), variance(N), sum(N), rsqrt(1), scale(N)
        if gamma_sram_addr is not None:
            total_flops += M * N # mul(gamma) N times
        if beta_sram_addr is not None:
            total_flops += M * N # add(beta) N times
        return total_flops

    def layer_norm_core_dram(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                              GAMMA_DRAM_ADDR: int = None, BETA_DRAM_ADDR: int = None,
                              gpr_M_reg: Optional[int] = None, ZEROS_DRAM_ADDR: int = None,
                              gpr_N_reg: Optional[int] = None, gpr_n_scale_reg: Optional[int] = None,
                              gpr_rms_scale_reg: Optional[int] = None, INV_N_DRAM_ADDR: int = None,
                              MASK_DRAM_ADDR: Optional[int] = None,
                              gpr_a_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                              gpr_gamma_addr: Optional[int] = None, gpr_beta_addr: Optional[int] = None,
                              gpr_invn_addr: Optional[int] = None, gpr_mask_addr: Optional[int] = None,
                              gpr_sqrt_n_reg: Optional[int] = None,
                              *, formats: Optional[TensorFormats] = None) -> int:
        """Layer norm DRAM entrypoint; dispatches to dynamic for any runtime argument.

        - Any runtime dimension/address GPR, ``INV_N_DRAM_ADDR``, or ``MASK_DRAM_ADDR``:
          :meth:`layer_norm_core_dram_dynamic`. Missing M/N/sqrt(N) registers are allocated and seeded
          from compile-time values, so the former runtime-M-only contract is handled by this path.
          ``gpr_n_scale_reg`` / ``gpr_rms_scale_reg`` are deprecated/ignored. ``MASK_DRAM_ADDR``
          optionally enables non-vector-aligned N via host-side zero padding.
        - No runtime arguments (default): :meth:`layer_norm_core_dram_legacy` — compile-time
          chunk-tiled, M-unrolled path.

        ``gpr_a_addr`` / ``gpr_out_addr`` / ``gpr_gamma_addr`` / ``gpr_beta_addr`` (dynamic path)
        optionally source the input/output/gamma/beta DRAM bases from GPRs (word addr). The constant
        zeros buffer stays a literal because it does not vary per layer.
        """
        formats = self._resolve_tensor_formats(formats)
        runtime_args = (gpr_M_reg, gpr_N_reg, gpr_sqrt_n_reg, gpr_a_addr, gpr_out_addr,
                        gpr_gamma_addr, gpr_beta_addr, gpr_invn_addr, gpr_mask_addr)
        if any(r is not None for r in runtime_args) or INV_N_DRAM_ADDR is not None or MASK_DRAM_ADDR is not None:
            seeded_regs = []
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_M_reg)
                self.generate_instruction_add_set(gpr_M_reg, M)
            if gpr_N_reg is None:
                gpr_N_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_N_reg)
                self.generate_instruction_add_set(gpr_N_reg, N)
            if gpr_sqrt_n_reg is None:
                gpr_sqrt_n_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_sqrt_n_reg)
                self.generate_instruction_add_set(gpr_sqrt_n_reg, self.float_to_bf19(float(N ** 0.5)))

            # The retired PBI path did not need these vectors. Materialize static compatibility
            # parameters when a runtime-M-only caller is transparently promoted to dynamic.
            if GAMMA_DRAM_ADDR is None:
                if gpr_gamma_addr is not None:
                    raise ValueError("layer_norm_core_dram: gpr_gamma_addr requires GAMMA_DRAM_ADDR")
                GAMMA_DRAM_ADDR = self.get_params_dram_addr()
                self.allocate_params_dram(N * 2)
                self.dma_write(self.h2c_device, GAMMA_DRAM_ADDR,
                               torch.ones(N, dtype=formats.b.dtype), N * 2)
            if INV_N_DRAM_ADDR is None:
                if gpr_invn_addr is not None:
                    raise ValueError("layer_norm_core_dram: gpr_invn_addr requires INV_N_DRAM_ADDR")
                INV_N_DRAM_ADDR = self.get_params_dram_addr()
                self.allocate_params_dram(N * 2)
                self.dma_write(self.h2c_device, INV_N_DRAM_ADDR,
                               torch.full((N,), 1.0 / N, dtype=formats.b.dtype), N * 2)
            # gpr_n_scale_reg / gpr_rms_scale_reg are accepted for backward compat but ignored (1/N via
            # INV_N_DRAM_ADDR vector; sqrt(N) via gpr_sqrt_n_reg).
            result = self.layer_norm_core_dram_dynamic(
                M=M, N=N, A_DRAM_ADDR=A_DRAM_ADDR, OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
                gpr_M_reg=gpr_M_reg, gpr_N_reg=gpr_N_reg, gpr_sqrt_n_reg=gpr_sqrt_n_reg,
                GAMMA_DRAM_ADDR=GAMMA_DRAM_ADDR, BETA_DRAM_ADDR=BETA_DRAM_ADDR, ZEROS_DRAM_ADDR=ZEROS_DRAM_ADDR,
                INV_N_DRAM_ADDR=INV_N_DRAM_ADDR, MASK_DRAM_ADDR=MASK_DRAM_ADDR,
                gpr_a_addr=gpr_a_addr, gpr_out_addr=gpr_out_addr,
                gpr_gamma_addr=gpr_gamma_addr, gpr_beta_addr=gpr_beta_addr, gpr_invn_addr=gpr_invn_addr,
                gpr_mask_addr=gpr_mask_addr,
                formats=formats,
            )
            for _ in seeded_regs:
                self.release_isa_reg()
            return result
        return self.layer_norm_core_dram_legacy(
            M=M, N=N,
            A_DRAM_ADDR=A_DRAM_ADDR, OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
            GAMMA_DRAM_ADDR=GAMMA_DRAM_ADDR, BETA_DRAM_ADDR=BETA_DRAM_ADDR,
            ZEROS_DRAM_ADDR=ZEROS_DRAM_ADDR,
            formats=formats,
        )


    def rope_hf_core_decode(self, N: int, input_dram_addr: int, output_dram_addr: int,
                     cos_dram_addr: int = 0, sin_dram_addr: int = 0,
                     rope_size_reg: int = None, gr_weight_dram: int = 0,
                     output_addr_inc_reg: int = None, tmp_reg: int = None,
                     *, formats: Optional[TensorFormats] = None) -> int:
        """HuggingFace-style RoPE on N elements. Caller must bracket with start/stop_capture.

        Compute flow (single token, head_dim=N, half=N//2):
          1. Load x[N]          → sram_x
          2. Load cos[N], sin[N] → sram_cos, sram_sin
             Table layout per position: [cos(half) | cos(half) | -sin(half) | sin(half)]
             so sram_cos holds the full duplicated cos and sram_sin holds the signed sin.
          3. a[N]    = x[N]      * cos[N]           (eltwise_mul, full N)
          4. bc_lo[half] = x[half+:] * sin[:half]   (eltwise_mul, rotate_half lo: x_hi * (-sin_lo))
          5. bc_hi[half] = x[:half]  * sin[half:]   (eltwise_mul, rotate_half hi: x_lo * sin_hi)
          6. d[N]    = a[N] + bc[N]                 (eltwise_add, full N)
          7. Write d[N] → output_dram_addr

        Three mutually exclusive dynamic-address modes for cos/sin:
        - Static (default): load from cos_dram_addr / sin_dram_addr as-is.
        - rope_size_reg: ISA register holding a per-position byte offset added to cos/sin_dram_addr
          at runtime. tmp_reg required.
        - gr_weight_dram: ISA register holding the absolute cos base address at runtime; sin derived
          as cos_base + N*2 bytes. Allocates an internal scratch register.

        output_addr_inc_reg: ISA register holding a per-position byte offset applied to output_dram_addr.
        Returns: approximate FLOPs (4*N).
        """
        formats = self._resolve_tensor_formats(formats)
        assert N % UE_VECTOR_SIZE == 0 and N >= 64, f"N must be a multiple of {UE_VECTOR_SIZE} and >= 64"
        assert N % 2 == 0, "N must be even for RoPE half layout"
        assert N >= 2 * UE_VECTOR_SIZE, "N must be >= 2 * UE_VECTOR_SIZE so half-vector SRAM offsets are row-aligned"
        half = N // 2
        bytes_per_elem = 2
        # x, a and d each take a quarter of URAM_A's rows in use (0x20000 apart
        # for a full bank), so the layout also fits a half_uram_size bank.
        assert N * bytes_per_elem <= URAM_BANK_BYTES // 4, f"N={N} does not fit a quarter URAM bank"
        sram_x   = 0x00000
        sram_a   = URAM_BANK_BYTES // 4
        sram_d   = URAM_BANK_BYTES // 2
        sram_cos = URAM_B_BASE
        sram_sin = URAM_B_BASE + N * bytes_per_elem
        sram_bc  = URAM_B_BASE + N * bytes_per_elem * 2
        self.accelerator_memory_to_sram(accelerator_dram_address=input_dram_addr, sram_address=sram_x, element_size=N)
        if rope_size_reg is not None:
            self.generate_instruction_add_imm(rope_size_reg, ue_35bit_addr_shifter(cos_dram_addr), tmp_reg)
            self.accelerator_memory_to_sram(accelerator_dram_address=cos_dram_addr, sram_address=sram_cos, element_size=N, general_reg_src=tmp_reg)
            self.generate_instruction_add_imm(rope_size_reg, ue_35bit_addr_shifter(sin_dram_addr), tmp_reg)
            self.accelerator_memory_to_sram(accelerator_dram_address=sin_dram_addr, sram_address=sram_sin, element_size=N, general_reg_src=tmp_reg)
        elif gr_weight_dram != 0:
            tmp_gr = self.alloc_isa_reg()
            self.generate_instruction_add_imm(gr_weight_dram, ue_35bit_addr_shifter(N * bytes_per_elem), tmp_gr)
            self.accelerator_memory_to_sram(accelerator_dram_address=cos_dram_addr, sram_address=sram_cos, element_size=N, general_reg_src=gr_weight_dram)
            self.accelerator_memory_to_sram(accelerator_dram_address=cos_dram_addr + N * bytes_per_elem, sram_address=sram_sin, element_size=N, general_reg_src=tmp_gr)
        else:
            self.accelerator_memory_to_sram(accelerator_dram_address=cos_dram_addr, sram_address=sram_cos, element_size=N)
            self.accelerator_memory_to_sram(accelerator_dram_address=sin_dram_addr, sram_address=sram_sin, element_size=N)
        self.eltwise_mul_core(vector_A_sram_start_addr=sram_x, vector_B_sram_start_addr=sram_cos, vector_C_sram_wb_addr=sram_a, element_size=N, formats=formats)
        self.eltwise_mul_core(vector_A_sram_start_addr=sram_x + half * bytes_per_elem, vector_B_sram_start_addr=sram_sin, vector_C_sram_wb_addr=sram_bc, element_size=half, formats=formats)
        self.eltwise_mul_core(vector_A_sram_start_addr=sram_x, vector_B_sram_start_addr=sram_sin + half * bytes_per_elem, vector_C_sram_wb_addr=sram_bc + half * bytes_per_elem, element_size=half, formats=formats)
        self.eltwise_add_core(vector_A_sram_start_addr=sram_a, vector_B_sram_start_addr=sram_bc, vector_C_sram_wb_addr=sram_d, element_size=N, formats=formats.with_formats(a=formats.output, b=formats.output))
        if output_addr_inc_reg is not None:
            self.generate_instruction_add_imm(output_addr_inc_reg, ue_35bit_addr_shifter(output_dram_addr), tmp_reg)
            self.sram_to_accelerator_memory(sram_address=sram_d, accelerator_dram_address=output_dram_addr, element_size=N, general_reg_src=tmp_reg)
        else:
            self.sram_to_accelerator_memory(sram_address=sram_d, accelerator_dram_address=output_dram_addr, element_size=N)
        if gr_weight_dram != 0:
            self.release_isa_reg()
        return 4 * N

    def rope_hf_core_decode_d64(self, N: int, input_dram_addr: int, output_dram_addr: int,
                                packed_table_addr: int, pos_reg: int, tmp_reg: int,
                                output_pos_strided: bool = False,
                                *, formats: Optional[TensorFormats] = None) -> int:
        """Single-token decode HF RoPE for head_dim ``N < 2 * UE_VECTOR_SIZE`` (the decode analog of
        :meth:`rope_hf_core_dram_d64_pbi`). :meth:`rope_hf_core_decode` asserts ``N >= 2 * UE_VECTOR_SIZE``;
        this handles head_dim=128 on a 128-lane engine. Caller must bracket with
        start_capture()/stop_capture().

        The token at runtime position ``pos_reg`` (= gpr_seq_len) is roped against the contiguous
        per-token packed table ``[cos(N) || sin(N)]`` (sin first half pre-negated on the host); the
        token's row lives at ``packed_table_addr + pos * 2*N*bpe``.

        Alignment discipline: each N/2-element half is smaller than one URAM
        row, and SRAM cannot be addressed mid-row. Each slice is loaded into the
        start of its own UE_ROW_BYTES slot via register-addressed DMAs. The half
        size must satisfy the active AXI beat alignment. No PBI pointers are used.

        input_dram_addr    : single freshly-projected row (static — no position offset).
        output_pos_strided : True  -> write to ``output_dram_addr + pos*N*bpe`` (KV-cache slot, K).
                             False -> write to ``output_dram_addr`` (fixed slot, e.g. Q_PERM).
        """
        formats = self._resolve_tensor_formats(formats)
        assert 0 < N < 2 * UE_VECTOR_SIZE and N % 2 == 0, (
            f"rope_hf_core_decode_d64 requires even N < {2 * UE_VECTOR_SIZE}")
        bpe = 2
        half = N // 2
        half_bytes = half * bpe
        row_bytes = N * bpe
        rope_row_bytes = 2 * row_bytes          # [cos(N) | sin(N)] per token
        shift = ue_35bit_addr_shifter

        SLOT = UE_ROW_BYTES
        uram_x_lo      = 0x00000                # URAM_A (x + cos-products + results)
        uram_x_hi      = SLOT
        uram_a_lo      = 2 * SLOT
        uram_a_hi      = 3 * SLOT
        uram_result_lo = 4 * SLOT
        uram_result_hi = 5 * SLOT
        uram_cos_lo    = URAM_B_BASE                # URAM_B (cos/sin slices + sin-products)
        uram_cos_hi    = uram_cos_lo + SLOT
        uram_sin_lo    = uram_cos_hi + SLOT
        uram_sin_hi    = uram_sin_lo + SLOT
        uram_b_lo      = uram_sin_hi + SLOT
        uram_b_hi      = uram_b_lo   + SLOT

        cos_base = packed_table_addr
        sin_base = packed_table_addr + row_bytes

        def _read_pos(base, sram_addr):
            # tmp_reg = shift(base) + pos_reg * shift(rope_row_bytes) == shift(base + pos*rope_row_bytes)
            self.generate_instruction_reg_mul_imm(tmp_reg, pos_reg, shift(rope_row_bytes))
            self.generate_instruction_add_imm(tmp_reg, shift(base), tmp_reg)
            self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=sram_addr,
                                            element_size=half, general_reg_src=tmp_reg)

        # Input halves: static reads (single row); URAM targets are row-aligned.
        self.accelerator_memory_to_sram(input_dram_addr, uram_x_lo, half)
        self.accelerator_memory_to_sram(input_dram_addr + half_bytes, uram_x_hi, half)
        # Table halves: position-addressed reads from this token's packed [cos||sin] row.
        _read_pos(cos_base,              uram_cos_lo)   # cos[0:half]
        _read_pos(cos_base + half_bytes, uram_cos_hi)   # cos[half:N]
        _read_pos(sin_base,              uram_sin_lo)   # sin[0:half] (pre-negated)
        _read_pos(sin_base + half_bytes, uram_sin_hi)   # sin[half:N]

        # result = x*cos + rotate_half(x)*sin  (sin_lo pre-negated, so b_lo = x_hi*(-sin))
        self.eltwise_mul_core(uram_x_lo, uram_cos_lo, uram_a_lo, half, formats=formats)
        self.eltwise_mul_core(uram_x_hi, uram_cos_hi, uram_a_hi, half, formats=formats)
        self.eltwise_mul_core(uram_x_hi, uram_sin_lo, uram_b_lo, half, formats=formats)
        self.eltwise_mul_core(uram_x_lo, uram_sin_hi, uram_b_hi, half, formats=formats)
        self.eltwise_add_core(uram_a_lo, uram_b_lo, uram_result_lo, half, formats=formats.with_formats(a=formats.output, b=formats.output))
        self.eltwise_add_core(uram_a_hi, uram_b_hi, uram_result_hi, half, formats=formats.with_formats(a=formats.output, b=formats.output))

        if output_pos_strided:
            def _write_pos(base, sram_addr):
                self.generate_instruction_reg_mul_imm(tmp_reg, pos_reg, shift(row_bytes))
                self.generate_instruction_add_imm(tmp_reg, shift(base), tmp_reg)
                self.sram_to_accelerator_memory(sram_address=sram_addr, accelerator_dram_address=0,
                                                element_size=half, general_reg_src=tmp_reg)
            _write_pos(output_dram_addr,              uram_result_lo)
            _write_pos(output_dram_addr + half_bytes, uram_result_hi)
        else:
            self.sram_to_accelerator_memory(sram_address=uram_result_lo,
                                            accelerator_dram_address=output_dram_addr, element_size=half)
            self.sram_to_accelerator_memory(sram_address=uram_result_hi,
                                            accelerator_dram_address=output_dram_addr + half_bytes, element_size=half)
        return 4 * N

    def rope_hf_core_dram(self, M: int, N: int, input_dram_addr: int, output_dram_addr: int, cos_dram_addr: int, sin_dram_addr: int, gpr_M_reg: Optional[int] = None, rope_size_reg: int = None, output_addr_inc_reg: int = None, tmp_reg: int = None,
                          gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None, gpr_cos_addr: Optional[int] = None,
                          gpr_N_reg: Optional[int] = None,
                          *, formats: Optional[TensorFormats] = None) -> int:
        """HF RoPE DRAM entrypoint; dispatches based on ``N``, ``gpr_M_reg`` and ``gpr_N_reg``:

        - Any runtime dimension/address GPR: :meth:`rope_hf_core_dram_dynamic`. Missing M/N registers
          are allocated and seeded from compile-time values. The dynamic core includes the native
          padded-split branch needed when ``N < 2 * UE_VECTOR_SIZE``.
        - No runtime GPRs (default): :meth:`rope_hf_core_dram_legacy` — Python-unrolled rows.
        """
        formats = self._resolve_tensor_formats(formats)
        if any(r is not None for r in (gpr_M_reg, gpr_N_reg, gpr_input_addr, gpr_out_addr, gpr_cos_addr)):
            seeded_regs = []
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_M_reg)
                self.generate_instruction_add_set(gpr_M_reg, M)
            if gpr_N_reg is None:
                gpr_N_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_N_reg)
                self.generate_instruction_add_set(gpr_N_reg, N)
            result = self.rope_hf_core_dram_dynamic(
                M, N, input_dram_addr, output_dram_addr, cos_dram_addr, sin_dram_addr,
                gpr_M_reg=gpr_M_reg, gpr_N_reg=gpr_N_reg,
                gpr_input_addr=gpr_input_addr, gpr_out_addr=gpr_out_addr, gpr_cos_addr=gpr_cos_addr, formats=formats)
            for _ in seeded_regs:
                self.release_isa_reg()
            return result
        return self.rope_hf_core_dram_legacy(M, N, input_dram_addr, output_dram_addr, cos_dram_addr, sin_dram_addr, formats=formats)

    def rope_hf_core_dram_legacy(self, M: int, N: int, input_dram_addr: int, output_dram_addr: int, cos_dram_addr: int, sin_dram_addr: int,
                                 *, formats: Optional[TensorFormats] = None) -> int:
        """Statically compiled, chunk-batched HuggingFace RoPE.

        Uses the same batch geometry and SRAM reuse as the dynamic core, but all chunk sizes,
        addresses and row offsets are capture-time constants. This keeps legacy as an independent
        static baseline while making DMA granularity comparable to dynamic.
        """
        formats = self._resolve_tensor_formats(formats)
        assert M >= 1, "M must be at least 1"
        assert N % (2 * UE_VECTOR_SIZE) == 0 and N >= 2 * UE_VECTOR_SIZE, (
            f"N must be a multiple of {UE_VECTOR_SIZE} and >= 128")
        assert N % 2 == 0, "N must be even for RoPE half layout"
        assert sin_dram_addr == cos_dram_addr + N * 2, (
            "RoPE expects contiguous [cos, sin] rows")

        half = N // 2
        row_bytes = N * 2
        rope_row_bytes = 2 * row_bytes
        n_rows = N // UE_VECTOR_SIZE
        chunk_rows = min(M, URAM_NEAR_FULL_ADDR // (3 * n_rows))
        assert chunk_rows >= 1, f"rope_hf_core_dram_legacy: N={N} does not fit URAM"

        # Match dynamic's bank layout: URAM_A=[x/out batch | a batch],
        # URAM_B=[cos+sin batch | b batch].
        sram_x_base = 0x00000
        sram_a_base = sram_x_base + chunk_rows * row_bytes
        sram_rope_base = URAM_B_BASE
        sram_b_base = sram_rope_base + chunk_rows * rope_row_bytes

        for row_start, rows_take in self.chunk_ranges(M, chunk_rows):
            self.accelerator_memory_to_sram(
                accelerator_dram_address=input_dram_addr + row_start * row_bytes,
                sram_address=sram_x_base,
                element_size=rows_take * N)
            self.accelerator_memory_to_sram(
                accelerator_dram_address=cos_dram_addr + row_start * rope_row_bytes,
                sram_address=sram_rope_base,
                element_size=rows_take * 2 * N)

            for j in range(rows_take):
                x = sram_x_base + j * row_bytes
                a = sram_a_base + j * row_bytes
                cos = sram_rope_base + j * rope_row_bytes
                sin = cos + row_bytes
                b = sram_b_base + j * row_bytes

                self.eltwise_mul_core(x, cos, a, N, formats=formats)
                self.eltwise_mul_core(x + half * 2, sin, b, half, formats=formats)
                self.eltwise_mul_core(x, sin + half * 2, b + half * 2, half, formats=formats)
                self.eltwise_add_core(a, b, x, N, formats=formats.with_formats(a=formats.output, b=formats.output))

            self.sram_to_accelerator_memory(
                sram_address=sram_x_base,
                accelerator_dram_address=output_dram_addr + row_start * row_bytes,
                element_size=rows_take * N)

        return 4 * M * N

    def _rope_hf_core_dram_dynamic_small_n(self, M: int, N: int, input_dram_addr: int, output_dram_addr: int, cos_dram_addr: int, sin_dram_addr: int, gpr_M_reg: int = None,
                              gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None, gpr_cos_addr: Optional[int] = None,
                              *, formats: Optional[TensorFormats] = None) -> int:
        """PBI-backed HF RoPE over M rows. Caller must have start_capture() before and stop_capture() after.

        **Batch dimension / M (dynamic, required):**
        ``gpr_M_reg`` is a **required** GPR index 1..15 holding the runtime row count. Caller must
        prime that register beforehand (typically with ``ADD_SET``). The hardware loop runs for
        whatever value that register holds at execute time; ``M`` is FLOPs-accounting / template
        only — the captured program has no static reference to ``M``.

        **DRAM base addresses (optional dynamic):** ``gpr_input_addr`` / ``gpr_out_addr`` /
        ``gpr_cos_addr`` are optional GPR indices (1..63) holding the input / output / cos-table
        base as a **word** address (``byte >> 3``); ``sin`` stays contiguous after ``cos`` (the
        ``sin == cos + row`` invariant holds at runtime too). When given, that base is sourced from
        the GPR so one captured program serves any placement. In the N<2*lanes branch the bases seed the
        internal per-row cursor registers (copied so the caller's GPR is preserved across the loop);
        in the N>=2*lanes branch they override the PBI pointer bases. ``None`` → literal. See
        :meth:`eltwise_core_dram_pbi`.

        When N < 2*UE_VECTOR_SIZE, each half is placed in a padded vector-width SRAM
        slot. Eight PBI pointers are used (2×x, 4×rope, 2×output), each transferring half_bytes
        per iteration with row-stride advances.
        """
        formats = self._resolve_tensor_formats(formats)
        assert M >= 1, "M must be at least 1"
        assert N % 2 == 0, "N must be even for RoPE half layout"
        self._validate_addr_gprs("rope_hf_core_dram_pbi", gpr_M_reg, {
            "gpr_input_addr": gpr_input_addr, "gpr_out_addr": gpr_out_addr, "gpr_cos_addr": gpr_cos_addr,
        })
        # The padded-split branch (N<2*lanes) places each half in its own SRAM row, so on
        # the SRAM side it only needs even N. Its per-half DMAs, however, start at multiples of
        # half_bytes (= N bytes) in DRAM. This helper stages beat-sized halves
        # (32 B at 256-bit, 64 B at 512-bit; asserted below). The large-N branch
        # needs vector-aligned halves (N a multiple of 2*lanes),
        # which are also beat-aligned.
        if N < 2 * UE_VECTOR_SIZE:
            assert 0 < N < 2 * UE_VECTOR_SIZE, "padded-split RoPE expects 0 < N < 2 * UE_VECTOR_SIZE"
        else:
            assert N % (2 * UE_VECTOR_SIZE) == 0, f"RoPE expects N a multiple of {UE_VECTOR_SIZE}"
        if gpr_M_reg is None or not (1 <= gpr_M_reg <= 15):
            raise ValueError(f"rope_hf_core_dram_pbi: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}")

        half = N // 2
        bytes_per_elem = 2
        half_bytes = half * bytes_per_elem
        row_bytes = N * bytes_per_elem
        rope_row_bytes = 2 * row_bytes
        SRAM_SLOT = UE_ROW_BYTES
        needs_padding = half_bytes < SRAM_SLOT  # True when N < 2 * UE_VECTOR_SIZE (e.g. N=64, half=32)

        assert sin_dram_addr == cos_dram_addr + row_bytes, "PBI RoPE expects contiguous [cos, sin] rows"

        if needs_padding:
            ue_assert_axi_beat_aligned_bytes(
                half_bytes,
                f"rope_hf_core_dram_pbi (padded-split): half_bytes (N={N})",
                hint="slice DMAs must start on an AXI-beat boundary; "
                     "host-pad each rotate-half up to a beat multiple")
            # Padded split layout: each half occupies a full SRAM row.
            # No PBI pointers — ISA registers (x_reg, cos_reg, out_reg) track the current-row
            # DRAM addresses and are incremented by the relevant stride at the end of each
            # loop body via ADD_IMM.  Per-halfrow loads/stores use
            # runtime-addressed DMA operations lowered through PBI_MODE_REG.
            sram_x_lo      = 0x00000
            sram_x_hi      = sram_x_lo + SRAM_SLOT
            sram_a_lo      = sram_x_hi + SRAM_SLOT
            sram_a_hi      = sram_a_lo + SRAM_SLOT
            sram_result_lo = sram_a_hi + SRAM_SLOT
            sram_result_hi = sram_result_lo + SRAM_SLOT
            sram_cos_lo    = URAM_B_BASE
            sram_cos_hi    = sram_cos_lo + SRAM_SLOT
            sram_sin_lo    = sram_cos_hi + SRAM_SLOT
            sram_sin_hi    = sram_sin_lo + SRAM_SLOT
            sram_bc_lo     = sram_sin_hi + SRAM_SLOT
            sram_bc_hi     = sram_bc_lo + SRAM_SLOT

            x_reg   = self.alloc_isa_reg()
            cos_reg = self.alloc_isa_reg()
            out_reg = self.alloc_isa_reg()
            tmp_r   = self.alloc_isa_reg()

            # Prime per-row cursor registers with the starting DRAM addresses (word/shifted format).
            # When a base GPR is supplied, COPY it into the cursor (cursor += imm 0) so the caller's
            # GPR is left intact for the next replay while the cursor is free to advance each row.
            if gpr_input_addr is not None:
                self.generate_instruction_add_imm(gpr_input_addr, 0, x_reg)
            else:
                self.generate_instruction_add_set(x_reg,   ue_35bit_addr_shifter(input_dram_addr))
            if gpr_cos_addr is not None:
                self.generate_instruction_add_imm(gpr_cos_addr, 0, cos_reg)
            else:
                self.generate_instruction_add_set(cos_reg,  ue_35bit_addr_shifter(cos_dram_addr))
            if gpr_out_addr is not None:
                self.generate_instruction_add_imm(gpr_out_addr, 0, out_reg)
            else:
                self.generate_instruction_add_set(out_reg,  ue_35bit_addr_shifter(output_dram_addr))

            program_dram_start_addr = self.get_program_dram_addr()
            cur_inst_count = self.capture_count
            jump_target_word_addr = ue_35bit_addr_shifter(
                program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES
            )
            self.generate_instruction_jump_abs(jump_target_word_addr)
            self.loop_start(loop_cnt=M, gpr_loop_cnt=gpr_M_reg)

            # x_lo from [x_reg], x_hi from [x_reg + half_bytes]
            self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=sram_x_lo, element_size=half, general_reg_src=x_reg)
            self.generate_instruction_add_imm(x_reg, ue_35bit_addr_shifter(half_bytes), tmp_r)
            self.accelerator_memory_to_sram(accelerator_dram_address=half_bytes, sram_address=sram_x_hi, element_size=half, general_reg_src=tmp_r)

            # cos_lo/cos_hi from [cos_reg+0/half_bytes], sin_lo/sin_hi from [cos_reg+N*bytes_per_elem / +N*bytes_per_elem+half_bytes]
            self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=sram_cos_lo, element_size=half, general_reg_src=cos_reg)
            self.generate_instruction_add_imm(cos_reg, ue_35bit_addr_shifter(half_bytes),             tmp_r)
            self.accelerator_memory_to_sram(accelerator_dram_address=half_bytes, sram_address=sram_cos_hi, element_size=half, general_reg_src=tmp_r)
            self.generate_instruction_add_imm(cos_reg, ue_35bit_addr_shifter(N * bytes_per_elem),                tmp_r)
            self.accelerator_memory_to_sram(accelerator_dram_address=N * bytes_per_elem, sram_address=sram_sin_lo, element_size=half, general_reg_src=tmp_r)
            self.generate_instruction_add_imm(cos_reg, ue_35bit_addr_shifter(N * bytes_per_elem + half_bytes),   tmp_r)
            self.accelerator_memory_to_sram(accelerator_dram_address=N * bytes_per_elem + half_bytes, sram_address=sram_sin_hi, element_size=half, general_reg_src=tmp_r)

            self.eltwise_mul_core(sram_x_lo, sram_cos_lo, sram_a_lo,  half, formats=formats)
            self.eltwise_mul_core(sram_x_hi, sram_cos_hi, sram_a_hi,  half, formats=formats)
            self.eltwise_mul_core(sram_x_hi, sram_sin_lo, sram_bc_lo, half, formats=formats)
            self.eltwise_mul_core(sram_x_lo, sram_sin_hi, sram_bc_hi, half, formats=formats)
            self.eltwise_add_core(sram_a_lo, sram_bc_lo, sram_result_lo, half, formats=formats.with_formats(a=formats.output, b=formats.output))
            self.eltwise_add_core(sram_a_hi, sram_bc_hi, sram_result_hi, half, formats=formats.with_formats(a=formats.output, b=formats.output))

            # result_lo to [out_reg], result_hi to [out_reg + half_bytes]
            self.sram_to_accelerator_memory(sram_address=sram_result_lo, accelerator_dram_address=0, element_size=half, general_reg_src=out_reg)
            self.generate_instruction_add_imm(out_reg, ue_35bit_addr_shifter(half_bytes), tmp_r)
            self.sram_to_accelerator_memory(sram_address=sram_result_hi, accelerator_dram_address=half_bytes, element_size=half, general_reg_src=tmp_r)

            # Advance address registers for next row
            self.generate_instruction_add_imm(x_reg,   ue_35bit_addr_shifter(row_bytes),      x_reg)
            self.generate_instruction_add_imm(cos_reg,  ue_35bit_addr_shifter(rope_row_bytes), cos_reg)
            self.generate_instruction_add_imm(out_reg,  ue_35bit_addr_shifter(row_bytes),      out_reg)

            self.loop_end()

            self.release_isa_reg()  # tmp_r
            self.release_isa_reg()  # out_reg
            self.release_isa_reg()  # cos_reg
            self.release_isa_reg()  # x_reg
        else:
            # N >= 2 * UE_VECTOR_SIZE: each half contains whole SRAM rows.
            # x, a and d each take a quarter of URAM_A's rows in use.
            assert N * bytes_per_elem <= URAM_BANK_BYTES // 4, f"N={N} does not fit a quarter URAM bank"
            sram_x = 0x00000
            sram_a = URAM_BANK_BYTES // 4
            sram_d = URAM_BANK_BYTES // 2
            sram_cos = URAM_B_BASE
            sram_sin = URAM_B_BASE + N * bytes_per_elem
            sram_bc = URAM_B_BASE + N * bytes_per_elem * 2

            assert sin_dram_addr == cos_dram_addr + row_bytes, "PBI RoPE expects contiguous [cos, sin] rows"
            x_uram_type, x_uram_addr = self.sram_address_to_uram_address(sram_x)
            rope_uram_type, rope_uram_addr = self.sram_address_to_uram_address(sram_cos)
            d_uram_type, d_uram_addr = self.sram_address_to_uram_address(sram_d)

            x_ptr = self.alloc_inst_ptr()
            rope_ptr = self.alloc_inst_ptr()
            out_ptr = self.alloc_inst_ptr()

            self.generate_instruction_pbi_init(
                dram_shared_addr=input_dram_addr,
                dma_length=row_bytes,
                output_size=0,
                uram_length=0,
                uram_a_start_addr=0,
                uram_b_start_addr=0,
                uram_wb_addr=0,
                uram_dst_addr=x_uram_addr,
                fmax_context_addr=0,
                inst_pointer_idx=x_ptr,
            )
            self.generate_instruction_pbi_init(
                dram_shared_addr=cos_dram_addr,
                dma_length=rope_row_bytes,
                output_size=0,
                uram_length=0,
                uram_a_start_addr=0,
                uram_b_start_addr=0,
                uram_wb_addr=0,
                uram_dst_addr=rope_uram_addr,
                fmax_context_addr=0,
                inst_pointer_idx=rope_ptr,
            )
            self.generate_instruction_pbi_init(
                dram_shared_addr=output_dram_addr,
                dma_length=row_bytes,
                output_size=0,
                uram_length=0,
                uram_a_start_addr=d_uram_addr,
                uram_b_start_addr=d_uram_addr,
                uram_wb_addr=0,
                uram_dst_addr=0,
                fmax_context_addr=0,
                inst_pointer_idx=out_ptr,
            )

            # Optional: source pointer bases from GPRs (word addr) once before the loop. The rope
            # pointer (cos base) reads [cos, sin] contiguously, so only the cos base is overridden.
            if gpr_input_addr is not None:
                self._pbi_override_dram_base_from_gpr(x_ptr, gpr_input_addr)
            if gpr_cos_addr is not None:
                self._pbi_override_dram_base_from_gpr(rope_ptr, gpr_cos_addr)
            if gpr_out_addr is not None:
                self._pbi_override_dram_base_from_gpr(out_ptr, gpr_out_addr)

            # Absolute jump keeps the ISA loop anchored at the current I-cache window.
            program_dram_start_addr = self.get_program_dram_addr()
            cur_inst_count = self.capture_count
            jump_target_word_addr = ue_35bit_addr_shifter(
                program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES
            )
            self.generate_instruction_jump_abs(jump_target_word_addr)
            self.loop_start(loop_cnt=M, gpr_loop_cnt=gpr_M_reg)
            self.accelerator_memory_to_sram(
                accelerator_dram_address=row_bytes,
                sram_address=sram_x,
                element_size=0,
                inst_pointer_idx=x_ptr,
            )
            self.accelerator_memory_to_sram(
                accelerator_dram_address=rope_row_bytes,
                sram_address=sram_cos,
                element_size=0,
                inst_pointer_idx=rope_ptr,
            )
            self.eltwise_mul_core(vector_A_sram_start_addr=sram_x, vector_B_sram_start_addr=sram_cos,              vector_C_sram_wb_addr=sram_a,                   element_size=N, formats=formats)
            self.eltwise_mul_core(vector_A_sram_start_addr=sram_x + half * bytes_per_elem, vector_B_sram_start_addr=sram_sin,              vector_C_sram_wb_addr=sram_bc,                  element_size=half, formats=formats)
            self.eltwise_mul_core(vector_A_sram_start_addr=sram_x, vector_B_sram_start_addr=sram_sin + half*bytes_per_elem,   vector_C_sram_wb_addr=sram_bc + half*bytes_per_elem,       element_size=half, formats=formats)
            self.eltwise_add_core(vector_A_sram_start_addr=sram_a, vector_B_sram_start_addr=sram_bc,               vector_C_sram_wb_addr=sram_d,                   element_size=N, formats=formats.with_formats(a=formats.output, b=formats.output))
            self.sram_to_accelerator_memory(
                sram_address=0,
                accelerator_dram_address=row_bytes,
                element_size=0,
                inst_pointer_idx=out_ptr,
            )
            self.loop_end()

            self.release_inst_ptr(out_ptr)
            self.release_inst_ptr(rope_ptr)
            self.release_inst_ptr(x_ptr)
        return 4 * M * N

    def rope_hf_core_dram_dynamic(self, M: int, N: int, input_dram_addr: int, output_dram_addr: int,
                                         cos_dram_addr: int, sin_dram_addr: int,
                                         gpr_M_reg: int = None, gpr_N_reg: int = None,
                                         gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                                         gpr_cos_addr: Optional[int] = None,
                                         *, formats: Optional[TensorFormats] = None) -> int:
        """Fast batched, 4-PBI-pointer HF RoPE with runtime M and N (head_dim>=128).

        Follows the shape of the HW-confirmed :meth:`rms_norm_core_dram_dynamic` and
        :meth:`matmat_mul_core_dynamic`: each eltwise op spans the whole head_dim (or half) in one
        hardware op rather than one vector row at a time, which requires a PBI pointer (only PBI field
        overrides can set ``URAM_ROW_SIZE`` / ``DMA_LENGTH`` at execute time — the register-addressed
        path can move only the DRAM address, not the length).

        **Four PBI pointers** (matmat-style: A-load, B-load, compute, writeback):

          * ``ptr_x``      — input x DMA (batched: ``rows_take`` rows in one transfer -> URAM_A row 0)
          * ``ptr_rope``   — cos+sin table DMA (batched -> URAM_B row 0); table row is the contiguous
                             ``[cos(N) | sin(N)]`` layout with sin's lower half pre-negated (HW add-only)
          * ``ptr_wb``     — output DMA (batched, URAM_A row 0 -> DRAM)
          * ``ptr_compute``— shared by the four row-spanning eltwise ops per row. The writeback bank
                             (``uram_section``) and mode are per-instruction descriptor fields, not
                             pointer-row fields, so one pointer serves ops writing to different banks;
                             only the URAM addresses / row_size come from the pointer via ``_set``.

        **Per-row compute** (mirrors :meth:`rope_hf_core_dram_legacy`'s 4 ops; sin pre-negated so the
        rotate-half sign is folded into the table):

            a         = x * cos                 (full row  -> URAM_A a-region)
            b[:half]  = x[half:] * sin[:half]    (half row  -> URAM_B b-region)   # = x2 * (-s)
            b[half:]  = x[:half] * sin[half:]    (half row  -> URAM_B b-region)   # = x1 *   s
            out       = a + b                    (full row  -> URAM_A, in place over x)

        Operand A is always read from URAM_A (``URAM_START_ADDR_Y``), operand B from URAM_B
        (``URAM_START_ADDR_Z``), writeback row from ``URAM_WRITEB_ADDR``, span from ``URAM_ROW_SIZE`` —
        all four overridden per op from the register file (RTL: queue_state_module.sv fields 4/5/6/3).

        **Row batching.** DMAing one row at a time pays a fixed per-DMA setup cost on every row;
        batching ``rows_take`` rows into one transfer amortizes it. ``chunk_rows`` is computed at
        runtime from the URAM budget: URAM_A holds x/out + a = ``2*(N/lanes)`` rows/token, URAM_B holds
        cos+sin + b = ``3*(N/lanes)`` rows/token, so ``chunk_rows = URAM_NEAR_FULL_ADDR // (3*N/lanes)``
        (URAM_B binds). The outer while-loop runs ``ceil(M / chunk_rows)`` batches
        (``rows_take = min(remaining, chunk_rows)``), matmat's M-tile idiom.

        ``gpr_M_reg`` (1..15, batch row count) and ``gpr_N_reg`` (1..63, derives N/lanes, N/(2*lanes), strides)
        are required and caller-primed. ``M`` / ``N`` are template / FLOPs-accounting only. Optional
        ``gpr_input_addr`` / ``gpr_out_addr`` / ``gpr_cos_addr`` source the input / output / cos DRAM
        bases from GPRs (word addr = ``byte >> 3``); ``None`` -> literal. ``N`` must be a multiple of
        2*UE_VECTOR_SIZE (each rotate-half consists of complete SRAM rows); non-vector-aligned head_dim is served by host padding
        (see ``_rope_padded_layout`` in user_hw_test.py). Consumes the identical table layout as
        legacy so existing tests pass unchanged.

        **Status: offline-validated only (HW-UNVALIDATED).**
        """
        formats = self._resolve_tensor_formats(formats)
        fn = "rope_hf_core_dram_dynamic"
        if N < 2 * UE_VECTOR_SIZE:
            return self._rope_hf_core_dram_dynamic_small_n(
                M, N, input_dram_addr, output_dram_addr, cos_dram_addr, sin_dram_addr,
                gpr_M_reg=gpr_M_reg, gpr_input_addr=gpr_input_addr,
                gpr_out_addr=gpr_out_addr, gpr_cos_addr=gpr_cos_addr, formats=formats)
        assert M >= 1, f"{fn}: M must be at least 1"
        if gpr_M_reg is None or not (1 <= gpr_M_reg <= 15):
            raise ValueError(f"{fn}: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}")
        if gpr_N_reg is None or not (1 <= gpr_N_reg <= 63):
            raise ValueError(f"{fn}: gpr_N_reg must be a GPR index 1..63, got {gpr_N_reg}")
        if gpr_N_reg == gpr_M_reg:
            raise ValueError(f"{fn}: gpr_N_reg={gpr_N_reg} collides with gpr_M_reg={gpr_M_reg}")
        self._validate_addr_gprs(fn, gpr_M_reg, {
            "gpr_input_addr": gpr_input_addr, "gpr_out_addr": gpr_out_addr, "gpr_cos_addr": gpr_cos_addr,
        })
        for _nm, _rg in (("gpr_input_addr", gpr_input_addr), ("gpr_out_addr", gpr_out_addr), ("gpr_cos_addr", gpr_cos_addr)):
            if _rg is not None and _rg == gpr_N_reg:
                raise ValueError(f"{fn}: {_nm}={_rg} collides with gpr_N_reg={gpr_N_reg}")
        assert N >= 2 * UE_VECTOR_SIZE and N % (2 * UE_VECTOR_SIZE) == 0, (
            f"{fn} handles vector-aligned halves; N must be a multiple of {2 * UE_VECTOR_SIZE}, "
            f"got N={N}. Use the d64 path for head_dim < {2 * UE_VECTOR_SIZE}.")
        assert sin_dram_addr == cos_dram_addr + N * 2, "RoPE expects contiguous [cos, sin] rows"
        assert self.is_capture_on, f"{fn}() requires active capture"
        # One token needs 3*(N/lanes) URAM_B rows (cos+sin + b); a single batch of >=1 row must fit the
        # 12-bit (4095) URAM row-address ceiling. (URAM_A needs only 2*(N/lanes), so URAM_B always binds.)
        assert 3 * (N // UE_VECTOR_SIZE) <= URAM_NEAR_FULL_ADDR, (
            f"{fn}: N={N} too large — 3*(N/lanes)={3*(N//UE_VECTOR_SIZE)} rows exceeds "
            f"URAM_NEAR_FULL_ADDR={URAM_NEAR_FULL_ADDR}; one token must fit URAM_B staging.")

        # Fixed SRAM bank anchors (row 0 of each bank). Region *bases* within a bank are runtime
        # (chunk_rows-scaled) so they live in registers, not here.
        SRAM_A = 0x00000   # URAM_A row 0: x / out region base
        SRAM_B = URAM_B_BASE   # URAM_B row 0: cos+sin region base
        IN_BASE_W  = ue_35bit_addr_shifter(input_dram_addr)
        COS_BASE_W = ue_35bit_addr_shifter(cos_dram_addr)
        OUT_BASE_W = ue_35bit_addr_shifter(output_dram_addr)

        _alloc_list = []
        def _alloc():
            r = self.alloc_isa_reg(); _alloc_list.append(r); return r

        # --- N-derived counts / strides (words = byte >> 3) ---
        n_rows_reg     = _alloc()  # N/lanes   (full-row URAM span & row stride)
        half_rows_reg  = _alloc()  # N/(2*lanes)  (rotate-half URAM span & half offset)
        rope_rows_reg  = _alloc()  # 2*N/lanes   (cos+sin URAM rows/token = 2*n_rows)
        row_words_reg  = _alloc()  # N/4    (x/out per-row DRAM word stride: N*2 bytes >> 3)
        rope_row_words_reg = _alloc()  # N/2 (cos+sin per-row DRAM word stride: 2N*2 bytes >> 3)
        # --- batch bookkeeping ---
        chunk_rows_reg = _alloc()  # rows per DMA batch = URAM_NEAR_FULL_ADDR // (3*n_rows)
        m_counter_reg  = _alloc()  # remaining M rows
        rows_take_reg  = _alloc()  # min(remaining, chunk_rows)
        dma_len_x_reg  = _alloc()  # rows_take*N*2   bytes (x / out batch DMA length)
        dma_len_rope_reg = _alloc()  # rows_take*2N*2 bytes (cos+sin batch DMA length)
        # --- URAM region bases (chunk_rows-scaled; fixed for whole program) ---
        a_base_reg     = _alloc()  # URAM_A a-region base = chunk_rows * n_rows
        b_base_reg     = _alloc()  # URAM_B b-region base = chunk_rows * rope_rows
        # --- running DRAM word cursors (per batch) ---
        x_cur_reg      = _alloc()
        rope_cur_reg   = _alloc()
        out_cur_reg    = _alloc()
        # --- running URAM row cursors (per row, within a batch) ---
        xr_reg         = _alloc()  # x/out row  (URAM_A)
        ar_reg         = _alloc()  # a row      (URAM_A)
        cosr_reg       = _alloc()  # cos row    (URAM_B); sin row = cosr + n_rows
        br_reg         = _alloc()  # b row      (URAM_B)
        # --- scratch ---
        s1 = _alloc()
        s2 = _alloc()

        def _set(ptr, field, reg):
            self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)

        def _seed(dst_reg, lit_base_w, gpr_base):
            if gpr_base is not None:
                self.generate_instruction_add_imm(src_reg_idx=gpr_base, immediate_value=0, dst_reg_idx=dst_reg)
            else:
                self.generate_instruction_add_set(dst_reg, lit_base_w)

        # ===== Phase 1: derive N-dependent counts / strides =====
        self.generate_instruction_shr(n_rows_reg, gpr_N_reg, UE_VECTOR_SHIFT)          # N/lanes
        self.generate_instruction_shr(half_rows_reg, gpr_N_reg, UE_ROW_BYTE_SHIFT)       # N/(2*lanes)
        self.generate_instruction_shr(rope_rows_reg, gpr_N_reg, UE_VECTOR_SHIFT - 1)       # 2*N/lanes  (= 2*n_rows)
        self.generate_instruction_shr(row_words_reg, gpr_N_reg, 2)       # N*2 bytes >> 3 = N/4 words
        self.generate_instruction_shr(rope_row_words_reg, gpr_N_reg, 1)  # 2N*2 bytes >> 3 = N/2 words

        # chunk_rows = floor(URAM_NEAR_FULL_ADDR / (3*n_rows)). 3*n_rows = n_rows + rope_rows.
        self.generate_instruction_add_reg(s1, n_rows_reg, rope_rows_reg)   # 3*n_rows
        self.generate_instruction_add_set(chunk_rows_reg, URAM_NEAR_FULL_ADDR)
        self.generate_instruction_div_reg(chunk_rows_reg, chunk_rows_reg, s1)

        # URAM region bases (max-batch scaled, like matmat's M_chunk*K_rows writeback base).
        self.generate_instruction_mul32_reg(a_base_reg, chunk_rows_reg, n_rows_reg)
        self.generate_instruction_mul32_reg(b_base_reg, chunk_rows_reg, rope_rows_reg)

        # ===== Phase 2: PBI pointer inits (outside all loops) =====
        ptr_x       = self.alloc_inst_ptr()
        ptr_rope    = self.alloc_inst_ptr()
        ptr_wb      = self.alloc_inst_ptr()
        ptr_compute = self.alloc_inst_ptr()
        # Loads write to bank row 0 (uram_dst); DMA_LENGTH set per batch. Store reads URAM_A row 0.
        self.generate_instruction_pbi_init(dram_shared_addr=input_dram_addr, uram_dst_addr=0, inst_pointer_idx=ptr_x)
        self.generate_instruction_pbi_init(dram_shared_addr=cos_dram_addr, uram_dst_addr=0, inst_pointer_idx=ptr_rope)
        self.generate_instruction_pbi_init(dram_shared_addr=output_dram_addr, uram_a_start_addr=0,
                                           uram_b_start_addr=0, inst_pointer_idx=ptr_wb)
        self.generate_instruction_pbi_init(inst_pointer_idx=ptr_compute)

        # ===== Phase 3: seed per-batch DRAM word cursors (from GPR base when supplied) =====
        _seed(x_cur_reg,   IN_BASE_W,  gpr_input_addr)
        _seed(rope_cur_reg, COS_BASE_W, gpr_cos_addr)
        _seed(out_cur_reg, OUT_BASE_W, gpr_out_addr)

        # ===== Phase 4: outer batch while-loop (4 live PBI pointers) =====
        # Hand-rolled while(m_counter != 0): trip count is a reg_min-clamped remaining-rows counter
        # (matmat / bf16_transpose M-tile idiom), not a monotonic decrement. Abs-jump anchor keeps the
        # backward rel-JNZ within the i-cache window.
        program_dram_start_addr = self.get_program_dram_addr()
        cur_inst_count = self.capture_count
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES))

        self.generate_instruction_add_imm(src_reg_idx=gpr_M_reg, immediate_value=0, dst_reg_idx=m_counter_reg)
        self.generate_instruction_reg_min(rows_take_reg, m_counter_reg, chunk_rows_reg)
        body_start_inst_cnt = self.capture_count

        # --- batch DMA loads: rows_take rows of x -> URAM_A, rows_take rows of [cos|sin] -> URAM_B ---
        self.generate_instruction_mul32_shl_reg(dma_len_x_reg, rows_take_reg, n_rows_reg, UE_ROW_BYTE_SHIFT)     # rows_take*N*2 bytes
        self.generate_instruction_mul32_shl_reg(dma_len_rope_reg, rows_take_reg, rope_rows_reg, UE_ROW_BYTE_SHIFT)  # rows_take*2N*2 bytes
        _set(ptr_x, PBI_FIELD.DRAM_ADDR, x_cur_reg)
        _set(ptr_x, PBI_FIELD.DMA_LENGTH, dma_len_x_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_A, element_size=0, inst_pointer_idx=ptr_x)
        _set(ptr_rope, PBI_FIELD.DRAM_ADDR, rope_cur_reg)
        _set(ptr_rope, PBI_FIELD.DMA_LENGTH, dma_len_rope_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_B, element_size=0, inst_pointer_idx=ptr_rope)

        # --- inner per-row compute loop (fixed trip count = rows_take for this batch) ---
        self.generate_instruction_add_set(xr_reg, 0)                                  # x/out row 0
        self.generate_instruction_add_imm(src_reg_idx=a_base_reg, immediate_value=0, dst_reg_idx=ar_reg)  # a-region base
        self.generate_instruction_add_set(cosr_reg, 0)                                # cos row 0
        self.generate_instruction_add_imm(src_reg_idx=b_base_reg, immediate_value=0, dst_reg_idx=br_reg)  # b-region base
        self.loop_start(gpr_loop_cnt=rows_take_reg)

        # op1: a = x * cos  (full row -> URAM_A a-region)
        _set(ptr_compute, PBI_FIELD.URAM_ROW_SIZE, n_rows_reg)
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, xr_reg)      # A = x
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, cosr_reg)    # B = cos
        _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, ar_reg)       # -> a
        self.start_queue_eltwise(UE_MODE.ELTWISE_MUL, 0, 0, 0, URAM_SECTION.URAM_A.value, 0, inst_pointer_idx=ptr_compute, formats=formats)

        # op2: b[:half] = x[half:] * sin[:half]  (half row -> URAM_B b-region).  sin row = cos + n_rows.
        _set(ptr_compute, PBI_FIELD.URAM_ROW_SIZE, half_rows_reg)
        self.generate_instruction_add_reg(s1, xr_reg, half_rows_reg)   # x2 row = x + half_rows
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, s1)
        self.generate_instruction_add_reg(s2, cosr_reg, n_rows_reg)    # sin row = cos + n_rows
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, s2)
        _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, br_reg)          # -> b[:half]
        self.start_queue_eltwise(UE_MODE.ELTWISE_MUL, 0, 0, 0, URAM_SECTION.URAM_B.value, 0, inst_pointer_idx=ptr_compute, formats=formats)

        # op3: b[half:] = x[:half] * sin[half:]  (half row -> URAM_B b-region).  row_size still half.
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, xr_reg)         # A = x1 = x
        self.generate_instruction_add_reg(s1, s2, half_rows_reg)       # sin[half:] row = sin + half_rows
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, s1)
        self.generate_instruction_add_reg(s2, br_reg, half_rows_reg)   # b[half:] row = b + half_rows
        _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, s2)
        self.start_queue_eltwise(UE_MODE.ELTWISE_MUL, 0, 0, 0, URAM_SECTION.URAM_B.value, 0, inst_pointer_idx=ptr_compute, formats=formats)

        # op4: out = a + b  (full row -> URAM_A, in place over x).  A = a (URAM_A), B = b (URAM_B).
        _set(ptr_compute, PBI_FIELD.URAM_ROW_SIZE, n_rows_reg)
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, ar_reg)         # A = a
        _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, br_reg)         # B = b
        _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, xr_reg)          # -> out (over x)
        self.start_queue_eltwise(UE_MODE.ELTWISE_ADD, 0, 0, 0, URAM_SECTION.URAM_A.value, 0, inst_pointer_idx=ptr_compute, formats=formats.with_formats(a=formats.output, b=formats.output))

        # advance per-row URAM cursors
        self.generate_instruction_add_reg(xr_reg, xr_reg, n_rows_reg)
        self.generate_instruction_add_reg(ar_reg, ar_reg, n_rows_reg)
        self.generate_instruction_add_reg(cosr_reg, cosr_reg, rope_rows_reg)
        self.generate_instruction_add_reg(br_reg, br_reg, n_rows_reg)
        self.loop_end()

        # --- batch DMA store: rows_take rows URAM_A row 0 -> DRAM (dma_len_x unchanged since load) ---
        _set(ptr_wb, PBI_FIELD.DRAM_ADDR, out_cur_reg)
        _set(ptr_wb, PBI_FIELD.DMA_LENGTH, dma_len_x_reg)
        self.sram_to_accelerator_memory(sram_address=SRAM_A, accelerator_dram_address=0, element_size=0, inst_pointer_idx=ptr_wb)

        # advance per-batch DRAM cursors, recompute next batch's row count
        self.generate_instruction_mul32_reg(s1, rows_take_reg, row_words_reg)          # x/out advance words
        self.generate_instruction_add_reg(x_cur_reg, x_cur_reg, s1)
        self.generate_instruction_add_reg(out_cur_reg, out_cur_reg, s1)
        self.generate_instruction_mul32_reg(s2, rows_take_reg, rope_row_words_reg)      # cos+sin advance words
        self.generate_instruction_add_reg(rope_cur_reg, rope_cur_reg, s2)
        self.generate_instruction_reg_sub(m_counter_reg, m_counter_reg, rows_take_reg)
        self.generate_instruction_reg_min(rows_take_reg, m_counter_reg, chunk_rows_reg)

        outer_loop_size = self.capture_count - body_start_inst_cnt + 2
        self.generate_instruction_jump_rela_jnz(outer_loop_size, m_counter_reg)
        print(f"RoPE phased outer loop body size: {outer_loop_size} (M=GPR[{gpr_M_reg}], N=GPR[{gpr_N_reg}], batched, 4 PBI pointers)")
        assert outer_loop_size <= 256, (
            f"{fn}: outer loop body {outer_loop_size} exceeds i-cache budget 256")

        self.release_inst_ptr(ptr_compute)
        self.release_inst_ptr(ptr_wb)
        self.release_inst_ptr(ptr_rope)
        self.release_inst_ptr(ptr_x)
        for _ in range(len(_alloc_list)):
            self.release_isa_reg()

        return 4 * M * N

    def rope_hf_core_dram_gqa(self, M: int, group_size: int, N: int, input_dram_addr: int, output_dram_addr: int, cos_dram_addr: int, sin_dram_addr: int, gpr_M_reg: Optional[int] = None,
                              gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None, gpr_cos_addr: Optional[int] = None,
                              gpr_N_reg: Optional[int] = None, gpr_group_reg: Optional[int] = None,
                              *, formats: Optional[TensorFormats] = None) -> int:
        """HF GQA RoPE DRAM entrypoint; dispatches based on ``gpr_N_reg`` / ``gpr_M_reg``:

        - Any runtime dimension/address GPR: :meth:`rope_hf_core_dram_gqa_dynamic`. Missing M/N
          registers are allocated and seeded from compile-time values; ``gpr_group_reg`` optionally
          makes group size runtime as well.
        - No runtime GPRs (default): :meth:`rope_hf_core_dram_gqa_legacy` — Python-unrolled rows.

        ``gpr_input_addr`` / ``gpr_out_addr`` / ``gpr_cos_addr`` (dynamic path only) optionally source
        the Q/output/cos-table bases from GPRs (word addr).
        """
        formats = self._resolve_tensor_formats(formats)
        if any(r is not None for r in (gpr_M_reg, gpr_N_reg, gpr_group_reg,
                                       gpr_input_addr, gpr_out_addr, gpr_cos_addr)):
            seeded_regs = []
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_M_reg)
                self.generate_instruction_add_set(gpr_M_reg, M)
            if gpr_N_reg is None:
                gpr_N_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_N_reg)
                self.generate_instruction_add_set(gpr_N_reg, N)
            result = self.rope_hf_core_dram_gqa_dynamic(
                M, group_size, N, input_dram_addr, output_dram_addr, cos_dram_addr, sin_dram_addr,
                gpr_M_reg=gpr_M_reg, gpr_N_reg=gpr_N_reg, gpr_group_reg=gpr_group_reg,
                gpr_input_addr=gpr_input_addr, gpr_out_addr=gpr_out_addr, gpr_cos_addr=gpr_cos_addr, formats=formats)
            for _ in seeded_regs:
                self.release_isa_reg()
            return result
        return self.rope_hf_core_dram_gqa_legacy(M, group_size, N, input_dram_addr, output_dram_addr, cos_dram_addr, sin_dram_addr, formats=formats)

    def rope_hf_core_dram_gqa_legacy(self, M: int, group_size: int, N: int, input_dram_addr: int, output_dram_addr: int, cos_dram_addr: int, sin_dram_addr: int,
                                     *, formats: Optional[TensorFormats] = None) -> int:
        """Static grouped-query RoPE with dynamic-equivalent table reuse and DMA granularity."""
        formats = self._resolve_tensor_formats(formats)
        assert M >= 1, "M must be at least 1"
        assert group_size >= 1, "group_size must be at least 1"
        assert N % UE_VECTOR_SIZE == 0 and N >= 64, f"N must be a multiple of {UE_VECTOR_SIZE} and >= 64"
        assert N % 2 == 0, "N must be even for RoPE half layout"
        assert N >= 2 * UE_VECTOR_SIZE, "N must be >= 2 * UE_VECTOR_SIZE so half-vector SRAM offsets are row-aligned"
        half = N // 2
        bytes_per_elem = 2
        row_bytes = N * bytes_per_elem
        rope_row_bytes = 2 * row_bytes
        sram_x = 0x00000
        if 3 * row_bytes > URAM_BANK_BYTES:
            raise ValueError(f"N={N} does not fit the grouped RoPE tables in bank B")
        sram_a = row_bytes
        sram_cos = URAM_B_BASE
        sram_sin = URAM_B_BASE + N * bytes_per_elem
        sram_bc = URAM_B_BASE + N * bytes_per_elem * 2
        for row_idx in range(M):
            # Dynamic loads the contiguous [cos|sin] row once and reuses it for every query group.
            self.accelerator_memory_to_sram(accelerator_dram_address=cos_dram_addr + row_idx * rope_row_bytes,
                                            sram_address=sram_cos, element_size=2 * N)
            for group_idx in range(group_size):
                q_row_idx = row_idx * group_size + group_idx
                self.accelerator_memory_to_sram(accelerator_dram_address=input_dram_addr + q_row_idx * row_bytes, sram_address=sram_x, element_size=N)
                self.eltwise_mul_core(vector_A_sram_start_addr=sram_x, vector_B_sram_start_addr=sram_cos, vector_C_sram_wb_addr=sram_a, element_size=N, formats=formats)
                self.eltwise_mul_core(vector_A_sram_start_addr=sram_x + half * bytes_per_elem, vector_B_sram_start_addr=sram_sin, vector_C_sram_wb_addr=sram_bc, element_size=half, formats=formats)
                self.eltwise_mul_core(vector_A_sram_start_addr=sram_x, vector_B_sram_start_addr=sram_sin + half * bytes_per_elem, vector_C_sram_wb_addr=sram_bc + half * bytes_per_elem, element_size=half, formats=formats)
                self.eltwise_add_core(vector_A_sram_start_addr=sram_a, vector_B_sram_start_addr=sram_bc, vector_C_sram_wb_addr=sram_x, element_size=N, formats=formats.with_formats(a=formats.output, b=formats.output))
                self.sram_to_accelerator_memory(sram_address=sram_x, accelerator_dram_address=output_dram_addr + q_row_idx * row_bytes, element_size=N)
        return 4 * M * group_size * N

    def rope_hf_core_dram_gqa_dynamic(self, M: int, group_size: int, N: int, input_dram_addr: int, output_dram_addr: int,
                                             cos_dram_addr: int, sin_dram_addr: int,
                                             gpr_M_reg: int = None, gpr_N_reg: int = None, gpr_group_reg: Optional[int] = None,
                                             gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                                             gpr_cos_addr: Optional[int] = None,
                                             *, formats: Optional[TensorFormats] = None) -> int:
        """Fast 4-PBI-pointer grouped-query HF RoPE with runtime M / group_size / N (head_dim>=128).

        The GQA analog of :meth:`rope_hf_core_dram_dynamic`. Q rows are
        ``[M, group_size, N]``, RoPE rows ``[M, N]``; one cos/sin row is loaded once per group and
        shared by all ``group_size`` Q rows (the group loop re-reads it from URAM_B, saving
        ``group_size-1`` rope loads/token vs a per-Q-row reload). Each Q row is roped with full-row
        runtime-length eltwise ops (one op spans the whole head_dim / half), not one vector row at a time.

        **Four PBI pointers**: ``ptr_rope`` (cos+sin load, once per outer M iter -> URAM_B row 0),
        ``ptr_x`` (Q-row load, per group member -> URAM_A row 0), ``ptr_compute`` (shared by the 4
        eltwise ops), ``ptr_wb`` (out store, per group member). Because one Q row is processed at a
        time, every URAM address is a loop-invariant register (row 0 / n_rows / half etc.), not an
        advancing cursor — simpler than the batched non-GQA core.

        Per Q row (identical math to legacy; ``[cos|sin]`` table with sin lower half pre-negated):
        ``a = x*cos`` (full->URAM_A), ``b[:h]=x[h:]*sin[:h]`` + ``b[h:]=x[:h]*sin[h:]`` (half->URAM_B),
        ``out = a+b`` (full->URAM_A in place). URAM_A: x/out@0, a@n_rows; URAM_B: cos@0, sin@n_rows,
        b@2*n_rows -> URAM_B needs 3*(N/lanes) rows (must fit the 4095 row ceiling).

        ``gpr_M_reg`` (1..15) and ``gpr_N_reg`` (1..63) required; ``gpr_group_reg`` (1..15) optional
        (runtime group_size; ``None`` -> compile-time ``group_size``). Optional ``gpr_input_addr`` /
        ``gpr_out_addr`` / ``gpr_cos_addr`` source DRAM bases from GPRs (word addr = ``byte >> 3``).
        N>=2*UE_VECTOR_SIZE, multiple of 2*UE_VECTOR_SIZE; non-vector-aligned head_dim via host padding, same as the non-GQA core.
        Caller brackets with start_capture() and primes the supplied registers.

        **Status: offline-validated only (HW-UNVALIDATED)**.
        """
        formats = self._resolve_tensor_formats(formats)
        fn = "rope_hf_core_dram_gqa_dynamic"
        assert M >= 1 and group_size >= 1, f"{fn}: M and group_size must be at least 1"
        if gpr_M_reg is None or not (1 <= gpr_M_reg <= 15):
            raise ValueError(f"{fn}: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}")
        if gpr_N_reg is None or not (1 <= gpr_N_reg <= 63):
            raise ValueError(f"{fn}: gpr_N_reg must be a GPR index 1..63, got {gpr_N_reg}")
        if gpr_group_reg is not None and not (1 <= gpr_group_reg <= 15):
            raise ValueError(f"{fn}: gpr_group_reg must be a GPR index 1..15 or None, got {gpr_group_reg}")
        _reg_set = [r for r in (gpr_M_reg, gpr_N_reg, gpr_group_reg) if r is not None]
        if len(set(_reg_set)) != len(_reg_set):
            raise ValueError(f"{fn}: gpr_M_reg/gpr_N_reg/gpr_group_reg must be distinct, got {_reg_set}")
        self._validate_addr_gprs(fn, gpr_M_reg, {
            "gpr_input_addr": gpr_input_addr, "gpr_out_addr": gpr_out_addr, "gpr_cos_addr": gpr_cos_addr,
        })
        for _nm, _rg in (("gpr_input_addr", gpr_input_addr), ("gpr_out_addr", gpr_out_addr), ("gpr_cos_addr", gpr_cos_addr)):
            if _rg is not None and _rg in (gpr_N_reg, gpr_group_reg):
                raise ValueError(f"{fn}: {_nm}={_rg} collides with gpr_N_reg/gpr_group_reg")
        assert N >= 2 * UE_VECTOR_SIZE and N % (2 * UE_VECTOR_SIZE) == 0, (
            f"{fn} handles vector-aligned halves; N must be a multiple of {2 * UE_VECTOR_SIZE}, got N={N}.")
        assert sin_dram_addr == cos_dram_addr + N * 2, "GQA RoPE expects contiguous [cos, sin] rows"
        assert self.is_capture_on, f"{fn}() requires active capture"
        assert 3 * (N // UE_VECTOR_SIZE) <= URAM_NEAR_FULL_ADDR, (
            f"{fn}: N={N} too large — 3*(N/lanes)={3*(N//UE_VECTOR_SIZE)} rows exceeds "
            f"URAM_NEAR_FULL_ADDR={URAM_NEAR_FULL_ADDR}.")

        SRAM_A = 0x00000   # URAM_A row 0: x / out
        SRAM_B = URAM_B_BASE   # URAM_B row 0: cos (sin @ n_rows, b @ 2*n_rows)
        IN_BASE_W  = ue_35bit_addr_shifter(input_dram_addr)
        COS_BASE_W = ue_35bit_addr_shifter(cos_dram_addr)
        OUT_BASE_W = ue_35bit_addr_shifter(output_dram_addr)

        _alloc_list = []
        def _alloc():
            r = self.alloc_isa_reg(); _alloc_list.append(r); return r

        n_rows_reg     = _alloc()  # N/lanes  (a-region base in URAM_A; sin base in URAM_B; full row_size)
        half_rows_reg  = _alloc()  # N/(2*lanes) (x2 row; rotate-half span)
        rope_rows_reg  = _alloc()  # 2*N/lanes  (b-region base in URAM_B = 2*n_rows)
        row_words_reg  = _alloc()  # N/4   (x/out per-Q-row DRAM word stride)
        rope_row_words_reg = _alloc()  # N/2 (cos+sin per-outer-row DRAM word stride)
        x_row_bytes_reg  = _alloc()  # N*2   (x/out DMA length)
        rope_row_bytes_reg = _alloc()  # 2N*2 (cos+sin DMA length)
        sin_hi_row_reg = _alloc()  # n_rows + half_rows (sin[half:] URAM row)
        b_hi_row_reg   = _alloc()  # rope_rows + half_rows (b[half:] URAM row)
        za_reg         = _alloc()  # constant 0 (x/cos/out row 0; avoids relying on hard reg0 as PBI src)
        x_q_reg        = _alloc()  # Q-input DRAM word cursor (per group member; contiguous across M)
        out_q_reg      = _alloc()  # output DRAM word cursor
        cos_row_reg    = _alloc()  # cos/sin DRAM word cursor (per outer M iter)

        def _set(ptr, field, reg):
            self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)

        def _seed(dst_reg, lit_base_w, gpr_base):
            if gpr_base is not None:
                self.generate_instruction_add_imm(src_reg_idx=gpr_base, immediate_value=0, dst_reg_idx=dst_reg)
            else:
                self.generate_instruction_add_set(dst_reg, lit_base_w)

        # ===== Phase 1: derive N-dependent counts / strides =====
        self.generate_instruction_shr(n_rows_reg, gpr_N_reg, UE_VECTOR_SHIFT)          # N/lanes
        self.generate_instruction_shr(half_rows_reg, gpr_N_reg, UE_ROW_BYTE_SHIFT)       # N/(2*lanes)
        self.generate_instruction_shr(rope_rows_reg, gpr_N_reg, UE_VECTOR_SHIFT - 1)       # 2*N/lanes
        self.generate_instruction_shr(row_words_reg, gpr_N_reg, 2)       # N/4 words
        self.generate_instruction_shr(rope_row_words_reg, gpr_N_reg, 1)  # N/2 words
        self.generate_instruction_shl(x_row_bytes_reg, gpr_N_reg, 1)     # N*2 bytes
        self.generate_instruction_shl(rope_row_bytes_reg, gpr_N_reg, 2)  # 2N*2 bytes
        self.generate_instruction_add_reg(sin_hi_row_reg, n_rows_reg, half_rows_reg)     # n_rows + half
        self.generate_instruction_add_reg(b_hi_row_reg, rope_rows_reg, half_rows_reg)    # 2*n_rows + half
        self.generate_instruction_add_set(za_reg, 0)

        # ===== Phase 2: PBI pointer inits (outside all loops) =====
        ptr_rope    = self.alloc_inst_ptr()
        ptr_x       = self.alloc_inst_ptr()
        ptr_wb      = self.alloc_inst_ptr()
        ptr_compute = self.alloc_inst_ptr()
        self.generate_instruction_pbi_init(dram_shared_addr=cos_dram_addr, uram_dst_addr=0, inst_pointer_idx=ptr_rope)
        self.generate_instruction_pbi_init(dram_shared_addr=input_dram_addr, uram_dst_addr=0, inst_pointer_idx=ptr_x)
        self.generate_instruction_pbi_init(dram_shared_addr=output_dram_addr, uram_a_start_addr=0,
                                           uram_b_start_addr=0, inst_pointer_idx=ptr_wb)
        self.generate_instruction_pbi_init(inst_pointer_idx=ptr_compute)
        # DMA lengths are constant (one row / one rope row) -> set once here; only DRAM_ADDR moves.
        _set(ptr_rope, PBI_FIELD.DMA_LENGTH, rope_row_bytes_reg)
        _set(ptr_x, PBI_FIELD.DMA_LENGTH, x_row_bytes_reg)
        _set(ptr_wb, PBI_FIELD.DMA_LENGTH, x_row_bytes_reg)

        # ===== Phase 3: seed DRAM word cursors =====
        _seed(x_q_reg,    IN_BASE_W,  gpr_input_addr)
        _seed(cos_row_reg, COS_BASE_W, gpr_cos_addr)
        _seed(out_q_reg,  OUT_BASE_W, gpr_out_addr)

        def _compute_one_qrow():
            # 4 full-row/half runtime-length eltwise ops on the shared compute_ptr (URAM addrs fixed:
            # x@0, a@n_rows, cos@0, sin@n_rows, b@2*n_rows). Same op sequence as the non-GQA core.
            # op1: a = x*cos (full -> URAM_A a-region)
            _set(ptr_compute, PBI_FIELD.URAM_ROW_SIZE, n_rows_reg)
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, za_reg)         # A = x @ 0
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, za_reg)         # B = cos @ 0
            _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, n_rows_reg)      # -> a @ n_rows
            self.start_queue_eltwise(UE_MODE.ELTWISE_MUL, 0, 0, 0, URAM_SECTION.URAM_A.value, 0, inst_pointer_idx=ptr_compute, formats=formats)
            # op2: b[:half] = x[half:] * sin[:half] (half -> URAM_B b-region). sin @ n_rows, b @ 2*n_rows.
            _set(ptr_compute, PBI_FIELD.URAM_ROW_SIZE, half_rows_reg)
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, half_rows_reg)  # A = x2 @ half_rows
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, n_rows_reg)     # B = sin_lo @ n_rows
            _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, rope_rows_reg)   # -> b_lo @ 2*n_rows
            self.start_queue_eltwise(UE_MODE.ELTWISE_MUL, 0, 0, 0, URAM_SECTION.URAM_B.value, 0, inst_pointer_idx=ptr_compute, formats=formats)
            # op3: b[half:] = x[:half] * sin[half:] (half -> URAM_B). row_size stays half.
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, za_reg)         # A = x1 @ 0
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, sin_hi_row_reg) # B = sin_hi @ n_rows+half
            _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, b_hi_row_reg)    # -> b_hi @ 2*n_rows+half
            self.start_queue_eltwise(UE_MODE.ELTWISE_MUL, 0, 0, 0, URAM_SECTION.URAM_B.value, 0, inst_pointer_idx=ptr_compute, formats=formats)
            # op4: out = a + b (full -> URAM_A in place over x). A = a @ n_rows, B = b @ 2*n_rows.
            _set(ptr_compute, PBI_FIELD.URAM_ROW_SIZE, n_rows_reg)
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Y, n_rows_reg)     # A = a
            _set(ptr_compute, PBI_FIELD.URAM_START_ADDR_Z, rope_rows_reg)  # B = b
            _set(ptr_compute, PBI_FIELD.URAM_WRITEB_ADDR, za_reg)          # -> out @ 0
            self.start_queue_eltwise(UE_MODE.ELTWISE_ADD, 0, 0, 0, URAM_SECTION.URAM_A.value, 0, inst_pointer_idx=ptr_compute, formats=formats.with_formats(a=formats.output, b=formats.output))

        # ===== Phase 4: outer M loop / inner group loop (4 live PBI pointers) =====
        program_dram_start_addr = self.get_program_dram_addr()
        cur_inst_count = self.capture_count
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
            program_dram_start_addr + (cur_inst_count + 1) * INSTRUCTION_SIZE_BYTES))
        self.loop_start(loop_cnt=M, gpr_loop_cnt=gpr_M_reg)

        # Load this token's cos+sin once -> URAM_B row 0 (shared by all group members).
        _set(ptr_rope, PBI_FIELD.DRAM_ADDR, cos_row_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_B, element_size=0, inst_pointer_idx=ptr_rope)

        # Inner group loop: rope each of the group_size Q rows (all share URAM_B cos/sin).
        if gpr_group_reg is not None:
            self.loop_start(loop_cnt=group_size, gpr_loop_cnt=gpr_group_reg)
        else:
            self.loop_start(loop_cnt=group_size)
        _set(ptr_x, PBI_FIELD.DRAM_ADDR, x_q_reg)
        self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_A, element_size=0, inst_pointer_idx=ptr_x)
        _compute_one_qrow()
        _set(ptr_wb, PBI_FIELD.DRAM_ADDR, out_q_reg)
        self.sram_to_accelerator_memory(sram_address=SRAM_A, accelerator_dram_address=0, element_size=0, inst_pointer_idx=ptr_wb)
        # Q-input / output cursors advance one row per group member (contiguous across the outer M).
        self.generate_instruction_add_reg(x_q_reg, x_q_reg, row_words_reg)
        self.generate_instruction_add_reg(out_q_reg, out_q_reg, row_words_reg)
        inner_loop_size = self.loop_end()

        # cos/sin cursor advances one rope row per outer iteration.
        self.generate_instruction_add_reg(cos_row_reg, cos_row_reg, rope_row_words_reg)
        outer_loop_size = self.loop_end()

        print(f"RoPE GQA phased loop sizes: outer={outer_loop_size}, inner={inner_loop_size} "
              f"(M=GPR[{gpr_M_reg}], group={'GPR[%d]' % gpr_group_reg if gpr_group_reg else group_size}, "
              f"N=GPR[{gpr_N_reg}], 4 PBI pointers)")
        assert outer_loop_size <= 256 and inner_loop_size <= 256, (
            f"{fn}: loop body sizes outer={outer_loop_size}, inner={inner_loop_size} exceed i-cache 256")

        self.release_inst_ptr(ptr_compute)
        self.release_inst_ptr(ptr_wb)
        self.release_inst_ptr(ptr_x)
        self.release_inst_ptr(ptr_rope)
        for _ in range(len(_alloc_list)):
            self.release_isa_reg()

        return 4 * M * group_size * N

    def rope_hf_matmul_core(self, M: int, N: int, input_dram_addr: int, output_dram_addr: int,
                            cos_dram_addr: int, sin_dram_addr: int,
                            identity_swap_dram_addr: int, scratch_dram_addr: int,
                            gpr_M_reg: int = None,
                            gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                            gpr_cos_addr: Optional[int] = None, gpr_sin_addr: Optional[int] = None,
                            *, formats: Optional[TensorFormats] = None) -> int:
        """HF RoPE via a swap-matmul rotate-half for small head dimensions where each ``N/2``-wide
        rotate-half is smaller than one SRAM row and cannot be addressed in URAM the way
        :meth:`rope_hf_core_dram_dynamic` does for N>=2*UE_VECTOR_SIZE. Rotate-half is a batched matmul against a
        static swap permutation, then the elementwise finish runs full-width::

            rot = X @ P_swap                 # [M,N]@[N,N], P[n,(n+N/2)%N]=1 -> rot = [x_hi, x_lo]
            rot = rot (.) sin                # signed sin (lower half host-pre-negated)
            out = X   (.) cos                # cos duplicated over both halves
            out = out + rot                  # final RoPE

        Layout (host-tiled, all ``[M, N]``): ``cos`` duplicated over both halves; ``sin = [-sin_lo |
        +sin_hi]``; ``identity_swap_dram_addr`` is the ``[N, N]`` swap permutation (symmetric, so the
        matmul's A@B vs A@Bᵀ convention is immaterial); ``scratch_dram_addr`` is an ``[M, N]`` scratch
        (holds ``rot``). Interface mirrors the dynamic rope cores: M runtime via ``gpr_M_reg``, N
        compile-time, optional ``gpr_*_addr`` source the DRAM bases from GPRs (word addr = ``byte >>
        3``). In-place safe (``output_dram_addr == input_dram_addr``). Returns ``4 * M * N`` FLOPs.
        """
        formats = self._resolve_tensor_formats(formats)
        fn = "rope_hf_matmul_core"
        assert self.is_capture_on, f"{fn}() requires active capture"
        assert N % UE_VECTOR_SIZE == 0, f"{fn}: N must be a multiple of {UE_VECTOR_SIZE}, got N={N}"
        if gpr_M_reg is None or not (1 <= gpr_M_reg <= 15):
            raise ValueError(f"{fn}: gpr_M_reg must be a GPR index 1..15, got {gpr_M_reg}")

        def _pm():
            # (Re)prime the row count into gpr_M_reg before each op (matches the per-op priming the
            # gemma4 vision path used); keeps each batched op independent of the previous one's reg use.
            self.generate_instruction_add_set(gpr_M_reg, M)
            return gpr_M_reg

        flops = 0
        # rot = X @ P_swap  (rotate_half without the sign; P symmetric so A@P == A@Pᵀ)
        flops += self.matmat_mul_core(M=M, K=N, N=N, A_DRAM_ADDR=input_dram_addr,
                                      B_DRAM_ADDR=identity_swap_dram_addr, OUTPUT_DRAM_ADDR=scratch_dram_addr,
                                      is_B_quantized=False, gpr_M_reg=_pm(), gpr_a_addr=gpr_input_addr, formats=formats) or 0
        # rot = rot (.) sin
        flops += self.eltwise_core_dram(M=M, N=N, dram_a=scratch_dram_addr, dram_b=sin_dram_addr,
                                        dram_out=scratch_dram_addr, mode=UE_MODE.ELTWISE_MUL,
                                        gpr_M_reg=_pm(), gpr_b_addr=gpr_sin_addr, formats=formats.with_formats(a=formats.output))
        # out = X (.) cos  (reads input, writes output; in-place safe when output == input)
        flops += self.eltwise_core_dram(M=M, N=N, dram_a=input_dram_addr, dram_b=cos_dram_addr,
                                        dram_out=output_dram_addr, mode=UE_MODE.ELTWISE_MUL,
                                        gpr_M_reg=_pm(), gpr_a_addr=gpr_input_addr,
                                        gpr_b_addr=gpr_cos_addr, gpr_out_addr=gpr_out_addr, formats=formats)
        # out = out + rot
        flops += self.eltwise_core_dram(M=M, N=N, dram_a=output_dram_addr, dram_b=scratch_dram_addr,
                                        dram_out=output_dram_addr, mode=UE_MODE.ELTWISE_ADD,
                                        gpr_M_reg=_pm(), gpr_a_addr=gpr_out_addr, gpr_out_addr=gpr_out_addr, formats=formats.with_formats(a=formats.output, b=formats.output))
        return flops

    def start_queue_for_bf16_dequantize_operation(self, VECTOR_INPUT_DRAM_ADDR: int, SCALE_INPUT_DRAM_ADDR: int, data_type: TYPE,
                                                  output_sram_wb_addr: int, element_size: int,
                                                  *, formats: Optional[TensorFormats] = None) -> None:
        """
        Dequantize weights using ``formats.scale`` and write ``formats.output``.
        TQ4 additionally reads its lookup table in ``formats.codebook``.
        Args:
            VECTOR_INPUT_DRAM_ADDR: DRAM address of input matrix
            data_type: data_type
            output_sram_wb_addr: SRAM address for output matrix
            element_size: number of elements in the matrix
        """

        formats = self._resolve_tensor_formats(formats)
        output_uram_type, output_uram_start_addr = self.sram_address_to_uram_address(output_sram_wb_addr)
        row_size = (element_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE # round up to the nearest multiple of UE_VECTOR_SIZE - K is inner dimension of the matrix

        assert data_type in (TYPE.INT2, TYPE.IF4, TYPE.IF8, TYPE.TQ4), f"data_type={data_type} must be one of TYPE.IF4, TYPE.IF8, TYPE.TQ4"

        if element_size % UE_VECTOR_SIZE:
            raise ValueError("Dequantize requires complete vector blocks")
        dma_length = ue_weight_bytes(element_size, data_type)

        self.accelerator_memory_to_scale_sram(accelerator_dram_address=SCALE_INPUT_DRAM_ADDR, element_size=row_size)

        self.ue_arithmetic_op(
            0,  # broadcast_mode
            0,  # clear_max_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.BYPASS.value,  # lalu_mode
            0,  # lalu_scalar
            output_uram_type.value,  # uram_section
            0,  # uram_dst_addr
            output_uram_start_addr,  # uram_wb_addr
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # uram_write_src
            UE_MODE.DEQUANTIZE,  # mode
            data_type.value,  # data_type (TYPE.IF4, TYPE.IF8)
            0,  # uram_a_start_addr
            0,  # uram_b_start_addr
            row_size,  # bram_length
            VECTOR_INPUT_DRAM_ADDR,  # dma_start_addr
            dma_length,  # dma_length
            row_size,  # output_size
            formats=formats,
        )

        return element_size # total flops is element_size

    def start_queue_for_quantize_operation(self, input_sram_addr: int, output_sram_addr: int,
                                               data_type: TYPE, element_size: int,
                                               *, formats: Optional[TensorFormats] = None) -> int:
        """
        Quantize stored-format input already in SRAM to packed FP4 values.

        One scale per 64 elements is written to the 1,024-entry output QBRAM.
        Larger operations wrap that scale buffer while still producing packed
        output. When retaining scales, tile at 65,536 elements or fewer and
        copy each tile's scales with ``ue_memcpy_to_dram(SCALE_BRAM, ...)``
        before launching another tile. Initialize unused lanes in a partial
        64-element input row to zero before quantization.

        Args:
            input_sram_addr: SRAM address of input stored-format vector
            output_sram_addr: SRAM address for quantized output
            data_type: quantization type. The on-chip quantize core only
                produces the FP4 variant of TYPE.IF4.
            element_size: number of elements to quantize
        """
        formats = self._resolve_tensor_formats(formats)
        input_uram_type, input_uram_start_addr = self.sram_address_to_uram_address(input_sram_addr)
        assert input_uram_type == URAM_SECTION.URAM_A, f"input_sram_addr must be in URAM_A hex(input_uram_start_addr)={hex(input_uram_start_addr)}"
        output_uram_type, output_uram_start_addr = self.sram_address_to_uram_address(output_sram_addr)

        row_size = (element_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE

        assert data_type == TYPE.IF4, f"data_type={data_type} must be TYPE.IF4 (FP4 variant)"

        self.ue_arithmetic_op(
            0,  # broadcast_mode
            0,  # clear_max_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.MODE_RECIP.value,  # lalu_mode
            0,  # lalu_scalar not used for quantize
            output_uram_type.value,  # uram_section
            0,  # uram_dst_addr
            output_uram_start_addr,  # uram_wb_addr
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # uram_write_src
            UE_MODE.QUANTIZE,  # mode
            data_type.value,  # quantization_type
            input_uram_start_addr,  # uram_a_start_addr
            0,  # uram_b_start_addr
            row_size,  # bram_length
            0,  # dma_start_addr (N/A)
            0,  # dma_length (N/A)
            0,  # output_size (N/A)
            formats=formats,
        )

        return 2 * element_size # 2 FLOPS per element

    def prepare_tq4_codebook_dram(self, codebook_bf16: torch.Tensor,
                                  *, formats: Optional[TensorFormats] = None) -> int:
        """Stage a 16-entry TQ4 codebook in params DRAM.

        The hardware auto-loads the lowest 256 bits of URAM-B[0] into the TQ4
        codebook register on the rising edge of every DEQUANTIZE / DOT_PRODUCT
        dma_start. Entries use ``formats.codebook``. Pad the 16 entries (32 bytes)
        to a full vector-width URAM row so one row transfer copies them into place.
        """
        formats = self._resolve_tensor_formats(formats)
        if codebook_bf16.dtype != formats.codebook.dtype:
            raise TypeError(f"Codebook must use {formats.codebook.dtype}")
        assert codebook_bf16.numel() == 16, "TQ4 codebook must contain exactly 16 entries"
        padded = torch.zeros(UE_VECTOR_SIZE, dtype=formats.codebook.dtype)
        padded[:16] = codebook_bf16.flatten()
        codebook_dram_addr = self.get_params_dram_addr()
        self.dma_write(self.h2c_device, codebook_dram_addr,
                       padded.view(torch.uint16), UE_VECTOR_SIZE * 2)
        self.allocate_params_dram(UE_VECTOR_SIZE * 2)
        return codebook_dram_addr

    def load_tq4_codebook(self, codebook_dram_addr: int) -> None:
        """Emit the captured DMA that copies the staged codebook into URAM-B[0].

        Must be called inside ``start_capture()`` before the first TQ4
        DEQUANTIZE / DOT_PRODUCT op so URAM-B[0] is primed when dma_start
        rises and the on-chip auto-load FSM latches the codebook register.
        """
        URAM_B_BASE_SRAM_ADDR = URAM_B_BASE
        self.accelerator_memory_to_sram(
            accelerator_dram_address=codebook_dram_addr,
            sram_address=URAM_B_BASE_SRAM_ADDR,
            element_size=UE_VECTOR_SIZE,
        )

    def matmat_mul_core(self, M: int, K: int, N: int, A_DRAM_ADDR: int, B_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, softmax_enable: bool = False, C_DRAM_ADDR: int = None, bias_mode: str = "broadcast_N",
                            is_B_quantized: bool = False, data_type: TYPE = None, SCALE_DRAM_ADDR: int = None, gelu_enable: bool = False, silu_enable: bool = False, sigmoid_enable: bool = False,
                            clamp_enable: bool = False, log_enable: bool = False,
                            clamp_min: float = 0.0, clamp_max: float = float("inf"),
                            debug_fmax: bool = False, ZERO_DRAM_ADDR: int = None, FMAX_DRAM_ADDR: int = None,
                            write_back_disable: bool = False, gpr_M_reg: int = None,
                            gpr_K_reg: int = None, gpr_N_reg: int = None,
                            gpr_a_addr: Optional[int] = None, gpr_b_addr: Optional[int] = None,
                            gpr_out_addr: Optional[int] = None, gpr_c_addr: Optional[int] = None,
                            gpr_scale_addr: Optional[int] = None,
                            gpr_out_row_stride_reg: Optional[int] = None,
                            strip_cols: Optional[int] = None,
                            strip_out_stride: Optional[int] = None,
                            *, formats: Optional[TensorFormats] = None) -> None:
        """Matrix multiply entrypoint; dispatches based on which dimensions are runtime registers:

        - any of ``gpr_M_reg`` / ``gpr_K_reg`` / ``gpr_N_reg`` provided: :meth:`matmat_mul_core_dynamic` —
          fully dynamic path. Missing dimension GPRs are auto-allocated, seeded from the compile-time
          scalar, and released after the call. Fixed K/N with output rows aligned to the vector width can
          use one strided writeback DMA per tile; runtime K/N or a runtime output row stride
          retain per-row writeback.
        - none provided (default): :meth:`matmat_mul_core_legacy` — compile-time M/K/N tiling.

        ``gpr_a_addr`` / ``gpr_b_addr`` / ``gpr_out_addr`` / ``gpr_c_addr`` / ``gpr_scale_addr``
        (dynamic path only) optionally source the A/B/output/bias/scale DRAM bases from GPRs
        (word addr) — see :meth:`matmat_mul_core_dynamic`.

        **Layout:** ``A`` is **M×K** (row-major). ``B`` is **N×K** (row-major); the accelerator uses ``B`` as above and
        applies an implicit transpose so the computed result is **A @ Bᵀ**, i.e. **M×N**, without a separate transpose pass.

        With softmax enabled, logits use ``formats.output`` by default (BF16).
        Inputs, bias and final output retain ``formats``. Softmax stores EXP
        output in FP16, then multiplies by the BF19 reciprocal of the BF19 sum.

        **Strided column write-back (dynamic path only):** ``strip_cols`` (W) and ``strip_out_stride`` (P, elements)
        run the matmul as N/W column strips of exactly W columns and write strip ``s`` to output columns
        ``s*P .. s*P+W-1`` instead of ``s*W``. One matmul over all heads of a projection then lands each
        head's real lanes at the start of its own (wider, aligned) slot: e.g. W=72, P=128 for a 72-lane head in a
        128-lane slot. ``gpr_out_row_stride_reg`` (elements) must be the full output row, ``(N/W)*P``.
        Weight / scale / bias are still read as consecutive N rows, so only the output addressing changes.
        """
        formats = self._resolve_tensor_formats(formats)
        _addr_gprs = (gpr_a_addr, gpr_b_addr, gpr_out_addr, gpr_c_addr, gpr_scale_addr)
        if strip_cols is not None and gpr_M_reg is None and gpr_K_reg is None and gpr_N_reg is None:
            gpr_M_reg = self.alloc_isa_reg()                 # strip write-back needs the dynamic path
            self.generate_instruction_add_set(gpr_M_reg, M)
            _strip_m_alloc = True
        else:
            _strip_m_alloc = False
        if gpr_M_reg is not None or gpr_K_reg is not None or gpr_N_reg is not None:
            allocated = []
            if gpr_K_reg is None:
                gpr_K_reg = self.alloc_isa_reg()
                self.generate_instruction_add_set(gpr_K_reg, K)
                allocated.append('K')
            if gpr_N_reg is None:
                gpr_N_reg = self.alloc_isa_reg()
                self.generate_instruction_add_set(gpr_N_reg, N)
                allocated.append('N')
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg()
                self.generate_instruction_add_set(gpr_M_reg, M)
                allocated.append('M')
            flops = self.matmat_mul_core_dynamic(
                M, K, N, A_DRAM_ADDR, B_DRAM_ADDR, OUTPUT_DRAM_ADDR, softmax_enable, C_DRAM_ADDR, bias_mode,
                is_B_quantized, data_type, SCALE_DRAM_ADDR, gelu_enable, silu_enable, sigmoid_enable,
                clamp_enable, log_enable,
                clamp_min=clamp_min, clamp_max=clamp_max,
                write_back_disable=write_back_disable,
                gpr_M_reg=gpr_M_reg, gpr_K_reg=gpr_K_reg, gpr_N_reg=gpr_N_reg,
                gpr_a_addr=gpr_a_addr, gpr_b_addr=gpr_b_addr, gpr_out_addr=gpr_out_addr,
                gpr_c_addr=gpr_c_addr, gpr_scale_addr=gpr_scale_addr,
                gpr_out_row_stride_reg=gpr_out_row_stride_reg,
                strip_cols=strip_cols, strip_out_stride=strip_out_stride,
                _static_k_n=('K' in allocated and 'N' in allocated),
                formats=formats,
            )
            for _ in allocated:
                self.release_isa_reg()
            if _strip_m_alloc:
                self.release_isa_reg()
            return flops
        if strip_cols is not None or strip_out_stride is not None:
            raise ValueError("matmat_mul_core: strip_cols / strip_out_stride need the dynamic path")
        if any(r is not None for r in _addr_gprs):
            raise ValueError("matmat_mul_core: gpr_*_addr require a dimension GPR (set gpr_M_reg, gpr_K_reg, or gpr_N_reg)")
        if gpr_out_row_stride_reg is not None:
            raise ValueError("matmat_mul_core: gpr_out_row_stride_reg requires a dimension GPR (dynamic path only)")
        return self.matmat_mul_core_legacy(
            M, K, N, A_DRAM_ADDR, B_DRAM_ADDR, OUTPUT_DRAM_ADDR, softmax_enable, C_DRAM_ADDR, bias_mode,
            is_B_quantized, data_type, SCALE_DRAM_ADDR, gelu_enable, silu_enable, sigmoid_enable,
            clamp_enable, log_enable,
            clamp_min=clamp_min, clamp_max=clamp_max,
            debug_fmax=debug_fmax, ZERO_DRAM_ADDR=ZERO_DRAM_ADDR, FMAX_DRAM_ADDR=FMAX_DRAM_ADDR,
            write_back_disable=write_back_disable,
            formats=formats,
        )

    # Activation name -> the matmat_mul_core epilogue flag it maps to. These are
    # the LALU activations the accelerator exposes only as fused matmul epilogues.
    _ACTIVATION_FLAGS = {
        "gelu":    "gelu_enable",
        "silu":    "silu_enable",
        "sigmoid": "sigmoid_enable",
        "clamp":   "clamp_enable",
        "log":     "log_enable",
        "softmax": "softmax_enable",
    }

    def activation_core(self, M: int, N: int, A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                        IDENTITY_DRAM_ADDR: int, activation: str,
                        clamp_min: float = 0.0, clamp_max: float = float("inf"),
                        gpr_M_reg: int = None,
                        *, formats: Optional[TensorFormats] = None) -> None:
        """Standalone activation over a typed buffer via the identity-matmul trick.

        The accelerator exposes its LALU activations (``gelu`` / ``silu`` /
        ``sigmoid`` / ``clamp`` / ``log`` / ``softmax``) only as fused epilogues on
        :meth:`matmat_mul_core`; there is no standalone activation instruction.
        This applies the chosen activation on its own by multiplying the input by
        an N×N identity (an algebraic no-op, ``A @ I == A``) and letting the
        matmul's activation epilogue do the work. Use it anywhere an activation is
        needed between ops the hardware can't fuse it onto — e.g. quantization-input
        clamping between projections, or a bare sigmoid/gelu on an intermediate
        buffer.

        ``activation`` is one of the names in :attr:`_ACTIVATION_FLAGS`: ``"clamp"``,
        ``"gelu"``, ``"silu"``, ``"sigmoid"``, ``"log"``, ``"softmax"``.
        ``clamp_min`` / ``clamp_max`` set the bounds for ``"clamp"``.
        For ``"log"``, a positive ``clamp_min`` overrides the default 1e-3
        input floor; ``clamp_max`` is ignored.

        The buffer is viewed as ``M × N`` identity tiles: ``M`` is the compile-time
        tile-row count (``total_elements // N``) / legacy-path fallback, with the
        real runtime row count sourced from ``gpr_M_reg`` when supplied; ``N`` is
        the tile/vector width and **must equal the identity matrix's dimension**
        (typically ``UE_VECTOR_SIZE``), so ``IDENTITY_DRAM_ADDR`` must point at an
        N×N identity in ``formats.b`` in DRAM. In-place is fine (``OUTPUT_DRAM_ADDR`` may equal
        ``A_DRAM_ADDR``). Returns the matmul FLOP count.

        Note on tiling: the pointwise activations (``clamp`` / ``gelu`` / ``silu`` /
        ``sigmoid`` / ``log``) are correct for any tiling, so ``N`` may be the
        vector width. ``"softmax"`` is **row-reductive** — it normalizes across the
        N dimension — so it is only correct when ``N`` spans a full logical row, not
        a sub-row vector tile.
        """
        formats = self._resolve_tensor_formats(formats)
        try:
            flag = self._ACTIVATION_FLAGS[activation]
        except KeyError:
            raise ValueError(
                f"activation_core: unknown activation {activation!r}; "
                f"expected one of {sorted(self._ACTIVATION_FLAGS)}")
        return self.matmat_mul_core(
            M=M, K=N, N=N,
            A_DRAM_ADDR=A_DRAM_ADDR, B_DRAM_ADDR=IDENTITY_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR, is_B_quantized=False,
            clamp_min=clamp_min, clamp_max=clamp_max, gpr_M_reg=gpr_M_reg,
            **{flag: True}, formats=formats)

    def matmat_mul_core_legacy(self, M: int, K: int, N: int, A_DRAM_ADDR: int, B_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, softmax_enable: bool = False, C_DRAM_ADDR: int = None, bias_mode: str = "broadcast_N",
                             is_B_quantized: bool = False, data_type: TYPE = None, SCALE_DRAM_ADDR: int = None, gelu_enable: bool = False, silu_enable: bool = False, sigmoid_enable: bool = False,
                             clamp_enable: bool = False, log_enable: bool = False,
                             clamp_min: float = 0.0, clamp_max: float = float("inf"),
                             debug_fmax: bool = False, ZERO_DRAM_ADDR: int = None, FMAX_DRAM_ADDR: int = None,
                             write_back_disable: bool = False,
                             *, formats: Optional[TensorFormats] = None) -> None:
        # Requirements: Based on these conditions M_chunk x K + M_chunk x N_chunk should fit in URAM_A and N_chunk x K should fit in URAM_B
        # 1. M_chunk can be any value between 1 and M
        # 2. N_chunk needs to be a multiple of UE_VECTOR_SIZE
        # 3. M_chunk * K + N_chunk * M_chunk must be less than or equal to URAM_FULL_ELEMENTS

        formats = self._resolve_tensor_formats(formats)
        bytes_per_element = 2
        if M <= 0 or K <= 0 or K % UE_VECTOR_SIZE:
            raise ValueError("matmat_mul_core_legacy: M must be positive and K a positive vector multiple")
        if N <= 0 or (M > 1 and not write_back_disable and N % (ISA_DRAM_ALIGN_BYTES // bytes_per_element)):
            raise ValueError("matmat_mul_core_legacy: N must be positive and multi-row output rows must be 8-byte aligned")
        bias_enable = C_DRAM_ADDR is not None

        if bias_enable:
            assert bias_mode in ("broadcast_N", "full_matrix"), f"bias_mode={bias_mode} must be either 'broadcast_N' or 'full_matrix'"

        if is_B_quantized:
            assert data_type in (TYPE.INT2, TYPE.IF4, TYPE.IF8, TYPE.TQ4), f"data_type={data_type} must be one of TYPE.IF4, TYPE.IF8"

        assert sum([gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable]) <= 1, "only one activation can be True"

        if softmax_enable:
            if debug_fmax:
                assert ZERO_DRAM_ADDR is not None, "ZERO_DRAM_ADDR must be provided when debug_fmax=True"
                assert FMAX_DRAM_ADDR is not None, "FMAX_DRAM_ADDR must be provided when debug_fmax=True"

        lalu_mode, lalu_a, lalu_b = self._matmul_activation(
            gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable,
            clamp_min, clamp_max, formats=formats)

        # Calculate N_chunk
        max_b_elements = ue_dot_z_rows() * UE_VECTOR_SIZE
        N_chunk = min(N, (max_b_elements // K) // UE_VECTOR_SIZE * UE_VECTOR_SIZE)
        N_chunk_aligned = None
        if N_chunk < UE_VECTOR_SIZE:
            # Partial output rows still use all lanes for every dot product.
            # A 16-column strip writes 32 bytes: half an AXI512 beat. The
            # master's non-aligned writes handle each odd strip's mid-beat
            # address, so the bus width does not set the minimum strip (#1185).
            widths = (64, 32, 16, 8) if URAM_ROWS <= engine_config.URAM_HW_ROWS // 4 else (64, 32, 16)
            N_chunk = next((width for width in widths
                            if width < UE_VECTOR_SIZE and width <= N
                            and K * width <= max_b_elements), None)
            if N_chunk is None:
                raise ValueError(f"K={K}, N={N} cannot fit a partial output strip")
        if N_chunk % UE_VECTOR_SIZE:
            N_chunk_aligned = ((N_chunk + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

        assert N_chunk <= N, f"N_chunk={N_chunk} must be less than or equal to N={N}"

        if N_chunk_aligned is None:
            # Calculate M_chunk
            if softmax_enable:
                M_chunk = min(UE_FMAX_CONTEXT_SIZE, M, URAM_FULL_ELEMENTS // (K + N_chunk)) # fmax_context is UE_FMAX_CONTEXT_SIZE elements
            else:
                M_chunk = min(M, URAM_FULL_ELEMENTS // (K + N_chunk))
        else:
            # Calculate M_chunk
            if softmax_enable:
                M_chunk = min(UE_FMAX_CONTEXT_SIZE, M, URAM_FULL_ELEMENTS // (K + N_chunk_aligned)) # fmax_context is UE_FMAX_CONTEXT_SIZE elements
            else:
                M_chunk = min(M, URAM_FULL_ELEMENTS // (K + N_chunk_aligned))

        assert M_chunk >= 1 and M_chunk <= M, f"M_chunk={M_chunk} must be greater than 0 and less than M={M}"

        print(f"M_chunk: {M_chunk}, N_chunk: {N_chunk}", f"N_chunk_aligned: {N_chunk_aligned}")

        if N_chunk_aligned is None:
            print(f"URAM_A usage: {100 * (M_chunk * K + M_chunk * N_chunk) / URAM_FULL_ELEMENTS:.2f}% of URAM_FULL_ELEMENTS")
            print(f"URAM_B usage: {100 * N_chunk * K / URAM_FULL_ELEMENTS:.2f}% of URAM_FULL_ELEMENTS")
        else:
            print(f"URAM_A usage: {100 * (M_chunk * K + M_chunk * N_chunk_aligned) / URAM_FULL_ELEMENTS:.2f}% of URAM_FULL_ELEMENTS")
            print(f"URAM_B usage: {100 * N_chunk * K / URAM_FULL_ELEMENTS:.2f}% of URAM_FULL_ELEMENTS")

        for i, m_take in self.chunk_ranges(M, M_chunk):
            self.accelerator_memory_to_sram(accelerator_dram_address=A_DRAM_ADDR + i * K * bytes_per_element,
                                            sram_address=0x00000,
                                            element_size=m_take * K)

            output_sram_wb_addr = 0x00000 + m_take * K * bytes_per_element
            assert output_sram_wb_addr < URAM_B_BASE, f"output_sram_wb_addr={output_sram_wb_addr} is greater than or equal to URAM_B_BASE, which is the size of URAM_B"

            clear_en = 1
            for j, n_take in self.chunk_ranges(N, N_chunk):
                output_row_width = ((n_take + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
                if is_B_quantized:
                    offset = ue_weight_bytes(j * K, data_type)
                    self.start_queue_for_bf16_dequantize_operation(VECTOR_INPUT_DRAM_ADDR=B_DRAM_ADDR + offset,
                                                                  SCALE_INPUT_DRAM_ADDR=SCALE_DRAM_ADDR + ((j * K) // UE_VECTOR_SIZE) * bytes_per_element,
                                                                  data_type=data_type,
                                                                  output_sram_wb_addr=URAM_B_BASE,
                                                                  element_size=n_take * K, formats=formats.with_formats(output=formats.b))
                else:
                    self.accelerator_memory_to_sram(accelerator_dram_address=B_DRAM_ADDR + j * K * bytes_per_element,
                                                sram_address=URAM_B_BASE,
                                                element_size=n_take * K)

                if bias_enable and bias_mode == "broadcast_N":
                    self.accelerator_memory_to_bias_sram(accelerator_dram_address=C_DRAM_ADDR + j * bytes_per_element, element_size=n_take)

                for output_row in range(m_take):

                    if bias_enable and bias_mode == "full_matrix":
                        self.accelerator_memory_to_bias_sram(accelerator_dram_address=C_DRAM_ADDR + ((i + output_row) * N + j) * bytes_per_element,
                                                             element_size=n_take)

                    in_sram_offset = output_row * K * bytes_per_element
                    out_sram_offset = output_row * output_row_width * bytes_per_element

                    self.start_queue_for_bf16_matvec_operation(max_clear_en=clear_en,
                                                            fmax_context_addr=output_row,
                                                            vector_sram_start_addr=0x00000 + in_sram_offset,
                                                            matrix_sram_start_addr=URAM_B_BASE,
                                                            output_sram_wb_addr=output_sram_wb_addr + out_sram_offset,
                                                            K=K,
                                                            N=n_take,
                                                            bias_enable=bias_enable,
                                                            lalu_mode=lalu_mode,
                                                            lalu_a=lalu_a,
                                                            lalu_b=lalu_b,
                                                            formats=formats)
                    clear_en = 0

                # generated matrix is m_take x n_take
                start_dram_address_of_partial_matrix = OUTPUT_DRAM_ADDR + (i * N + j) * bytes_per_element

                # # LEGACY NOTE: This is the legacy way of copying m_take x n_take matrix to DRAM, check below for new way of copying with stride
                # for output_row in range(m_take):
                #     self.sram_to_accelerator_memory(sram_address=output_sram_wb_addr + output_row * n_take * bytes_per_element, # every row is n_take elements
                #                                 accelerator_dram_address=start_dram_address_of_partial_matrix + output_row * N * bytes_per_element,
                #                                 element_size=n_take)

                # New way of copying with stride
                if not write_back_disable:
                    if n_take == output_row_width:
                        self.sram_to_accelerator_memory(sram_address=output_sram_wb_addr,
                                                    accelerator_dram_address=start_dram_address_of_partial_matrix,
                                                    element_size=m_take * n_take,
                                                    stride_bytes_per_chunk=n_take * bytes_per_element,
                                                    stride_jump_bytes=N * bytes_per_element)
                    else:  # Padded SRAM rows need individual DRAM writeback.
                        for o_row_idx in range(m_take):
                            self.ue_memcpy_to_dram(
                                memcpy_type=MEMCPY_TYPE.URAM.value,
                                uram_type=URAM_SECTION.URAM_A.value,
                                uram_src_addr=(m_take * K + o_row_idx * output_row_width) >> UE_VECTOR_SHIFT,
                                dram_dst_addr=OUTPUT_DRAM_ADDR + (i * N + j) * bytes_per_element + o_row_idx * N * bytes_per_element,
                                memcpy_length_bytes=n_take * 2,
                            )

            if softmax_enable:
                m_take_chunk_size = min(URAM_NEAR_FULL_ELEMENTS // N, m_take)
                assert m_take_chunk_size >= 1 and m_take_chunk_size <= m_take, f"m_take_chunk_size={m_take_chunk_size} must be greater than 0 and less than m_take={m_take}"

                for m_take_chunk_idx, m_take_chunk in self.chunk_ranges(m_take, m_take_chunk_size):
                    start_dram_address_of_partial_row_complete_matrix = OUTPUT_DRAM_ADDR + (i + m_take_chunk_idx) * N * bytes_per_element

                    input_sram_start_addr = 0x00000 # URAM_A start
                    self.accelerator_memory_to_sram(accelerator_dram_address=start_dram_address_of_partial_row_complete_matrix,
                                                sram_address=input_sram_start_addr,
                                                element_size=m_take_chunk * N)

                    output_sram_wb_addr = URAM_B_BASE # URAM_B start
                    for row_idx in range(m_take_chunk):
                        if debug_fmax:
                            zero_sram_addr = input_sram_start_addr + m_take_chunk * N * bytes_per_element
                            self.accelerator_memory_to_sram(accelerator_dram_address=ZERO_DRAM_ADDR,
                                                            sram_address=zero_sram_addr,
                                                            element_size=UE_VECTOR_SIZE)

                            self.fmax_core(vector_sram_start_addr=zero_sram_addr,
                                        output_sram_wb_addr=zero_sram_addr,
                                        N=UE_VECTOR_SIZE,
                                        fmax_context_addr=row_idx + m_take_chunk_idx, formats=formats.with_formats(a=formats.output))
                            self.sram_to_accelerator_memory(sram_address=zero_sram_addr,
                                                            accelerator_dram_address=FMAX_DRAM_ADDR + (i + row_idx + m_take_chunk_idx) * UE_VECTOR_SIZE * bytes_per_element,
                                                            element_size=UE_VECTOR_SIZE)

                        self.start_queue_for_bf16_softmax_operation(fmax_context_addr=row_idx + m_take_chunk_idx,
                                                                vector_sram_start_addr=input_sram_start_addr + row_idx * N * bytes_per_element,
                                                                output_sram_wb_addr=output_sram_wb_addr + row_idx * N * bytes_per_element,
                                                                N=N, formats=formats.with_formats(a=formats.output))

                    self.sram_to_accelerator_memory(sram_address=output_sram_wb_addr,
                                                accelerator_dram_address=start_dram_address_of_partial_row_complete_matrix,
                                                element_size=m_take_chunk * N)

        # Total Theoretical FLOPS: 2 * M * K * N + M * N * 5 (softmax)
        total_flops = 2 * M * K * N
        if softmax_enable:
            total_flops += M * N * 5
        if bias_enable:
            total_flops += M * N
        if gelu_enable or silu_enable:
            total_flops += 4 * M * N
        if clamp_enable:
            total_flops += M * N  # 1 compare + clamp per element
        if log_enable:
            total_flops += 2 * M * N  # clamp + log per element
        print(f"Total Theoretical FLOPS: {total_flops / 1e9:.6f} G")
        return total_flops

    def matmat_mul_dynamic_core(self, *args, **kwargs):
        """Deprecated compatibility alias for :meth:`matmat_mul_core_dynamic`."""
        import warnings

        warnings.warn(
            "matmat_mul_dynamic_core() is deprecated; use matmat_mul_core_dynamic()",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.matmat_mul_core_dynamic(*args, **kwargs)

    def matmat_mul_core_dynamic(self, M: int, K: int, N: int, A_DRAM_ADDR: int, B_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                softmax_enable: bool = False, C_DRAM_ADDR: int = None, bias_mode: str = "broadcast_N",
                                is_B_quantized: bool = False, data_type: TYPE = None, SCALE_DRAM_ADDR: int = None,
                                gelu_enable: bool = False, silu_enable: bool = False, sigmoid_enable: bool = False,
                                clamp_enable: bool = False, log_enable: bool = False,
                                clamp_min: float = 0.0, clamp_max: float = float("inf"),
                                write_back_disable: bool = False,
                                gpr_M_reg: int = None, gpr_K_reg: int = None, gpr_N_reg: int = None,
                                gpr_a_addr: Optional[int] = None, gpr_b_addr: Optional[int] = None,
                                gpr_out_addr: Optional[int] = None, gpr_c_addr: Optional[int] = None,
                                gpr_scale_addr: Optional[int] = None,
                                gpr_out_row_stride_reg: Optional[int] = None,
                                strip_cols: Optional[int] = None,
                                strip_out_stride: Optional[int] = None, *,
                                _static_k_n: bool = False,
                                formats: Optional[TensorFormats] = None) -> int:
        """
        Fully dynamic M/K/N matmul captured as an ISA program (A @ Bᵀ -> M×N).

        This kernel computes every tiling constant in the ISA register file at startup using the integer
        ALU ops (``div_reg``, ``mul32_reg``, ``shr``, ``shl``, ``reg_min``) so K and N can be
        runtime registers. The software ``for i,j in chunk_ranges`` tile loops become ISA
        while-loops (``reg_sub`` + ``JNZ``); per-row URAM/DRAM cursors are tracked in registers
        because every PBI auto-advance delta (``K/lanes``, ``ceil(n_take/lanes)``, ``N*2``) is runtime.

        Args:
            M, K, N: Compile-time values used for FLOPS accounting and validation.
            gpr_M_reg / gpr_K_reg / gpr_N_reg: required ISA register indices already holding the
                runtime M / K / N (caller primes them via ``ADD_SET`` before replay). Use
                :meth:`matmat_mul_core` to seed missing GPRs from compile-time literals.
            gpr_a_addr / gpr_b_addr / gpr_out_addr / gpr_c_addr / gpr_scale_addr: optional ISA
                register indices holding the A / B / output / bias-C / scale DRAM **base** as a
                **word** address (``byte >> 3``). When given, the running cursor / per-tile address
                is sourced from the GPR instead of the compile-time literal, so one captured program
                serves any DRAM placement (re-prime the GPRs before each replay). ``gpr_c_addr``
                requires a bias (``C_DRAM_ADDR``); ``gpr_scale_addr`` requires ``is_B_quantized``.
                ``None`` -> literal (byte-for-byte identical program).
            _static_k_n: Internal wrapper flag: both K and N GPRs were seeded from the scalar
                arguments in this captured program, so their layout is known at compile time.

        Currently implements: LALU activations + softmax + broadcast_N bias + full_matrix bias
        (including softmax + full_matrix), and IF4/IF8 quantized-B (scale-BRAM + DEQUANTIZE).
        Loop-body optimizations per optimize_dynamic.md:
        running A/B DRAM cursors (opts 1–2), rows_done + m_tile_rows + n_row_words (opts 3–4).
        Strided writeback (opt 5) is used for fixed K/N when every output row fills whole URAM
        lines. Runtime K/N, runtime output row strides, and padded output rows retain the
        per-row DMA loop.
        """
        formats = self._resolve_tensor_formats(formats)
        bytes_per_element = 2
        if M <= 0 or K <= 0 or K % UE_VECTOR_SIZE:
            raise ValueError("matmat_mul_core_dynamic: M must be positive and K a positive vector multiple")
        if N <= 0 or (M > 1 and not write_back_disable and N % (ISA_DRAM_ALIGN_BYTES // bytes_per_element)):
            raise ValueError("matmat_mul_core_dynamic: N must be positive and multi-row output rows must be 8-byte aligned")
        bias_enable = C_DRAM_ADDR is not None

        if is_B_quantized:
            assert data_type in (TYPE.INT2, TYPE.IF4, TYPE.IF8, TYPE.TQ4), f"matmat_mul_core_dynamic quantized-B: data_type must be IF4 or IF8, got {data_type}"
            assert SCALE_DRAM_ADDR is not None, "matmat_mul_core_dynamic: SCALE_DRAM_ADDR required when is_B_quantized=True"
        if bias_enable:
            assert bias_mode in ("broadcast_N", "full_matrix"), (
                f"bias_mode={bias_mode} must be 'broadcast_N' or 'full_matrix'"
            )
        assert K % UE_VECTOR_SIZE == 0, f"K={K} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"
        assert sum([gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable]) <= 1, "only one activation can be True"
        if softmax_enable:
            assert N % UE_VECTOR_SIZE == 0, f"softmax requires N % {UE_VECTOR_SIZE} == 0, got N={N}"

        lalu_mode, lalu_a, lalu_b = self._matmul_activation(
            gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable,
            clamp_min, clamp_max, formats=formats)

        assert (gpr_M_reg is not None and gpr_K_reg is not None and gpr_N_reg is not None), "Dynamic requires gpr inputs of m n k dims!"

        # Optional GPR-sourced DRAM bases (word addr = byte>>3). A/B/scale seed their running cursors
        # from the GPR; output/bias bases are register-added to the per-tile offset. None -> literal
        # (byte-for-byte identical program). The GPRs are caller-owned for the whole program, so they
        # must be distinct from the M/K/N dim GPRs and each other.
        self._validate_addr_gprs("matmat_mul_core_dynamic", gpr_M_reg, {
            "gpr_a_addr": gpr_a_addr, "gpr_b_addr": gpr_b_addr, "gpr_out_addr": gpr_out_addr,
            "gpr_c_addr": gpr_c_addr, "gpr_scale_addr": gpr_scale_addr,
        })
        for _nm, _rg in (("gpr_a_addr", gpr_a_addr), ("gpr_b_addr", gpr_b_addr), ("gpr_out_addr", gpr_out_addr),
                         ("gpr_c_addr", gpr_c_addr), ("gpr_scale_addr", gpr_scale_addr)):
            if _rg is not None and _rg in (gpr_K_reg, gpr_N_reg):
                raise ValueError(f"matmat_mul_core_dynamic: {_nm}={_rg} collides with gpr_K_reg/gpr_N_reg")
        if gpr_c_addr is not None and not bias_enable:
            raise ValueError("matmat_mul_core_dynamic: gpr_c_addr given but no bias (C_DRAM_ADDR is None)")
        if gpr_scale_addr is not None and not is_B_quantized:
            raise ValueError("matmat_mul_core_dynamic: gpr_scale_addr given but is_B_quantized=False")
        if gpr_out_row_stride_reg is not None:
            # A full_matrix bias is indexed with the SAME rows_done*N + cols_done arithmetic
            # as the output, but off its own N -- an N-shard would need a second stride for
            # it. Nothing needs that yet, so refuse rather than mis-stride the bias.
            if bias_enable and bias_mode == "full_matrix":
                raise ValueError("matmat_mul_core_dynamic: gpr_out_row_stride_reg with a "
                                 "full_matrix bias is unsupported (the bias needs its own stride)")
            if gpr_out_row_stride_reg in (gpr_K_reg, gpr_N_reg, gpr_M_reg):
                raise ValueError(f"matmat_mul_core_dynamic: gpr_out_row_stride_reg="
                                 f"{gpr_out_row_stride_reg} collides with a dimension GPR")

        def _seed_cursor(cursor_reg, lit_base_w, gpr_base):
            # cursor = GPR base (copy, preserving the caller's reg) or the compile-time literal.
            if gpr_base is not None:
                self.generate_instruction_add_imm(src_reg_idx=gpr_base, immediate_value=0, dst_reg_idx=cursor_reg)
            else:
                self.generate_instruction_add_set(cursor_reg, lit_base_w)

        def _off_plus_base(off_reg, lit_base_w, gpr_base, dst_reg):
            # dst = off_reg + (GPR base or literal base). off_reg holds the per-tile word offset.
            if gpr_base is not None:
                self.generate_instruction_add_reg(dst_reg, off_reg, gpr_base)
            else:
                self.generate_instruction_add_imm(src_reg_idx=off_reg, immediate_value=lit_base_w, dst_reg_idx=dst_reg)

        # Strided writeback: one DMA per (M-tile, N-strip) whose DRAM row stride (N*2) is sourced from
        # a GPR at runtime (RTL stride-jump override), replacing the m_take per-row DMA loop. Requires
        # every n_take to be a multiple of UE_VECTOR_SIZE so the m_take output rows are contiguous in URAM (the
        # strided DMA reads URAM contiguously and writes DRAM in strided rows). That holds on the main
        # column-strip path; the sub-64 fallback (K large enough that a 64-wide strip overflows the
        # eff_z field) produces N_chunk=32 padded URAM lines and must keep per-row writeback.
        # With runtime K, compile-time K is only a template — e.g. template K=64 enables
        # strided WB while runtime K=6912 forces N_chunk=32 — so disable strided WB whenever K is
        # runtime-overridden. Runtime N can likewise leave a padded final strip even if the
        # template N is 64-aligned. The wrapper preserves whether BOTH dimensions were literal
        # before allocating their mandatory GPRs; the presence of a GPR alone cannot tell us.
        # A caller-supplied output stride is also runtime: its byte jump might be word-aligned
        # but not AXI-beat-aligned (e.g. 68 BF16 elements = 136 bytes), requiring per-row DMA.
        # The default N*2 byte jump must fit its 21-bit PBI field without truncation.
        max_z_rows = ue_dot_z_rows()
        # One full strip consumes lanes * (K / lanes) SRAM rows.
        full_vector_strips = _static_k_n and N % UE_VECTOR_SIZE == 0 and K <= max_z_rows
        use_strided_wb = (
            (not write_back_disable)
            and full_vector_strips
            and (gpr_out_row_stride_reg is None)
            and (N * bytes_per_element <= UE_STRIDE_JUMP_MAX_BYTES)
        )

        # Strided column write-back: N/W strips of exactly W columns, strip s written at column s*P.
        tile_cols = strip_cols
        if (strip_cols is None) != (strip_out_stride is None):
            raise ValueError("matmat_mul_core_dynamic: strip_cols and strip_out_stride go together")
        if strip_cols is not None:
            if gpr_out_row_stride_reg is None:
                raise ValueError("matmat_mul_core_dynamic: strip write-back needs gpr_out_row_stride_reg "
                                 "(elements per output row = (N/strip_cols)*strip_out_stride)")
            if softmax_enable or (bias_enable and bias_mode == "full_matrix"):
                raise ValueError("matmat_mul_core_dynamic: strip write-back supports neither softmax "
                                 "nor a full_matrix bias")
            if strip_cols <= 0 or strip_cols % 2 or N % strip_cols:
                raise ValueError(f"matmat_mul_core_dynamic: N={N} must be a multiple of an even "
                                 f"strip_cols={strip_cols}")
            if strip_out_stride < strip_cols or strip_out_stride % 4:
                raise ValueError(f"matmat_mul_core_dynamic: strip_out_stride={strip_out_stride} must be "
                                 f">= strip_cols and a multiple of 4 elements (8-byte DRAM words)")
            if K <= 0:
                raise ValueError("strip write-back requires a positive K")
            max_cols = max_z_rows // (K // UE_VECTOR_SIZE)
            if strip_cols > max_cols:
                # Each logical head can use several packed B tiles. Dividing
                # the head evenly keeps both weight and output offsets exact.
                tile_cols = next((width for width in range(max_cols // 4 * 4, 0, -4)
                                  if strip_cols % width == 0), None)
                if tile_cols is None:
                    raise ValueError(f"K={K} leaves no word-aligned tile for strip_cols={strip_cols}")
            _strip_rows_aligned = (tile_cols + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE * UE_VECTOR_SIZE
            if tile_cols % UE_VECTOR_SIZE:
                use_strided_wb = False        # partial-vector strips: per-row contiguous write-back (rows are padded)

        A_BASE_W = A_DRAM_ADDR >> 3            # DRAM word addresses (byte >> 3, PBI DRAM_ADDR format)
        B_BASE_W = B_DRAM_ADDR >> 3
        OUT_BASE_W = OUTPUT_DRAM_ADDR >> 3
        C_BASE_W = (C_DRAM_ADDR >> 3) if bias_enable else 0   # broadcast_N bias vector base
        SCALE_BASE_W = (SCALE_DRAM_ADDR >> 3) if is_B_quantized else 0

        # ----------------------------------------------------------------------
        # Register allocation. The ISA register file holds 63 GPRs (1..63); callers keep
        # gpr_M/K/N allocated for the whole program. Running DRAM cursors (A/B/output) and
        # precomputed strip strides avoid recomputing addresses each tile/strip/row (see
        # optimize_dynamic.md opts 1–4). softmax row_idx and full_matrix N/4 row stride
        # get dedicated registers so both bias modes work with softmax.
        # N and M totals are aliased onto the caller's gpr regs when provided (read-only).
        # ----------------------------------------------------------------------
        # Quarter-depth banks can use eight-column strips for large K.
        # Both buses support the resulting sub-beat output writes.
        min_strip = 8 if URAM_ROWS <= engine_config.URAM_HW_ROWS // 4 else 16
        max_k_rows = max_z_rows // max(min_strip, tile_cols or 0)
        if K // UE_VECTOR_SIZE > max_k_rows:
            raise ValueError(
                "matmat_mul_core_dynamic: K is too large for a nonzero "
                f"{min_strip}-column strip (K={K}); use quantized_matmat_core "
                "for quantized weights"
            )

        _alloc_list = []
        def _alloc():
            r = self.alloc_isa_reg()
            _alloc_list.append(r)
            return r

        K_rows_reg    = _alloc()  # K // lanes (URAM row count for one A/B vector)
        N_chunk_reg   = _alloc()  # column strip width (elements)
        M_chunk_reg   = _alloc()  # rows per M tile (URAM cap)
        gpr_M_counter = _alloc()  # remaining M rows
        m_take_reg    = _alloc()  # min(remaining, M_chunk); reused as inner loop counter
        N_counter_reg = _alloc()  # remaining N columns
        n_take_reg    = _alloc()  # min(remaining, N_chunk)
        s1 = _alloc()             # scratch / cursor (reused per phase)
        s2 = _alloc()             # scratch / cursor
        s3 = _alloc()             # scratch / increment
        s4 = _alloc()             # n_take_rows / N_chunks increment (survives a phase)
        a_dram_reg    = _alloc()  # running A tile DRAM word cursor
        b_dram_reg    = _alloc()  # running B strip DRAM word cursor (BF16 or quantized B data)
        scale_dram_reg = _alloc() if is_B_quantized else None  # running scale DRAM word cursor
        rows_done_reg = _alloc()  # M rows completed before current M-tile
        m_tile_rows_reg = _alloc()  # m_take for current M-tile (survives dot/wb inner loops)
        k_strip_word_stride_reg = _alloc()  # K_rows << 4 (B/A word advance per N/A row)
        n_row_words_reg = _alloc()  # N >> 2 (output row word stride; also full_matrix bias)
        n_stride_bytes_reg = _alloc() if use_strided_wb else None  # N*2 (DRAM row stride for strided wb)
        bias_full_row_reg = _alloc() if (bias_enable and bias_mode == "full_matrix") else None
        row_idx_reg = _alloc() if softmax_enable else None
        out_col_reg = _alloc() if strip_cols is not None else None  # output column of the current strip
        N_reg = gpr_N_reg        # caller-owned read-only alias
        M_total_reg = gpr_M_reg  # caller-owned read-only alias

        def _emit_out_col(dst):
            """dst = first output column of the current strip."""
            if strip_cols is None:                     # strips are back to back: cols_done
                self.generate_instruction_reg_sub(dst, N_reg, N_counter_reg)
            else:                                      # strip s lives at column s * strip_out_stride
                self.generate_instruction_add_imm(src_reg_idx=out_col_reg, immediate_value=0, dst_reg_idx=dst)

        program_dram_start_addr = self.get_program_dram_addr()

        # ===== Phase 1: startup tiling arithmetic =============================
        self.generate_instruction_shr(K_rows_reg, gpr_K_reg, UE_VECTOR_SHIFT)         # K_rows = K >> UE_VECTOR_SHIFT

        # s1 = K (elements) = K_rows << UE_VECTOR_SHIFT
        self.generate_instruction_shl(s1, K_rows_reg, UE_VECTOR_SHIFT)

        # The wrapper can prove K/N constant when it owns both seeded GPRs.
        # Preserve the guard for caller-owned dimensions and for partial output
        # rows whose runtime M could turn an allowed single row into bad strides.
        dimensions_proven = _static_k_n and (
            write_back_disable or N % (ISA_DRAM_ALIGN_BYTES // bytes_per_element) == 0)
        if not dimensions_proven:
            # Runtime K can differ from the compile-time hint. Halt before issuing
            # DMA if it is zero, not vector-aligned, or leaves no AXI-aligned strip.
            self.generate_instruction_add_set(s2, max_k_rows)
            self.generate_instruction_reg_min(s3, K_rows_reg, s2)
            self.generate_instruction_reg_sub(s2, K_rows_reg, s3)
            self.generate_instruction_reg_sub(s3, gpr_K_reg, s1)
            self.generate_instruction_add_reg(s2, s2, s3)
            self.generate_instruction_add_set(s3, 1)
            self.generate_instruction_reg_min(s4, K_rows_reg, s3)
            self.generate_instruction_reg_sub(s3, s3, s4)
            self.generate_instruction_add_reg(s2, s2, s3)
            # SRAM-only argmax reductions retain the true, unpadded vocabulary length.
            if not write_back_disable:
                self.generate_instruction_shr(s3, N_reg, 2)
                self.generate_instruction_shl(s3, s3, 2)
                self.generate_instruction_reg_sub(s3, N_reg, s3)
                # A single output row may end with a partial beat. Repeated rows
                # require an 8-byte-aligned stride for each subsequent ISA DMA address.
                self.generate_instruction_add_set(s4, 1)
                self.generate_instruction_reg_sub(s4, M_total_reg, s4)
                self.generate_instruction_mul32_reg(s3, s3, s4)
                self.generate_instruction_add_reg(s2, s2, s3)
            self.generate_instruction_add_set(s3, 1)
            self.generate_instruction_reg_min(s4, N_reg, s3)
            self.generate_instruction_reg_sub(s3, s3, s4)
            self.generate_instruction_add_reg(s2, s2, s3)
            valid_dimensions_patch = self._emit_forward_skip_jz(s2, program_dram_start_addr)
            self.generate_instruction_halt()
            valid_dimensions_patch()

        # ---- runtime no-chunk fast path (skips the 3 startup divides for small problems) ----
        # When the whole problem fits one URAM tile + one column strip, the column-strip search
        # (two 32-cycle div_reg) and the M_chunk divide are pure overhead: N_chunk would clamp to N
        # and M_chunk would exceed M (single tile). A cheap feasibility test (mul + min + sub, no
        # divide) detects that case at runtime and a forward conditional jump skips the divide block,
        # leaving N_chunk = N and M_chunk = M (identical single-tile execution to the divide path).
        # Restricted to plain matmul: softmax needs the fmax-row cap and quantized-B a different B
        # layout, so those always take the divide path (this branch is not emitted for them).
        nochunk_eligible = not softmax_enable and not is_B_quantized and strip_cols is None
        nochunk_patch = None
        if nochunk_eligible:
            # n_ceil = ceil(N/lanes)*lanes (URAM output rows are vector-padded); total_A = M*(K + n_ceil).
            self.generate_instruction_add_imm(src_reg_idx=N_reg, immediate_value=UE_VECTOR_SIZE - 1, dst_reg_idx=s2)
            self.generate_instruction_shr(s2, s2, UE_VECTOR_SHIFT)
            self.generate_instruction_shl(s2, s2, UE_VECTOR_SHIFT)                       # n_ceil
            self.generate_instruction_add_reg(s2, s1, s2)                  # K + n_ceil
            self.generate_instruction_mul32_reg(s2, M_total_reg, s2)       # total_A = M*(K+n_ceil)
            self.generate_instruction_add_set(s3, URAM_FULL_ELEMENTS)
            self.generate_instruction_reg_min(s4, s2, s3)                  # min(total_A, URAM_FULL)
            self.generate_instruction_reg_sub(s2, s2, s4)                  # over_A (>0 iff A tile too big)
            self.generate_instruction_mul32_reg(s3, N_reg, K_rows_reg)     # eff_z need = N*K_rows
            self.generate_instruction_add_set(s4, max_z_rows)
            self.generate_instruction_reg_min(s4, s3, s4)
            self.generate_instruction_reg_sub(s3, s3, s4)                  # over_Z (>0 iff eff_z field overflows)
            self.generate_instruction_add_reg(s2, s2, s3)                  # needs_chunk = over_A + over_Z (0 => fits)
            # optimistic single-tile values (overwritten by the divide block when needs_chunk != 0)
            self.generate_instruction_add_imm(src_reg_idx=N_reg, immediate_value=0, dst_reg_idx=N_chunk_reg)
            self.generate_instruction_add_imm(src_reg_idx=M_total_reg, immediate_value=0, dst_reg_idx=M_chunk_reg)
            nochunk_patch = self._emit_forward_skip_jz(s2, program_dram_start_addr)

        # N_chunk = floor(URAM_NEAR_FULL / K) rounded down to a multiple of UE_VECTOR_SIZE,
        # then capped so N_chunk * K_rows <= 4095 (URAM_ROW_SIZE_Z is a 12-bit field).
        # hw_max = floor(4095 / K_rows) aligned down to a vector multiple.
        self.generate_instruction_add_set(s2, max_z_rows * UE_VECTOR_SIZE)
        self.generate_instruction_div_reg(s2, s2, s1)          # floor(URAM_NEAR_FULL / K)
        self.generate_instruction_shr(N_chunk_reg, s2, UE_VECTOR_SHIFT)
        self.generate_instruction_shl(N_chunk_reg, N_chunk_reg, UE_VECTOR_SHIFT)
        self.generate_instruction_add_set(s2, max_z_rows)
        self.generate_instruction_div_reg(s2, s2, K_rows_reg)  # floor(4095 / K_rows)
        self.generate_instruction_shr(s2, s2, UE_VECTOR_SHIFT)
        self.generate_instruction_shl(s2, s2, UE_VECTOR_SHIFT)               # hw_max (vector-aligned)
        self.generate_instruction_reg_min(N_chunk_reg, N_chunk_reg, s2)
        # If a full vector strip cannot fit, use a power-of-two partial
        # strip (64, 32 or 16 columns). A 16-column result remains legal on
        # AXI512 because the master supports mid-beat writes (#1185).
        # Both fallback bodies have even length. Place the jump in the second
        # half of a fetch beat so its destination is aligned on both profiles.
        if self.capture_count % 2 == 0:
            self.generate_instruction_nop()
        fallback_skip_idx = self.capture_count
        self.generate_instruction_jump_abs_jnz(0, N_chunk_reg)
        self.generate_instruction_add_set(s2, max_z_rows)
        self.generate_instruction_div_reg(s2, s2, K_rows_reg)
        self.generate_instruction_add_set(N_chunk_reg, UE_VECTOR_SIZE // 2)
        self.generate_instruction_reg_min(N_chunk_reg, N_chunk_reg, s2)
        if min_strip == 8:
            # Quarter-size banks can fit K=8192 in eight columns. Keep the
            # result a power of two so every strip begins on a DRAM word.
            self.generate_instruction_add_set(s3, 1)
            self.generate_instruction_add_set(s4, min_strip)
            for shift in range(4, UE_VECTOR_SHIFT):
                self.generate_instruction_shr(s2, N_chunk_reg, shift)
                self.generate_instruction_reg_min(s2, s2, s3)
                self.generate_instruction_shl(s2, s2, shift - 1)
                self.generate_instruction_add_reg(s4, s4, s2)
            self.generate_instruction_add_reg(N_chunk_reg, s4, REGFILE_R0_ZERO)
            if self.capture_count % 2:
                self.generate_instruction_nop()
        elif UE_VECTOR_SIZE == LEGACY_VECTOR_SIZE:
            # The narrow engine supports 16- and 32-column partial strips.
            self.generate_instruction_shr(N_chunk_reg, N_chunk_reg, 4)
            self.generate_instruction_shl(N_chunk_reg, N_chunk_reg, 4)
        else:
            # For a capacity in [16,64], 16 + 16*(capacity>=32) +
            # 32*(capacity>=64) chooses the largest fitting power of two.
            self.generate_instruction_shr(s2, N_chunk_reg, 5)
            self.generate_instruction_add_set(s3, 1)
            self.generate_instruction_reg_min(s2, s2, s3)
            self.generate_instruction_shl(s2, s2, 4)
            self.generate_instruction_shr(s3, N_chunk_reg, 6)
            self.generate_instruction_shl(s3, s3, 5)
            self.generate_instruction_add_reg(N_chunk_reg, s2, s3)
            self.generate_instruction_add_imm(N_chunk_reg, 16, N_chunk_reg)
        self._patch_jump_immediate(fallback_skip_idx, ue_35bit_addr_shifter(
            program_dram_start_addr + self.capture_count * INSTRUCTION_SIZE_BYTES))
        # cap at N (shared between main path and partial-vector fallback)
        self.generate_instruction_reg_min(N_chunk_reg, N_reg, N_chunk_reg)
        if strip_cols is not None:
            # Size the M tile for ONE strip: its URAM output rows are padded to vector width.
            self.generate_instruction_add_set(N_chunk_reg, _strip_rows_aligned)

        # Strip output uses an explicitly padded width above. Fixed full-vector
        # tiles also have no row padding, preserving their original program.
        if strip_cols is not None or full_vector_strips:
            self.generate_instruction_add_reg(s2, s1, N_chunk_reg)
        elif _static_k_n and (K > max_z_rows or N <= UE_VECTOR_SIZE):
            # Every strip fits in a single padded output row.
            self.generate_instruction_add_imm(s1, UE_VECTOR_SIZE, s2)
        else:
            self.generate_instruction_add_imm(N_chunk_reg, UE_VECTOR_SIZE - 1, s2)
            self.generate_instruction_shr(s2, s2, UE_VECTOR_SHIFT)
            self.generate_instruction_shl(s2, s2, UE_VECTOR_SHIFT)
            self.generate_instruction_add_reg(s2, s1, s2)
        self.generate_instruction_add_set(s3, URAM_FULL_ELEMENTS)
        self.generate_instruction_div_reg(M_chunk_reg, s3, s2)
        if softmax_enable:
            # cap by fmax-table rows and by one-softmax-slab-fits-URAM (URAM_NEAR_FULL // N)
            self.generate_instruction_add_set(s2, UE_FMAX_CONTEXT_SIZE)
            self.generate_instruction_reg_min(M_chunk_reg, M_chunk_reg, s2)
            self.generate_instruction_add_set(s2, URAM_NEAR_FULL_ELEMENTS)
            self.generate_instruction_div_reg(s2, s2, N_reg)
            self.generate_instruction_reg_min(M_chunk_reg, M_chunk_reg, s2)

        # No-chunk fast path rejoins here (its forward JZ skipped the divide block above).
        if nochunk_patch is not None:
            nochunk_patch()
        if strip_cols is not None:
            # Strip width is exactly one head. (After the M_chunk divide above, which used the padded width.)
            self.generate_instruction_add_set(N_chunk_reg, tile_cols)

        # Seed M counter and first m_take.
        self.generate_instruction_add_imm(src_reg_idx=M_total_reg, immediate_value=0, dst_reg_idx=gpr_M_counter)
        self.generate_instruction_reg_min(m_take_reg, gpr_M_counter, M_chunk_reg)

        # Precompute strip/row strides used throughout the loop body.
        self.generate_instruction_shl(k_strip_word_stride_reg, K_rows_reg, UE_VECTOR_SHIFT - 2)  # K/4 words per matrix row
        # OUTPUT ROW STRIDE. Normally N -- the output IS the whole [M, N] result, so
        # consecutive rows are N apart. An N-SHARD computes columns [n0, n0+N) of a WIDER
        # output, whose rows are still N_full apart: pass gpr_out_row_stride_reg (in
        # ELEMENTS) to say so. Every stride derived from it must follow, and there are
        # three -- the per-row word advance, the strided-writeback STRIDE_JUMP, and the
        # rows_done term of each tile's DRAM offset. Get one wrong and rows 1..M-1 land on
        # top of each other's columns: finite garbage, not a hang, and invisible at M=1.
        # The bias's own row stride is NOT affected -- it keeps N_reg -- which is why a
        # full_matrix bias is rejected alongside this (see the guard above).
        _out_stride_reg = N_reg if gpr_out_row_stride_reg is None else gpr_out_row_stride_reg
        self.generate_instruction_shr(n_row_words_reg, _out_stride_reg, 2)     # stride/4 words per output row
        if use_strided_wb:
            self.generate_instruction_shl(n_stride_bytes_reg, _out_stride_reg, 1)  # stride*2 bytes

        # Running DRAM cursors (word addresses) — seeded from GPR base or literal.
        _seed_cursor(a_dram_reg, A_BASE_W, gpr_a_addr)
        _seed_cursor(b_dram_reg, B_BASE_W, gpr_b_addr)
        if is_B_quantized:
            _seed_cursor(scale_dram_reg, SCALE_BASE_W, gpr_scale_addr)

        # ===== Phase 2: PBI pointer inits (outside all loops) ================
        ptr_A   = self.alloc_inst_ptr()
        ptr_dot = self.alloc_inst_ptr()
        ptr_wb  = self.alloc_inst_ptr()
        self.generate_instruction_pbi_init(dram_shared_addr=A_DRAM_ADDR, inst_pointer_idx=ptr_A)
        if is_B_quantized:
            ptr_scale   = self.alloc_inst_ptr()
            ptr_B_quant = self.alloc_inst_ptr()
            self.generate_instruction_pbi_init(dram_shared_addr=SCALE_DRAM_ADDR, inst_pointer_idx=ptr_scale)
            self.generate_instruction_pbi_init(dram_shared_addr=B_DRAM_ADDR, uram_wb_addr=0, inst_pointer_idx=ptr_B_quant)
        else:
            ptr_B = self.alloc_inst_ptr()
            self.generate_instruction_pbi_init(dram_shared_addr=B_DRAM_ADDR, uram_b_start_addr=0, inst_pointer_idx=ptr_B)
        self.generate_instruction_pbi_init(dram_shared_addr=0, inst_pointer_idx=ptr_dot)
        self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, inst_pointer_idx=ptr_wb)
        if use_strided_wb:
            # Field 11 (stride_jump) = N*2 bytes — set once here; used by the strided writeback DMA.
            self.generate_instruction_pbi_inc(general_reg_src=n_stride_bytes_reg, pbi_field_select=PBI_FIELD.STRIDE_JUMP, inst_pointer_idx=ptr_wb)
        ptr_bias = None
        ptr_bias_full = None
        if bias_enable:
            if bias_mode == "broadcast_N":
                ptr_bias = self.alloc_inst_ptr()
                self.generate_instruction_pbi_init(dram_shared_addr=C_DRAM_ADDR, inst_pointer_idx=ptr_bias)
            else:  # full_matrix: per-row load inside the dot loop
                ptr_bias_full = self.alloc_inst_ptr()
                self.generate_instruction_pbi_init(dram_shared_addr=C_DRAM_ADDR, inst_pointer_idx=ptr_bias_full)
        if softmax_enable:
            ptr_sm_reload = self.alloc_inst_ptr()
            ptr_sm_exp    = self.alloc_inst_ptr()
            ptr_sm_mul    = self.alloc_inst_ptr()
            ptr_sm_wb     = self.alloc_inst_ptr()
            self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, inst_pointer_idx=ptr_sm_reload)
            self.generate_instruction_pbi_init(
                dram_shared_addr=0, lalu_scalar=self.float_to_bf19(1.0),
                inst_pointer_idx=ptr_sm_exp)
            self.generate_instruction_pbi_init(
                dram_shared_addr=0, uram_wb_addr=0,
                inst_pointer_idx=ptr_sm_mul)
            self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, inst_pointer_idx=ptr_sm_wb)

        # ===== Phase 3: M while-loop body ===================================
        # Absolute jump re-anchors the i-cache so all relative backward jumps in the
        # loop body are within 512 slots of a known unconditional anchor.
        # TODO(perf): drop this anchor when the program already fits one i-cache
        # line. INST_LINE_WORDS is 16384/32 = 512 and this program is ~146
        # instructions, so the caller's absolute jump into the body already left
        # every RELA_JNZ target resident -- the anchor then buys nothing and costs
        # a full line refetch (624 cycles measured in the 128x512x512 trace). It
        # jumps to the very next instruction, so it does not even need to become
        # relative; gate emission on (instructions since the last anchor) <
        # INST_LINE_WORDS and keep it only for programs that overflow a line.
        # NOTE: matmat_mul_two_cores has the same anchor; fix both together.
        _prog_base = self.get_program_dram_addr()
        self.generate_instruction_jump_abs(
            ue_35bit_addr_shifter(_prog_base + (self.capture_count + 1) * INSTRUCTION_SIZE_BYTES)
        )
        body_start_inst_cnt = self.capture_count

        # ---- rows_done and m_take for this M-tile ----
        self.generate_instruction_reg_sub(rows_done_reg, M_total_reg, gpr_M_counter)
        self.generate_instruction_reg_min(m_take_reg, gpr_M_counter, M_chunk_reg)
        self.generate_instruction_add_imm(src_reg_idx=m_take_reg, immediate_value=0, dst_reg_idx=m_tile_rows_reg)

        # ---- A-tile load (m_take * K * 2 bytes) -> URAM_A row 0 ----
        self.generate_instruction_pbi_inc(general_reg_src=a_dram_reg, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_A)
        # DMA_LENGTH = (m_take * K_rows) << UE_ROW_BYTE_SHIFT  (== m_take*K*2 bytes).
        self.generate_instruction_mul32_shl_reg(s2, m_tile_rows_reg, K_rows_reg, UE_ROW_BYTE_SHIFT)
        self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_A)
        self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=0, element_size=0,
                                        memcpy_length_bytes=0, inst_pointer_idx=ptr_A)
        # Advance A cursor by m_take rows (m_take * K/4 words).
        self.generate_instruction_mul32_reg(s1, m_tile_rows_reg, k_strip_word_stride_reg)
        self.generate_instruction_add_reg(a_dram_reg, a_dram_reg, s1)

        # clear all fmax contexts for this M tile, set dot uram_length = K_rows
        self.generate_instruction_clear_fmax( formats=formats)
        self.generate_instruction_pbi_inc(general_reg_src=K_rows_reg, pbi_field_select=PBI_FIELD.URAM_ROW_SIZE, inst_pointer_idx=ptr_dot)

        # ---- N while-loop init (reset each M tile) ----
        _seed_cursor(b_dram_reg, B_BASE_W, gpr_b_addr)
        if is_B_quantized:
            _seed_cursor(scale_dram_reg, SCALE_BASE_W, gpr_scale_addr)
        if strip_cols is not None:
            # NOTE: keep this BEFORE the two instructions below. The N loop's backward jump lands one
            # instruction before n_body_start (n_loop_sz is computed without an add_dec in between), so
            # the instruction right before the body is re-executed every strip and must be idempotent
            # (reg_min is; resetting out_col_reg here would send every strip to column 0).
            self.generate_instruction_add_set(out_col_reg, 0)
        self.generate_instruction_add_imm(src_reg_idx=N_reg, immediate_value=0, dst_reg_idx=N_counter_reg)
        self.generate_instruction_reg_min(n_take_reg, N_counter_reg, N_chunk_reg)

        n_body_start = self.capture_count

        # ---- B-strip load -> URAM_B row 0 ----
        if is_B_quantized:
            b_quant_dma_shift  = ue_weight_bytes(UE_VECTOR_SIZE, data_type).bit_length() - 1  # bytes per configured packed vector
            b_quant_word_shift = b_quant_dma_shift - 3  # IF4: *4W; IF8: *8W per block
            # 1. Load scale (n_take * K_rows blocks, 2 bytes each) -> BRAM
            self.generate_instruction_pbi_inc(general_reg_src=scale_dram_reg, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_scale)
            self.generate_instruction_mul32_shl_reg(s2, n_take_reg, K_rows_reg, 1)  # n_take * K_rows * 2 bytes
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_scale)
            self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BRAM.value, 0, 0, inst_pointer_idx=ptr_scale)
            # 2. Dequantize quantized B (n_take * K_rows blocks) -> URAM_B
            self.generate_instruction_pbi_inc(general_reg_src=b_dram_reg, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_B_quant)
            self.generate_instruction_mul32_shl_reg(s2, n_take_reg, K_rows_reg, b_quant_dma_shift)  # DMA_LENGTH in bytes
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_B_quant)
            self.generate_instruction_mul32_reg(s2, n_take_reg, K_rows_reg)  # recompute for uram/output size
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_ROW_SIZE, inst_pointer_idx=ptr_B_quant)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.OUTPUT_SIZE, inst_pointer_idx=ptr_B_quant)
            self.ue_arithmetic_op(
                broadcast_mode=0, max_clear_en=0, stride_z=1, lalu_a=0, lalu_b=0,
                lalu_mode=LALU_MODE.BYPASS.value, scalar=0,
                uram_section=URAM_SECTION.URAM_B.value, uram_dst_addr=0, uram_wb_addr=0,
                uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                mode=UE_MODE.DEQUANTIZE, data_type=data_type.value,
                uram_a_start_addr=0, uram_b_start_addr=0, uram_length=0, dma_start_addr=0,
                dma_length=0, output_size=0, inst_pointer_idx=ptr_B_quant, formats=formats.with_formats(output=formats.b))
            # Advance scale cursor: n_take * K_rows * 2 bytes / 8 = n_take * K_rows / 4 words
            self.generate_instruction_mul32_shr_reg(s1, n_take_reg, K_rows_reg, 2)
            self.generate_instruction_add_reg(scale_dram_reg, scale_dram_reg, s1)
            # Advance B_quant cursor: the packed byte count for n_take vectors, converted to 8-byte words
            self.generate_instruction_mul32_shl_reg(s1, n_take_reg, K_rows_reg, b_quant_word_shift)
            self.generate_instruction_add_reg(b_dram_reg, b_dram_reg, s1)
        else:
            # BF16 B: n_take * K * 2 bytes -> URAM_B
            self.generate_instruction_pbi_inc(general_reg_src=b_dram_reg, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_B)
            self.generate_instruction_mul32_shl_reg(s2, n_take_reg, K_rows_reg, UE_ROW_BYTE_SHIFT)   # n_take*K*2 bytes
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_B)
            self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.URAM.value, 0, URAM_SECTION.URAM_B, inst_pointer_idx=ptr_B)
            # Advance B cursor by n_take matrix rows (n_take * K/4 words).
            self.generate_instruction_mul32_reg(s1, n_take_reg, k_strip_word_stride_reg)
            self.generate_instruction_add_reg(b_dram_reg, b_dram_reg, s1)

        # ---- dot-product setup ----
        self.generate_instruction_pbi_inc(general_reg_src=n_take_reg, pbi_field_select=PBI_FIELD.OUTPUT_SIZE, inst_pointer_idx=ptr_dot)
        self.generate_instruction_mul32_reg(s1, n_take_reg, K_rows_reg)
        self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.URAM_ROW_SIZE_Z, inst_pointer_idx=ptr_dot)
        # ---- bias load per N-strip ----
        if bias_enable and bias_mode == "broadcast_N":
            # One load of bias[cols_done .. cols_done+n_take) shared across all m_take rows.
            # bias word addr = C_BASE_W + cols_done >> 2; cols_done = N - N_counter.
            self.generate_instruction_reg_sub(s1, N_reg, N_counter_reg)     # cols_done
            self.generate_instruction_shr(s1, s1, 2)                        # cols_done*2>>3 -> words
            _off_plus_base(s1, C_BASE_W, gpr_c_addr, s1)
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_bias)
            self.generate_instruction_shl(s1, n_take_reg, 1)                # n_take*2 bytes
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_bias)
            self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BIAS_BRAM.value, 0, 0, inst_pointer_idx=ptr_bias)
        elif bias_enable and bias_mode == "full_matrix":
            # bias_full_row_reg = C_BASE_W + (rows_done*N + cols_done) >> 2
            self.generate_instruction_mul32_reg(s1, rows_done_reg, N_reg)
            self.generate_instruction_reg_sub(s2, N_reg, N_counter_reg)         # cols_done
            self.generate_instruction_add_reg(s1, s1, s2)
            self.generate_instruction_shr(s1, s1, 2)
            _off_plus_base(s1, C_BASE_W, gpr_c_addr, bias_full_row_reg)
            # DMA_LENGTH is constant per strip (n_take*2 bytes); set once, reused each M-row.
            self.generate_instruction_shl(s1, n_take_reg, 1)                    # n_take*2 bytes
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_bias_full)
        # n_take_rows = ceil(n_take / lanes) = (n_take + lanes - 1) >> UE_VECTOR_SHIFT  (unifies main + aligned path)
        self.generate_instruction_add_imm(src_reg_idx=n_take_reg, immediate_value=UE_VECTOR_SIZE - 1, dst_reg_idx=s4)
        self.generate_instruction_shr(s4, s4, UE_VECTOR_SHIFT)
        # URAM cursors: A row 0 of tile; output base = M_chunk * K_rows (constant across tiles)
        self.generate_instruction_add_set(s2, 0)                # uram_a_cur
        self.generate_instruction_mul32_reg(s3, M_chunk_reg, K_rows_reg)   # uram_wb_cur (base)
        if softmax_enable:
            self.generate_instruction_add_set(row_idx_reg, 0)            # row_idx (fmax context)

        # ---- M-row dot-product loop (counter = m_take_reg, re-derived after) ----
        dot_body = self.capture_count
        self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Y, inst_pointer_idx=ptr_dot)
        self.generate_instruction_pbi_inc(general_reg_src=s3, pbi_field_select=PBI_FIELD.URAM_WRITEB_ADDR, inst_pointer_idx=ptr_dot)
        if softmax_enable:
            self.generate_instruction_pbi_inc(general_reg_src=row_idx_reg, pbi_field_select=PBI_FIELD.FMX_CONTEXT, inst_pointer_idx=ptr_dot)
        if bias_enable and bias_mode == "full_matrix":
            # Load this M-row's bias slice [cols_done .. cols_done+n_take) into bias BRAM.
            self.generate_instruction_pbi_inc(general_reg_src=bias_full_row_reg, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_bias_full)
            self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BIAS_BRAM.value, 0, 0, inst_pointer_idx=ptr_bias_full)
        self.ue_arithmetic_op(
            broadcast_mode=0, max_clear_en=0, stride_z=1, lalu_a=lalu_a, lalu_b=lalu_b, lalu_mode=lalu_mode.value,
            scalar=0, uram_section=URAM_SECTION.URAM_A.value, uram_dst_addr=0, uram_wb_addr=0,
            uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value, mode=UE_MODE.BF16_DOT_PRODUCT,
            data_type=0,
            uram_a_start_addr=0, uram_b_start_addr=0, uram_length=0, dma_start_addr=0, dma_length=0,
            output_size=0, bias_adder_en=(1 if bias_enable else 0), fmax_context_addr=0, inst_pointer_idx=ptr_dot, formats=formats)
        self.generate_instruction_add_reg(s2, s2, K_rows_reg)   # uram_a_cur += K_rows
        self.generate_instruction_add_reg(s3, s3, s4)           # uram_wb_cur += n_take_rows
        if bias_enable and bias_mode == "full_matrix":
            self.generate_instruction_add_reg(bias_full_row_reg, bias_full_row_reg, n_row_words_reg)
        if softmax_enable:
            self.generate_instruction_add_inc(row_idx_reg)               # row_idx++
        dot_loop_sz = self.capture_count - dot_body + 2
        self.generate_instruction_add_dec(m_take_reg)
        self.generate_instruction_jump_rela_jnz(dot_loop_sz, m_take_reg)
        self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)

        # ---- writeback (URAM_A -> DRAM) ----
        if use_strided_wb:
            # One strided DMA for the whole m_take x n_take tile: the m_take rows are contiguous in
            # URAM (uram_wb cursor stepped by n_take_rows == n_take/lanes per row) and map to DRAM rows
            # n_take wide at row stride N. chunk bytes = n_take*2 (OUTPUT_SIZE), total = m_take*n_take*2
            # (DMA_LENGTH), DRAM row stride = N*2 sourced from n_stride_bytes_reg at runtime. Replaces
            # the per-row DMA loop (one DMA per M-row) -- the dominant fixed cost on small/skinny shapes.
            self.generate_instruction_mul32_shl_reg(s1, m_take_reg, n_take_reg, 1)   # m_take*n_take*2 (total)
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_wb)
            self.generate_instruction_shl(s2, n_take_reg, 1)                          # n_take*2 (chunk bytes)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.OUTPUT_SIZE, inst_pointer_idx=ptr_wb)
            self.generate_instruction_mul32_reg(s1, rows_done_reg, _out_stride_reg)
            _emit_out_col(s2)                                                         # output column of this strip
            self.generate_instruction_add_reg(s1, s1, s2)
            self.generate_instruction_shr(s1, s1, 2)                                  # (rows_done*N+cols_done) words
            _off_plus_base(s1, OUT_BASE_W, gpr_out_addr, s1)
            self.generate_instruction_mul32_reg(s2, M_chunk_reg, K_rows_reg)          # uram_wb base (tile row 0)
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_wb)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Y, inst_pointer_idx=ptr_wb)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Z, inst_pointer_idx=ptr_wb)
            self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=URAM_SECTION.URAM_A.value,
                                   uram_src_addr=0, dram_dst_addr=0, memcpy_length_bytes=0,
                                   inst_pointer_idx=ptr_wb, pbi_stride_en=True)
        elif not write_back_disable:
            # ---- per-row writeback (partial-vector column-strip fallback: partial-vector n_take, URAM rows padded) ----
            self.generate_instruction_shl(s1, n_take_reg, 1)            # n_take*2 bytes (DMA length)
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_wb)
            self.generate_instruction_mul32_reg(s1, rows_done_reg, _out_stride_reg)
            _emit_out_col(s2)                                                  # output column of this strip
            self.generate_instruction_add_reg(s1, s1, s2)
            self.generate_instruction_shr(s1, s1, 2)
            _off_plus_base(s1, OUT_BASE_W, gpr_out_addr, s1)
            self.generate_instruction_mul32_reg(s2, M_chunk_reg, K_rows_reg)
            wb_body = self.capture_count
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_wb)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Y, inst_pointer_idx=ptr_wb)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Z, inst_pointer_idx=ptr_wb)
            self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=URAM_SECTION.URAM_A.value,
                                   uram_src_addr=0, dram_dst_addr=0, memcpy_length_bytes=0, inst_pointer_idx=ptr_wb)
            self.generate_instruction_add_reg(s1, s1, n_row_words_reg)
            self.generate_instruction_add_reg(s2, s2, s4)
            wb_loop_sz = self.capture_count - wb_body + 2
            self.generate_instruction_add_dec(m_take_reg)
            self.generate_instruction_jump_rela_jnz(wb_loop_sz, m_take_reg)
            self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)

        # ---- N-counter update / loop back ----
        self.generate_instruction_reg_sub(N_counter_reg, N_counter_reg, n_take_reg)
        self.generate_instruction_reg_min(n_take_reg, N_counter_reg, N_chunk_reg)
        if tile_cols != strip_cols:
            # cols_done + completed_heads * padding per head, in BF16 elements.
            self.generate_instruction_reg_sub(out_col_reg, N_reg, N_counter_reg)
            self.generate_instruction_add_set(s1, strip_cols)
            self.generate_instruction_div_reg(s1, out_col_reg, s1)
            self.generate_instruction_mul32_imm(s1, s1, strip_out_stride - strip_cols)
            self.generate_instruction_add_reg(out_col_reg, out_col_reg, s1)
        elif strip_cols is not None:
            self.generate_instruction_add_imm(src_reg_idx=out_col_reg, immediate_value=strip_out_stride,
                                              dst_reg_idx=out_col_reg)
        n_loop_sz = self.capture_count - n_body_start + 2
        self.generate_instruction_jump_rela_jnz(n_loop_sz, N_counter_reg)

        # ===== Optional softmax slab over this M tile ========================
        # The triple M_chunk cap guarantees m_take * N fits URAM_A -> no inner chunk loop.
        if softmax_enable:
            # 1. reload m_take * N * 2 bytes from this tile's output (row 0) -> URAM_A row 0
            self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)
            self.generate_instruction_mul32_shl_reg(s1, m_take_reg, N_reg, 1)        # m_take*N*2 bytes
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_sm_reload)
            # tile row-0 word addr = OUT_BASE_W + rows_done*N/4
            self.generate_instruction_mul32_shr_reg(s2, rows_done_reg, N_reg, 2)
            _off_plus_base(s2, OUT_BASE_W, gpr_out_addr, s2)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_sm_reload)
            self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.URAM.value, 0, URAM_SECTION.URAM_A, inst_pointer_idx=ptr_sm_reload)

            # N_chunks = N // lanes URAM rows per output row; set EXP/MUL uram_length
            self.generate_instruction_shr(s4, N_reg, UE_VECTOR_SHIFT)
            self.generate_instruction_pbi_inc(general_reg_src=s4, pbi_field_select=PBI_FIELD.URAM_ROW_SIZE, inst_pointer_idx=ptr_sm_exp)
            self.generate_instruction_pbi_inc(general_reg_src=s4, pbi_field_select=PBI_FIELD.URAM_ROW_SIZE, inst_pointer_idx=ptr_sm_mul)

            # 2. Store EXP as FP16 in URAM_A and retain the BF19 sum reciprocal;
            # normalize with MUL_BROADCAST into the requested URAM_B format.
            self.generate_instruction_add_set(row_idx_reg, 0)        # row_idx (fmax context)
            self.generate_instruction_add_set(s2, 0)        # URAM row cursor
            sm_body = self.capture_count
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Y, inst_pointer_idx=ptr_sm_exp)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_WRITEB_ADDR, inst_pointer_idx=ptr_sm_exp)
            self.generate_instruction_pbi_inc(general_reg_src=row_idx_reg, pbi_field_select=PBI_FIELD.FMX_CONTEXT, inst_pointer_idx=ptr_sm_exp)
            self.ue_arithmetic_op(
                broadcast_mode=BROADCAST_MODE.FMAX_NEGATE.value, max_clear_en=0, stride_z=1, lalu_a=0, lalu_b=0,
                lalu_mode=LALU_MODE.MODE_RECIP.value, scalar=0,
                uram_section=URAM_SECTION.URAM_A.value, uram_dst_addr=0, uram_wb_addr=0,
                uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value, mode=UE_MODE.EXP, data_type=0,
                uram_a_start_addr=0, uram_b_start_addr=0, uram_length=0, dma_start_addr=0, dma_length=0,
                output_size=0, fmax_context_addr=0, inst_pointer_idx=ptr_sm_exp,
                formats=formats.with_formats(a=formats.output, output=StorageFormat.FP16))
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Y, inst_pointer_idx=ptr_sm_mul)
            self.generate_instruction_pbi_inc(general_reg_src=s2, pbi_field_select=PBI_FIELD.URAM_WRITEB_ADDR, inst_pointer_idx=ptr_sm_mul)
            self.ue_arithmetic_op(
                broadcast_mode=BROADCAST_MODE.LALU_RESULT.value, max_clear_en=0, stride_z=1, lalu_a=0, lalu_b=0,
                lalu_mode=LALU_MODE.BYPASS.value, scalar=0,
                uram_section=URAM_SECTION.URAM_B.value, uram_dst_addr=0, uram_wb_addr=0,
                uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value, mode=UE_MODE.MUL_BROADCAST, data_type=0,
                uram_a_start_addr=0, uram_b_start_addr=0, uram_length=0, dma_start_addr=0, dma_length=0,
                output_size=0, inst_pointer_idx=ptr_sm_mul,
                formats=formats.with_formats(a=StorageFormat.FP16))
            self.generate_instruction_add_reg(s2, s2, s4)   # cursor += N_chunks
            self.generate_instruction_add_inc(row_idx_reg)           # row_idx++
            sm_loop_sz = self.capture_count - sm_body + 2
            self.generate_instruction_add_dec(m_take_reg)
            self.generate_instruction_jump_rela_jnz(sm_loop_sz, m_take_reg)
            self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)

            # 3. writeback URAM_B -> DRAM as ONE contiguous DMA. Normalization laid the
            # m_take output rows out contiguously in URAM_B (cursor += N_chunks per row from row 0),
            # and they map to the contiguous DRAM block [OUT_BASE_W + rows_done*N/4 .. +m_take*N/4).
            # ptr_sm_wb was pbi_init'd with URAM_START_ADDR_Y/Z = 0 and is touched nowhere else, so the
            # URAM-B read base stays row 0; only DRAM_ADDR and DMA_LENGTH need a per-tile update.
            self.generate_instruction_mul32_shl_reg(s1, m_tile_rows_reg, N_reg, 1)   # m_take*N*2 bytes (length)
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DMA_LENGTH, inst_pointer_idx=ptr_sm_wb)
            self.generate_instruction_mul32_shr_reg(s1, rows_done_reg, N_reg, 2)     # tile row-0 word addr offset
            _off_plus_base(s1, OUT_BASE_W, gpr_out_addr, s1)
            self.generate_instruction_pbi_inc(general_reg_src=s1, pbi_field_select=PBI_FIELD.DRAM_ADDR, inst_pointer_idx=ptr_sm_wb)
            self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=URAM_SECTION.URAM_B.value,
                                   uram_src_addr=0, dram_dst_addr=0, memcpy_length_bytes=0, inst_pointer_idx=ptr_sm_wb)

        # ---- M-counter update / loop back ----
        self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)
        self.generate_instruction_reg_sub(gpr_M_counter, gpr_M_counter, m_take_reg)
        self.generate_instruction_reg_min(m_take_reg, gpr_M_counter, M_chunk_reg)
        outer_loop_size = self.capture_count - body_start_inst_cnt + 1
        self.generate_instruction_jump_rela_jnz(outer_loop_size, gpr_M_counter)

        print(f"matmat_mul_core_dynamic while-loop body size: {outer_loop_size}")
        assert outer_loop_size <= 512, (
            f"Outer while-loop body size {outer_loop_size} exceeds i-cache limit of 512 instructions"
        )

        # release pointers and registers (LIFO)
        if softmax_enable:
            for ptr in (ptr_sm_wb, ptr_sm_mul, ptr_sm_exp, ptr_sm_reload):
                self.release_inst_ptr(ptr)
        if bias_enable:
            if bias_mode == "broadcast_N":
                self.release_inst_ptr(ptr_bias)
            else:
                self.release_inst_ptr(ptr_bias_full)
        if is_B_quantized:
            for ptr in (ptr_wb, ptr_dot, ptr_B_quant, ptr_scale, ptr_A):
                self.release_inst_ptr(ptr)
        else:
            for ptr in (ptr_wb, ptr_dot, ptr_B, ptr_A):
                self.release_inst_ptr(ptr)
        for _ in range(len(_alloc_list)):
            self.release_isa_reg()

        total_flops = 2 * M * K * N
        if bias_enable:
            total_flops += M * N
        if softmax_enable:
            total_flops += M * N * 5
        if gelu_enable or silu_enable or sigmoid_enable:
            total_flops += 4 * M * N
        if clamp_enable:
            total_flops += M * N
        if log_enable:
            total_flops += 2 * M * N
        print(f"Total Theoretical FLOPS: {total_flops / 1e9:.6f} G")
        return total_flops

    @staticmethod
    def matmat_mul_two_cores(ue0: "UnifiedEngine",
                             ue1: "UnifiedEngine",
                             M: int,
                             K: int,
                             N: int,
                             A_DRAM_ADDR: int,
                             B_DRAM_ADDR: int,
                             OUTPUT_DRAM_ADDR: int,
                             softmax_enable: bool = False,
                             C_DRAM_ADDR: int = None,
                             bias_mode: str = "broadcast_N",
                             is_B_quantized: bool = False,
                             data_type: TYPE = None,
                             SCALE_DRAM_ADDR: int = None,
                             gelu_enable: bool = False,
                             silu_enable: bool = False,
                             sigmoid_enable: bool = False,
                             clamp_enable: bool = False,
                             log_enable: bool = False,
                             m_engine0: int = None,
                             wait_timeout_seconds: float = 10.0,
                             dynamic: bool = False,
                             *, formats: Optional[TensorFormats] = None) -> int:
        """
        Run one matmul on two engines in parallel by sharding rows of A along M.

        ue0 computes top rows, ue1 computes bottom rows. Both engines use the
        same B matrix. Output is written contiguously to OUTPUT_DRAM_ADDR.
        ``formats`` applies to the shared inputs and output of both shards.

        Returns:
            Total theoretical FLOPs of the combined two-engine workload.
        """
        bytes_per_element = 2

        assert M >= 2, f"M must be at least 2 for two-core execution, got M={M}"
        if m_engine0 is None:
            m_engine0 = M // 2
        assert m_engine0 >= 1 and m_engine0 < M, f"m_engine0 must be in [1, M-1], got m_engine0={m_engine0}, M={M}"
        m_engine1 = M - m_engine0

        A0_DRAM_ADDR = A_DRAM_ADDR
        A1_DRAM_ADDR = A_DRAM_ADDR + m_engine0 * K * bytes_per_element
        OUT0_DRAM_ADDR = OUTPUT_DRAM_ADDR
        OUT1_DRAM_ADDR = OUTPUT_DRAM_ADDR + m_engine0 * N * bytes_per_element

        C0_DRAM_ADDR = C_DRAM_ADDR
        C1_DRAM_ADDR = C_DRAM_ADDR
        if C_DRAM_ADDR is not None and bias_mode == "full_matrix":
            C1_DRAM_ADDR = C_DRAM_ADDR + m_engine0 * N * bytes_per_element

        # Dynamic path primes M/K/N GPRs on each engine before capture.
        m_reg0 = k_reg0 = n_reg0 = None
        m_reg1 = k_reg1 = n_reg1 = None
        if dynamic:
            m_reg0 = ue0.alloc_isa_reg()
            k_reg0 = ue0.alloc_isa_reg()
            n_reg0 = ue0.alloc_isa_reg()
            m_reg1 = ue1.alloc_isa_reg()
            k_reg1 = ue1.alloc_isa_reg()
            n_reg1 = ue1.alloc_isa_reg()

        # Program engine0
        ue0.start_capture()
        ue0.generate_instruction_flag_clear()
        if dynamic:
            ue0.generate_instruction_add_set(m_reg0, m_engine0)
            ue0.generate_instruction_add_set(k_reg0, K)
            ue0.generate_instruction_add_set(n_reg0, N)
        flops_engine0 = ue0.matmat_mul_core(
            M=m_engine0,
            K=K,
            N=N,
            A_DRAM_ADDR=A0_DRAM_ADDR,
            B_DRAM_ADDR=B_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=OUT0_DRAM_ADDR,
            softmax_enable=softmax_enable,
            C_DRAM_ADDR=C0_DRAM_ADDR,
            bias_mode=bias_mode,
            is_B_quantized=is_B_quantized,
            data_type=data_type,
            SCALE_DRAM_ADDR=SCALE_DRAM_ADDR,
            gelu_enable=gelu_enable,
            silu_enable=silu_enable,
            sigmoid_enable=sigmoid_enable,
            clamp_enable=clamp_enable,
            log_enable=log_enable,
            gpr_M_reg=m_reg0,
            gpr_K_reg=k_reg0,
            gpr_N_reg=n_reg0,
            formats=formats,
        )
        ue0.generate_instruction_flag_set()
        ue0.generate_instruction_halt()
        ue0.stop_capture()
        if dynamic:
            ue0.release_isa_reg()
            ue0.release_isa_reg()
            ue0.release_isa_reg()

        engine0_program_dram_addr = ue0.get_program_dram_addr()
        ue0.write_captured_instructions_to_dram(engine0_program_dram_addr)
        ue0.allocate_program_dram(ue0.get_capture_instruction_size_bytes())

        # Program ue1
        ue1.start_capture()
        if dynamic:
            ue1.generate_instruction_add_set(m_reg1, m_engine1)
            ue1.generate_instruction_add_set(k_reg1, K)
            ue1.generate_instruction_add_set(n_reg1, N)
        flops_engine1 = ue1.matmat_mul_core(
            M=m_engine1,
            K=K,
            N=N,
            A_DRAM_ADDR=A1_DRAM_ADDR,
            B_DRAM_ADDR=B_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=OUT1_DRAM_ADDR,
            softmax_enable=softmax_enable,
            C_DRAM_ADDR=C1_DRAM_ADDR,
            bias_mode=bias_mode,
            is_B_quantized=is_B_quantized,
            data_type=data_type,
            SCALE_DRAM_ADDR=SCALE_DRAM_ADDR,
            gelu_enable=gelu_enable,
            silu_enable=silu_enable,
            sigmoid_enable=sigmoid_enable,
            clamp_enable=clamp_enable,
            log_enable=log_enable,
            gpr_M_reg=m_reg1,
            gpr_K_reg=k_reg1,
            gpr_N_reg=n_reg1,
            formats=formats,
        )
        ue1.generate_instruction_flag_check(target_engine_idx=0)
        ue1.generate_instruction_halt()
        ue1.stop_capture()
        if dynamic:
            ue1.release_isa_reg()
            ue1.release_isa_reg()
            ue1.release_isa_reg()

        engine1_program_dram_addr = ue1.get_program_dram_addr()
        ue1.write_captured_instructions_to_dram(engine1_program_dram_addr)
        ue1.allocate_program_dram(ue1.get_capture_instruction_size_bytes())

        # Launch both engines
        ue0.start_execute_from_dram(engine0_program_dram_addr)
        ue1.start_execute_from_dram(engine1_program_dram_addr)
        ue1.wait_queue(wait_timeout_seconds)

        total_flops = flops_engine0 + flops_engine1
        print(f"Total Theoretical FLOPS (two cores): {total_flops / 1e9:.6f} G")
        return total_flops

    @staticmethod
    def matmat_mul_multi_cores(ues,
                               M: int,
                               K: int,
                               N: int,
                               A_DRAM_ADDR: int,
                               B_DRAM_ADDR: int,
                               OUTPUT_DRAM_ADDR: int,
                               softmax_enable: bool = False,
                               C_DRAM_ADDR: int = None,
                               bias_mode: str = "broadcast_N",
                               is_B_quantized: bool = False,
                               data_type: TYPE = None,
                               SCALE_DRAM_ADDR: int = None,
                               gelu_enable: bool = False,
                               silu_enable: bool = False,
                               sigmoid_enable: bool = False,
                               clamp_enable: bool = False,
                               log_enable: bool = False,
                               m_shards=None,
                               wait_timeout_seconds: float = 10.0,
                               dynamic: bool = False,
                               *, formats: Optional[TensorFormats] = None) -> int:
        """
        Run one matmul on len(ues) engines in parallel by sharding rows of A
        along M. Generalization of matmat_mul_two_cores to any engine count.

        ues[i] must be the engine at hardware index i (flag_check targets are
        the list positions). Engine i computes m_shards[i] contiguous rows
        against the shared B matrix; output is written contiguously to
        OUTPUT_DRAM_ADDR. Engines 0..n-2 flag_set when done; the last engine
        flag_checks every other engine after its own matmul, so waiting on the
        last engine's queue guarantees all shards have completed.
        ``formats`` applies to the shared inputs and output of every shard.

        Returns:
            Total theoretical FLOPs of the combined multi-engine workload.
        """
        bytes_per_element = 2
        num_engines = len(ues)

        assert num_engines >= 1, "ues must be non-empty"
        assert M >= num_engines, \
            f"M must be at least num_engines for multi-core execution, got M={M}, num_engines={num_engines}"
        if m_shards is None:
            m_base, m_rem = divmod(M, num_engines)
            m_shards = [m_base + (1 if i < m_rem else 0) for i in range(num_engines)]
        assert len(m_shards) == num_engines and sum(m_shards) == M and all(m >= 1 for m in m_shards), \
            f"m_shards must be {num_engines} positive counts summing to M={M}, got {m_shards}"
        assert all(m % UE_VECTOR_SIZE == 0 for m in m_shards), \
            f"each M shard must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}, got {m_shards}"

        total_flops = 0
        program_addrs = []
        row_offset = 0
        for i, (ue, m_engine) in enumerate(zip(ues, m_shards)):
            is_last = (i == num_engines - 1)
            Ai_DRAM_ADDR = A_DRAM_ADDR + row_offset * K * bytes_per_element
            OUTi_DRAM_ADDR = OUTPUT_DRAM_ADDR + row_offset * N * bytes_per_element
            Ci_DRAM_ADDR = C_DRAM_ADDR
            if C_DRAM_ADDR is not None and bias_mode == "full_matrix":
                Ci_DRAM_ADDR = C_DRAM_ADDR + row_offset * N * bytes_per_element
            row_offset += m_engine

            # Dynamic path primes M/K/N GPRs on each engine before capture.
            m_reg = k_reg = n_reg = None
            if dynamic:
                m_reg = ue.alloc_isa_reg()
                k_reg = ue.alloc_isa_reg()
                n_reg = ue.alloc_isa_reg()

            ue.start_capture()
            if not is_last:
                ue.generate_instruction_flag_clear()
            if dynamic:
                ue.generate_instruction_add_set(m_reg, m_engine)
                ue.generate_instruction_add_set(k_reg, K)
                ue.generate_instruction_add_set(n_reg, N)
            total_flops += ue.matmat_mul_core(
                M=m_engine,
                K=K,
                N=N,
                A_DRAM_ADDR=Ai_DRAM_ADDR,
                B_DRAM_ADDR=B_DRAM_ADDR,
                OUTPUT_DRAM_ADDR=OUTi_DRAM_ADDR,
                softmax_enable=softmax_enable,
                C_DRAM_ADDR=Ci_DRAM_ADDR,
                bias_mode=bias_mode,
                is_B_quantized=is_B_quantized,
                data_type=data_type,
                SCALE_DRAM_ADDR=SCALE_DRAM_ADDR,
                gelu_enable=gelu_enable,
                silu_enable=silu_enable,
                sigmoid_enable=sigmoid_enable,
                clamp_enable=clamp_enable,
                log_enable=log_enable,
                gpr_M_reg=m_reg,
                gpr_K_reg=k_reg,
                gpr_N_reg=n_reg,
                formats=formats,
            )
            if not is_last:
                ue.generate_instruction_flag_set()
            else:
                for j in range(num_engines - 1):
                    ue.generate_instruction_flag_check(target_engine_idx=j)
            ue.generate_instruction_halt()
            ue.stop_capture()
            if dynamic:
                ue.release_isa_reg()
                ue.release_isa_reg()
                ue.release_isa_reg()

            program_dram_addr = ue.get_program_dram_addr()
            ue.write_captured_instructions_to_dram(program_dram_addr)
            ue.allocate_program_dram(ue.get_capture_instruction_size_bytes())
            program_addrs.append(program_dram_addr)

        # Launch the flag-setting engines first so each one's flag_clear runs
        # before the last engine can start polling their flags.
        for ue, program_dram_addr in zip(ues, program_addrs):
            ue.start_execute_from_dram(program_dram_addr)
        ues[-1].wait_queue(wait_timeout_seconds)

        print(f"Total Theoretical FLOPS ({num_engines} cores): {total_flops / 1e9:.6f} G")
        return total_flops

    def fmax_core(self, vector_sram_start_addr: int, output_sram_wb_addr: int, N: int, fmax_context_addr: int = 0,
                  *, formats: Optional[TensorFormats] = None) -> None:
        """get's the fmax from the fmax_context_addr and stores it in the output_sram_wb_addr.

        Uses ADD_BROADCAST with FMAX_NEGATE broadcast mode to subtract the tracked
        maximum (populated by a prior dot product / matvec with max_clear_en=1)
        from every element in the input vector.

        Args:
            vector_sram_start_addr: SRAM address of input vector (must be in URAM_A: 0x00000-0x7FFFF)
            output_sram_wb_addr: SRAM address for output writeback
            N: number of elements
            fmax_context_addr: fmax context slot (0-63) populated by a prior dot product (default: 0)
        """
        formats = self._resolve_tensor_formats(formats)
        vector_uram_type, vector_uram_start_addr = self.sram_address_to_uram_address(vector_sram_start_addr)
        assert vector_uram_type == URAM_SECTION.URAM_A, f"vector_sram_start_addr must be in URAM_A, got {hex(vector_sram_start_addr)}"

        output_uram_type, output_uram_addr = self.sram_address_to_uram_address(output_sram_wb_addr)

        row_size = (N + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE

        self.ue_arithmetic_op(
            BROADCAST_MODE.FMAX_NEGATE.value,  # broadcast_mode: use -fmax from context
            0,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.BYPASS.value,  # lalu_mode
            0,  # scalar (not used with FMAX_NEGATE)
            output_uram_type.value,
            0,  # uram_dst_addr
            output_uram_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,  # uram_write_src
            UE_MODE.ADD_BROADCAST,
            0,  # data_type
            vector_uram_start_addr,
            0,  # uram_b_start_addr (not used for broadcast)
            row_size,
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            fmax_context_addr=fmax_context_addr,
            formats=formats,
        )

    def bf16_transpose_core(self, M: int, N: int, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, IDENTITY_DRAM_ADDR: int = None, gpr_M_reg: int = None, gpr_N_reg: int = None,
                            gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None, gpr_identity_addr: Optional[int] = None,
                            gpr_out_row_stride_reg: Optional[int] = None,
                            *, formats: Optional[TensorFormats] = None) -> None:
        """Transpose ``M×N`` → ``N×M``. Dispatches to :meth:`bf16_transpose_core_dynamic` when any ``gpr_*`` is set, else :meth:`bf16_transpose_core_legacy`.

        ``gpr_input_addr`` / ``gpr_out_addr`` / ``gpr_identity_addr`` (dynamic path only) optionally
        source the X / Y / identity-matrix DRAM bases from GPRs (word addr). See
        :meth:`bf16_transpose_core_dynamic`."""
        formats = self._resolve_tensor_formats(formats)
        if any(r is not None for r in (gpr_M_reg, gpr_N_reg, gpr_input_addr,
                                       gpr_out_addr, gpr_identity_addr)):
            seeded_regs = []
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg(); seeded_regs.append(gpr_M_reg)
                self.generate_instruction_add_set(gpr_M_reg, M)
            result = self.bf16_transpose_core_dynamic(
                M, N, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, IDENTITY_DRAM_ADDR,
                gpr_M_reg, gpr_N_reg, gpr_input_addr=gpr_input_addr,
                gpr_out_addr=gpr_out_addr, gpr_identity_addr=gpr_identity_addr,
                gpr_out_row_stride_reg=gpr_out_row_stride_reg, formats=formats)
            for _ in seeded_regs:
                self.release_isa_reg()
            return result
        return self.bf16_transpose_core_legacy(M, N, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, IDENTITY_DRAM_ADDR, formats=formats)

    def bf16_transpose_core_legacy(self, M: int, N: int, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, IDENTITY_DRAM_ADDR: int = None,
                                   *, formats: Optional[TensorFormats] = None) -> None:
        """
        Transposes a (M x N) input matrix X to produce an (N x M) output matrix Y = X^T.

        Uses the identity matrix trick: for each column j of X, computes
        Y[j, :] = e_j^T @ X = X[:, j] via bf16 matvec with a one-hot vector.
        Processes N in column blocks of UE_VECTOR_SIZE width.
        """
        formats = self._resolve_tensor_formats(formats)
        bytes_per_element = 2
        if M <= 0 or M % ue_axi_beat_bf16_elems() or N <= 0 or N % UE_VECTOR_SIZE:
            raise ValueError("bf16_transpose_core_legacy: M must be a positive AXI-beat multiple and N a positive vector multiple")
        # Allocate identity matrix of size UE_VECTOR_SIZE x UE_VECTOR_SIZE in URAM_A start
        identity_matrix_sram_start_addr = 0x00000
        if IDENTITY_DRAM_ADDR is not None:
            identity_matrix_dram_addr = IDENTITY_DRAM_ADDR
        else:
            identity_matrix_dram_addr = self.get_params_dram_addr()
            self.allocate_params_dram(UE_VECTOR_SIZE * UE_VECTOR_SIZE * bytes_per_element)
            self.dma_write(self.h2c_device, identity_matrix_dram_addr, torch.eye(UE_VECTOR_SIZE, dtype=formats.b.dtype), UE_VECTOR_SIZE * UE_VECTOR_SIZE * bytes_per_element)

        # transfer identity matrix to URAM_A start
        self.accelerator_memory_to_sram(accelerator_dram_address=identity_matrix_dram_addr,
                                        sram_address=identity_matrix_sram_start_addr,
                                        element_size=UE_VECTOR_SIZE * UE_VECTOR_SIZE)

        usable_uram_a_start_addr = identity_matrix_sram_start_addr + UE_VECTOR_SIZE * UE_VECTOR_SIZE * bytes_per_element
        usable_uram_b_elements = ue_dot_z_rows() * UE_VECTOR_SIZE
        # For a wide matrix, keep full-height vectors by gathering a strip
        # from each DRAM row instead of staging columns outside the output tile.
        half_bank = URAM_ROWS < engine_config.URAM_HW_ROWS
        strip_width = min(N, ue_dot_z_rows()) if half_bank else N
        M_chunk = min(M, (usable_uram_b_elements // strip_width) // UE_VECTOR_SIZE * UE_VECTOR_SIZE)
        if half_bank:
            M_chunk = min(M_chunk, URAM_ROWS - UE_VECTOR_SIZE)
        M_chunk_aligned = None
        if M_chunk < UE_VECTOR_SIZE:
            M_chunk = next((width for width in (64, 32, 16)
                            if ue_axi_beat_bf16_elems() <= width < UE_VECTOR_SIZE
                            and strip_width * width <= usable_uram_b_elements), None)
            if M_chunk is None:
                raise ValueError(f"N={N} is too large for a partial transpose tile")
        if M_chunk % UE_VECTOR_SIZE:
            M_chunk_aligned = ((M_chunk + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

        usable_uram_a_elements = URAM_FULL_ELEMENTS - UE_VECTOR_SIZE * UE_VECTOR_SIZE
        output_M_size = M_chunk_aligned if M_chunk_aligned is not None else M_chunk
        N_chunk = min(strip_width, (usable_uram_a_elements // output_M_size) // UE_VECTOR_SIZE * UE_VECTOR_SIZE)
        assert N_chunk % UE_VECTOR_SIZE == 0, f"N_chunk={N_chunk} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"
        assert N_chunk >= 1 and N_chunk <= N, f"N_chunk={N_chunk} must be greater than 0 and less than N={N}"

        print(f"M_chunk: {M_chunk}, N_chunk: {N_chunk}", f"M_chunk_aligned: {M_chunk_aligned}")
        print(f"URAM_A usage: {100 * (UE_VECTOR_SIZE * UE_VECTOR_SIZE + N_chunk * output_M_size) / URAM_FULL_ELEMENTS:.2f}% of URAM_NEAR_FULL_ELEMENTS")
        print(f"URAM_B usage: {100 * M_chunk * (N_chunk if half_bank else N) / URAM_FULL_ELEMENTS:.2f}% of URAM_FULL_ELEMENTS")

        output_sram_wb_addr = usable_uram_a_start_addr
        uram_b_start_addr = URAM_B_BASE
        tiled = half_bank and N_chunk < N
        for i, n_take in self.chunk_ranges(N, N_chunk):
            for j, m_take in self.chunk_ranges(M, M_chunk):
                output_row_width = ((m_take + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

                tile_n = n_take if tiled else N
                first_col = i if tiled else 0
                self.accelerator_memory_to_sram(
                    accelerator_dram_address=INPUT_DRAM_ADDR + (j * N + first_col) * bytes_per_element,
                    sram_address=uram_b_start_addr, element_size=m_take * tile_n,
                    stride_bytes_per_chunk=tile_n * bytes_per_element if tiled else 0,
                    stride_jump_bytes=N * bytes_per_element if tiled else 0)

                for output_row in range(n_take):
                    out_sram_offset = output_row * output_row_width * bytes_per_element

                    # Column j selects identity row j % lanes and matrix vector
                    # j // lanes. Keep addresses as Python integers and avoid
                    # constructing a host-side N-by-N identity just for indices.
                    ones_idx, vector_idx = divmod(output_row + i - first_col, UE_VECTOR_SIZE)

                    self.start_queue_for_bf16_matvec_operation(max_clear_en=0,
                                                                fmax_context_addr=0,
                                                                vector_sram_start_addr=0x00000 + vector_idx * UE_VECTOR_SIZE * bytes_per_element,
                                                                matrix_sram_start_addr=uram_b_start_addr + ones_idx * UE_VECTOR_SIZE * bytes_per_element,
                                                                output_sram_wb_addr=output_sram_wb_addr + out_sram_offset,
                                                                K=UE_VECTOR_SIZE,
                                                                N=m_take,
                                                                stride_z=tile_n, formats=formats.with_formats(a=formats.b, b=formats.a))

                start_dram_address_of_partial_matrix = OUTPUT_DRAM_ADDR + i * M * bytes_per_element + j * bytes_per_element

                if m_take == output_row_width:
                    self.sram_to_accelerator_memory(sram_address=output_sram_wb_addr,
                                                    accelerator_dram_address=start_dram_address_of_partial_matrix,
                                                    element_size=n_take * m_take,
                                                    stride_bytes_per_chunk=m_take * bytes_per_element,
                                                    stride_jump_bytes=M * bytes_per_element)
                else:
                    for o_row_idx in range(n_take):
                        self.sram_to_accelerator_memory(sram_address=output_sram_wb_addr + o_row_idx * output_row_width * bytes_per_element,
                                                        accelerator_dram_address=start_dram_address_of_partial_matrix + o_row_idx * M * bytes_per_element,
                                                        element_size=m_take)

        # No FLOPS for this operation
    
    def bf16_transpose_core_dynamic(self, M: int, N: int,
                                    INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                                    IDENTITY_DRAM_ADDR: int = None,
                                    gpr_M_reg: int = None, gpr_N_reg: int = None,
                                    gpr_input_addr: Optional[int] = None, gpr_out_addr: Optional[int] = None,
                                    gpr_identity_addr: Optional[int] = None,
                                    gpr_out_row_stride_reg: Optional[int] = None,
                                    *, formats: Optional[TensorFormats] = None) -> None:
        """
        Transpose an (M x N) input matrix X into an (N x M) output Y = X^T, captured as a
        single replayable ISA program with **runtime (dynamic) M and N**.

        The Python ``for i, j in chunk_ranges`` tile loops of
        :meth:`bf16_transpose_core_legacy` are replaced by hardware ISA while-loops so one
        compiled body serves any M (and, when ``gpr_N_reg`` is given, any N up to 4032) within
        the URAM budget. M is always dynamic; N is dynamic when ``gpr_N_reg`` is supplied,
        otherwise it stays the compile-time ``N`` (backward-compatible path).

        N must be a positive multiple of UE_VECTOR_SIZE up to 4032. Both the
        tile height and the input stride are computed at runtime for dynamic N.
        A reduced bank gathers wide inputs one column strip at a time using
        strided DMA. This keeps at least a full vector of input rows in each tile.

        For each column, an identity row in A selects the corresponding data
        from B. The results for a block of columns are packed after the identity
        and written back together. A partial output vector has padding in SRAM
        and needs a separate write for each output row.

        Pointer rows (one per independently advancing stream):
          * ``ptr_in``  — DRAM->URAM_B tile load (DRAM_ADDR, DMA_LENGTH)
          * ``ptr_dot`` — identity matvec (URAM_START_ADDR_Y=identity row, _Z=URAM-B block,
                          OUTPUT_SIZE=m_take, URAM_ROW_SIZE_Z=m_take*N/lanes, WRITEB=scratch)
          * ``ptr_wb``  — URAM_A scratch -> DRAM Y-row writeback (DRAM_ADDR, DMA_LENGTH)

        Note: ``URAM_START_ADDR_Y`` backs the descriptor's ``uram_a_start_addr`` (the
        identity vector in URAM_A) and ``URAM_START_ADDR_Z`` backs ``uram_b_start_addr``
        (the data in URAM_B) — there is no ``_X`` field.
        """
        formats = self._resolve_tensor_formats(formats)
        bytes_per_element = 2

        assert gpr_M_reg is not None, "bf16_transpose_core_dynamic requires gpr_M_reg (dynamic M)."
        # Optional GPR-sourced DRAM bases (word addr = byte>>3) for input X and output Y, so one
        # captured program serves any placement. The identity matrix is a constant buffer and stays
        # literal. None -> literal (byte-for-byte identical program).
        self._validate_addr_gprs("bf16_transpose_core_dynamic", gpr_M_reg, {
            "gpr_input_addr": gpr_input_addr, "gpr_out_addr": gpr_out_addr,
        })
        if gpr_N_reg is not None:
            for _nm, _rg in (("gpr_input_addr", gpr_input_addr), ("gpr_out_addr", gpr_out_addr)):
                if _rg is not None and _rg == gpr_N_reg:
                    raise ValueError(f"bf16_transpose_core_dynamic: {_nm}={_rg} collides with gpr_N_reg={gpr_N_reg}")

        def _off_plus_base(off_reg, lit_base_w, gpr_base, dst_reg):
            # dst = off_reg + (GPR base or literal base). off_reg holds the per-tile word offset.
            if gpr_base is not None:
                self.generate_instruction_add_reg(dst_reg, off_reg, gpr_base)
            elif off_reg == REGFILE_R0_ZERO:
                self.generate_instruction_add_set(dst_reg, lit_base_w)
            else:
                self.generate_instruction_add_imm(src_reg_idx=off_reg, immediate_value=lit_base_w, dst_reg_idx=dst_reg)

        # Dynamic N is enabled when the caller supplies gpr_N_reg. The column-gather matvec's
        # uram_row_stride_z (= N/lanes) is held in pointer-row field 10 (URAM_ROW_STRIDE_Z) and
        # overridden with n_blocks_reg after pbi_init, so N becomes a runtime value up to the 4032 cap.
        dynamic_N = gpr_N_reg is not None
        N_reg = gpr_N_reg

        assert N > 0 and N % UE_VECTOR_SIZE == 0, f"N={N} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"
        assert N <= 4032, (
            f"N={N} exceeds the 4032 transpose cap (eff_z = M_chunk * N/lanes must fit the 12-bit "
            f"URAM_ROW_SIZE_Z field). For dynamic N, the runtime value must also be <= 4032."
        )
        N_blocks = N // UE_VECTOR_SIZE          # number of vector-width column blocks (== dot stride in URAM rows)
        stride_z_rows = N // UE_VECTOR_SIZE     # uram_row_stride_z for the column-gather matvec
                                                # (compile-time fallback; overridden by reg when dynamic_N)

        # Rows of X that fit in URAM_B (m_take * N elements), rounded down to a vector multiple
        # so every m_take is vector-aligned (keeps DMA lengths aligned to complete SRAM rows).
        half_bank = URAM_ROWS < engine_config.URAM_HW_ROWS
        max_blocks_per_strip = ue_dot_z_rows() // UE_VECTOR_SIZE
        split_cols = half_bank and (dynamic_N or N_blocks > max_blocks_per_strip)
        tile_stride = min(N_blocks, max_blocks_per_strip) if split_cols else N_blocks
        max_tile = min(ue_dot_z_rows() // tile_stride, URAM_ROWS - UE_VECTOR_SIZE)
        M_chunk = max_tile // UE_VECTOR_SIZE * UE_VECTOR_SIZE
        assert M_chunk > 0, f"N={N} too large for one transpose tile"
        # Per-block strided writeback gathers a vector-width column block (one vector of Y-rows of m_take elements) into a
        # contiguous URAM_A buffer that follows the vector-width identity, then writes it back with ONE
        # strided DMA (chunk = m_take*2, DRAM row stride = M*2 from a GPR) instead of one-vector-worth of per-column
        # DMAs. The buffer is lanes*m_take elements; it plus the identity must fit URAM_A.
        assert UE_VECTOR_SIZE * UE_VECTOR_SIZE + UE_VECTOR_SIZE * M_chunk <= URAM_FULL_ELEMENTS, (
            f"transpose per-block writeback buffer (identity + lanes*M_chunk={UE_VECTOR_SIZE * M_chunk}) "
            f"does not fit URAM_A ({URAM_FULL_ELEMENTS}); reduce N's M_chunk."
        )

        # --- Vector-width square identity in URAM_A; scratch follows its rows. ---
        identity_matrix_sram_start_addr = 0x00000
        if IDENTITY_DRAM_ADDR is not None:
            identity_matrix_dram_addr = IDENTITY_DRAM_ADDR
        else:
            identity_matrix_dram_addr = self.get_params_dram_addr()
            self.allocate_params_dram(UE_VECTOR_SIZE * UE_VECTOR_SIZE * bytes_per_element)
            self.dma_write(self.h2c_device, identity_matrix_dram_addr, torch.eye(UE_VECTOR_SIZE, dtype=formats.b.dtype), UE_VECTOR_SIZE * UE_VECTOR_SIZE * bytes_per_element)

        # gpr_identity_addr (optional): source the identity-matrix DRAM base from a runtime GPR
        # (word addr) via the REG_REWRITE path instead of the literal, so a single captured program
        # can relocate the identity matrix. None -> literal (byte-for-byte unchanged).
        self.accelerator_memory_to_sram(accelerator_dram_address=identity_matrix_dram_addr,
                                        sram_address=identity_matrix_sram_start_addr,
                                        element_size=UE_VECTOR_SIZE * UE_VECTOR_SIZE,
                                        general_reg_src=gpr_identity_addr)

        SCRATCH_LINE = UE_VECTOR_SIZE           # URAM_A row after the vector-width identity (one Y-row buffer)
        A_BASE_W = INPUT_DRAM_ADDR >> 3         # DRAM word addresses (byte >> 3, PBI DRAM_ADDR format)
        OUT_BASE_W = OUTPUT_DRAM_ADDR >> 3

        # --- Register allocation ---
        _alloc_list = []
        def _alloc():
            r = self.alloc_isa_reg()
            _alloc_list.append(r)
            return r

        M_chunk_reg   = _alloc()  # rows per M tile (held in a reg for reg_min; runtime when dynamic_N)
        M_counter     = _alloc()  # remaining M rows
        m_take_reg    = _alloc()  # min(remaining, M_chunk)
        rows_done_reg = _alloc()  # M rows completed before current tile
        eff_z_reg     = _alloc()  # m_take * (N/lanes)  -> URAM_ROW_SIZE_Z span for the matvec
        out_stride_reg = _alloc() # M >> 2 (output DRAM word advance per gathered column)
        out_dram_reg  = _alloc()  # running output DRAM word cursor (per vector-width column block)
        n_blocks_reg  = _alloc() if dynamic_N and not split_cols else None  # N/lanes == stride_z_rows == block trip count
        m_rows_reg    = _alloc()  # ceil(m_take/lanes) URAM rows per gathered Y-row (buffer cursor step)
        wb_cursor_reg = _alloc()  # URAM_A buffer write cursor (per column within a vector-width column block)
        m_stride_bytes_reg = _alloc()  # M*2 (DRAM row stride for the per-block strided writeback)
        blk_adv_reg   = _alloc()  # lanes*M>>2 words (output DRAM advance per vector-width column block)
        s1 = _alloc()             # scratch
        s2 = _alloc()             # scratch

        def _set(ptr, field, reg):
            # PBI_MODE_REG: pointer-row <field> := GPR[reg] (absolute), other fields unchanged.
            self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)

        def set_tile_height(blocks):
            self.generate_instruction_add_set(s1, ue_dot_z_rows())
            self.generate_instruction_div_reg(s1, s1, blocks)
            if half_bank:
                self.generate_instruction_add_set(s2, URAM_ROWS - UE_VECTOR_SIZE)
                self.generate_instruction_reg_min(s1, s1, s2)
            self.generate_instruction_shr(M_chunk_reg, s1, UE_VECTOR_SHIFT)
            self.generate_instruction_shl(M_chunk_reg, M_chunk_reg, UE_VECTOR_SHIFT)

        # For a wide input, tile columns outside the M loop. Each packed tile
        # uses the ordinary vector-aligned dot and batched writeback below.
        if split_cols:
            remaining_blocks = _alloc()
            strip_blocks = _alloc()
            input_strip = _alloc()
            output_strip = _alloc()
            if dynamic_N:
                self.generate_instruction_shr(remaining_blocks, N_reg, UE_VECTOR_SHIFT)
            else:
                self.generate_instruction_add_set(remaining_blocks, N_blocks)
            _off_plus_base(REGFILE_R0_ZERO, A_BASE_W, gpr_input_addr, input_strip)
            _off_plus_base(REGFILE_R0_ZERO, OUT_BASE_W, gpr_out_addr, output_strip)
        elif dynamic_N:
            self.generate_instruction_shr(n_blocks_reg, gpr_N_reg, UE_VECTOR_SHIFT)
            set_tile_height(n_blocks_reg)
        else:
            self.generate_instruction_add_set(M_chunk_reg, M_chunk)

        # Y ROW STRIDE. Normally M*2 bytes, because Y is the whole [N, M] result. An
        # M-SHARD writes only columns [m_off, m_off+M) of a WIDER Y, so consecutive Y rows
        # are still M_full*2 apart -- pass gpr_out_row_stride_reg (BYTES) to say so.
        # Without it the shard compacts its slice at stride M*2 and lands in the wrong
        # columns. BOTH derived strides must follow it: out_stride_reg is the per-column
        # word advance and m_stride_bytes_reg is the writeback STRIDE_JUMP.
        if gpr_out_row_stride_reg is None:
            self.generate_instruction_shr(out_stride_reg, gpr_M_reg, 2)         # M*2 >> 3 words
            self.generate_instruction_shl(m_stride_bytes_reg, gpr_M_reg, 1)     # M*2 bytes
        else:
            self.generate_instruction_shr(out_stride_reg, gpr_out_row_stride_reg, 3)  # bytes >> 3
            self.generate_instruction_add_imm(src_reg_idx=gpr_out_row_stride_reg,
                                              immediate_value=0,
                                              dst_reg_idx=m_stride_bytes_reg)

        # ===== Phase 2: PBI pointer-row inits (constants) =====
        ptr_in  = self.alloc_inst_ptr()
        ptr_dot = self.alloc_inst_ptr()
        ptr_wb  = self.alloc_inst_ptr()
        self.generate_instruction_pbi_init(dram_shared_addr=INPUT_DRAM_ADDR, inst_pointer_idx=ptr_in)
        # ptr_dot: uram_length=1 (K=lanes -> 1 row), uram_a=identity row 0, uram_b=URAM_B row 0, wb=scratch.
        # Field 10 (uram_row_stride_z) initialised to stride_z_rows; overridden with n_blocks_reg below if dynamic_N.
        self.generate_instruction_pbi_init(uram_length=1, uram_a_start_addr=0, uram_b_start_addr=0,
                                           uram_wb_addr=SCRATCH_LINE, uram_row_stride_z=stride_z_rows,
                                           inst_pointer_idx=ptr_dot)
        # ptr_wb: source = scratch (URAM_A read uses uram_start_addr_y; set z too to mirror matmul wb).
        # Field 11 (stride_jump) is M*2 bytes -- set once here since m_stride_bytes_reg is already live.
        self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, uram_a_start_addr=SCRATCH_LINE,
                                           uram_b_start_addr=SCRATCH_LINE, inst_pointer_idx=ptr_wb)
        _set(ptr_wb, PBI_FIELD.STRIDE_JUMP, m_stride_bytes_reg)
        if half_bank:
            ptr_column = self.alloc_inst_ptr()
            self.generate_instruction_pbi_init(inst_pointer_idx=ptr_column)
        if split_cols:
            # A zero jump makes an unsplit tile a single contiguous DMA.
            self.generate_instruction_add_set(s1, max_blocks_per_strip)
            self.generate_instruction_reg_min(s2, s1, remaining_blocks)
            self.generate_instruction_reg_sub(s2, remaining_blocks, s2)
            contiguous = self._emit_forward_skip_jz(s2, self.get_program_dram_addr())
            if dynamic_N:
                self.generate_instruction_shl(s1, N_reg, 1)
            else:
                self.generate_instruction_add_set(s1, N * bytes_per_element)
            _set(ptr_in, PBI_FIELD.STRIDE_JUMP, s1)
            contiguous()
            strip_start = ue_35bit_addr_shifter(self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES)
            self.generate_instruction_add_set(s1, max_blocks_per_strip)
            self.generate_instruction_reg_min(strip_blocks, s1, remaining_blocks)
            self.generate_instruction_shl(s1, strip_blocks, UE_ROW_BYTE_SHIFT)
            _set(ptr_in, PBI_FIELD.OUTPUT_SIZE, s1)
            set_tile_height(strip_blocks)
        block_count = strip_blocks if split_cols else n_blocks_reg
        if block_count is not None:
            _set(ptr_dot, PBI_FIELD.URAM_ROW_STRIDE_Z, block_count)

        # ===== Phase 3: outer M while-loop (counter seeded outside body, decremented at tail) =====
        self.generate_instruction_add_imm(src_reg_idx=gpr_M_reg, immediate_value=0, dst_reg_idx=M_counter)

        # Absolute jump re-anchors the i-cache so all relative backward jumps in the
        # loop body are within 512 slots of a known unconditional anchor.
        _prog_base = self.get_program_dram_addr()
        self.generate_instruction_jump_abs(
            ue_35bit_addr_shifter(_prog_base + (self.capture_count + 1) * INSTRUCTION_SIZE_BYTES)
        )
        m_body_start = self.capture_count
        self.generate_instruction_reg_sub(rows_done_reg, gpr_M_reg, M_counter)  # rows_done = M - remaining
        self.generate_instruction_reg_min(m_take_reg, M_counter, M_chunk_reg)   # m_take = min(remaining, M_chunk)

        # ---- load X[rows_done:rows_done+m_take, :] -> URAM_B row 0 ----
        # rows_done*N (elements) *2 bytes >> 3 = rows_done*N >> 2 (words); m_take*N *2 bytes (DMA length).
        # When N is a register these become reg*reg, so the mul+shift fuses into one ALU word each.
        if dynamic_N:
            self.generate_instruction_mul32_shr_reg(s1, rows_done_reg, N_reg, 2)
        else:
            self.generate_instruction_mul32_imm(s1, rows_done_reg, N)
            self.generate_instruction_shr(s1, s1, 2)
        _off_plus_base(s1, A_BASE_W, input_strip if split_cols else gpr_input_addr, s1)
        _set(ptr_in, PBI_FIELD.DRAM_ADDR, s1)
        if split_cols:
            self.generate_instruction_mul32_shl_reg(s2, m_take_reg, strip_blocks, UE_ROW_BYTE_SHIFT)
        elif dynamic_N:
            self.generate_instruction_mul32_shl_reg(s2, m_take_reg, N_reg, 1)
        else:
            self.generate_instruction_mul32_imm(s2, m_take_reg, N)
            self.generate_instruction_shl(s2, s2, 1)
        _set(ptr_in, PBI_FIELD.DMA_LENGTH, s2)
        self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.URAM.value, 0, URAM_SECTION.URAM_B.value, inst_pointer_idx=ptr_in, pbi_stride_en=split_cols)

        # ---- dot-product per-tile setup ----
        _set(ptr_dot, PBI_FIELD.OUTPUT_SIZE, m_take_reg)                        # m_take outputs per gather
        if block_count is not None:
            self.generate_instruction_mul32_reg(eff_z_reg, m_take_reg, block_count)    # m_take * (N/lanes)
        else:
            self.generate_instruction_mul32_imm(eff_z_reg, m_take_reg, stride_z_rows)   # m_take * (N/lanes)
        _set(ptr_dot, PBI_FIELD.URAM_ROW_SIZE_Z, eff_z_reg)                     # total URAM-B span (eff_z)
        self.generate_instruction_pbi_inc(general_reg_src=REGFILE_R0_ZERO, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Z, inst_pointer_idx=ptr_dot)  # block := 0

        # ---- writeback per-tile setup (one strided DMA per vector-width column block) ----
        self.generate_instruction_add_imm(src_reg_idx=m_take_reg, immediate_value=UE_VECTOR_SIZE - 1, dst_reg_idx=m_rows_reg)
        self.generate_instruction_shr(m_rows_reg, m_rows_reg, UE_VECTOR_SHIFT)                 # ceil(m_take/lanes) URAM rows per Y-row
        self.generate_instruction_shl(s1, m_take_reg, 1)                         # m_take*2 (chunk bytes = OUTPUT_SIZE)
        _set(ptr_wb, PBI_FIELD.OUTPUT_SIZE, s1)
        self.generate_instruction_shl(s1, m_take_reg, UE_ROW_BYTE_SHIFT)                         # lanes*m_take*2 (total = DMA_LENGTH)
        _set(ptr_wb, PBI_FIELD.DMA_LENGTH, s1)
        self.generate_instruction_shr(s1, rows_done_reg, 2)                      # rows_done*2 bytes >> 3
        _off_plus_base(s1, OUT_BASE_W, output_strip if split_cols else gpr_out_addr, out_dram_reg)               # block-0 DRAM word addr
        self.generate_instruction_shl(blk_adv_reg, out_stride_reg, UE_VECTOR_SHIFT)            # lanes * (M>>2) words = output advance per block

        if half_bank:
            # Nonzero padding means the columns in A are separated by holes.
            self.generate_instruction_shl(s2, m_rows_reg, UE_VECTOR_SHIFT)
            self.generate_instruction_reg_sub(s2, s2, m_take_reg)
            self.generate_instruction_shl(s1, m_take_reg, 1)
            _set(ptr_column, PBI_FIELD.DMA_LENGTH, s1)

        # ===== Phase 4: block loop (N/lanes): gather one vector of columns -> URAM buffer, ONE strided DMA out =====
        # Block trip count is N/lanes: a register when dynamic_N, else the compile-time literal.
        if block_count is not None:
            blk_reg = self.loop_start(gpr_loop_cnt=block_count)
        else:
            blk_reg = self.loop_start(loop_cnt=N_blocks)
        # identity row cursor := 0 and buffer write cursor := SCRATCH_LINE at the start of each block
        self.generate_instruction_pbi_inc(general_reg_src=REGFILE_R0_ZERO, pbi_field_select=PBI_FIELD.URAM_START_ADDR_Y, inst_pointer_idx=ptr_dot)
        self.generate_instruction_add_set(wb_cursor_reg, SCRATCH_LINE)

        win_reg = self.loop_start(loop_cnt=UE_VECTOR_SIZE)
        # gather column (one-hot identity row) into the URAM buffer at the running cursor. The URAM-B
        # read stride is N/lanes: sourced from pointer-row field 10 (uram_row_stride_z), which was initialised
        # to stride_z_rows above and overridden with n_blocks_reg when dynamic_N.
        _set(ptr_dot, PBI_FIELD.URAM_WRITEB_ADDR, wb_cursor_reg)
        self.ue_arithmetic_op(
            broadcast_mode=0, max_clear_en=0, stride_z=stride_z_rows, lalu_a=0, lalu_b=0,
            lalu_mode=LALU_MODE.BYPASS.value, scalar=0, uram_section=URAM_SECTION.URAM_A.value,
            uram_dst_addr=0, uram_wb_addr=0, uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            mode=UE_MODE.BF16_DOT_PRODUCT, data_type=0, uram_a_start_addr=0, uram_b_start_addr=0,
            uram_length=0, dma_start_addr=0, dma_length=0, output_size=0, bias_adder_en=0,
            fmax_context_addr=0, inst_pointer_idx=ptr_dot, formats=formats.with_formats(a=formats.b, b=formats.a))
        # advance identity row (+1) and buffer write cursor (+m_rows)
        self.generate_instruction_pbi_inc(uram_a_start_addr=1, inst_pointer_idx=ptr_dot)
        self.generate_instruction_add_reg(wb_cursor_reg, wb_cursor_reg, m_rows_reg)
        self.loop_end()  # within (one vector of columns)

        if half_bank:
            packed = self._emit_forward_skip_jz(s2, _prog_base)
            self.generate_instruction_add_set(wb_cursor_reg, SCRATCH_LINE)
            self.loop_start(loop_cnt=UE_VECTOR_SIZE)
            _set(ptr_column, PBI_FIELD.URAM_START_ADDR_Y, wb_cursor_reg)
            _set(ptr_column, PBI_FIELD.DRAM_ADDR, out_dram_reg)
            self.ue_memcpy_to_dram(MEMCPY_TYPE.URAM, URAM_SECTION.URAM_A,
                                   0, 0, 0, inst_pointer_idx=ptr_column)
            self.generate_instruction_add_reg(wb_cursor_reg, wb_cursor_reg, m_rows_reg)
            self.generate_instruction_add_reg(out_dram_reg, out_dram_reg, out_stride_reg)
            self.loop_end()
            block_done = self._emit_forward_skip_jz(REGFILE_R0_ZERO, _prog_base)
            packed()

        # ONE strided DMA: one vector of Y-rows from the URAM buffer (SCRATCH_LINE) -> DRAM, each m_take*2 bytes,
        # at DRAM row stride M*2 sourced from pointer-row field 11 (stride_jump, set after ptr_wb pbi_init).
        _set(ptr_wb, PBI_FIELD.DRAM_ADDR, out_dram_reg)
        self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=URAM_SECTION.URAM_A.value,
                               uram_src_addr=0, dram_dst_addr=0, memcpy_length_bytes=0,
                               inst_pointer_idx=ptr_wb, pbi_stride_en=True)
        # advance output DRAM cursor by one block and URAM-B block (+1 row) for the next block of columns
        self.generate_instruction_add_reg(out_dram_reg, out_dram_reg, blk_adv_reg)
        if half_bank:
            block_done()
        self.generate_instruction_pbi_inc(uram_b_start_addr=1, inst_pointer_idx=ptr_dot)
        self.loop_end()  # block (N/lanes)

        # ===== M-counter update / loop back (mirror loop_end: decrement then JNZ, size +2) =====
        m_loop_sz = self.capture_count - m_body_start + 2
        self.generate_instruction_reg_sub(M_counter, M_counter, m_take_reg)
        self.generate_instruction_jump_rela_jnz(m_loop_sz, M_counter)

        assert m_loop_sz <= 512, f"Outer M-loop body size {m_loop_sz} exceeds i-cache limit of 512 instructions."

        if split_cols:
            self.generate_instruction_shl(s1, strip_blocks, UE_ROW_BYTE_SHIFT - 3)
            self.generate_instruction_add_reg(input_strip, input_strip, s1)
            self.generate_instruction_mul32_reg(s1, strip_blocks, blk_adv_reg)
            self.generate_instruction_add_reg(output_strip, output_strip, s1)
            self.generate_instruction_reg_sub(remaining_blocks, remaining_blocks, strip_blocks)
            self.generate_instruction_jump_abs_jnz(strip_start, remaining_blocks)
        # --- cleanup (LIFO) ---
        if half_bank:
            self.release_inst_ptr(ptr_column)
        for ptr in (ptr_wb, ptr_dot, ptr_in):
            self.release_inst_ptr(ptr)
        for _ in range(len(_alloc_list)):
            self.release_isa_reg()



    def bf16_permute_core(self, dim_0: int, dim_1: int, dim_2: int,
                          INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int) -> int:
        """
        DEPRECATED: use bf16_permute_dram_core(), which performs the same
        permute(1, 0, 2) with strided-DMA bursts (a few DMAs per group instead of
        one memcpy per row) and supports padded per-group strides. This per-row
        gather version is kept only for existing callers.

        Permutes a (dim_0, dim_1, dim_2) matrix to (dim_1, dim_0, dim_2) by
        gathering rows in permuted order from DRAM into URAM, then writing back.

        dim_2 must be a multiple of UE_VECTOR_SIZE.

        Args:
            dim_0, dim_1, dim_2: input tensor dimensions
            INPUT_DRAM_ADDR: DRAM address of input (dim_0 * dim_1 * dim_2, bf16)
            OUTPUT_DRAM_ADDR: DRAM address for output (dim_1 * dim_0 * dim_2, bf16)

        Returns:
            total_flops (= total elements, 1 op per element for gather)
        """
        import warnings
        warnings.warn(
            "bf16_permute_core is deprecated; use bf16_permute_dram_core (strided DMA).",
            DeprecationWarning, stacklevel=2)
        bytes_per_element = 2
        assert dim_2 % UE_VECTOR_SIZE == 0, f"dim_2={dim_2} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"

        permute_indices = torch.arange(0, dim_0 * dim_1, dtype=torch.int32).reshape(dim_0, dim_1, 1)
        permute_indices = permute_indices.permute(1, 0, 2).flatten()

        total_elements = dim_0 * dim_1 * dim_2
        row_bytes = dim_2 * bytes_per_element
        rows_per_uram_chunk = (URAM_NEAR_FULL_ELEMENTS // dim_2)

        output_dram_offset = OUTPUT_DRAM_ADDR
        row_idx = 0
        total_rows = dim_0 * dim_1

        while row_idx < total_rows:
            chunk_rows = min(rows_per_uram_chunk, total_rows - row_idx)

            for j in range(chunk_rows):
                src_row = permute_indices[row_idx + j].item()
                self.ue_memcpy_from_dram(INPUT_DRAM_ADDR + src_row * row_bytes,
                                        row_bytes, 0,
                                        URAM_START_ADDR + (j * dim_2) // UE_VECTOR_SIZE,
                                        URAM_SECTION.URAM_A.value)

            self.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value, URAM_SECTION.URAM_A.value,
                                   URAM_START_ADDR, output_dram_offset,
                                   chunk_rows * row_bytes)

            output_dram_offset += chunk_rows * row_bytes
            row_idx += chunk_rows

        # No FLOPS for this operation

    def bf16_permute_dram_core(self, num_groups: int, group_rows: int, row_width: int,
                               in_dram: int, out_dram: int, *,
                               write_grouped: bool = True,
                               group_stride_rows: Optional[int] = None) -> None:
        """Permute [group_rows, num_groups, row_width] <-> [num_groups, group_rows,
        row_width] (permute(1, 0, 2) — the row_width-vector is the atomic element,
        NOT a matrix transpose of it) via strided DMA. Loops the (small) num_groups
        axis and moves group_rows rows of row_width per group in large URAM-sized
        chunks — ONE strided DMA per chunk (vs bf16_permute_core's one memcpy per row).

        Layouts:
          interleaved side = [group_rows, num_groups, row_width] token-major (a
            group's consecutive rows are num_groups*row_width apart).
          grouped side     = [num_groups, group_stride_rows, row_width] per-group
            contiguous (groups group_stride_rows*row_width apart). group_stride_rows
            defaults to group_rows (tight); set it larger to leave alignment-padding
            rows [group_rows, group_stride_rows) untouched.

        write_grouped=True  — in=interleaved -> out=grouped:  strided gather (read)
            + contiguous write.
        write_grouped=False — in=grouped -> out=interleaved:  contiguous read +
            strided scatter (write).

        row_width must be a multiple of UE_VECTOR_SIZE.
        """
        assert row_width % UE_VECTOR_SIZE == 0, \
            f"row_width={row_width} must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"
        bpe = 2
        if group_stride_rows is None:
            group_stride_rows = group_rows
        row_bytes = row_width * bpe
        inter_row_jump = num_groups * row_bytes       # interleaved per-row stride within a group
        group_bytes = group_stride_rows * row_bytes   # grouped per-group stride
        chunk_rows = max(1, URAM_NEAR_FULL_ELEMENTS // row_width)
        SA = 0x00000
        inter_dram = in_dram if write_grouped else out_dram
        grouped_dram = out_dram if write_grouped else in_dram
        for g in range(num_groups):
            inter_base = inter_dram + g * row_bytes       # group g's slice at row 0
            group_base = grouped_dram + g * group_bytes   # group g, contiguous
            r = 0
            while r < group_rows:
                n = min(chunk_rows, group_rows - r)
                if write_grouped:
                    self.accelerator_memory_to_sram(
                        accelerator_dram_address=inter_base + r * inter_row_jump, sram_address=SA,
                        element_size=n * row_width, stride_bytes_per_chunk=row_bytes,
                        stride_jump_bytes=inter_row_jump)
                    self.sram_to_accelerator_memory(
                        sram_address=SA, accelerator_dram_address=group_base + r * row_bytes,
                        element_size=n * row_width)
                else:
                    self.accelerator_memory_to_sram(
                        accelerator_dram_address=group_base + r * row_bytes, sram_address=SA,
                        element_size=n * row_width)
                    self.sram_to_accelerator_memory(
                        sram_address=SA, accelerator_dram_address=inter_base + r * inter_row_jump,
                        element_size=n * row_width, stride_bytes_per_chunk=row_bytes,
                        stride_jump_bytes=inter_row_jump)
                r += n

    def patching_core(self, INPUT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                      matrix_dram_addrs: list, scale_dram_addrs: list,
                      C: int = 3, H: int = 384, W: int = 384,
                      patch_h: int = 4, patch_w: int = 4,
                      K: Optional[int] = None, N: int = UE_VECTOR_SIZE,
                      data_type: 'TYPE' = None,
                      *, formats: Optional[TensorFormats] = None) -> int:
        """
        Patching core: extracts (patch_h x patch_w x C) patches from a (C, H, W) image
        and projects each patch through quantized weight matrices.

        The image is divided into a grid of (H/patch_h) x (W/patch_w) patches.
        Patches along the W axis are grouped by len(matrix_dram_addrs), each using
        a different pre-quantized weight matrix (N, K) for the dot product.

        Each group loads C*patch_h URAM rows (one row per channel per pixel row),
        each containing patches_per_group*patch_w = UE_VECTOR_SIZE elements that
        span all patches in the group horizontally.

        URAM layout:
          URAM_A[0..C*patch_h-1]:  input patch data (C*patch_h rows of UE_VECTOR_SIZE)
          URAM_A[HALFWAY..]:       output rows for one patch group

        Args:
            INPUT_DRAM_ADDR: DRAM address of input image (C x H x W, formats.a, CHW layout)
            OUTPUT_DRAM_ADDR: DRAM address for output (n_patches_h * n_patches_w, N, formats.output)
            matrix_dram_addrs: list of DRAM addresses for quantized weight matrices
            scale_dram_addrs: list of DRAM addresses for weight scales
            C, H, W: image dimensions
            patch_h, patch_w: patch dimensions
            K: weight inner dimension (= C * patch_h * UE_VECTOR_SIZE)
            N: output dimension per patch
            data_type: quantization type (TYPE.IF4 or TYPE.IF8). The INT vs FP
                variant is selected per-block by the sign of the formats.scale value.

        Returns:
            total_flops
        """
        formats = self._resolve_tensor_formats(formats)
        if data_type is None:
            data_type = TYPE.IF4

        bytes_per_element = 2
        if min(C, H, W, patch_h, patch_w, N) <= 0:
            raise ValueError("patching_core: image, patch, and output dimensions must be positive")
        if H % patch_h or W % patch_w:
            raise ValueError("patching_core: image dimensions must be divisible by the patch size")
        input_rows = C * patch_h
        K = input_rows * UE_VECTOR_SIZE if K is None else K
        if K != input_rows * UE_VECTOR_SIZE:
            raise ValueError("patching_core: K must equal C * patch_h * UE_VECTOR_SIZE")
        if N % UE_VECTOR_SIZE:
            raise ValueError("patching_core: N must be a multiple of UE_VECTOR_SIZE")
        n_patches_h = H // patch_h
        n_patches_w = W // patch_w
        patches_per_group = len(matrix_dram_addrs)
        if not patches_per_group or len(scale_dram_addrs) != patches_per_group:
            raise ValueError("patching_core: nonempty matrix and scale lists must match")
        if n_patches_w % patches_per_group or patches_per_group * patch_w != UE_VECTOR_SIZE:
            raise ValueError("patching_core: patch groups must span exactly one vector row and divide the image width")
        output_rows_per_patch = N // UE_VECTOR_SIZE
        if input_rows > URAM_HALFWAY_ADDR or (patches_per_group * output_rows_per_patch
                                              > URAM_FULL_ELEMENTS // UE_VECTOR_SIZE - URAM_HALFWAY_ADDR):
            raise ValueError("patching_core: input or output group exceeds its SRAM half")
        n_groups_w = n_patches_w // patches_per_group
        alignment_size = K * 2  # scales for a complete vector-width output strip
        bram_size_aligned = (SCALE_BRAM_SIZE_BYTES // alignment_size) * alignment_size
        if not bram_size_aligned:
            raise ValueError("patching_core: K is too large for a vector-width scale strip")
        input_bytes_per_uram_row = UE_ROW_BYTES

        output_row_uram_addr = URAM_HALFWAY_ADDR
        output_sram_addr = output_row_uram_addr * UE_VECTOR_SIZE * bytes_per_element
        batch_output_dram_addr = OUTPUT_DRAM_ADDR

        for p_i in range(n_patches_h):
            for p_j in range(n_groups_w):
                patch_offset_bytes = p_i * patch_h * W * bytes_per_element + \
                                     p_j * patches_per_group * patch_w * bytes_per_element

                for channel in range(C):
                    for row_idx in range(patch_h):
                        uram_addr = URAM_START_ADDR + channel * patch_h + row_idx
                        src_dram = INPUT_DRAM_ADDR + channel * H * W * bytes_per_element + \
                                   row_idx * W * bytes_per_element + patch_offset_bytes
                        self.ue_memcpy_from_dram(src_dram, input_bytes_per_uram_row, 0,
                                                uram_addr, URAM_SECTION.URAM_A.value)

                for p in range(patches_per_group):
                    scale_remaining_bytes = N * K * 2 // UE_VECTOR_SIZE
                    scale_addr = scale_dram_addrs[p]
                    wb_addr = output_row_uram_addr + p * output_rows_per_patch
                    dram_addr = matrix_dram_addrs[p]

                    while scale_remaining_bytes > 0:
                        chunk_scale_bytes = min(scale_remaining_bytes, bram_size_aligned)
                        number_of_elements = (chunk_scale_bytes * UE_VECTOR_SIZE) >> 1

                        self.ue_memcpy_from_dram(scale_addr, chunk_scale_bytes,
                                                MEMCPY_TYPE.BRAM.value, 0, 0)

                        chunk_dma_bytes = ue_weight_bytes(number_of_elements, data_type)

                        N_chunk = number_of_elements // K

                        self.ue_arithmetic_op(
                            0,  # broadcast_mode
                            0,  # clear_max_en
                            1,  # stride_z
                            0,  # lalu_a
                            0,  # lalu_b
                            LALU_MODE.BYPASS.value,
                            0,  # scalar
                            URAM_SECTION.URAM_A.value,
                            0,  # uram_dst_addr
                            wb_addr,
                            URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                            UE_MODE.DOT_PRODUCT,
                            data_type.value,
                            URAM_START_ADDR,
                            0,  # uram_b_start_addr
                            K >> UE_VECTOR_SHIFT,
                            dram_addr,
                            chunk_dma_bytes,
                            N_chunk,
                            0,  # no bias
                            formats=formats,
                        )

                        scale_addr += chunk_scale_bytes
                        scale_remaining_bytes -= chunk_scale_bytes
                        wb_addr += N_chunk // UE_VECTOR_SIZE
                        dram_addr += chunk_dma_bytes

                self.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value, URAM_SECTION.URAM_A.value,
                                       output_row_uram_addr, batch_output_dram_addr,
                                       patches_per_group * N * bytes_per_element)
                batch_output_dram_addr += patches_per_group * N * bytes_per_element

        # no FLOPS for this operation

    # =========================================================================
    # Unified attention: Q(batch, head), K/V(aligned_seq_len, head)
    # =========================================================================

    def unified_attention_core(
        self,
        batch: int,
        aligned_seq_len: int,
        head_dim: int,
        Q_DRAM_ADDR: int,
        K_DRAM_ADDR: int,
        V_DRAM_ADDR: int,
        BIAS_DRAM_ADDR: int,
        OUTPUT_DRAM_ADDR: int,
        SCRATCH_DRAM_ADDR: int,
        IDENTITY_DRAM_ADDR: int = None,
        gpr_batch_reg: int = None,
        gpr_aligned_seq_len_reg: int = None,
        gpr_q_addr: int = None,
        gpr_k_addr: int = None,
        gpr_v_addr: int = None,
        gpr_bias_addr: int = None,
        gpr_out_addr: int = None,
        gpr_head_dim_reg: int = None,
        gpr_scale_reg: int = None,
        gpr_scratch_addr: int = None,
        gpr_identity_addr: int = None,
        q_scale: float = None,
        q_pre_scaled: bool = False,
        pv_head_dim: int = None,
        *, formats: Optional[TensorFormats] = None, v_format=None, scratch_format=None, identity_format=None,
    ) -> int:
        """Scaled dot-product attention with explicit batch and aligned KV length.

        ``scratch_format`` defaults to FP16 for stored logits and probabilities,
        independently of the input and final output formats (BF16 by default).
        V transpose retains its input format. Emitted Q scaling also stores FP16
        when scratch is FP16; BF16 scratch retains Q's input storage format.
        Pass ``scratch_format=StorageFormat.BF16`` for BF16 logits/probabilities.
        Softmax exponentials are stored in FP16 for either scratch format.

        ``pv_head_dim`` (dynamic path only; see unified_attention_core_dynamic's
        docstring): unpadded output width for the final P @ V matmul alone.
        ``head_dim`` stays the padded value everywhere else in this core (the
        score matmul's contraction dim and the V-transpose both need it
        vector-aligned) -- only P @ V's OUTPUT width is unconstrained.

        ``q_scale`` overrides the Q pre-scale multiplier. ``None`` (default) keeps
        the standard ``1/sqrt(head_dim)``; pass an explicit value when the model
        folds the query scaling elsewhere (e.g. Gemma folds it into ``q_norm`` and
        passes ``q_scale=1.0`` for no additional rescale). A runtime
        ``gpr_scale_reg`` still overrides this baked scalar on the dynamic path.
        ``q_pre_scaled=True`` skips the Q multiply entirely when the caller has
        already applied the same scalar after RoPE. Q is then read directly
        in ``formats.a``.

        Runtime-``head_dim`` extension (all optional, dynamic path only):
          * ``gpr_head_dim_reg`` — head_dim as a runtime register (drives the score/PV matmul K/N and,
            with ``gpr_scratch_addr``, the scratch sub-offsets).
          * ``gpr_scale_reg``    — ``formats.scalar`` bit-pattern of the Q pre-scale (``1/sqrt(head_dim)``), primed
            by the host at runtime (the ISA has no on-device rsqrt); fed to the scaled-Q broadcast via
            the field-11 ``lalu_scalar`` override. ``None`` → baked ``1/sqrt(head_dim)`` scalar.
          * ``gpr_scratch_addr`` / ``gpr_identity_addr`` — runtime SCRATCH / IDENTITY base overrides
            (word addr). The three scratch sub-buffers (V.T, score, scaled_q) are re-based off
            ``gpr_scratch_addr`` at runtime.

        Layout contract:
          Q    = ``[batch, head_dim]``
          K/V  = ``[aligned_seq_len, head_dim]``
          bias = ``[batch, aligned_seq_len]`` (full-matrix bias)
          out  = ``[batch, head_dim]``

        Scratch layout:
          ``SCRATCH + 0``                                      -> V.T      ``[head_dim, aligned_seq_len]``
          ``SCRATCH + head_dim*aligned_seq_len*2``             -> score/P  ``[aligned_seq_len, aligned_seq_len]``
          ``SCRATCH + (head_dim+aligned_seq_len)*aligned_seq_len*2``
                                                                 -> scaled_q ``[batch, head_dim]``

        When either dimension GPR is provided, the dynamic path is used. Optional address GPRs
        source Q/K/V/bias/output base addresses and require the dynamic path.
        """
        _addr_gprs = (gpr_q_addr, gpr_k_addr, gpr_v_addr, gpr_bias_addr, gpr_out_addr,
                      gpr_head_dim_reg, gpr_scale_reg, gpr_scratch_addr, gpr_identity_addr)
        if gpr_batch_reg is None and gpr_aligned_seq_len_reg is None and not any(g is not None for g in _addr_gprs):
            if pv_head_dim is not None:
                raise ValueError(
                    "unified_attention_core: pv_head_dim requires the dynamic "
                    "path (pass gpr_batch_reg/gpr_aligned_seq_len_reg); "
                    "unified_attention_core_legacy does not implement it")
            return self.unified_attention_core_legacy(
                batch=batch,
                aligned_seq_len=aligned_seq_len,
                head_dim=head_dim,
                Q_DRAM_ADDR=Q_DRAM_ADDR,
                K_DRAM_ADDR=K_DRAM_ADDR,
                V_DRAM_ADDR=V_DRAM_ADDR,
                BIAS_DRAM_ADDR=BIAS_DRAM_ADDR,
                OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
                SCRATCH_DRAM_ADDR=SCRATCH_DRAM_ADDR,
                IDENTITY_DRAM_ADDR=IDENTITY_DRAM_ADDR,
                q_scale=q_scale,
                q_pre_scaled=q_pre_scaled,
                formats=formats,
                v_format=v_format, scratch_format=scratch_format, identity_format=identity_format,
            )
        if any(g is not None for g in _addr_gprs) and (gpr_batch_reg is None or gpr_aligned_seq_len_reg is None):
            raise ValueError("unified_attention_core: gpr_*_addr require both gpr_batch_reg and gpr_aligned_seq_len_reg")
        return self.unified_attention_core_dynamic(
            batch=batch,
            aligned_seq_len=aligned_seq_len,
            head_dim=head_dim,
            Q_DRAM_ADDR=Q_DRAM_ADDR,
            K_DRAM_ADDR=K_DRAM_ADDR,
            V_DRAM_ADDR=V_DRAM_ADDR,
            BIAS_DRAM_ADDR=BIAS_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
            SCRATCH_DRAM_ADDR=SCRATCH_DRAM_ADDR,
            IDENTITY_DRAM_ADDR=IDENTITY_DRAM_ADDR,
            gpr_batch_reg=gpr_batch_reg,
            gpr_aligned_seq_len_reg=gpr_aligned_seq_len_reg,
            gpr_q_addr=gpr_q_addr,
            gpr_k_addr=gpr_k_addr,
            gpr_v_addr=gpr_v_addr,
            gpr_bias_addr=gpr_bias_addr,
            gpr_out_addr=gpr_out_addr,
            gpr_head_dim_reg=gpr_head_dim_reg,
            gpr_scale_reg=gpr_scale_reg,
            gpr_scratch_addr=gpr_scratch_addr,
            gpr_identity_addr=gpr_identity_addr,
            q_scale=q_scale,
            q_pre_scaled=q_pre_scaled,
            pv_head_dim=pv_head_dim,
            formats=formats,
            v_format=v_format, scratch_format=scratch_format, identity_format=identity_format,
        )

    def unified_attention_core_legacy(
        self,
        batch: int,
        aligned_seq_len: int,
        head_dim: int,
        Q_DRAM_ADDR: int,
        K_DRAM_ADDR: int,
        V_DRAM_ADDR: int,
        BIAS_DRAM_ADDR: int,
        OUTPUT_DRAM_ADDR: int,
        SCRATCH_DRAM_ADDR: int,
        IDENTITY_DRAM_ADDR: int = None,
        q_scale: float = None,
        q_pre_scaled: bool = False,
        *, formats: Optional[TensorFormats] = None, v_format=None, scratch_format=None, identity_format=None,
    ) -> int:
        """Compile static attention with FP16 logits/probabilities by default.

        ``scratch_format=StorageFormat.BF16`` selects BF16 logits/probabilities; input
        and output ownership follows :meth:`unified_attention_core`.
        """
        formats, v_format, scratch_format, identity_format, scaled_q_format = self._resolve_attention_formats(
            formats, v_format, scratch_format, identity_format, q_pre_scaled)
        bytes_per_element = 2
        if batch <= 0 or aligned_seq_len <= 0 or head_dim <= 0:
            raise ValueError(f"unified_attention_core_legacy: invalid dims batch={batch}, aligned_seq_len={aligned_seq_len}, head_dim={head_dim}")
        if batch > aligned_seq_len:
            raise ValueError(f"unified_attention_core_legacy: batch must be <= aligned_seq_len, got batch={batch}, aligned_seq_len={aligned_seq_len}")
        if aligned_seq_len % UE_VECTOR_SIZE != 0:
            raise ValueError(f"unified_attention_core_legacy: aligned_seq_len must be a multiple of {UE_VECTOR_SIZE}, got {aligned_seq_len}")

        v_t_dram_addr = SCRATCH_DRAM_ADDR
        score_dram_addr = v_t_dram_addr + head_dim * aligned_seq_len * bytes_per_element
        scaled_q_dram_addr = score_dram_addr + aligned_seq_len * aligned_seq_len * bytes_per_element

        self.bf16_transpose_core(
            M=aligned_seq_len,
            N=head_dim,
            INPUT_DRAM_ADDR=V_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=v_t_dram_addr,
            IDENTITY_DRAM_ADDR=IDENTITY_DRAM_ADDR,
            formats=formats.with_formats(a=v_format, b=identity_format, output=v_format),
        )
        if q_pre_scaled:
            total_flops = 0
        else:
            total_flops = self.eltwise_core_dram(
                M=batch,
                N=head_dim,
                dram_a=Q_DRAM_ADDR,
                dram_b=None,
                dram_out=scaled_q_dram_addr,
                mode=UE_MODE.MUL_BROADCAST,
                scalar=(q_scale if q_scale is not None else 1.0 / math.sqrt(head_dim)),
                formats=formats.with_formats(output=scaled_q_format),
            )
        score_q_dram_addr = Q_DRAM_ADDR if q_pre_scaled else scaled_q_dram_addr
        total_flops += self.matmat_mul_core(
            M=batch,
            K=head_dim,
            N=aligned_seq_len,
            A_DRAM_ADDR=score_q_dram_addr,
            B_DRAM_ADDR=K_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=score_dram_addr,
            softmax_enable=True,
            C_DRAM_ADDR=BIAS_DRAM_ADDR,
            bias_mode="full_matrix",
            formats=formats.with_formats(a=scaled_q_format, output=scratch_format),
        )
        total_flops += self.matmat_mul_core(
            M=batch,
            K=aligned_seq_len,
            N=head_dim,
            A_DRAM_ADDR=score_dram_addr,
            B_DRAM_ADDR=v_t_dram_addr,
            OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
            formats=formats.with_formats(a=scratch_format, b=v_format),
        )
        print(f"unified_attention_core_legacy: batch={batch}, aligned_seq_len={aligned_seq_len}, head_dim={head_dim}, FLOPS={total_flops / 1e9:.6f} G")
        return total_flops

    def unified_attention_core_dynamic(
        self,
        batch: int,
        aligned_seq_len: int,
        head_dim: int,
        Q_DRAM_ADDR: int,
        K_DRAM_ADDR: int,
        V_DRAM_ADDR: int,
        BIAS_DRAM_ADDR: int,
        OUTPUT_DRAM_ADDR: int,
        SCRATCH_DRAM_ADDR: int,
        IDENTITY_DRAM_ADDR: int = None,
        gpr_batch_reg: int = None,
        gpr_aligned_seq_len_reg: int = None,
        gpr_q_addr: int = None,
        gpr_k_addr: int = None,
        gpr_v_addr: int = None,
        gpr_bias_addr: int = None,
        gpr_out_addr: int = None,
        gpr_head_dim_reg: int = None,
        gpr_scale_reg: int = None,
        gpr_scratch_addr: int = None,
        gpr_identity_addr: int = None,
        q_scale: float = None,
        q_pre_scaled: bool = False,
        V_T_DRAM_ADDR: int = None,
        pv_head_dim: int = None,
        *, formats: Optional[TensorFormats] = None, v_format=None, scratch_format=None, identity_format=None,
    ) -> int:
        """Compile runtime attention with FP16 logits/probabilities by default.

        ``scratch_format=StorageFormat.BF16`` selects BF16 logits/probabilities; input
        and output ownership follows :meth:`unified_attention_core`.

        ``V_T_DRAM_ADDR`` (optional, static-address path only): DRAM address of an
        ALREADY-TRANSPOSED V, laid out ``[head_dim, aligned_seq_len]`` row-major --
        exactly what this core's own ``bf16_transpose_core`` step writes into the
        head of ``SCRATCH_DRAM_ADDR``. When given, that transpose is SKIPPED and the
        context matmul reads its B operand from here instead; the scratch layout
        (score plane, scaled Q) is unchanged and the V^T slot of the scratch is
        simply left unused. The caller owns the buffer's contents and coherence.
        Use when the same V is attended by many calls (several engines, several
        steps) so the transpose is done once instead of once per call.

        ``pv_head_dim`` (optional, defaults to ``head_dim``): output width of
        ONLY the final P @ V context matmul. ``head_dim`` itself must stay
        padded to a vector multiple everywhere else in this core -- it is the
        CONTRACTION dim of the score matmul (Q @ K^T), which the matmul core
        always requires vector-aligned, and it is what the V-transpose step's own
        N must be vector-aligned to. But P @ V contracts over aligned_seq_len, not
        head_dim -- head_dim is only that matmul's OUTPUT width, which has no
        vector-alignment rule unless softmax_enable is set (it never is here) -- so this one
        matmul can write the real, unpadded head_dim if the caller passes it.
        V^T is unaffected (still built at the full padded head_dim, since the
        transpose itself needs that); the context matmul simply reads fewer of
        its rows as B, and writes fewer output columns, leaving
        ``OUTPUT_DRAM_ADDR``'s columns [pv_head_dim, head_dim) untouched --
        the caller must zero those once, since nothing here writes them again
        (see qwen2.5_omni_7b_vision.py's vision_tensor_init for the pattern:
        the same one-time zero-init this session already added for VIS_QK/
        VIS_V's own pad lanes).
        """
        formats, v_format, scratch_format, identity_format, scaled_q_format = self._resolve_attention_formats(
            formats, v_format, scratch_format, identity_format, q_pre_scaled)
        pv_n = head_dim if pv_head_dim is None else pv_head_dim
        if pv_n > head_dim:
            raise ValueError(
                f"unified_attention_core_dynamic: pv_head_dim={pv_n} must be "
                f"<= head_dim={head_dim} (V^T only has head_dim real rows)")
        bytes_per_element = 2
        if batch > aligned_seq_len:
            raise ValueError(f"unified_attention_core_dynamic: batch must be <= aligned_seq_len, got batch={batch}, aligned_seq_len={aligned_seq_len}")
        if aligned_seq_len % UE_VECTOR_SIZE != 0:
            raise ValueError(f"unified_attention_core_dynamic: aligned_seq_len must be a multiple of {UE_VECTOR_SIZE}, got {aligned_seq_len}")
        allocated_regs = []
        def _alloc():
            r = self.alloc_isa_reg(); allocated_regs.append(r); return r
        if gpr_batch_reg is None:
            gpr_batch_reg = _alloc()
            self.generate_instruction_add_set(gpr_batch_reg, batch)
        if gpr_aligned_seq_len_reg is None:
            gpr_aligned_seq_len_reg = _alloc()
            self.generate_instruction_add_set(gpr_aligned_seq_len_reg, aligned_seq_len)

        # head_dim register. When the caller passes gpr_head_dim_reg, head_dim is *runtime* and the
        # score/PV matmuls plus the V transpose and Q pre-scale all take it as a register (the transpose
        # then uses its dynamic-N path and the pre-scale its dynamic-N eltwise). Otherwise head_dim is a
        # compile-time constant: head_dim_reg still holds it (the matmuls always take all three dims as
        # registers), but the transpose bakes N=head_dim (its validated dynamic-M / compile-time-N path)
        # and the Q pre-scale runs as an N-baked PBI broadcast, avoiding the HW-unvalidated dynamic-N
        # transpose for the common constant-head_dim case (e.g. gemma, head_dim=256).
        head_dim_runtime = gpr_head_dim_reg is not None
        if head_dim_runtime:
            head_dim_reg = gpr_head_dim_reg
        else:
            head_dim_reg = _alloc()
            self.generate_instruction_add_set(head_dim_reg, head_dim)
        sub_hd_n_reg = head_dim_reg if head_dim_runtime else None  # gpr_N_reg for transpose / pre-scale

        # Scratch sub-buffers. Offsets are compile-time (from the template head_dim / aligned_seq_len);
        # when gpr_scratch_addr is supplied they are re-based off the runtime scratch word address by
        # adding those constant word offsets, so one captured program can place the scratch anywhere.
        # NOTE: with a runtime aligned_seq_len the compile-time ``aligned_seq_len`` MUST be the maximum
        # the runtime value can take (e.g. gemma's FLASH_ATTN_ROWS), so these offsets reserve the max
        # footprint and the sub-buffers never overlap at a smaller runtime length.
        v_t_dram_addr = SCRATCH_DRAM_ADDR
        score_dram_addr = v_t_dram_addr + head_dim * aligned_seq_len * bytes_per_element
        scaled_q_dram_addr = score_dram_addr + aligned_seq_len * aligned_seq_len * bytes_per_element
        v_t_reg = score_reg = scaled_q_reg = None
        if gpr_scratch_addr is not None:
            off_score_w = (head_dim * aligned_seq_len * bytes_per_element) >> 3          # words
            off_scaled_q_w = off_score_w + ((aligned_seq_len * aligned_seq_len * bytes_per_element) >> 3)
            v_t_reg = _alloc();     self.generate_instruction_add_imm(src_reg_idx=gpr_scratch_addr, immediate_value=0, dst_reg_idx=v_t_reg)
            score_reg = _alloc();   self.generate_instruction_add_imm(src_reg_idx=gpr_scratch_addr, immediate_value=off_score_w, dst_reg_idx=score_reg)
            scaled_q_reg = _alloc(); self.generate_instruction_add_imm(src_reg_idx=gpr_scratch_addr, immediate_value=off_scaled_q_w, dst_reg_idx=scaled_q_reg)

        if V_T_DRAM_ADDR is not None:
            assert gpr_scratch_addr is None and gpr_v_addr is None, (
                "unified_attention_core_dynamic: V_T_DRAM_ADDR is a static-address "
                "option; it cannot be combined with gpr_scratch_addr / gpr_v_addr")
            v_t_dram_addr = V_T_DRAM_ADDR      # caller-built V^T; skip the transpose
        else:
            self.bf16_transpose_core(
                M=aligned_seq_len,
                N=head_dim,
                INPUT_DRAM_ADDR=V_DRAM_ADDR,
                OUTPUT_DRAM_ADDR=v_t_dram_addr,
                IDENTITY_DRAM_ADDR=IDENTITY_DRAM_ADDR,
                gpr_M_reg=gpr_aligned_seq_len_reg,
                gpr_N_reg=sub_hd_n_reg,
                gpr_input_addr=gpr_v_addr,
                gpr_out_addr=v_t_reg,
                gpr_identity_addr=gpr_identity_addr,
                formats=formats.with_formats(a=v_format, b=identity_format, output=v_format),
            )
        if q_pre_scaled:
            total_flops = 0
        else:
            total_flops = self.eltwise_core_dram(
                M=batch,
                N=head_dim,
                dram_a=Q_DRAM_ADDR,
                dram_b=None,
                dram_out=scaled_q_dram_addr,
                mode=UE_MODE.MUL_BROADCAST,
                scalar=(q_scale if q_scale is not None else 1.0 / math.sqrt(head_dim)),
                gpr_M_reg=gpr_batch_reg,
                gpr_N_reg=sub_hd_n_reg,   # runtime head_dim -> dynamic eltwise; else N-baked PBI broadcast
                gpr_a_addr=gpr_q_addr,
                gpr_out_addr=scaled_q_reg,
                gpr_scalar_reg=gpr_scale_reg,   # runtime scale override (host-primed); None -> baked scalar
                formats=formats.with_formats(output=scaled_q_format),
            )
        score_q_dram_addr = Q_DRAM_ADDR if q_pre_scaled else scaled_q_dram_addr
        score_q_reg = gpr_q_addr if q_pre_scaled else scaled_q_reg
        total_flops += self.matmat_mul_core(
            M=batch,
            K=head_dim,
            N=aligned_seq_len,
            A_DRAM_ADDR=score_q_dram_addr,
            B_DRAM_ADDR=K_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=score_dram_addr,
            softmax_enable=True,
            C_DRAM_ADDR=BIAS_DRAM_ADDR,
            bias_mode="full_matrix",
            gpr_M_reg=gpr_batch_reg,
            gpr_K_reg=head_dim_reg,
            gpr_N_reg=gpr_aligned_seq_len_reg,
            gpr_a_addr=score_q_reg,
            gpr_b_addr=gpr_k_addr,
            gpr_out_addr=score_reg,
            gpr_c_addr=gpr_bias_addr,
            formats=formats.with_formats(a=scaled_q_format, output=scratch_format),
        )
        total_flops += self.matmat_mul_core(
            M=batch,
            K=aligned_seq_len,
            N=pv_n,
            A_DRAM_ADDR=score_dram_addr,
            B_DRAM_ADDR=v_t_dram_addr,
            OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
            gpr_M_reg=gpr_batch_reg,
            gpr_K_reg=gpr_aligned_seq_len_reg,
            # NOT head_dim_reg for N: that holds the full (possibly padded)
            # head_dim, used by the transpose/pre-scale above. pv_n may be
            # narrower, so N gets its own GPR -- auto-allocated and released
            # by the matmat_mul_core dispatcher since gpr_N_reg is left unset
            # here.
            # gpr_out_row_stride_reg IS head_dim_reg, though: by API contract
            # ("out = [batch, head_dim]") the caller's OUTPUT_DRAM_ADDR buffer
            # has row pitch head_dim regardless of how many columns pv_n
            # writes -- without this the matmul defaults to a row stride of N
            # (=pv_n) and packs every row densely at the NARROW width, which
            # scrambles every row after the first into the wrong caller-buffer
            # offset (the exact same class of bug the qkv_proj scatter hit
            # this session: writing a narrower N into a wider destination
            # needs its own stride, every time, with no exception -- there is
            # no default that is ever correct here).
            gpr_out_row_stride_reg=head_dim_reg,
            gpr_a_addr=score_reg,
            gpr_b_addr=v_t_reg,
            gpr_out_addr=gpr_out_addr,
            formats=formats.with_formats(a=scratch_format, b=v_format),
        )
        for _ in allocated_regs:
            self.release_isa_reg()
        print(f"unified_attention_core_dynamic: batch={batch}, aligned_seq_len={aligned_seq_len}, head_dim={head_dim}, FLOPS={total_flops / 1e9:.6f} G")
        return total_flops

    def quantized_matmat_core(self, M: int, K: int, N: int, A_DRAM_ADDR: int, B_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, SCALE_DRAM_ADDR: int, C_DRAM_ADDR: int = None, bias_mode: str = "broadcast_N", data_type: TYPE = None, gelu_enable: bool = False, silu_enable: bool = False, sigmoid_enable: bool = False, clamp_enable: bool = False, log_enable: bool = False, write_back_disable: bool = False,
                              gpr_M_reg: Optional[int] = None, gpr_K_reg: Optional[int] = None, gpr_N_reg: Optional[int] = None,
                              gpr_a_addr: Optional[int] = None, gpr_b_addr: Optional[int] = None,
                              gpr_out_addr: Optional[int] = None, gpr_scale_addr: Optional[int] = None,
                              gpr_c_addr: Optional[int] = None, *,
                              clamp_min: float = 0.0,
                              clamp_max: float = float("inf"),
                              gpr_out_row_stride_reg: Optional[int] = None,
                              formats: Optional[TensorFormats] = None) -> None:
        """Quantized matrix-matrix multiplication core (1-pass streaming quantized dot).

        Dispatches on whether runtime-dimension GPRs are supplied:

        - any of ``gpr_M_reg`` / ``gpr_K_reg`` / ``gpr_N_reg`` given: :meth:`quantized_matmat_core_dynamic`
          — **fully dynamic** (runtime M/K/N + GPR DRAM bases), still 1-pass. M==1 is the folded gemma
          decoder path: one captured body serves every layer via per-layer GPR addresses, and the
          1-pass streaming dot keeps it at legacy throughput (vs the 2-pass dequantize path of
          :meth:`matmat_mul_core_dynamic`); this M==1 path is HW-validated. M>1 uses a newer general
          M-tiling path (see :meth:`quantized_matmat_core_dynamic`) that is EXPERIMENTAL /
          HW-UNVALIDATED. Missing dimension GPRs are auto-allocated + seeded. The M>1 loop nest is
          sized entirely from ``gpr_M_reg`` (no compile-time M is emitted), so **one M>1 build serves
          every prefill length** ``M >= 1`` at run time; the compile-time ``M`` only selects the path.
          N and K are likewise runtime; only the large-K strip-width regime is fixed at capture time
          (see :meth:`quantized_matmat_core_dynamic` — "What is runtime-dynamic vs baked").
        - none given (default): :meth:`quantized_matmat_core_legacy` — the compile-time-tiled static path.

        Both paths now support bias (``C_DRAM_ADDR`` set), in ``broadcast_N`` and ``full_matrix``
        modes; ``gpr_c_addr`` sources the bias DRAM base from a GPR on the dynamic path.

        Args:
            M: batch dimension (number of input vectors)
            K: inner dimension (vector length), must be a multiple of UE_VECTOR_SIZE
            N: outer dimension (matrix height), must be a multiple of UE_VECTOR_SIZE
            A_DRAM_ADDR: DRAM address of input matrix
            B_DRAM_ADDR: DRAM address of weight matrix
            OUTPUT_DRAM_ADDR: DRAM address of output matrix
            C_DRAM_ADDR: DRAM address of bias matrix (None disables bias)
            bias_mode: "broadcast_N" (length-N vector, shared across rows) or
                "full_matrix" (M×N, per-row slice)
            data_type: data type
            SCALE_DRAM_ADDR: DRAM address of scale matrix
            gelu_enable: enable gelu
            silu_enable: enable silu
            clamp_enable: enable clamp with clamp_min/clamp_max (defaults to ReLU)
            log_enable: enable log with a default 1e-3 input floor
            clamp_min: clamp lower bound; when positive, also overrides the log input floor
            clamp_max: clamp upper bound (ignored for log)
            gpr_*_reg / gpr_*_addr: runtime dims / DRAM bases (dynamic path); see
                :meth:`quantized_matmat_core_dynamic`. ``gpr_c_addr`` requires a bias
                (``C_DRAM_ADDR``) and a dimension GPR.
            gpr_out_row_stride_reg: dynamic path only -- GPR holding the OUTPUT row pitch in
                elements, when the result is a column block of a wider ``[M, N_full]`` buffer
                (``OUTPUT_DRAM_ADDR`` then points at the block's first column). Omit for a
                dense ``[M, N]`` result.
        """
        formats = self._resolve_tensor_formats(formats)
        _addr_gprs = (gpr_a_addr, gpr_b_addr, gpr_out_addr, gpr_scale_addr, gpr_c_addr)
        if gpr_M_reg is not None or gpr_K_reg is not None or gpr_N_reg is not None:
            allocated = []
            if gpr_K_reg is None:
                gpr_K_reg = self.alloc_isa_reg(); self.generate_instruction_add_set(gpr_K_reg, K); allocated.append('K')
            if gpr_N_reg is None:
                gpr_N_reg = self.alloc_isa_reg(); self.generate_instruction_add_set(gpr_N_reg, N); allocated.append('N')
            if gpr_M_reg is None:
                gpr_M_reg = self.alloc_isa_reg(); self.generate_instruction_add_set(gpr_M_reg, M); allocated.append('M')
            flops = self.quantized_matmat_core_dynamic(
                M=M, K=K, N=N, A_DRAM_ADDR=A_DRAM_ADDR, B_DRAM_ADDR=B_DRAM_ADDR,
                OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR, SCALE_DRAM_ADDR=SCALE_DRAM_ADDR,
                C_DRAM_ADDR=C_DRAM_ADDR, bias_mode=bias_mode,
                gpr_M_reg=gpr_M_reg, gpr_K_reg=gpr_K_reg, gpr_N_reg=gpr_N_reg,
                gpr_a_addr=gpr_a_addr, gpr_b_addr=gpr_b_addr, gpr_out_addr=gpr_out_addr,
                gpr_scale_addr=gpr_scale_addr, gpr_c_addr=gpr_c_addr,
                data_type=data_type, gelu_enable=gelu_enable, silu_enable=silu_enable, sigmoid_enable=sigmoid_enable,
                clamp_enable=clamp_enable, log_enable=log_enable, write_back_disable=write_back_disable,
                clamp_min=clamp_min, clamp_max=clamp_max,
                gpr_out_row_stride_reg=gpr_out_row_stride_reg,
                formats=formats,
            )
            for _ in allocated:
                self.release_isa_reg()
            return flops
        if any(r is not None for r in _addr_gprs):
            raise ValueError("quantized_matmat_core: gpr_*_addr require a dimension GPR (set gpr_M_reg/gpr_K_reg/gpr_N_reg)")
        if gpr_out_row_stride_reg is not None:
            raise ValueError("quantized_matmat_core: gpr_out_row_stride_reg requires a dimension GPR (dynamic path only)")
        return self.quantized_matmat_core_legacy(
            M=M, K=K, N=N, A_DRAM_ADDR=A_DRAM_ADDR, B_DRAM_ADDR=B_DRAM_ADDR,
            OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR, SCALE_DRAM_ADDR=SCALE_DRAM_ADDR,
            C_DRAM_ADDR=C_DRAM_ADDR, bias_mode=bias_mode, data_type=data_type,
            gelu_enable=gelu_enable, silu_enable=silu_enable, sigmoid_enable=sigmoid_enable,
            clamp_enable=clamp_enable, log_enable=log_enable, write_back_disable=write_back_disable,
            clamp_min=clamp_min, clamp_max=clamp_max,
            formats=formats,
        )

    def quantized_matmat_core_legacy(self, M: int, K: int, N: int, A_DRAM_ADDR: int, B_DRAM_ADDR: int,
                                     OUTPUT_DRAM_ADDR: int, SCALE_DRAM_ADDR: int, C_DRAM_ADDR: int = None,
                                     bias_mode: str = "broadcast_N", data_type: TYPE = None,
                                     gelu_enable: bool = False, silu_enable: bool = False,
                                     sigmoid_enable: bool = False, clamp_enable: bool = False,
                                     log_enable: bool = False, write_back_disable: bool = False, *,
                                     clamp_min: float = 0.0,
                                     clamp_max: float = float("inf"),
                                     formats: Optional[TensorFormats] = None) -> int:
        """Compile-time-tiled static quantized matmul (A @ Bᵀ), 1-pass streaming quantized dot.

        The default (no runtime-dimension GPRs) path of :meth:`quantized_matmat_core`.

        Per (M-tile, N-strip) the scale strip is loaded into scale BRAM **once** and reused across all
        of the tile's rows (the scales are identical for every row of an N-strip and the dot never
        mutates scale BRAM), matching :meth:`quantized_matmat_core_dynamic`'s M>1 path — the scale DMA
        count is 1 per strip rather than 1 per row.

        Clamp bounds and a positive log input floor match
        :meth:`quantized_matmat_core_dynamic`; defaults preserve ReLU and the
        historical 1e-3 log floor.
        """
        formats = self._resolve_tensor_formats(formats)
        bytes_per_element = 2
        if M <= 0 or K <= 0 or K % UE_VECTOR_SIZE:
            raise ValueError("quantized_matmat_core_legacy: M must be positive and K a positive vector multiple")
        if N <= 0 or (M > 1 and not write_back_disable and N % (ISA_DRAM_ALIGN_BYTES // bytes_per_element)):
            raise ValueError("quantized_matmat_core_legacy: N must be positive and multi-row output rows must be 8-byte aligned")

        bias_enable = False
        if C_DRAM_ADDR is not None:
            bias_enable = True

        if bias_enable:
            assert bias_mode in ("broadcast_N", "full_matrix"), f"bias_mode={bias_mode} must be either 'broadcast_N' or 'full_matrix'"

        if data_type in (TYPE.INT2, TYPE.IF4, TYPE.IF8, TYPE.TQ4):
            assert SCALE_DRAM_ADDR is not None, "SCALE_DRAM_ADDR must be provided when data_type is IF4, IF8 or TQ4"

        assert sum([gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable]) <= 1, "only one activation can be True"

        lalu_mode, lalu_a, lalu_b = self._matmul_activation(
            gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable,
            clamp_min, clamp_max, formats=formats)

        # We put entire input matrix into URAM_A, and entire output matrix into URAM_B

        N_chunk = min(
            (SCALE_BRAM_ELEMENTS // K) * UE_VECTOR_SIZE,
            N,
            BIAS_BRAM_ELEMENTS,
        )
        N_chunk_aligned = None
        if N_chunk < UE_VECTOR_SIZE:
            # A partial output row still computes every dot over all vector
            # lanes. At 128 lanes, the 8B MLP's K=12288 fits 64 columns of
            # group-128 scales; jumping directly to 32 doubles strip overhead.
            N_chunk = next((width for width in (64, 32, 16)
                            if ue_axi_beat_bf16_elems() <= width < UE_VECTOR_SIZE and N >= width
                            and (width * K) // UE_VECTOR_SIZE <= SCALE_BRAM_ELEMENTS), None)
            if N_chunk is None:
                raise ValueError(
                    "quantized_matmat_core_legacy: no partial "
                    f"column strip fits scale BRAM for K={K}")
        if N_chunk % UE_VECTOR_SIZE:
            N_chunk_aligned = ((N_chunk + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

        output_row_width = N_chunk if N_chunk_aligned is None else N_chunk_aligned
        M_chunk = min(M, URAM_FULL_ELEMENTS // (K + output_row_width))
        if M_chunk < 1:
            raise ValueError(
                f"quantized_matmat_core_legacy: K={K} leaves no URAM "
                "space for an output row")

        assert (N * K) % UE_VECTOR_SIZE == 0, f"(N * K={N * K}) must be a multiple of UE_VECTOR_SIZE={UE_VECTOR_SIZE}"

        print(f"M_chunk={M_chunk}, N_chunk={N_chunk}, "
              f"N_chunk_aligned={N_chunk_aligned}")


        max_clear_en = 1
        for M_chunk_idx, M_chunk_size in self.chunk_ranges(M, M_chunk):
            # transfer M_chunk_size x K elements to URAM_A
            self.accelerator_memory_to_sram(accelerator_dram_address=A_DRAM_ADDR + M_chunk_idx * K * bytes_per_element,
                                            sram_address=0x00000,
                                            element_size=M_chunk_size * K)

            for N_chunk_idx, N_take_size in self.chunk_ranges(N, N_chunk):
                output_row_stride = ((N_take_size + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE) * UE_VECTOR_SIZE

                if bias_enable and bias_mode == "broadcast_N":
                    self.accelerator_memory_to_bias_sram(accelerator_dram_address=C_DRAM_ADDR + N_chunk_idx * bytes_per_element,
                                                        element_size=N_take_size)

                # Scale strip and the quantized-B DRAM offset are invariant across the rows of this
                # N-strip (they depend only on N_chunk_idx / N_take_size, and the dot never mutates
                # scale BRAM), so load the scales ONCE per strip instead of once per row — matching
                # quantized_matmat_core_dynamic's M>1 path and cutting the scale DMA count by
                # M_chunk_size.
                self.accelerator_memory_to_scale_sram(accelerator_dram_address=SCALE_DRAM_ADDR + ((N_chunk_idx * K) // UE_VECTOR_SIZE) * bytes_per_element,
                                                    element_size=(N_take_size * K) // UE_VECTOR_SIZE)

                dma_offset = ue_weight_bytes(N_chunk_idx * K, data_type)

                for vector_idx in range(M_chunk_size): # for each input vector

                    if bias_enable and bias_mode == "full_matrix":
                        self.accelerator_memory_to_bias_sram(accelerator_dram_address=C_DRAM_ADDR + ((M_chunk_idx + vector_idx) * N + N_chunk_idx) * bytes_per_element,
                                                            element_size=N_take_size)

                    self.start_queue_for_dot_product_operation(max_clear_en=max_clear_en,
                                                                fmax_context_addr=0,
                                                                vector_sram_start_addr=0x00000 + vector_idx * K * bytes_per_element,
                                                                output_sram_wb_addr=URAM_B_BASE + vector_idx * output_row_stride * bytes_per_element,
                                                                K=K,
                                                                N=N_take_size,
                                                                dma_start_addr=B_DRAM_ADDR + dma_offset,
                                                                data_type=data_type,
                                                                bias_enable=bias_enable,
                                                                lalu_mode=lalu_mode,
                                                                lalu_a=lalu_a,
                                                                lalu_b=lalu_b, formats=formats)
                    max_clear_en = 0

                if not write_back_disable and N_take_size == output_row_stride:
                    self.sram_to_accelerator_memory(sram_address=URAM_B_BASE,
                                                    accelerator_dram_address=OUTPUT_DRAM_ADDR + (M_chunk_idx * N + N_chunk_idx) * bytes_per_element,
                                                    element_size=M_chunk_size * N_take_size,
                                                    stride_bytes_per_chunk=N_take_size * bytes_per_element,
                                                    stride_jump_bytes=N * bytes_per_element)
                elif not write_back_disable:
                    # Partial DOT_PRODUCT outputs occupy padded vector rows.
                    # Copy only the valid elements from each padded row.
                    for vector_idx in range(M_chunk_size):
                        self.sram_to_accelerator_memory(
                            sram_address=(URAM_B_BASE
                                          + vector_idx * output_row_stride
                                          * bytes_per_element),
                            accelerator_dram_address=(
                                OUTPUT_DRAM_ADDR
                                + ((M_chunk_idx + vector_idx) * N
                                   + N_chunk_idx) * bytes_per_element),
                            element_size=N_take_size,
                        )

        total_flops = 2 * M * N * K
        if bias_enable:
            total_flops += M * N
        if gelu_enable or silu_enable:
            total_flops += 4 * M * N
        if clamp_enable:
            total_flops += M * N
        if log_enable:
            total_flops += 2 * M * N
        return total_flops

    def quantized_matmat_core_dynamic(self, M: int, K: int, N: int,
                                      A_DRAM_ADDR: int, B_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, SCALE_DRAM_ADDR: int,
                                      gpr_M_reg: int, gpr_K_reg: int, gpr_N_reg: int,
                                      gpr_a_addr: Optional[int] = None, gpr_b_addr: Optional[int] = None,
                                      gpr_out_addr: Optional[int] = None, gpr_scale_addr: Optional[int] = None,
                                      C_DRAM_ADDR: Optional[int] = None, bias_mode: str = "broadcast_N",
                                      gpr_c_addr: Optional[int] = None,
                                      data_type: TYPE = None, gelu_enable: bool = False, silu_enable: bool = False,
                                      sigmoid_enable: bool = False, clamp_enable: bool = False, log_enable: bool = False,
                                      clamp_min: float = 0.0, clamp_max: float = float("inf"),
                                      write_back_disable: bool = False,
                                      *, gpr_out_row_stride_reg: Optional[int] = None,
                                      formats: Optional[TensorFormats] = None) -> int:
        """1-pass streaming quantized matmul (A @ Bᵀ), IF4/IF8/TQ4 weights straight through DOT_PRODUCT.

        Runtime-dynamic vs baked-at-capture:
          - M / N / K: fully runtime (``gpr_M_reg`` / ``gpr_N_reg`` / ``gpr_K_reg``); no dimension is
            emitted into an instruction. The M>1 loop nest is sized entirely from ``gpr_M_reg``, so ONE
            M>1 capture serves every prefill length M >= 1. Compile-time ``M`` only selects the path.
          - DRAM bases (A/B/out/scale/bias): runtime via ``gpr_*_addr`` (omit -> baked literal).
          - Fixed at capture time (Python ``if``): the code path (M==1 vs M>1, from ``M``) and the
            large-K strip regime + its writeback structure (from ``K``, see Large K below).

        Two paths, chosen by compile-time ``M``:
          - ``M == 1``: decode path. Per N-strip: load scales, one streaming DOT_PRODUCT vs the single
            A vector, outputs accumulate in URAM_B; one batched final DMA. ``single_strip`` (whole N in
            one strip) drops the loop + entry abs-jump. 2 loop-live PBI pointers. HW-validated.
          - ``M > 1``: M-tile / N-strip / per-row loop nest (URAM-capacity tiling, strided writeback);
            B re-streamed per row. 4 PBI pointers.

        Bias (``C_DRAM_ADDR`` set, ``gpr_c_addr`` for a runtime base): HW bias adder + a bias-BRAM load.
        ``broadcast_N`` loads once per N-strip; ``full_matrix`` loads per row. For M==1 both are
        identical (one row). One activation (gelu/silu/sigmoid/clamp/log) may fuse into the LALU.

        Large K (partial output rows): when a full vector row's scales exceed scale BRAM,
        choose the largest fitting power-of-two column strip, down to 16 columns. For 128 lanes,
        K=12288 uses 64 columns and group-128 scales, while each dot still uses all 128 lanes.
        Partial rows use per-strip/per-row writeback of the valid ``strip_w`` elements. The regime
        is fixed by compile-time K (runtime K must match it).
        """
        formats = self._resolve_tensor_formats(formats)
        fn = "quantized_matmat_core_dynamic"
        assert self.is_capture_on, f"{fn}() requires active capture"
        if data_type not in (TYPE.INT2, TYPE.IF4, TYPE.IF8, TYPE.TQ4):
            raise ValueError(f"{fn}: data_type must be IF4/IF8/TQ4, got {data_type!r}")
        if M < 1:
            raise ValueError(f"{fn}: M must be >= 1, got M={M}")
        if K % UE_VECTOR_SIZE != 0 or N % UE_VECTOR_SIZE != 0:
            raise ValueError(f"{fn}: K={K} and N={N} must be multiples of {UE_VECTOR_SIZE}")
        for _nm, _rg in (("gpr_M_reg", gpr_M_reg), ("gpr_K_reg", gpr_K_reg), ("gpr_N_reg", gpr_N_reg)):
            if _rg is None or not (1 <= _rg <= 63):
                raise ValueError(f"{fn}: {_nm} must be a GPR index 1..63, got {_rg}")
        if len({gpr_M_reg, gpr_K_reg, gpr_N_reg}) != 3:
            raise ValueError(f"{fn}: gpr_M_reg/gpr_K_reg/gpr_N_reg must be distinct")
        bias_enable = C_DRAM_ADDR is not None
        if bias_enable and bias_mode not in ("broadcast_N", "full_matrix"):
            raise ValueError(f"{fn}: bias_mode={bias_mode!r} must be 'broadcast_N' or 'full_matrix'")
        if gpr_c_addr is not None and not bias_enable:
            raise ValueError(f"{fn}: gpr_c_addr given but no bias (C_DRAM_ADDR is None)")
        self._validate_addr_gprs(fn, gpr_M_reg, {
            "gpr_a_addr": gpr_a_addr, "gpr_b_addr": gpr_b_addr,
            "gpr_out_addr": gpr_out_addr, "gpr_scale_addr": gpr_scale_addr,
            "gpr_c_addr": gpr_c_addr})
        for _nm, _rg in (("gpr_a_addr", gpr_a_addr), ("gpr_b_addr", gpr_b_addr),
                         ("gpr_out_addr", gpr_out_addr), ("gpr_scale_addr", gpr_scale_addr),
                         ("gpr_c_addr", gpr_c_addr)):
            if _rg is not None and _rg in (gpr_K_reg, gpr_N_reg):
                raise ValueError(f"{fn}: {_nm}={_rg} collides with gpr_K_reg/gpr_N_reg")
        if sum([gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable]) > 1:
            raise ValueError(f"{fn}: at most one activation may be enabled")
        if gpr_out_row_stride_reg is not None:
            # Output row pitch (elements) for a column block of a wider [M, N_full] buffer.
            # M==1 writes a single row, so the pitch never matters there.
            if not (1 <= gpr_out_row_stride_reg <= 63):
                raise ValueError(f"{fn}: gpr_out_row_stride_reg must be a GPR index 1..63, "
                                 f"got {gpr_out_row_stride_reg}")
            if gpr_out_row_stride_reg in (gpr_M_reg, gpr_K_reg, gpr_N_reg):
                raise ValueError(f"{fn}: gpr_out_row_stride_reg={gpr_out_row_stride_reg} "
                                 f"collides with a dimension GPR")
        # Match the static path: use full vector rows when their scales fit,
        # otherwise take the largest fitting partial output row. Inner-product
        # groups remain UE_VECTOR_SIZE wide in either case.
        K_rows_ct = K // UE_VECTOR_SIZE
        if K_rows_ct == 0:
            raise ValueError(f"{fn}: K={K} must be a positive multiple of {UE_VECTOR_SIZE}")
        if (SCALE_BRAM_ELEMENTS // K_rows_ct) >= UE_VECTOR_SIZE:
            strip_w = None          # main path: runtime vector-aligned N_chunk
            strip_w_log2 = None
        else:
            strip_w = next((width for width in (64, 32, 16)
                            if ue_axi_beat_bf16_elems() <= width < UE_VECTOR_SIZE
                            and K_rows_ct * width <= SCALE_BRAM_ELEMENTS), None)
            if strip_w is None:
                raise ValueError(
                    f"{fn}: K={K} too large — no partial column strip's scales fit the scale BRAM")
            strip_w_log2 = strip_w.bit_length() - 1

        # Activation -> LALU (baked into the dot descriptor; identical mapping to quantized_matmat_core).
        lalu_mode, lalu_a, lalu_b = self._matmul_activation(
            gelu_enable, silu_enable, sigmoid_enable, clamp_enable, log_enable,
            clamp_min, clamp_max, formats=formats)

        SRAM_A = 0x00000
        SRAM_B = URAM_B_BASE
        _, a_urow = self.sram_address_to_uram_address(SRAM_A)
        out_type, out_urow = self.sram_address_to_uram_address(SRAM_B)
        A_BASE_W = ue_35bit_addr_shifter(A_DRAM_ADDR)
        B_BASE_W = ue_35bit_addr_shifter(B_DRAM_ADDR)
        OUT_BASE_W = ue_35bit_addr_shifter(OUTPUT_DRAM_ADDR)
        SCALE_BASE_W = ue_35bit_addr_shifter(SCALE_DRAM_ADDR)
        C_BASE_W = ue_35bit_addr_shifter(C_DRAM_ADDR) if bias_enable else 0  # bias vector/matrix base (word addr)
        bias_adder = 1 if bias_enable else 0
        # Quantized B stream size follows lane count and packed element width (INT2/IF4/TQ4/IF8).
        b_dma_shift = ue_weight_bytes(UE_VECTOR_SIZE, data_type).bit_length() - 1   # n_take*K_rows << b_dma_shift bytes
        b_word_shift = b_dma_shift - 3                                 # bytes>>3 -> words (IF4:2, IF8:3)

        if M == 1:
            _alloc_list = []
            def _alloc():
                r = self.alloc_isa_reg(); _alloc_list.append(r); return r

            def _set(ptr, field, reg):
                self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)
            def _seed(dst, lit_w, gpr_base):
                if gpr_base is not None:
                    self.generate_instruction_add_imm(src_reg_idx=gpr_base, immediate_value=0, dst_reg_idx=dst)
                else:
                    self.generate_instruction_add_set(dst, lit_w)

            # For M==1 broadcast_N and full_matrix bias are byte-identical (one output row, rows_done==0):
            # both reduce to loading bias[cols_done .. cols_done+n_take) into bias BRAM per strip and
            # enabling the dot's bias adder. The bias DRAM cursor advances exactly like the scale cursor.

            if strip_w is None:
                # =============================== main path (vector-aligned N_chunk) ===============================
                K_rows_reg    = _alloc()   # K/lanes (dot depth)
                N_chunk_reg   = _alloc()   # column strip width (scale-BRAM bound, vector-aligned)
                N_counter_reg = _alloc()   # remaining columns
                n_take_reg    = _alloc()   # min(remaining, N_chunk)
                b_dram_reg    = _alloc()   # running quantized-B strip DRAM word cursor
                scale_dram_reg = _alloc()  # running scale strip DRAM word cursor
                out_urow_reg  = _alloc()   # running URAM_B output-row cursor (batched writeback)
                bias_dram_reg = _alloc() if bias_enable else None  # running bias DRAM word cursor
                s1 = _alloc()
                s2 = _alloc()

                # Compile-time N_chunk (the runtime tiling reproduces this from gpr_K_reg). ``single_strip``
                # collapses to one straight-line strip when the whole N fits one column tile — no entry
                # abs-jump / i-cache refill and no strip loop. Correct while runtime N <= this N_chunk, which
                # holds when runtime N == the compile-time template (the gemma constant-dim decode contract;
                # every dim it passes is a model constant equal to the baked value).
                ct_N_chunk = min(N, (SCALE_BRAM_ELEMENTS // K_rows_ct // UE_VECTOR_SIZE) * UE_VECTOR_SIZE)
                single_strip = (N <= ct_N_chunk)

                # ----- Phase 1: runtime tiling. K_rows is always needed; N_chunk (3 startup divides) only
                # for the multi-strip loop, so single_strip skips it. -----
                self.generate_instruction_shr(K_rows_reg, gpr_K_reg, UE_VECTOR_SHIFT)        # K_rows = K/lanes (dot depth)
                if not single_strip:
                    self.generate_instruction_add_set(s1, SCALE_BRAM_ELEMENTS)
                    self.generate_instruction_div_reg(s1, s1, K_rows_reg)      # max cols such that cols*K_rows <= scale BRAM
                    self.generate_instruction_shr(N_chunk_reg, s1, UE_VECTOR_SHIFT)
                    self.generate_instruction_shl(N_chunk_reg, N_chunk_reg, UE_VECTOR_SHIFT) # align down to a multiple of UE_VECTOR_SIZE
                    self.generate_instruction_reg_min(N_chunk_reg, N_chunk_reg, gpr_N_reg)

                # ----- Phase 2: one-shot A vector (1xK) load into URAM_A (temp pointer, released before loop) -----
                ptr_A = self.alloc_inst_ptr()
                self.generate_instruction_pbi_init(dram_shared_addr=A_DRAM_ADDR, uram_dst_addr=a_urow, inst_pointer_idx=ptr_A)
                if gpr_a_addr is not None:
                    self._pbi_override_dram_base_from_gpr(ptr_A, gpr_a_addr)
                self.generate_instruction_shl(s1, gpr_K_reg, 1)               # K*2 bytes (M==1)
                _set(ptr_A, PBI_FIELD.DMA_LENGTH, s1)
                self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_A, element_size=0, inst_pointer_idx=ptr_A)
                self.release_inst_ptr(ptr_A)

                # ----- Phase 3: loop-live pointers (scale + dot [+ bias]; the writeback is a single DMA after
                # the loop, so its pointer is allocated later). Each strip's dot accumulates into a running
                # URAM_B row cursor; ONE final DMA writes all N outputs back to DRAM. Batching the writeback
                # replaces up to ~18 tiny per-strip DMAs with one large one — the small-transfer overhead is
                # invisible on a 256b AXI bus but decisive on a 512b bus (wide-AXI boards underutilise the
                # bus on sub-beat transfers). Loop body touches 2 PBI pointers (3 with bias). -----
                ptr_scale = self.alloc_inst_ptr()
                ptr_dot   = self.alloc_inst_ptr()
                ptr_bias  = self.alloc_inst_ptr() if bias_enable else None
                self.generate_instruction_pbi_init(dram_shared_addr=SCALE_DRAM_ADDR, inst_pointer_idx=ptr_scale)
                # dot descriptor baked once (A vector row 0 -> URAM_B at the out-row cursor, activation via
                # LALU); DRAM_ADDR / DMA_LENGTH / OUTPUT_SIZE / URAM_ROW_SIZE / URAM_WRITEB_ADDR come from the
                # pointer each strip.
                self.generate_instruction_pbi_init(dram_shared_addr=B_DRAM_ADDR, uram_a_start_addr=a_urow,
                                                   uram_wb_addr=out_urow, inst_pointer_idx=ptr_dot)
                if bias_enable:
                    self.generate_instruction_pbi_init(dram_shared_addr=C_DRAM_ADDR, inst_pointer_idx=ptr_bias)
                _seed(b_dram_reg, B_BASE_W, gpr_b_addr)
                _seed(scale_dram_reg, SCALE_BASE_W, gpr_scale_addr)
                if bias_enable:
                    _seed(bias_dram_reg, C_BASE_W, gpr_c_addr)
                self.generate_instruction_add_set(out_urow_reg, out_urow)     # running URAM_B output row

                def _emit_strip(nt_reg, advance):
                    """One column strip: load its per-block scales (and bias slice), stream-dot the B strip
                    vs A into the URAM_B out-row cursor. When ``advance`` (multi-strip loop), also bump the
                    B/scale/bias DRAM cursors and the URAM out-row for the next strip."""
                    # (1) scale strip -> quant/scale BRAM (nt * K_rows blocks, 2 bytes each)
                    self.generate_instruction_mul32_shl_reg(s1, nt_reg, K_rows_reg, 1)
                    _set(ptr_scale, PBI_FIELD.DRAM_ADDR, scale_dram_reg)
                    _set(ptr_scale, PBI_FIELD.DMA_LENGTH, s1)
                    self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BRAM.value, 0, 0, inst_pointer_idx=ptr_scale)
                    # (1b) bias slice -> bias BRAM (nt elements, 2 bytes each), added by the dot's bias adder
                    if bias_enable:
                        self.generate_instruction_shl(s2, nt_reg, 1)                # nt*2 bytes
                        _set(ptr_bias, PBI_FIELD.DRAM_ADDR, bias_dram_reg)
                        _set(ptr_bias, PBI_FIELD.DMA_LENGTH, s2)
                        self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BIAS_BRAM.value, 0, 0, inst_pointer_idx=ptr_bias)
                    # (2) 1-pass streaming dot: DMA streams the B strip (nt*K/2 bytes) vs A -> URAM_B out-row
                    self.generate_instruction_mul32_shl_reg(s1, nt_reg, K_rows_reg, b_dma_shift)
                    _set(ptr_dot, PBI_FIELD.DRAM_ADDR, b_dram_reg)
                    _set(ptr_dot, PBI_FIELD.DMA_LENGTH, s1)
                    _set(ptr_dot, PBI_FIELD.OUTPUT_SIZE, nt_reg)
                    _set(ptr_dot, PBI_FIELD.URAM_ROW_SIZE, K_rows_reg)
                    _set(ptr_dot, PBI_FIELD.URAM_WRITEB_ADDR, out_urow_reg)
                    self.ue_arithmetic_op(
                        0, 1, 1, lalu_a, lalu_b, lalu_mode.value, 0,
                        out_type.value, 0, out_urow, URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                        UE_MODE.DOT_PRODUCT, data_type.value,
                        a_urow, 0, 0, 0, 0, 0, bias_adder_en=bias_adder, inst_pointer_idx=ptr_dot, formats=formats)
                    if advance:
                        # B += nt*K/2 words ; scale += nt*K_rows*2>>3 words ; bias += nt*2>>3 words ; out-row += nt/lanes rows
                        self.generate_instruction_mul32_shl_reg(s1, nt_reg, K_rows_reg, b_word_shift)
                        self.generate_instruction_add_reg(b_dram_reg, b_dram_reg, s1)
                        self.generate_instruction_mul32_shr_reg(s1, nt_reg, K_rows_reg, 2)   # nt*K_rows*2>>3
                        self.generate_instruction_add_reg(scale_dram_reg, scale_dram_reg, s1)
                        if bias_enable:
                            self.generate_instruction_shr(s1, nt_reg, 2)                     # nt*2>>3 = nt/4 words
                            self.generate_instruction_add_reg(bias_dram_reg, bias_dram_reg, s1)
                        self.generate_instruction_shr(s1, nt_reg, UE_VECTOR_SHIFT)                          # nt/lanes rows
                        self.generate_instruction_add_reg(out_urow_reg, out_urow_reg, s1)

                def _emit_final_wb():
                    """Single DMA: all N outputs (URAM_B base row) -> OUTPUT DRAM base (N*2 bytes)."""
                    if write_back_disable:
                        return
                    ptr_wb = self.alloc_inst_ptr()
                    self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, inst_pointer_idx=ptr_wb)
                    if gpr_out_addr is not None:
                        self._pbi_override_dram_base_from_gpr(ptr_wb, gpr_out_addr)
                    self.generate_instruction_shl(s1, gpr_N_reg, 1)                           # N*2 bytes
                    _set(ptr_wb, PBI_FIELD.DMA_LENGTH, s1)
                    self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=out_type.value,
                                           uram_src_addr=out_urow, dram_dst_addr=0, memcpy_length_bytes=0,
                                           inst_pointer_idx=ptr_wb)
                    self.release_inst_ptr(ptr_wb)

                _bias_tag = f", bias={bias_mode}" if bias_enable else ""
                if single_strip:
                    # ----- Single-strip straight-line: no loop, no entry abs-jump (i-cache refill). -----
                    _emit_strip(gpr_N_reg, advance=False)
                    _emit_final_wb()
                    print(f"{fn}: single-strip straight-line (M=1, K=GPR[{gpr_K_reg}], N=GPR[{gpr_N_reg}] "
                          f"<= N_chunk={ct_N_chunk}{_bias_tag}; no abs-jump, batched writeback)")
                else:
                    # ----- Phase 4: N-strip while-loop (entry abs-jump anchors the resident backward
                    # loop-back); the batched writeback fires ONCE after the loop. -----
                    program_dram_start_addr = self.get_program_dram_addr()
                    cur = self.capture_count
                    self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
                        program_dram_start_addr + (cur + 1) * INSTRUCTION_SIZE_BYTES))
                    self.generate_instruction_add_imm(src_reg_idx=gpr_N_reg, immediate_value=0, dst_reg_idx=N_counter_reg)
                    self.generate_instruction_reg_min(n_take_reg, N_counter_reg, N_chunk_reg)
                    body_start = self.capture_count
                    _emit_strip(n_take_reg, advance=True)
                    # N-counter update / loop back
                    self.generate_instruction_reg_sub(N_counter_reg, N_counter_reg, n_take_reg)
                    self.generate_instruction_reg_min(n_take_reg, N_counter_reg, N_chunk_reg)
                    loop_sz = self.capture_count - body_start + 2
                    self.generate_instruction_jump_rela_jnz(loop_sz, N_counter_reg)
                    assert loop_sz <= 256, f"{fn}: N-loop body {loop_sz} exceeds i-cache budget 256"
                    _emit_final_wb()
                    print(f"{fn}: N-loop body={loop_sz} (M=1, K=GPR[{gpr_K_reg}], N=GPR[{gpr_N_reg}] runtime{_bias_tag}, "
                          f"1-pass streaming quantized dot, batched writeback)")

                if bias_enable:
                    self.release_inst_ptr(ptr_bias)
                self.release_inst_ptr(ptr_dot)
                self.release_inst_ptr(ptr_scale)

            else:
                # ======================= partial-vector large-K fallback (strip_w in {16, 32, 64}) =======================
                # A vector-width strip's scales overflow the scale BRAM, so each strip is strip_w (16/32/64) columns.
                # N is a multiple of UE_VECTOR_SIZE and strip_w divides UE_VECTOR_SIZE, so every strip is exactly strip_w wide (no
                # remainder) and there are N/strip_w strips. Each partial dot writes strip_w valid outputs
                # into a padded vector-width URAM_B row (row 0, reused every strip), so the batched writeback is
                # replaced by a per-strip DMA of strip_w elements. strip_w*K_rows / K_rows / strip_w are the
                # only runtime quantities; the per-strip byte/word strides are precomputed once.
                out_words = strip_w // 4         # strip_w*2 bytes >> 3 (output/bias DRAM word advance per strip)
                out_bytes = strip_w * 2          # per-strip writeback / bias DMA length (bytes)

                K_rows_reg     = _alloc()   # K/lanes (dot depth)
                N_counter_reg  = _alloc()   # remaining columns
                b_dram_reg     = _alloc()   # running quantized-B strip DRAM word cursor
                scale_dram_reg = _alloc()   # running scale strip DRAM word cursor
                out_dram_reg   = _alloc()   # running OUTPUT DRAM word cursor (per-strip writeback)
                strip_blocks_reg = _alloc() # strip_w * K_rows (scale blocks per strip) — constant
                strip_w_reg    = _alloc()   # strip_w constant (for the N counter decrement)
                dot_bytes_reg  = _alloc()   # strip_blocks << b_dma_shift (B stream bytes) — constant
                scale_bytes_reg = _alloc()  # strip_blocks << 1 (scale bytes) — constant
                b_adv_reg      = _alloc()   # strip_blocks << b_word_shift (B word advance) — constant
                scale_adv_reg  = _alloc()   # strip_blocks >> 2 (scale word advance) — constant
                bias_dram_reg  = _alloc() if bias_enable else None
                s1 = _alloc()

                # ----- Phase 1: precompute the constant per-strip strides -----
                self.generate_instruction_shr(K_rows_reg, gpr_K_reg, UE_VECTOR_SHIFT)               # K_rows = K/lanes
                self.generate_instruction_shl(strip_blocks_reg, K_rows_reg, strip_w_log2)  # strip_w*K_rows
                self.generate_instruction_add_set(strip_w_reg, strip_w)
                self.generate_instruction_shl(dot_bytes_reg, strip_blocks_reg, b_dma_shift)
                self.generate_instruction_shl(scale_bytes_reg, strip_blocks_reg, 1)
                self.generate_instruction_shl(b_adv_reg, strip_blocks_reg, b_word_shift)
                self.generate_instruction_shr(scale_adv_reg, strip_blocks_reg, 2)

                # ----- Phase 2: one-shot A vector (1xK) load into URAM_A -----
                ptr_A = self.alloc_inst_ptr()
                self.generate_instruction_pbi_init(dram_shared_addr=A_DRAM_ADDR, uram_dst_addr=a_urow, inst_pointer_idx=ptr_A)
                if gpr_a_addr is not None:
                    self._pbi_override_dram_base_from_gpr(ptr_A, gpr_a_addr)
                self.generate_instruction_shl(s1, gpr_K_reg, 1)                        # K*2 bytes
                _set(ptr_A, PBI_FIELD.DMA_LENGTH, s1)
                self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_A, element_size=0, inst_pointer_idx=ptr_A)
                self.release_inst_ptr(ptr_A)

                # ----- Phase 3: loop-live pointers. The dot's OUTPUT_SIZE=strip_w, DMA_LENGTH and
                # URAM_ROW_SIZE, plus the scale/bias/writeback DMA lengths, are all constant across strips
                # and set ONCE here; only the DRAM_ADDR fields advance in the loop. -----
                ptr_scale = self.alloc_inst_ptr()
                ptr_dot   = self.alloc_inst_ptr()
                ptr_wb    = self.alloc_inst_ptr()
                ptr_bias  = self.alloc_inst_ptr() if bias_enable else None
                self.generate_instruction_pbi_init(dram_shared_addr=SCALE_DRAM_ADDR, inst_pointer_idx=ptr_scale)
                self.generate_instruction_pbi_init(dram_shared_addr=B_DRAM_ADDR, uram_a_start_addr=a_urow,
                                                   uram_wb_addr=out_urow, output_size=strip_w, inst_pointer_idx=ptr_dot)
                self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, inst_pointer_idx=ptr_wb)
                if bias_enable:
                    self.generate_instruction_pbi_init(dram_shared_addr=C_DRAM_ADDR, inst_pointer_idx=ptr_bias)
                # constant fields (set once)
                _set(ptr_dot, PBI_FIELD.URAM_ROW_SIZE, K_rows_reg)
                _set(ptr_dot, PBI_FIELD.DMA_LENGTH, dot_bytes_reg)
                _set(ptr_scale, PBI_FIELD.DMA_LENGTH, scale_bytes_reg)
                self.generate_instruction_add_set(s1, out_bytes)
                _set(ptr_wb, PBI_FIELD.DMA_LENGTH, s1)
                if bias_enable:
                    _set(ptr_bias, PBI_FIELD.DMA_LENGTH, s1)

                _seed(b_dram_reg, B_BASE_W, gpr_b_addr)
                _seed(scale_dram_reg, SCALE_BASE_W, gpr_scale_addr)
                _seed(out_dram_reg, OUT_BASE_W, gpr_out_addr)
                if bias_enable:
                    _seed(bias_dram_reg, C_BASE_W, gpr_c_addr)
                self.generate_instruction_add_imm(src_reg_idx=gpr_N_reg, immediate_value=0, dst_reg_idx=N_counter_reg)

                # ----- Phase 4: N-strip while-loop (entry abs-jump anchors the backward loop-back) -----
                program_dram_start_addr = self.get_program_dram_addr()
                cur = self.capture_count
                self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
                    program_dram_start_addr + (cur + 1) * INSTRUCTION_SIZE_BYTES))
                body_start = self.capture_count

                # (1) scale strip -> scale BRAM
                _set(ptr_scale, PBI_FIELD.DRAM_ADDR, scale_dram_reg)
                self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BRAM.value, 0, 0, inst_pointer_idx=ptr_scale)
                # (1b) bias slice -> bias BRAM
                if bias_enable:
                    _set(ptr_bias, PBI_FIELD.DRAM_ADDR, bias_dram_reg)
                    self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BIAS_BRAM.value, 0, 0, inst_pointer_idx=ptr_bias)
                # (2) 1-pass streaming dot -> URAM_B row 0 (padded, strip_w valid outputs)
                _set(ptr_dot, PBI_FIELD.DRAM_ADDR, b_dram_reg)
                self.ue_arithmetic_op(
                    0, 1, 1, lalu_a, lalu_b, lalu_mode.value, 0,
                    out_type.value, 0, out_urow, URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                    UE_MODE.DOT_PRODUCT, data_type.value,
                    a_urow, 0, 0, 0, 0, 0, bias_adder_en=bias_adder, inst_pointer_idx=ptr_dot, formats=formats)
                # (3) per-strip writeback: strip_w valid elements URAM_B row 0 -> OUTPUT DRAM cursor
                if not write_back_disable:
                    _set(ptr_wb, PBI_FIELD.DRAM_ADDR, out_dram_reg)
                    self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=out_type.value,
                                           uram_src_addr=out_urow, dram_dst_addr=0, memcpy_length_bytes=0,
                                           inst_pointer_idx=ptr_wb)
                # (4) advance cursors + N counter
                self.generate_instruction_add_reg(b_dram_reg, b_dram_reg, b_adv_reg)
                self.generate_instruction_add_reg(scale_dram_reg, scale_dram_reg, scale_adv_reg)
                self.generate_instruction_add_imm(src_reg_idx=out_dram_reg, immediate_value=out_words, dst_reg_idx=out_dram_reg)
                if bias_enable:
                    self.generate_instruction_add_imm(src_reg_idx=bias_dram_reg, immediate_value=out_words, dst_reg_idx=bias_dram_reg)
                self.generate_instruction_reg_sub(N_counter_reg, N_counter_reg, strip_w_reg)
                # body_start == the abs-jump anchor (no setup instrs between), so the backward jump lands
                # exactly on body_start with a +1 offset (mirrors the M>1 outer M-tile loop convention).
                loop_sz = self.capture_count - body_start + 1
                self.generate_instruction_jump_rela_jnz(loop_sz, N_counter_reg)
                assert loop_sz <= 256, f"{fn}: partial-vector N-loop body {loop_sz} exceeds i-cache budget 256"

                if bias_enable:
                    self.release_inst_ptr(ptr_bias)
                for ptr in (ptr_wb, ptr_dot, ptr_scale):
                    self.release_inst_ptr(ptr)
                _bias_tag = f", bias={bias_mode}" if bias_enable else ""
                print(f"{fn}: partial-row large-K fallback strip_w={strip_w} N-loop body={loop_sz} "
                      f"(M=1, K=GPR[{gpr_K_reg}], N=GPR[{gpr_N_reg}] runtime{_bias_tag}, per-strip writeback)")

            for _ in range(len(_alloc_list)):
                self.release_isa_reg()

        else:
            # ================================================================================
            # General M>1 path: M-tile / N-strip / per-row nested runtime while-loop, mirroring
            # matmat_mul_core_dynamic's tiling skeleton (URAM-capacity tiling + strided writeback
            # via PBI_FIELD.STRIDE_JUMP), but keeping the 1-pass streaming quantized dot instead of
            # matmat's 2-pass dequantize-then-bf16-dot body. Supports bias (broadcast_N once per
            # strip / full_matrix per row) and the partial-row large-K fallback (strip_w in
            # {16,32,64}, per-row writeback of the padded output rows). EXPERIMENTAL / HW-UNVALIDATED
            # (see class docstring for the M==1 path, which remains the HW-validated production path).
            # ================================================================================
            sub64 = strip_w is not None
            if sub64 and gpr_out_row_stride_reg is not None:
                raise NotImplementedError(
                    f"{fn}: gpr_out_row_stride_reg is not supported on the sub-64 large-K path")
            # Output DRAM row pitch: the full buffer width for a column block, else N itself.
            out_stride_reg = gpr_N_reg if gpr_out_row_stride_reg is None else gpr_out_row_stride_reg
            bcast_bias = bias_enable and bias_mode == "broadcast_N"
            full_bias  = bias_enable and bias_mode == "full_matrix"

            _alloc_list = []
            def _alloc():
                r = self.alloc_isa_reg(); _alloc_list.append(r); return r

            K_rows_reg      = _alloc()   # K/lanes (dot depth)
            M_chunk_reg     = _alloc()   # rows per M-tile (URAM_A capacity bound)
            N_chunk_reg     = _alloc()   # column strip width (scale-BRAM + output-capacity bound; vector-aligned, or strip_w)
            gpr_M_counter   = _alloc()   # remaining M rows
            m_take_reg      = _alloc()   # min(remaining, M_chunk); reused as the row-loop counter
            m_tile_rows_reg = _alloc()   # m_take snapshot that survives the N-strip/row loops
            rows_done_reg   = _alloc()   # M rows completed before the current M-tile
            N_counter_reg   = _alloc()   # remaining N columns within this M-tile
            n_take_reg      = _alloc()   # min(remaining, N_chunk)
            n_take_rows_reg = _alloc()   # n_take/lanes (main path) or 1 (partial-vector padded output rows)
            a_row_reg       = _alloc()   # URAM_A row cursor for the current row within the tile
            out_row_reg     = _alloc()   # URAM_B row cursor for the current row's output
            a_dram_reg      = _alloc()   # running A DRAM word cursor
            b_dram_reg      = _alloc()   # running quantized-B strip DRAM word cursor (reset per tile)
            scale_dram_reg  = _alloc()   # running scale strip DRAM word cursor (reset per tile)
            k_row_word_stride_reg = _alloc()  # K_rows << 4 (A-matrix row word-stride)
            n_row_words_reg = _alloc()        # N/4 (output DRAM row word stride; full_matrix bias row stride)
            n_stride_bytes_reg = _alloc() if not sub64 else None  # N*2 bytes (strided writeback DRAM row stride)
            bias_full_row_reg  = _alloc() if full_bias else None  # running full_matrix bias DRAM word cursor
            wb_row_reg     = _alloc() if sub64 else None          # partial-vector per-row writeback DRAM word cursor
            wb_out_row_reg = _alloc() if sub64 else None          # partial-vector per-row writeback URAM_B row cursor
            s1 = _alloc()
            s2 = _alloc()
            s3 = _alloc()

            def _set(ptr, field, reg):
                self.generate_instruction_pbi_inc(general_reg_src=reg, pbi_field_select=field, inst_pointer_idx=ptr)
            def _seed_cursor(cursor_reg, lit_base_w, gpr_base):
                if gpr_base is not None:
                    self.generate_instruction_add_imm(src_reg_idx=gpr_base, immediate_value=0, dst_reg_idx=cursor_reg)
                else:
                    self.generate_instruction_add_set(cursor_reg, lit_base_w)
            def _off_plus_base(off_reg, lit_base_w, gpr_base, dst_reg):
                if gpr_base is not None:
                    self.generate_instruction_add_reg(dst_reg, off_reg, gpr_base)
                else:
                    self.generate_instruction_add_imm(src_reg_idx=off_reg, immediate_value=lit_base_w, dst_reg_idx=dst_reg)

            # ----- Phase 1: tiling arithmetic (mirrors quantized_matmat_core's static formula:
            # M_chunk bound by URAM_A capacity, N_chunk bound by scale BRAM AND by the output tile
            # (M_chunk x N_chunk) fitting URAM_B). partial-vector bakes N_chunk = strip_w. -----
            self.generate_instruction_shr(K_rows_reg, gpr_K_reg, UE_VECTOR_SHIFT)                    # K_rows = K/lanes
            self.generate_instruction_add_set(s1, URAM_FULL_ELEMENTS)
            self.generate_instruction_div_reg(M_chunk_reg, s1, gpr_K_reg)              # URAM_FULL // K
            self.generate_instruction_reg_min(M_chunk_reg, M_chunk_reg, gpr_M_reg)

            if not sub64:
                self.generate_instruction_add_set(s1, SCALE_BRAM_ELEMENTS)
                self.generate_instruction_div_reg(s1, s1, K_rows_reg)                  # scale-BRAM bound (elements)
                self.generate_instruction_shr(N_chunk_reg, s1, UE_VECTOR_SHIFT)
                self.generate_instruction_shl(N_chunk_reg, N_chunk_reg, UE_VECTOR_SHIFT)             # aligned down to vector width

                self.generate_instruction_add_set(s2, URAM_FULL_ELEMENTS)
                self.generate_instruction_div_reg(s2, s2, M_chunk_reg)                 # URAM_FULL // M_chunk
                self.generate_instruction_shr(s2, s2, UE_VECTOR_SHIFT)
                self.generate_instruction_shl(s2, s2, UE_VECTOR_SHIFT)
                self.generate_instruction_reg_min(N_chunk_reg, N_chunk_reg, s2)
                self.generate_instruction_reg_min(N_chunk_reg, N_chunk_reg, gpr_N_reg)
            else:
                # A full vector row's scales overflow scale BRAM. N is a multiple
                # of UE_VECTOR_SIZE and strip_w divides it, so every strip is full.
                self.generate_instruction_add_set(N_chunk_reg, strip_w)

            self.generate_instruction_add_imm(src_reg_idx=gpr_M_reg, immediate_value=0, dst_reg_idx=gpr_M_counter)
            self.generate_instruction_reg_min(m_take_reg, gpr_M_counter, M_chunk_reg)

            self.generate_instruction_shl(k_row_word_stride_reg, K_rows_reg, UE_VECTOR_SHIFT - 2)        # K_rows*16 words/A-row
            self.generate_instruction_shr(n_row_words_reg, gpr_N_reg, 2)               # N/4 words/output row
            if not sub64:
                self.generate_instruction_shl(n_stride_bytes_reg, out_stride_reg, 1)   # pitch*2 bytes

            _seed_cursor(a_dram_reg, A_BASE_W, gpr_a_addr)

            # ----- Phase 2: PBI pointer inits (outside all loops; 4 pointers, +1 for bias) -----
            ptr_A     = self.alloc_inst_ptr()
            ptr_scale = self.alloc_inst_ptr()
            ptr_dot   = self.alloc_inst_ptr()
            ptr_wb    = self.alloc_inst_ptr()
            ptr_bias  = self.alloc_inst_ptr() if bias_enable else None
            self.generate_instruction_pbi_init(dram_shared_addr=A_DRAM_ADDR, uram_dst_addr=a_urow, inst_pointer_idx=ptr_A)
            self.generate_instruction_pbi_init(dram_shared_addr=SCALE_DRAM_ADDR, inst_pointer_idx=ptr_scale)
            self.generate_instruction_pbi_init(dram_shared_addr=B_DRAM_ADDR, inst_pointer_idx=ptr_dot)
            self.generate_instruction_pbi_init(dram_shared_addr=OUTPUT_DRAM_ADDR, inst_pointer_idx=ptr_wb)
            if bias_enable:
                self.generate_instruction_pbi_init(dram_shared_addr=C_DRAM_ADDR, inst_pointer_idx=ptr_bias)
            if not sub64:
                _set(ptr_wb, PBI_FIELD.STRIDE_JUMP, n_stride_bytes_reg)

            # ----- Phase 3: M-tile while-loop (abs-jump anchors the resident backward loop-back) -----
            program_dram_start_addr = self.get_program_dram_addr()
            self.generate_instruction_jump_abs(ue_35bit_addr_shifter(
                program_dram_start_addr + (self.capture_count + 1) * INSTRUCTION_SIZE_BYTES))
            m_body_start = self.capture_count

            self.generate_instruction_reg_sub(rows_done_reg, gpr_M_reg, gpr_M_counter)
            self.generate_instruction_reg_min(m_take_reg, gpr_M_counter, M_chunk_reg)
            self.generate_instruction_add_imm(src_reg_idx=m_take_reg, immediate_value=0, dst_reg_idx=m_tile_rows_reg)

            # A-tile load: m_take*K*2 bytes -> URAM_A row 0
            _set(ptr_A, PBI_FIELD.DRAM_ADDR, a_dram_reg)
            self.generate_instruction_mul32_shl_reg(s1, m_tile_rows_reg, K_rows_reg, UE_ROW_BYTE_SHIFT)   # m_take*K*2 bytes
            _set(ptr_A, PBI_FIELD.DMA_LENGTH, s1)
            self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=SRAM_A, element_size=0,
                                            memcpy_length_bytes=0, inst_pointer_idx=ptr_A)
            self.generate_instruction_mul32_reg(s1, m_tile_rows_reg, k_row_word_stride_reg)
            self.generate_instruction_add_reg(a_dram_reg, a_dram_reg, s1)

            # ----- N-strip while-loop init (reset each M-tile) -----
            _seed_cursor(b_dram_reg, B_BASE_W, gpr_b_addr)
            _seed_cursor(scale_dram_reg, SCALE_BASE_W, gpr_scale_addr)
            self.generate_instruction_add_imm(src_reg_idx=gpr_N_reg, immediate_value=0, dst_reg_idx=N_counter_reg)
            self.generate_instruction_reg_min(n_take_reg, N_counter_reg, N_chunk_reg)

            n_body_start = self.capture_count

            # scale-strip load -> BRAM, once per strip (not per row: safe, BRAM isn't touched by the dot)
            _set(ptr_scale, PBI_FIELD.DRAM_ADDR, scale_dram_reg)
            self.generate_instruction_mul32_shl_reg(s1, n_take_reg, K_rows_reg, 1)
            _set(ptr_scale, PBI_FIELD.DMA_LENGTH, s1)
            self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BRAM.value, 0, 0, inst_pointer_idx=ptr_scale)

            # dot descriptor: constant for every row in this strip (B is re-streamed per row below,
            # matching quantized_matmat_core's per-row behavior -- the 1-pass dot has no on-chip B cache)
            _set(ptr_dot, PBI_FIELD.DRAM_ADDR, b_dram_reg)
            self.generate_instruction_mul32_shl_reg(s1, n_take_reg, K_rows_reg, b_dma_shift)
            _set(ptr_dot, PBI_FIELD.DMA_LENGTH, s1)
            _set(ptr_dot, PBI_FIELD.OUTPUT_SIZE, n_take_reg)
            _set(ptr_dot, PBI_FIELD.URAM_ROW_SIZE, K_rows_reg)
            if not sub64:
                self.generate_instruction_shr(n_take_rows_reg, n_take_reg, UE_VECTOR_SHIFT)   # n_take/lanes (vector-aligned strips)
            else:
                self.generate_instruction_add_set(n_take_rows_reg, 1)           # each row -> one padded URAM_B row

            # ----- bias: broadcast_N loads bias[cols_done .. +n_take) ONCE per strip (shared by all rows);
            # full_matrix seeds a per-row DRAM cursor + constant DMA length here and reloads inside the row loop. -----
            if bcast_bias:
                self.generate_instruction_reg_sub(s1, gpr_N_reg, N_counter_reg)          # cols_done
                self.generate_instruction_shr(s1, s1, 2)                                 # cols_done*2>>3 -> words
                _off_plus_base(s1, C_BASE_W, gpr_c_addr, s1)
                _set(ptr_bias, PBI_FIELD.DRAM_ADDR, s1)
                self.generate_instruction_shl(s1, n_take_reg, 1)                         # n_take*2 bytes
                _set(ptr_bias, PBI_FIELD.DMA_LENGTH, s1)
                self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BIAS_BRAM.value, 0, 0, inst_pointer_idx=ptr_bias)
            elif full_bias:
                self.generate_instruction_mul32_reg(s1, rows_done_reg, gpr_N_reg)        # rows_done*N
                self.generate_instruction_reg_sub(s2, gpr_N_reg, N_counter_reg)          # cols_done
                self.generate_instruction_add_reg(s1, s1, s2)
                self.generate_instruction_shr(s1, s1, 2)                                 # (rows_done*N+cols_done) words
                _off_plus_base(s1, C_BASE_W, gpr_c_addr, bias_full_row_reg)
                self.generate_instruction_shl(s1, n_take_reg, 1)                         # n_take*2 bytes (constant per strip)
                _set(ptr_bias, PBI_FIELD.DMA_LENGTH, s1)

            # ----- M-row dot loop (inner) -----
            self.generate_instruction_add_set(a_row_reg, a_urow)
            self.generate_instruction_add_set(out_row_reg, out_urow)
            row_body = self.capture_count
            _set(ptr_dot, PBI_FIELD.URAM_START_ADDR_Y, a_row_reg)
            _set(ptr_dot, PBI_FIELD.URAM_WRITEB_ADDR, out_row_reg)
            if full_bias:
                _set(ptr_bias, PBI_FIELD.DRAM_ADDR, bias_full_row_reg)
                self.ue_memcpy_from_dram(0, 0, MEMCPY_TYPE.BIAS_BRAM.value, 0, 0, inst_pointer_idx=ptr_bias)
            self.ue_arithmetic_op(
                0, 1, 1, lalu_a, lalu_b, lalu_mode.value, 0,
                out_type.value, 0, out_urow, URAM_WRITE_SRC.URAM_WRITE_BACK.value,
                UE_MODE.DOT_PRODUCT, data_type.value,
                a_urow, 0, 0, 0, 0, 0, bias_adder_en=bias_adder, inst_pointer_idx=ptr_dot, formats=formats)
            self.generate_instruction_add_reg(a_row_reg, a_row_reg, K_rows_reg)
            self.generate_instruction_add_reg(out_row_reg, out_row_reg, n_take_rows_reg)
            if full_bias:
                self.generate_instruction_add_reg(bias_full_row_reg, bias_full_row_reg, n_row_words_reg)
            row_loop_sz = self.capture_count - row_body + 2
            self.generate_instruction_add_dec(m_take_reg)
            self.generate_instruction_jump_rela_jnz(row_loop_sz, m_take_reg)
            assert row_loop_sz <= 256, f"{fn}: M-row loop body {row_loop_sz} exceeds i-cache budget 256"
            self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)

            # advance B/scale cursors for the next strip
            self.generate_instruction_mul32_shl_reg(s1, n_take_reg, K_rows_reg, b_word_shift)
            self.generate_instruction_add_reg(b_dram_reg, b_dram_reg, s1)
            self.generate_instruction_mul32_shr_reg(s1, n_take_reg, K_rows_reg, 2)
            self.generate_instruction_add_reg(scale_dram_reg, scale_dram_reg, s1)

            # ----- writeback for this (M-tile, N-strip) -----
            if not write_back_disable and not sub64:
                # One strided DMA for the whole m_take x n_take tile (n_take vector-aligned -> contiguous URAM).
                self.generate_instruction_mul32_shl_reg(s1, m_tile_rows_reg, n_take_reg, 1)   # m_take*n_take*2 (total)
                _set(ptr_wb, PBI_FIELD.DMA_LENGTH, s1)
                self.generate_instruction_shl(s2, n_take_reg, 1)                               # n_take*2 (chunk)
                _set(ptr_wb, PBI_FIELD.OUTPUT_SIZE, s2)
                self.generate_instruction_mul32_reg(s1, rows_done_reg, out_stride_reg)         # rows_done*pitch
                self.generate_instruction_reg_sub(s2, gpr_N_reg, N_counter_reg)                # cols_done
                self.generate_instruction_add_reg(s1, s1, s2)
                self.generate_instruction_shr(s1, s1, 2)                                       # -> words
                _off_plus_base(s1, OUT_BASE_W, gpr_out_addr, s1)
                _set(ptr_wb, PBI_FIELD.DRAM_ADDR, s1)
                self.generate_instruction_add_set(s3, out_urow)
                _set(ptr_wb, PBI_FIELD.URAM_START_ADDR_Y, s3)
                _set(ptr_wb, PBI_FIELD.URAM_START_ADDR_Z, s3)
                self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=out_type.value,
                                       uram_src_addr=0, dram_dst_addr=0, memcpy_length_bytes=0,
                                       inst_pointer_idx=ptr_wb, pbi_stride_en=True)
            elif not write_back_disable:
                # partial-vector per-row writeback: each row's strip_w padded outputs (URAM_B row cursor) -> DRAM
                # row [global_row, cols_done .. +strip_w). URAM rows are padded to vector width, so copy only the
                # valid strip_w=n_take elements per row (no strided DMA).
                self.generate_instruction_shl(s1, n_take_reg, 1)                               # n_take*2 bytes
                _set(ptr_wb, PBI_FIELD.DMA_LENGTH, s1)
                self.generate_instruction_mul32_reg(s1, rows_done_reg, gpr_N_reg)
                self.generate_instruction_reg_sub(s2, gpr_N_reg, N_counter_reg)                # cols_done
                self.generate_instruction_add_reg(s1, s1, s2)
                self.generate_instruction_shr(s1, s1, 2)                                       # (rows_done*N+cols_done) words
                _off_plus_base(s1, OUT_BASE_W, gpr_out_addr, wb_row_reg)
                self.generate_instruction_add_set(wb_out_row_reg, out_urow)                    # URAM_B row 0
                wb_body = self.capture_count
                _set(ptr_wb, PBI_FIELD.DRAM_ADDR, wb_row_reg)
                _set(ptr_wb, PBI_FIELD.URAM_START_ADDR_Y, wb_out_row_reg)
                _set(ptr_wb, PBI_FIELD.URAM_START_ADDR_Z, wb_out_row_reg)
                self.ue_memcpy_to_dram(memcpy_type=MEMCPY_TYPE.URAM.value, uram_type=out_type.value,
                                       uram_src_addr=0, dram_dst_addr=0, memcpy_length_bytes=0,
                                       inst_pointer_idx=ptr_wb)
                self.generate_instruction_add_reg(wb_row_reg, wb_row_reg, n_row_words_reg)      # += N/4 (next DRAM row)
                self.generate_instruction_add_imm(src_reg_idx=wb_out_row_reg, immediate_value=1, dst_reg_idx=wb_out_row_reg)
                wb_loop_sz = self.capture_count - wb_body + 2
                self.generate_instruction_add_dec(m_take_reg)
                self.generate_instruction_jump_rela_jnz(wb_loop_sz, m_take_reg)
                assert wb_loop_sz <= 256, f"{fn}: partial-vector writeback loop body {wb_loop_sz} exceeds i-cache budget 256"
                self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)

            # ----- N-counter update / loop back -----
            self.generate_instruction_reg_sub(N_counter_reg, N_counter_reg, n_take_reg)
            self.generate_instruction_reg_min(n_take_reg, N_counter_reg, N_chunk_reg)
            n_loop_sz = self.capture_count - n_body_start + 2
            self.generate_instruction_jump_rela_jnz(n_loop_sz, N_counter_reg)
            assert n_loop_sz <= 512, f"{fn}: N-strip loop body {n_loop_sz} exceeds i-cache budget 512"

            # ----- M-tile counter update / loop back -----
            self.generate_instruction_add_imm(src_reg_idx=m_tile_rows_reg, immediate_value=0, dst_reg_idx=m_take_reg)
            self.generate_instruction_reg_sub(gpr_M_counter, gpr_M_counter, m_take_reg)
            self.generate_instruction_reg_min(m_take_reg, gpr_M_counter, M_chunk_reg)
            m_loop_sz = self.capture_count - m_body_start + 1
            self.generate_instruction_jump_rela_jnz(m_loop_sz, gpr_M_counter)
            assert m_loop_sz <= 512, f"{fn}: M-tile loop body {m_loop_sz} exceeds i-cache budget 512"

            _bias_tag = f", bias={bias_mode}" if bias_enable else ""
            _strip_tag = f", partial-row strip_w={strip_w}" if sub64 else ", strided writeback"
            print(f"{fn}: general M>1 path, M-tile/N-strip/row loop body={m_loop_sz} "
                  f"(M=GPR[{gpr_M_reg}], K=GPR[{gpr_K_reg}], N=GPR[{gpr_N_reg}] runtime{_bias_tag}{_strip_tag}, "
                  f"1-pass streaming quantized dot) [EXPERIMENTAL / HW-UNVALIDATED]")

            if bias_enable:
                self.release_inst_ptr(ptr_bias)
            for ptr in (ptr_wb, ptr_dot, ptr_scale, ptr_A):
                self.release_inst_ptr(ptr)
            for _ in range(len(_alloc_list)):
                self.release_isa_reg()

        total_flops = 2 * M * N * K
        if bias_enable:
            total_flops += M * N
        if gelu_enable or silu_enable or sigmoid_enable:
            total_flops += 4 * M * N
        elif clamp_enable:
            total_flops += M * N
        elif log_enable:
            total_flops += 2 * M * N
        return total_flops

    # -------------------------------------------------------------------------
    # CONV2D / MAXPOOL instruction drivers.
    #
    # Mirror ue_conv2d() / ue_maxpool2d() in Vitis/common/src/andromeda.c and the
    # geometry contract in Vivado/doc/convolution_architecture.md: the feature
    # map lives PRE-PADDED in URAM bank Y (bank A), channels-in-lanes (one
    # 1024-bit line = 64 channels of one pixel, CT = ceil(C_in/64) lines per
    # pixel, ct inner). All strides are host-computed products; the walker never
    # multiplies:
    #   row_stride = W_pad*CT, col_stride = CT,
    #   pix_col_step = S*CT,   pix_row_step = S*W_pad*CT.
    # CONV streams IF4/IF8/TQ4 weights on the X-stream as [pixel][oc][tap]
    # blocks of 64 lanes each (one bf16 scale per block, in stream order, in the
    # scale BRAM) and emits one BF16 scalar per (pixel, oc), packed 64/line by
    # the dot-style writeback. MAXPOOL is URAM-only (uram_start paced) and emits
    # one full 64-lane line per pooled pixel; uram_row_size must be the TOTAL
    # tap count of the launch.
    # -------------------------------------------------------------------------

    def write_conv2d_geometry_registers(self, *, out_w: int, out_h: int, ct: int,
                                        kernel_w: int, kernel_h: int, oc_count: int,
                                        row_stride: int, col_stride: int,
                                        pix_col_step: int, pix_row_step: int,
                                        gather: bool = False, c_in: Optional[int] = None,
                                        blocks_per_pixel: Optional[int] = None,
                                        chunks: Optional[int] = None,
                                        weight_reuse: bool = False,
                                        int2_weights: bool = False) -> None:
        """Program or queue the four UE_CONV_* geometry words.

        Immediate operations and ``live-csr-v1`` captures retain the legacy
        AXI-Lite path. ``queue-config-v1`` captures append an ordered CONFIG
        instruction instead, allowing more than one geometry in a DRAM program.

        ``gather=True`` selects the small-C GATHER path (UE_CONV_CTRL[31], doc
        §9.4): GEOM[31:24] carries ``c_in`` in CHANNELS (not ct), CTRL[23:8]
        carries ``oc_count`` (walker oc replay forced to 1),
        and PIXSTEP[26:24] carries ``chunks``. Strides/pixsteps stay in URAM
        line units exactly as channels mode.
        """
        words = pack_conv2d_geometry_words(
            out_w=out_w, out_h=out_h, ct=ct,
            kernel_w=kernel_w, kernel_h=kernel_h, oc_count=oc_count,
            row_stride=row_stride, col_stride=col_stride,
            pix_col_step=pix_col_step, pix_row_step=pix_row_step,
            gather=gather, c_in=c_in, blocks_per_pixel=blocks_per_pixel, chunks=chunks,
            weight_reuse=weight_reuse, int2_weights=int2_weights)
        if self.is_capture_on:
            if self.conv_geometry_mode == CONV_GEOMETRY_QUEUE_CONFIG:
                # Always emit at the operation site. Linear capture-time
                # deduplication is unsafe across loop backedges and conditional
                # joins, where the runtime shadow can differ from the last
                # geometry observed by the compiler.
                self.generate_instruction_conv_config(words)
                self._capture_conv_geometry = words
                return
            if self._capture_conv_geometry == words:
                return
            if self._capture_conv_geometry is not None:
                raise AssertionError(
                    "conv/maxpool geometry registers are per-launch, not per-descriptor: "
                    f"this capture session already programmed {self._capture_conv_geometry} "
                    f"and cannot also use {words}. Use queue-config-v1 or capture one program per geometry."
                )
            self._capture_conv_geometry = words
        for address, value in zip(
                (UE_CONV_GEOM_ADDR, UE_CONV_CTRL_ADDR, UE_CONV_STRIDE_ADDR, UE_CONV_PIXSTEP_ADDR),
                words):
            self.write_reg32(address, value)

    def start_queue_for_conv2d_operation(self, act_sram_start_addr: int, output_sram_wb_addr: int,
                                         weights_dram_addr: int,
                                         kernel_w: int, kernel_h: int, ct: int, oc_count: int,
                                         out_w: int, out_h: int, w_pad: int, stride_s: int,
                                         data_type: TYPE,
                                         bias_enable: bool = False,
                                         lalu_mode: LALU_MODE = LALU_MODE.BYPASS,
                                         lalu_a: int = 0, lalu_b: int = 0,
                                         dilation: int = 1,
                                         gather: bool = False, c_in: Optional[int] = None,
                                         *, weight_reuse: bool = False,
                                         formats: Optional[TensorFormats] = None) -> None:
        """Emit one CONV2D (mode 0xE) descriptor + program its geometry registers.

        Python twin of ``ue_conv2d()`` in andromeda.c. The pre-padded activation
        map must already be in URAM_A at ``act_sram_start_addr`` and the packed
        weight stream (:func:`conv2d_pack_weight_stream`) at
        ``weights_dram_addr``; quantized weights also need one reusable
        ``[oc][tap]`` scale pattern
        (:func:`conv2d_pack_scale_stream`) must be loaded into scale BRAM
        before this op runs. Hardware rewinds that pattern at every pixel.

        ``weight_reuse=True`` (new RTL, UE_CONV_CTRL[30]) loads only one
        ``[oc][tap]`` FLOAT16/INT2/IF4/IF8 pattern into URAM_B and replays it for all tile pixels.
        This clobbers URAM_B and requires output in URAM_A. Pack weights with
        out_h=out_w=1; DMA length is oc_count*uram_length*block_bytes, where
        block_bytes follows UE_VECTOR_SIZE and the weight format. INT2 reuse
        also sets UE_CONV_CTRL[29], distinguishing it from native FLOAT16.
        The pattern must fit URAM_BANK_BYTES. FLOAT16 requires
        reuse and bypasses scales; formats.b selects BF16/FP16 weight storage.
        The default preserves the legacy repeated-stream interface.

        ``gather=True`` selects the small-C GATHER path (UE_CONV_CTRL[31], doc
        §9.4): the whole Kh*Kw*C im2col patch computes as a plain dot summed over
        ``chunks = ceil(Kh*Kw*C/UE_VECTOR_SIZE)`` by the bf20 ladder. Pass ``c_in`` (channels,
        <= 255); weights use :func:`conv2d_pack_weight_stream_gather` ([pixel]
        [oc][chunk]) and scales :func:`conv2d_pack_scale_stream_gather` (ONE
        pixel's oc*chunks blocks — hardware rewinds per pixel). The gather
        operand rejoins the normal bias/LALU epilogue. Requires
        Kh*Kw*C <= 4*UE_VECTOR_SIZE (MAX_CHUNKS=4; 512 taps with 128 lanes).

        Args:
            act_sram_start_addr: SRAM byte address of the padded map (URAM_A only)
            output_sram_wb_addr: SRAM byte address for the dot-style writeback
            weights_dram_addr: DRAM byte address of the [pixel][oc][tap] weight stream
            kernel_w, kernel_h: kernel extent (<= 15 each)
            ct: channel tiles = ceil(C_in/UE_VECTOR_SIZE)
            oc_count: output channels (window is replayed once per oc)
            out_w, out_h: output tile extent
            w_pad: padded map width W_in + 2*pad (host pre-fills the halo)
            stride_s: convolution stride (dilation folds into the stride regs)
            data_type: TYPE.FLOAT16 / TYPE.INT2 / TYPE.IF4 / TYPE.IF8 / TYPE.TQ4
            bias_enable: one reusable per-oc vector in bias BRAM
            lalu_mode/lalu_a/lalu_b: fused activation (e.g. CLAMP-as-ReLU)
            dilation: kernel-tap dilation. Rides the kernel-step registers for
                free (col_stride = dil*CT, row_stride = dil*W_pad*CT); the
                pixel-step registers keep the plain stride.
        """
        formats = self._resolve_tensor_formats(formats)
        act_uram_type, act_uram_start_addr = self.sram_address_to_uram_address(act_sram_start_addr)
        assert act_uram_type == URAM_SECTION.URAM_A, \
            "conv activations must live in URAM_A (bank Y); bank Z is reserved for weights or the TQ4 codebook"
        output_uram_type, output_uram_start_addr = self.sram_address_to_uram_address(output_sram_wb_addr)

        if data_type == TYPE.FLOAT16 and not weight_reuse:
            raise ValueError("FLOAT16 convolution requires weight_reuse=True")
        if weight_reuse:
            if data_type not in (TYPE.FLOAT16, TYPE.INT2, TYPE.IF4, TYPE.IF8):
                raise ValueError("weight_reuse requires FLOAT16, INT2, IF4 or IF8 weights")
            if output_uram_type != URAM_SECTION.URAM_A:
                raise ValueError("weight_reuse reserves all of URAM_B; output must use URAM_A")

        row_stride = dilation * w_pad * ct
        col_stride = dilation * ct
        pix_col_step = stride_s * ct
        pix_row_step = stride_s * w_pad * ct
        results = out_h * out_w * oc_count
        bytes_per_blk = UE_ROW_BYTES if data_type == TYPE.FLOAT16 else ue_weight_bytes(UE_VECTOR_SIZE, data_type)
        assert results <= 0xFFFF, f"output_size={results} exceeds the 16-bit descriptor field"
        if bias_enable:
            assert oc_count <= BIAS_BRAM_ELEMENTS, (
                f"bias vector has {oc_count} channels > bias BRAM {BIAS_BRAM_ELEMENTS}")

        if gather:
            assert c_in is not None and 0 < c_in <= 0xFF, f"gather requires 0 < c_in <= 255, got {c_in}"
            patch_taps = kernel_h * kernel_w * c_in
            assert patch_taps <= 4 * UE_VECTOR_SIZE, f"gather Kh*Kw*C={patch_taps} exceeds {4 * UE_VECTOR_SIZE} (MAX_CHUNKS=4)"
            chunks = (patch_taps + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
            bpp = oc_count * chunks                       # blocks_per_pixel
            blocks = out_h * out_w * bpp                  # whole weight stream
            assert bpp <= SCALE_BRAM_ELEMENTS, (
                f"gather scale needs {bpp} blocks (one pixel) > scale BRAM {SCALE_BRAM_ELEMENTS}"
            )
            if weight_reuse and bpp * bytes_per_blk > URAM_BANK_BYTES:
                raise ValueError(f"weight_reuse pattern exceeds the {URAM_BANK_BYTES // 1024} KiB URAM_B bank")
            self.write_conv2d_geometry_registers(
                out_w=out_w, out_h=out_h, ct=ct,
                kernel_w=kernel_w, kernel_h=kernel_h, oc_count=oc_count,
                row_stride=row_stride, col_stride=col_stride,
                pix_col_step=pix_col_step, pix_row_step=pix_row_step,
                gather=True, c_in=c_in, blocks_per_pixel=bpp, chunks=chunks,
                weight_reuse=weight_reuse,
                int2_weights=weight_reuse and data_type == TYPE.INT2)
            uram_length = chunks                          # itr_add = chunks
        else:
            taps = kernel_h * kernel_w * ct
            blocks = results * taps
            assert taps <= 0xFFF, f"taps={taps} exceeds the 12-bit uram_row_size field"
            scale_blocks = oc_count * taps
            assert scale_blocks <= SCALE_BRAM_ELEMENTS, (
                f"channel CONV scale pattern has {scale_blocks} blocks > scale BRAM "
                f"capacity {SCALE_BRAM_ELEMENTS}; chunk output channels"
            )
            if weight_reuse and scale_blocks * bytes_per_blk > URAM_BANK_BYTES:
                raise ValueError(f"weight_reuse pattern exceeds the {URAM_BANK_BYTES // 1024} KiB URAM_B bank")
            self.write_conv2d_geometry_registers(
                out_w=out_w, out_h=out_h, ct=ct,
                kernel_w=kernel_w, kernel_h=kernel_h, oc_count=oc_count,
                row_stride=row_stride, col_stride=col_stride,
                pix_col_step=pix_col_step, pix_row_step=pix_row_step,
                weight_reuse=weight_reuse,
                int2_weights=weight_reuse and data_type == TYPE.INT2)
            uram_length = taps                            # itr_add = Kh*Kw*CT

        if weight_reuse:
            blocks = oc_count * uram_length

        self.ue_arithmetic_op(
            0,  # broadcast_mode
            0,  # max_clear_en
            1,  # stride_z (uram_row_stride_z)
            lalu_a,
            lalu_b,
            lalu_mode.value,
            0,  # scalar
            output_uram_type.value,  # uram_section (writeback bank)
            0,  # uram_dst_addr
            output_uram_start_addr,  # uram_wb_addr
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            UE_MODE.CONV2D,
            0 if data_type == TYPE.FLOAT16 else data_type,
            act_uram_start_addr,  # uram_a_start_addr = pix_base0
            0,  # uram_b_start_addr (bank Z holds weights or TQ4 codebook)
            uram_length,  # uram_length -> URAM_ROW_SIZE -> add_itr
            weights_dram_addr,
            blocks * bytes_per_blk,  # dma_length
            results,  # output_size
            bias_adder_en=int(bias_enable),
            formats=formats,
        )

    def start_queue_for_maxpool2d_operation(self, act_sram_start_addr: int, output_sram_wb_addr: int,
                                            kernel_w: int, kernel_h: int,
                                            out_w: int, out_h: int, w_pad: int,
                                            stride_s: int,
                                            *, formats: Optional[TensorFormats] = None) -> None:
        """Emit one MAXPOOL (mode 0x3) descriptor + program its geometry registers.

        Python twin of ``ue_maxpool2d()`` in andromeda.c. Per-channel running max
        over the window: read ``formats.a`` and write one UE_VECTOR_SIZE-lane line
        in ``formats.output`` per pooled pixel. Pooling never folds across
        channel tiles — for C_in > UE_VECTOR_SIZE issue one op per channel tile.

        The padded map (halo pre-filled with -inf in ``formats.a`` when pad > 0) must be
        in URAM_A at ``act_sram_start_addr``.
        """
        formats = self._resolve_tensor_formats(formats)
        act_uram_type, act_uram_start_addr = self.sram_address_to_uram_address(act_sram_start_addr)
        assert act_uram_type == URAM_SECTION.URAM_A, "maxpool activations must live in URAM_A (bank Y)"
        output_uram_type, output_uram_start_addr = self.sram_address_to_uram_address(output_sram_wb_addr)

        taps_total = kernel_h * kernel_w * out_w * out_h
        assert taps_total <= 0xFFF, (
            f"total taps {taps_total} exceeds the 12-bit uram_row_size field; tile the output"
        )

        # MAXPOOL reuses the conv walker with oc_count = 1 and ct = 1.
        self.write_conv2d_geometry_registers(
            out_w=out_w, out_h=out_h, ct=1,
            kernel_w=kernel_w, kernel_h=kernel_h, oc_count=1,
            row_stride=w_pad, col_stride=1,
            pix_col_step=stride_s, pix_row_step=stride_s * w_pad)

        self.ue_arithmetic_op(
            0,  # broadcast_mode
            0,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.BYPASS.value,
            0,  # scalar
            output_uram_type.value,
            0,  # uram_dst_addr
            output_uram_start_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            UE_MODE.MAXPOOL,
            TYPE.IF4.value,  # data_type (unused: no X-stream in pooling)
            act_uram_start_addr,
            0,  # uram_b_start_addr
            taps_total,  # uram_length: TOTAL taps (paces the eltwise walk + walker)
            0,  # dma_start_addr (URAM-only op)
            0,  # dma_length
            out_h * out_w,  # output_size: pooled lines
            formats=formats,
        )

    def conv2d_core(self, ACT_DRAM_ADDR: int, WEIGHTS_DRAM_ADDR: int, SCALE_DRAM_ADDR: int,
                    OUTPUT_DRAM_ADDR: int, *,
                    c_in: int, in_h: int, in_w: int,
                    kernel_h: int, kernel_w: int, stride_s: int, pad: int,
                    oc_count: int, data_type: TYPE,
                    BIAS_DRAM_ADDR: Optional[int] = None,
                    relu_enable: bool = False,
                    silu_enable: bool = False,
                    gelu_enable: bool = False,
                    dilation: int = 1,
                    pad_h: Optional[int] = None,
                    act_uram_addr: int = 0x000, wb_uram_addr: int = 0x300,
                    formats: Optional[TensorFormats] = None,
                    weight_reuse: Optional[bool] = None) -> int:
        """DRAM-to-DRAM 2D convolution (single launch, one geometry).

        Emits: padded map -> URAM_A, scales -> scale BRAM, optional bias ->
        bias BRAM, the CONV2D op, and the result writeback to DRAM. Inputs must
        be pre-packed on the host:
          - ACT_DRAM_ADDR:     :func:`conv2d_pack_activation_map` bytes
          - WEIGHTS_DRAM_ADDR: :func:`conv2d_pack_weight_stream` bytes
          - SCALE_DRAM_ADDR:   :func:`conv2d_pack_scale_stream` bytes
                              (ignored for TYPE.FLOAT16)
          - BIAS_DRAM_ADDR:    :func:`conv2d_pack_bias_stream` bytes (optional)
        Output: out_h*out_w*oc_count scalars in formats.output, pixel-major with oc
        innermost, padded to a whole UE_ROW_BYTES-byte line
        (:func:`conv2d_unpack_result` reorders to (OC, out_h, out_w)).

        Geometry registers are per-launch (see
        :meth:`write_conv2d_geometry_registers`) — capture one program per
        conv geometry. Native FLOAT16 weights default to weight reuse; pack
        one pattern with out_h=out_w=1. Quantized callers retain their legacy
        stream by default and may request weight_reuse=True explicitly.
        ``pad_h`` overrides the H-axis padding (defaults to
        ``pad``; Conv1d uses pad_h=0). Returns the FLOP count of the launch.
        """
        formats = self._resolve_tensor_formats(formats)
        if weight_reuse is None:
            weight_reuse = data_type == TYPE.FLOAT16
        ct = (c_in + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        if pad_h is None:
            pad_h = pad
        h_pad = in_h + 2 * pad_h
        w_pad = in_w + 2 * pad
        eff_kh = dilation * (kernel_h - 1) + 1
        eff_kw = dilation * (kernel_w - 1) + 1
        assert h_pad >= eff_kh and w_pad >= eff_kw, "dilated kernel larger than padded map"
        out_h = (h_pad - eff_kh) // stride_s + 1
        out_w = (w_pad - eff_kw) // stride_s + 1
        taps = kernel_h * kernel_w * ct
        results = out_h * out_w * oc_count
        result_lines = (results + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        map_lines = h_pad * w_pad * ct

        assert act_uram_addr + map_lines <= wb_uram_addr, (
            f"padded map ({map_lines} lines @ {act_uram_addr:#x}) overlaps writeback base {wb_uram_addr:#x}"
        )
        assert wb_uram_addr + result_lines <= URAM_ROWS, f"writeback runs past the {URAM_ROWS}-line URAM bank"

        self.accelerator_memory_to_sram(
            accelerator_dram_address=ACT_DRAM_ADDR,
            sram_address=act_uram_addr * UE_ROW_BYTES,
            element_size=map_lines * UE_VECTOR_SIZE)
        if data_type != TYPE.FLOAT16:
            self.accelerator_memory_to_scale_sram(
                accelerator_dram_address=SCALE_DRAM_ADDR,
                element_size=oc_count * taps)
        bias_enable = BIAS_DRAM_ADDR is not None
        if bias_enable:
            self.accelerator_memory_to_bias_sram(
                accelerator_dram_address=BIAS_DRAM_ADDR,
                element_size=oc_count)

        lalu_mode, lalu_a, lalu_b = self._matmul_activation(
            gelu_enable, silu_enable, False, relu_enable, False, 0.0, float("inf"), formats=formats)

        self.start_queue_for_conv2d_operation(
            act_sram_start_addr=act_uram_addr * UE_ROW_BYTES,
            output_sram_wb_addr=wb_uram_addr * UE_ROW_BYTES,
            weights_dram_addr=WEIGHTS_DRAM_ADDR,
            kernel_w=kernel_w, kernel_h=kernel_h, ct=ct, oc_count=oc_count,
            out_w=out_w, out_h=out_h, w_pad=w_pad, stride_s=stride_s,
            data_type=data_type, bias_enable=bias_enable,
            lalu_mode=lalu_mode, lalu_a=lalu_a, lalu_b=lalu_b,
            dilation=dilation, formats=formats, weight_reuse=weight_reuse)

        self.sram_to_accelerator_memory(
            sram_address=wb_uram_addr * UE_ROW_BYTES,
            accelerator_dram_address=OUTPUT_DRAM_ADDR,
            element_size=result_lines * UE_VECTOR_SIZE)

        total_flops = 2 * results * taps * UE_VECTOR_SIZE
        if bias_enable:
            total_flops += results
        if relu_enable:
            total_flops += results
        if silu_enable or gelu_enable:
            total_flops += 4 * results
        return total_flops

    def conv2d_auto(self, *, weight: torch.Tensor, strategy: Optional[str] = None, bias: Optional[torch.Tensor] = None,
                    band=None, scratch_addr: Optional[int] = None, scratch_bytes: int = 32 << 20, params_ue=None,
                    cache: Optional[dict] = None, **conv2d_core_kwargs) -> int:
        """Conv router: ``strategy`` = "native" (CONV2D walker), "naive" (im2col + matmul) or "wino" (Winograd);
        None uses the default rule in :func:`conv_strategy`. ``weight`` is float; data_type=TYPE.IF8 / IF4
        quantizes it here (native and naive; wino needs bf16). Takes conv2d_core's geometry and
        ACT_DRAM_ADDR (conv2d_pack_activation_map layout), writes OUTPUT_DRAM_ADDR as [out_h][out_w][oc rounded
        up to UE_VECTOR_SIZE] bf16. ``band`` = (row0, row1, col0, col1) of output pixels for this engine; ``params_ue`` uploads
        the weights (the primary engine when emitting on a worker); pass the same ``cache`` dict to every engine's
        call to upload them once. Raises ValueError if the strategy cannot run the conv. Returns the conv's FLOPs.
        """
        kw = conv2d_core_kwargs
        act = next((k[:-7] for k in ("relu_enable", "silu_enable", "gelu_enable") if kw.pop(k, False)), None)
        ACT, OUT, dt = kw.pop("ACT_DRAM_ADDR"), kw.pop("OUTPUT_DRAM_ADDR"), kw.pop("data_type", None)
        g = ConvGeom(**kw)
        s = conv_strategy(g, dt, strategy)
        key = (id(weight), id(bias), s, dt, str(g), g.ph, g.pw)
        P = cache.get(key) if cache is not None else None
        if P is None:
            P = _conv_prepare(params_ue or self, g, s, weight, bias, dt)
            if cache is not None:
                cache[key] = P
        ra, rb, ca, cb = band or (0, g.Hout, 0, g.Wout)
        if rb > ra and cb > ca:
            X = _ConvMap(g.H, g.W, g.Ci, g.ph, g.pw, ACT)
            Y = _ConvMap(g.Hout, g.Wout, g.Co, 0, 0, OUT)
            scratch = self.allocate_tensor_dram(scratch_bytes) if scratch_addr is None else scratch_addr
            gM = self.alloc_isa_reg()
            {"native": _conv_emit_native, "naive": _conv_emit_naive, "wino": _conv_emit_wino}[s](
                self, P, g, X, Y, (ra, rb, ca, cb), act, scratch, scratch_bytes, gM)
            self.release_isa_reg()
        return 2 * g.Hout * g.Wout * g.kh * g.kw * g.c_in * g.oc

    def conv1d_core(self, ACT_DRAM_ADDR: int, WEIGHTS_DRAM_ADDR: int, SCALE_DRAM_ADDR: int,
                    OUTPUT_DRAM_ADDR: int, *,
                    c_in: int, length: int, kernel_size: int, stride_s: int, pad: int,
                    oc_count: int, data_type: TYPE,
                    BIAS_DRAM_ADDR: Optional[int] = None,
                    relu_enable: bool = False,
                    silu_enable: bool = False,
                    gelu_enable: bool = False,
                    dilation: int = 1,
                    act_uram_addr: int = 0x000, wb_uram_addr: int = 0x300,
                    formats: Optional[TensorFormats] = None,
                    weight_reuse: Optional[bool] = None) -> int:
        """DRAM-to-DRAM 1D convolution (Whisper-style audio conv stem).

        A Conv1d over (C, T) is CONV2D with H = 1 / Kh = 1: channels in the
        URAM lanes, time on the W axis, padding on the time axis only. The
        activation map is packed by :func:`conv2d_pack_activation_map` from a
        (C, 1, T) tensor with ``pad_h=0``; weights/scales/bias use the same
        packers with kernel shape (OC, C, 1, K). Covers e.g.
        Conv1d(n_mels->d, 3, stride=1, padding=1) and
        Conv1d(d->d, 3, stride=2, padding=1) + GELU.
        """
        formats = self._resolve_tensor_formats(formats)
        return self.conv2d_core(
            ACT_DRAM_ADDR, WEIGHTS_DRAM_ADDR, SCALE_DRAM_ADDR, OUTPUT_DRAM_ADDR,
            c_in=c_in, in_h=1, in_w=length,
            kernel_h=1, kernel_w=kernel_size, stride_s=stride_s,
            pad=pad, pad_h=0,
            oc_count=oc_count, data_type=data_type,
            BIAS_DRAM_ADDR=BIAS_DRAM_ADDR,
            relu_enable=relu_enable, silu_enable=silu_enable, gelu_enable=gelu_enable,
            dilation=dilation,
            act_uram_addr=act_uram_addr, wb_uram_addr=wb_uram_addr, formats=formats,
            weight_reuse=weight_reuse)

    # -------------------------------------------------------------------------
    # Layer-level drivers: full-tensor conv / pool via multiple launches.
    #
    # A single launch is capped by the 8192-entry scale BRAM (X blocks), the
    # URAM bank (padded map below the writeback base), the 16-bit output_size
    # and the 12-bit uram_row_size. Real model layers (224x224 stems, 64x64
    # latents, T=3000 audio) exceed those, so these drivers tile the output
    # and output channels inside one resident program, then assemble the
    # tiled result after a single bulk readback.
    # -------------------------------------------------------------------------

    def _capture_conv2d_tile_loop(self, *, n_tiles: int,
                                  act_base: int, act_bytes: int,
                                  weights_dram_addr: int,
                                  out_base: int, out_bytes: int,
                                  kernel_w: int, kernel_h: int, ct: int,
                                  oc_count: int, out_w: int, out_h: int,
                                  w_pad: int, stride_s: int, dilation: int,
                                  data_type: TYPE,
                                  scale_dram_addr: int, scale_count: int,
                                  bias_dram_addr: Optional[int], results: int,
                                  lalu_mode: LALU_MODE, lalu_a: int, lalu_b: int,
                                  gather: bool = False, c_in: Optional[int] = None,
                                  act_uram_addr: int = 0x000,
                                  wb_uram_addr: int = 0x300,
                                  formats: Optional[TensorFormats] = None,
                                  weight_reuse: bool = False) -> None:
        """Capture ONE resident PBI tile loop covering ``n_tiles`` same-shape
        conv tiles — the single code piece the engine executes end-to-end
        with no host involvement.

        Emitted stream (the proven eltwise_core_dram_pbi shape):
          scale BRAM load (once — contents persist; the per-op read address
          restarts at op start), optional bias BRAM load (once per oc chunk),
          initialize activation/output address registers,
          abs-jump i-cache anchor,
          loop_start(n_tiles):
            PBI memcpy DRAM->URAM_A,
            CONFIG + CONV2D           (constant descriptor for this group;
                                       ordered queued geometry precedes it)
            PBI writeback URAM->DRAM,
            advance the address registers by act_bytes/out_bytes,
          loop_end.

        Activation windows must be pre-staged contiguously at ``act_base``
        (slot i at ``act_base + i*act_bytes``); results land contiguously at
        ``out_base``. Iteration 0 uses the base addresses.
        """
        formats = self._resolve_tensor_formats(formats)
        if data_type != TYPE.FLOAT16:
            self.accelerator_memory_to_scale_sram(scale_dram_addr, scale_count)
        if bias_dram_addr is not None:
            # CONV rewinds bias after each pixel's OC vector. The packed
            # allocation contains only oc_count entries, even for large tiles.
            self.accelerator_memory_to_bias_sram(bias_dram_addr, oc_count)

        # The running act-read / result-write DRAM addresses live in ISA GP
        # registers (word address = byte >> 3, the REG_REWRITE convention).
        # PBI pointer post-increment does NOT survive here: the CONV op streams
        # weights through the shared DMA address register, corrupting a pointer
        # accumulator that spans it (tile 0 was exact, tiles 1+ misaligned). So
        # each memcpy RE-SOURCES its DRAM address from a GP register via
        # REG_REWRITE (reloaded immediately before the transfer, overriding
        # whatever CONV left) with the length re-asserted in the descriptor,
        # and the registers are advanced explicitly once per iteration.
        act_reg = self.alloc_isa_reg()
        out_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(act_reg, act_base >> 3)
        self.generate_instruction_add_set(out_reg, out_base >> 3)

        # Abs-jump anchor: reloads the i-cache so loop_end's RELA_JNZ lands
        # inside the cache window (eltwise_core_dram_pbi pattern).
        program_dram_start_addr = self.get_program_dram_addr()
        self.generate_instruction_jump_abs(
            ue_35bit_addr_shifter(
                program_dram_start_addr
                + (self.capture_count + 1) * INSTRUCTION_SIZE_BYTES))
        self.loop_start(loop_cnt=n_tiles)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0,
            sram_address=act_uram_addr * UE_ROW_BYTES,
            element_size=0,
            memcpy_length_bytes=act_bytes,
            general_reg_src=act_reg,
        )
        self.start_queue_for_conv2d_operation(
            act_sram_start_addr=act_uram_addr * UE_ROW_BYTES,
            output_sram_wb_addr=wb_uram_addr * UE_ROW_BYTES,
            weights_dram_addr=weights_dram_addr,
            kernel_w=kernel_w, kernel_h=kernel_h, ct=ct, oc_count=oc_count,
            out_w=out_w, out_h=out_h, w_pad=w_pad, stride_s=stride_s,
            data_type=data_type, bias_enable=bias_dram_addr is not None,
            lalu_mode=lalu_mode, lalu_a=lalu_a, lalu_b=lalu_b,
            dilation=dilation, gather=gather, c_in=c_in, formats=formats,
            weight_reuse=weight_reuse)
        self.sram_to_accelerator_memory(
            sram_address=wb_uram_addr * UE_ROW_BYTES,
            accelerator_dram_address=0,
            element_size=0,
            memcpy_length_bytes=out_bytes,
            general_reg_src=out_reg,
        )
        # Advance the running addresses (word units) for the next tile.
        self.generate_instruction_add_imm(src_reg_idx=act_reg, immediate_value=act_bytes >> 3)
        self.generate_instruction_add_imm(src_reg_idx=out_reg, immediate_value=out_bytes >> 3)
        loop_body_size = self.loop_end()
        assert loop_body_size <= 256, (
            f"conv tile loop body {loop_body_size} instructions exceeds i-cache budget")
        self.release_isa_reg()  # out_reg
        self.release_isa_reg()  # act_reg

    def run_conv2d_layer(self, x: torch.Tensor, w_codes: torch.Tensor, *,
                         stride_s: int, pad: int, pad_h: Optional[int] = None,
                         dilation: int = 1, scale_mag: float = 1.0,
                         block_scales: Optional[torch.Tensor] = None,
                         bias: Optional[torch.Tensor] = None,
                         relu_enable: bool = False, silu_enable: bool = False,
                         gelu_enable: bool = False,
                         data_type: TYPE = TYPE.IF4,
                         wb_uram_addr: int = 0x300,
                         gather: Optional[bool] = None,
                         timeout_s: float = 300.0,
                         formats: Optional[TensorFormats] = None) -> torch.Tensor:
        """Full-tensor Conv2d layer as one resident multi-geometry program.

        x: (C, H, W), stored in formats.a; w_codes: (OC, C, kh, kw).
        TYPE.FLOAT16 stores floating weights in formats.b (BF16 or FP16),
        bypasses block scales, and keeps one pattern in bank Z. Quantized
        types accept integer hardware codes. ``scale_mag`` is the positive, uniform IF4-INT scale.
        For block-quantized weights, ``block_scales`` carries the signed BF16
        hardware scales instead: negative selects INT4 and positive selects
        FP4. In channels mode its shape is
        ``(OC, kh*kw*ceil(C/64))`` in ``[oc, ky, kx, ct]`` order; in gather
        mode it is ``(OC, ceil(kh*kw*C/64))``. Symmetric padding via pad/pad_h;
        for asymmetric padding pre-pad x and pass pad=0.
        Conv1d layers: x = (C, 1, T), kernel (OC, C, 1, k), pad_h=0.

        Execution model (single big stream): every exact tile window is staged
        contiguously in DRAM with ONE bulk DMA, then one captured program runs
        one :meth:`_capture_conv2d_tile_loop` per ordered
        interior/right/bottom/corner geometry group and OC chunk.  CONFIG
        instructions switch geometry inside that SAME resident program.  The
        whole result region is read back with one bulk DMA, so a layer remains
        exactly one capture + one program + one execute without recomputing
        overlap-clamped edge pixels.
        """
        formats = self._resolve_tensor_formats(formats)
        assert data_type in (TYPE.FLOAT16, TYPE.INT2, TYPE.IF4, TYPE.IF8), \
            f"layer driver supports FLOAT16/INT2/IF4/IF8 weights, got {data_type}"
        C, H, W = x.shape
        OC, wc_c, kernel_h, kernel_w = w_codes.shape
        assert wc_c == C, f"weight C_in {wc_c} != activation C {C}"
        if pad_h is None:
            pad_h = pad
        ct = (C + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        taps = kernel_h * kernel_w * ct
        lalu_mode, lalu_a, lalu_b = _conv_fused_lalu(relu_enable, silu_enable, gelu_enable,
                                                     params_format=formats.params)

        # Gather mode (small-C, UE_CONV_CTRL[31]): computes the whole im2col
        # patch as a plain dot -> ~9x utilization on C_in=3/4 stems. The gather
        # result rejoins the standard dot epilogue, so per-result bias and the
        # fused LALU remain available. The four-channel walker supports up to
        # four 64-tap chunks. Auto-engage only when the slower of patch
        # production and dot consumption beats channels mode;
        # ``gather=True/False`` forces it.
        patch_taps = kernel_h * kernel_w * C
        chunks = (patch_taps + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        can_gather = C <= 255 and patch_taps <= 4 * UE_VECTOR_SIZE
        gather_producer_cycles = kernel_h * kernel_w * ((C + 3) // 4)
        gather_cycles_per_pixel = max(gather_producer_cycles, OC * chunks)
        channel_cycles_per_pixel = OC * taps
        beneficial = gather_cycles_per_pixel < channel_cycles_per_pixel
        use_gather = (can_gather and beneficial) if gather is None else bool(gather)
        if use_gather and not can_gather:
            raise ValueError(
                f"gather=True unsupported here: need C<=255 (got {C}) and "
                f"Kh*Kw*C<={4 * UE_VECTOR_SIZE} (got {patch_taps})")
        native_weights = data_type == TYPE.FLOAT16
        scales_per_oc = chunks if use_gather else taps
        if native_weights and (block_scales is not None or
                               isinstance(scale_mag, torch.Tensor) or scale_mag != 1.0):
            raise ValueError("FLOAT16 weights are used directly without block scales")
        if block_scales is not None:
            block_scales = block_scales.detach().to(device="cpu", dtype=formats.scale.dtype)
            expected = (OC, scales_per_oc)
            if tuple(block_scales.shape) != expected:
                raise ValueError(
                    f"block_scales has shape {tuple(block_scales.shape)}, "
                    f"expected {expected} for {'gather' if use_gather else 'channels'} mode")
            if not torch.isfinite(block_scales.float()).all() or (block_scales == 0).any():
                raise ValueError("block_scales entries must be finite and non-zero")
        else:
            if isinstance(scale_mag, torch.Tensor):
                raise TypeError(
                    "scale_mag is a scalar magnitude; pass signed per-block values "
                    "with block_scales=")
            if not math.isfinite(float(scale_mag)) or float(scale_mag) <= 0:
                raise ValueError(f"scale_mag must be finite and > 0, got {scale_mag!r}")
        if bias is not None and tuple(bias.shape) != (OC,):
            raise ValueError(f"bias has shape {tuple(bias.shape)}, expected ({OC},)")

        out_h, out_w, oc_chunk, tiles = plan_conv2d_layer_tiles(
            c_in=C, oc_count=OC, in_h=H, in_w=W,
            kernel_h=kernel_h, kernel_w=kernel_w, stride_s=stride_s,
            pad=pad, pad_h=pad_h, dilation=dilation,
            gather=use_gather, bias_enabled=bias is not None,
            wb_uram_addr=wb_uram_addr,
            weight_block_limit=min(SCALE_BRAM_ELEMENTS, URAM_BANK_BYTES //
                (UE_ROW_BYTES if native_weights else ue_weight_bytes(UE_VECTOR_SIZE, data_type))))
        n_chunks = -(-OC // oc_chunk)
        assert OC % oc_chunk == 0, (
            "planner must choose a divisor of OC so every descriptor and "
            "result chunk uses the same oc_count")

        groups, activation_bytes, chunk_output_bytes = \
            conv2d_tiled_dram_layout(tiles, ct, oc_chunk)
        if (len(groups) > 1
                and self.conv_geometry_mode != CONV_GEOMETRY_QUEUE_CONFIG):
            raise RuntimeError(
                "exact convolution edge tiles require queue-config-v1 geometry")

        # Stage every exact tile window in geometry-group order; ONE bulk DMA.
        staged = conv2d_pack_activation_tiles(
            x, tiles, pad=pad, pad_h=pad_h, dtype=formats.a.dtype)
        assert staged.numel() * staged.element_size() == activation_bytes
        ACT_BASE = self.allocate_params_dram(activation_bytes)
        self.dma_write(DMA_DEVICE_H2C, ACT_BASE, staged, staged.numel() * 2)
        OUT_BASE = self.allocate_tensor_dram(n_chunks * chunk_output_bytes)

        # ONE capture wrapping the whole layer: each OC chunk contains ordered
        # interior/right/bottom/corner CONFIG + PBI loop blocks.
        self.start_capture()
        for ci, oc0 in enumerate(range(0, OC, oc_chunk)):
            n_oc = oc_chunk
            wc = w_codes[oc0:oc0 + n_oc]
            # A scalar is the backwards-compatible forced-INT path. Signed
            # block scales pass through unchanged so IF4 MixMSE can select
            # INT4/FP4 independently for every 64-value block.
            chunk_scale = None if native_weights else _conv2d_chunk_scale(
                block_scales, scale_mag, oc0=oc0, n_oc=n_oc)
            # Keep one weight pattern in bank Z for the complete tile.
            if use_gather:
                w_stream = conv2d_pack_weight_stream_gather(
                    wc, 1, 1, data_type, weight_format=formats.b)
                scale_stream = None if native_weights else conv2d_pack_scale_stream_gather(
                    chunk_scale, n_oc, chunks, dtype=formats.scale.dtype)
            else:
                w_stream = conv2d_pack_weight_stream(
                    wc, 1, 1, data_type, weight_format=formats.b)
                scale_stream = None if native_weights else conv2d_pack_scale_stream(
                    chunk_scale, n_oc, taps, 1, 1, dtype=formats.scale.dtype)
            WEIGHTS_DRAM_ADDR = self.allocate_params_dram(w_stream.numel())
            self.dma_write(
                DMA_DEVICE_H2C, WEIGHTS_DRAM_ADDR,
                w_stream, w_stream.numel())
            SCALE_DRAM_ADDR = 0
            if scale_stream is not None:
                SCALE_DRAM_ADDR = self.allocate_params_dram(scale_stream.numel() * 2)
                self.dma_write(DMA_DEVICE_H2C, SCALE_DRAM_ADDR,
                               scale_stream, scale_stream.numel() * 2)
            BIAS_DRAM_ADDR = None
            if bias is not None:
                bias_stream = conv2d_pack_bias_stream(
                    bias[oc0:oc0 + n_oc], 1, 1, dtype=formats.bias.dtype)
                BIAS_DRAM_ADDR = self.allocate_params_dram(
                    bias_stream.numel() * 2)
                self.dma_write(
                    DMA_DEVICE_H2C, BIAS_DRAM_ADDR,
                    bias_stream, bias_stream.numel() * 2)
            for (start, stop, th, tw, _win_h, win_w,
                 act_offset, act_bytes, out_offset, out_bytes,
                 _result_lines) in groups:
                if use_gather:
                    scale_count = n_oc * chunks
                else:
                    scale_count = n_oc * taps
                self._capture_conv2d_tile_loop(
                    n_tiles=stop - start,
                    act_base=ACT_BASE + act_offset, act_bytes=act_bytes,
                    weights_dram_addr=WEIGHTS_DRAM_ADDR,
                    out_base=(OUT_BASE + ci * chunk_output_bytes + out_offset),
                    out_bytes=out_bytes,
                    kernel_w=kernel_w, kernel_h=kernel_h, ct=ct,
                    oc_count=n_oc, out_w=tw, out_h=th,
                    w_pad=win_w, stride_s=stride_s, dilation=dilation,
                    data_type=data_type,
                    scale_dram_addr=SCALE_DRAM_ADDR,
                    scale_count=scale_count,
                    bias_dram_addr=BIAS_DRAM_ADDR, results=th * tw * n_oc,
                    lalu_mode=lalu_mode, lalu_a=lalu_a, lalu_b=lalu_b,
                    gather=use_gather, c_in=C, weight_reuse=True,
                    wb_uram_addr=wb_uram_addr, formats=formats)
        self.stop_capture()
        self.generate_instruction_halt()
        program_dram_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(program_dram_addr)
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(inst_bytes)
        self.start_execute_from_dram(program_dram_addr)
        self.wait_queue(timeout_s)
        # Stash the whole-layer program size and HW execute latency so callers
        # / tests can report them (the capture buffer is cleared just below).
        self.last_conv_inst_bytes = inst_bytes
        self.last_conv_cycles = self.read_latency_cycles()
        if getattr(self, 'layer_trace_callback', None) is not None:
            self.layer_trace_callback(self, program_dram_addr, self.last_conv_cycles)
        self.clear_capture_buffer()

        # ONE bulk readback for the whole layer; scatter exact grouped tiles.
        big = self.dma_from_accelerator_memory(
            OUT_BASE, (n_chunks * chunk_output_bytes // 2,), dtype=formats.output.dtype)
        return conv2d_unpack_tiled_result(
            big, tiles, out_h, out_w, OC, oc_chunk)

    def run_maxpool2d_layer(self, x: torch.Tensor, *, kernel: int, stride_s: int,
                            pad: int, wb_uram_addr: int = 0x300,
                            timeout_s: float = 300.0,
                            formats: Optional[TensorFormats] = None) -> torch.Tensor:
        """Full-tensor MaxPool2d layer for any channel count.

        Tiles over 64-channel groups (pooling never folds across lanes) and
        over output rows so the launch's total tap count fits the 12-bit
        uram_row_size field (k*k*tile_pixels <= 4095 — e.g. k=5 caps at 163
        output pixels per launch) and the padded window fits the URAM tile.
        The -inf halo is host-materialised once in ``formats.a``.
        Returns (C, out_h, out_w) in ``formats.output``.
        """
        formats = self._resolve_tensor_formats(formats)
        import torch.nn.functional as F
        C, H, W = x.shape
        h_pad, w_pad = H + 2 * pad, W + 2 * pad
        out_h = (h_pad - kernel) // stride_s + 1
        out_w = (w_pad - kernel) // stride_s + 1

        def fits(rows: int) -> bool:
            win_h = (rows - 1) * stride_s + kernel
            return (kernel * kernel * rows * out_w <= 0xFFF
                    and win_h * w_pad <= wb_uram_addr
                    and wb_uram_addr + rows * out_w <= URAM_ROWS
                    and rows * out_w <= 0xFFFF)

        rows_per = 1
        while rows_per < out_h and fits(rows_per + 1):
            rows_per += 1
        assert fits(rows_per), (
            f"one output row does not fit a launch (out_w={out_w}, k={kernel})")

        x_padded = F.pad(x.to(formats.a.dtype), (pad, pad, pad, pad),
                         value=float('-inf'))
        out = torch.zeros(C, out_h, out_w, dtype=formats.output.dtype)

        # Overlap-clamped row chunks: every chunk is exactly rows_per rows
        # (the last one shifted up to overlap), so all (channel tile, row
        # chunk) slots share ONE geometry and the layer is ONE program.
        rh = rows_per
        oy0s = list(range(0, max(out_h - rh, 0) + 1, rh))
        if oy0s[-1] != out_h - rh:
            oy0s.append(out_h - rh)

        win_h = (rh - 1) * stride_s + kernel
        win_lines = win_h * w_pad
        act_bytes = win_lines * UE_ROW_BYTES
        out_bytes = rh * out_w * UE_ROW_BYTES
        # Stage all (channel tile, row chunk) maps contiguously; ONE bulk DMA.
        slots = []
        for c0 in range(0, C, UE_VECTOR_SIZE):
            n_ch = min(UE_VECTOR_SIZE, C - c0)
            for oy0 in oy0s:
                slots.append((c0, n_ch, oy0))
        staged = torch.empty(len(slots) * win_lines, UE_VECTOR_SIZE,
                             dtype=formats.a.dtype)
        for i, (c0, n_ch, oy0) in enumerate(slots):
            y0 = oy0 * stride_s
            staged[i * win_lines:(i + 1) * win_lines] = conv2d_pack_activation_map(
                x_padded[c0:c0 + n_ch, y0:y0 + win_h, :], 0,
                pad_value=float('-inf'))
        ACT_BASE = self.allocate_params_dram(len(slots) * act_bytes)
        self.dma_write(self.h2c_device, ACT_BASE, staged, staged.numel() * 2)
        OUT_BASE = self.allocate_tensor_dram(len(slots) * out_bytes)

        # ONE capture for the whole layer: PBI pointers + loop over every
        # slot (geometry is channel-tile independent).
        # Running act-read / result-write DRAM addresses in ISA GP registers
        # (word address = byte >> 3), re-sourced per iteration via REG_REWRITE
        # and advanced explicitly — same robust pattern as the conv tile loop
        # (PBI pointer post-increment is unreliable across the pool op).
        self.start_capture()
        act_reg = self.alloc_isa_reg()
        out_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(act_reg, ACT_BASE >> 3)
        self.generate_instruction_add_set(out_reg, OUT_BASE >> 3)
        program_dram_start_addr = self.get_program_dram_addr()
        self.generate_instruction_jump_abs(
            ue_35bit_addr_shifter(
                program_dram_start_addr
                + (self.capture_count + 1) * INSTRUCTION_SIZE_BYTES))
        self.loop_start(loop_cnt=len(slots))
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0, sram_address=0x00000,
            element_size=0, memcpy_length_bytes=act_bytes, general_reg_src=act_reg)
        self.start_queue_for_maxpool2d_operation(
            act_sram_start_addr=0x00000,
            output_sram_wb_addr=wb_uram_addr * UE_ROW_BYTES,
            kernel_w=kernel, kernel_h=kernel,
            out_w=out_w, out_h=rh, w_pad=w_pad, stride_s=stride_s, formats=formats)
        self.sram_to_accelerator_memory(
            sram_address=wb_uram_addr * UE_ROW_BYTES,
            accelerator_dram_address=0,
            element_size=0, memcpy_length_bytes=out_bytes, general_reg_src=out_reg)
        self.generate_instruction_add_imm(src_reg_idx=act_reg, immediate_value=act_bytes >> 3)
        self.generate_instruction_add_imm(src_reg_idx=out_reg, immediate_value=out_bytes >> 3)
        loop_body_size = self.loop_end()
        assert loop_body_size <= 256
        self.release_isa_reg()  # out_reg
        self.release_isa_reg()  # act_reg
        self.stop_capture()
        self.generate_instruction_halt()
        program_dram_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(program_dram_addr)
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(inst_bytes)
        self.start_execute_from_dram(program_dram_addr)
        self.wait_queue(timeout_s)
        # Stash whole-layer program size + HW execute latency for tests/callers.
        self.last_maxpool_inst_bytes = inst_bytes
        self.last_maxpool_cycles = self.read_latency_cycles()
        if getattr(self, 'layer_trace_callback', None) is not None:
            self.layer_trace_callback(self, program_dram_addr, self.last_maxpool_cycles)
        self.clear_capture_buffer()

        big = self.dma_from_accelerator_memory(
            OUT_BASE, (len(slots) * rh * out_w * UE_VECTOR_SIZE,), dtype=formats.output.dtype)
        big = big.view(len(slots), rh * out_w * UE_VECTOR_SIZE)
        for i, (c0, n_ch, oy0) in enumerate(slots):
            out[c0:c0 + n_ch, oy0:oy0 + rh, :] = \
                maxpool2d_unpack_result(big[i], rh, out_w)[:n_ch]
        return out

    def run_maxpool2d_chain(self, x: torch.Tensor, *, kernel: int, stride_s: int,
                            pad: int, chain: int, wb_uram_addr: int = 0x300,
                            timeout_s: float = 10.0) -> torch.Tensor:
        """N chained MaxPool2d stages as ONE captured program (single execute).

        YOLO SPPF is MaxPool2d(5, s=1, p=2) applied 3x. Naively each stage is a
        host round-trip: read the pooled map back, re-materialise the -inf halo,
        re-upload. Instead every stage's destination map is pre-filled with -inf
        ONCE on the host, and each stage's writeback lands STRIDED into that
        map's interior (one output row per chunk, jumping a padded row between
        chunks) so the halo ring survives untouched and the next stage reads the
        buffer in place. All stages share one geometry, so the whole chain is a
        single capture + single execute with no host in the loop.

        Requires ``stride_s == 1`` and ``pad == (kernel-1)//2`` (out == in, so a
        stage's output exactly fills the next stage's interior) and ``C <= 64``
        (one URAM line per pixel). Returns (C, H, W).
        """
        C, H, W = x.shape
        assert C <= UE_VECTOR_SIZE, "chain path packs one URAM line per pixel (C <= 64)"
        assert stride_s == 1 and 2 * pad == kernel - 1, \
            "chained pooling needs out == in (stride 1, pad = (kernel-1)//2)"
        assert chain >= 1
        h_pad, w_pad = H + 2 * pad, W + 2 * pad
        out_h, out_w = H, W
        lines = h_pad * w_pad                     # ct = 1 (C <= 64)
        neg_inf = float('-inf')

        # buf[0] = host-packed padded input; buf[1..chain-1] = fully -inf, each
        # receives the previous stage's interior writeback.
        bufs = []
        act0 = conv2d_pack_activation_map(x.to(torch.bfloat16), pad, pad_value=neg_inf)
        b0 = self.allocate_params_dram(lines * UE_ROW_BYTES)
        self.dma_write(DMA_DEVICE_H2C, b0, act0, act0.numel() * 2)
        bufs.append(b0)
        halo = torch.full((lines, UE_VECTOR_SIZE), neg_inf, dtype=torch.bfloat16)
        for _ in range(1, chain):
            b = self.allocate_params_dram(lines * UE_ROW_BYTES)
            self.dma_write(DMA_DEVICE_H2C, b, halo, halo.numel() * 2)
            bufs.append(b)
        OUT = self.allocate_tensor_dram(out_h * out_w * UE_ROW_BYTES)

        row_bytes = out_w * UE_ROW_BYTES                   # one output row of URAM lines
        pad_row_bytes = w_pad * UE_ROW_BYTES               # one padded-map row
        interior = (pad * w_pad + pad) * UE_ROW_BYTES      # byte offset of pixel (pad, pad)

        self.start_capture()
        for i in range(chain):
            self.accelerator_memory_to_sram(
                accelerator_dram_address=bufs[i], sram_address=0x00000,
                element_size=lines * UE_VECTOR_SIZE)
            self.start_queue_for_maxpool2d_operation(
                act_sram_start_addr=0x00000, output_sram_wb_addr=wb_uram_addr * UE_ROW_BYTES,
                kernel_w=kernel, kernel_h=kernel,
                out_w=out_w, out_h=out_h, w_pad=w_pad, stride_s=stride_s)
            if i + 1 < chain:
                # Strided: drop each output row into the next map's interior,
                # leaving its pre-filled -inf halo ring untouched. An output row
                # of out_w*128 B overflows the 17-bit stride chunk field once
                # out_w >= 1024 (and the field is masked, not checked), so fall
                # back to one contiguous write per row there — same fix as
                # run_nn_upsample_2x.
                if (row_bytes <= UE_STRIDE_CHUNK_MAX_BYTES
                        and pad_row_bytes <= UE_STRIDE_JUMP_MAX_BYTES):
                    self.sram_to_accelerator_memory(
                        sram_address=wb_uram_addr * UE_ROW_BYTES,
                        accelerator_dram_address=bufs[i + 1] + interior,
                        element_size=out_h * out_w * UE_VECTOR_SIZE,
                        stride_bytes_per_chunk=row_bytes,
                        stride_jump_bytes=pad_row_bytes)
                else:
                    for r in range(out_h):
                        self.sram_to_accelerator_memory(
                            sram_address=(wb_uram_addr * UE_ROW_BYTES) + r * row_bytes,
                            accelerator_dram_address=bufs[i + 1] + interior + r * pad_row_bytes,
                            element_size=0,
                            memcpy_length_bytes=row_bytes)
            else:
                self.sram_to_accelerator_memory(
                    sram_address=wb_uram_addr * UE_ROW_BYTES,
                    accelerator_dram_address=OUT,
                    element_size=out_h * out_w * UE_VECTOR_SIZE)
        self.stop_capture()
        self.generate_instruction_halt()
        program_dram_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(program_dram_addr)
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(inst_bytes)
        self.start_execute_from_dram(program_dram_addr)
        self.wait_queue(timeout_s)
        self.last_maxpool_inst_bytes = inst_bytes
        self.last_maxpool_cycles = self.read_latency_cycles()
        self.clear_capture_buffer()

        flat = self.dma_from_accelerator_memory(OUT, (out_h * out_w * UE_VECTOR_SIZE,))
        return maxpool2d_unpack_result(flat, out_h, out_w)[:C]

    def run_conv_transpose2d_k4s2p1(self, x: torch.Tensor, w_codes: torch.Tensor, *,
                                    scale_mag: float = 1.0,
                                    data_type: TYPE = TYPE.IF4,
                                    wb_uram_addr: int = 0x300,
                                    timeout_s: float = 10.0) -> torch.Tensor:
        """ConvTranspose2d(C, OC, kernel_size=4, stride=2, padding=1) — the
        standard UNet/GAN/SAM 2x upsampler — with no new hardware.

        Sub-pixel decomposition (see conv_transpose2d_k4s2p1_decompose): each
        output parity class (oy%2, ox%2) is an ordinary k=2 s=1 conv of the
        input padded by one row/column on one side, using a 2x2 sub-grid of
        the 4x4 kernel; the four (OC, H, W) results interleave into
        (OC, 2H, 2W). All four sub-convs share one geometry, so they run as
        ONE captured program. w_codes: (C_in, C_out, 4, 4) integer hardware
        codes in ConvTranspose weight layout, IF4-INT with |scale| =
        ``scale_mag``. Returns (OC, 2H, 2W) bf16.
        """
        assert data_type == TYPE.IF4
        import torch.nn.functional as F
        C, H, W = x.shape
        assert w_codes.shape[0] == C and w_codes.shape[2:] == (4, 4)
        OC = w_codes.shape[1]
        ct = (C + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        taps = 4 * ct  # 2x2 sub-kernel per parity class
        results = H * W * OC
        result_lines = (results + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        subs = conv_transpose2d_k4s2p1_decompose(w_codes)
        x_bf16 = x.to(torch.bfloat16)

        sub_bufs = []
        for (a, b, side_pad, w_sub) in subs:
            xs = F.pad(x_bf16, side_pad)  # (C, H+1, W+1)
            act_map = conv2d_pack_activation_map(xs, 0)
            w_stream = conv2d_pack_weight_stream(w_sub, H, W, data_type)
            scale_stream = conv2d_pack_scale_stream(-abs(scale_mag), OC, taps, H, W)
            ACT = self.allocate_params_dram(act_map.numel() * 2)
            self.dma_write(DMA_DEVICE_H2C, ACT, act_map, act_map.numel() * 2)
            WTS = self.allocate_params_dram(w_stream.numel())
            self.dma_write(DMA_DEVICE_H2C, WTS, w_stream, w_stream.numel())
            SCL = self.allocate_params_dram(scale_stream.numel() * 2)
            self.dma_write(DMA_DEVICE_H2C, SCL, scale_stream, scale_stream.numel() * 2)
            OUT = self.allocate_tensor_dram(result_lines * UE_ROW_BYTES)
            sub_bufs.append((a, b, ACT, WTS, SCL, OUT))

        self.start_capture()
        for (a, b, ACT, WTS, SCL, OUT) in sub_bufs:
            self.conv2d_core(
                ACT, WTS, SCL, OUT,
                c_in=C, in_h=H + 1, in_w=W + 1,
                kernel_h=2, kernel_w=2, stride_s=1, pad=0,
                oc_count=OC, data_type=data_type, wb_uram_addr=wb_uram_addr)
        self.stop_capture()
        self.generate_instruction_halt()
        program_dram_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(program_dram_addr)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.start_execute_from_dram(program_dram_addr)
        self.wait_queue(timeout_s)

        out = torch.empty(OC, 2 * H, 2 * W, dtype=torch.bfloat16)
        for (a, b, _, _, _, OUT) in sub_bufs:
            flat = self.dma_from_accelerator_memory(OUT, (result_lines * UE_VECTOR_SIZE,))
            out[:, a::2, b::2] = conv2d_unpack_result(flat, H, W, OC)
        self.clear_capture_buffer()
        return out

    def run_group_norm(self, x: torch.Tensor, *, num_groups: int = 32,
                       gamma: Optional[torch.Tensor] = None,
                       beta: Optional[torch.Tensor] = None,
                       eps: float = 1e-5,
                       timeout_s: float = 60.0) -> torch.Tensor:
        """GroupNorm over (C, H, W) — every VAE decoder ResNetBlock and the
        final norm_out. Matches ``F.group_norm`` to within bf16 accumulation
        error (this is an SNR-gated op, not a bit-exact one).

        Three stages (see :func:`plan_group_norm` for why this shape):

        1. DEVICE, O(C*H*W): lane-wise accumulation of per-channel ``sum(x)``
           and ``sum(x^2)`` into ``slots`` live pixel accumulators, using only
           ELTWISE_ADD / ELTWISE_MUL. Because a URAM line already holds 64
           channels of one pixel, adding lines lane-wise yields per-channel
           sums directly — no repack, and no reduction row spanning a whole
           group.
        2. HOST, O(C): finish the slot sums in float64, reduce channels into
           ``num_groups`` group statistics, and fold mean/inv_std/gamma/beta
           into one per-channel ``(A, B)`` via :func:`group_norm_fold_affine`.
        3. DEVICE, O(C*H*W): apply ``y = x * A_c + B_c``, which in this layout
           is two eltwise ops against a repeated 64-lane vector.

        The stage-2 host round trip moves only ``2*C`` scalars, but it IS a
        host round trip per GroupNorm layer. Folding it on-device needs the
        LALU RSQRT leg and is the natural follow-on once layer chaining
        (avoiding per-layer host round-trips) is built.

        Squaring loads each chunk into BOTH URAM banks, since ELTWISE_MUL
        requires its operands in different banks — that costs a second DMA
        read of the activation, not extra compute.
        """
        assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
        C, H, W = x.shape
        assert C % num_groups == 0, f"C={C} not divisible by num_groups={num_groups}"
        for nm, t in (("gamma", gamma), ("beta", beta)):
            if t is not None:
                assert t.numel() == C, f"{nm} must have C={C} entries, got {t.numel()}"
        (ct, slots, slot_lines, n_full, tail,
         flush_every, n_flushes) = plan_group_norm(C, H, W, num_groups)
        pixels = H * W
        line_bytes = UE_VECTOR_SIZE * 2
        chunk_bytes = slot_lines * line_bytes

        act_map = conv2d_pack_activation_map(x.to(torch.bfloat16), 0)
        ACT = self.allocate_params_dram(act_map.numel() * 2)
        self.dma_write(DMA_DEVICE_H2C, ACT, act_map, act_map.numel() * 2)
        # One partial block per flush, for each statistic. ZERO is the source
        # the accumulators are re-primed from after every flush.
        zeros = torch.zeros(slot_lines, UE_VECTOR_SIZE, dtype=torch.bfloat16)
        ZERO = self.allocate_params_dram(chunk_bytes)
        self.dma_write(DMA_DEVICE_H2C, ZERO, zeros, zeros.numel() * 2)
        SUM = self.allocate_params_dram(chunk_bytes * n_flushes)
        SQ = self.allocate_params_dram(chunk_bytes * n_flushes)

        # URAM map (lines). A: chunk | square scratch.  B: chunk copy | sum | sumsq.
        # sram_address_to_uram_address masks the line index with 0xFFF, so an
        # over-budget block would silently WRAP onto live data instead of
        # faulting — assert the budget explicitly.
        A_CHUNK, A_SQUARE = 0, slot_lines
        B_COPY, B_SUM, B_SQ = 0, slot_lines, 2 * slot_lines
        assert 2 * slot_lines <= URAM_ROWS and 3 * slot_lines <= URAM_ROWS, (
            f"run_group_norm: slot_lines={slot_lines} overruns a {URAM_ROWS}-line URAM bank "
            f"(URAM_A needs 2x, URAM_B needs 3x); lower GROUP_NORM_SLOT_LINES")
        a_sram = lambda ln: ln * line_bytes
        b_sram = lambda ln: URAM_B_BASE + ln * line_bytes

        # ---- pass 1: per-channel sum / sumsq ----
        n_chunks = n_full + (1 if tail else 0)
        self.start_capture()

        def _prime():
            """(Re-)zero both accumulators from the shared ZERO block."""
            self.accelerator_memory_to_sram(accelerator_dram_address=ZERO,
                                            sram_address=b_sram(B_SUM), element_size=0,
                                            memcpy_length_bytes=chunk_bytes)
            self.accelerator_memory_to_sram(accelerator_dram_address=ZERO,
                                            sram_address=b_sram(B_SQ), element_size=0,
                                            memcpy_length_bytes=chunk_bytes)

        def _flush(f):
            """Write both accumulators out as partial block f."""
            self.sram_to_accelerator_memory(sram_address=b_sram(B_SUM),
                                            accelerator_dram_address=SUM + f * chunk_bytes,
                                            element_size=0, memcpy_length_bytes=chunk_bytes)
            self.sram_to_accelerator_memory(sram_address=b_sram(B_SQ),
                                            accelerator_dram_address=SQ + f * chunk_bytes,
                                            element_size=0, memcpy_length_bytes=chunk_bytes)

        _prime()
        for i in range(n_chunks):
            take_px = slots if i < n_full else tail
            take_lines = take_px * ct
            take_bytes = take_lines * line_bytes
            src = ACT + i * chunk_bytes
            # Same data into both banks: URAM_A for the sum leg, URAM_B so the
            # square has a legal second operand.
            self.accelerator_memory_to_sram(accelerator_dram_address=src,
                                            sram_address=a_sram(A_CHUNK), element_size=0,
                                            memcpy_length_bytes=take_bytes)
            self.accelerator_memory_to_sram(accelerator_dram_address=src,
                                            sram_address=b_sram(B_COPY), element_size=0,
                                            memcpy_length_bytes=take_bytes)
            # sum += x
            self.eltwise_add_core(a_sram(A_CHUNK), b_sram(B_SUM), b_sram(B_SUM),
                                  take_lines * UE_VECTOR_SIZE)
            # sq += x*x
            self.eltwise_mul_core(a_sram(A_CHUNK), b_sram(B_COPY), a_sram(A_SQUARE),
                                  take_lines * UE_VECTOR_SIZE)
            self.eltwise_add_core(a_sram(A_SQUARE), b_sram(B_SQ), b_sram(B_SQ),
                                  take_lines * UE_VECTOR_SIZE)
            # Flush at the depth cap (and after the final chunk) so no bf16
            # accumulator absorbs more than flush_every additions.
            if (i + 1) % flush_every == 0 or i == n_chunks - 1:
                f = i // flush_every
                _flush(f)
                if i != n_chunks - 1:
                    _prime()
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        stats_inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(stats_inst_bytes)
        self.start_execute_from_dram(prog)
        self.wait_queue(timeout_s)
        stats_cycles = self.read_reg32(UE_LATENCY_COUNT_ADDR)
        self.clear_capture_buffer()

        # ---- host: finish the slot sums, fold group stats into per-channel (A, B) ----
        sum_blocks = self.dma_from_accelerator_memory(
            SUM, (n_flushes * slot_lines * UE_VECTOR_SIZE,)).reshape(-1, ct * UE_VECTOR_SIZE)
        sq_blocks = self.dma_from_accelerator_memory(
            SQ, (n_flushes * slot_lines * UE_VECTOR_SIZE,)).reshape(-1, ct * UE_VECTOR_SIZE)
        sum_c = sum_blocks.to(torch.float64).sum(dim=0)[:C]
        sumsq_c = sq_blocks.to(torch.float64).sum(dim=0)[:C]
        A_vec, B_vec = group_norm_fold_affine(
            sum_c, sumsq_c, (C // num_groups) * H * W, num_groups, gamma, beta, eps)

        # ---- pass 2: y = x*A + B, per-channel vectors repeated per pixel slot ----
        def _repeat(vec):
            line = torch.zeros(ct * UE_VECTOR_SIZE, dtype=torch.bfloat16)
            line[:C] = vec
            return line.reshape(ct, UE_VECTOR_SIZE).repeat(slots, 1).contiguous()

        a_rep, b_rep = _repeat(A_vec), _repeat(B_vec)
        AREP = self.allocate_params_dram(chunk_bytes)
        self.dma_write(DMA_DEVICE_H2C, AREP, a_rep, a_rep.numel() * 2)
        BREP = self.allocate_params_dram(chunk_bytes)
        self.dma_write(DMA_DEVICE_H2C, BREP, b_rep, b_rep.numel() * 2)
        OUT = self.allocate_tensor_dram(pixels * ct * line_bytes)

        B_A, B_B = 0, slot_lines
        self.start_capture()
        self.accelerator_memory_to_sram(accelerator_dram_address=AREP,
                                        sram_address=b_sram(B_A), element_size=0,
                                        memcpy_length_bytes=chunk_bytes)
        self.accelerator_memory_to_sram(accelerator_dram_address=BREP,
                                        sram_address=b_sram(B_B), element_size=0,
                                        memcpy_length_bytes=chunk_bytes)
        for i in range(n_full + (1 if tail else 0)):
            take_px = slots if i < n_full else tail
            take_lines = take_px * ct
            take_bytes = take_lines * line_bytes
            off = i * chunk_bytes
            self.accelerator_memory_to_sram(accelerator_dram_address=ACT + off,
                                            sram_address=a_sram(A_CHUNK), element_size=0,
                                            memcpy_length_bytes=take_bytes)
            self.eltwise_mul_core(a_sram(A_CHUNK), b_sram(B_A), a_sram(A_CHUNK),
                                  take_lines * UE_VECTOR_SIZE)
            self.eltwise_add_core(a_sram(A_CHUNK), b_sram(B_B), a_sram(A_CHUNK),
                                  take_lines * UE_VECTOR_SIZE)
            self.sram_to_accelerator_memory(sram_address=a_sram(A_CHUNK),
                                            accelerator_dram_address=OUT + off,
                                            element_size=0, memcpy_length_bytes=take_bytes)
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        apply_inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(apply_inst_bytes)
        self.start_execute_from_dram(prog)
        self.wait_queue(timeout_s)
        self.last_groupnorm_cycles = stats_cycles + self.read_reg32(UE_LATENCY_COUNT_ADDR)
        self.last_groupnorm_inst_bytes = stats_inst_bytes + apply_inst_bytes
        self.clear_capture_buffer()

        flat = self.dma_from_accelerator_memory(OUT, (pixels * ct * UE_VECTOR_SIZE,))
        return packed_map_to_chw(flat, H, W, C)

    def run_nn_upsample_2x(self, x: torch.Tensor, *,
                           timeout_s: float = 30.0) -> torch.Tensor:
        """Nearest-neighbour 2x spatial upsample, (C, H, W) -> (C, 2H, 2W).

        Matches ``F.interpolate(x, scale_factor=2, mode='nearest')`` — the
        UNet upsample op. Pure data movement: no
        compute unit is involved, no arithmetic touches the payload, so any
        bf16 input (including inf/NaN) is reproduced bit-exactly.

        STRIDE FIELD LIMIT: a vertical chunk is one input row
        (``in_w * ct * UE_ROW_BYTES`` bytes). The descriptor now carries 17 bits, so the
        65536-byte 512-channel 64x64 chunk remains on the strided path.
        Larger chunks or 21-bit jump overflows unroll into one contiguous write
        per chunk; only the instruction count grows.

        Runs as four uniform strided DMA passes over the packed
        channels-in-lanes map (see :func:`plan_nn_upsample_2x`): two vertical
        row-doubling passes into a scratch buffer, then two horizontal
        pixel-doubling passes into the output. Each pass is a sequence of
        [contiguous read -> URAM staging -> strided writeback] rounds sized to
        the URAM budget; all rounds are captured into ONE program and executed
        without host involvement.

        DEPLOYMENT NOTE: for ``[upsample -> 3x3 conv]``
        stages, prefer :meth:`run_nn_upsample_conv3x3`, which folds the
        upsample into the conv as four parity k=2 sub-convs. That skips
        materialising the 2x map entirely — at the 256x256x256 stage this op
        writes 201 MB the fused form never touches — and cuts the conv's MACs
        to 4/9. This standalone primitive is the correctness reference and the
        fallback for upsamples that are not immediately followed by a conv
        (and for weights whose folded codes overflow the type — see
        :func:`nn_upsample_conv3x3_fold`).
        """
        assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
        C, H, W = x.shape
        out_h, out_w, ct, passes = plan_nn_upsample_2x(H, W, C)

        # Every pass stages one round in URAM_A, so a single chunk (one input
        # row for the vertical passes) must fit the bank.
        staging_bytes = ue_dot_z_rows() * UE_ROW_BYTES
        max_chunk = max(p['chunk_bytes'] for p in passes)
        if max_chunk > staging_bytes:
            raise ValueError(
                f"run_nn_upsample_2x: one input row is {max_chunk} bytes "
                f"(in_w={W}, ct={ct}), over the {staging_bytes}-byte URAM "
                f"staging budget. Split the tensor into column strips, or fuse "
                f"the upsample into the following conv."
            )

        act_map = conv2d_pack_activation_map(x.to(torch.bfloat16), 0)
        IN = self.allocate_params_dram(act_map.numel() * 2)
        self.dma_write(DMA_DEVICE_H2C, IN, act_map, act_map.numel() * 2)
        TMP = self.allocate_tensor_dram(2 * H * W * ct * UE_ROW_BYTES)
        OUT = self.allocate_tensor_dram(out_h * out_w * ct * UE_ROW_BYTES)
        src_of = {'in': IN, 'tmp': TMP}

        self.start_capture()
        for p in passes:
            src = src_of[p['src']]
            dst = TMP if p['kind'] == 'v' else OUT
            chunk, jump = p['chunk_bytes'], p['jump_bytes']
            # The descriptor's stride fields are only 16/21 bits wide and are
            # MASKED, not checked, so an oversized chunk silently scatters to
            # the wrong addresses. A vertical chunk is one input row
            # (in_w*ct*128), which reaches 65536 B for a 512-ch 64x64
            # up-stage — exactly one over the 16-bit limit. When it does not
            # fit, unroll the stride into one contiguous write per chunk; the
            # batched read is unaffected, so only the write instruction count
            # grows (one per chunk instead of one per round).
            strided = (chunk <= UE_STRIDE_CHUNK_MAX_BYTES
                       and jump <= UE_STRIDE_JUMP_MAX_BYTES)
            # Round = as many whole chunks as the staging bank holds.
            round_bytes = (staging_bytes // chunk) * chunk
            done_bytes = 0
            chunks_done = 0
            while done_bytes < p['total_bytes']:
                take = min(round_bytes, p['total_bytes'] - done_bytes)
                self.accelerator_memory_to_sram(
                    accelerator_dram_address=src + done_bytes,
                    sram_address=0x00000,
                    element_size=0,
                    memcpy_length_bytes=take)
                base = dst + p['dst_off'] + chunks_done * jump
                if strided:
                    self.sram_to_accelerator_memory(
                        sram_address=0x00000,
                        accelerator_dram_address=base,
                        element_size=0,
                        memcpy_length_bytes=take,
                        stride_bytes_per_chunk=chunk,
                        stride_jump_bytes=jump)
                else:
                    for i in range(take // chunk):
                        self.sram_to_accelerator_memory(
                            sram_address=i * chunk,
                            accelerator_dram_address=base + i * jump,
                            element_size=0,
                            memcpy_length_bytes=chunk)
                done_bytes += take
                chunks_done += take // chunk
        self.stop_capture()
        self.generate_instruction_halt()
        program_dram_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(program_dram_addr)
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(inst_bytes)
        self.start_execute_from_dram(program_dram_addr)
        self.wait_queue(timeout_s)
        self.last_upsample_inst_bytes = inst_bytes
        self.last_upsample_cycles = self.read_latency_cycles()
        self.clear_capture_buffer()

        flat = self.dma_from_accelerator_memory(
            OUT, (out_h * out_w * ct * UE_VECTOR_SIZE,))
        return nn_upsample_2x_unpack_result(flat, out_h, out_w, C)

    def run_nn_upsample_conv3x3(self, x: torch.Tensor, w_codes: torch.Tensor, *,
                                scale_mag: float = 1.0,
                                bias: Optional[torch.Tensor] = None,
                                relu_enable: bool = False,
                                silu_enable: bool = False,
                                gelu_enable: bool = False,
                                data_type: TYPE = TYPE.IF4,
                                wb_uram_addr: int = 0x300,
                                timeout_s: float = 300.0) -> torch.Tensor:
        """Fused ``[nearest 2x upsample -> Conv2d(k=3, s=1, p=1)]``, the VAE
        decoder / UNet resize-conv block, as four k=2 convs on the ORIGINAL map.

        Matches ``F.conv2d(F.interpolate(x, scale_factor=2, mode='nearest'),
        w, k=3, s=1, p=1)`` for (C, H, W) -> (OC, 2H, 2W). See
        :func:`nn_upsample_conv3x3_fold` for the derivation: each output parity
        class (oy%2, ox%2) reads only two distinct source pixels per axis, so
        the k=3 taps fold pairwise into a k=2 conv on a one-side-padded input.

        Why this and not [run_nn_upsample_2x -> run_conv2d_layer]: the 2x map is
        never materialised (saving its whole DMA round trip — 201 MB at the
        256x256x256 stage) and the conv runs 4/9 the MACs (2.25x), because
        convolving the upsampled map recomputes taps that read the same source
        pixel.

        Each parity runs as its own full tiled layer via
        :meth:`run_conv2d_layer`, so the tiling planner, PBI tile loop and
        single-launch caps all apply unchanged and real VAE shapes work.
        Bias/fused-activation are per output pixel and every output pixel
        belongs to exactly ONE parity class, so they pass through to all four
        sub-convs untouched.

        ``w_codes``: (OC, C, 3, 3) integer codes, IF4-INT with uniform
        effective |scale| = ``scale_mag``. Raises if the folded codes overflow
        the type — the fold sums up to four codes, so INT4 needs unfolded codes
        in [-2, 1] worst case (:func:`nn_upsample_conv3x3_fold_fits`).
        """
        import torch.nn.functional as F
        assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
        assert w_codes.dim() == 4 and w_codes.shape[2:] == (3, 3), \
            f"expected (OC, C, 3, 3) weights, got {tuple(w_codes.shape)}"
        C, H, W = x.shape
        OC = w_codes.shape[0]
        assert w_codes.shape[1] == C, f"weight C_in {w_codes.shape[1]} != activation C {C}"

        subs = nn_upsample_conv3x3_fold(w_codes)
        lo, hi = (-128, 127) if data_type == TYPE.IF8 else (-8, 7)
        worst = max(max(abs(int(ws.min())), abs(int(ws.max()))) for _, _, _, ws in subs)
        if not nn_upsample_conv3x3_fold_fits(w_codes, data_type):
            raise ValueError(
                f"fused upsample+conv3x3: folded weight codes reach magnitude {worst}, "
                f"outside the {data_type.name} code range [{lo}, {hi}]. The fold sums up "
                f"to 4 taps, so unfolded codes must stay within a quarter of the range. "
                f"Fall back to run_nn_upsample_2x + run_conv2d_layer for these weights.")

        x_bf16 = x.to(torch.bfloat16)
        out = torch.empty(OC, 2 * H, 2 * W, dtype=torch.bfloat16)
        inst_bytes = cycles = 0
        for (a, b, side_pad, w_sub) in subs:
            sub = self.run_conv2d_layer(
                F.pad(x_bf16, side_pad), w_sub,
                stride_s=1, pad=0, scale_mag=scale_mag, bias=bias,
                relu_enable=relu_enable, silu_enable=silu_enable,
                gelu_enable=gelu_enable, data_type=data_type,
                wb_uram_addr=wb_uram_addr, timeout_s=timeout_s)
            out[:, a::2, b::2] = sub
            inst_bytes += self.last_conv_inst_bytes
            cycles += self.last_conv_cycles
        # Aggregate across the four parity launches so callers report the whole
        # fused op, matching the single-launch last_conv_* contract.
        self.last_conv_inst_bytes = inst_bytes
        self.last_conv_cycles = cycles
        return out

    def run_eltwise_add_layer(self, x: torch.Tensor, y: torch.Tensor, *,
                              timeout_s: float = 120.0) -> torch.Tensor:
        """Full-tensor element-wise add, ``(C, H, W) + (C, H, W)`` on device.

        The ResNetBlock residual (and any whole-tensor bf16 add). ELTWISE_ADD is
        already a 64-lane hardware mode; what was missing was a DRAM-to-DRAM
        layer driver over it — :meth:`eltwise_add_core` is SRAM-level and only
        covers one URAM-resident chunk.

        Runs as [read X into URAM_A -> read Y into URAM_B -> ELTWISE_ADD ->
        writeback] rounds sized to the staging budget, all captured into ONE
        program. ``eltwise_add_core`` requires its two operands in DIFFERENT
        banks, which is why Y is staged into URAM_B rather than reusing A.

        Layout-agnostic: the add is per-element over the packed
        channels-in-lanes map, so it neither knows nor cares about the pixel /
        channel-tile split, and any bf16 payload is added exactly as the
        hardware adder does (this is an SNR-gated op only insofar as bf16
        rounding is).
        """
        assert x.shape == y.shape, f"shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}"
        assert x.dim() == 3, f"expected (C, H, W), got {tuple(x.shape)}"
        C, H, W = x.shape
        line_bytes = UE_VECTOR_SIZE * 2
        ct = (C + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        total_lines = H * W * ct

        # Both operands must be resident simultaneously in opposite banks, so a
        # round is capped by the SMALLER of the two banks' budgets.
        max_lines = min(URAM_NEAR_FULL_SIZE // line_bytes, URAM_ROWS)
        round_lines = max_lines

        xs = conv2d_pack_activation_map(x.to(torch.bfloat16), 0)
        ys = conv2d_pack_activation_map(y.to(torch.bfloat16), 0)
        XB = self.allocate_params_dram(xs.numel() * 2)
        self.dma_write(DMA_DEVICE_H2C, XB, xs, xs.numel() * 2)
        YB = self.allocate_params_dram(ys.numel() * 2)
        self.dma_write(DMA_DEVICE_H2C, YB, ys, ys.numel() * 2)
        OUT = self.allocate_tensor_dram(total_lines * line_bytes)

        self.start_capture()
        done = 0
        while done < total_lines:
            take = min(round_lines, total_lines - done)
            off = done * line_bytes
            nbytes = take * line_bytes
            self.accelerator_memory_to_sram(
                accelerator_dram_address=XB + off, sram_address=0x00000,
                element_size=0, memcpy_length_bytes=nbytes)
            self.accelerator_memory_to_sram(
                accelerator_dram_address=YB + off, sram_address=URAM_B_BASE,
                element_size=0, memcpy_length_bytes=nbytes)
            self.eltwise_add_core(0x00000, URAM_B_BASE, 0x00000, take * UE_VECTOR_SIZE)
            self.sram_to_accelerator_memory(
                sram_address=0x00000, accelerator_dram_address=OUT + off,
                element_size=0, memcpy_length_bytes=nbytes)
            done += take
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(inst_bytes)
        self.start_execute_from_dram(prog)
        self.wait_queue(timeout_s)
        self.last_eltwise_inst_bytes = inst_bytes
        self.last_eltwise_cycles = self.read_latency_cycles()
        self.clear_capture_buffer()

        flat = self.dma_from_accelerator_memory(OUT, (total_lines * UE_VECTOR_SIZE,))
        return packed_map_to_chw(flat, H, W, C)

    @staticmethod
    def _pack_relu_pairs(x: torch.Tensor):
        """Pack ``x`` and an interleaved zero line for 1x2 per-lane pooling."""
        assert x.dim() == 3, f"expected (C, H, W), got {tuple(x.shape)}"
        C, H, W = x.shape
        assert C > 0 and H > 0 and W > 0, f"empty activation shape {tuple(x.shape)}"
        line_bytes = UE_VECTOR_SIZE * 2
        ct = (C + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        total_lines = H * W * ct

        # Every output consumes the pair [x_line, zero_line]. The geometry's
        # pix_row_step is stride(2) * padded_width(2*round_lines), so that
        # otherwise-unused (out_h=1) 12-bit field is the tightest limit.
        round_lines = min(total_lines, 0xFFF // 4,
                          (URAM_NEAR_FULL_SIZE // line_bytes) // 2)
        n_rounds = (total_lines + round_lines - 1) // round_lines
        padded_lines = n_rounds * round_lines

        packed = conv2d_pack_activation_map(x.to(torch.bfloat16), 0)
        paired = torch.zeros(padded_lines, 2, UE_VECTOR_SIZE, dtype=torch.bfloat16)
        paired[:total_lines, 0, :] = packed
        return paired.reshape(-1, UE_VECTOR_SIZE), (
            C, H, W, total_lines, round_lines, n_rounds)

    def run_relu_layer(self, x: torch.Tensor, *,
                       timeout_s: float = 120.0) -> torch.Tensor:
        """Full-tensor per-lane ``max(x, 0)`` using the MAXPOOL compare tree.

        MAXPOOL is already a 64-lane BF16 compare-select unit.  Presenting the
        packed map as adjacent ``[x_line, zero_line]`` pairs and selecting a
        1x2, stride-2 window exposes that unit as the missing wide ReLU
        primitive.  Fixed-size padded rounds keep one geometry for the whole
        captured loop; padding is discarded on readback.

        The pooling unit intentionally filters NaNs, so this primitive expects
        finite inputs.
        """
        paired, shape = self._pack_relu_pairs(x)
        C, H, W, total_lines, round_lines, n_rounds = shape
        line_bytes = UE_VECTOR_SIZE * 2
        pair_bytes = 2 * round_lines * line_bytes
        out_bytes = round_lines * line_bytes

        params_mark = self._next_params_dram_addr
        tensor_mark = self._tensor_dram_addr
        PAIRS = self.allocate_params_dram(paired.numel() * 2)
        self.dma_write(DMA_DEVICE_H2C, PAIRS, paired, paired.numel() * 2)
        OUT = self.allocate_tensor_dram(n_rounds * out_bytes)

        self.start_capture()
        pair_reg = self.alloc_isa_reg()
        out_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(pair_reg, PAIRS >> 3)
        self.generate_instruction_add_set(out_reg, OUT >> 3)
        program_dram_start_addr = self.get_program_dram_addr()
        self.generate_instruction_jump_abs(
            ue_35bit_addr_shifter(
                program_dram_start_addr
                + (self.capture_count + 1) * INSTRUCTION_SIZE_BYTES))
        self.loop_start(loop_cnt=n_rounds)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0, sram_address=0x00000,
            element_size=0, memcpy_length_bytes=pair_bytes,
            general_reg_src=pair_reg)
        self.start_queue_for_maxpool2d_operation(
            act_sram_start_addr=0x00000,
            output_sram_wb_addr=URAM_B_BASE,
            kernel_w=2, kernel_h=1,
            out_w=round_lines, out_h=1,
            w_pad=2 * round_lines, stride_s=2)
        self.sram_to_accelerator_memory(
            sram_address=URAM_B_BASE, accelerator_dram_address=0,
            element_size=0, memcpy_length_bytes=out_bytes,
            general_reg_src=out_reg)
        self.generate_instruction_add_imm(
            src_reg_idx=pair_reg, immediate_value=pair_bytes >> 3)
        self.generate_instruction_add_imm(
            src_reg_idx=out_reg, immediate_value=out_bytes >> 3)
        loop_body_size = self.loop_end()
        assert loop_body_size <= 256
        self.release_isa_reg()  # out_reg
        self.release_isa_reg()  # pair_reg
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(inst_bytes)
        self.start_execute_from_dram(prog)
        self.wait_queue(timeout_s)
        self.last_relu_inst_bytes = inst_bytes
        self.last_relu_cycles = self.read_latency_cycles()
        self.clear_capture_buffer()

        flat = self.dma_from_accelerator_memory(
            OUT, (n_rounds * round_lines * UE_VECTOR_SIZE,))
        result = packed_map_to_chw(
            flat[:total_lines * UE_VECTOR_SIZE], H, W, C)
        # All device buffers are staging for a host-returning layer; make the
        # arena reusable by the next decoder node.
        self._next_params_dram_addr = params_mark
        self._tensor_dram_addr = tensor_mark
        return result

    def run_silu_layer(self, x: torch.Tensor, *,
                       coeffs=None,
                       timeout_s: float = 300.0) -> torch.Tensor:
        """Full-tensor SiLU composed from existing 64-lane device operations.

        For finite ``x``::

            xp = max(x, 0);  xn = x - xp
            w = exp(xn - xp) = exp(-abs(x))
            p = P(w) ~= 1/(1+w);  q = w*p
            silu(x) = xp*p + xn*q

        ``P`` is the degree-4 polynomial in :data:`SILU_RECIP_POLY`.  The
        sign split keeps EXP's input non-positive and makes both tails stable.
        Every intermediate is rounded through BF16, matching
        :func:`silu_mul_add_ref`.

        The entire layer is one captured hardware loop.  Only input/output are
        full-tensor allocations; ``xp``, ``xn``, and ``w/q`` reuse three
        fixed one-round DRAM buffers.
        """
        if coeffs is None:
            coeffs = SILU_RECIP_POLY
        if len(coeffs) < 2:
            raise ValueError("run_silu_layer: coeffs must contain at least c0 and c1")
        paired, shape = self._pack_relu_pairs(x)
        C, H, W, total_lines, round_lines, n_rounds = shape
        line_bytes = UE_VECTOR_SIZE * 2
        chunk_bytes = round_lines * line_bytes
        pair_bytes = 2 * chunk_bytes
        elements = round_lines * UE_VECTOR_SIZE

        params_mark = self._next_params_dram_addr
        tensor_mark = self._tensor_dram_addr
        PAIRS = self.allocate_params_dram(paired.numel() * 2)
        self.dma_write(DMA_DEVICE_H2C, PAIRS, paired, paired.numel() * 2)

        # Round-local scratch: XP is later reused for the positive term.
        XP = self.allocate_tensor_dram(chunk_bytes)
        XN = self.allocate_tensor_dram(chunk_bytes)
        WQ = self.allocate_tensor_dram(chunk_bytes)
        OUT = self.allocate_tensor_dram(n_rounds * chunk_bytes)

        self.start_capture()
        pair_reg = self.alloc_isa_reg()
        out_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(pair_reg, PAIRS >> 3)
        self.generate_instruction_add_set(out_reg, OUT >> 3)
        program_dram_start_addr = self.get_program_dram_addr()
        self.generate_instruction_jump_abs(
            ue_35bit_addr_shifter(
                program_dram_start_addr
                + (self.capture_count + 1) * INSTRUCTION_SIZE_BYTES))
        self.loop_start(loop_cnt=n_rounds)

        # xp = max(x, 0), with [x, 0] pairs staged in URAM_A.
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0, sram_address=0x00000,
            element_size=0, memcpy_length_bytes=pair_bytes,
            general_reg_src=pair_reg)
        self.start_queue_for_maxpool2d_operation(
            act_sram_start_addr=0x00000,
            output_sram_wb_addr=URAM_B_BASE,
            kernel_w=2, kernel_h=1,
            out_w=round_lines, out_h=1,
            w_pad=2 * round_lines, stride_s=2)
        self.sram_to_accelerator_memory(
            sram_address=URAM_B_BASE, accelerator_dram_address=XP,
            element_size=0, memcpy_length_bytes=chunk_bytes)

        # Read only the x lines back out of the same [x,0] map, then
        # xn = x - xp. The stride fields are tiny (128/256 bytes), avoiding
        # the 16-bit large-row limit that affected vertical upsampling.
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0, sram_address=0x00000,
            element_size=0, memcpy_length_bytes=chunk_bytes,
            stride_bytes_per_chunk=line_bytes,
            stride_jump_bytes=2 * line_bytes,
            general_reg_src=pair_reg)
        self.eltwise_sub_core(0x00000, URAM_B_BASE, 0x00000, elements)
        self.sram_to_accelerator_memory(
            sram_address=0x00000, accelerator_dram_address=XN,
            element_size=0, memcpy_length_bytes=chunk_bytes)

        # w = exp(xn - xp), always in (0, 1] for finite inputs.
        self.eltwise_sub_core(0x00000, URAM_B_BASE, 0x00000, elements)
        self.exp_core(0x00000, 0x00000, elements)
        self.sram_to_accelerator_memory(
            sram_address=0x00000, accelerator_dram_address=WQ,
            element_size=0, memcpy_length_bytes=chunk_bytes)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=WQ, sram_address=URAM_B_BASE,
            element_size=0, memcpy_length_bytes=chunk_bytes)

        # Horner without a constant-fill pass:
        # p = (((c4*w + c3)*w + c2)*w + c1)*w + c0.
        self.broadcast_mul(float(coeffs[-1]), 0x00000, 0x00000, elements)
        self.broadcast_add(float(coeffs[-2]), 0x00000, 0x00000, elements)
        for coeff in reversed(coeffs[:-2]):
            self.eltwise_mul_core(0x00000, URAM_B_BASE, 0x00000, elements)
            self.broadcast_add(float(coeff), 0x00000, 0x00000, elements)

        # q = w*p. Keep p in A, write q to B, then preserve q over the
        # positive-branch multiply.
        self.eltwise_mul_core(0x00000, URAM_B_BASE, URAM_B_BASE, elements)
        self.sram_to_accelerator_memory(
            sram_address=URAM_B_BASE, accelerator_dram_address=WQ,
            element_size=0, memcpy_length_bytes=chunk_bytes)

        # pos = xp*p; XP is dead after this load, so reuse its scratch buffer.
        self.accelerator_memory_to_sram(
            accelerator_dram_address=XP, sram_address=URAM_B_BASE,
            element_size=0, memcpy_length_bytes=chunk_bytes)
        self.eltwise_mul_core(0x00000, URAM_B_BASE, 0x00000, elements)
        self.sram_to_accelerator_memory(
            sram_address=0x00000, accelerator_dram_address=XP,
            element_size=0, memcpy_length_bytes=chunk_bytes)

        # y = xn*q + pos.
        self.accelerator_memory_to_sram(
            accelerator_dram_address=XN, sram_address=0x00000,
            element_size=0, memcpy_length_bytes=chunk_bytes)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=WQ, sram_address=URAM_B_BASE,
            element_size=0, memcpy_length_bytes=chunk_bytes)
        self.eltwise_mul_core(0x00000, URAM_B_BASE, 0x00000, elements)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=XP, sram_address=URAM_B_BASE,
            element_size=0, memcpy_length_bytes=chunk_bytes)
        self.eltwise_add_core(0x00000, URAM_B_BASE, 0x00000, elements)
        self.sram_to_accelerator_memory(
            sram_address=0x00000, accelerator_dram_address=0,
            element_size=0, memcpy_length_bytes=chunk_bytes,
            general_reg_src=out_reg)

        self.generate_instruction_add_imm(
            src_reg_idx=pair_reg, immediate_value=pair_bytes >> 3)
        self.generate_instruction_add_imm(
            src_reg_idx=out_reg, immediate_value=chunk_bytes >> 3)
        loop_body_size = self.loop_end()
        assert loop_body_size <= 256
        self.release_isa_reg()  # out_reg
        self.release_isa_reg()  # pair_reg
        self.stop_capture()
        self.generate_instruction_halt()
        prog = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog)
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(inst_bytes)
        self.start_execute_from_dram(prog)
        self.wait_queue(timeout_s)
        self.last_silu_inst_bytes = inst_bytes
        self.last_silu_cycles = self.read_latency_cycles()
        self.last_silu_passes = 2 * (len(coeffs) - 1) + 9
        self.clear_capture_buffer()

        flat = self.dma_from_accelerator_memory(
            OUT, (n_rounds * round_lines * UE_VECTOR_SIZE,))
        result = packed_map_to_chw(
            flat[:total_lines * UE_VECTOR_SIZE], H, W, C)
        self._next_params_dram_addr = params_mark
        self._tensor_dram_addr = tensor_mark
        return result

    def run_vae_attention_block(self, x: torch.Tensor, *,
                                w_q: torch.Tensor, w_k: torch.Tensor,
                                w_v: torch.Tensor, w_proj: torch.Tensor,
                                gamma: Optional[torch.Tensor] = None,
                                beta: Optional[torch.Tensor] = None,
                                num_groups: int = 32,
                                scale_mag: float = 1.0,
                                eps: float = 1e-6,
                                timeout_s: float = 300.0) -> torch.Tensor:
        """SD/SDXL VAE mid-block spatial self-attention (``AttnBlock``):

            h = GroupNorm(x); q,k,v = 1x1 convs of h
            h = softmax(q @ k.T / sqrt(C)) @ v      (single head, head_dim = C)
            out = x + proj_1x1(h)

        The pixels are the sequence: a (C, H, W) map becomes ``H*W`` tokens of
        ``C`` features, so ``seq_len = H*W`` and ``head_dim = C``.

        LAYOUT — why no repack is needed. The conv writeback is pixel-major
        with channels in lanes, so for ``C % 64 == 0`` a packed (C, H, W) map
        is byte-identical to a row-major ``(H*W, C)`` matrix — exactly the
        ``[batch, head_dim]`` layout :meth:`unified_attention_core` wants. The
        1x1 conv outputs are therefore attention-ready in place, and the
        attention output is conv-ready in place. The host reshapes below are an
        artifact of the per-stage readback in the layer drivers, NOT of the
        data layout; a device-resident chain would pass the DRAM buffers
        straight through. This is the whole reason the VAE attention block
        needs no transpose kernel.

        Weights are (OC, C, 1, 1) integer codes (IF4-INT, uniform |scale| =
        ``scale_mag``); ``gamma``/``beta`` are the GroupNorm affine. Requires
        ``C % 64 == 0`` and ``H*W % 64 == 0`` (the attention core's
        ``aligned_seq_len`` granularity).
        """
        assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
        C, H, W = x.shape
        seq = H * W
        assert C % UE_VECTOR_SIZE == 0, (
            f"VAE attention needs C % {UE_VECTOR_SIZE} == 0 (got C={C}) so the packed map "
            f"is byte-identical to a (H*W, C) matrix")
        assert seq % UE_VECTOR_SIZE == 0, (
            f"VAE attention needs H*W % {UE_VECTOR_SIZE} == 0 (got H*W={seq}); the attention "
            f"core requires aligned_seq_len on a {UE_VECTOR_SIZE} boundary")
        # Every projection is C -> C: q/k must share head_dim, and proj's output
        # is added to the residual. Checking OC here turns what would otherwise
        # surface as an opaque reshape error into a named precondition.
        for nm, wt in (("w_q", w_q), ("w_k", w_k), ("w_v", w_v), ("w_proj", w_proj)):
            assert tuple(wt.shape) == (C, C, 1, 1), \
                f"{nm}: expected ({C}, {C}, 1, 1) 1x1 conv codes — the AttnBlock's " \
                f"projections are all C->C — got {tuple(wt.shape)}"

        # The score matrix is O(seq^2) and the core wants a materialised
        # [batch, aligned_seq_len] bias alongside it, so the footprint grows
        # quadratically in the PIXEL COUNT. At the SD 512x512 mid-block
        # (seq=4096) that is ~75 MB; at SDXL 1024x1024 (seq=16384) it is
        # ~1.1 GB, over half the board's DRAM. Fail with the number rather than
        # attempting the allocation — the fix is a tiled/streaming-softmax
        # attention, not a bigger buffer.
        bias_bytes = seq * seq * 2
        scratch_bytes = (C * seq + seq * seq + seq * C) * 2
        total_mb = (bias_bytes + scratch_bytes) / 1e6
        if total_mb > VAE_ATTENTION_MAX_FOOTPRINT_MB:
            raise ValueError(
                f"run_vae_attention_block: seq={seq} (H*W) needs {total_mb:.0f} MB of "
                f"bias+scratch (score matrix is O(seq^2)), over the "
                f"{VAE_ATTENTION_MAX_FOOTPRINT_MB} MB budget. This shape needs a tiled / "
                f"streaming-softmax attention; the dense path here does not scale past "
                f"roughly seq=4096.")

        # 1) GroupNorm, then the three 1x1 projections.
        h = self.run_group_norm(x, num_groups=num_groups, gamma=gamma, beta=beta,
                                eps=eps, timeout_s=timeout_s)
        qkv = [self.run_conv2d_layer(h, wt, stride_s=1, pad=0, scale_mag=scale_mag,
                                     timeout_s=timeout_s)
               for wt in (w_q, w_k, w_v)]
        # (C, H, W) -> (H*W, C): the device buffer is already in this order (see
        # the layout note); this only undoes conv2d_unpack_result's test permute.
        q, k, v = [t.reshape(C, seq).t().contiguous() for t in qkv]

        # 2) Attention over the pixel sequence. batch == aligned_seq_len == H*W.
        bpe = 2
        Q = self.allocate_tensor_dram(seq * C * bpe)
        K = self.allocate_tensor_dram(seq * C * bpe)
        V = self.allocate_tensor_dram(seq * C * bpe)
        BIAS = self.allocate_tensor_dram(seq * seq * bpe)
        OUT = self.allocate_tensor_dram(seq * C * bpe)
        SCRATCH = self.allocate_tensor_dram((C * seq + seq * seq + seq * C) * bpe)
        IDENT = self.allocate_tensor_dram(UE_VECTOR_SIZE * UE_VECTOR_SIZE * bpe)

        self.start_capture()
        self.unified_attention_core(
            batch=seq, aligned_seq_len=seq, head_dim=C,
            Q_DRAM_ADDR=Q, K_DRAM_ADDR=K, V_DRAM_ADDR=V,
            BIAS_DRAM_ADDR=BIAS, OUTPUT_DRAM_ADDR=OUT,
            SCRATCH_DRAM_ADDR=SCRATCH, IDENTITY_DRAM_ADDR=IDENT)
        self.stop_capture()
        self.generate_instruction_halt()
        program_dram_addr = self.get_program_dram_addr()
        inst_bytes = self.get_capture_instruction_size_bytes()
        self.write_captured_instructions_to_dram(program_dram_addr)
        self.allocate_program_dram(inst_bytes)

        self.dma_to_accelerator_memory(Q, q)
        self.dma_to_accelerator_memory(K, k)
        self.dma_to_accelerator_memory(V, v)
        # AttnBlock has no mask or positional bias — every pixel attends to
        # every pixel — so the core's additive bias term is zeroed.
        self.dma_to_accelerator_memory(BIAS, torch.zeros(seq, seq, dtype=torch.bfloat16))
        self.dma_to_accelerator_memory(IDENT, torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16))

        self.start_execute_from_dram(program_dram_addr)
        self.wait_queue(timeout_s)
        self.last_attention_inst_bytes = inst_bytes
        self.last_attention_cycles = self.read_reg32(UE_LATENCY_COUNT_ADDR)
        self.clear_capture_buffer()

        attn = self.dma_from_accelerator_memory(OUT, (seq, C))

        # 3) Output projection + residual. The residual is the block INPUT, not
        # the normalised h — GroupNorm is inside the branch.
        h2 = self.run_conv2d_layer(attn.t().reshape(C, H, W).contiguous(), w_proj,
                                   stride_s=1, pad=0, scale_mag=scale_mag,
                                   timeout_s=timeout_s)
        return (x.to(torch.float32) + h2.to(torch.float32)).to(torch.bfloat16)

    def run_vae_decoder(self, z: torch.Tensor, weights: dict, *,
                        num_groups: int = 32, scale_mag: float = 1.0,
                        eps: float = 1e-6, fuse_upsample: bool = True,
                        progress: bool = False,
                        timeout_s: float = 600.0,
                        **plan_kwargs) -> torch.Tensor:
        """Run the whole SD/SDXL VAE decoder, latent (4, H, W) -> image (3, 8H, 8W).

        Executes the op list from :func:`vae_decoder_plan` — the SAME plan the
        structural test checks — so the executor cannot drift from the graph
        that was validated. Each op dispatches to its mapped primitive.

        ``weights`` maps op name -> parameters:
          ``run_conv2d_layer`` / ``run_nn_upsample_conv3x3`` ops -> ``codes``
          tensor, or ``(codes, bias)``; ``run_group_norm`` ops ->
          ``(gamma, beta)``; the attention op -> a dict with exactly
          ``w_q``, ``w_k``, ``w_v``, ``w_proj`` AND ``gamma``/``beta`` (the
          AttnBlock has its own GroupNorm — these are required rather than
          defaulted, because a dropped affine yields a plausible but wrong
          image that no shape check would catch; pass None to disable it).
          A missing entry raises, so a partial weight dump fails loudly at the
          op that needs it rather than producing an image.

        SiLU after every GroupNorm runs through :meth:`run_silu_layer`: the
        MAXPOOL compare tree supplies per-lane ``max(x, 0)``, and EXP plus the
        existing wide mul/add/sub modes evaluate a stable degree-4
        construction. No decoder activation is evaluated on the host.
        """
        assert z.dim() == 3, f"expected (C, H, W) latent, got {tuple(z.shape)}"
        clash = {'latent_h', 'latent_w', 'latent_ch'} & set(plan_kwargs)
        if clash:
            raise TypeError(
                f"run_vae_decoder: {sorted(clash)} come from the latent's own shape "
                f"{tuple(z.shape)}; pass them by shaping z, not as keywords.")
        ops, summary = vae_decoder_plan(
            latent_h=z.shape[1], latent_w=z.shape[2], latent_ch=z.shape[0],
            num_groups=num_groups, fuse_upsample=fuse_upsample, **plan_kwargs)

        def need(op_name):
            if op_name not in weights:
                raise KeyError(
                    f"run_vae_decoder: no weights for op '{op_name}' "
                    f"(needs the '{[o for o in ops if o['op'] == op_name][0]['primitive']}' "
                    f"parameters)")
            return weights[op_name]

        def conv_args(op_name):
            e = need(op_name)
            return (e, None) if isinstance(e, torch.Tensor) else (e[0], e[1])

        cur = z.to(torch.bfloat16)
        # Residual sources, pushed at each ResnetBlock's first op and popped at
        # its residual add. The shortcut conv (when channels change) consumes
        # the same saved input, so it is read, not popped.
        residual = {}
        for idx, o in enumerate(ops):
            name, prim = o['op'], o['primitive']
            if progress:
                print(f"  [{idx+1}/{len(ops)}] {name:<36} {prim or '(host)'} "
                      f"{o['in_shape']} -> {o['out_shape']}")
            block = name.rsplit('.', 1)[0]
            if name.endswith('.norm1'):
                residual[block] = cur

            if prim == 'run_group_norm':
                g, b = need(name)
                cur = self.run_group_norm(cur, num_groups=num_groups, gamma=g,
                                          beta=b, eps=eps, timeout_s=timeout_s)
            elif prim == 'run_conv2d_layer':
                if name.endswith('.conv_shortcut'):
                    src = residual[block]
                else:
                    src = cur
                codes, bias = conv_args(name)
                k = codes.shape[-1]
                out = self.run_conv2d_layer(src, codes, stride_s=1,
                                            pad=1 if k == 3 else 0,
                                            scale_mag=scale_mag, bias=bias,
                                            timeout_s=timeout_s)
                # The shortcut replaces the saved residual; it does not advance
                # the main branch (which already holds conv2's output).
                if name.endswith('.conv_shortcut'):
                    residual[block] = out
                else:
                    cur = out
            elif prim == 'run_nn_upsample_conv3x3':
                codes, bias = conv_args(name)
                cur = self.run_nn_upsample_conv3x3(cur, codes, scale_mag=scale_mag,
                                                   bias=bias, timeout_s=timeout_s)
            elif prim == 'run_nn_upsample_2x':
                cur = self.run_nn_upsample_2x(cur, timeout_s=timeout_s)
            elif prim == 'run_vae_attention_block':
                w = need(name)
                # The AttnBlock carries its OWN GroupNorm, so gamma/beta must be
                # supplied explicitly (None to disable). Defaulting them would
                # drop the affine silently and produce a plausible-looking but
                # wrong image, which no shape or dtype check would catch.
                required = {'w_q', 'w_k', 'w_v', 'w_proj', 'gamma', 'beta'}
                missing = required - set(w)
                if missing:
                    raise KeyError(
                        f"run_vae_decoder: attention op '{name}' is missing {sorted(missing)}. "
                        f"The AttnBlock has its own GroupNorm; pass 'gamma'/'beta' explicitly "
                        f"(None to run it without an affine) so the affine is never dropped "
                        f"silently.")
                unexpected = set(w) - required
                if unexpected:
                    raise KeyError(
                        f"run_vae_decoder: attention op '{name}' has unexpected keys "
                        f"{sorted(unexpected)}; expected exactly {sorted(required)}")
                cur = self.run_vae_attention_block(
                    cur, num_groups=num_groups, scale_mag=scale_mag, eps=eps,
                    timeout_s=timeout_s, **w)
            elif prim == 'run_eltwise_add_layer':
                cur = self.run_eltwise_add_layer(cur, residual.pop(block),
                                                 timeout_s=timeout_s)
            elif prim == 'run_silu_layer':
                cur = self.run_silu_layer(cur, timeout_s=timeout_s)
            else:
                raise AssertionError(f"run_vae_decoder: unhandled primitive {prim!r} for {name}")

            assert tuple(cur.shape) == tuple(o['out_shape']) or name.endswith('.conv_shortcut'), \
                f"run_vae_decoder: {name} produced {tuple(cur.shape)}, plan says {o['out_shape']}"

        assert tuple(cur.shape) == tuple(summary['out_shape']), \
            f"decoder produced {tuple(cur.shape)}, plan says {summary['out_shape']}"
        return cur

    def maxpool2d_core(self, ACT_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int, *,
                       in_h: int, in_w: int,
                       kernel_h: int, kernel_w: int, stride_s: int, pad: int,
                       act_uram_addr: int = 0x000, wb_uram_addr: int = 0x300,
                       formats: Optional[TensorFormats] = None) -> int:
        """DRAM-to-DRAM 2D max-pool over one 64-channel tile (single launch).

        ACT_DRAM_ADDR holds the padded channels-in-lanes map packed by
        :func:`conv2d_pack_activation_map` in ``formats.a`` with ``pad_value=-inf``,
        so padding never wins the max (same contract as
        torch.nn.functional.max_pool2d). Output: one 64-lane line in
        ``formats.output`` per pooled pixel, pixel-major (:func:`maxpool2d_unpack_result`).
        Returns the compare-op count of the launch.
        """
        formats = self._resolve_tensor_formats(formats)
        h_pad = in_h + 2 * pad
        w_pad = in_w + 2 * pad
        assert h_pad >= kernel_h and w_pad >= kernel_w, "window larger than padded map"
        out_h = (h_pad - kernel_h) // stride_s + 1
        out_w = (w_pad - kernel_w) // stride_s + 1
        map_lines = h_pad * w_pad

        assert act_uram_addr + map_lines <= wb_uram_addr, (
            f"padded map ({map_lines} lines @ {act_uram_addr:#x}) overlaps writeback base {wb_uram_addr:#x}"
        )
        assert wb_uram_addr + out_h * out_w <= URAM_ROWS, f"writeback runs past the {URAM_ROWS}-line URAM bank"

        self.accelerator_memory_to_sram(
            accelerator_dram_address=ACT_DRAM_ADDR,
            sram_address=act_uram_addr * UE_ROW_BYTES,
            element_size=map_lines * UE_VECTOR_SIZE)

        self.start_queue_for_maxpool2d_operation(
            act_sram_start_addr=act_uram_addr * UE_ROW_BYTES,
            output_sram_wb_addr=wb_uram_addr * UE_ROW_BYTES,
            kernel_w=kernel_w, kernel_h=kernel_h,
            out_w=out_w, out_h=out_h, w_pad=w_pad, stride_s=stride_s, formats=formats)

        self.sram_to_accelerator_memory(
            sram_address=wb_uram_addr * UE_ROW_BYTES,
            accelerator_dram_address=OUTPUT_DRAM_ADDR,
            element_size=out_h * out_w * UE_VECTOR_SIZE)

        return out_h * out_w * kernel_h * kernel_w * UE_VECTOR_SIZE

    def _emit_pbi_scatter_per_token(self, *, read_base, read_stride_bytes,
                                    write_specs, sram_byte_addr, element_count,
                                    gpr_seq_len, template_seq_len: int = 0):
        """Emit one PBI runtime loop that staged-copies one ``element_count``-row
        per outer iteration from ``read_base`` to each (base, stride) in
        ``write_specs``. The outer trip count is taken from GPR ``gpr_seq_len`` so
        the body executes exactly ``actual_seq_len`` times at runtime — making
        the captured bin truly seq_len-agnostic up to ``MAX_CONTEXT_SIZE``.

        The read side computes addresses with ``reg_mul_imm`` + ``add_imm`` and
        applies them to a PBI pointer with a ``PBI_MODE_REG`` DRAM-field override.
        The write side uses ``pbi_init`` pointers + per-call DRAM-delta DMAs.

        Per-iteration t-counter is a locally-allocated GPR that increments by 1
        at end-of-body via ``add_inc``. Released after the loop.
        """
        bpe = self.bytes_per_element
        bytes_per_call = element_count * bpe
        _, sram_words = self.sram_address_to_uram_address(sram_byte_addr)

        # Allocate the read pointer and write pointers (one per destination stream).
        ptr_r = self.alloc_inst_ptr()
        self.generate_instruction_pbi_init(
            dram_shared_addr=read_base,
            dma_length=bytes_per_call,
            uram_dst_addr=sram_words,
            inst_pointer_idx=ptr_r,
        )
        ptr_ws = [self.alloc_inst_ptr() for _ in write_specs]
        for ptr_w, (dst_base, _stride) in zip(ptr_ws, write_specs):
            self.generate_instruction_pbi_init(
                dram_shared_addr=dst_base,
                dma_length=bytes_per_call,
                uram_a_start_addr=sram_words,
                uram_b_start_addr=sram_words,
                inst_pointer_idx=ptr_w,
            )

        # Per-token counter t (0, 1, 2, ...) — used to compute read DRAM addr.
        t_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(t_reg, 0)

        self.loop_start(loop_cnt=template_seq_len, gpr_loop_cnt=gpr_seq_len)
        # Read DRAM addr = read_base + t * read_stride_bytes
        self.generate_instruction_reg_mul_imm(
            self.TMP_REG, t_reg, ue_35bit_addr_shifter(read_stride_bytes))
        self.generate_instruction_add_imm(
            self.TMP_REG, ue_35bit_addr_shifter(read_base), self.TMP_REG)
        # Replace the read pointer's DRAM field with the runtime-computed address.
        self._pbi_override_dram_base_from_gpr(ptr_r, self.TMP_REG)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0,
            sram_address=0,
            element_size=element_count,
            inst_pointer_idx=ptr_r,
            memcpy_length_bytes=0,
        )
        # SRAM→DRAM via PBI pointers (each advances its DRAM addr by its stride).
        for ptr_w, (_base, dst_stride) in zip(ptr_ws, write_specs):
            self.sram_to_accelerator_memory(
                sram_address=0,
                accelerator_dram_address=dst_stride,
                element_size=element_count,
                inst_pointer_idx=ptr_w,
                memcpy_length_bytes=0,
            )
        # t += 1
        self.generate_instruction_add_inc(t_reg)
        self.loop_end()

        self.release_isa_reg()  # t_reg
        for ptr in reversed(ptr_ws):
            self.release_inst_ptr(ptr)
        self.release_inst_ptr(ptr_r)
            
    def start_capture(self):
        """Start capturing instructions instead of executing them"""
        self._inst_id = 0
        self.capture_count = 0
        self.capture_buffer = []
        self._capture_loop_stack = []
        self._capture_conv_geometry = None
        self.is_capture_on = True
        print(f"Capture started. Buffer initialized, count={self.capture_count}")

    def stop_capture(self):
        """Stop capturing instructions"""
        self.is_capture_on = False
        print(f"Capture stopped. Total instructions captured: {self.capture_count}, size: {self.capture_count * 32} bytes")

    def clear_dram(self, chunk_size_bytes: int = 64 * 1024 * 1024) -> None:
        if AVAILABLE_DRAM_SIZE_GB is None:
            raise RuntimeError("HW_INFO register has not been read successfully")
        # DMA instructions currently carry a 32-bit address. Clear the portion
        # of register-reported DRAM that is reachable from DRAM_START_ADDR.
        addressable_bytes = 0x1_0000_0000 - DRAM_START_ADDR
        dram_total_bytes = min(AVAILABLE_DRAM_SIZE_GB * 1024**3, addressable_bytes)
        dram_end_addr = DRAM_START_ADDR + dram_total_bytes - 1
        fill = b'\xff' * chunk_size_bytes
        offset = 0
        bar_width = 40
        print(f"Clearing addressable DRAM [{hex(DRAM_START_ADDR)}..{hex(dram_end_addr)}] "
              f"({dram_total_bytes / 1024**3:.2f} GiB; "
              f"HW_INFO reports {AVAILABLE_DRAM_SIZE_GB} GiB total)")
        while offset < dram_total_bytes:
            write_size = min(chunk_size_bytes, dram_total_bytes - offset)
            self.dma_write(self.h2c_device, DRAM_START_ADDR + offset, fill[:write_size], write_size)
            offset += write_size
            pct = offset / dram_total_bytes
            filled = int(bar_width * pct)
            bar = '█' * filled + '░' * (bar_width - filled)
            print(f"\r  [{bar}] {pct*100:5.1f}%  {offset/1024**2:.0f}/{dram_total_bytes/1024**2:.0f} MB", end='', flush=True)
        print()

    def clear_capture_buffer(self):
        """Clear the capture buffer"""
        self.capture_buffer = []
        self.capture_count = 0
        self._capture_loop_stack = []
        self._capture_conv_geometry = None

    def get_captured_instructions(self) -> list[Instructions]:
        """Get list of captured instructions"""
        if not self.capture_buffer:
            print("Warning: capture_buffer is empty! Call start_capture() first.")
            return []
        return self.capture_buffer

    def get_capture_count(self) -> int:
        """Get number of captured instructions"""
        return self.capture_count

    def get_capture_instruction_size_bytes(self) -> int:
        """Get the size of the captured instructions in bytes"""
        return self.capture_count * 32 # 32 bytes per instruction

    def parse_instruction(self, inst: Instructions, inst_index: int, inst_addr: int) -> None:
        """
        Parse and print an instruction for human-readable display

        Args:
            inst: Instructions object
            inst_index: Instruction index in capture buffer
            inst_addr: Physical DRAM address of instruction
        """
        w = inst.words
        _u32 = lambda x: int(x) & 0xFFFFFFFF

        # Print instruction header (capture buffer words are unsigned 32-bit raw)
        hex_str = " ".join(f"{_u32(w[j]):08X}" for j in range(8))
        print(f"  [{inst_index:4d}] @ {_u32(inst_addr):#010X} = {hex_str}")

        inst_type = _inst_desc_bits(w, 8, 11)
        transaction_id = _inst_desc_bits(w, 0, 7)

        if inst_type == INSTRUCTION_CONFIG:
            subtype = _inst_desc_bits(w, 12, 15)
            result = (
                f"ISA_CONFIG subtype={subtype}\n"
                f"    geom={_u32(w[1]):#010X} ctrl={_u32(w[2]):#010X}\n"
                f"    stride={_u32(w[3]):#010X} pixstep={_u32(w[4]):#010X}\n"
                f"    transaction_id: {transaction_id}")
            for line in result.split("\n"):
                print(f"        {line}")
            return

        # PBI pointer-row load / bump-only (inst_type 6/C). Same 256b payload layout as UE ops; do not decode as ISA.
        if inst_type == INSTRUCTION_PBI_SET:
            ptr_i = _inst_desc_bits(w, 12, 15)
            pbi_m = _inst_desc_bits(w, 16, 19)
            pbi_fsel = _inst_desc_bits(w, 20, 23)
            if pbi_m == PBI_MODE_INIT:
                pbi_label = "INIT"
            elif pbi_m == PBI_MODE_INC:
                pbi_label = "INC"
            elif pbi_m == PBI_MODE_REG:
                pbi_label = "REG"
            else:
                pbi_label = f"UNKNOWN_MODE({pbi_m})"
            dram_w = _inst_desc_bits(w, 32, 63)
            src_reg = _inst_desc_bits(w, 24, 29)  # pbi_general_reg_idx = descriptor[29:24]
            dma_len = _inst_desc_bits(w, 64, 95)
            out_sz = _inst_desc_bits(w, 156, 171) | (_inst_desc_bits(w, 247, 247) << 16)
            ur_rs = _inst_desc_bits(w, 96, 107)
            ur_rsz = _inst_desc_bits(w, 108, 119)
            ur_ay = _inst_desc_bits(w, 120, 131)
            ur_az = _inst_desc_bits(w, 132, 143)
            ur_wb = _inst_desc_bits(w, 144, 155)
            fmx = _inst_desc_bits(w, 223, 228)
            ur_md = _inst_desc_bits(w, 234, 245)
            reg_suffix = ""
            if pbi_m == PBI_MODE_REG:
                try:
                    field_name = PBI_FIELD(pbi_fsel).name.lower()
                except ValueError:
                    field_name = f"field_{pbi_fsel}"
                reg_suffix = f"  gr[{src_reg}]->{field_name}"
            result = (
                f"PBI_SET ({pbi_label}) inst_pointer_idx={ptr_i}{reg_suffix}\n"
                f"    inst_dram_addr[63:32] (word addr >>3 field): {_u32(dram_w):#010X}  dma_length: {dma_len}  output_size: {out_sz}\n"
                f"    uram_row_size: {ur_rs}  uram_row_size_z: {ur_rsz}  uram_a_y: {ur_ay}  uram_a_z: {ur_az}\n"
                f"    uram_wb: {ur_wb}  uram_memcpy_dst: {ur_md}  fmx_context: {fmx}\n"
                f"    inst_id: {transaction_id}"
            )
            for line in result.split("\n"):
                print(f"        {line}")
            return

        # UE engine operations.
        if inst_type in (INSTRUCTION_UE_OP, INSTRUCTION_UE_PBI):
            mode_sel = _inst_desc_bits(w, 172, 175)

            if mode_sel == 0xF:
                dram_src_addr = _inst_desc_bits(w, 32, 63)
                memcpy_length = _inst_desc_bits(w, 64, 95)
                uram_select = _inst_desc_bits(w, 176, 176)
                bram_uram_select = _inst_desc_bits(w, 232, 233)
                uram_memcpy_dst_addr = _inst_desc_bits(w, 234, 245)
                stride_en = _inst_desc_bits(w, 222, 222)
                lalu_scalar = _inst_desc_bits(w, 186, 206)
                output_size = (_inst_desc_bits(w, 156, 171)
                               | (_inst_desc_bits(w, 247, 247) << 16))

                memcpy_type_name = MEMCPY_TYPE(bram_uram_select).name if bram_uram_select in [e.value for e in MEMCPY_TYPE] else f"UNKNOWN({bram_uram_select})"
                memcpy_type_str = f"{memcpy_type_name}"
                if bram_uram_select == MEMCPY_TYPE.URAM.value:
                    uram_section_name = URAM_SECTION(uram_select).name if uram_select in [e.value for e in URAM_SECTION] else f"UNKNOWN({uram_select})"
                    memcpy_type_str += f" ({uram_section_name})"

                result = f"UE_MEMCPY_FROM_DRAM"
                result += f"\n    dram_src_addr: {_u32(dram_src_addr):#010X}"
                result += f"\n    memcpy_length: {memcpy_length} bytes"
                result += f"\n    uram_dst_addr: {uram_memcpy_dst_addr}"
                result += f"\n    memcpy_type: {memcpy_type_str}"
                if stride_en:
                    sj = lalu_scalar
                    result += f"\n    stride_bytes_per_chunk: {output_size}"
                    result += f"\n    stride_jump_bytes: {sj}"
                result += f"\n    inst_id: {transaction_id}"
                for line in result.split('\n'):
                    print(f"        {line}")
                return

            mode = mode_sel
            dma_start = _inst_desc_bits(w, 179, 179)
            uram_start = _inst_desc_bits(w, 180, 180)
            data_type = _inst_desc_bits(w, 181, 182)
            output_size = (_inst_desc_bits(w, 156, 171)
                           | (_inst_desc_bits(w, 247, 247) << 16))
            uram_length = _inst_desc_bits(w, 96, 107)
            uram_length_z = _inst_desc_bits(w, 108, 119)
            uram_a_start_addr = _inst_desc_bits(w, 120, 131)
            uram_b_start_addr = _inst_desc_bits(w, 132, 143)
            uram_wb_addr = _inst_desc_bits(w, 144, 155)
            uram_section = _inst_desc_bits(w, 176, 176)
            uram_write_src = _inst_desc_bits(w, 177, 178)
            uram_dst_addr = _inst_desc_bits(w, 234, 245)
            uram_bram = _inst_desc_bits(w, 232, 233)
            lalu_mode = _inst_desc_bits(w, 183, 185)
            scalar = _inst_desc_bits(w, 186, 206)
            wb_padding_control = _inst_desc_bits(w, 207, 207)
            max_clear_en = _inst_desc_bits(w, 208, 208)
            bias_adder_en = _inst_desc_bits(w, 209, 209)
            stride_z = _inst_desc_bits(w, 210, 221)
            stride_en = _inst_desc_bits(w, 222, 222)
            broadcast_mode = _inst_desc_bits(w, 229, 230)
            dram_addr = _inst_desc_bits(w, 32, 63)
            dma_length = _inst_desc_bits(w, 64, 95)
            uram_bram_wb_start = _inst_desc_bits(w, 246, 246)

            if mode == UE_MODE.URAM_DRAM_WRITEBACK.value:
                memcpy_type_name = MEMCPY_TYPE(uram_bram).name if uram_bram in [e.value for e in MEMCPY_TYPE] else f"UNKNOWN({uram_bram})"
                memcpy_type_str = f"{memcpy_type_name}"
                if uram_bram == MEMCPY_TYPE.URAM.value:
                    uram_section_name = URAM_SECTION(uram_section).name if uram_section in [e.value for e in URAM_SECTION] else f"UNKNOWN({uram_section})"
                    memcpy_type_str += f" ({uram_section_name})"

                result = f"UE_MEMCPY_TO_DRAM"
                result += f"\n    uram_src_addr: {uram_a_start_addr}"
                result += f"\n    dram_dst_addr: {_u32(dram_addr):#010X}"
                result += f"\n    memcpy_length: {uram_length} uram rows ({uram_length * UE_ROW_BYTES} bytes)"
                result += f"\n    memcpy_type: {memcpy_type_str}"
                result += f"\n    uram_bram_wb_start: {uram_bram_wb_start}"
                if stride_en:
                    result += f"\n    stride_en: enabled"
                result += f"\n    inst_id: {transaction_id}"
                for line in result.split('\n'):
                    print(f"        {line}")
                return

            mode_name = UE_MODE(mode).name if mode in [e.value for e in UE_MODE] else f"UNKNOWN({mode})"
            result = f"UE_COMPUTE ({mode_name})"
            result += f"\n    uram_a_start: {uram_a_start_addr}, uram_b_start: {uram_b_start_addr}"
            result += f"\n    uram_length: {uram_length}, uram_wb_addr: {uram_wb_addr}"
            result += f"\n    output_size: {output_size}"
            data_type_name = TYPE(data_type).name if data_type in [e.value for e in TYPE] else f"UNKNOWN({data_type})"
            result += f"\n    data_type: {data_type_name}"
            if uram_start:
                result += f"\n    uram_start: enabled, uram_length: {uram_length}, uram_length_z: {uram_length_z}"
            if dma_start:
                result += f"\n    dma_start: enabled, dma_start_addr: {_u32(dram_addr):#010X}"
                result += f", dma_length: {dma_length}"
            if uram_bram == MEMCPY_TYPE.URAM.value:
                uram_section_name = URAM_SECTION(uram_section).name if uram_section in [e.value for e in URAM_SECTION] else f"UNKNOWN({uram_section})"
                result += f"\n    uram_type: URAM ({uram_section_name})"
            else:
                uram_type_name = MEMCPY_TYPE(uram_bram).name if uram_bram in [e.value for e in MEMCPY_TYPE] else f"UNKNOWN({uram_bram})"
                result += f"\n    uram_type: {uram_type_name}"
            if uram_write_src == URAM_WRITE_SRC.URAM_WRITE_BACK.value:
                result += f"\n    writeback: enabled, uram_dst_addr: {uram_dst_addr}"
            else:
                writeback_name = URAM_WRITE_SRC(uram_write_src).name if uram_write_src in [e.value for e in URAM_WRITE_SRC] else f"UNKNOWN({uram_write_src})"
                result += f"\n    writeback: disabled ({writeback_name})"
            result += f"\n    wb_padding_select: {wb_padding_control}"
            if bias_adder_en:
                result += f"\n    bias_adder: enabled"
            if max_clear_en:
                result += f"\n    max_clear: enabled"
            if lalu_mode != 0:
                lalu_mode_name = LALU_MODE(lalu_mode).name if lalu_mode in [e.value for e in LALU_MODE] else f"UNKNOWN({lalu_mode})"
                result += f"\n    lalu_mode: {lalu_mode_name}, scalar: {_u32(scalar):#010X}"
            if broadcast_mode != 0:
                broadcast_mode_name = BROADCAST_MODE(broadcast_mode).name if broadcast_mode in [e.value for e in BROADCAST_MODE] else f"UNKNOWN({broadcast_mode})"
                result += f"\n    broadcast_mode: {broadcast_mode_name}"
            result += f"\n    uram_row_stride_z: {stride_z}, stride_en: {stride_en}"
            result += f"\n    inst_id: {transaction_id}"
            for line in result.split('\n'):
                print(f"        {line}")
            return

        # ISA (non-UE): [85:32] micro-op fields
        isa_mode = _inst_desc_bits(w, 32, 35)
        src_reg_idx = _inst_desc_bits(w, 36, 41)
        dst_reg_idx = _inst_desc_bits(w, 42, 47)
        rst_reg_idx = _inst_desc_bits(w, 48, 53)
        immediate_value = _inst_desc_bits(w, 54, 85)

        if inst_type == INSTRUCTION_SWI:
            result = f"ISA_SWI"
            result += f"\n    transaction_id: {transaction_id}"
            for line in result.split('\n'):
                print(f"        {line}")
            return
        if inst_type == INSTRUCTION_HALT:
            result = f"ISA_HALT"
            result += f"\n    transaction_id: {transaction_id}"
            for line in result.split('\n'):
                print(f"        {line}")
            return
        if inst_type == INSTRUCTION_JUMP:
            jump_mode = isa_mode
            reg_id = src_reg_idx
            jump_mode_names = {
                JUMP_MODE_ABSOLUTE: "ABSOLUTE",
                JUMP_MODE_REG_ABS:  "REG_ABS",
                JUMP_MODE_JNZ: "JNZ",
                JUMP_MODE_JZ: "JZ",
                JUMP_MODE_RELATIVE: "RELATIVE",
                JUMP_MODE_RELA_JNZ: "RELA_JNZ",
                JUMP_MODE_RELA_JZ: "RELA_JZ",
                JUMP_MODE_REG_RELA: "REG_RELA",
            }
            jump_mode_name = jump_mode_names.get(jump_mode, f"UNKNOWN({jump_mode})")
            result = f"ISA_JUMP ({jump_mode_name})"
            if jump_mode in (JUMP_MODE_RELATIVE, JUMP_MODE_RELA_JNZ, JUMP_MODE_RELA_JZ):
                result += f"\n    relative_back: {immediate_value} inst words"
            elif jump_mode in (JUMP_MODE_REG_ABS, JUMP_MODE_REG_RELA):
                result += f"\n    rst_reg_idx: {rst_reg_idx}"
            else:
                result += f"\n    target_addr: {_u32(immediate_value):#010X}"
            result += f"\n    transaction_id: {transaction_id}"
            if jump_mode in (JUMP_MODE_JNZ, JUMP_MODE_JZ, JUMP_MODE_RELA_JNZ, JUMP_MODE_RELA_JZ):
                result += f"\n    reg_id: {reg_id}"
            for line in result.split('\n'):
                print(f"        {line}")
            return
        if inst_type == INSTRUCTION_REG_ALU:
            isa_mode_names = {
                ALU_MODE_INC:     "INC",
                ALU_MODE_DEC:     "DEC",
                ALU_MODE_ADD_REG: "ADD_REG",
                ALU_MODE_ADD_IMM: "ADD_IMM",
                ALU_MODE_SET:     "SET",
                ALU_MODE_MIN:     "MIN",
                ALU_MODE_SUB:     "SUB",
                ALU_MODE_SHR:       "SHR",
                ALU_MODE_SHL:       "SHL",
                ALU_MODE_MUL32_REG: "MUL32_REG",
                ALU_MODE_MUL32_IMM: "MUL32_IMM",
                ALU_MODE_DIV_REG:   "DIV_REG",
                ALU_MODE_MUL_SHL:   "MUL_SHL",
                ALU_MODE_MUL_SHR:   "MUL_SHR",
            }
            mode_name = isa_mode_names.get(isa_mode, f"UNKNOWN({isa_mode})")
            result = f"ISA_REG_ALU ({mode_name})"
            result += f"\n    transaction_id: {transaction_id}"
            if isa_mode == ALU_MODE_SET:
                result += f"\n    dst_reg: {dst_reg_idx}, value: {_u32(immediate_value):#010X}"
            elif isa_mode in (ALU_MODE_INC, ALU_MODE_DEC):
                result += f"\n    reg: {dst_reg_idx}"
            elif isa_mode in (ALU_MODE_ADD_IMM, ALU_MODE_MUL32_IMM,
                              ALU_MODE_SHR, ALU_MODE_SHL):
                result += f"\n    dst_reg: {dst_reg_idx}, src_reg: {src_reg_idx}, immediate: {_u32(immediate_value):#010X}"
            elif isa_mode in (ALU_MODE_ADD_REG, ALU_MODE_MIN, ALU_MODE_SUB,
                              ALU_MODE_MUL32_REG, ALU_MODE_DIV_REG):
                result += f"\n    dst_reg: {dst_reg_idx}, src_reg: {src_reg_idx}, rst_reg: {rst_reg_idx}"
            elif isa_mode in (ALU_MODE_MUL_SHL, ALU_MODE_MUL_SHR):
                result += f"\n    dst_reg: {dst_reg_idx}, src_reg: {src_reg_idx}, rst_reg: {rst_reg_idx}, shift: {immediate_value & 0x1F}"
            for line in result.split('\n'):
                print(f"        {line}")
            return
        if inst_type == INSTRUCTION_FLAG:
            flag_mode = isa_mode
            target_engine = _inst_desc_bits(w, 36, 42)
            flag_mode_names = {
                FLAG_MODE_SET: "SET",
                FLAG_MODE_CLEAR: "CLEAR",
                FLAG_MODE_CHECK_SET: "CHECK_SET",
                FLAG_MODE_CHECK_CLEAR: "CHECK_CLEAR",
            }
            mode_name = flag_mode_names.get(flag_mode, f"UNKNOWN({flag_mode})")
            result = f"ISA_FLAG ({mode_name})"
            result += f"\n    transaction_id: {transaction_id}"
            if flag_mode in (FLAG_MODE_CHECK_SET, FLAG_MODE_CHECK_CLEAR):
                result += f"\n    target_engine: {target_engine}"
            for line in result.split('\n'):
                print(f"        {line}")
            return
        if inst_type == INSTRUCTION_NOP:
            result = f"ISA_NOP"
            result += f"\n    transaction_id: {transaction_id}"
            for line in result.split('\n'):
                print(f"        {line}")
            return

        result = f"ISA_UNKNOWN (type=0x{inst_type:X})"
        result += f"\n    transaction_id: {transaction_id}"
        for line in result.split('\n'):
            print(f"        {line}")

    def ue_isa_descriptor(self, inst_type: int, immediate_value: int = 0,
                          isa_mode: int = 0, src_reg_idx: int = 0,
                          dst_reg_idx: int = 0, rst_reg_idx: int = 0):
        """
        Shared 256b instruction descriptor compiler for ISA micro-ops (JUMP / REG_ALU / SEMAPHORE / FLAG).

        Header [15:0]: [7:0] instruction index from :attr:`_inst_id`; [11:8] inst_type; [15:12] reserved.
        ISA [85:32]: [35:32] isa_mode; [41:36] src; [47:42] dst; [53:48] rst; [85:54] immediate.
        SEMAPHORE overrides [42:36] with the 7-bit engine index from src_reg_idx.

        After append, :attr:`_inst_id` is incremented (same pattern as :meth:`ue_op_descriptor`).
        """
        if self.capture_buffer is None:
            print("ERROR: ue_isa_descriptor() called but capture_buffer is not initialized!")
            return

        if self.capture_count >= MAX_DECODER_INSTRUCTIONS:
            print(f"ERROR: ue_isa_descriptor() called but capture_count ({self.capture_count}) >= MAX ({MAX_DECODER_INSTRUCTIONS})!")
            return

        tid = self._inst_id

        inst = Instructions()
        w = inst.words

        # ISA descriptor: Header [15:0] (w[0][15:0])
        w[0] = (tid & 0xFF) | ((inst_type & 0xF) << 8)

        # ISA [85:32]: [35:32] isa_mode; [41:36] src; [47:42] dst; [53:48] rst; [85:54] immediate
        w[1] = ((isa_mode & 0xF) |
                ((src_reg_idx & 0x3F) << 4) |
                ((dst_reg_idx & 0x3F) << 10) |
                ((rst_reg_idx & 0x3F) << 16) |
                ((immediate_value & 0x3FF) << 22))
        if inst_type == INSTRUCTION_FLAG:
            # Semaphore [42:36] is a 7-bit engine index, not a GPR index.
            w[1] = (isa_mode & 0xF) | ((src_reg_idx & 0x7F) << 4)
        w[2] = (immediate_value >> 10) & 0x3FFFFF

        self.capture_buffer.append(inst)
        self.capture_count += 1
        self._inst_id = tid + 1

    def generate_instruction_conv_config(self, words: tuple[int, int, int, int]) -> None:
        """Append one ordered queued CONV/MAXPOOL geometry CONFIG instruction."""
        if not self.is_capture_on:
            raise RuntimeError("CONV CONFIG can only be emitted inside an active capture")
        geom, ctrl, stride, pixstep = validate_conv2d_geometry_words(words)
        if self.capture_count >= MAX_DECODER_INSTRUCTIONS:
            raise RuntimeError("decoder instruction capture buffer is full")
        inst = Instructions()
        inst.words[0] = ((self._inst_id & 0xFF) |
                         (INSTRUCTION_CONFIG << 8) |
                         (CONFIG_SUBTYPE_CONV << 12))
        inst.words[1:5] = [geom, ctrl, stride, pixstep]
        self.capture_buffer.append(inst)
        self.capture_count += 1
        self._inst_id += 1

    def generate_instruction_halt(self):
        """Generate a HALT instruction. Instruction index comes from :attr:`_inst_id` (then incremented).

        If the captured stream length after HALT is not a multiple of two instructions (64 bytes),
        appends one ``NOP`` so program boundaries stay aligned for 512-bit DRAM instruction fetch
        (same rule as :meth:`write_captured_instructions_to_dram`).
        """
        self.ue_isa_descriptor(INSTRUCTION_HALT)
        self.pad_capture_to_64b_boundary()

    def generate_instruction_swi(self):
        """Generate an SWI instruction (software interrupt). Same header layout as HALT."""
        self.ue_isa_descriptor(INSTRUCTION_SWI)

    def generate_instruction_nop(self):
        """Generate a NOP instruction (``INSTRUCTION_NOP`` / ``INST_TYPE_NOP = 4'hA``).

        The queue FSM falls straight through to ``STATE_FETCH`` so the PC advances
        by one instruction with no datapath side effects. Used as padding to keep
        absolute jump targets and program entry points 512-bit (64 B) aligned.
        """
        self.ue_isa_descriptor(INSTRUCTION_NOP)

    def pad_capture_to_64b_boundary(self) -> None:
        """If the captured instruction count is currently odd (32 B aligned but not 64 B),
        append a NOP so the next instruction lands on a 512-bit / 64 B / 2-instruction boundary.

        The hardware DRAM instruction fetch path issues 512-bit reads, so absolute jump targets
        and program boundaries must be 64 B aligned. This is the single shared helper used by:

        - :meth:`generate_instruction_halt` (program-end alignment)
        - :meth:`write_captured_instructions_to_dram` (DRAM-flush alignment)

        :meth:`_generate_instruction_jump` has its own related logic that adjusts the **jump
        target** address (not the current capture position), which is a different concern.
        """
        if self.capture_count % 2 != 0:
            self.generate_instruction_nop()

    def _generate_instruction_jump(
        self,
        immediate_value: int,
        jump_mode: int,
        src_reg_idx: int = 0,
    ) -> None:
        """
        Low-level ``INSTRUCTION_JUMP`` (same layout as ``andromeda.c`` ``generate_instruction_jump``).

        Prefer the ``generate_instruction_jump_*`` helpers so callers do not pass ``JUMP_MODE_*``
        explicitly.

        For absolute jump modes (``JUMP_MODE_ABSOLUTE`` / ``JUMP_MODE_JNZ`` / ``JUMP_MODE_JZ``)
        we enforce DRAM alignment of the target byte address (= ``immediate_value << 3``):

        - It must be at least 256-bit (one instruction = 32 B) aligned, otherwise
          assert. Anything finer than that is meaningless for an instruction PC.
        - It should be 512-bit (64 B = 2 instructions) aligned for the upcoming
          RTL. If only 32 B aligned, transparently pad: emit a ``NOP`` before the
          jump (so the jump itself shifts to the next slot) and bump the target
          by one instruction so it lands on a 64 B boundary. This preserves the
          common "fall through to next captured instruction" pattern used by the
          PBI helpers (rms / rope / matmat), since both the jump and its target
          shift by exactly one slot.
        """
        if jump_mode in (JUMP_MODE_ABSOLUTE, JUMP_MODE_JNZ, JUMP_MODE_JZ):
            target_byte_addr = int(immediate_value) << 3
            assert target_byte_addr % INSTRUCTION_SIZE_BYTES == 0, (
                f"Absolute jump target byte address 0x{target_byte_addr:X} is not "
                f"{INSTRUCTION_SIZE_BYTES}-byte (256-bit) aligned"
            )
            if target_byte_addr % (2 * INSTRUCTION_SIZE_BYTES) != 0:
                self.generate_instruction_nop()
                target_byte_addr += INSTRUCTION_SIZE_BYTES
                immediate_value = ue_35bit_addr_shifter(target_byte_addr)
        self.ue_isa_descriptor(
            INSTRUCTION_JUMP,
            immediate_value=immediate_value & 0xFFFFFFFF,
            isa_mode=jump_mode,
            src_reg_idx=src_reg_idx,
        )

    def generate_instruction_jump_abs(self, target_instruction_word_addr: int) -> None:
        """Unconditional absolute jump (``JUMP_MODE_ABSOLUTE``). ``target_instruction_word_addr`` is byte address ``>> 3``."""
        self._generate_instruction_jump(target_instruction_word_addr, JUMP_MODE_ABSOLUTE, 0)

    def generate_instruction_jump_abs_jnz(self, target_instruction_word_addr: int, reg_id: int) -> None:
        """Absolute jump if ``reg_id != 0`` (``JUMP_MODE_JNZ``)."""
        self._generate_instruction_jump(target_instruction_word_addr, JUMP_MODE_JNZ, reg_id)

    def generate_instruction_jump_abs_jz(self, target_instruction_word_addr: int, reg_id: int) -> None:
        """Absolute jump if ``reg_id == 0`` (``JUMP_MODE_JZ``)."""
        self._generate_instruction_jump(target_instruction_word_addr, JUMP_MODE_JZ, reg_id)

    def _emit_forward_skip_jz(self, cond_reg: int, program_dram_start_addr: int):
        """Emit a forward ``JZ cond_reg`` that skips the next captured block; returns a ``patch()``.

        Call ``patch()`` once the to-be-skipped block has been captured. It pads the stream to a
        512-bit (64 B / 2-instruction) boundary so the rejoin label is fetch-aligned, then rewrites
        the JZ's target immediate to the current capture position. The JZ is emitted with a
        64 B-aligned placeholder target so :meth:`_generate_instruction_jump` does NOT auto-insert an
        alignment NOP, which keeps the JZ at a fixed buffer index for in-place patching. When
        ``cond_reg == 0`` at run time the engine jumps over the block; otherwise it falls through.

        Mirrors the startup partial-vector skip pattern (a forward absolute conditional jump before
        the resident loop body); the only twist is a runtime-sized skipped block, handled by patching
        the target after the fact instead of hard-coding the instruction offset.
        """
        size_b = INSTRUCTION_SIZE_BYTES

        def aligned64(idx: int) -> bool:
            return (program_dram_start_addr + idx * size_b) % (2 * size_b) == 0

        placeholder_idx = self.capture_count + 2
        while not aligned64(placeholder_idx):
            placeholder_idx += 1
        placeholder = ue_35bit_addr_shifter(program_dram_start_addr + placeholder_idx * size_b)
        jz_idx = self.capture_count
        self.generate_instruction_jump_abs_jz(placeholder, cond_reg)
        assert self.capture_count == jz_idx + 1, (
            "forward-skip JZ unexpectedly inserted an alignment NOP (placeholder target not 64 B aligned)"
        )

        def patch():
            while not aligned64(self.capture_count):
                self.generate_instruction_nop()
            imm = ue_35bit_addr_shifter(program_dram_start_addr + self.capture_count * size_b) & 0xFFFFFFFF
            # ue_isa_descriptor JUMP layout: w[1] = [3:0]mode | [9:4]src | [31:22]imm[9:0];
            # w[2] = imm[31:10]. dst/rst stay 0 for a conditional jump.
            w = self.capture_buffer[jz_idx].words
            w[1] = (JUMP_MODE_JZ & 0xF) | ((cond_reg & 0x3F) << 4) | ((imm & 0x3FF) << 22)
            w[2] = (imm >> 10) & 0x3FFFFF

        return patch

    def generate_instruction_jump_rela(self, backward_instruction_words: int) -> None:
        """Unconditional relative backward jump (``JUMP_MODE_RELATIVE``); immediate is backward offset in instruction words."""
        self._generate_instruction_jump(backward_instruction_words, JUMP_MODE_RELATIVE, 0)

    def generate_instruction_jump_rela_jnz(self, backward_instruction_words: int, reg_id: int) -> None:
        """Relative backward jump if ``reg_id != 0`` (``JUMP_MODE_RELA_JNZ``)."""
        self._generate_instruction_jump(backward_instruction_words, JUMP_MODE_RELA_JNZ, reg_id)

    def generate_instruction_jump_rela_jz(self, backward_instruction_words: int, reg_id: int) -> None:
        """Relative backward jump if ``reg_id == 0`` (``JUMP_MODE_RELA_JZ``)."""
        self._generate_instruction_jump(backward_instruction_words, JUMP_MODE_RELA_JZ, reg_id)

    def generate_instruction_jump_reg_abs(self, rst_reg_idx: int) -> None:
        """Unconditional absolute jump to the UE word address held in ``rst_reg_idx`` (``JUMP_MODE_REG_ABS``).

        The register must contain the same word-address format used by
        :meth:`generate_instruction_jump_abs` (``byte_addr >> 3``), typically written
        with :meth:`generate_instruction_add_set` before the loop.  No alignment
        padding is applied because the runtime value is unknown at capture time.
        """
        self.ue_isa_descriptor(
            INSTRUCTION_JUMP,
            immediate_value=0,
            isa_mode=JUMP_MODE_REG_ABS,
            rst_reg_idx=rst_reg_idx,
        )

    def generate_instruction_jump_reg_rela(self, rst_reg_idx: int) -> None:
        """Unconditional relative backward jump; offset in instruction words taken from ``rst_reg_idx[9:0]`` (``JUMP_MODE_REG_RELA``).

        ``inst_ram_read_ptr`` is decremented by the register value (saturating at 0),
        mirroring :meth:`generate_instruction_jump_rela` but with a runtime-computed
        offset stored in a GPR.
        """
        self.ue_isa_descriptor(
            INSTRUCTION_JUMP,
            immediate_value=0,
            isa_mode=JUMP_MODE_REG_RELA,
            rst_reg_idx=rst_reg_idx,
        )

    def loop_start(self, loop_cnt: int = 0, gpr_loop_cnt: int = None, relative: bool = True) -> int:
        """
        Open a counted loop during instruction capture (stack-nested).

        Pushes a new frame: allocates a counter register, emits ``ADD_SET`` (or ``ADD_IMM`` from
        ``gpr_loop_cnt``), then records the loop-body head. Nested loops call ``loop_start`` again
        before the matching ``loop_end``; each frame has its own register, start index, and jump
        style.

        ``relative=True`` (default) closes with a backward ``RELA_JNZ`` (i-cache window, 512-instruction
        limit from the last unconditional abs-jump anchor). ``relative=False`` closes with an
        absolute ``JNZ`` that refetches the i-cache from DRAM, so the body may be arbitrarily far
        from the jump. Absolute mode pads to a 512-bit (64 B) DRAM boundary after the header so the
        body head is a legal abs-jump target; the program must later be written at the
        :meth:`get_program_dram_addr` value observed during this call.

        Args:
            loop_cnt: Initial iteration count **when** ``gpr_loop_cnt`` is omitted (same semantics as
                :meth:`generate_instruction_add_set`). Still used when ``gpr_loop_cnt`` is set — for
                documentation / templates only; emission copies the iteration count from
                ``gpr_loop_cnt`` instead.
            gpr_loop_cnt: If not ``None``, non-zero GPR index holding the runtime loop trip count.
                Emits ``ADD_IMM`` into the allocated counter register as ``dst = src + 0`` so the
                counter starts from whatever value that GPR held at execution time (typically set with
                :meth:`generate_instruction_add_set` earlier in the same program).
            relative: ``True`` → relative backward ``RELA_JNZ`` at :meth:`loop_end`; ``False`` →
                absolute ``JNZ`` to the body head.

        Returns:
            The allocated loop counter register index.

        Raises:
            RuntimeError: If capture is not active.
            ValueError: If ``gpr_loop_cnt == 0``.
        """
        if not self.is_capture_on or self.capture_buffer is None:
            raise RuntimeError("loop_start() requires an active capture (call start_capture() first).")
        program_dram_addr = self.get_program_dram_addr()
        reg = self.alloc_isa_reg()
        if gpr_loop_cnt is not None:
            if gpr_loop_cnt == 0:
                raise ValueError("loop_start(): gpr_loop_cnt must not be 0 (register 0 is hard-wired)")
            self.generate_instruction_add_imm(src_reg_idx=gpr_loop_cnt, immediate_value=0, dst_reg_idx=reg)
        else:
            self.generate_instruction_add_set(dst_reg_idx=reg, immediate_value=loop_cnt)
        if not relative:
            align = 2 * INSTRUCTION_SIZE_BYTES
            while (program_dram_addr + self.capture_count * INSTRUCTION_SIZE_BYTES) % align != 0:
                self.generate_instruction_nop()
        body_start_inst_cnt = self.capture_count
        self._capture_loop_stack.append((reg, body_start_inst_cnt, relative, program_dram_addr))
        return reg

    def loop_end(self) -> int:
        """
        Close the innermost loop opened with :meth:`loop_start` (LIFO).

        Pops one stack frame, emits :meth:`generate_instruction_add_dec`, then either
        :meth:`generate_instruction_jump_rela_jnz` (relative frame) or
        :meth:`generate_instruction_jump_abs_jnz` to the body-head DRAM word address (absolute
        frame). Releases the counter register.

        Returns:
            Instruction-word span of the looped region including ``ADD_DEC`` and the jump
            (same value relative mode uses as the backward offset).

        Raises:
            RuntimeError: If capture is not active or the loop stack is empty.
        """
        if not self.is_capture_on or self.capture_buffer is None:
            raise RuntimeError("loop_end() requires an active capture (call start_capture() first).")
        if not self._capture_loop_stack:
            raise RuntimeError("loop_end() without a matching loop_start().")
        reg, body_start_inst_cnt, relative, program_dram_addr = self._capture_loop_stack.pop()
        loop_body_size = self.capture_count - body_start_inst_cnt + 2
        self.generate_instruction_add_dec(reg_idx=reg)
        if relative:
            self.generate_instruction_jump_rela_jnz(loop_body_size, reg)
        else:
            body_byte_addr = program_dram_addr + body_start_inst_cnt * INSTRUCTION_SIZE_BYTES
            self.generate_instruction_jump_abs_jnz(ue_35bit_addr_shifter(body_byte_addr), reg)
        self.release_isa_reg()
        return loop_body_size

    def generate_instruction_add_inc(self, reg_idx: int):
        """
        Generate an ADD instruction to increment a register

        Args:
            reg_idx: Register index to increment (must not be 0)
        """
        if reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_INC,
                               src_reg_idx=reg_idx, dst_reg_idx=reg_idx)

    def generate_instruction_add_dec(self, reg_idx: int):
        """
        Generate an ADD instruction to decrement a register

        Args:
            reg_idx: Register index to decrement (must not be 0)
        """
        if reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_DEC,
                               src_reg_idx=reg_idx, dst_reg_idx=reg_idx)

    def generate_instruction_add_reg(self, dst_reg_idx: int, src_reg_idx: int, rst_reg_idx: int):
        """
        Generate an ADD instruction to add two registers

        Args:
            dst_reg_idx: Destination register index (must not be 0)
            src_reg_idx: Source register index
            rst_reg_idx: Reset register index
        """
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_ADD_REG,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx,
                               rst_reg_idx=rst_reg_idx)

    def generate_instruction_add_imm(self, src_reg_idx: int, immediate_value: int, dst_reg_idx: Optional[int] = None):
        """
        Generate an ADD instruction to add immediate value to register

        Args:
            src_reg_idx: Source register index (must not be 0)
            immediate_value: 32-bit immediate value to add
            dst_reg_idx: Destination register index (defaults to src_reg_idx if None)
        """
        if src_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        if dst_reg_idx is None:
            dst_reg_idx = src_reg_idx
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, immediate_value=immediate_value,
                               isa_mode=ALU_MODE_ADD_IMM, src_reg_idx=src_reg_idx,
                               dst_reg_idx=dst_reg_idx)

    def generate_instruction_add_set(self, dst_reg_idx: int, immediate_value: int):
        """
        Generate an ADD instruction to set register to immediate value

        Args:
            dst_reg_idx: Destination register index (must not be 0)
            immediate_value: 32-bit immediate value to set
        """
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, immediate_value=immediate_value,
                               isa_mode=ALU_MODE_SET, src_reg_idx=dst_reg_idx,
                               dst_reg_idx=dst_reg_idx)

    def generate_instruction_reg_min(self, dst_reg_idx: int, src_reg_idx: int, rst_reg_idx: int):
        """
        Emit ALU_MODE_MIN: dst = min(src1, src2), unsigned.

        Args:
            dst_reg_idx: Destination register (must not be 0)
            src_reg_idx: First source register
            rst_reg_idx: Second source register
        """
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_MIN,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx,
                               rst_reg_idx=rst_reg_idx)

    def generate_instruction_reg_sub(self, dst_reg_idx: int, src_reg_idx: int, rst_reg_idx: int):
        """
        Emit ALU_MODE_SUB: dst = src1 - src2, unsigned.

        Args:
            dst_reg_idx: Destination register (must not be 0)
            src_reg_idx: Minuend register (src1)
            rst_reg_idx: Subtrahend register (src2)
        """
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_SUB,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx,
                               rst_reg_idx=rst_reg_idx)

    def generate_instruction_reg_mul_imm(
        self, dst_reg_idx: int, src_reg_idx: int, immediate_value: int
    ):
        """Emit a reg*imm multiply: dst = (src * imm)[31:0], unsigned.

        Uses ALU_MODE_MUL32_IMM (3-cycle pipelined DSP). The RTL zero-extends the
        immediate from 16 bits, so ``immediate_value`` must fit in 16 bits; the full
        32-bit ``src`` register is used for the product.
        """
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        assert immediate_value & 0xFFFF == immediate_value, "immediate_value must be less than 2**16"
        self.ue_isa_descriptor(
            INSTRUCTION_REG_ALU,
            immediate_value=immediate_value & 0xFFFFFFFF,
            isa_mode=ALU_MODE_MUL32_IMM,
            src_reg_idx=src_reg_idx,
            dst_reg_idx=dst_reg_idx,
        )

    def generate_instruction_shr(self, dst_reg_idx: int, src_reg_idx: int, immediate_value: int):
        """Emit ALU_MODE_SHR: arithmetic right shift of signed 32-bit src."""
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        assert 0 <= immediate_value <= 31, "shift amount must be 0..31"
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_SHR,
                               immediate_value=immediate_value,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx)

    def generate_instruction_shl(self, dst_reg_idx: int, src_reg_idx: int, immediate_value: int):
        """Emit ALU_MODE_SHL: dst = src << immediate_value[4:0], logical left shift."""
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        assert 0 <= immediate_value <= 31, "shift amount must be 0..31"
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_SHL,
                               immediate_value=immediate_value,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx)

    def generate_instruction_mul32_reg(self, dst_reg_idx: int, src_reg_idx: int, rst_reg_idx: int):
        """Emit ALU_MODE_MUL32_REG: dst = (src * rst)[31:0], 3-cycle pipelined (int_mult_pipe)."""
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_MUL32_REG,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx,
                               rst_reg_idx=rst_reg_idx)

    def generate_instruction_mul32_imm(self, dst_reg_idx: int, src_reg_idx: int, immediate_value: int):
        """Emit ALU_MODE_MUL32_IMM: dst = (src * immediate_value)[31:0], 3-cycle pipelined."""
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        assert immediate_value & 0xFFFFFFFF == immediate_value, "immediate_value must fit in 32 bits"
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_MUL32_IMM,
                               immediate_value=immediate_value & 0xFFFFFFFF,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx)

    def generate_instruction_mul32_shl_reg(self, dst_reg_idx: int, src_reg_idx: int, rst_reg_idx: int, shift: int):
        """Emit ALU_MODE_MUL_SHL: dst = ((src * rst)[31:0]) << shift[4:0], one fused 3-cycle word.

        Collapses a ``mul32_reg`` followed by ``shl`` into a single ISA instruction, reusing the
        shared ``int_mult_pipe`` (no extra DSP). The shift amount rides in the immediate field;
        the two multiply operands are both registers (``src`` and ``rst``).
        """
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        assert 0 <= shift <= 31, "shift amount must be 0..31"
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_MUL_SHL,
                               immediate_value=shift,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx,
                               rst_reg_idx=rst_reg_idx)

    def generate_instruction_mul32_shr_reg(self, dst_reg_idx: int, src_reg_idx: int, rst_reg_idx: int, shift: int):
        """Emit ALU_MODE_MUL_SHR: dst = ((src * rst)[31:0]) >> shift[4:0], one fused 3-cycle word.

        Logical right shift of the 32-bit product. Collapses ``mul32_reg`` + ``shr`` into one
        word. The products it shifts here are non-negative byte/element counts, so logical and
        arithmetic right shift agree.
        """
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        assert 0 <= shift <= 31, "shift amount must be 0..31"
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_MUL_SHR,
                               immediate_value=shift,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx,
                               rst_reg_idx=rst_reg_idx)

    def generate_instruction_div_reg(self, dst_reg_idx: int, src_reg_idx: int, rst_reg_idx: int):
        """Emit ALU_MODE_DIV_REG: dst = src / rst (unsigned floor), 32-cycle sequential (int_divider)."""
        if dst_reg_idx == 0:
            print("ERROR: INSTRUCTION_REG_ALU overwriting reg_idx 0 (zero reg) not allowed")
            return
        self.ue_isa_descriptor(INSTRUCTION_REG_ALU, isa_mode=ALU_MODE_DIV_REG,
                               src_reg_idx=src_reg_idx, dst_reg_idx=dst_reg_idx,
                               rst_reg_idx=rst_reg_idx)

    def generate_instruction_flag_set(self):
        """Set this engine's flag to 1, signaling busy to other engines."""
        self.ue_isa_descriptor(INSTRUCTION_FLAG, isa_mode=FLAG_MODE_SET)

    def generate_instruction_flag_clear(self):
        """Clear this engine's flag to 0, signaling done to other engines."""
        self.ue_isa_descriptor(INSTRUCTION_FLAG, isa_mode=FLAG_MODE_CLEAR)

    def generate_instruction_flag_check_set(self, target_engine_idx: int):
        """
        Spin-wait until target engine's flag is 1 before proceeding.

        Args:
            target_engine_idx: Engine index (0-127) whose flag to wait on
        """
        if target_engine_idx < 0 or target_engine_idx > 127:
            print(f"ERROR: target_engine_idx must be 0-127, got {target_engine_idx}")
            return
        self.ue_isa_descriptor(INSTRUCTION_FLAG, isa_mode=FLAG_MODE_CHECK_SET,
                               src_reg_idx=target_engine_idx)

    # Legacy name: flag_check == flag_check_set.
    generate_instruction_flag_check = generate_instruction_flag_check_set

    def generate_instruction_flag_check_clear(self, target_engine_idx: int):
        """
        Spin-wait until target engine's flag is 0 before proceeding.

        Args:
            target_engine_idx: Engine index (0-127) whose flag to wait on
        """
        if target_engine_idx < 0 or target_engine_idx > 127:
            print(f"ERROR: target_engine_idx must be 0-127, got {target_engine_idx}")
            return
        self.ue_isa_descriptor(INSTRUCTION_FLAG, isa_mode=FLAG_MODE_CHECK_CLEAR,
                               src_reg_idx=target_engine_idx)

    def _patch_jump_immediate(self, capture_idx: int, target_word_addr: int) -> None:
        """
        Patch the 32-bit immediate of an already-captured ``INSTRUCTION_JUMP`` descriptor in
        :attr:`capture_buffer`, preserving all other fields (``inst_id``, ``inst_type``,
        ``isa_mode``, ``src/dst/rst`` register indices).

        Layout (see :meth:`ue_isa_descriptor`): immediate occupies bits [85:54] split as
        ``w[1][31:22]`` (low 10) and ``w[2][21:0]`` (high 22).
        """
        if self.capture_buffer is None or capture_idx < 0 or capture_idx >= len(self.capture_buffer):
            raise IndexError(
                f"_patch_jump_immediate: capture_idx={capture_idx} out of range "
                f"(buffer size={len(self.capture_buffer) if self.capture_buffer else 0})"
            )
        target = int(target_word_addr) & 0xFFFFFFFF
        w = self.capture_buffer[capture_idx].words
        w[1] = (w[1] & 0x003FFFFF) | ((target & 0x3FF) << 22)
        w[2] = (w[2] & 0xFFC00000) | ((target >> 10) & 0x3FFFFF)

    def generate_instruction_pbi_init(
        self,
        dram_shared_addr: int = 0,
        dma_length: int = 0,
        output_size: int = 0,
        uram_length: int = 0,
        uram_a_start_addr: int = 0,
        uram_b_start_addr: int = 0,
        uram_wb_addr: int = 0,
        uram_dst_addr: int = 0,
        fmax_context_addr: int = 0,
        inst_pointer_idx: int = 0,
        uram_row_stride_z: int = 1,
        stride_jump: int = 0,
        lalu_scalar: Optional[int] = None,
    ) -> None:
        """
        PBI init via :meth:`ue_op_descriptor` with ``inst_type=INSTRUCTION_PBI_SET`` and
        ``pbi_mode=PBI_MODE_INIT``. Sets all pointer-register fields from the literal arguments;
        ``inst_pointer_idx`` (``w[0][15:12]``) selects which pointer row to write.

        ``uram_row_stride_z`` initialises pointer-row field 10 (URAM-B read stride, encoded in the
        descriptor as ``inst_uram_row_stride_z``). Defaults to 1 so existing callers that never
        set it continue to work correctly for standard dot-product kernels.

        Pointer-row field 11 mirrors the descriptor's shared scalar/stride field. Use
        ``stride_jump`` for memcpy/writeback pointers and ``lalu_scalar`` for arithmetic pointers;
        they are semantic aliases for the same bits. When ``lalu_scalar`` is provided it takes the
        field value and ``stride_jump`` must remain zero.
        """
        if self.capture_buffer is None:
            print("ERROR: generate_instruction_pbi_init() called but capture_buffer is not initialized!")
            return
        if self.capture_count >= MAX_DECODER_INSTRUCTIONS:
            print(f"ERROR: generate_instruction_pbi_init() capture_count >= MAX ({MAX_DECODER_INSTRUCTIONS})!")
            return
        if lalu_scalar is not None:
            if stride_jump != 0:
                raise ValueError("generate_instruction_pbi_init: stride_jump and lalu_scalar alias "
                                 "the same PBI field; specify only one")
            field_11 = lalu_scalar
        else:
            field_11 = stride_jump

        self.ue_op_descriptor(
            inst_type=INSTRUCTION_PBI_SET,
            inst_pointer_idx=inst_pointer_idx,
            pbi_mode=PBI_MODE_INIT,
            broadcast_mode=0,
            max_clear_en=0,
            stride_z=uram_row_stride_z,   # descriptor[221:210] → pointer-row field 10
            lalu_a=0,
            lalu_b=0,
            lalu_mode=LALU_MODE.BYPASS.value,
            scalar=field_11,               # descriptor[206:186] → shared pointer-row field 11
            uram_bram=0,
            uram_section=URAM_SECTION.URAM_A.value,
            uram_dst_addr=uram_dst_addr,
            dram_to_uram_cpy_start=0,
            uram_wb_addr=uram_wb_addr,
            uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            mode=UE_MODE.DOT_PRODUCT,
            data_type=0,
            uram_a_start_addr=uram_a_start_addr,
            uram_b_start_addr=uram_b_start_addr,
            uram_length=uram_length,
            dma_start_addr=dram_shared_addr,
            dma_length=dma_length,
            output_size=output_size,
            bias_adder_en=0,
            stride_bytes_per_chunk=0,
            stride_jump_bytes=0,
            fmax_context_addr=fmax_context_addr,
        )

    def generate_instruction_pbi_inc(
        self,
        dram_shared_addr: int = 0,
        dma_length: int = 0,
        output_size: int = 0,
        uram_length: int = 0,
        uram_a_start_addr: int = 0,
        uram_b_start_addr: int = 0,
        uram_wb_addr: int = 0,
        uram_dst_addr: int = 0,
        fmax_context_addr: int = 0,
        inst_pointer_idx: int = 0,
        general_reg_src: Optional[int] = None,
        pbi_field_select: PBI_FIELD = PBI_FIELD.DRAM_ADDR,
    ) -> None:
        """
        PBI increment update via :meth:`ue_op_descriptor` with ``inst_type=INSTRUCTION_PBI_SET``
        and ``inst_pointer_idx`` in ``w[0][15:12]``.

        When ``general_reg_src`` is ``None``: ``pbi_mode=PBI_MODE_INC`` (plain increment; every
        field becomes row + descriptor delta).
        When ``general_reg_src`` is provided: ``pbi_mode=PBI_MODE_REG`` — the field selected by
        ``pbi_field_select`` is written directly from GPR ``general_reg_src`` (its delta is
        discarded), while all other fields still take the increment path.
        """
        if self.capture_buffer is None:
            print("ERROR: generate_instruction_pbi_inc() called but capture_buffer is not initialized!")
            return
        if self.capture_count >= MAX_DECODER_INSTRUCTIONS:
            print(f"ERROR: generate_instruction_pbi_inc() capture_count >= MAX ({MAX_DECODER_INSTRUCTIONS})!")
            return

        pbi_mode = PBI_MODE_REG if general_reg_src is not None else PBI_MODE_INC
        self.ue_op_descriptor(
            inst_type=INSTRUCTION_PBI_SET,
            inst_pointer_idx=inst_pointer_idx,
            pbi_mode=pbi_mode,
            pbi_field_select=pbi_field_select,
            broadcast_mode=0,
            max_clear_en=0,
            stride_z=0,
            lalu_a=0,
            lalu_b=0,
            lalu_mode=LALU_MODE.BYPASS.value,
            scalar=0,
            uram_bram=0,
            uram_section=URAM_SECTION.URAM_A.value,
            uram_dst_addr=uram_dst_addr,
            dram_to_uram_cpy_start=0,
            uram_wb_addr=uram_wb_addr,
            uram_write_src=URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            mode=UE_MODE.DOT_PRODUCT,
            data_type=0,
            uram_a_start_addr=uram_a_start_addr,
            uram_b_start_addr=uram_b_start_addr,
            uram_length=uram_length,
            dma_start_addr=dram_shared_addr,
            dma_length=dma_length,
            output_size=output_size,
            bias_adder_en=0,
            stride_bytes_per_chunk=0,
            stride_jump_bytes=0,
            general_reg_src=general_reg_src,
            fmax_context_addr=fmax_context_addr,
        )

    def generate_instruction_clear_fmax(self,
                                        *, formats: Optional[TensorFormats] = None) -> None:
        """
        Generate an dummy pbi instruction using reserved register 0 to clear the fmax context
        """
        formats = self._resolve_tensor_formats(formats)
        if self.capture_buffer is None:
            print("ERROR: generate_instruction_pbi_init() called but capture_buffer is not initialized!")
            return
        if self.capture_count >= MAX_DECODER_INSTRUCTIONS:
            print(f"ERROR: generate_instruction_pbi_init() capture_count >= MAX ({MAX_DECODER_INSTRUCTIONS})!")
            return

        self.ue_arithmetic_op(
            0,  # broadcast_mode (not used for bf16 matvec operation)
            1,  # max_clear_en
            1,  # stride_z
            0,  # lalu_a
            0,  # lalu_b
            LALU_MODE.BYPASS.value,  # lalu_mode
            0,  # scalar
            URAM_SECTION.URAM_A.value,
            0,  # uram_dst_addr
            0,
            URAM_WRITE_SRC.URAM_WB_DISABLE.value,  # uram_write_src
            UE_MODE.ELTWISE_ADD,
            0,  # data_type
            0,
            0,  # uram_b_start_addr
            1,
            0,  # dma_start_addr
            0,  # dma_length
            0,  # output_size
            bias_adder_en=0,
            fmax_context_addr=0,
            formats=formats,
        )

    def write_captured_instructions_to_dram(self, start_addr: int = DRAM_INSTRUCTION_ADDR) -> int:
        """
        Write all captured instructions to DRAM

        Args:
            start_addr: Starting DRAM address to write instructions (default: DRAM_INSTRUCTION_ADDR)

        Returns:
            Number of bytes written, or -1 on error
        """
        if not self.capture_buffer:
            print("Warning: No captured instructions to write. Capture buffer is empty.")
            return 0

        if self.capture_count == 0:
            print("Warning: No captured instructions to write. Capture count is 0.")
            return 0

        # Pad the captured stream to a 64 B (512-bit) boundary so the next
        # program/instruction DRAM allocation also starts on that boundary.
        self.pad_capture_to_64b_boundary()

        # Each instruction is 32 bytes (256 bits)
        total_bytes = self.capture_count * 32

        instructions_bytes = bytearray()
        for inst in self.capture_buffer:
            instructions_bytes.extend(inst.get_bytes())

        # Write to DRAM
        print(f"Writing {self.capture_count} captured instructions ({total_bytes} bytes) to DRAM at 0x{start_addr:x}...")
        bytes_written = self.dma_write(self.h2c_device, start_addr, instructions_bytes, total_bytes)

        if bytes_written == total_bytes:
            print(f"Successfully wrote {bytes_written} bytes ({self.capture_count} instructions) to DRAM")
            start_addr = int(start_addr)
            self._last_program_write_addr = start_addr
            self._program_images = [
                (addr, insts) for addr, insts in self._program_images if addr != start_addr
            ]
            self._program_images.append((start_addr, list(self.capture_buffer)))
        else:
            print(f"Warning: Expected to write {total_bytes} bytes, but only wrote {bytes_written} bytes")

        return bytes_written

    def start_execute_from_dram(self, instruction_addr: int = DRAM_INSTRUCTION_ADDR):
        """
        Start executing instructions from DRAM

        This function configures the hardware to execute instructions stored in DRAM.
        It sets the instruction control register to enable execution and points to
        the DRAM address where instructions are stored.

        Args:
            instruction_addr: DRAM address where instructions are stored
                            (default: DRAM_INSTRUCTION_ADDR)
        """
        self._last_execute_addr = int(instruction_addr)
        # Host launch time: read_latency_cycles() uses it to undo PIPELINE_COUNTER wraps.
        self._launch_wall_s = time.perf_counter()
        self._halt_seen_wall_s = None
        self.write_reg32(UE_INSTRUCTION_ADDR, ue_35bit_addr_shifter(instruction_addr))

    def program_execute(self, program_start_addr: int = DRAM_INSTRUCTION_ADDR, timeout: float = 50.0, flops: float = None) -> None:
        """Execute compiled program from DRAM instruction memory.
        """
        print(f"Execute program start at 0x{program_start_addr:X}")
        self.start_execute_from_dram(program_start_addr)
        latency, flop_rate_program = 0, 0
        if timeout == 0:
            print("Program started")
        else:
            self.wait_queue(timeout)
            latency = self.report_latency_in_us()
            print(f"    Total program execution latency = {latency} us")
            if flops is not None:
                flop_rate_program, _ = self.report_flop_rate_gflops(flops)
                print(f"Report FLOPS for program execution: {flop_rate_program:.2f} GFLOPS")
        return latency, flop_rate_program

    def software_reset(self, *, run_dram_self_test: bool = True):
        """
        Trigger a software reset of the engine via the UE_QUEUE_CTRL register
        and reinitialize all hardware and software state.

        Set ``run_dram_self_test=False`` to retain reset and register
        initialization while skipping the 16 KiB DRAM DMA probe.  The default
        preserves the historical reset behavior.

        Writes bit[31]=1 (reset command flag) and bit[15]=1 (sw_reset_pending)
        to UE_QUEUE_CTRL_ADDR. The hardware defers the actual reset pulse until
        the AXI write response completes and the AXI master is idle, avoiding
        protocol violations from aborting in-flight DMA bursts.
        """
        SW_RESET_CMD = 0x80008000
        self.write_reg32(UE_QUEUE_CTRL_ADDR, SW_RESET_CMD)
        self.wait_queue(1.0) # 1 seconds timeout
        # Keep the historical no-argument call on the default path so existing
        # subclasses that override init_unified_engine(self) remain compatible.
        if run_dram_self_test:
            self.init_unified_engine()
        else:
            self.init_unified_engine(run_dram_self_test=False)
        self._inst_id = 0
        print("Software reset complete.")

    def read_latency_counter_ticks(self) -> int:
        """Read the raw, prescaled hardware latency-counter value."""
        return int(self.read_reg32(UE_LATENCY_COUNT_ADDR))


    def read_latency_cycles(self) -> int:
        """Read the last program latency in FPGA ``aclk`` cycles.

        PIPELINE_COUNTER is 32 bits of UE_PIPELINE_COUNTER_CLK_DIV-cycle ticks, so it
        wraps every 2**32 * CLK_DIV cycles: 187 s at 366.67 MHz, 206 s at 333.33 MHz,
        344 s at 200 MHz. The host time from start_execute_from_dram() to the halt
        wait_queue() observed (or to now, if the caller polled the queue itself) is
        the same latency on another clock. It differs from the true value only by
        host overhead and clock skew, either sign but far below half a wrap, so
        rounding the difference recovers the wraps the register lost. A program
        shorter than half a wrap is returned unchanged.
        """
        cycles = self.read_latency_counter_ticks() * UE_PIPELINE_COUNTER_CLK_DIV
        launched = getattr(self, "_launch_wall_s", None)
        period_ns = getattr(self, "_clock_period_ns", None)
        if launched is None or not period_ns:
            return cycles
        ended = getattr(self, "_halt_seen_wall_s", None) or time.perf_counter()
        host_cycles = (ended - launched) * 1e9 / period_ns
        wrap = (1 << 32) * UE_PIPELINE_COUNTER_CLK_DIV
        return cycles + max(0, round((host_cycles - cycles) / wrap)) * wrap


    def report_timing_and_instruction_count(self):
        """
        Report timing and instruction count
        """
        latency = self.read_latency_cycles()
        instruction_count = self.read_reg32(UE_INSTRUCTION_CTL_ADDR)
        print(f"Latency: {latency * self._clock_period_ns / 1e3:.3f} us, Instruction count: {instruction_count}")
        print(f"Latency in cycles: {latency}")
        return latency, instruction_count

    def report_latency_in_us(self):
        """
        Report latency
        """
        return self.read_latency_cycles() * self._clock_period_ns / 1e3

    def report_flop_rate_gflops(self, num_flops: int):
        """
        Report flop rate and gflops ratio of peak throughput
        """
        cycles = self.read_latency_cycles()
        gflops_ratio = num_flops / 1.28 / cycles
        return num_flops / (cycles * self._clock_period_ns), gflops_ratio

    # Fixed FP8 E4M3FN lookup, indexed by byte code 0x00..0xFF. All 254
    # finite values listed exactly (powers-of-two and 1/8-step fractions
    # thereof; every entry is representable in bf16 without rounding).
    # Codes 0x7F / 0xFF are NaN under E4M3FN and must never be emitted by
    # quantization, so they're sentinels here (math.nan) and the snap-to-
    # grid table built below filters them out. Negative half (0x80..0xFF)
    # mirrors the positive half with 0x80 = -0.
    _FP8_E4M3FN_VALUE_BY_CODE: Tuple[float, ...] = (
        # 0x00..0x07  (positive subnormals, E=0)
        0.0, 1/512, 2/512, 3/512, 4/512, 5/512, 6/512, 7/512,
        # 0x08..0x0F  (E=1)
        1.0/64, 1.125/64, 1.25/64, 1.375/64, 1.5/64, 1.625/64, 1.75/64, 1.875/64,
        # 0x10..0x17  (E=2)
        1.0/32, 1.125/32, 1.25/32, 1.375/32, 1.5/32, 1.625/32, 1.75/32, 1.875/32,
        # 0x18..0x1F  (E=3)
        1.0/16, 1.125/16, 1.25/16, 1.375/16, 1.5/16, 1.625/16, 1.75/16, 1.875/16,
        # 0x20..0x27  (E=4)
        1.0/8, 1.125/8, 1.25/8, 1.375/8, 1.5/8, 1.625/8, 1.75/8, 1.875/8,
        # 0x28..0x2F  (E=5)
        1.0/4, 1.125/4, 1.25/4, 1.375/4, 1.5/4, 1.625/4, 1.75/4, 1.875/4,
        # 0x30..0x37  (E=6)
        1.0/2, 1.125/2, 1.25/2, 1.375/2, 1.5/2, 1.625/2, 1.75/2, 1.875/2,
        # 0x38..0x3F  (E=7, bias point: 1.0 .. 1.875)
        1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875,
        # 0x40..0x47  (E=8)
        2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75,
        # 0x48..0x4F  (E=9)
        4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
        # 0x50..0x57  (E=10)
        8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        # 0x58..0x5F  (E=11)
        16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0,
        # 0x60..0x67  (E=12)
        32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0, 60.0,
        # 0x68..0x6F  (E=13)
        64.0, 72.0, 80.0, 88.0, 96.0, 104.0, 112.0, 120.0,
        # 0x70..0x77  (E=14)
        128.0, 144.0, 160.0, 176.0, 192.0, 208.0, 224.0, 240.0,
        # 0x78..0x7F  (E=15; 0x7F = +NaN)
        256.0, 288.0, 320.0, 352.0, 384.0, 416.0, 448.0, math.nan,
        # 0x80..0x87  (negative subnormals, E=0)
        -0.0, -1/512, -2/512, -3/512, -4/512, -5/512, -6/512, -7/512,
        # 0x88..0x8F
        -1.0/64, -1.125/64, -1.25/64, -1.375/64, -1.5/64, -1.625/64, -1.75/64, -1.875/64,
        # 0x90..0x97
        -1.0/32, -1.125/32, -1.25/32, -1.375/32, -1.5/32, -1.625/32, -1.75/32, -1.875/32,
        # 0x98..0x9F
        -1.0/16, -1.125/16, -1.25/16, -1.375/16, -1.5/16, -1.625/16, -1.75/16, -1.875/16,
        # 0xA0..0xA7
        -1.0/8, -1.125/8, -1.25/8, -1.375/8, -1.5/8, -1.625/8, -1.75/8, -1.875/8,
        # 0xA8..0xAF
        -1.0/4, -1.125/4, -1.25/4, -1.375/4, -1.5/4, -1.625/4, -1.75/4, -1.875/4,
        # 0xB0..0xB7
        -1.0/2, -1.125/2, -1.25/2, -1.375/2, -1.5/2, -1.625/2, -1.75/2, -1.875/2,
        # 0xB8..0xBF
        -1.0, -1.125, -1.25, -1.375, -1.5, -1.625, -1.75, -1.875,
        # 0xC0..0xC7
        -2.0, -2.25, -2.5, -2.75, -3.0, -3.25, -3.5, -3.75,
        # 0xC8..0xCF
        -4.0, -4.5, -5.0, -5.5, -6.0, -6.5, -7.0, -7.5,
        # 0xD0..0xD7
        -8.0, -9.0, -10.0, -11.0, -12.0, -13.0, -14.0, -15.0,
        # 0xD8..0xDF
        -16.0, -18.0, -20.0, -22.0, -24.0, -26.0, -28.0, -30.0,
        # 0xE0..0xE7
        -32.0, -36.0, -40.0, -44.0, -48.0, -52.0, -56.0, -60.0,
        # 0xE8..0xEF
        -64.0, -72.0, -80.0, -88.0, -96.0, -104.0, -112.0, -120.0,
        # 0xF0..0xF7
        -128.0, -144.0, -160.0, -176.0, -192.0, -208.0, -224.0, -240.0,
        # 0xF8..0xFF  (0xFF = -NaN)
        -256.0, -288.0, -320.0, -352.0, -384.0, -416.0, -448.0, math.nan,
    )

    @classmethod
    def _fp8_e4m3fn_value_code_table(cls, device=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Materialize the FP8 E4M3FN snap-to-grid lookup as torch tensors.

        Returns ``(values_t, codes_t)`` where ``values_t`` is a float32
        tensor of the 254 finite FP8 E4M3FN values from
        :attr:`_FP8_E4M3FN_VALUE_BY_CODE` and ``codes_t`` is the matching
        uint8 tensor of byte codes. The +/-NaN entries at 0x7F / 0xFF are
        filtered out so the table can be used directly for absmax
        snap-to-grid quantization without ever emitting a NaN code.
        """
        values = [v for v in cls._FP8_E4M3FN_VALUE_BY_CODE if not math.isnan(v)]
        codes = [c for c, v in enumerate(cls._FP8_E4M3FN_VALUE_BY_CODE) if not math.isnan(v)]
        return (torch.tensor(values, dtype=torch.float32, device=device),
                torch.tensor(codes, dtype=torch.uint8, device=device))

    def quantize_weight(self,
                        weight: torch.Tensor,
                        N: int,
                        K: int,
                        data_type: TYPE,
                        int_variant: bool = False, *, formats: Optional[TensorFormats] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize a weight matrix (N, K) in ``formats.a`` with absmax quantization.
        Store each block scale in ``formats.scale``.

        Width is selected by ``data_type`` (TYPE.IF4 -> 4-bit packed nibbles,
        TYPE.IF8 -> 8-bit raw bytes). Within each width, the INT vs FP variant
        is selected by ``int_variant`` and is communicated to the hardware via
        the sign bit of the per-block scale: negative -> INT (two's
        complement codes), positive -> FP (E2M1 / E4M3 codes). The hardware
        always uses ``|scale|`` as the effective multiplier.
        """
        formats = self._resolve_tensor_formats(formats)
        if data_type == TYPE.INT2:
            from quant_lib import quantize_int2
            if tuple(weight.shape) != (N, K):
                raise ValueError(f"Weight shape must match ({N}, {K})")
            ue_weight_bytes(N * K, data_type)
            packed, scales = quantize_int2(weight, block_size=UE_VECTOR_SIZE, formats=formats)
            matrix_addr = self.allocate_params_dram(len(packed) + len(scales))
            scale_addr = matrix_addr + len(packed)
            self.dma_write(self.h2c_device, matrix_addr, packed, len(packed))
            self.dma_write(self.h2c_device, scale_addr, scales, len(scales))
            return matrix_addr, scale_addr
        assert data_type in (TYPE.IF4, TYPE.IF8), \
            f"data_type={data_type} must be one of TYPE.IF4, TYPE.IF8"
        if N % UE_VECTOR_SIZE != 0:
            raise ValueError(f"N={N} must be a multiple of {UE_VECTOR_SIZE}")
        if K % UE_VECTOR_SIZE != 0:
            raise ValueError(f"K={K} must be a multiple of {UE_VECTOR_SIZE}")
        assert weight.dim() == 2, "Weight must be 2D"
        assert weight.dtype == formats.a.dtype, f"Weight must use {formats.a.dtype}"
        assert weight.shape[0] == N and weight.shape[1] == K, f"Weight shape {weight.shape} must match ({N}, {K})"

        matrix = weight.contiguous()  # (N, K)
        matrix_flat = matrix.flatten()
        num_elements = matrix_flat.numel()
        num_blocks = (num_elements + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE

        fp4_values = fp4_codes = None
        fp8_values_t = fp8_codes_t = None
        if data_type == TYPE.IF4:
            if int_variant:
                max_val_bf16 = torch.tensor(7.0, dtype=formats.a.dtype, device=matrix.device)
                clamp_min, clamp_max = -8, 7
            else:
                max_val_bf16 = torch.tensor(6.0, dtype=formats.a.dtype, device=matrix.device)
                fp4_values = torch.tensor(
                    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.0,
                     0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                    dtype=formats.a.dtype, device=matrix.device)
                fp4_codes = torch.tensor([
                    0b1111, 0b1110, 0b1101, 0b1100, 0b1011, 0b1010, 0b1001, 0b1000,
                    0b0000, 0b0001, 0b0010, 0b0011, 0b0100, 0b0101, 0b0110, 0b0111,
                ], dtype=torch.int8, device=matrix.device)
        else:  # TYPE.IF8
            if int_variant:
                max_val_bf16 = torch.tensor(127.0, dtype=formats.a.dtype, device=matrix.device)
                clamp_min, clamp_max = -128, 127
            else:
                # FP8 E4M3 finite max (excluding NaN at 0x7F/0xFF).
                max_val_bf16 = torch.tensor(448.0, dtype=formats.a.dtype, device=matrix.device)
                fp8_values_t, fp8_codes_t = self._fp8_e4m3fn_value_code_table(matrix.device)

        quantized_int8 = torch.empty(num_elements, dtype=torch.int8, device=matrix.device)
        scales_bf16 = torch.empty(num_blocks, dtype=formats.scale.dtype, device=matrix.device)
        one_scale = torch.tensor(1.0, dtype=formats.scale.dtype, device=matrix.device)
        for i in range(num_blocks):
            start = i * UE_VECTOR_SIZE
            end = min(start + UE_VECTOR_SIZE, num_elements)
            block = matrix_flat[start:end]
            max_abs = block.abs().max()
            is_zero = max_abs.item() == 0.0
            if is_zero:
                scale_bf16 = one_scale
            else:
                scale_bf16 = (max_abs / max_val_bf16).to(formats.scale.dtype)
            scales_bf16[i] = scale_bf16
            if is_zero:
                q_block = torch.zeros(end - start, dtype=torch.int8, device=matrix.device)
            else:
                scaled = block / scale_bf16
                if data_type == TYPE.IF4 and not int_variant:
                    # FP4 E2M1: snap to the 16-entry value table.
                    distances = torch.abs(scaled.unsqueeze(-1) - fp4_values)
                    closest_indices = torch.argmin(distances, dim=1)
                    q_block = fp4_codes[closest_indices]
                elif data_type == TYPE.IF4 and int_variant:
                    rounded = torch.round(scaled)
                    clamped = rounded.clamp(clamp_min, clamp_max)
                    q_block = clamped.to(torch.int8)
                elif data_type == TYPE.IF8 and int_variant:
                    rounded = torch.round(scaled)
                    clamped = rounded.clamp(clamp_min, clamp_max)
                    q_block = clamped.to(torch.int8)
                else:
                    # IF8 + FP path: snap to the FP8 E4M3FN finite-value
                    # table and emit the matching byte code. The on-chip
                    # fp8_to_bf19 module (Vivado/hdl/fp8_to_bf19.sv) decodes
                    # the same byte to bf19 1:1, so the SW reference and HW
                    # output match exactly for non-NaN codes.
                    distances = torch.abs(scaled.to(torch.float32).unsqueeze(-1) - fp8_values_t)
                    closest_indices = torch.argmin(distances, dim=-1)
                    # uint8 byte code reinterpreted into the int8 storage
                    # buffer (bit pattern is preserved; quantized_int8 is
                    # later viewed as uint8 for the DMA write).
                    q_block = fp8_codes_t[closest_indices].view(torch.int8)
            quantized_int8[start:end] = q_block

        # Sign-bit encodes the INT vs FP variant for the hardware: negative
        # scale -> INT path. Magnitude is the effective multiplier.
        if int_variant:
            scales_bf16 = -scales_bf16

        if data_type == TYPE.IF8:
            # IF8: send raw bytes (no packing)
            quantized_bytes = quantized_int8.view(torch.uint8)  # reinterpret as uint8
            num_bytes = num_elements
            quantized_matrix_dram_addr = self.get_params_dram_addr()
            scale_dram_addr = quantized_matrix_dram_addr + num_bytes
            self.dma_write(self.h2c_device, quantized_matrix_dram_addr, quantized_bytes, num_bytes)
            self.dma_write(self.h2c_device, scale_dram_addr, scales_bf16.view(torch.uint16), num_blocks * 2)
            variant_str = "INT8" if int_variant else "FP8"
            print(f"IF8 ({variant_str}): wrote {num_bytes} raw bytes + {num_blocks*2} scale bytes")
            self.allocate_params_dram(num_bytes + num_blocks * 2)
        else:
            # IF4: pack two 4-bit codes per byte (low nibble first).
            # The validated 64-element dimensions guarantee an even code count.
            num_packed_bytes = num_elements // 2
            codes = quantized_int8.view(torch.uint8)
            packed_int4 = (codes[0::2] & 0xF) | ((codes[1::2] & 0xF) << 4)
            quantized_matrix_dram_addr = self.get_params_dram_addr()
            scale_dram_addr = quantized_matrix_dram_addr + num_packed_bytes
            self.dma_write(self.h2c_device, quantized_matrix_dram_addr, packed_int4, num_packed_bytes)
            self.dma_write(self.h2c_device, scale_dram_addr, scales_bf16.view(torch.uint16), num_blocks * 2)
            variant_str = "INT4" if int_variant else "FP4"
            print(f"IF4 ({variant_str}): wrote {num_packed_bytes} packed bytes + {num_blocks*2} scale bytes")
            self.allocate_params_dram(num_packed_bytes + num_blocks * 2)

        print(f"Quantized matrix and scales written to DRAM at 0x{quantized_matrix_dram_addr:x} and 0x{scale_dram_addr:x}")
        return quantized_matrix_dram_addr, scale_dram_addr

    def quantize_weight_simulate(self,
                                 weight: torch.Tensor,
                                 data_type: TYPE,
                                 int_variant: bool = False, *, formats: Optional[TensorFormats] = None) -> torch.Tensor:
        """
        Software model of ``quantize_weight`` followed by the on-chip
        IF4 / IF8 dequantize path. Returns the matrix in ``formats.output`` the hardware
        would emit -- ``code_table[byte] * |scale|`` per element -- using
        the same per-block absmax + snap-to-grid quantization rules.

        This is the software comparison reference for IF4 / IF8 correctness tests;
        no DRAM round-trip is needed. FP4 / FP8 lookup values and INT codes fit
        losslessly in either supported storage format. Input weights use
        ``formats.a`` and block scales use ``formats.scale``; multiplication
        rounds to ``formats.output``.

        ``data_type``: TYPE.IF4 or TYPE.IF8.
        ``int_variant``: True selects the INT path (round-and-clamp);
        False selects the FP path (snap to NVFP4 / FP8 E4M3FN grid).
        """
        formats = self._resolve_tensor_formats(formats)
        if data_type == TYPE.INT2:
            from quant_lib import quantize_int2, dequantize_int2
            ue_weight_bytes(weight.numel(), data_type)
            packed, scales = quantize_int2(weight, block_size=UE_VECTOR_SIZE, formats=formats)
            return dequantize_int2(packed, scales, *weight.shape,
                                  block_size=UE_VECTOR_SIZE, formats=formats).to(weight.device)
        assert data_type in (TYPE.IF4, TYPE.IF8), \
            f"data_type={data_type} must be one of TYPE.IF4, TYPE.IF8"
        assert weight.dim() == 2, "Weight must be 2D"
        assert weight.dtype == formats.a.dtype, f"Weight must use {formats.a.dtype}"

        matrix = weight.contiguous()
        matrix_flat = matrix.flatten()
        num_elements = matrix_flat.numel()
        num_blocks = (num_elements + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE

        if data_type == TYPE.IF4:
            max_val = torch.tensor(7.0 if int_variant else 6.0,
                                   dtype=formats.a.dtype, device=matrix.device)
            fp_values = torch.tensor(
                [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.0,
                  0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0],
                dtype=formats.a.dtype, device=matrix.device)
        else:  # TYPE.IF8
            max_val = torch.tensor(127.0 if int_variant else 448.0,
                                   dtype=formats.a.dtype, device=matrix.device)
            if not int_variant:
                fp8_values_t, _ = self._fp8_e4m3fn_value_code_table(matrix.device)

        out_flat = torch.zeros(num_elements, dtype=formats.output.dtype, device=matrix.device)
        for i in range(num_blocks):
            start = i * UE_VECTOR_SIZE
            end = min(start + UE_VECTOR_SIZE, num_elements)
            block = matrix_flat[start:end]
            max_abs = block.abs().max()
            if float(max_abs.item()) == 0.0:
                continue
            scale_bf16 = (max_abs / max_val).to(formats.scale.dtype)
            scaled = block / scale_bf16
            if data_type == TYPE.IF4 and not int_variant:
                distances = torch.abs(scaled.unsqueeze(-1) - fp_values.unsqueeze(0))
                dequant = fp_values[torch.argmin(distances, dim=-1)]
            elif data_type == TYPE.IF4 and int_variant:
                dequant = scaled.round().clamp(-8, 7).to(formats.a.dtype)
            elif data_type == TYPE.IF8 and int_variant:
                dequant = scaled.round().clamp(-128, 127).to(formats.a.dtype)
            else:  # IF8 + FP
                distances = torch.abs(scaled.to(torch.float32).unsqueeze(-1)
                                      - fp8_values_t.unsqueeze(0))
                dequant = fp8_values_t[torch.argmin(distances, dim=-1)].to(formats.a.dtype)
            out_flat[start:end] = (dequant.to(torch.float32)
                                   * float(scale_bf16.item())).to(formats.output.dtype)
        return out_flat.reshape(matrix.shape)

    @staticmethod
    def float_to_bf19(f: float) -> int:
        """Convert float to bf19 format"""
        # Convert float to bits
        bits = struct.unpack('I', struct.pack('f', f))[0]

        sign = (bits >> 31) & 0x1       # IEEE754 sign
        exp8 = (bits >> 23) & 0xFF      # IEEE754 biased exponent (0..255)
        frac23 = bits & 0x7FFFFF        # IEEE754 23-bit fraction

        exn, exp_field, frac10 = 0, 0, 0

        if exp8 == 0xFF:                          # Inf / NaN
            exn = 0x2 if frac23 == 0 else 0x3     # 10: Inf, 11: NaN
            exp_field = 0
            frac10 = 0 if frac23 == 0 else (frac23 >> 13)
        elif exp8 == 0 and frac23 == 0:           # ±0
            exn = 0x0                              # 00: zero
            exp_field = 0
            frac10 = 0
        else:                                      # normals and subnormals
            exn = 0x1                               # 01: "normal" class
            exp_field = exp8                        # store IEEE raw exponent directly
            frac10 = frac23 >> 13                   # top 10 bits (truncate)

        # Pack: [20:19] exn | [18] sign | [17:10] exp8 | [9:0] frac10
        bf19 = ((exn << 19) |
                (sign << 18) |
                ((exp_field & 0xFF) << 10) |
                (frac10 & 0x3FF))

        return bf19 & 0x1FFFFF  # 21-bit value

    def float_to_bf16(self, f: float) -> int:
        """Convert float to bf16 format (truncate lower 16 bits of mantissa)"""
        # Convert float to bits
        bits = struct.unpack('I', struct.pack('f', f))[0]
        # BF16 is simply the upper 16 bits of IEEE754 float32
        return (bits >> 16) & 0xFFFF

    @staticmethod
    def bf19_to_float(bf19: int) -> float:
        """Convert bf19 to float (simplified)"""
        # Extract fields from bf19 format
        exn = (bf19 >> 19) & 0x3
        sign = (bf19 >> 18) & 0x1
        exp = (bf19 >> 10) & 0xFF
        frac = bf19 & 0x3FF

        # Simplified conversion - for full implementation see C code
        # This is a placeholder that approximates the value
        if exn == 0x0:  # Zero
            return 0.0 if sign == 0 else -0.0
        elif exn == 0x2:  # Inf
            return float('inf') if sign == 0 else float('-inf')
        elif exn == 0x3:  # NaN
            return float('nan')
        else:  # Normal
            # Approximate conversion (simplified)
            # In real implementation, this would properly reconstruct the float
            return float(exp) * (1.0 + frac / 1024.0) * (-1 if sign else 1)


def check_isa_jumps(
    instructions: list,
    base_addr: int,
    name: str = "",
    icache_size: int = 512,
) -> list:
    """Static checker for ISA JUMP instructions in a captured instruction buffer.

    Enforces two hardware constraints:
      1. Absolute jump targets (ABSOLUTE / JNZ / JZ) must be 64-byte (2-instruction) aligned.
      2. Relative backward jumps (RELATIVE / RELA_JNZ / RELA_JZ) must be within ``icache_size``
         instructions of the most recent unconditional absolute jump anchor.  The i-cache is
         reloaded when an unconditional absolute jump fires; any relative jump whose backward
         offset exceeds that distance would under-run the cache and fetch stale instructions.

    Args:
        instructions: list of ``Instructions`` objects (the capture buffer).
        base_addr:    DRAM byte address of ``instructions[0]``.  Must be 64-byte aligned.
        name:         Label prepended to every issue string.
        icache_size:  Hardware i-cache depth in instructions (default 512 = 16 KB / 32 B).

    Returns:
        List of issue strings.  Empty list means all checks passed.
    """
    INST_BYTES = 32
    ALIGN_BYTES = 64          # 2 instructions per 512-bit DRAM fetch
    ABS_MODES = {JUMP_MODE_ABSOLUTE, JUMP_MODE_JNZ, JUMP_MODE_JZ}
    REL_MODES = {JUMP_MODE_RELATIVE, JUMP_MODE_RELA_JNZ, JUMP_MODE_RELA_JZ}

    issues = []
    prefix = f"[{name}] " if name else ""

    # Index (in buffer) of the first instruction of the current i-cache window.
    # Updated whenever an unconditional absolute jump fires; None means unknown
    # (no anchor seen yet, or last anchor was outside this buffer).
    anchor_target_idx = None

    for i, inst in enumerate(instructions):
        w = inst.words
        inst_type = _inst_desc_bits(w, 8, 11)
        if inst_type != INSTRUCTION_JUMP:
            continue

        jump_mode     = _inst_desc_bits(w, 32, 35)
        # immediate_value occupies bits [85:54] of the 256-bit descriptor (must match
        # ue_isa_descriptor's encoding and queue_state_module.sv line 302
        # `inst_immediate_value = inst_descriptor[85:54]`):
        #   bits [63:54] → word[1] bits [31:22]  (10 bits, imm[9:0])
        #   bits [85:64] → word[2] bits [21:0]   (22 bits, imm[31:10])
        # (The old [82:51] window read 3 low bits of the `rst` field, scaling every
        #  relative backward offset by 8 and mis-locating absolute targets.)
        immediate     = (_inst_desc_bits(w, 54, 63)) | (_inst_desc_bits(w, 64, 85) << 10)
        inst_addr     = base_addr + i * INST_BYTES
        tag           = f"{prefix}inst[{i}] @ 0x{inst_addr:X}"

        if jump_mode in ABS_MODES:
            target_byte = immediate << 3
            # --- Concern 1: 64-byte alignment ---
            if target_byte % ALIGN_BYTES != 0:
                issues.append(
                    f"{tag}: ABS JUMP (mode={jump_mode}) target 0x{target_byte:X} "
                    f"is NOT 64-byte aligned (mod64={target_byte % ALIGN_BYTES})"
                )
            # Update i-cache anchor for unconditional absolute jumps only.
            # Conditional jumps (JNZ/JZ) may or may not fire; tracking them as
            # definitive anchors would give false safety for the non-firing path.
            if jump_mode == JUMP_MODE_ABSOLUTE:
                target_buf_idx = (target_byte - base_addr) // INST_BYTES
                if 0 <= target_buf_idx < len(instructions):
                    anchor_target_idx = target_buf_idx
                else:
                    # Jump exits this buffer (e.g. preamble → main binary).
                    # Relative jumps after this point are in the new region.
                    anchor_target_idx = None

        elif jump_mode in REL_MODES:
            backward = immediate  # instruction slots to step back
            # --- Concern 2a: within hardware immediate field limit ---
            if backward > icache_size:
                issues.append(
                    f"{tag}: REL JUMP (mode={jump_mode}) backward={backward} "
                    f"exceeds i-cache size {icache_size}"
                )
            # --- Concern 2b: must have a known unconditional anchor ---
            if anchor_target_idx is None:
                issues.append(
                    f"{tag}: REL JUMP (mode={jump_mode}) backward={backward} "
                    f"with NO preceding unconditional absolute anchor in this buffer"
                )
            else:
                # cache_pos: 0-based index of this instruction within the current window.
                cache_pos = i - anchor_target_idx
                # The RTL applies "ptr -= immediate" to the post-increment PC (already incremented
                # in STATE_FETCH), so the landing position is: cache_pos + 1 - backward.
                # Two constraints must hold:
                #   (a) this instruction itself is within the loaded i-cache window
                #   (b) the landing position is >= 0 (no under-run; hardware saturates at 0 but
                #       we require the emitter to compute the exact offset, not rely on saturation)
                if cache_pos >= icache_size:
                    issues.append(
                        f"{tag}: REL JUMP (mode={jump_mode}) backward={backward} "
                        f"— instruction is {cache_pos} slots from anchor[{anchor_target_idx}], "
                        f"OUTSIDE i-cache window ({icache_size} slots)"
                    )
                elif backward > cache_pos + 1:
                    issues.append(
                        f"{tag}: REL JUMP (mode={jump_mode}) backward={backward} "
                        f"would under-run cache (cache_pos={cache_pos}, "
                        f"landing at {cache_pos + 1 - backward}, expected >= 0)"
                    )

    return issues


# ---------------------------------------------------------------------------
# CONV2D / MAXPOOL host-side packing helpers.
#
# Data-layout twins of the geometry contract used by UnifiedEngine.conv2d_core /
# maxpool2d_core (Vivado/doc/convolution_architecture.md): channels-in-lanes
# activation map with a host-materialised halo, [pixel][oc][tap] weight
# stream, per-block scale stream, per-OC bias stream, and the
# pixel-major/oc-innermost result order of the dot-style writeback.
# ---------------------------------------------------------------------------

# Output: [out_h][out_w][oc rounded up to UE_VECTOR_SIZE] bf16. Thresholds are from conv_strategy_bench.
CONV_STRATEGIES = ("native", "naive", "wino")
_CONV_WB_LINES = 0x300


def _up(n, m):
    return (n + m - 1) // m * m


class _ConvMap:
    def __init__(self, H, W, C, hh, hw, addr):
        self.C, self.hh, self.hw, self.addr, self.pb, self.Wp = C, hh, hw, addr, C * 2, W + 2 * hw
        self.pitch = self.Wp * self.pb

    def pix(self, y, x):
        return self.addr + ((y + self.hh) * self.Wp + x + self.hw) * self.pb


class ConvGeom:
    def __init__(self, *, c_in, in_h, in_w, kernel_h, kernel_w, stride_s, pad, oc_count, pad_h=None, dilation=1,
                 **_):
        self.c_in, self.H, self.W, self.kh, self.kw, self.s, self.d, self.oc = (
            c_in, in_h, in_w, kernel_h, kernel_w, stride_s, dilation, oc_count)
        self.pw, self.ph = pad, pad if pad_h is None else pad_h
        self.Ci, self.Co = _up(c_in, UE_VECTOR_SIZE), _up(oc_count, UE_VECTOR_SIZE)
        self.Hout = (in_h + 2 * self.ph - dilation * (kernel_h - 1) - 1) // stride_s + 1
        self.Wout = (in_w + 2 * self.pw - dilation * (kernel_w - 1) - 1) // stride_s + 1
        self.wino, self.wino_why = None, None
        n = -(-kernel_w // 3)
        if kernel_h == kernel_w == 1:
            self.wino_why = "1x1"
        elif stride_s != 1:
            self.wino_why = f"stride {stride_s}"
        elif kernel_h == 1:
            self.wino = dict(dim=1, gs=dilation, nph=1, npw=n) if 2 * n < kernel_w and not self.ph else None
            self.wino_why = None if self.wino else f"1x{kernel_w} gains nothing from F(2,3)"
        elif kernel_w == 1:
            self.wino_why = f"{kernel_h}x1 kernel"
        else:
            m = -(-kernel_h // 3)
            self.wino = dict(dim=2, gs=dilation, nph=m, npw=n) if 4 * m * n < kernel_h * kernel_w else None
            self.wino_why = None if self.wino else f"{kernel_h}x{kernel_w} gains nothing from F(2x2,3x3)"

    def __str__(self):
        return f"{self.kh}x{self.kw} s{self.s} d{self.d} {self.H}x{self.W} {self.c_in}->{self.oc}"


def _conv_wino_chunk(tw, ci, co):
    return next((t for t in range(tw, 0, -1) if 18 * _up(t * co * 2, UE_ROW_BYTES) <= URAM_BANK_BYTES
                 and 12 * _up((t + 1) * ci * 2, UE_ROW_BYTES) <= URAM_BANK_BYTES), None)


def _conv_native_mode(g, dt=None):
    """(gather, ct, occ) for the walker, or why it cannot run g."""
    if g.kh > 15 or g.kw > 15:
        return f"kernel {g.kh}x{g.kw} > 15"
    q = dt in (TYPE.IF8, TYPE.IF4)
    limit, bpb = ((SCALE_BRAM_ELEMENTS, ue_weight_bytes(UE_VECTOR_SIZE, dt))
                  if q else (URAM_ROWS, UE_ROW_BYTES))
    ct, chunks = g.Ci // UE_VECTOR_SIZE, -(-g.kh * g.kw * g.c_in // UE_VECTOR_SIZE)
    gather = (not q and g.c_in <= 255 and g.kh * g.kw * g.c_in <= 4 * UE_VECTOR_SIZE
              and max(g.kh * g.kw * ((g.c_in + 3) // 4), g.Co * chunks) < g.Co * g.kh * g.kw * ct)
    if g.d * ((g.kw - 1) * g.d + 1) * ct > 0xFFF:
        return "row-stride register > 4095"
    blocks = chunks if gather else g.kh * g.kw * ct
    # OC chunks use whole vector groups or supported partial strips (64 / 32 / 16).
    for n in range(min(g.Co, limit // blocks), 0, -1):
        if g.Co % n or not (n % UE_VECTOR_SIZE == 0 or n in (64, 32, 16)) or n * blocks * bpb > URAM_BANK_BYTES:
            continue
        try:
            occ = plan_conv2d_layer_tiles(
                c_in=g.c_in if gather else g.Ci, oc_count=n, in_h=g.d * (g.kh - 1) + 1, in_w=g.d * (g.kw - 1) + 1,
                kernel_h=g.kh, kernel_w=g.kw, stride_s=g.s, pad=0, pad_h=0, dilation=g.d, gather=gather,
                bias_enabled=True, weight_block_limit=limit, wb_uram_addr=_CONV_WB_LINES)[2]
        except AssertionError:
            continue
        if occ == n:
            return gather, ct, n
    return "no walker oc chunk fits"


def _conv_naive_c(g):
    """Use half-vector pixels for small-C, even-tap kernels, keeping im2col K vector aligned."""
    half = UE_VECTOR_SIZE // 2
    return half if g.c_in <= half and g.kh * g.kw % 2 == 0 else g.Ci


def _conv_why(g, strategy, data_type):
    q = data_type not in (None, TYPE.FLOAT16)
    if q and data_type not in (TYPE.IF8, TYPE.IF4):
        return f"weight type {data_type} (router takes FLOAT16, IF8, IF4)"
    if strategy == "native":
        m = _conv_native_mode(g, data_type)
        return m if isinstance(m, str) else None
    if strategy == "naive":
        kmax = SCALE_BRAM_ELEMENTS if q else (ue_dot_z_rows() // 16) * UE_VECTOR_SIZE
        return f"K > {kmax}" if g.kh * g.kw * _conv_naive_c(g) > kmax else None
    if strategy == "wino":
        if q:
            return "Winograd needs bf16 weights (it multiplies by transformed kernel planes, not the quantized weights)"
        if g.wino is None:
            return g.wino_why
        return None if _conv_wino_chunk(1, g.Ci, g.Co) else "one tile column does not fit SRAM"
    return f"unknown strategy {strategy!r}, choose from {CONV_STRATEGIES}"


def conv_strategy(g, data_type=None, strategy=None):
    """The strategy conv2d_auto runs for ConvGeom g. Given: checked, ValueError with the reason if it cannot run.
    None: the default rule (within 5% of the best lowering on 344 of 367 measured convs), falling back to the
    next strategy that can run g."""
    if strategy is not None:
        why = _conv_why(g, strategy, data_type)
        if why:
            raise ValueError(f"conv strategy {strategy!r} cannot run {g}: {why}")
        return strategy
    if data_type not in (None, TYPE.FLOAT16):
        pick = "native"
    elif g.kh == g.kw == g.s > 1 and g.ph == g.pw == 0:
        pick = "naive" if g.kh * g.kw * g.c_in >= 512 else "native"
    elif g.wino and min(g.c_in, g.oc) >= (256 if g.H == 1 and g.kh == 1 else 128):
        pick = "wino"
    else:
        pick = "native"
    for s in (pick, "native", "naive", "wino"):
        if _conv_why(g, s, data_type) is None:
            return s
    raise ValueError(f"no conv strategy can run {g}")


def _conv_upload(ue, data):
    if isinstance(data, torch.Tensor):
        data = tensor_le_bytes(data.to(torch.bfloat16).contiguous())
    addr = ue.allocate_params_dram(_up(len(data), UE_ROW_BYTES), align_bytes=UE_ROW_BYTES)
    for off in range(0, len(data), 1 << 20):
        n = min(1 << 20, len(data) - off)
        ue.dma_write(DMA_DEVICE_H2C, addr + off, data[off:off + n], n)
    return addr


def _conv_quantize(w2d, dt):
    """Vector-aligned float rows -> (codes bytes, scales bytes), one MixMSE scale per vector."""
    import quant_lib
    return (quant_lib.quantize_if8 if dt == TYPE.IF8 else quant_lib.quantize_if4)(w2d, block_size=UE_VECTOR_SIZE, int_variant=None)


def _conv_prepare(ue, g, strategy, weight, bias, dt=None):
    w = weight.detach().float().cpu()
    b = torch.zeros(g.Co)
    if bias is not None:
        b[:g.oc] = bias.detach().float().cpu()
    q = dt in (TYPE.IF8, TYPE.IF4)
    P = {"s": strategy, "dt": dt if q else TYPE.FLOAT16}
    if strategy == "native":
        gather, ct, occ = _conv_native_mode(g, dt)
        src = torch.zeros(g.Co, g.c_in if gather else g.Ci, g.kh, g.kw)
        src[:g.oc, :g.c_in] = w
        scales = None
        if q:                                                      # one vector block per [oc][ky][kx][ct]
            rows = src.view(g.Co, ct, UE_VECTOR_SIZE, g.kh, g.kw).permute(0, 3, 4, 1, 2).reshape(-1, UE_VECTOR_SIZE)
            data, sc = _conv_quantize(rows, dt)
            codes = torch.frombuffer(bytearray(data), dtype=torch.uint8)
            if dt == TYPE.IF4:                                     # low nibble first
                codes = torch.stack((codes & 0xF, codes >> 4), -1)
            src = (codes.reshape(g.Co, g.kh, g.kw, ct, UE_VECTOR_SIZE).permute(0, 3, 4, 1, 2).reshape(g.Co, g.Ci, g.kh, g.kw))
            scales = tensor_from_le_bytes(sc, torch.bfloat16).view(g.Co, g.kh * g.kw * ct)
        pack = conv2d_pack_weight_stream_gather if gather else conv2d_pack_weight_stream
        P.update(gather=gather, ct=ct, occ=occ, chunks=[
            (o, _conv_upload(ue, pack(src[o:o + occ], 1, 1, P["dt"]).numpy().tobytes()),
             _conv_upload(ue, tensor_le_bytes(conv2d_pack_bias_stream(b[o:o + occ].to(torch.bfloat16), 1, 1))),
             None if scales is None else _conv_upload(ue, tensor_le_bytes(conv2d_pack_scale_stream(
                 scales[o:o + occ], occ, g.kh * g.kw * ct, 1, 1).contiguous())))
            for o in range(0, g.Co, occ)])
    elif strategy == "naive":
        cd = _conv_naive_c(g)
        wd = torch.zeros(g.Co, g.kh, g.kw, cd)
        wd[:g.oc, :, :, :g.c_in] = w.permute(0, 2, 3, 1)
        wd = wd.reshape(g.Co, -1)
        if q:
            data, sc = _conv_quantize(wd, dt)
            P.update(scales=_conv_upload(ue, sc))
        P.update(K=g.kh * g.kw * cd, cd=cd, w=_conv_upload(ue, data if q else wd), b=_conv_upload(ue, b))
    else:
        wp, G = g.wino, torch.tensor([[1., 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]])
        gk = torch.zeros(g.Co, g.Ci, 3 * wp["nph"], 3 * wp["npw"])
        gk[:g.oc, :g.c_in, :g.kh, :g.kw] = w
        sg = lambda i: -1.0 if i == 2 else 1.0                       # plane 2 is stored negated (D2 = d1 - d2)
        us = []
        for a in range(wp["nph"]):
            for c in range(wp["npw"]):
                piece = gk[:, :, 3 * a:3 * a + 3, 3 * c:3 * c + 3]
                if wp["dim"] == 2:
                    U = torch.einsum("ik,ockl,jl->ocij", G, piece, G)
                    us.append([_conv_upload(ue, sg(r) * sg(q) * U[:, :, r, q]) for r in range(4) for q in range(4)])
                else:
                    U = torch.einsum("ik,ock->oci", G, piece[:, :, 0])
                    us.append([_conv_upload(ue, sg(q) * U[:, :, q]) for q in range(4)])
        P.update(us=us, b=_conv_upload(ue, b), identity=_conv_upload(ue, torch.eye(UE_VECTOR_SIZE)))
    return P


def _conv_scopy(e, src, dst, count, chunk, src_jump=0, dst_jump=0):
    src_jump, dst_jump = (0 if src_jump == chunk else src_jump), (0 if dst_jump == chunk else dst_jump)
    stage_bytes = min(4000, URAM_NEAR_FULL_ADDR) * UE_ROW_BYTES
    for i0 in range(0, count, max(1, stage_bytes // chunk)):
        n = min(max(1, stage_bytes // chunk), count - i0)
        e.accelerator_memory_to_sram(src + i0 * (src_jump or chunk), 0, n * chunk // 2,
                                     stride_bytes_per_chunk=chunk if src_jump else 0, stride_jump_bytes=src_jump)
        e.sram_to_accelerator_memory(0, dst + i0 * (dst_jump or chunk), n * chunk // 2,
                                     stride_bytes_per_chunk=chunk if dst_jump else 0, stride_jump_bytes=dst_jump)


def _conv_emit_native(e, P, g, X, Y, band, act, scratch, scratch_bytes, gM):
    ra, rb, ca, cb = band
    gather, ct, occ, s, d = P["gather"], P["ct"], P["occ"], g.s, g.d
    _, _, _, tiles = plan_conv2d_layer_tiles(
        c_in=g.c_in if gather else g.Ci, oc_count=occ, in_h=(rb - ra - 1) * s + (g.kh - 1) * d + 1,
        in_w=(cb - ca - 1) * s + (g.kw - 1) * d + 1, kernel_h=g.kh, kernel_w=g.kw, stride_s=s, pad=0, pad_h=0,
        dilation=d, gather=gather, bias_enabled=True,
        weight_block_limit=URAM_ROWS if P["dt"] == TYPE.FLOAT16 else SCALE_BRAM_ELEMENTS, wb_uram_addr=_CONV_WB_LINES)
    mode, la, lb = _conv_fused_lalu(act == "relu", act == "silu", act == "gelu")
    wb, ob = _CONV_WB_LINES * UE_ROW_BYTES, occ * 2
    for oc0, w_addr, b_addr, s_addr in P["chunks"]:
        for start, stop, *_ in conv2d_tile_geometry_groups(tiles):
            if s_addr is not None:
                e.accelerator_memory_to_scale_sram(s_addr, occ * g.kh * g.kw * ct)
            e.accelerator_memory_to_bias_sram(b_addr, occ)
            for tile in tiles[start:stop]:
                oy, ox, th, tw, y0, x0, wh, ww = (int(v) for v in tile)
                a, row = X.pix(ra * s - g.ph + y0, ca * s - g.pw + x0), ww * X.pb
                if row == X.pitch or wh == 1:
                    e.accelerator_memory_to_sram(a, 0, wh * row // 2)
                else:
                    e.accelerator_memory_to_sram(a, 0, wh * row // 2, stride_bytes_per_chunk=row,
                                                 stride_jump_bytes=X.pitch)
                e.start_queue_for_conv2d_operation(
                    act_sram_start_addr=0, output_sram_wb_addr=wb, weights_dram_addr=w_addr, kernel_w=g.kw,
                    kernel_h=g.kh, ct=ct, oc_count=occ, out_w=tw, out_h=th, w_pad=ww, stride_s=s,
                    data_type=P["dt"], bias_enable=True, lalu_mode=mode, lalu_a=la, lalu_b=lb, dilation=d,
                    gather=gather, c_in=g.c_in if gather else g.Ci, weight_reuse=True)
                dst = lambda r: Y.pix(ra + oy + r, ca + ox) + oc0 * 2
                if ob == Y.pb and (th == 1 or tw * Y.pb == Y.pitch):
                    e.sram_to_accelerator_memory(wb, dst(0), th * tw * ob // 2)
                elif ob == Y.pb:
                    e.sram_to_accelerator_memory(wb, dst(0), th * tw * ob // 2, stride_bytes_per_chunk=tw * ob,
                                                 stride_jump_bytes=Y.pitch)
                else:
                    if th > 1 and (tw * ob) % UE_ROW_BYTES:                     # rows off SRAM lines: bounce via DRAM
                        e.sram_to_accelerator_memory(wb, scratch, _up(th * tw * ob, UE_ROW_BYTES) // 2)
                    for r in range(th):
                        src = wb + r * tw * ob
                        if th > 1 and (tw * ob) % UE_ROW_BYTES:
                            e.accelerator_memory_to_sram(scratch + r * tw * ob, 0, tw * ob // 2)
                            src = 0
                        e.sram_to_accelerator_memory(src, dst(r), tw * ob // 2, stride_bytes_per_chunk=ob,
                                                     stride_jump_bytes=Y.pb)


def _conv_emit_naive(e, P, g, X, Y, band, act, scratch, scratch_bytes, gM):
    ra, rb, ca, cb = band
    nc, K, s, d, cd = cb - ca, P["K"], g.s, g.d, P["cd"]
    pointwise = g.kh == g.kw == 1 and s == 1
    if cd != g.Ci:                                                    # band rows -> half-vector pixels in scratch
        y0, y1 = ra * s - g.ph, (rb - 1) * s + (g.kh - 1) * d - g.ph + 1
        npx = (y1 - y0) * X.Wp
        _conv_scopy(e, X.pix(y0, -g.pw), scratch, npx, cd * 2, src_jump=X.pb)
        X = _ConvMap(0, g.W, cd, 0, g.pw, scratch - y0 * X.Wp * cd * 2)
        used = _up(npx * cd * 2, UE_ROW_BYTES)
        scratch, scratch_bytes = scratch + used, scratch_bytes - used
    xc = min(nc, max(1, scratch_bytes // (K * 2)))                    # columns per im2col row that fit scratch
    multi = xc == nc and ca == 0 and cb == g.Wout and (not pointwise or g.ph == g.pw == 0)
    rc = max(1, min(rb - ra, scratch_bytes // (nc * K * 2))) if multi else 1
    for c0 in range(ra, rb, rc):
        n = min(rc, rb - c0)
        for x0 in range(ca, cb, xc):
            m = min(xc, cb - x0)
            for r in range(0 if pointwise else n):
                for ky in range(g.kh):
                    iy = (c0 + r) * s + ky * d - g.ph
                    for kx in ([0] if d == 1 else range(g.kw)):
                        _conv_scopy(e, X.pix(iy, x0 * s + kx * d - g.pw), scratch + (r * m * K + (ky * g.kw + kx)
                                    * X.C) * 2, m, (g.kw if d == 1 else 1) * X.pb, src_jump=s * X.pb, dst_jump=K * 2)
            mm = dict(M=n * m, K=K, N=g.Co, A_DRAM_ADDR=X.pix(c0 - g.ph, x0 - g.pw) if pointwise else scratch,
                      B_DRAM_ADDR=P["w"], OUTPUT_DRAM_ADDR=Y.pix(c0, x0), C_DRAM_ADDR=P["b"], bias_mode="broadcast_N",
                      clamp_enable=act == "relu", clamp_min=0.0, clamp_max=float("inf"), silu_enable=act == "silu",
                      gelu_enable=act == "gelu")
            if "scales" in P:
                e.quantized_matmat_core(SCALE_DRAM_ADDR=P["scales"], data_type=P["dt"], **mm)
            else:
                e.generate_instruction_add_set(gM, n * m)
                e.matmat_mul_core(gpr_M_reg=gM, **mm)


def _conv_emit_wino(e, P, g, X, Y, band, act, scratch, scratch_bytes, gM):
    """F(2x2,3x3) / F(2,3): transforms as SRAM add/subs (A-bank op B-bank), matmuls with K = Cin."""
    gs, dim, nph, npw = (g.wino[k] for k in ("gs", "dim", "nph", "npw"))
    Ci, Co, step = g.Ci, g.Co, 2 * g.wino["gs"]
    ra, rb, ca, cb = band
    assert ca % step == 0 and (dim == 1 or ra % step == 0), f"Winograd band must start on a multiple of {step}"
    ta, tb = (ra // step, -(-rb // step)) if dim == 2 else (ra, rb)
    xa, xb = ca // step, -(-cb // step)
    twe, npl, nout = xb - xa, (16 if dim == 2 else 4), (4 if dim == 2 else 2)
    per_tile = npl * (Ci + Co) * 2
    if twe * per_tile > scratch_bytes:                                # D + M planes too wide: column groups
        tw_g = max(1, scratch_bytes // per_tile)
        for x in range(xa, xb, tw_g):
            _conv_emit_wino(e, P, g, X, Y, (ra, rb, x * step, min((x + tw_g) * step, cb)), act, scratch,
                            scratch_bytes, gM)
        return
    twc = _conv_wino_chunk(twe, Ci, Co)
    tg = max(1, min(tb - ta, scratch_bytes // (npl * twe * (Ci + Co) * 2)))
    D = [scratch + p * tg * twe * Ci * 2 for p in range(npl)]
    Mx = [scratch + npl * tg * twe * Ci * 2 + p * tg * twe * Co * 2 for p in range(npl)]
    A0, B0 = 0, URAM_B_BASE
    add, sub = e.eltwise_add_core, e.eltwise_sub_core
    sz, Po = _up((twc + 1) * X.pb, UE_ROW_BYTES), _up(twc * Co * 2, UE_ROW_BYTES)
    chunks = [(c0, min(twc, xb - c0)) for c0 in range(xa, xb, twc)]
    col0 = lambda c0, par, b, gb: gs * (2 * c0 + par + 3 * b) + gb - g.pw
    load = lambda iy, c0, par, b, gb, dst, ne: e.accelerator_memory_to_sram(
        X.pix(iy, col0(c0, par, b, gb)), dst, ne, stride_bytes_per_chunk=X.pb, stride_jump_bytes=2 * gs * X.pb)
    for ga in (range(gs) if dim == 2 else (0,)):
        for gb in range(gs):
            for g0 in range(ta, tb, tg):
                g1 = min(g0 + tg, tb)
                nt = (g1 - g0) * twe
                for pi, (a, b) in enumerate((a, b) for a in range(nph) for b in range(npw)):
                    for ty in range(g0, g1):
                        for c0, n in chunks:
                            off, ne, nel = (ty - g0) * twe + c0 - xa, (n + 1) * Ci, n * Ci
                            if dim == 2:                                # rows: D0-D2, D1+D2, D1-D2, D1-D3
                                DS = lambda r, p: (A0 if r < 2 else B0) + ((r % 2) * 2 + p) * sz
                                TA = lambda k, p: A0 + (4 + k * 2 + p) * sz
                                TB = lambda k, p: B0 + (4 + k * 2 + p) * sz
                                for r in range(4):
                                    for p in (0, 1):
                                        load(gs * (2 * ty + r + 3 * a) + ga - g.ph, c0, p, b, gb, DS(r, p), ne)
                                for T in (TA, TB):
                                    for p in (0, 1):
                                        sub(DS(0, p), DS(2, p), T(0, p), ne)
                                        add(DS(1, p), DS(2, p), T(1, p), ne)
                                        sub(DS(1, p), DS(2, p), T(2, p), ne)
                                        sub(DS(1, p), DS(3, p), T(3, p), ne)
                                rows, Vs = [(TA(k, 0), TA(k, 1), TB(k, 0), TB(k, 1), 4 * k) for k in range(4)], \
                                    [A0 + q * sz for q in range(4)]
                            else:
                                for dst, p in ((A0, 0), (A0 + sz, 1), (B0, 0), (B0 + sz, 1)):
                                    load(ty - g.ph, c0, p, b, gb, dst, ne)
                                rows, Vs = [(A0, A0 + sz, B0, B0 + sz, 0)], [A0 + (2 + q) * sz for q in range(4)]
                            for ae, ao, be, bo, p0 in rows:             # cols: d0-d2, d1+d2, d1-d2, d1-d3
                                sub(ae, be + X.pb, Vs[0], nel)
                                add(ao, be + X.pb, Vs[1], nel)
                                sub(ao, be + X.pb, Vs[2], nel)
                                sub(ao, bo + X.pb, Vs[3], nel)
                                for q in range(4):
                                    e.sram_to_accelerator_memory(Vs[q], D[p0 + q] + off * Ci * 2, nel)
                    for xi in range(npl):                               # pieces after the first accumulate
                        e.generate_instruction_add_set(gM, nt)
                        kw_ = (dict(C_DRAM_ADDR=Mx[xi], bias_mode="full_matrix") if pi else
                               dict(C_DRAM_ADDR=P["b"], bias_mode="broadcast_N") if xi == (5 if dim == 2 else 1)
                               else {})
                        e.matmat_mul_core(M=nt, K=Ci, N=Co, A_DRAM_ADDR=D[xi], B_DRAM_ADDR=P["us"][pi][xi],
                                          OUTPUT_DRAM_ADDR=Mx[xi], gpr_M_reg=gM, **kw_)
                for ty in range(g0, g1):                                # outputs: y0 = M0+M1+M2, y1 = M1-M2-M3
                    for c0, n in chunks:
                        off, nel = (ty - g0) * twe + c0 - xa, n * Co
                        if dim == 2:
                            idx = {0: 0, 2: 1, 3: 2}
                            Ms = lambda r, c: A0 + c * Po if r == 1 else B0 + (idx[r] * 4 + c) * Po
                            Ss = lambda i, c: A0 + (4 + i) * Po if c == 1 else B0 + (12 + i * 3 + idx[c]) * Po
                            T0, T1, Ys = A0 + 6 * Po, A0 + 7 * Po, (lambda k: A0 + (8 + k) * Po)
                            for r in range(4):
                                for c in range(4):
                                    e.accelerator_memory_to_sram(Mx[r * 4 + c] + off * Co * 2, Ms(r, c), nel)
                            for c in range(4):
                                add(Ms(1, c), Ms(2, c), T0, nel)
                                add(T0, Ms(0, c), Ss(0, c), nel)
                                sub(Ms(1, c), Ms(2, c), T1, nel)
                                sub(T1, Ms(3, c), Ss(1, c), nel)
                            for i in range(2):
                                add(Ss(i, 1), Ss(i, 2), T0, nel)
                                add(T0, Ss(i, 0), Ys(2 * i), nel)
                                sub(Ss(i, 1), Ss(i, 2), T1, nel)
                                sub(T1, Ss(i, 3), Ys(2 * i + 1), nel)
                        else:
                            M1, M0, M2, M3, T0, T1 = A0, B0, B0 + Po, B0 + 2 * Po, A0 + Po, A0 + 2 * Po
                            Ys = lambda k: A0 + (3 + k) * Po
                            for p, dst in ((1, M1), (0, M0), (2, M2), (3, M3)):
                                e.accelerator_memory_to_sram(Mx[p] + off * Co * 2, dst, nel)
                            add(M1, M2, T0, nel)
                            add(T0, M0, Ys(0), nel)
                            sub(M1, M2, T1, nel)
                            sub(T1, M3, Ys(1), nel)
                        for k in range(nout):
                            e.sram_to_accelerator_memory(Ys(k), Mx[k] + off * Co * 2, nel)
                if act:
                    for yp in Mx[:nout]:
                        e.generate_instruction_add_set(gM, nt * Co // UE_VECTOR_SIZE)
                        e.activation_core(M=nt * Co // UE_VECTOR_SIZE, N=UE_VECTOR_SIZE, A_DRAM_ADDR=yp, OUTPUT_DRAM_ADDR=yp,
                                          IDENTITY_DRAM_ADDR=P["identity"], activation="clamp" if act == "relu" else act,
                                          gpr_M_reg=gM)
                for k in range(nout):                                   # scatter valid outputs only
                    i, j = (k // 2, k % 2) if dim == 2 else (0, k)
                    x0 = gs * (2 * xa + j) + gb
                    cnt = min(twe, max(0, -(-(g.Wout - x0) // step)))
                    for ty in range(g0, g1):
                        oy = gs * (2 * ty + i) + ga if dim == 2 else ty
                        if cnt and oy < g.Hout:
                            _conv_scopy(e, Mx[k] + (ty - g0) * twe * Co * 2, Y.pix(oy, x0), cnt, Co * 2,
                                        dst_jump=step * Y.pb)


def conv2d_pack_activation_map(x: torch.Tensor, pad: int, pad_value: float = 0.0,
                               pad_h: Optional[int] = None) -> torch.Tensor:
    """Pack a (C, H, W) tensor into the padded channels-in-lanes URAM map.

    Returns a ((H+2p_h)*(W+2p)*CT, UE_VECTOR_SIZE) bf16 tensor, one row per URAM line:
    line((r, c), ct) holds channels [ct*N, (ct+1)*N) of pixel (r, c), N=UE_VECTOR_SIZE, ct
    inner. The halo ring (and any unused lanes past C) is filled with
    ``pad_value``: 0.0 for conv (matches torch's zero padding), -inf for
    max-pool (0xFF80 never wins the compare). ``pad_h`` overrides the H-axis
    padding (defaults to ``pad``; Conv1d maps pack a (C, 1, T) tensor with
    ``pad_h=0``).
    """
    assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
    dtype = torch.float16 if x.dtype == torch.float16 else torch.bfloat16
    C, H, W = x.shape
    if pad_h is None:
        pad_h = pad
    ct = (C + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    h_pad, w_pad = H + 2 * pad_h, W + 2 * pad
    m = torch.full((h_pad, w_pad, ct * UE_VECTOR_SIZE), pad_value, dtype=dtype)
    m[pad_h:pad_h + H, pad:pad + W, :C] = x.permute(1, 2, 0).to(dtype)
    return m.reshape(h_pad * w_pad * ct, UE_VECTOR_SIZE).contiguous()


def conv2d_tile_geometry_groups(tiles):
    """Return contiguous exact-tile geometry groups.

    Each result tuple is ``(start, stop, th, tw, win_h, win_w)`` and indexes
    the original ``tiles`` sequence.  The planner deliberately orders its
    interior, right, bottom, and corner partitions this way so activation and
    result buffers can stay single contiguous DMA regions while a resident
    program switches geometry with ordered CONFIG instructions.  Rejecting a
    geometry that reappears later prevents the compiler and direct-bin runtime
    from silently disagreeing about offsets.
    """
    assert tiles, "at least one convolution tile is required"
    groups = []
    seen = set()
    start = 0
    first = tiles[0]
    assert len(first) >= 8, f"invalid convolution tile {first!r}"
    key = tuple(int(first[index]) for index in (2, 3, 6, 7))
    assert all(value > 0 for value in key), f"invalid tile geometry {key!r}"
    seen.add(key)
    for index, tile in enumerate(tiles[1:], 1):
        assert len(tile) >= 8, f"invalid convolution tile {tile!r}"
        next_key = tuple(int(tile[field]) for field in (2, 3, 6, 7))
        assert all(value > 0 for value in next_key), \
            f"invalid tile geometry {next_key!r}"
        if next_key == key:
            continue
        assert next_key not in seen, \
            f"tile geometry {next_key!r} is not one contiguous group"
        groups.append((start, index, *key))
        start, key = index, next_key
        seen.add(key)
    groups.append((start, len(tiles), *key))
    assert len(groups) <= 4, \
        f"exact convolution tiling needs at most four geometries, got {len(groups)}"
    return groups


def conv2d_tiled_dram_layout(tiles, ct: int, oc_chunk: int):
    """Describe the shared compiler/runtime staging layout for exact tiles.

    Returns ``(groups, activation_bytes, output_bytes_per_oc_chunk)``.  Each
    group extends :func:`conv2d_tile_geometry_groups` with
    ``(act_offset, act_bytes_per_tile, out_offset, out_bytes_per_tile,
    result_lines_per_tile)``.  All sizes and offsets are whole UE_ROW_BYTES lines,
    hence also satisfy the allocator's 64-byte address alignment.
    """
    assert ct > 0 and oc_chunk > 0
    layout = []
    act_offset = 0
    out_offset = 0
    for start, stop, th, tw, win_h, win_w in \
            conv2d_tile_geometry_groups(tiles):
        count = stop - start
        act_bytes = win_h * win_w * ct * UE_ROW_BYTES
        result_lines = \
            (th * tw * oc_chunk + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        out_bytes = result_lines * UE_ROW_BYTES
        layout.append((
            start, stop, th, tw, win_h, win_w,
            act_offset, act_bytes, out_offset, out_bytes, result_lines))
        act_offset += count * act_bytes
        out_offset += count * out_bytes
    assert act_offset > 0 and out_offset > 0
    assert act_offset % UE_ROW_BYTES == 0 and out_offset % UE_ROW_BYTES == 0
    return layout, act_offset, out_offset


def conv2d_pack_activation_tiles(x: torch.Tensor, tiles, pad: int,
                                 pad_h: Optional[int] = None,
                                 pad_value: float = 0.0, *, dtype=torch.bfloat16) -> torch.Tensor:
    """Pack exact planner tiles with at most one gather per geometry group.

    ``tiles`` uses :func:`plan_conv2d_layer_tiles` tuples, ordered in contiguous
    interior/right/bottom/corner geometry groups.  Advanced indexing gathers
    all windows in one group at once and the groups are concatenated as
    ``[group][tile][pixel][ct][lane]``.  This is byte-identical to calling
    :func:`conv2d_pack_activation_map` once per exact tile, including channel
    tail padding, while avoiding a Python loop over the (potentially thousands
    of) tiles.
    """
    assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
    assert tiles, "at least one activation tile is required"
    C, _, _ = x.shape
    if pad_h is None:
        pad_h = pad
    assert pad >= 0 and pad_h >= 0, "padding must be non-negative"
    x_padded = torch.nn.functional.pad(
        x.to(dtype), (pad, pad, pad_h, pad_h), value=float(pad_value))
    device = x_padded.device
    ct = (C + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    packed_groups = []
    for start, stop, _th, _tw, win_h, win_w in \
            conv2d_tile_geometry_groups(tiles):
        group = tiles[start:stop]
        y0 = torch.tensor([int(tile[4]) for tile in group],
                          dtype=torch.long, device=device)
        x0 = torch.tensor([int(tile[5]) for tile in group],
                          dtype=torch.long, device=device)
        yi = y0[:, None, None] + \
            torch.arange(win_h, device=device)[None, :, None]
        xi = x0[:, None, None] + \
            torch.arange(win_w, device=device)[None, None, :]
        windows = x_padded[:, yi, xi].permute(1, 2, 3, 0)
        if C == ct * UE_VECTOR_SIZE:
            packed = windows.reshape(-1, UE_VECTOR_SIZE).contiguous()
        else:
            staged = torch.full(
                (stop - start, win_h, win_w, ct * UE_VECTOR_SIZE),
                float(pad_value), dtype=dtype, device=device)
            staged[..., :C] = windows
            packed = staged.reshape(-1, UE_VECTOR_SIZE)
        packed_groups.append(packed)
    return torch.cat(packed_groups, dim=0).contiguous()


def _conv2d_weight_codes(w_codes: torch.Tensor, data_type: TYPE) -> torch.Tensor:
    """Normalize raw hardware codes without admitting the reserved INT2 code."""
    ue_weight_bytes(UE_VECTOR_SIZE, data_type)
    if data_type == TYPE.INT2:
        valid = (w_codes == -1) | (w_codes == 0) | (w_codes == 1) | (w_codes == 3)
        if not bool(valid.all()):
            raise ValueError("INT2 convolution weights must be -1, 0, +1 (or raw code 3 for -1)")
    return w_codes.to(torch.int16) & ((1 << ue_weight_bits(data_type)) - 1)


def _conv2d_pack_weight_blocks(blocks: torch.Tensor, data_type: TYPE) -> torch.Tensor:
    """Pack consecutive lanes least-significant code first within each byte."""
    if data_type == TYPE.FLOAT16:
        return blocks.contiguous().view(torch.uint8).reshape(-1)
    bits = ue_weight_bits(data_type)
    codes_per_byte = 8 // bits
    packed = blocks[:, 0::codes_per_byte].clone()
    for offset in range(1, codes_per_byte):
        packed |= blocks[:, offset::codes_per_byte] << (offset * bits)
    return packed.to(torch.uint8).reshape(-1)


def conv2d_pack_weight_stream(w_codes: torch.Tensor, out_h: int, out_w: int,
                              data_type: TYPE, *, weight_format=StorageFormat.BF16) -> torch.Tensor:
    """Pack (OC, C, KH, KW) native weights or codes into convolution bytes.

    Block order matches the walker (ct inner -> kx -> ky -> oc, replayed once
    per output pixel): for every pixel, for every oc, taps in (ky, kx, ct)
    order, each block = UE_VECTOR_SIZE lanes (lanes past C are zero codes).
    With 128 lanes INT2/IF4/IF8 blocks occupy 32/64/128 bytes respectively;
    FLOAT16 stores UE_ROW_BYTES bytes in weight_format without quantization.
    TQ4 uses the IF4 packing. Codes are packed low lane first and are raw
    hardware codes (e.g. two's-complement
    INT4/INT8 when the block scale is negative, FP4/FP8/TQ4 indices otherwise).

    Returns a flat uint8 tensor of out_h*out_w * OC * taps * bytes_per_block.
    For weight_reuse=True launches, pass out_h=out_w=1; bank Z holds this
    pattern for every tile pixel. In legacy streaming mode the walker
    re-fetches the window per output pixel and this buffer scales with
    out_h*out_w (doc §5.4 risk R6) — pack per-tile, not per-layer.
    """
    assert w_codes.dim() == 4, f"expected (OC, C, KH, KW), got shape {tuple(w_codes.shape)}"
    OC, C, KH, KW = w_codes.shape
    ct = (C + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    codes = (w_codes.to(as_storage_format(weight_format).dtype).contiguous().view(torch.int16)
             if data_type == TYPE.FLOAT16 else _conv2d_weight_codes(w_codes, data_type))
    padded = torch.zeros(OC, ct * UE_VECTOR_SIZE, KH, KW, dtype=torch.int16)
    padded[:, :C] = codes
    # (OC, ct, N, KH, KW) -> (OC, KH, KW, ct, N): blocks in [oc][ky][kx][ct] order
    blocks = padded.view(OC, ct, UE_VECTOR_SIZE, KH, KW).permute(0, 3, 4, 1, 2) \
                   .reshape(-1, UE_VECTOR_SIZE)
    per_pixel = _conv2d_pack_weight_blocks(blocks, data_type)
    return per_pixel.repeat(out_h * out_w).contiguous()


def conv2d_pack_scale_stream(scale, oc_count: int, taps: int, out_h: int, out_w: int,
                             *, dtype=torch.bfloat16) -> torch.Tensor:
    """One reusable ``[oc][tap]`` BF16 scale pattern for channels-mode CONV.

    ``scale`` is a float (uniform) or an (OC, taps)-shaped tensor. Hardware
    rewinds the scale-BRAM address after every output pixel, so spatial
    replication is unnecessary. ``out_h`` and ``out_w`` remain accepted for
    source compatibility and validation. The scale SIGN selects the IF4/IF8
    variant (negative -> INT path); hardware multiplies by |scale|. TQ4 scales
    must stay positive.
    """
    if isinstance(scale, torch.Tensor):
        per_pixel = scale.to(dtype).reshape(-1)
        assert per_pixel.numel() == oc_count * taps, (
            f"scale tensor has {per_pixel.numel()} entries, expected oc_count*taps = {oc_count * taps}"
        )
    else:
        per_pixel = torch.full((oc_count * taps,), float(scale), dtype=dtype)
    assert out_h > 0 and out_w > 0
    return per_pixel.contiguous()


def _conv2d_chunk_scale(block_scales: Optional[torch.Tensor], scale_mag: float,
                        *, oc0: int, n_oc: int):
    """Select one planner OC chunk without changing signed IF4 scale values."""
    if block_scales is None:
        return -abs(float(scale_mag))
    return block_scales[oc0:oc0 + n_oc]


def conv2d_pack_weight_stream_gather(w_codes: torch.Tensor, out_h: int, out_w: int,
                                     data_type: TYPE, *, weight_format=StorageFormat.BF16) -> torch.Tensor:
    """Pack (OC, C, KH, KW) codes into the GATHER-mode X-stream (UE_CONV_CTRL[31]).

    Gather mode computes conv as a plain dot: each output pixel's whole im2col
    patch (Kh*Kw*C taps) is chunked into ``chunks = ceil(Kh*Kw*C/N)`` blocks of
    N=UE_VECTOR_SIZE taps, and the bf20 ladder sums the per-chunk dots. Block layout is
    ``[pixel][oc][chunk]`` (repeated per output pixel, tail-zero-padded); within
    a chunk the N taps run in walker order ``[ky][kx][ch]`` (ch innermost),
    tap t = ky*(KW*C)+kx*C+ch. Weight bytes use the same low-lane-first format
    as :func:`conv2d_pack_weight_stream` (channels mode: block = N channels
    of one (ky,kx), Kh*Kw*CT blocks/oc).
    """
    assert w_codes.dim() == 4, f"expected (OC, C, KH, KW), got shape {tuple(w_codes.shape)}"
    OC, C, KH, KW = w_codes.shape
    taps = KH * KW * C
    chunks = (taps + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    codes = (w_codes.to(as_storage_format(weight_format).dtype).contiguous().view(torch.int16)
             if data_type == TYPE.FLOAT16 else _conv2d_weight_codes(w_codes, data_type))
    # (OC, C, KH, KW) -> (OC, KH, KW, C) -> (OC, taps) in [ky][kx][ch] order.
    taps_arr = codes.permute(0, 2, 3, 1).reshape(OC, taps)
    padded = torch.zeros(OC, chunks * UE_VECTOR_SIZE, dtype=torch.int16)
    padded[:, :taps] = taps_arr
    blocks = padded.reshape(OC * chunks, UE_VECTOR_SIZE)  # [oc][chunk], N codes each
    per_pixel = _conv2d_pack_weight_blocks(blocks, data_type)
    return per_pixel.repeat(out_h * out_w).contiguous()


def conv2d_pack_scale_stream_gather(scale, oc_count: int, chunks: int,
                                    *, dtype=torch.bfloat16) -> torch.Tensor:
    """Gather-mode per-block bf16 scale: ONE pixel's ``oc_count*chunks`` blocks.

    Like channels mode, the gather scale is NOT replicated per output pixel;
    the hardware rewinds the scale-BRAM read address at every pixel boundary
    (``bram_raddr`` raddr_rewind). Block index = oc*chunks + chunk. ``scale`` is
    a float (uniform) or an (oc_count, chunks) tensor. Sign selects INT4/FP4;
    hardware multiplies by |scale| at the lmult stage before the ladder.
    """
    bpp = oc_count * chunks
    if isinstance(scale, torch.Tensor):
        blocks = scale.to(dtype).reshape(-1)
        assert blocks.numel() == bpp, f"scale has {blocks.numel()} entries, expected {bpp}"
    else:
        blocks = torch.full((bpp,), float(scale), dtype=dtype)
    return blocks.contiguous()


def conv2d_pack_bias_stream(bias: torch.Tensor, out_h: int, out_w: int,
                            *, dtype=torch.bfloat16) -> torch.Tensor:
    """Pack one reusable per-output-channel BF16 bias vector.

    CONV RTL wraps the bias address after ``oc_count`` scalar results, so the
    same vector is reused at every output pixel. ``out_h`` and ``out_w`` remain
    accepted for source compatibility but do not multiply the stored data.
    """
    assert bias.dim() == 1, f"expected (OC,), got shape {tuple(bias.shape)}"
    assert out_h > 0 and out_w > 0
    return bias.to(dtype).contiguous()


def conv2d_unpack_result(flat: torch.Tensor, out_h: int, out_w: int, oc_count: int) -> torch.Tensor:
    """Reorder the conv writeback (pixel-major, oc innermost, UE_VECTOR_SIZE scalars/line)
    into a (OC, out_h, out_w) tensor matching torch.nn.functional.conv2d[0].

    The trailing permute is a TEST-ONLY convenience: the hardware writeback is
    already channels-in-lanes (``addr(oy,ox,oc) = ((oy*out_w+ox)*OC+oc)*2``),
    i.e. exactly what :func:`conv2d_pack_activation_map` emits. When
    ``OC % UE_VECTOR_SIZE == 0`` the raw output buffer is BYTE-IDENTICAL to the next conv's
    activation map, so a chained layer reads it in place — no repack, no host
    reorder. When ``OC % UE_VECTOR_SIZE != 0`` the conv packs scalars densely (no per-pixel
    lane padding), so a pixel's channels straddle vector rows and the buffer
    must be repacked (or OC padded to a multiple of UE_VECTOR_SIZE). See
    ``Vivado/doc/convolution_architecture.md`` §10.
    """
    n = out_h * out_w * oc_count
    return flat.reshape(-1)[:n].view(out_h, out_w, oc_count).permute(2, 0, 1).contiguous()


def conv2d_unpack_tiled_result(flat: torch.Tensor, tiles, out_h: int,
                               out_w: int, oc_count: int,
                               oc_chunk: int) -> torch.Tensor:
    """Scatter exact grouped conv tile/chunk results without per-tile copies.

    ``flat`` is the bulk readback for
    ``[oc_chunk][geometry_group][tile][result_line][lane]``.  Each geometry
    group has its own padded result-line stride.  There are at most four such
    groups, so parsing each group still avoids a Python loop over tiles while
    preserving the exact, non-overlapping output partition.
    """
    assert tiles, "at least one result tile is required"
    assert oc_count > 0 and oc_chunk > 0 and oc_count % oc_chunk == 0
    n_chunks = oc_count // oc_chunk
    groups = conv2d_tile_geometry_groups(tiles)
    chunk_values = sum(
        (stop - start)
        * ((th * tw * oc_chunk + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE)
        * UE_VECTOR_SIZE
        for start, stop, th, tw, _win_h, _win_w in groups)
    expected = n_chunks * chunk_values
    assert flat.numel() == expected, \
        f"tiled result has {flat.numel()} values, expected {expected}"

    big = flat.reshape(n_chunks, chunk_values)
    out = torch.empty(
        n_chunks, oc_chunk, out_h, out_w,
        dtype=flat.dtype, device=flat.device)
    offset = 0
    for start, stop, th, tw, _win_h, _win_w in groups:
        count = stop - start
        result_lines = \
            (th * tw * oc_chunk + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        group_values = count * result_lines * UE_VECTOR_SIZE
        values = big[:, offset:offset + group_values] \
            .view(n_chunks, count, result_lines * UE_VECTOR_SIZE) \
            [..., :th * tw * oc_chunk] \
            .view(n_chunks, count, th, tw, oc_chunk)
        group = tiles[start:stop]
        # Exact planner groups are Cartesian row-major grids. Reassemble each
        # one with a bulk reshape/permute/copy instead of an advanced indexed
        # scatter. The latter launches a large PyTorch parallel-index kernel
        # for every group and can dominate direct-bin wall time even though the
        # FPGA work is unchanged.
        ys = list(dict.fromkeys(int(tile[0]) for tile in group))
        xs = list(dict.fromkeys(int(tile[1]) for tile in group))
        expected_positions = [(y, x) for y in ys for x in xs]
        actual_positions = [(int(tile[0]), int(tile[1])) for tile in group]
        assert actual_positions == expected_positions, \
            "convolution tile group must be a row-major Cartesian grid"
        assert all(ys[index] == ys[0] + index * th
                   for index in range(len(ys))), \
            "convolution tile rows must be adjacent"
        assert all(xs[index] == xs[0] + index * tw
                   for index in range(len(xs))), \
            "convolution tile columns must be adjacent"
        dense = values \
            .view(n_chunks, len(ys), len(xs), th, tw, oc_chunk) \
            .permute(0, 5, 1, 3, 2, 4) \
            .reshape(n_chunks, oc_chunk, len(ys) * th, len(xs) * tw)
        out[:, :, ys[0]:ys[0] + len(ys) * th,
            xs[0]:xs[0] + len(xs) * tw] = dense
        offset += group_values
    assert offset == chunk_values
    return out.reshape(oc_count, out_h, out_w)


def maxpool2d_unpack_result(flat: torch.Tensor, out_h: int, out_w: int,
                            c: int = UE_VECTOR_SIZE) -> torch.Tensor:
    """Reorder the max-pool writeback (one 64-lane line per pooled pixel,
    pixel-major) into a (C, out_h, out_w) tensor matching
    torch.nn.functional.max_pool2d[0] (first ``c`` lanes)."""
    lines = flat.reshape(-1, UE_VECTOR_SIZE)[:out_h * out_w, :c]
    return lines.view(out_h, out_w, c).permute(2, 0, 1).contiguous()


def _conv_fused_lalu(relu_enable: bool, silu_enable: bool, gelu_enable: bool,
                     *, params_format=StorageFormat.BF16):
    """(lalu_mode, lalu_a, lalu_b) for the conv fused-activation epilogue."""
    assert sum([relu_enable, silu_enable, gelu_enable]) <= 1, "pick one fused activation"
    fmt = as_storage_format(params_format)
    if relu_enable:
        return LALU_MODE.CLAMP, fmt.encode_scalar(0.0), fmt.encode_scalar(float("inf"))
    if silu_enable:  # YOLO Conv: x * sigmoid(x) (BN folded into scales/bias)
        # ACT divides (a + x) by 1 + exp(b*x), so b must be negative.
        return LALU_MODE.ACT, fmt.encode_scalar(0.0), fmt.encode_scalar(-1.0)
    if gelu_enable:  # Whisper conv stem: x * sigmoid(1.702x)
        return LALU_MODE.ACT, fmt.encode_scalar(0.0), fmt.encode_scalar(-1.702)
    return LALU_MODE.BYPASS, 0, 0


def plan_conv2d_layer_tiles(*, c_in: int, oc_count: int, in_h: int, in_w: int,
                            kernel_h: int, kernel_w: int, stride_s: int,
                            pad: int, pad_h: Optional[int] = None,
                            dilation: int = 1,
                            gather: bool = False,
                            bias_enabled: bool = False,
                            weight_block_limit: Optional[int] = None,
                            act_uram_addr: int = 0x000,
                            wb_uram_addr: int = 0x300):
    """Tile a full conv layer into single-launch chunks.

    Returns ``(out_h, out_w, oc_chunk, tiles)``; each tile is
    ``(oy0, ox0, th, tw, y0, x0, win_h, win_w)`` — the launch computes output
    block [oy0:oy0+th, ox0:ox0+tw] for one oc chunk from the PADDED-input
    window [y0:y0+win_h, x0:x0+win_w]. Per-launch constraints honoured:
    The reusable pattern must fit weight_block_limit (8192 by default,
    4096 for native 16-bit weights). In
    gather mode the hardware rewinds its scale address at each pixel, so only
    ``oc_chunk*ceil(Kh*Kw*C/64)`` scales must fit; tile pixels do not multiply
    that requirement. Both modes also keep the padded window below the
    writeback base, writeback inside the 4096-line bank, output_size within 16
    bits, and taps/stride products within their geometry fields. oc is chunked
    first, then all legal spatial tile shapes are costed by staged input,
    padded output and fixed launch overhead. The weight pattern size is
    independent of tile area. The grid is
    an exact, non-overlapping partition ordered as contiguous
    interior/right/bottom/corner geometry
    groups.  A queue-config resident program can therefore switch geometry at
    most four times without recomputing overlap-clamped edge pixels.  Every OC
    block still uses one ``oc_chunk`` value, so it is a divisor of
    ``oc_count``; a prime OC above the per-launch cap can therefore fall back
    to chunk 1.  Callers with such shapes may pad OC when throughput matters.
    """
    if weight_block_limit is None:
        # 8-bit weight blocks (one byte per lane) of a weight_reuse pattern must fit the
        # URAM_B bank: 8192 on a full bank, 4096 under half_uram_size.
        weight_block_limit = min(SCALE_BRAM_ELEMENTS, URAM_BANK_BYTES // UE_VECTOR_SIZE)
    assert 1 <= weight_block_limit <= SCALE_BRAM_ELEMENTS
    assert c_in > 0 and oc_count > 0, "channel counts must be positive"
    assert in_h > 0 and in_w > 0, "input dimensions must be positive"
    assert 1 <= kernel_h <= 15 and 1 <= kernel_w <= 15, \
        f"kernel {kernel_h}x{kernel_w} exceeds the 4-bit geometry fields"
    assert stride_s > 0 and dilation > 0, "stride and dilation must be positive"
    assert pad >= 0 and (pad_h is None or pad_h >= 0), "padding must be non-negative"
    assert 0 <= act_uram_addr < wb_uram_addr < URAM_ROWS, \
        f"invalid URAM split act={act_uram_addr:#x}, wb={wb_uram_addr:#x}"
    if pad_h is None:
        pad_h = pad
    ct = (c_in + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    assert ct <= 0x7F, f"ct={ct} exceeds the 7-bit convolution geometry field"
    taps = kernel_h * kernel_w * ct
    assert taps <= 0xFFF, f"taps={taps} exceeds the 12-bit uram_row_size field"
    gather_chunks = (kernel_h * kernel_w * c_in + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    if gather:
        assert c_in <= 0xFF, f"gather c_in={c_in} exceeds the 8-bit geometry field"
        assert gather_chunks <= 4, \
            f"gather needs {gather_chunks} chunks, over the RTL limit of four"
    eff_kh = dilation * (kernel_h - 1) + 1
    eff_kw = dilation * (kernel_w - 1) + 1
    h_pad, w_pad = in_h + 2 * pad_h, in_w + 2 * pad
    assert h_pad >= eff_kh and w_pad >= eff_kw
    out_h = (h_pad - eff_kh) // stride_s + 1
    out_w = (w_pad - eff_kw) // stride_s + 1

    def fits(th: int, tw: int, n_oc: int) -> bool:
        win_h = (th - 1) * stride_s + eff_kh
        win_w = (tw - 1) * stride_s + eff_kw
        results = th * tw * n_oc
        result_lines = (results + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        row_stride = dilation * win_w * ct
        col_stride = dilation * ct
        pix_col_step = stride_s * ct
        pix_row_step = stride_s * win_w * ct
        return (th <= 0xFFF and tw <= 0xFFF
                and max(row_stride, col_stride,
                        pix_col_step, pix_row_step) <= 0xFFF
                and ((n_oc * gather_chunks <= weight_block_limit)
                     if gather else (n_oc * taps <= weight_block_limit))
                and (not bias_enabled or n_oc <= BIAS_BRAM_ELEMENTS)
                and win_h * win_w * ct <= wb_uram_addr - act_uram_addr
                and wb_uram_addr + result_lines <= URAM_ROWS
                and results <= 0xFFFF)

    # Keep one ``oc_count`` and result-slot layout across every OC block in the
    # resident program. Pick the largest fitting divisor instead of leaving a
    # short tail block (e.g. 512 -> 113+...+60).
    scale_blocks_per_oc = gather_chunks if gather else taps
    oc_cap = min(
        oc_count, max(1, weight_block_limit // scale_blocks_per_oc))
    oc_chunk = next(
        (n for n in range(oc_cap, 0, -1)
         if oc_count % n == 0 and fits(1, 1, n)),
        None,
    )
    assert oc_chunk is not None, "a single output pixel does not fit one launch"
    assert oc_count % oc_chunk == 0

    # Search the complete legal spatial region.  URAM/output-size constraints
    # keep it small (normally only a few thousand candidates even for a
    # 640x640 layer).  The old alternating H/W growth selected an arbitrary
    # near-square tile and could leave avoidable halo DMA and queue launches.
    # Eight line-cycles is a conservative proxy for the fixed DMA/CONFIG/
    # CONV/writeback setup paid by every tile; the exact-output grid below
    # accounts for short right/bottom groups rather than charging full tiles.
    launch_cost_lines = 8
    best = None
    for candidate_h in range(1, out_h + 1):
        if not fits(candidate_h, 1, oc_chunk):
            break
        for candidate_w in range(1, out_w + 1):
            if not fits(candidate_h, candidate_w, oc_chunk):
                break
            full_h, rem_h = divmod(out_h, candidate_h)
            full_w, rem_w = divmod(out_w, candidate_w)
            h_parts = [candidate_h] * full_h + ([rem_h] if rem_h else [])
            w_parts = [candidate_w] * full_w + ([rem_w] if rem_w else [])
            launches = len(h_parts) * len(w_parts)
            staged_lines = (
                sum((part - 1) * stride_s + eff_kh for part in h_parts)
                * sum((part - 1) * stride_s + eff_kw for part in w_parts)
                * ct)
            output_lines = sum(
                (h_part * w_part * oc_chunk + UE_VECTOR_SIZE - 1)
                // UE_VECTOR_SIZE
                for h_part in h_parts for w_part in w_parts)
            key = (staged_lines + output_lines
                   + launch_cost_lines * launches,
                   launches, staged_lines, output_lines,
                   -(candidate_h * candidate_w),
                   candidate_h, candidate_w)
            if best is None or key < best[0]:
                best = (key, candidate_h, candidate_w)
    assert best is not None
    _, tile_h, tile_w = best

    # Exact grid, grouped rather than row-major so each shape is one contiguous
    # DRAM segment and one CONFIG + PBI loop in the resident program.  There is
    # always at least one full-size tile on each axis because tile_h/out_h and
    # tile_w/out_w start at one and never grow past the output dimensions.
    full_h, rem_h = divmod(out_h, tile_h)
    full_w, rem_w = divmod(out_w, tile_w)
    full_ys = [index * tile_h for index in range(full_h)]
    full_xs = [index * tile_w for index in range(full_w)]
    tiles = []
    def _append_group(ys, xs, th: int, tw: int) -> None:
        win_h = (th - 1) * stride_s + eff_kh
        win_w = (tw - 1) * stride_s + eff_kw
        for oy0 in ys:
            for ox0 in xs:
                tiles.append((oy0, ox0, th, tw,
                              oy0 * stride_s, ox0 * stride_s,
                              win_h, win_w))

    _append_group(full_ys, full_xs, tile_h, tile_w)       # interior
    if rem_w:
        _append_group(full_ys, [full_w * tile_w], tile_h, rem_w)  # right
    if rem_h:
        _append_group([full_h * tile_h], full_xs, rem_h, tile_w)  # bottom
    if rem_h and rem_w:
        _append_group(
            [full_h * tile_h], [full_w * tile_w], rem_h, rem_w)   # corner
    assert sum(int(tile[2]) * int(tile[3]) for tile in tiles) == out_h * out_w
    conv2d_tile_geometry_groups(tiles)  # Validate contiguous grouping now.
    return out_h, out_w, oc_chunk, tiles


def group_norm_ref(x: torch.Tensor, num_groups: int,
                   gamma: Optional[torch.Tensor] = None,
                   beta: Optional[torch.Tensor] = None,
                   eps: float = 1e-5) -> torch.Tensor:
    """Host reference GroupNorm over (C, H, W), matching F.group_norm.

    Normalises over (channels-per-group x H x W) and applies a PER-CHANNEL
    affine — unlike LayerNorm, whose affine is per-element of the normalised
    axis. Computed in float32 and returned as bf16.
    """
    assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
    C = x.shape[0]
    assert C % num_groups == 0, f"C={C} not divisible by num_groups={num_groups}"
    xf = x.to(torch.float32)
    g = xf.reshape(num_groups, -1)
    mean = g.mean(dim=1, keepdim=True)
    var = g.var(dim=1, unbiased=False, keepdim=True)
    y = ((g - mean) / torch.sqrt(var + eps)).reshape(xf.shape)
    if gamma is not None:
        y = y * gamma.to(torch.float32).reshape(C, 1, 1)
    if beta is not None:
        y = y + beta.to(torch.float32).reshape(C, 1, 1)
    return y.to(torch.bfloat16).contiguous()


def group_norm_fold_affine(sum_c: torch.Tensor, sumsq_c: torch.Tensor,
                           count: int, num_groups: int,
                           gamma: Optional[torch.Tensor] = None,
                           beta: Optional[torch.Tensor] = None,
                           eps: float = 1e-5):
    """Fold group statistics + per-channel affine into a single per-channel
    ``(A, B)`` so the apply pass is ``y = x * A_c + B_c``.

    ``sum_c`` / ``sumsq_c`` are per-channel sums of x and x^2 over the spatial
    plane (shape ``(C,)``); ``count`` is the group population
    ``channels_per_group * H * W``. Returns ``(A, B)`` as bf16 ``(C,)``
    tensors.

    NUMERICS: variance comes from ``E[x^2] - E[x]^2``, which cancels
    catastrophically when ``|mean| >> std``. That is the price of a
    single-pass reduction — the stable alternative (subtract the mean, then
    re-reduce the centered data) doubles the traffic over the full tensor.
    The combine itself runs in float64 so only the device-side bf16 sums limit
    accuracy; :func:`group_norm_cancellation_ratio` quantifies the headroom
    for a given tensor.
    """
    C = sum_c.numel()
    assert sumsq_c.numel() == C
    assert C % num_groups == 0, f"C={C} not divisible by num_groups={num_groups}"
    cg = C // num_groups
    s = sum_c.to(torch.float64).reshape(num_groups, cg).sum(dim=1)
    q = sumsq_c.to(torch.float64).reshape(num_groups, cg).sum(dim=1)
    mean = s / count
    var = torch.clamp(q / count - mean * mean, min=0.0)
    inv_std = 1.0 / torch.sqrt(var + eps)

    mean_c = mean.repeat_interleave(cg)
    inv_c = inv_std.repeat_interleave(cg)
    g = torch.ones(C, dtype=torch.float64) if gamma is None else gamma.to(torch.float64)
    b = torch.zeros(C, dtype=torch.float64) if beta is None else beta.to(torch.float64)
    A = inv_c * g
    B = b - mean_c * inv_c * g
    return A.to(torch.bfloat16), B.to(torch.bfloat16)


def group_norm_cancellation_ratio(x: torch.Tensor, num_groups: int) -> float:
    """Worst-group ``|mean| / std`` for a tensor — how much precision the
    ``E[x^2] - E[x]^2`` variance in :func:`group_norm_fold_affine` gives up.

    bf16 carries ~8 mantissa bits, so a ratio approaching ~16 leaves almost no
    significant bits in the difference. Use this to decide whether a given
    layer needs the stable two-pass variance instead.
    """
    g = x.to(torch.float64).reshape(num_groups, -1)
    mean = g.mean(dim=1)
    std = g.std(dim=1, unbiased=False)
    return float((mean.abs() / torch.clamp(std, min=1e-30)).max())


def plan_group_norm(c: int, h: int, w: int, num_groups: int = 32):
    """Plan GroupNorm as lane-wise accumulation over the packed conv map.

    KEY IDEA: in the channels-in-lanes layout, a URAM line already holds 64
    channels of one pixel. Accumulating lines *lane-wise* therefore produces
    PER-CHANNEL spatial sums directly — no group-planar repack, and no
    reduction row that has to span a whole group. The group reduction is then
    just summing ``channels_per_group`` scalars, and the final scale/shift is
    a per-channel affine, which in this layout is an ordinary eltwise against
    a repeated 64-lane vector.

    That sidesteps both limits a LayerNorm-shaped GroupNorm would hit: the
    262,080-element single-row reduction cap (largest VAE group is 1M
    elements) and the sub-64-lane group width (groups of 4-16 channels would
    under-fill a 64-lane line).

    Accumulation is SLOTTED and FLUSHED. ``slots`` pixel accumulators are kept
    live, slot j accumulating pixels j, j+slots, j+2*slots, ...; every
    ``flush_every`` chunks the accumulators are written to DRAM and re-zeroed.
    So no bf16 accumulator ever absorbs more than ``flush_every`` additions,
    and the host finishes the remaining sum in float64.

    That bound is what makes the op usable at VAE scale. bf16 carries ~8
    mantissa bits, and serial accumulation error grows like sqrt(depth): the
    deepest VAE GroupNorm (128ch @ 512x512) reduces 262,144 pixels, which
    unflushed lands around 24 dB SNR — roughly 4 bits. Capping the depth at
    ``GROUP_NORM_MAX_ACC_DEPTH`` costs a few MB of extra partial writes
    against a 64 MB activation and buys back most of those bits.

    Budgets per pass (URAM_A and URAM_B are 4096 lines each):
      stats: URAM_A = chunk + square scratch (2 * slot_lines)
             URAM_B = chunk copy + sum acc + sumsq acc (3 * slot_lines)
      apply: URAM_A = chunk (slot_lines)
             URAM_B = A-repeat + B-repeat (2 * slot_lines)
    so ``slot_lines = slots * ct <= 1024`` satisfies every one.

    Returns ``(ct, slots, slot_lines, n_full_chunks, tail_pixels, flush_every,
    n_flushes)``.
    """
    assert c >= 1 and h >= 1 and w >= 1
    assert c % num_groups == 0, f"C={c} not divisible by num_groups={num_groups}"
    ct = (c + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    slot_budget = min(GROUP_NORM_SLOT_LINES, URAM_ROWS // 3)
    assert ct <= slot_budget, "one pixel exceeds the GroupNorm SRAM slot budget"
    slots = max(1, slot_budget // ct)
    pixels = h * w
    slots = min(slots, pixels)
    slot_lines = slots * ct
    n_full_chunks = pixels // slots
    tail_pixels = pixels - n_full_chunks * slots
    n_chunks = n_full_chunks + (1 if tail_pixels else 0)
    flush_every = min(max(1, GROUP_NORM_MAX_ACC_DEPTH), max(1, n_chunks))
    n_flushes = -(-n_chunks // flush_every)
    return (ct, slots, slot_lines, n_full_chunks, tail_pixels,
            flush_every, n_flushes)


def packed_map_to_chw(flat: torch.Tensor, h: int, w: int, c: int) -> torch.Tensor:
    """Inverse of :func:`conv2d_pack_activation_map` (``pad=0``): unpack a
    channels-in-lanes map back into a (C, H, W) tensor.

    TEST-ONLY convenience. Ops that move or scale whole ``ct``-line pixel
    groups (upsample, GroupNorm) leave their output in the packed layout, so
    the next conv reads the buffer in place — this permute exists only to
    compare against a torch reference.
    """
    ct = (c + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    lines = flat.reshape(-1, UE_VECTOR_SIZE)[:h * w * ct]
    return lines.reshape(h, w, ct * UE_VECTOR_SIZE)[:, :, :c] \
                .permute(2, 0, 1).contiguous()


def nn_upsample_2x_unpack_result(flat: torch.Tensor, out_h: int, out_w: int,
                                 c: int) -> torch.Tensor:
    """Unpack the upsample writeback into a (C, out_h, out_w) tensor.

    The upsample moves whole ``ct``-line pixel groups, so its output is in the
    SAME channels-in-lanes layout :func:`conv2d_pack_activation_map` emits —
    the buffer is directly readable as the next conv's activation map (with
    ``pad=0``), no repack.
    """
    return packed_map_to_chw(flat, out_h, out_w, c)


def nn_upsample_2x_ref(x: torch.Tensor) -> torch.Tensor:
    """Host reference for nearest-neighbour 2x upsample, (C, H, W) -> (C, 2H, 2W).

    Equals ``F.interpolate(x, scale_factor=2, mode='nearest')`` — a pure data
    movement, so bf16 payloads are reproduced bit-exactly.
    """
    assert x.dim() == 3, f"expected (C, H, W), got shape {tuple(x.shape)}"
    return x.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).contiguous()


def plan_nn_upsample_2x(in_h: int, in_w: int, c: int):
    """Plan nearest-neighbour 2x upsample as uniform strided DMA passes.

    Operates directly on the packed channels-in-lanes map that
    :func:`conv2d_pack_activation_map` emits (``pad=0``): one 128-byte URAM
    line per (pixel, channel-tile), pixel-major with ``ct`` inner. Upsampling
    never touches lanes, so a pixel's whole ``ct``-line group moves as one
    unit and the plan is independent of ``C`` beyond that group size.

    Decomposition (two axes, two output parities each):

    * **Vertical** (pass ``a`` in {0, 1}): input row ``y`` -> intermediate row
      ``2y + a``. Rows are contiguous ``in_w * ct`` line runs, so this is a
      contiguous read and a uniform strided write with chunk = one row and
      jump = two rows.
    * **Horizontal** (pass ``b`` in {0, 1}): intermediate pixel index ``i`` ->
      output index ``2i + b``. Because ``2*(W*y + x) == 2W*y + 2x``, the
      doubling is uniform across row boundaries too — one stride pair covers
      the whole tensor, no per-row loop.

    Vertical runs first so the staged unit stays one *input*-width row
    (``in_w * ct`` lines); doing it the other way would stage ``2 * in_w``.

    Returns ``(out_h, out_w, lines_per_pixel, passes)`` where each pass is a
    dict with the byte-level DMA parameters:
    ``{'kind', 'parity', 'src', 'dst_off', 'chunk_bytes', 'jump_bytes',
       'total_bytes', 'rows'}``. ``src`` names the buffer ('in' or 'tmp'),
    ``dst_off`` is the byte offset of the first written chunk in the
    destination buffer, and ``rows`` is the number of chunks the pass moves.
    """
    assert in_h >= 1 and in_w >= 1, "input must be non-empty"
    assert c >= 1, "need at least one channel"
    ct = (c + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    line_bytes = UE_VECTOR_SIZE * 2          # one 64-lane bf16 URAM line
    pixel_bytes = ct * line_bytes            # all channel tiles of one pixel
    row_bytes = in_w * pixel_bytes           # one input row, contiguous

    passes = []
    # Vertical: in (in_h, in_w) -> tmp (2*in_h, in_w), one row per chunk.
    for a in (0, 1):
        passes.append({
            'kind': 'v', 'parity': a, 'src': 'in',
            'dst_off': a * row_bytes,
            'chunk_bytes': row_bytes,
            'jump_bytes': 2 * row_bytes,
            'total_bytes': in_h * row_bytes,
            'rows': in_h,
        })
    # Horizontal: tmp (2*in_h, in_w) -> out (2*in_h, 2*in_w), one pixel per
    # chunk; uniform across rows because 2*(W*y + x) == 2W*y + 2x.
    tmp_pixels = 2 * in_h * in_w
    for b in (0, 1):
        passes.append({
            'kind': 'h', 'parity': b, 'src': 'tmp',
            'dst_off': b * pixel_bytes,
            'chunk_bytes': pixel_bytes,
            'jump_bytes': 2 * pixel_bytes,
            'total_bytes': tmp_pixels * pixel_bytes,
            'rows': tmp_pixels,
        })
    return 2 * in_h, 2 * in_w, ct, passes


def nn_upsample_2x_simulate(act_map: torch.Tensor, in_h: int, in_w: int, c: int) -> torch.Tensor:
    """Execute :func:`plan_nn_upsample_2x` in host memory on a packed map.

    Applies each pass exactly as the DMA does — contiguous read, uniform
    strided write — so a mismatch against :func:`nn_upsample_2x_ref` is a bug
    in the plan's address arithmetic, not in the hardware. Returns the packed
    output map ((2H*2W*ct), 64).
    """
    out_h, out_w, ct, passes = plan_nn_upsample_2x(in_h, in_w, c)
    lines = act_map.reshape(-1, UE_VECTOR_SIZE)
    line_bytes = UE_VECTOR_SIZE * 2
    bufs = {
        'in': lines,
        'tmp': torch.zeros(2 * in_h * in_w * ct, UE_VECTOR_SIZE, dtype=act_map.dtype),
        'out': torch.zeros(out_h * out_w * ct, UE_VECTOR_SIZE, dtype=act_map.dtype),
    }
    for p in passes:
        dst = 'tmp' if p['kind'] == 'v' else 'out'
        src_lines = bufs[p['src']]
        chunk_lines = p['chunk_bytes'] // line_bytes
        jump_lines = p['jump_bytes'] // line_bytes
        base_line = p['dst_off'] // line_bytes
        for i in range(p['rows']):
            s = i * chunk_lines
            d = base_line + i * jump_lines
            bufs[dst][d:d + chunk_lines] = src_lines[s:s + chunk_lines]
    return bufs['out']


#: Per-parity 2x3 tap-fold matrices for :func:`nn_upsample_conv3x3_fold`.
#: Row r of ``F_a`` lists which of the three k=3 taps land on the r-th of the
#: two distinct source pixels for output parity ``a``.
_NN_FOLD = {0: ((1, 0, 0), (0, 1, 1)),
            1: ((1, 1, 0), (0, 0, 1))}
#: Per-parity one-sided pad (before, after) on the folded axis.
_NN_FOLD_PAD = {0: (1, 0), 1: (0, 1)}


def nn_upsample_conv3x3_fold(w: torch.Tensor):
    """Fold ``[nearest-2x-upsample -> Conv2d(k=3, s=1, p=1)]`` into four k=2
    convs on the ORIGINAL (un-upsampled) map — the VAE decoder / UNet
    resize-conv fusion.

    Derivation (rows; columns are identical and independent). With
    ``y[i] = x[i//2]`` and a p=1 conv, output row ``oy`` reads ``y`` rows
    ``oy + ky - 1`` for ``ky in {0,1,2}``. Writing ``oy = 2m + a``, the source
    x row is ``m + floor((a + ky - 1)/2)``:

    * ``a=0`` -> x rows ``(m-1, m, m)``: taps ky=1 and ky=2 hit the SAME source
      pixel, so they sum. Two distinct rows ``(m-1, m)`` with folded weights
      ``(w0, w1+w2)``; row ``m-1`` at ``m=0`` is the conv's own top halo, so the
      sub-conv needs one TOP pad row.
    * ``a=1`` -> x rows ``(m, m, m+1)``: taps ky=0,1 sum. Rows ``(m, m+1)`` with
      ``(w0+w1, w2)``, one BOTTOM pad row.

    So ``out[:, a::2, b::2] = conv2d(pad(x, side), w_sub[a][b], k=2, s=1, p=0)``
    — the same parity-class shape as :func:`conv_transpose2d_k4s2p1_decompose`,
    with a different weight fold. The 2x map is never materialised.

    Cost: 4 parities x (H*W*OC*4*ct) MACs vs 4*H*W*OC*9*ct for the unfused
    pair, i.e. **4/9 the MACs** (2.25x), and it drops the upsample's entire
    DMA round trip (201 MB at the 512x512x256 decoder stage).

    ``w``: (OC, C, 3, 3) integer hardware codes. Returns four
    ``(a, b, (left, right, top, bottom) pad, w_sub)`` with w_sub (OC, C, 2, 2).

    NOTE — code growth. The fold is an exact integer sum of up to 2x2 = 4
    original codes, so folded codes span 4x the input range. Callers must keep
    the result representable in the target data type (INT4 is [-8, 7], so
    unfolded codes must sit in [-2, 1] for the worst case);
    :func:`nn_upsample_conv3x3_fold_fits` checks it. This is a real deployment
    constraint, not a test artifact: it is why the fused path wants a wider
    weight type, and IF8 conv is currently blocked on the multi-block X-stream
    HW issue (see if4_if8_dot_product_test).
    """
    assert w.dim() == 4 and w.shape[2] == 3 and w.shape[3] == 3, \
        f"expected (OC, C, 3, 3), got shape {tuple(w.shape)}"
    wl = w.to(torch.int64)
    out = []
    for a in (0, 1):
        fa = torch.tensor(_NN_FOLD[a], dtype=torch.int64)   # (2, 3)
        for b in (0, 1):
            fb = torch.tensor(_NN_FOLD[b], dtype=torch.int64)  # (2, 3)
            # w_sub[oc, c, r, s] = sum_{ky,kx} F_a[r,ky] * F_b[s,kx] * w[oc,c,ky,kx]
            w_sub = torch.einsum('rk,sl,ockl->ocrs', fa, fb, wl).contiguous()
            pt, pb = _NN_FOLD_PAD[a]
            pl, pr = _NN_FOLD_PAD[b]
            out.append((a, b, (pl, pr, pt, pb), w_sub))
    return out


def nn_upsample_conv3x3_fold_fits(w: torch.Tensor, data_type: "TYPE") -> bool:
    """True when every folded code from :func:`nn_upsample_conv3x3_fold` is
    representable as a two's-complement code of ``data_type`` (INT4 [-8, 7],
    INT8 [-128, 127]). See that function's code-growth note."""
    lo, hi = (-128, 127) if data_type == TYPE.IF8 else (-8, 7)
    return all(int(w_sub.min()) >= lo and int(w_sub.max()) <= hi
               for (_, _, _, w_sub) in nn_upsample_conv3x3_fold(w))


def nn_upsample_conv3x3_ref(x: torch.Tensor, w: torch.Tensor,
                            scale_mag: float = 1.0,
                            bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Host reference for the fused op: ``F.interpolate(nearest, 2x)`` then
    ``F.conv2d(k=3, s=1, p=1)`` with |scale| dequant — the unfused pair the
    fold must reproduce exactly."""
    import torch.nn.functional as F
    y = F.interpolate(x.to(torch.float32).unsqueeze(0), scale_factor=2, mode='nearest')
    wf = w.to(torch.float32) * abs(scale_mag)
    bf = None if bias is None else bias.to(torch.float32)
    return F.conv2d(y, wf, bias=bf, stride=1, padding=1)[0]


#: Degree-4 Chebyshev fit of 1/(1+w) on w in [0, 1], ascending (c0..c4). Used by
#: :func:`silu_mul_add_ref`. Degree 4 already puts the polynomial error
#: (2.5e-4) an order of magnitude below bf16's 3.9e-3 resolution, so the
#: construction is bf16-rounding-limited and a higher degree buys nothing:
#: measured 54.89 dB vs a 55.14 dB floor (exact SiLU rounded to bf16).
SILU_RECIP_POLY = (0.9997467059, -0.9861153368, 0.8719873901,
                   -0.5423068868, 0.1568672644)


def silu_mul_add_ref(x: torch.Tensor, coeffs=SILU_RECIP_POLY,
                     dtype=torch.bfloat16) -> torch.Tensor:
    """SiLU built ONLY from ops the 64-lane datapath already has.

    There is no per-lane activation unit — the single ``lalu`` sits on the
    scalar ``S_out`` leg while eltwise results leave on the 1024-bit
    ``alu_out`` — so ``x*sigmoid(x)`` has to be constructed from
    ELTWISE_MUL/ADD/SUB, MUL_/ADD_BROADCAST, per-lane max, and EXP. EXP is
    genuinely per-lane: ``compute_unit`` instantiates ``MAX_N`` (64)
    ``custom_exp`` units and EXP_MODE routes them to ``alu_out``.

    Construction::

        xp = max(x, 0) >= 0            xn = x - xp <= 0     (one is always 0)
        w  = exp(xn - xp) = exp(-|x|)  in (0, 1]
        p  = P(w) ~ 1/(1+w)            (Horner, scalar coeffs)
        q  = w * p  = w/(1+w) = 1 - p
        y  = xp*p + xn*q

    ``x>=0`` gives ``x/(1+e^-x)``; ``x<0`` gives ``x*e^x/(1+e^x)``, the same
    thing. Two properties make it work where a plain polynomial in ``x``
    cannot:

    * The sign split forces EXP's argument to be **non-positive**, so ``w``
      lands in (0, 1] and can never overflow. SiLU saturates, so any polynomial
      in ``x`` diverges on the tails; this construction instead tends to zero
      on the negative tail and to ``x`` on the positive tail.
    * ``1/(1+w)`` on [0,1] has its nearest pole at w=-1, so Chebyshev error
      falls like (3+sqrt(8))^-n ~ 5.83^-n. Degree 4 is already below bf16.

    ``q`` is computed as ``w*p``, NOT as ``1-p``: when ``|x|`` is large ``w`` is
    tiny, ``p`` rounds to exactly 1.0 in bf16, and ``1-p`` cancels to 0 —
    which cost ~3 decimal digits at x=-8 (error 2.7e-3 vs 2.7e-6). ``w*p`` is
    algebraically identical, one op cheaper, and has no cancellation.

    :meth:`UnifiedEngine.run_silu_layer` evaluates this in ``2*deg + 9`` wide
    passes (17 at degree 4). The first pass exposes the existing MAXPOOL
    compare tree as ``max(x, 0)`` by feeding interleaved ``[x, 0]`` lines.
    """
    def r(t):
        return t.to(dtype).to(torch.float32)
    x = r(x)
    xp = r(torch.clamp(x, min=0))
    xn = r(x - xp)
    w = r(torch.exp(r(xn - xp)))
    p = r(torch.full_like(w, float(coeffs[-1])))
    for j in range(len(coeffs) - 2, -1, -1):
        # Driver broadcast scalars are encoded as BF16 in the descriptor, so
        # round each coefficient before the add as hardware does.
        cj = r(torch.full_like(w, float(coeffs[j])))
        p = r(r(p * w) + cj)
    q = r(w * p)
    return r(r(xp * p) + r(xn * q)).to(dtype)


def vae_decoder_plan(*, latent_h: int = 64, latent_w: int = 64,
                     latent_ch: int = 4, out_ch: int = 3,
                     block_out_channels=(128, 256, 512, 512),
                     layers_per_block: int = 3,
                     num_groups: int = 32,
                     fuse_upsample: bool = True):
    """Enumerate the SD/SDXL VAE decoder as a flat list of primitive calls.

    Bring-up glue: walks the diffusers ``Decoder`` graph (conv_in -> mid block
    -> up blocks -> norm_out/SiLU/conv_out) and maps EVERY op to the driver
    entry point that runs it, with its shape and MAC count. It is a pure
    function — no device — so it answers "is the decoder covered, and what
    does it cost" without a board.

    Structure follows diffusers ``AutoencoderKL``: the decoder walks
    ``block_out_channels`` reversed, each up block is ``layers_per_block``
    ResnetBlock2Ds followed by an ``Upsample2D`` (except the last block), and
    each ResnetBlock2D is ``[GroupNorm, SiLU, conv3x3] x2`` plus a 1x1
    shortcut when the channel count changes.

    ``fuse_upsample`` maps each ``[Upsample2D(interpolate) -> conv3x3]`` onto
    :meth:`UnifiedEngine.run_nn_upsample_conv3x3` (four parity k=2 sub-convs)
    instead of the unfused ``run_nn_upsample_2x`` + ``run_conv2d_layer`` pair.

    Returns ``(ops, summary)``. Each op is a dict with ``op`` (graph node),
    ``primitive`` (driver method), ``in_shape``/``out_shape`` (C, H, W),
    ``macs``, and ``note``. ``summary`` totals MACs and counts ops by
    primitive. SiLU maps to :meth:`UnifiedEngine.run_silu_layer`, which exposes
    the existing pooling compare tree as per-lane ``max(x, 0)`` and composes
    the rest from wide EXP/mul/add/sub operations.
    """
    assert layers_per_block >= 1 and len(block_out_channels) >= 1
    # Every GroupNorm in the graph normalises one of these channel counts, so
    # catch an indivisible schedule here rather than at the run that hits it.
    bad_groups = [c for c in block_out_channels if c % num_groups != 0]
    assert not bad_groups, (
        f"vae_decoder_plan: num_groups={num_groups} does not divide {bad_groups}; "
        f"every GroupNorm in the decoder normalises one of block_out_channels")
    ops = []

    def emit(op, primitive, in_shape, out_shape, macs=0, note=""):
        ops.append({'op': op, 'primitive': primitive, 'in_shape': in_shape,
                    'out_shape': out_shape, 'macs': int(macs), 'note': note})

    def ct_of(c):
        return -(-c // UE_VECTOR_SIZE)

    def conv_macs(c_in, c_out, h, w, k):
        # Device cost tracks 64-lane channel tiles, not raw channels.
        return h * w * c_out * k * k * ct_of(c_in) * UE_VECTOR_SIZE

    def resnet(prefix, c_in, c_out, h, w):
        for j, c in ((1, c_in), (2, c_out)):
            emit(f"{prefix}.norm{j}", "run_group_norm", (c, h, w), (c, h, w),
                 note=f"GroupNorm({num_groups}, {c})")
            emit(f"{prefix}.nonlinearity{j}", "run_silu_layer",
                 (c, h, w), (c, h, w),
                 note="SiLU: MAXPOOL sign split + wide EXP/mul/add/sub")
            cs = c_in if j == 1 else c_out
            emit(f"{prefix}.conv{j}", "run_conv2d_layer", (cs, h, w), (c_out, h, w),
                 conv_macs(cs, c_out, h, w, 3), note="k3 s1 p1")
        if c_in != c_out:
            emit(f"{prefix}.conv_shortcut", "run_conv2d_layer", (c_in, h, w),
                 (c_out, h, w), conv_macs(c_in, c_out, h, w, 1), note="k1 s1 p0")
        emit(f"{prefix}.residual", "run_eltwise_add_layer", (c_out, h, w), (c_out, h, w),
             note="ELTWISE_ADD, 64-lane hardware mode")

    rev = list(reversed(block_out_channels))
    c, h, w = rev[0], latent_h, latent_w

    emit("post_quant_conv", "run_conv2d_layer", (latent_ch, h, w), (latent_ch, h, w),
         conv_macs(latent_ch, latent_ch, h, w, 1), note="k1 s1 p0")
    emit("conv_in", "run_conv2d_layer", (latent_ch, h, w), (c, h, w),
         conv_macs(latent_ch, c, h, w, 3), note="k3 s1 p1")

    resnet("mid.resnets.0", c, c, h, w)
    emit("mid.attentions.0", "run_vae_attention_block", (c, h, w), (c, h, w),
         2 * (h * w) * (h * w) * c + 4 * conv_macs(c, c, h, w, 1),
         note=f"single head, seq={h*w}, head_dim={c}; incl. 4 1x1 convs")
    resnet("mid.resnets.1", c, c, h, w)

    for i, c_out in enumerate(rev):
        for j in range(layers_per_block):
            resnet(f"up_blocks.{i}.resnets.{j}", c if j == 0 else c_out, c_out, h, w)
        c = c_out
        if i < len(rev) - 1:
            if fuse_upsample:
                emit(f"up_blocks.{i}.upsamplers.0", "run_nn_upsample_conv3x3",
                     (c, h, w), (c, 2 * h, 2 * w), conv_macs(c, c, h, w, 2) * 4,
                     note="fused: 4 parity k2 sub-convs, 4/9 the MACs, 2x map never built")
            else:
                emit(f"up_blocks.{i}.upsamplers.0.interpolate", "run_nn_upsample_2x",
                     (c, h, w), (c, 2 * h, 2 * w), 0, note="pure DMA, no compute")
                emit(f"up_blocks.{i}.upsamplers.0.conv", "run_conv2d_layer",
                     (c, 2 * h, 2 * w), (c, 2 * h, 2 * w),
                     conv_macs(c, c, 2 * h, 2 * w, 3), note="k3 s1 p1")
            h, w = 2 * h, 2 * w

    emit("conv_norm_out", "run_group_norm", (c, h, w), (c, h, w),
         note=f"GroupNorm({num_groups}, {c})")
    emit("conv_act", "run_silu_layer", (c, h, w), (c, h, w),
         note="SiLU: MAXPOOL sign split + wide EXP/mul/add/sub")
    emit("conv_out", "run_conv2d_layer", (c, h, w), (out_ch, h, w),
         conv_macs(c, out_ch, h, w, 3), note="k3 s1 p1")

    by_primitive = {}
    for o in ops:
        by_primitive[o['primitive']] = by_primitive.get(o['primitive'], 0) + 1
    summary = {
        'total_macs': sum(o['macs'] for o in ops),
        'n_ops': len(ops),
        'by_primitive': by_primitive,
        'gaps': sorted({o['note'] for o in ops if o['primitive'] is None}),
        'n_unmapped': sum(1 for o in ops if o['primitive'] is None),
        'out_shape': (out_ch, h, w),
    }
    return ops, summary


def vae_attention_block_ref(x: torch.Tensor, *, w_q, w_k, w_v, w_proj,
                            gamma=None, beta=None, num_groups: int = 32,
                            scale_mag: float = 1.0,
                            eps: float = 1e-6) -> torch.Tensor:
    """Host reference for :meth:`UnifiedEngine.run_vae_attention_block` — the
    SD/SDXL VAE ``AttnBlock``, in float32.

    Mirrors diffusers' ``Attention`` with ``residual_connection=True`` and
    ``group_norm`` inside the branch: the residual adds the block INPUT, not
    the normalised tensor.
    """
    import torch.nn.functional as F
    C, H, W = x.shape
    xf = x.to(torch.float32)
    h = F.group_norm(xf.unsqueeze(0), num_groups,
                     weight=None if gamma is None else gamma.to(torch.float32),
                     bias=None if beta is None else beta.to(torch.float32), eps=eps)
    q, k, v = [F.conv2d(h, wt.to(torch.float32) * abs(scale_mag))[0].reshape(-1, H * W).t()
               for wt in (w_q, w_k, w_v)]
    probs = torch.softmax(q @ k.t() / math.sqrt(C), dim=-1)
    a = (probs @ v).t().reshape(C, H, W)
    h2 = F.conv2d(a.unsqueeze(0), w_proj.to(torch.float32) * abs(scale_mag))[0]
    return xf + h2


def conv_transpose2d_k4s2p1_decompose(w: torch.Tensor):
    """Sub-pixel decomposition of ConvTranspose2d(k=4, stride=2, padding=1).

    With ``oy = 2m + a``: valid taps satisfy ``iy = (oy + 1 - ky)/2``
    integer, so even output rows (a=0) read taps ky in {3, 1} at input rows
    (m-1, m) — a k=2 conv needing one TOP pad row — and odd rows (a=1) read
    ky in {2, 0} at rows (m, m+1) — one BOTTOM pad row. Same per column.
    So: ``y[:, a::2, b::2] = conv2d(pad(x, side), w_sub[a][b], k=2, s=1)``.

    ``w``: (C_in, C_out, 4, 4) in ConvTranspose weight layout. Returns four
    ``(a, b, (left, right, top, bottom) pad, w_sub)`` with w_sub already in
    conv2d layout (C_out, C_in, 2, 2), tap order matching the input walk.
    """
    assert w.dim() == 4 and w.shape[2] == 4 and w.shape[3] == 4
    ky_sets = {0: [3, 1], 1: [2, 0]}
    side = {0: (1, 0), 1: (0, 1)}  # (before, after) pad on that axis
    out = []
    for a in (0, 1):
        for b in (0, 1):
            w_sub = w[:, :, ky_sets[a], :][:, :, :, ky_sets[b]].permute(1, 0, 2, 3).contiguous()
            pt, pb = side[a]
            pl, pr = side[b]
            out.append((a, b, (pl, pr, pt, pb), w_sub))
    return out


def calculate_snr(reference, result) -> float:
    """SNR in dB between reference and result (handles DeviceTensor)."""
    if isinstance(reference, DeviceTensor):
        reference = reference.to_cpu()
    if isinstance(result, DeviceTensor):
        result = result.to_cpu()
    error = reference - result
    signal_power = (reference ** 2).mean()
    noise_power = (error ** 2).mean()
    if torch.isnan(reference).any() or torch.isnan(result).any():
        return float('-inf')
    if noise_power > 0:
        return (10 * torch.log10(signal_power / noise_power)).item()
    return float('inf')
