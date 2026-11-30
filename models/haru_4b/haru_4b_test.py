"""
Haru-4B (higurashi-ai/Haru-4B) on the accelerator: the Qwen3.5-4B backbone on FPGA.

This is the ACCELERATOR path. The 32-layer language model (24 Gated DeltaNet +
8 gated full-attention layers) runs end-to-end on the device, one position per
133 ms frame. The LM engine is forked from models/qwen3.5_2b/qwen3.5_2b_test.py
(same hybrid family); what changed for Haru:

  - Input is an EMBEDDING, not a token id: the host sums the text-token embedding
    and the two audio-projector outputs and writes the [2560] row to X_DRAM.
  - Output is the final-normed HIDDEN STATE [2560], read back each position. The
    text head (temperature / top-k / DRY, float32 PAD/EOP) and the MeanFlow audio
    head consume it on the host, so there is no on-chip LM head / HW argmax.
  - Linear attention has num_v_heads (32) = 2 x num_k_heads (16): q and k rows are
    L2-normed at 16 heads, then duplicated to 32 rows by one identity-stack matmul
    so the recurrence runs unchanged at 32 heads. The batched S update is chunked
    by half a URAM bank (4 chunks at 32 heads).
  - M=1 FP4 projections always take quantized_matmat_core (down_proj K=9216 >
    SCALE_BRAM_ELEMENTS uses its 32-wide strip path).
  - Vision, LM-head penalty, and the unified encoder+decoder bin are gone.

Not on the accelerator yet (host, via haru_4b_cpu_reference.py): audio projectors,
text sampling, MeanFlow head, VibeVoice codec.

Usage (repo root):
  # 1) golden from the CPU reference WITH the same FP4 weights the device uses
  python models/haru_4b/haru_4b_cpu_reference.py --lm-quant fp4 --dump-golden --speak-first \
      --reference models/test_samples/apex.wav --system-prompt "..."
  # 2) teacher-forced replay of that golden on the device, per-layer + per-frame SNR (default mode)
  python models/haru_4b/haru_4b_test.py --dev xdma0
  # 3) free-running duplex: wav in -> wav out, LM on FPGA, heads + codec on host
  python models/haru_4b/haru_4b_test.py --dev xdma0 --mode live --audio user.wav --reference voice.wav

Every run recompiles the single decoder program (one FPGA trigger per position);
quantized weights are cached in haru_4b_bin/params.bin.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# user_dma_core lives at src/template/ — add that to path.
_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parents[2]))

import user_dma_core                                  # noqa: E402
# The caller selects the device and reads HW_INFO before constructing engines.
# Importing a model must not replace that measured clock with a board default.

from user_dma_core import (                          # noqa: E402
    UnifiedEngine, DMA_DEVICE_H2C, DMA_DEVICE_C2H,
    UE_VECTOR_SIZE, TYPE,
    LALU_MODE, UE_MODE, URAM_SECTION, URAM_WRITE_SRC, BROADCAST_MODE,
    MEMCPY_TYPE, URAM_START_ADDR, URAM_NEAR_FULL_ELEMENTS,
    DRAM_ACTIVATION_ADDR,
    LALU_CLAMP_RELU_A, LALU_CLAMP_RELU_B,
    ue_35bit_addr_shifter, set_dma_device, INSTRUCTION_SIZE_BYTES,
)

BF16 = 2
CONFIG_PATH = _THIS.parent / "haru_4b_config.json"


# ============================================================================
# FP4_64 quantization (E2M1, block_size=64)
# ============================================================================

_FP4_E2M1_TABLE = torch.tensor(
    [ 0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.bfloat16)


def quantize_fp4_64(tensor: torch.Tensor):
    """FP4 E2M1 quantization, 64-element block size.
    Returns (scales [n_blocks] bf16, packed_data [n_blocks*32] uint8)."""
    x = tensor.to(torch.bfloat16).cpu().flatten()
    n_blocks = int(np.ceil(x.numel() / 64))
    if x.numel() % 64 != 0:
        x = F.pad(x, (0, n_blocks * 64 - x.numel()))
    blocks = x.view(n_blocks, 64)
    fp4_max = torch.tensor(6.0, dtype=torch.bfloat16)
    scales = (blocks.abs().max(dim=1).values / fp4_max).clamp(min=1e-8).to(torch.bfloat16)
    scaled = (blocks / scales[:, None]).to(torch.bfloat16)
    codes = torch.argmin(torch.abs(scaled.unsqueeze(-1) - _FP4_E2M1_TABLE),
                         dim=-1).to(torch.uint8).numpy().flatten()
    if len(codes) % 2:
        codes = np.pad(codes, (0, 1))
    packed = (codes[0::2] & 0x0F) | ((codes[1::2] & 0x0F) << 4)
    return scales, torch.from_numpy(packed.astype(np.uint8))



# LM weight codec: "fp4" (FP4 E2M1, 4 bits) or "int8" (the IF8 INT path, 8 bits).  main()
# sets it from --lm-quant.  Measured against the unquantized model (teacher-forced fp32
# hidden state): FP4 4 dB, the best 4-bit variant 7 dB, int8 29 dB -- the 4-bit LM is
# not usable for conversation, so int8 is what a demo runs.  int8 doubles the LM weight
# bytes (1.77 -> 3.55 GiB): --engines 8 only, the weights exist only as per-engine shards.
LM_QUANT = "fp4"


def quantize_lm_64(w: torch.Tensor):
    """(scales bf16 [N*K/64], data uint8) for one LM projection in the LM_QUANT codec."""
    if LM_QUANT == "fp4":
        return quantize_fp4_64(w)
    if LM_QUANT == "fit4":
        # 4-bit weights FITTED to the original model off-device (same IF4 container: per block
        # INT4 or FP4 levels, scale sign picks).  They are loaded from params_fit4.bin /
        # stages_fit4.bin, never produced here.
        raise RuntimeError("fit4 weight caches are missing: they are exported, not quantized on the fly")
    import quant_lib
    data, scale = quant_lib.quantize_int8(w.float())
    scales = torch.from_numpy(np.frombuffer(scale, dtype=np.int16).copy()).view(torch.bfloat16)
    return scales, torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())


def quantize_part_64(w: torch.Tensor, part: str):
    """Stage weights: with LM_QUANT == "int8" the flow head and the codec DECODER are int8
    too (FP4 costs them 6 dB / 14 dB against the unquantized model, int8 30 / 36 dB);
    the codec encoder (29 dB in FP4) and the text head (26 dB logits) stay FP4."""
    keep = LM_QUANT if part in ("flow", "decoder") else "fp4"
    if keep == "fp4":
        return quantize_fp4_64(w)
    return quantize_lm_64(w)


class _NoiseFilterStdout:
    NOISE = (
        "M_chunk", "N_chunk", "While-loop body size",
        "Layer norm PBI outer loop body size",
        "URAM_A usage", "URAM_B usage", "Total Theoretical FLOPS",
        "Chunk size:", "Capture ", "Writing ", "Successfully wrote",
        "Capture buffer cleared", "init_unified_engine", "Unified Engine init",
        "FPGA DRAM read/write", "Dram read/write test",
        "Software reset complete", "address 0x", "HW version",
        "/dev/xdma0", "register access",
        # Per-op core-function compile logs (DRAM-core-cleanup naming; keep in
        # sync with user_dma_core.py so the compile phase stays quiet).
        "unified_attention_core", "outer loop body size", "while-loop body size",
        "phased loop sizes", "loop body=", "single-strip straight-line",
        # Per-step program-execute / latency / DMA chatter (fires every decode
        # step). Matches how the other models go quiet during compile+decode;
        # errors, warnings and the progress dots still pass through.
        "Execute program start", "Program started",
        "Total program execution latency", "Report FLOPS",
        "Instruction count:", "Latency in cycles",
        "program instructions to DRAM", "[DMA cache hit]",
        "Please consider using DeviceTensor",
        "total_size:", "memcpy_length_bytes", "stride_bytes_per_chunk",
        "stride_jump_bytes", "Using program DRAM address",
        "Using provided program DRAM address", "flops:",
        "scale bytes", "Quantized matrix and scales",
    )

    def __init__(self, dest):
        self.dest, self.buf = dest, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if not any(tok in line for tok in self.NOISE):
                self.dest.write(line + "\n")

    def flush(self):
        self.dest.flush()


@contextlib.contextmanager
def _quiet():
    saved = sys.stdout
    sys.stdout = _NoiseFilterStdout(saved)
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stdout = saved


# ============================================================================
# Haru4bUnifiedEngine — merges identity caching and eps-padded RMSNorm
# ============================================================================

class Haru4bUnifiedEngine(UnifiedEngine):
    """FPGA engine for Haru-4B's language model (Qwen3.5-4B text backbone).

    Overrides:
      - bf16_transpose_core / flash_attention_core_cached: reuse one cached
        8-KB identity slot instead of allocating per call.
      - dma_write: silently drop duplicate writes to the identity slot.
      - rms_norm_core_dram: pad the row with sqrt(N·eps) so the HW RSQRT gives
        1/sqrt(mean(x²) + eps) — HF-exact numerics without touching the HW API.
    """

    _IDENTITY_MAT_BYTES = UE_VECTOR_SIZE * UE_VECTOR_SIZE * 2   # 8192 B

    def __init__(self, *args, config_path: str = None, multi_core: int = 1, **kwargs):
        if not isinstance(multi_core, int) or multi_core < 1:
            raise ValueError("multi_core must be a positive integer")
        self.multi_core = multi_core
        self._decode_sharder = None
        self.controller_decoder = None
        self._identity_matrix_cache = {}
        self._decode_windows = None
        if multi_core > 1:
            from multi_engine_shard import model_multicore_layout
            # Haru's shared model is 4 GiB (params 3.125 / tensor 0.5 / program 0.375),
            # directly above the 512 MiB private windows: 8 engines on the 8 GiB U50
            # use 0-4 GiB for the windows and 4-8 GiB for the model.
            if LM_QUANT == "int8":
                # 8-bit LM: 429 MB of LM shards per engine (+107 MB for the other stages)
                # no longer fit a 512 MiB window, and no shared copy of the LM exists.
                # 8 x 704 MiB windows (0 - 5.5 GiB), then a 2.5 GiB shared map:
                # params 1.75 GiB (stage weights + the LM's bf16 parts), tensor 0.44, program 0.31.
                from multi_engine_shard import sequential_windows
                if multi_core != 8 or user_dma_core.AVAILABLE_DRAM_SIZE_GB != 8:
                    raise ValueError("--lm-quant int8 needs --engines 8 on the 8 GiB board")
                window = 0x2C00_0000
                self._decode_windows = sequential_windows(multi_core, window)
                model_base, model_bytes = multi_core * window, 0xA000_0000
                tensor_off, program_off = 0x7000_0000, 0x8C00_0000
            else:
                self._decode_windows, model_base = model_multicore_layout(multi_core, model_bytes=4 << 30)
                model_bytes, tensor_off, program_off = 4 << 30, 0xC8000000, 0xE8000000
            layout = dict(params_dram_base=model_base,
                          tensor_dram_base=model_base + tensor_off,
                          program_dram_base=model_base + program_off)
            if any(key in kwargs and kwargs[key] != value for key, value in layout.items()):
                raise ValueError("multicore requires the controller-reserved model layout")
            kwargs.update(layout)
            self._model_end = model_base + model_bytes
        else:
            self._model_end = 4 << 30
        self._identity_dram_addr = None
        self._identity_dram_written = False
        self._eps_tail_cache: Dict[Tuple[int, float], Tuple[int, int]] = {}
        # Cache for recurrent_gated_delta_rule_core: each entry stores the
        # Instruction list emitted during the first (recording) call for a
        # given key, plus a list of scalar patch points so subsequent calls
        # can just mutate α/β/k scalar bits and splice the instructions into
        # the capture buffer — skipping ~37K Python broadcast_mul calls.
        self._rec_cache: Dict[tuple, dict] = {}
        # Cache for every other primitive emission: across decode steps every
        # `run_*` helper is called with byte-identical addresses/args (tensor
        # DRAM alloc is deterministic after reset, params DRAM is pre-written),
        # so the instructions they emit are byte-identical too.  First call
        # records the span; subsequent calls splice it.
        self._primitive_cache: Dict[tuple, list] = {}
        # Per-capture DRAM-write cache: avoids re-uploading byte-identical
        # instruction buffers to the FPGA.  Keyed by the _exec_captured call
        # index within a decode step.  `_current_capture_has_patches` is set
        # by _replay_recurrence and tells _exec_captured to re-write instead
        # of reusing the cached DRAM image.
        self._exec_cache: Dict[int, int] = {}
        # Pre-serialized byte-buffer cache for patched captures.  Captured on
        # first execution, then mutated in place per step (skipping the
        # Instruction.get_bytes() serialization loop — ~60 ms/capture).
        # Entry: {bytes: bytearray, scalar_byte_patches: [(byte_offset, kind,
        # t, h, i_or_-1), ...]}.  Populated by the recurrence replay path.
        self._patched_bytes_cache: Dict[int, dict] = {}
        self._exec_idx = 0
        self._current_capture_has_patches = False
        # Pending scalar-patch batch for the active capture: list of
        # (byte_offset, kind, t, h, i_or_-1, alpha_ref, beta_ref, k_ref).
        # Enqueued by _replay_recurrence and applied by _exec_captured.
        self._pending_scalar_patches: list = []
        # Accumulated HW latency (µs) across all captures of the current
        # prefill/decode step.  Reset by prefill() / decode_step(); read by
        # generate() to compute FPGA-accurate GFLOP/s.
        self._step_hw_latency_us = 0.0
        # Option B: single-hardware-trigger compile mode (Gemma3-compatible API).
        self._compile_mode: bool = False
        self._profile_compile: bool = False
        self._profile_checkpoints: list = []
        self._ISA_POS_K_REG    = 1   # reg 1: V_CACHE_SIZE_REG — pos_start * row_bytes
        self._ISA_TMP_REG      = 2   # reg 2: TMP_REG — destination of add_imm / overwrite source
        self._ISA_POS_ROPE_REG = 3   # reg 3: ROPE_SIZE_REG — pos_start * rot_dim * BF16
        self._decoder_prog_addr: int = 0
        self._decoder_prog_size: int = 0
        self._decoder_X_dram: int = 0
        self._decoder_final_norm_dram: int = 0
        # Full-4 GB DRAM layout (like gemma4): params 0x0–0xB0000000 = 2.75 GB.
        # The kernel default base (0x80000000) gives only 768 MB of params, which
        # the layer weights (~706 MB) + the on-chip FP4 LM head (~258 MB) = ~964 MB
        # overflow into tensor DRAM (0xB0000000) — corrupting the KV/S caches →
        # NaN.  Tensor/program bases stay at the kernel defaults (0xB0000000 /
        # 0xD0000000); the small unified bin lives at 0xD0000000.
        kwargs.setdefault("params_dram_base", 0x00000000)
        super().__init__(*args, **kwargs)
        with open(config_path or CONFIG_PATH) as f:
            self._cfg = json.load(f)
        lm = self._cfg["lm"]
        fa, la = lm["full_attn"], lm["linear_attn"]
        self.num_layers       = lm["num_layers"]
        self.hidden_size      = lm["hidden_size"]
        self.mlp_dim          = lm["intermediate_size"]
        self.full_head_dim    = fa["head_dim"]
        self.full_num_heads   = fa["num_heads"]
        self.full_num_kv_heads= fa["num_kv_heads"]
        self.full_rotary_dim  = fa["rotary_dim"]
        self.lin_num_v_heads  = la["num_v_heads"]
        self.lin_num_k_heads  = la["num_k_heads"]
        self.lin_head_k_dim   = la["head_k_dim"]
        self.lin_head_v_dim   = la["head_v_dim"]
        self.lin_key_dim      = la["key_dim"]
        self.lin_value_dim    = la["value_dim"]
        self.lin_conv_dim     = la["conv_dim"]
        self.linear_attn_layers = set(lm["linear_attn_layer_indices"])
        self.full_attn_layers   = set(lm["full_attn_layer_indices"])
        self.rope_theta = fa["rope_theta"]
        # DRAM address of every layer's output [H] in the compiled T=1 program
        # (recorded by _forward_range) for per-layer SNR readback.
        self._layer_out_dram: Dict[int, int] = {}
        self._rec_scratch: Dict[int, tuple] = {}      # worker engine -> (d_pre, b_pad)
        self._attn_scratch: Dict[int, int] = {}       # engine -> private attention scratch
        self._params_limit = self._tensor_dram_base
        self._check_decode_private_capacity()

    def _decode_projection_specs(self):
        """Original uploaded IF4 operands; fused KV is registered only once."""
        H, I = self.hidden_size, self.mlp_dim
        dparts = 1
        while I // dparts > user_dma_core.SCALE_BRAM_ELEMENTS:
            dparts *= 2
        for layer in range(self.num_layers):
            if layer in self.linear_attn_layers:
                shapes = (("Q_QKV", H, self.lin_conv_dim),
                          ("Q_Z", H, self.lin_value_dim),
                          ("Q_OUT", self.lin_value_dim, H),
                          ("Q_GATE", H, I), ("Q_UP", H, I)) + tuple(
                              (f"Q_DOWN_{i}", I // dparts, H) for i in range(dparts))
            else:
                q = self.full_num_heads * self.full_head_dim
                kv = self.full_num_kv_heads * self.full_head_dim
                shapes = (("Q_Q", H, 2 * q), ("Q_KV", H, 2 * kv),
                          ("Q_O", q, H), ("Q_G", H, I),
                          ("Q_U", H, I)) + tuple(
                              (f"Q_D_{i}", I // dparts, H) for i in range(dparts))
            for key, K, N in shapes:
                if K <= user_dma_core.SCALE_BRAM_ELEMENTS:   # Haru: down_proj K=9216 stays on the primary
                    yield layer, key, K, N

    def _check_decode_private_capacity(self):
        if self._decode_windows is None:
            return
        from multi_engine_shard import PrivateArena, can_split
        arena = PrivateArena(self.multi_core, windows=self._decode_windows)
        # Allocate the real packed-data and scale lengths before any DMA.
        for _, name, K, N in self._decode_projection_specs():
            if not can_split(N, self.multi_core):
                continue
            blocks, remainder = divmod(N // 64, self.multi_core)
            for index in range(self.multi_core):
                columns = (blocks + (index < remainder)) * 64
                arena.alloc_weights(index, columns * K // (1 if LM_QUANT == "int8" else 2), name)
                arena.alloc_weights(index, columns * K // 64 * 2, name + " scale")
        self._decode_private_weight_bytes = arena.usage()

    def _controller_layout(self):
        return {"version": 1, "engines": self.multi_core,
                "params_base": self._params_dram_base,
                "params_limit": self._params_limit,
                "program_base": self._program_dram_base, "model_end": self._model_end,
                "private_windows": ([list(w) for w in self._decode_windows]
                                    if self._decode_windows is not None else None)}

    def _decoder_cache_key(self):
        import hashlib
        root = _THIS.parents[2]
        sources = [_THIS, root / "user_dma_core.py", root / "multi_engine_decode.py",
                   root / "multi_engine_shard.py"]
        digest = hashlib.sha256()
        for path in sources:
            digest.update(path.read_bytes())
        digest.update(json.dumps(self._cfg, sort_keys=True, separators=(",", ":")).encode())
        return {"source_sha256": digest.hexdigest(), "max_context": self.max_context,
                "layout": self._controller_layout(),
                "axi_data_width_bits": user_dma_core.UE_AXI_DATA_WIDTH_BITS,
                "vector_elements": user_dma_core.UE_VECTOR_SIZE}

    def _ensure_decode_sharder(self):
        if self.multi_core == 1:
            return None
        if self._decode_sharder is None:
            from multi_engine_decode import ControllerShardedDecoder
            decoder = ControllerShardedDecoder(self, self.multi_core, self._decode_windows)
            # Row shards in this model are recurrence heads and codec time rows, both
            # addressed by bytes on >= 128-byte rows: the 64-row block rule does not apply.
            decoder.scheduler.allow_unaligned_rows = True
            for layer, name, K, N in self._decode_projection_specs():
                scale, weight = self._layer_weights[layer][name]
                if weight in self._lm_host_pairs:
                    # int8: each engine's column block goes host -> its private window.
                    scales_t, data_t, scale_key = self._lm_host_pairs.pop(weight)
                    assert scale_key == scale and data_t.numel() == K * N
                    sw = decoder.scheduler.shard_quantized_weight_from_bytes(
                        f"{layer}_{name}", data_t, scales_t.view(torch.uint8), K, N, 1, 0,
                        data_type=user_dma_core.TYPE.IF8, verbose=False)
                    decoder.weights[f"{layer}_{name}"] = sw
                    decoder._sources[weight] = (sw, 0, scale)
                    continue
                for address, size in ((weight, K * N // 2), (scale, K * N // 64 * 2)):
                    if not self._params_dram_base <= address < address + size <= self._params_limit:
                        raise ValueError(f"{name}: decode source escapes shared params")
                decoder.add_weight(f"{layer}_{name}",
                                   weight, scale, K, N, 1, 0)
            if self._lm_host_pairs:
                raise RuntimeError(f"{len(self._lm_host_pairs)} int8 LM weights were not sharded")
            self._decode_sharder = decoder
            self.controller_decoder = decoder
        return self._decode_sharder

    def _decode_projection_core(self, **kwargs):
        if self._compile_mode and self._decode_sharder is not None:
            result = self._decode_sharder.projection(**kwargs)
            if result is not None:
                return result
        if kwargs["B_DRAM_ADDR"] >= (1 << 48):
            raise RuntimeError("int8 LM weights exist only as per-engine shards: "
                               "compiled multi-engine decode only")
        return self.quantized_matmat_core(**kwargs)

    def _execute_decoder_program(self, timeout=300.0):
        if self._decode_sharder is not None:
            self._decode_sharder.scheduler.start_workers(self._lm_worker_programs)
        self.start_execute_from_dram(self._decoder_prog_addr)
        deadline = time.monotonic() + timeout
        while self.is_queue_busy():
            if time.monotonic() >= deadline:
                raise TimeoutError("Haru LM decoder did not halt")
            time.sleep(0.0001)
        latency = self.report_latency_in_us()
        if self._decode_sharder is not None:
            self._decode_sharder.wait(timeout)
        return latency

    def _profile_checkpoint(self, name: str) -> None:
        if not self._profile_compile:
            return
        self.generate_instruction_halt()
        self.pad_capture_to_64b_boundary()
        resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
        self._profile_checkpoints.append([name, f"0x{resume:X}"])

    def allocate_params_dram(self, size_bytes, label=None, align_bytes=64):
        limit = getattr(self, "_params_limit", self._tensor_dram_base)
        start = self._align_up(self._next_params_dram_addr, align_bytes)
        if size_bytes < 0 or start + size_bytes > limit:
            raise MemoryError("Qwen3.5 params exceed the reserved model region")
        return super().allocate_params_dram(size_bytes, label, align_bytes)

    def allocate_tensor_dram(self, size_bytes, label=None, align_bytes=64):
        start = self._align_up(self._tensor_dram_addr, align_bytes)
        if size_bytes < 0 or start + size_bytes > self._program_dram_base:
            raise MemoryError("Qwen3.5 tensors exceed the reserved model region")
        return super().allocate_tensor_dram(size_bytes, label, align_bytes)

    def allocate_program_dram(self, size_bytes, label=None, align_bytes=64):
        start = self._align_up(self._next_program_dram_addr, align_bytes)
        if size_bytes < 0 or start + self._align_up(size_bytes, align_bytes) > self._model_end:
            raise MemoryError("Qwen3.5 ISA exceeds the reserved model region")
        return super().allocate_program_dram(size_bytes, label, align_bytes)

    def write_captured_instructions_to_dram(self, start_addr=None):
        address = self.get_program_dram_addr() if start_addr is None else start_addr
        size = self._align_up(self.get_capture_instruction_size_bytes(), 64)
        if not self._program_dram_base <= address <= address + size <= self._model_end:
            raise MemoryError("Qwen3.5 instruction DMA exceeds the reserved model region")
        return super().write_captured_instructions_to_dram(address)

    def _preallocate_identity_matrix(self) -> None:
        if self._identity_dram_addr is not None:
            return
        self._identity_dram_addr = self.allocate_params_dram(self._IDENTITY_MAT_BYTES)
        eye = torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16)
        super().dma_write(DMA_DEVICE_H2C, self._identity_dram_addr,
                          eye, self._IDENTITY_MAT_BYTES)
        self._identity_dram_written = True

    def bf16_transpose_core(self, M, N, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, **kwargs):
        saved = self._next_params_dram_addr
        self._next_params_dram_addr = self._identity_dram_addr
        super().bf16_transpose_core(M=M, N=N,
                                    INPUT_DRAM_ADDR=INPUT_DRAM_ADDR,
                                    OUTPUT_DRAM_ADDR=OUTPUT_DRAM_ADDR,
                                    **kwargs)
        self._next_params_dram_addr = saved

    def flash_attention_core_cached(self, **kwargs):
        kwargs.pop("ATTN_P_DRAM_ADDR", None)
        kwargs.pop("gpr_bucket_idx", None)
        kwargs.pop("num_buckets", None)
        kwargs.pop("gpr_ret_id", None)
        seq_len = int(kwargs.pop("seq_len"))
        head_dim = int(kwargs["head_dim"])
        kwargs.setdefault("IDENTITY_DRAM_ADDR", self._identity_dram_addr)
        return self.unified_attention_core(
            batch=seq_len,
            aligned_seq_len=seq_len,
            head_dim=head_dim,
            Q_DRAM_ADDR=kwargs["Q_DRAM_ADDR"],
            K_DRAM_ADDR=kwargs["K_DRAM_ADDR"],
            V_DRAM_ADDR=kwargs["V_DRAM_ADDR"],
            BIAS_DRAM_ADDR=kwargs["BIAS_DRAM_ADDR"],
            OUTPUT_DRAM_ADDR=kwargs["OUTPUT_DRAM_ADDR"],
            SCRATCH_DRAM_ADDR=kwargs["SCRATCH_DRAM_ADDR"],
            IDENTITY_DRAM_ADDR=kwargs["IDENTITY_DRAM_ADDR"],
        )

    def dma_write(self, device, addr, data, size):
        if (self._identity_dram_written
                and self._identity_dram_addr is not None
                and addr == self._identity_dram_addr
                and size == self._IDENTITY_MAT_BYTES):
            return size
        return super().dma_write(device, addr, data, size)

    def wait_queue(self, timeout_seconds: float = 5.0) -> None:
        """Busy-wait override.  The base class sleeps 10 ms between polls,
        and even an exponential backoff leaves ~10 ms of slack per capture
        when the FPGA completes mid-quantum.  At 60+ captures per decode
        step that's ~700 ms of pure sleep on the critical path.  Busy-
        checking burns one CPU core but is_queue_busy() is a single PCIe
        register read (~1 µs), so we poll at near-zero slack overhead."""
        start = time.time()
        while self.is_queue_busy():
            if time.time() - start >= timeout_seconds:
                print(f"wait_queue timed out after {timeout_seconds:.1f}s")
                return

    # ---- Compile-mode capture overrides (Option B) -------------------------
    def start_capture(self):
        if self._compile_mode:
            return  # global capture already open; don't reset the buffer
        super().start_capture()

    def stop_capture(self):
        if self._compile_mode:
            return  # keep accumulating; closed explicitly in compile_decoder
        super().stop_capture()

    def isa_add_set_core(self, reg: int, value: int) -> None:
        """Compile and execute a mini-program that sets ISA register `reg`
        to `value`.  The register persists until the next set call, so call
        once per decode step before `start_execute_from_dram`.
        Only valid when NOT in compile mode (_compile_mode must be False)."""
        prog_addr = self.get_program_dram_addr()
        self.clear_capture_buffer()
        super().start_capture()
        self.generate_instruction_add_set(reg, value)
        self.generate_instruction_halt()
        super().stop_capture()
        self.write_captured_instructions_to_dram(prog_addr)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.start_execute_from_dram(prog_addr)
        self.wait_queue(2.0)
        self.clear_capture_buffer()

    def _set_position_regs(self, pos: int) -> None:
        """Both per-position ISA registers (KV-cache row, RoPE table row) in ONE mini-program
        written to a fixed slot (isa_add_set_core is one program, one DRAM allocation, per
        register per step)."""
        if getattr(self, "_pos_prog_addr", None) is None:
            self._pos_prog_addr = self.get_program_dram_addr()
            self.allocate_program_dram(4 * INSTRUCTION_SIZE_BYTES)
        self.clear_capture_buffer()
        UnifiedEngine.start_capture(self)
        self.generate_instruction_add_set(self._ISA_POS_K_REG,
                                          ue_35bit_addr_shifter(pos * self.full_head_dim * BF16))
        self.generate_instruction_add_set(self._ISA_POS_ROPE_REG,
                                          ue_35bit_addr_shifter(pos * self.full_rotary_dim * BF16))
        self.generate_instruction_halt()
        UnifiedEngine.stop_capture(self)
        self.write_captured_instructions_to_dram(self._pos_prog_addr)
        self.start_execute_from_dram(self._pos_prog_addr)
        while self.is_queue_busy():
            pass
        self.clear_capture_buffer()

    # ---- RMSNorm with eps via padding trick --------------------------------
    def _build_eps_tail(self, N: int, eps: float) -> Tuple[int, int]:
        key = (N, eps)
        if key in self._eps_tail_cache:
            return self._eps_tail_cache[key]
        row_size = (N + 1 + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        tail_len = row_size * UE_VECTOR_SIZE - N
        tail = torch.zeros(tail_len, dtype=torch.float32)
        tail[0] = math.sqrt(N * eps)
        tail_bf = tail.to(torch.bfloat16).contiguous().cpu()
        addr = self.allocate_params_dram(tail_len * 2)
        super().dma_write(DMA_DEVICE_H2C, addr, tail_bf, tail_len * 2)
        self._eps_tail_cache[key] = (addr, tail_len)
        return self._eps_tail_cache[key]

    def rms_norm_core_dram(self, M: int, N: int,
                           A_DRAM_ADDR: int, OUTPUT_DRAM_ADDR: int,
                           GAMMA_DRAM_ADDR: int, eps: float = 1e-6) -> None:
        bpe = 2
        tail_addr, tail_len = self._build_eps_tail(N, eps)
        N_pad = N + 1
        padded_row_size = (N_pad + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        vector_sram = 0x00000
        gamma_sram  = 0x80000

        self.accelerator_memory_to_sram(GAMMA_DRAM_ADDR, gamma_sram, N)
        # Hoist the tail-pad load out of the per-row loop: the tail is the
        # same constant [sqrt(N*eps), 0, 0, ...] for every row of this call,
        # and the per-row DMA only writes positions 0..N-1 so the pad at
        # positions N..N+tail_len-1 is preserved across iterations.
        self.accelerator_memory_to_sram(
            tail_addr, vector_sram + N * bpe, tail_len)
        for i in range(M):
            self.accelerator_memory_to_sram(
                A_DRAM_ADDR + i * N * bpe, vector_sram, N)
            vu_type, vu_addr = self.sram_address_to_uram_address(vector_sram)
            self.ue_arithmetic_op(
                0, 0, 1, 0, 0,
                LALU_MODE.MODE_RSQRT.value,
                self.float_to_bf19(float(math.sqrt(N))),
                vu_type, 0, 0,
                URAM_WRITE_SRC.URAM_WB_DISABLE.value,
                UE_MODE.RMS, 0, vu_addr, 0, padded_row_size, 0, 0, 0,
            )
            self.start_queue_broadcast(
                UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                vector_sram, vector_sram, N)
            self.eltwise_mul_core(vector_sram, gamma_sram, vector_sram, N)
            self.sram_to_accelerator_memory(
                vector_sram, OUTPUT_DRAM_ADDR + i * N * bpe, N)

    # ---- Cached recurrence: emit ONCE, patch scalars per step --------------
    def recurrent_gated_delta_rule_core(self, T, num_heads, Dk, Dv,
                                        Q_DRAM_ADDR, K_DRAM_ADDR, V_DRAM_ADDR,
                                        S_DRAM_ADDR, OUT_DRAM_ADDR,
                                        SCRATCH_DRAM_ADDR,
                                        alpha_host, beta_host, k_host,
                                        alpha_on_fpga: bool = False,
                                        beta_on_fpga: bool = False,
                                        k_on_fpga: bool = False):
        """Drop-in replacement for UnifiedEngine.recurrent_gated_delta_rule_core.

        For T=1 (decode hot path), α/β come from DRAM via RMS+RSQRT loader
        (host uploads y=1/s; HW computes 1/|y|=s → LALU; broadcast_mul reads
        LALU_RESULT / LALU_RESULT_NEGATE).  k[i] stays baked.
        For T>1 (prefill, one-shot), everything stays baked — no need to
        pay the per-(t,h) RMS+RSQRT overhead for a throwaway emission.

        alpha_on_fpga=True: α values were written to alpha_dram by the FPGA
        pipeline above; skip the host α upload.
        beta_on_fpga=True: β values were written to beta_dram by the FPGA
        pipeline above; skip the host β upload.
        k_on_fpga=True: k values were written to k_pad_dram by the FPGA
        pipeline above; skip the host k upload.
        """
        key = (T, num_heads, Dk, Dv,
               Q_DRAM_ADDR, K_DRAM_ADDR, V_DRAM_ADDR,
               S_DRAM_ADDR, OUT_DRAM_ADDR, SCRATCH_DRAM_ADDR)
        entry = self._rec_cache.get(key)
        if entry is None:
            start_in_capture = self.capture_count
            self._rec_cache[key] = self._record_recurrence(
                T, num_heads, Dk, Dv,
                Q_DRAM_ADDR, K_DRAM_ADDR, V_DRAM_ADDR,
                S_DRAM_ADDR, OUT_DRAM_ADDR, SCRATCH_DRAM_ADDR,
                alpha_host, beta_host, k_host)
            if self._rec_cache[key].get('runtime_ab'):
                if alpha_on_fpga and beta_on_fpga:
                    pass  # both α and β written by FPGA pipelines
                elif alpha_on_fpga:
                    self._upload_runtime_beta_only(self._rec_cache[key], beta_host)
                else:
                    self._upload_runtime_ab(self._rec_cache[key],
                                            alpha_host, beta_host)
            if self._rec_cache[key].get('runtime_k') and not k_on_fpga:
                self._upload_runtime_k(self._rec_cache[key], k_host)
            patches = self._rec_cache[key]['patches']
            if patches:
                self._pending_scalar_patches.append(
                    ('rec', start_in_capture, patches,
                     alpha_host, beta_host, k_host))
                self._current_capture_has_patches = True
            return
        self._replay_recurrence(entry, alpha_host, beta_host, k_host,
                                alpha_on_fpga=alpha_on_fpga,
                                beta_on_fpga=beta_on_fpga,
                                k_on_fpga=k_on_fpga)

    def _upload_runtime_ab(self, entry, alpha_host, beta_host) -> None:
        """Compute y = 1/s bf16-padded into [T, num_heads, 64] blocks (only
        position 0 populated) and DMA-upload to the entry's α/β DRAM slots."""
        T = entry['T']; H = entry['num_heads']
        ab_bytes = T * H * UE_VECTOR_SIZE * 2
        alpha_np = alpha_host.detach().float().cpu().numpy()
        beta_np  = beta_host.detach().float().cpu().numpy()
        eps = 1e-6
        y_alpha = (1.0 / np.clip(alpha_np, eps, None)).astype(np.float32)
        y_beta  = (1.0 / np.clip(beta_np,  eps, None)).astype(np.float32)
        pad_a = np.zeros((T, H, UE_VECTOR_SIZE), dtype=np.float32)
        pad_b = np.zeros((T, H, UE_VECTOR_SIZE), dtype=np.float32)
        pad_a[:, :, 0] = y_alpha
        pad_b[:, :, 0] = y_beta
        pad_a_bf16 = torch.from_numpy(pad_a).to(torch.bfloat16).contiguous()
        pad_b_bf16 = torch.from_numpy(pad_b).to(torch.bfloat16).contiguous()
        self.dma_write(DMA_DEVICE_H2C, entry['alpha_dram'], pad_a_bf16, ab_bytes)
        self.dma_write(DMA_DEVICE_H2C, entry['beta_dram'],  pad_b_bf16, ab_bytes)

    def _upload_runtime_beta_only(self, entry, beta_host) -> None:
        """Upload only β to its DRAM slots (α already written by FPGA pipeline)."""
        T = entry['T']; H = entry['num_heads']
        ab_bytes = T * H * UE_VECTOR_SIZE * 2
        beta_np = beta_host.detach().float().cpu().numpy()
        eps = 1e-6
        y_beta = (1.0 / np.clip(beta_np, eps, None)).astype(np.float32)
        pad_b = np.zeros((T, H, UE_VECTOR_SIZE), dtype=np.float32)
        pad_b[:, :, 0] = y_beta
        pad_b_bf16 = torch.from_numpy(pad_b).to(torch.bfloat16).contiguous()
        self.dma_write(DMA_DEVICE_H2C, entry['beta_dram'], pad_b_bf16, ab_bytes)

    def _upload_runtime_k(self, entry, k_host) -> None:
        """Pad k to [T, num_heads, Dk, 64] with col 0 = k value, upload
        per-(t,h) head slabs to K_PAD_DRAM.  matmat_mul_core then reads
        A[Dk, 64] for each head from this buffer."""
        T = entry['T']; H = entry['num_heads']; Dk = entry['Dk']
        N = UE_VECTOR_SIZE
        k_np = k_host.detach().float().cpu().numpy()  # [T, H, Dk]
        pad_k = np.zeros((H, Dk, N), dtype=np.float32)
        # For T=1 decode, collapse the T dim; for T>1 we'd fall back to baked.
        pad_k[:, :, 0] = k_np[0]
        pad_k_bf16 = torch.from_numpy(pad_k).to(torch.bfloat16).contiguous()
        self.dma_write(DMA_DEVICE_H2C, entry['k_pad_dram'],
                       pad_k_bf16, H * Dk * N * 2)

    def _record_recurrence(self, T, num_heads, Dk, Dv,
                           Q_DRAM_ADDR, K_DRAM_ADDR, V_DRAM_ADDR,
                           S_DRAM_ADDR, OUT_DRAM_ADDR, SCRATCH_DRAM_ADDR,
                           alpha_host, beta_host, k_host) -> dict:
        """For T=1 (decode): emit runtime α/β recurrence using per-layer
        preallocated DRAM slots (see prepare_inference).  For T>1 (prefill):
        delegate to super() (baked scalars)."""
        if T == 1:
            return self._record_recurrence_runtime_ab(
                T, num_heads, Dk, Dv,
                Q_DRAM_ADDR, K_DRAM_ADDR, V_DRAM_ADDR,
                S_DRAM_ADDR, OUT_DRAM_ADDR, SCRATCH_DRAM_ADDR,
                alpha_host, beta_host, k_host)

        start_idx = self.capture_count
        super().recurrent_gated_delta_rule_core(
            T=T, num_heads=num_heads, Dk=Dk, Dv=Dv,
            Q_DRAM_ADDR=Q_DRAM_ADDR, K_DRAM_ADDR=K_DRAM_ADDR,
            V_DRAM_ADDR=V_DRAM_ADDR,
            S_DRAM_ADDR=S_DRAM_ADDR, OUT_DRAM_ADDR=OUT_DRAM_ADDR,
            SCRATCH_DRAM_ADDR=SCRATCH_DRAM_ADDR,
            alpha_host=alpha_host, beta_host=beta_host, k_host=k_host)
        end_idx = self.capture_count
        span = list(self.capture_buffer[start_idx:end_idx])
        scalar_inst_indices = [i for i, inst in enumerate(span)
                               if ((inst.words[5] >> 12) & 0xF) == UE_MODE.MUL_BROADCAST.value
                               and ((inst.words[7] >> 5) & 0x3) == 3]
        expected = T * num_heads * (3 + Dk)
        if len(scalar_inst_indices) != expected:
            raise RuntimeError(
                f"scalar count mismatch: {len(scalar_inst_indices)} vs {expected}")
        patches = []
        idx_iter = iter(scalar_inst_indices)
        for t in range(T):
            for h in range(num_heads):
                patches.append((next(idx_iter), 'alpha',    t, h, -1))
                patches.append((next(idx_iter), 'neg_beta', t, h, -1))
                patches.append((next(idx_iter), 'beta',     t, h, -1))
                for i in range(Dk):
                    patches.append((next(idx_iter), 'k', t, h, i))
        return {'instructions': span, 'patches': patches,
                'T': T, 'num_heads': num_heads, 'runtime_ab': False}

    def _record_recurrence_runtime_ab(self, T, num_heads, Dk, Dv,
                                      Q_DRAM_ADDR, K_DRAM_ADDR, V_DRAM_ADDR,
                                      S_DRAM_ADDR, OUT_DRAM_ADDR,
                                      SCRATCH_DRAM_ADDR,
                                      alpha_host, beta_host, k_host) -> dict:
        """Emit the T=1 Gated DeltaNet recurrence with runtime α/β/k.

        Pipeline overview (one decode token):
          Phase A (per head)    : αS := α · S_prev,  written in-place to S_DRAM.
          Phase B (batched)     : m_wide := k_all @ S_cache    (one wide matmul).
          Phase C (per head)    : δ, outer(δ,k), S_new := αS + outer.
                                  Step-4 transpose+matmul are SRAM-fused, no
                                  DRAM round-trip through b_pad/outer scratch.
          Phase D (batched)     : y_wide := q_all @ S_cache    (one wide matmul);
                                  diagonal blocks are extracted into OUT_DRAM
                                  via one strided gather DMA.

        Scalars are runtime-loaded into LALU via an RMS+RSQRT trick (host pre-
        uploads y = 1/x; HW computes 1/|y| = x back).  k is runtime-scattered
        into k_pad_dram by `_emit_k_pad_fpga` upstream.
        """
        bytes_per_element = 2
        N = UE_VECTOR_SIZE
        del SCRATCH_DRAM_ADDR  # unused in T=1 (Phase 1+2 dropped αS scratch)

        # SRAM layout used across the recurrence body:
        SA_MAT            = 0x00000   # URAM_A: S/m/etc loads
        SA_V              = 0x00400   # URAM_A: v load (step 3)
        SA_DELTA          = 0x00800   # URAM_A: δ (step 3 output / step 4 input)
        SA_OUTER          = 0x10000   # URAM_A: legacy slot (no longer used for T=1)
        SA_SCALAR_SCRATCH = 0x60000   # URAM_A: scalar→LALU staging
        SB_AS             = 0x80000   # URAM_B: αS load for step 5
        SB_NBM            = 0x90000   # URAM_B: -β·m intermediate (step 3)

        # Per-layer pre-allocated DRAM slots (indexed by S_DRAM_ADDR).
        alpha_dram = self._alpha_dram_by_s[S_DRAM_ADDR]
        beta_dram  = self._beta_dram_by_s[S_DRAM_ADDR]
        k_pad_dram = self._k_pad_dram_by_s[S_DRAM_ADDR]
        d_pre_dram = self._d_pre_dram_by_s[S_DRAM_ADDR]
        b_pad_dram = self._b_pad_dram_by_s[S_DRAM_ADDR]

        # SRAM addresses for the dot-product scalar-extraction trick.
        # Phase B/D matmul (M=16, K=128, N=2048) fills URAM_B rows 0..3967 with
        # B-chunks; SB_E0 must live above that so e_0 survives across phases
        # without needing per-phase reloads.  Row 4032 = byte 0xFE000 fits.
        SB_E0 = 0xFE000   # URAM_B row 4032: e_0 = [1, 0, ..., 0] selector
        SB_ID = 0xF0000   # URAM_B rows 3840..3903: eye(64), lane selectors for delta[i]
        SA_K  = 0x00C00   # URAM_A: this head's k row (broadcast source)
        NEG_INF, POS_INF = 0xFF80, 0x7F80

        # The phases below emit on E[0]: the primary for a single-engine compile, or each
        # engine in turn inside a head-sharded region (worker engines are plain
        # UnifiedEngine, so only base-class ops are used through E[0]).
        E = [self]
        EI = [0]

        def _emit_scalar_via_dot_product(slot_dram_addr: int) -> None:
            """Extract slot[0] (alpha or beta) from a 64-element slot into the LALU register
            via BF16_DOT_PRODUCT(slot, e_0) + CLAMP(0, +inf); the next broadcast_mul with
            BROADCAST_MODE.LALU_RESULT consumes it.  Needs e_0 in URAM_B at SB_E0."""
            e = E[0]
            e.accelerator_memory_to_sram(
                accelerator_dram_address=slot_dram_addr,
                sram_address=SA_SCALAR_SCRATCH,
                element_size=N)
            v_type, v_addr = e.sram_address_to_uram_address(SA_SCALAR_SCRATCH)
            m_type, m_addr = e.sram_address_to_uram_address(SB_E0)
            assert v_type == URAM_SECTION.URAM_A
            assert m_type == URAM_SECTION.URAM_B
            e.ue_arithmetic_op(
                0, 0, 1,
                LALU_CLAMP_RELU_A, LALU_CLAMP_RELU_B,
                LALU_MODE.CLAMP.value,
                0,
                URAM_SECTION.URAM_A.value,
                0, 0,
                URAM_WRITE_SRC.URAM_WB_DISABLE.value,
                UE_MODE.BF16_DOT_PRODUCT,
                0,
                v_addr, m_addr,
                1, 0, 64, 1,
            )

        # Q/K rows are per KEY head when the layer skipped the row duplication:
        # value head h reads row h // QK_REP.
        QK_REP = getattr(self, "_rec_qk_rep", 1)
        SA_AVEC = SA_SCALAR_SCRATCH              # alpha[0..63], one 64-lane row
        SA_BVEC = SA_SCALAR_SCRATCH + N * 2      # beta[0..63]

        def _lane_to_lalu(vec_sram: int, lane: int, lo: int = LALU_CLAMP_RELU_A) -> None:
            """LALU := vec[lane] (dot product with eye row `lane`, clamped to [lo, +inf])."""
            e = E[0]
            _, v_row = e.sram_address_to_uram_address(vec_sram)
            _, m_row = e.sram_address_to_uram_address(SB_ID + lane * N * 2)
            e.ue_arithmetic_op(
                0, 0, 1, lo, POS_INF, LALU_MODE.CLAMP.value, 0,
                URAM_SECTION.URAM_A.value, 0, 0,
                URAM_WRITE_SRC.URAM_WB_DISABLE.value,
                UE_MODE.BF16_DOT_PRODUCT, 0, v_row, m_row, 1, 0, 64, 1)

        start_idx = self.capture_count

        # S layout invariant: stored TRANSPOSED as [Dv, Dk] per head, so the k.S and q.S
        # matvecs read B = S directly and the outer product is [Dv, Dk] to match.
        BPE = bytes_per_element
        S_HEAD_BYTES = Dk * Dv * BPE
        WIDE_HEAD_STRIDE = (num_heads + 1) * Dv * BPE      # per-head slot of m in _m_wide_dram
        SA_BPAD_FROM_TRANSPOSE = 0x02000   # where bf16_transpose_core leaves its output
        SA_OUTER_FROM_MATMUL   = 0x06000   # where _emit_step4_matmul_sram_A leaves its output

        def _scratch():
            """(d_pre, b_pad) for the engine emitting now: the layer's own buffers on the
            primary, a private zeroed pair on each worker (both are WRITTEN per head)."""
            if E[0] is self:
                return d_pre_dram, b_pad_dram
            if EI[0] not in self._rec_scratch:
                d = self.allocate_tensor_dram(N * Dv * BPE)
                self.dma_write(DMA_DEVICE_H2C, d, _bf(torch.zeros(N * Dv)), N * Dv * BPE)
                self._rec_scratch[EI[0]] = (d, self.allocate_tensor_dram(Dv * N * BPE))
            return self._rec_scratch[EI[0]]

        # ---- Phase A: S[h] *= alpha[h], in place ---------------------------------
        def _phase_A_alpha_S(t: int, heads) -> None:
            e = E[0]
            e.accelerator_memory_to_sram(self._e0_dram, SB_E0, N)
            if _REC_BROADCAST_OUTER:
                e.accelerator_memory_to_sram(self._eye64_dram, SB_ID, N * N)
                e.accelerator_memory_to_sram(self._rec_ab_vec[S_DRAM_ADDR][0], SA_AVEC, N)
            for h in heads:
                S_h        = S_DRAM_ADDR + h * S_HEAD_BYTES
                alpha_slot = alpha_dram  + (t * num_heads + h) * N * BPE
                e.accelerator_memory_to_sram(S_h, SA_MAT, Dk * Dv)
                if _REC_BROADCAST_OUTER:
                    _lane_to_lalu(SA_AVEC, h)
                else:
                    _emit_scalar_via_dot_product(alpha_slot)
                e.start_queue_broadcast(
                    UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                    SA_MAT, SA_MAT, Dk * Dv)
                e.sram_to_accelerator_memory(SA_MAT, S_h, Dk * Dv)

        # ---- Phase B: m[h] = k[h] @ (alpha S)[h]: one M=1 matvec per head ---------
        # (The inherited wide [H, H*Dv] matmul computed every head pair and kept the
        # diagonal: 32x the needed work at 32 heads.)
        def _phase_B_m_wide(t: int, heads) -> None:
            K_BASE = K_DRAM_ADDR + t * num_heads * Dk * BPE
            for h in heads:
                E[0].matmat_mul_core(M=1, K=Dk, N=Dv,
                                     A_DRAM_ADDR=K_BASE + (h // QK_REP) * Dk * BPE,
                                     B_DRAM_ADDR=S_DRAM_ADDR + h * S_HEAD_BYTES,
                                     OUTPUT_DRAM_ADDR=self._m_wide_dram + h * WIDE_HEAD_STRIDE,
                                     is_B_quantized=False)

        # ---- Phase C: delta = beta (v - m); outer(delta, k) -> _outer_wide_dram[h] --
        def _phase_C_per_head(t: int, h: int) -> None:
            e = E[0]
            dpre, bpad = _scratch()
            v_addr     = V_DRAM_ADDR + (t * num_heads + h) * Dv * BPE
            beta_slot  = beta_dram   + (t * num_heads + h) * N * BPE
            m_h_addr   = self._m_wide_dram + h * WIDE_HEAD_STRIDE
            head_k_pad = k_pad_dram + h * Dk * N * BPE

            e.accelerator_memory_to_sram(m_h_addr, SA_MAT, Dv)
            e.accelerator_memory_to_sram(v_addr,   SA_V,   Dv)
            if _REC_BROADCAST_OUTER:
                _lane_to_lalu(SA_BVEC, self._rec_ab_vec[S_DRAM_ADDR][2] + h)
            else:
                _emit_scalar_via_dot_product(beta_slot)
            e.start_queue_broadcast(
                UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                SA_V, SA_DELTA, Dv)
            e.start_queue_broadcast(
                UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT_NEGATE,
                SA_MAT, SB_NBM, Dv)
            e.eltwise_add_core(SA_DELTA, SB_NBM, SA_DELTA, Dv)

            if _REC_BROADCAST_OUTER:
                # S[h] = (alpha S)[h] + outer(delta, k), row i = delta[i] * k: delta[i] goes
                # to the LALU by a dot product with eye row i, then one broadcast multiply
                # of the k row.  No lane-0 scatter of k or delta, no K=64 matmul (64 MACs
                # per state element for one useful product), and the update is added and
                # stored here, so Phase E and the outer buffer drop out.
                e.accelerator_memory_to_sram(K_DRAM_ADDR + (h // QK_REP) * Dk * BPE, SA_K, Dk)
                a_type, _ = e.sram_address_to_uram_address(SA_DELTA)
                assert a_type == URAM_SECTION.URAM_A
                for i in range(Dv):
                    _lane_to_lalu(SA_DELTA + (i // N) * N * BPE, i % N, lo=NEG_INF)
                    e.start_queue_broadcast(
                        UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                        SA_K, SA_OUTER + i * Dk * BPE, Dk)
                S_h = S_DRAM_ADDR + h * S_HEAD_BYTES
                e.accelerator_memory_to_sram(S_h, SB_AS, Dk * Dv)
                e.eltwise_add_core(SA_OUTER, SB_AS, SA_OUTER, Dk * Dv)
                e.sram_to_accelerator_memory(SA_OUTER, S_h, Dk * Dv)
                return

            e.sram_to_accelerator_memory(SA_DELTA, dpre, Dv)
            if e is self:
                self.bf16_transpose_core(M=N, N=Dv, INPUT_DRAM_ADDR=dpre, OUTPUT_DRAM_ADDR=bpad)
            else:
                e.bf16_transpose_core(M=N, N=Dv, INPUT_DRAM_ADDR=dpre, OUTPUT_DRAM_ADDR=bpad,
                                      IDENTITY_DRAM_ADDR=self._identity_dram_addr)
            _emit_step4_matmul_sram_A(
                e,
                B_DRAM=head_k_pad,
                A_sram_addr=SA_BPAD_FROM_TRANSPOSE,
                out_sram_addr=SA_OUTER_FROM_MATMUL,
                M=Dv, K=N, N=Dk)
            e.sram_to_accelerator_memory(SA_OUTER_FROM_MATMUL,
                                         self._outer_wide_dram + h * Dk * Dv * BPE, Dk * Dv)

        # ---- Phase E: S[h] = (alpha S)[h] + outer[h], half a URAM bank per chunk ----
        def _phase_E_S_new_batched(t: int, heads) -> None:
            if _REC_BROADCAST_OUTER:
                return                                        # done per head in Phase C
            e = E[0]
            per = max(1, 131072 // (Dk * Dv))                 # heads per chunk
            for c0 in range(0, len(heads), per):
                h = heads[c0]
                n = min(per, len(heads) - c0) * Dk * Dv
                off = h * S_HEAD_BYTES
                e.accelerator_memory_to_sram(self._outer_wide_dram + off, SA_MAT, n)
                e.accelerator_memory_to_sram(S_DRAM_ADDR + off, SB_AS, n)
                e.eltwise_add_core(SA_MAT, SB_AS, SA_MAT, n)
                e.sram_to_accelerator_memory(SA_MAT, S_DRAM_ADDR + off, n)

        # ---- Phase D: y[h] = q[h] @ S_new[h], straight into OUT_DRAM ----------------
        def _phase_D_y_wide(t: int, heads) -> None:
            Q_BASE = Q_DRAM_ADDR  + t * num_heads * Dk * BPE
            O_BASE = OUT_DRAM_ADDR + t * num_heads * Dv * BPE
            for h in heads:
                E[0].matmat_mul_core(M=1, K=Dk, N=Dv,
                                     A_DRAM_ADDR=Q_BASE + (h // QK_REP) * Dk * BPE,
                                     B_DRAM_ADDR=S_DRAM_ADDR + h * S_HEAD_BYTES,
                                     OUTPUT_DRAM_ADDR=O_BASE + h * Dv * BPE,
                                     is_B_quantized=False)

        # ---- Fused form: one S load and one S store per head, nothing else via DRAM ----
        # S' = alpha S is written straight into URAM_B, where the k.S' matvec reads it;
        # the update is added there too, so q.S_new reads it in place.  The engine's
        # k / q / v rows are loaded once and its y rows stored once.  (The phased form
        # moved every head's 32 KB state through DRAM six times per step.)
        FA_S, FA_OUTER = 0x00000, 0x10000                    # URAM_A
        FA_K, FA_Q, FA_V, FA_Y = 0x20000, 0x24000, 0x28000, 0x2C000
        FA_M, FA_D = 0x30000, 0x30400
        FB_S, FB_NBM, FB_SNEW = 0x80000, 0x90000, 0xA0000    # URAM_B

        def _fused_heads(t: int, heads) -> None:
            e = E[0]
            assert T == 1 and len(heads) * Dv * BPE <= 0x4000
            h0, n = heads[0], len(heads)
            kr0 = h0 // QK_REP
            nkr = (heads[-1] // QK_REP) - kr0 + 1
            alpha_vec, beta_vec, beta_lane0 = self._rec_ab_vec[S_DRAM_ADDR]
            e.accelerator_memory_to_sram(self._eye64_dram, SB_ID, N * N)
            e.accelerator_memory_to_sram(alpha_vec, SA_AVEC, N)
            e.accelerator_memory_to_sram(beta_vec, SA_BVEC, N)
            e.accelerator_memory_to_sram(K_DRAM_ADDR + kr0 * Dk * BPE, FA_K, nkr * Dk)
            e.accelerator_memory_to_sram(Q_DRAM_ADDR + kr0 * Dk * BPE, FA_Q, nkr * Dk)
            e.accelerator_memory_to_sram(V_DRAM_ADDR + h0 * Dv * BPE, FA_V, n * Dv)
            for h in heads:
                g = h - h0
                k_row = FA_K + (h // QK_REP - kr0) * Dk * BPE
                q_row = FA_Q + (h // QK_REP - kr0) * Dk * BPE
                S_h = S_DRAM_ADDR + h * S_HEAD_BYTES
                e.accelerator_memory_to_sram(S_h, FA_S, Dk * Dv)
                _lane_to_lalu(SA_AVEC, h)
                e.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                                        FA_S, FB_S, Dk * Dv)                       # S' -> URAM_B
                e.start_queue_for_bf16_matvec_operation(
                    max_clear_en=1, fmax_context_addr=0, vector_sram_start_addr=k_row,
                    matrix_sram_start_addr=FB_S, output_sram_wb_addr=FA_M, K=Dk, N=Dv)
                _lane_to_lalu(SA_BVEC, beta_lane0 + h)
                e.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                                        FA_V + g * Dv * BPE, FA_D, Dv)             # beta v
                e.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT_NEGATE,
                                        FA_M, FB_NBM, Dv)                          # -beta m
                e.eltwise_add_core(FA_D, FB_NBM, FA_D, Dv)                         # delta
                for i in range(Dv):
                    _lane_to_lalu(FA_D + (i // N) * N * BPE, i % N, lo=NEG_INF)
                    e.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                                            k_row, FA_OUTER + i * Dk * BPE, Dk)
                e.eltwise_add_core(FA_OUTER, FB_S, FB_SNEW, Dk * Dv)               # S_new -> URAM_B
                e.sram_to_accelerator_memory(FB_SNEW, S_h, Dk * Dv)
                e.start_queue_for_bf16_matvec_operation(
                    max_clear_en=1, fmax_context_addr=0, vector_sram_start_addr=q_row,
                    matrix_sram_start_addr=FB_SNEW, output_sram_wb_addr=FA_Y + g * Dv * BPE,
                    K=Dk, N=Dv)
            e.sram_to_accelerator_memory(FA_Y, OUT_DRAM_ADDR + h0 * Dv * BPE, n * Dv)

        dec = self._decode_sharder
        _pl = getattr(self, "_prof_layer", 0)
        for t in range(T):
            if _REC_FUSED and _REC_BROADCAST_OUTER:
                if dec is not None and self._compile_mode:
                    def _fbody(ctx, t=t):
                        E[0], EI[0] = ctx.unsafe_ue, ctx.engine_idx
                        _fused_heads(t, list(range(ctx.row_offset, ctx.row_offset + ctx.rows)))
                    try:
                        dec.scheduler.sharded_region(num_heads, _fbody)
                    finally:
                        E[0], EI[0] = self, 0
                else:
                    per = 0x4000 // (Dv * BPE)
                    for c0 in range(0, num_heads, per):
                        _fused_heads(t, list(range(c0, min(num_heads, c0 + per))))
                    self._profile_checkpoint(f"L{_pl}_lin_rec_C_outer")
                continue
            if dec is not None and self._compile_mode:
                # Heads are independent: each engine runs all five phases on its own
                # heads (every head-indexed buffer is byte-disjoint between engines).
                def _body(ctx, t=t):
                    E[0], EI[0] = ctx.unsafe_ue, ctx.engine_idx
                    heads = list(range(ctx.row_offset, ctx.row_offset + ctx.rows))
                    _phase_A_alpha_S(t, heads)
                    _phase_B_m_wide(t, heads)
                    if _REC_BROADCAST_OUTER:
                        E[0].accelerator_memory_to_sram(self._rec_ab_vec[S_DRAM_ADDR][1], SA_BVEC, N)
                    for h in heads:
                        _phase_C_per_head(t, h)
                    _phase_E_S_new_batched(t, heads)
                    _phase_D_y_wide(t, heads)
                try:
                    dec.scheduler.sharded_region(num_heads, _body)
                finally:
                    E[0], EI[0] = self, 0
                continue
            heads = list(range(num_heads))
            _phase_A_alpha_S(t, heads)
            self._profile_checkpoint(f"L{_pl}_lin_rec_A_decay")
            _phase_B_m_wide(t, heads)
            self._profile_checkpoint(f"L{_pl}_lin_rec_B_kS")
            if _REC_BROADCAST_OUTER:
                self.accelerator_memory_to_sram(self._rec_ab_vec[S_DRAM_ADDR][1], SA_BVEC, N)
            for h in heads:
                _phase_C_per_head(t, h)
            self._profile_checkpoint(f"L{_pl}_lin_rec_C_outer")
            _phase_E_S_new_batched(t, heads)
            self._profile_checkpoint(f"L{_pl}_lin_rec_E_update")
            _phase_D_y_wide(t, heads)

        end_idx = self.capture_count
        span = list(self.capture_buffer[start_idx:end_idx])

        # No baked scalar broadcasts remain — α/β come from LALU (runtime),
        # k comes from DRAM (host-uploaded padded layout, consumed by matmul).
        residual_scalar_broadcasts = [i for i, inst in enumerate(span)
            if ((inst.words[5] >> 12) & 0xF) == UE_MODE.MUL_BROADCAST.value
            and ((inst.words[7] >> 5) & 0x3) == 3]
        if residual_scalar_broadcasts:
            raise RuntimeError(
                f"Unexpected {len(residual_scalar_broadcasts)} SCALAR_IN_REG "
                "broadcast_muls — runtime-ab recurrence should have none")
        return {'instructions': span, 'patches': [],
                'alpha_dram': alpha_dram, 'beta_dram': beta_dram,
                'k_pad_dram': k_pad_dram, 'S_DRAM_ADDR': S_DRAM_ADDR,
                'T': T, 'num_heads': num_heads, 'Dk': Dk,
                'runtime_ab': True, 'runtime_k': True}

    def _replay_recurrence(self, entry, alpha_host, beta_host, k_host,
                           alpha_on_fpga: bool = False,
                           beta_on_fpga: bool = False,
                           k_on_fpga: bool = False) -> None:
        insts = entry['instructions']
        self.capture_buffer.extend(insts)
        self.capture_count += len(insts)
        self._inst_id += len(insts)
        start_in_capture = self.capture_count - len(insts)
        if entry.get('runtime_ab'):
            if alpha_on_fpga and beta_on_fpga:
                pass  # both written by FPGA pipelines; skip host uploads
            elif alpha_on_fpga:
                # α already written to alpha_dram by the FPGA pipeline;
                # only upload β (host still computes sigmoid(beta_proj)).
                self._upload_runtime_beta_only(entry, beta_host)
            else:
                self._upload_runtime_ab(entry, alpha_host, beta_host)
        if entry.get('runtime_k') and not k_on_fpga:
            self._upload_runtime_k(entry, k_host)
        if entry['patches']:
            self._pending_scalar_patches.append(
                ('rec', start_in_capture, entry['patches'],
                 alpha_host, beta_host, k_host))
            self._current_capture_has_patches = True

    # ---- One-time inference setup: caches + all layer weights --------------
    def prepare_inference(self, weights: dict, max_context: int = 256) -> None:
        """Allocate persistent S/KV caches and upload every layer's weights
        from a pre-extracted dict (produced by _extract_all_weights or loaded
        from haru_4b_bin/params.bin).  `weights` must have
        keys: 'layers' (list of per-layer extracted dicts), 'final_norm_gamma'
        (bf16 tensor), 'embed_weight' (bf16 tensor).

        After this call:
          - `self._s_dram[idx]`: S state per linear-attn layer (zeroed)
          - `self._k_cache[idx]`, `self._v_cache[idx]`: KV cache per full-attn
            layer, laid out [num_q_heads, T_aligned, head_dim] bf16.
          - `self._layer_weights[idx]`: dict of DRAM addresses + host tensors
          - `self._conv_state[idx]`: host-side [K-1, conv_dim] fp32 tensor
          - `self._cache_pos`: number of tokens currently in the cache.
        """
        self.max_context = max_context
        if not isinstance(max_context, int) or not 1 <= max_context <= self._cfg["lm"]["max_context_size"]:
            raise ValueError("max_context is outside the configured recurrent-state capacity")
        if getattr(self, "_inference_prepared", False):
            raise RuntimeError("prepare_inference must run exactly once per engine")
        # Decoder binary paths (set here so compile_decoder / load_instructions
        # can be called without passing paths explicitly, matching Gemma3 API).
        _script_dir = str(Path(__file__).parent)
        _cfg_paths  = self._cfg.get("paths", {})
        # Transient compile artifacts — folded into programs.bin and removed by
        # the caller. Kept under haru_4b_bin/ but hidden (leading dot) so the
        # final output directory only contains params.{bin,json} + programs.{bin,json}.
        self._decoder_bin_path  = os.path.join(
            _script_dir, "haru_4b_bin", ".decoder_compile.bin")
        self._decoder_meta_path = os.path.join(
            _script_dir, "haru_4b_bin", ".decoder_compile.json")
        if self.multi_core > 1:
            self._decoder_bin_path = self._decoder_bin_path.replace(".bin", f"_mc{self.multi_core}.bin")
            self._decoder_meta_path = self._decoder_meta_path.replace(".json", f"_mc{self.multi_core}.json")
        T_aligned = max_context
        if T_aligned < UE_VECTOR_SIZE:
            T_aligned = UE_VECTOR_SIZE
        if T_aligned % UE_VECTOR_SIZE:
            T_aligned = ((T_aligned // UE_VECTOR_SIZE) + 1) * UE_VECTOR_SIZE
        self.max_context_aligned = T_aligned

        # Build eps tails for every N we'll use (must sit below layer-weight
        # region so per-layer pointer resets don't orphan them — but we
        # upload weights only once now, so this ordering is just defensive).
        self._build_eps_tail(self.hidden_size, 1e-6)
        self._build_eps_tail(self.full_head_dim, 1e-6)
        self._build_eps_tail(self.lin_head_k_dim, 1e-6)

        # L2 gammas for linear-attn Q/K normalization.
        Dk = self.lin_head_k_dim
        self._gamma_q_l2 = _upload(self,
            torch.full((Dk,), 1.0 / Dk, dtype=torch.float32))
        self._gamma_k_l2 = _upload(self,
            torch.full((Dk,), 1.0 / (Dk ** 0.5), dtype=torch.float32))
        # Key-head -> value-head row duplication (num_v_heads = rep * num_k_heads):
        # B [rep*Dk, Dk] = `rep` stacked identities, so A [num_kh, Dk] @ B^T is
        # [num_kh, rep*Dk] = row-major [num_vh, Dk] with each key row repeated.
        _rep = self.lin_num_v_heads // self.lin_num_k_heads
        self._qk_dup_dram = _upload(self, torch.eye(Dk, dtype=torch.float32).repeat(_rep, 1))

        # ------------------------------------------------------------------
        # Caches live in TENSOR DRAM's low region (not params DRAM) so the
        # 768 MB params budget stays free for the 440+ MB of layer weights.
        # After all cache allocations, we bump `self._tensor_dram_base` so
        # `reset_tensor_dram_addr()` (called before every layer) preserves
        # them — only activations above the bumped base get recycled.
        # Sizes at max_context=256:
        #   identity eye(6144):  72 MB   (for silu-via-identity-matmul)
        #   S cache (18 layers):  9 MB
        #   KV cache (6 layers): 12 MB
        #   bias:               ~66 KB
        # Total reserved: ~93 MB.  Activation region: ~400 MB free.
        # ------------------------------------------------------------------

        # eye(conv_dim) for the post-conv1d SiLU (run_silu_dram).  Populate
        # the module-level _IDENTITY_DRAM_CACHE so later lookups skip upload.
        conv_dim = self.lin_conv_dim
        # Haru: SiLU runs on a flat 64-wide view against the staged 64 x 64 identity
        # (see run_silu_dram), so no eye(conv_dim) is uploaded.

        # S cache: one [num_vh, Dk, Dv] bf16 buffer per linear-attn layer.
        num_vh = self.lin_num_v_heads
        Dv = self.lin_head_v_dim
        s_elems = num_vh * Dk * Dv
        zeros_s = _bf(torch.zeros(s_elems))
        self._s_dram: Dict[int, int] = {}
        # Decode-time α/β slots per linear-attn layer: T=1 * num_vh heads,
        # padded to a 64-bf16 block each (only position 0 carries y=1/s).
        # Indexed by S_DRAM_ADDR — _record_recurrence_runtime_ab looks up
        # the right slot for the layer via its S address.
        self._alpha_dram_by_s: Dict[int, int] = {}
        self._beta_dram_by_s:  Dict[int, int] = {}
        # Per-layer scratch DRAM for α-on-FPGA pipeline intermediates:
        #   alpha_x_dram:    [UE_VECTOR_SIZE] raw x = a_raw + dt_bias
        #   alpha_rx_dram:   [UE_VECTOR_SIZE] relu(x) via identity matmul
        #   alpha_y_dram:    [UE_VECTOR_SIZE] α output (scattered to alpha_dram slots)
        self._alpha_x_dram_by_s:  Dict[int, int] = {}
        self._alpha_rx_dram_by_s: Dict[int, int] = {}
        self._alpha_y_dram_by_s:  Dict[int, int] = {}
        # Decode-time padded-matmul scratch for outer(k, δ):
        #   K_PAD: [num_vh, Dk, 64] — host uploads col-0=k per step.
        #   D_PRE: [64, Dv]         — pre-zeroed, row 0 ← δ per (t,h); rest stays 0.
        #   B_PAD: [Dv, 64]         — transpose(D_PRE), col 0 = δ.
        #   OUTER: [Dk, Dv]         — matmul(K_PAD[h], B_PAD) = outer(k, δ).
        self._k_pad_dram_by_s: Dict[int, int] = {}
        self._d_pre_dram_by_s: Dict[int, int] = {}
        self._b_pad_dram_by_s: Dict[int, int] = {}
        self._outer_dram_by_s: Dict[int, int] = {}
        ab_decode_bytes   = num_vh * UE_VECTOR_SIZE * BF16
        alpha_scratch_bytes = UE_VECTOR_SIZE * BF16
        zeros_ab          = _bf(torch.zeros(num_vh * UE_VECTOR_SIZE))
        k_pad_bytes       = num_vh * Dk * UE_VECTOR_SIZE * BF16
        d_pre_bytes       = UE_VECTOR_SIZE * Dv * BF16
        b_pad_bytes       = Dv * UE_VECTOR_SIZE * BF16
        outer_bytes       = Dk * Dv * BF16
        zeros_d_pre       = _bf(torch.zeros(UE_VECTOR_SIZE * Dv))
        zeros_k_pad = _bf(torch.zeros(num_vh * Dk * UE_VECTOR_SIZE))
        beta_y_bytes = UE_VECTOR_SIZE * BF16
        zeros_beta_y = _bf(torch.zeros(UE_VECTOR_SIZE))
        self._beta_y_dram_by_s: Dict[int, int] = {}

        # Batched step-6 output buffer: y_wide [H, H*Dv] bf16 (~64 KB for
        # H=16, Dv=128). One wide matmul y_wide = q_all @ S_cache replaces
        # the per-head step-6 loop; only the diagonal blocks
        # y_wide[h, h*Dv..(h+1)*Dv] carry the per-head result, extracted via
        # a strided DMA into OUT_DRAM.  Shared across all linear-attn layers
        # since only one layer is active at any time during decode.
        y_wide_bytes = num_vh * num_vh * Dv * BF16
        self._y_wide_dram = self.allocate_tensor_dram(y_wide_bytes)
        self.dma_write(DMA_DEVICE_H2C, self._y_wide_dram,
                       _bf(torch.zeros(num_vh * num_vh * Dv)), y_wide_bytes)
        # Batched step-2 output buffer: m_wide [H, H*Dv] bf16 (~64 KB).
        # Same pattern as y_wide — one wide matmul m_wide = k_all @ αS_cache
        # replaces 16 per-head matmuls; diagonals m_wide[h, h*Dv..] = k[h]@αS[h].
        # Step 3 reads m[h] directly from m_wide diagonal (no extraction DMA
        # needed since step 3 is still per-head, so per-head addressing is free).
        m_wide_bytes = num_vh * num_vh * Dv * BF16
        self._m_wide_dram = self.allocate_tensor_dram(m_wide_bytes)
        self.dma_write(DMA_DEVICE_H2C, self._m_wide_dram,
                       _bf(torch.zeros(num_vh * num_vh * Dv)), m_wide_bytes)
        # Batched step-5 staging buffer: outer_wide [H, Dk, Dv] bf16 (~512 KB).
        # Phase C spills each head's `outer` (rank-1 result) here so a single
        # batched eltwise_add (Phase E) can compute S_new = αS + outer for
        # all 16 heads at once, replacing 16 per-head eltwise_add_core calls.
        outer_wide_bytes = num_vh * Dk * Dv * BF16
        self._outer_wide_dram = self.allocate_tensor_dram(outer_wide_bytes)
        self.dma_write(DMA_DEVICE_H2C, self._outer_wide_dram,
                       _bf(torch.zeros(num_vh * Dk * Dv)), outer_wide_bytes)
        for idx in sorted(self.linear_attn_layers):
            addr = self.allocate_tensor_dram(s_elems * BF16)
            self.dma_write(DMA_DEVICE_H2C, addr, zeros_s, s_elems * BF16)
            self._s_dram[idx] = addr
            a_addr = self.allocate_tensor_dram(ab_decode_bytes)
            self.dma_write(DMA_DEVICE_H2C, a_addr, zeros_ab, ab_decode_bytes)
            b_addr = self.allocate_tensor_dram(ab_decode_bytes)
            self.dma_write(DMA_DEVICE_H2C, b_addr, zeros_ab, ab_decode_bytes)
            self._alpha_dram_by_s[addr] = a_addr
            self._beta_dram_by_s[addr]  = b_addr
            ax_addr  = self.allocate_tensor_dram(alpha_scratch_bytes)
            arx_addr = self.allocate_tensor_dram(alpha_scratch_bytes)
            ay_addr  = self.allocate_tensor_dram(alpha_scratch_bytes)
            self._alpha_x_dram_by_s[addr]  = ax_addr
            self._alpha_rx_dram_by_s[addr] = arx_addr
            self._alpha_y_dram_by_s[addr]  = ay_addr
            # β-on-FPGA scratch: [UE_VECTOR_SIZE] bf16.
            by_addr = self.allocate_tensor_dram(beta_y_bytes)
            self.dma_write(DMA_DEVICE_H2C, by_addr, zeros_beta_y, beta_y_bytes)
            self._beta_y_dram_by_s[addr] = by_addr
            k_addr = self.allocate_tensor_dram(k_pad_bytes)
            # Pre-zero k_pad_dram so non-col-0 entries remain zero.
            self.dma_write(DMA_DEVICE_H2C, k_addr, zeros_k_pad, k_pad_bytes)
            d_addr = self.allocate_tensor_dram(d_pre_bytes)
            # Pre-zero D_PRE so rows 1..63 stay at zero across all (t,h);
            # only row 0 gets overwritten each step.
            self.dma_write(DMA_DEVICE_H2C, d_addr, zeros_d_pre, d_pre_bytes)
            p_addr = self.allocate_tensor_dram(b_pad_bytes)
            o_addr = self.allocate_tensor_dram(outer_bytes)
            self._k_pad_dram_by_s[addr] = k_addr
            self._d_pre_dram_by_s[addr] = d_addr
            self._b_pad_dram_by_s[addr] = p_addr
            self._outer_dram_by_s[addr] = o_addr

        # KV cache: [num_q_heads, T_aligned, full_head_dim] bf16 per layer.
        # Stored POST-GQA-expansion so each head's buffer is a direct
        # flash_attention_core input (no on-the-fly expansion at run time).
        kv_elems = self.full_num_heads * T_aligned * self.full_head_dim
        zeros_kv = _bf(torch.zeros(kv_elems))
        self._k_cache: Dict[int, int] = {}
        self._v_cache: Dict[int, int] = {}
        for idx in sorted(self.full_attn_layers):
            k_addr = self.allocate_tensor_dram(kv_elems * BF16)
            self.dma_write(DMA_DEVICE_H2C, k_addr, zeros_kv, kv_elems * BF16)
            self._k_cache[idx] = k_addr
            v_addr = self.allocate_tensor_dram(kv_elems * BF16)
            self.dma_write(DMA_DEVICE_H2C, v_addr, zeros_kv, kv_elems * BF16)
            self._v_cache[idx] = v_addr
        # Transposed value cache per KV group: VT[g] = [head_dim rows, T_aligned lanes],
        # VT[g][n][t] = v_t[n].  The value matmul reads it as B directly; each step ADDS the
        # new column (v outer e_pos) instead of re-transposing the whole V cache.
        vt_elems = self.full_num_kv_heads * self.full_head_dim * T_aligned
        self._vt_elems = vt_elems
        self._vt_cache: Dict[int, int] = {}
        for idx in sorted(self.full_attn_layers):
            self._vt_cache[idx] = self.allocate_tensor_dram(vt_elems * BF16)
            self.dma_write(DMA_DEVICE_H2C, self._vt_cache[idx], _bf(torch.zeros(vt_elems)), vt_elems * BF16)

        # Bias buffer: causal lower-tri over T_aligned, -inf above diagonal.
        # Rewritten each full-attn call (cheap: <64 KB) to mask cols beyond
        # the current cache position.
        self._bias_dram = self.allocate_tensor_dram(T_aligned * T_aligned * BF16)
        self._upload_causal_bias(self.max_context_aligned)

        # Constant ones vector for β-on-FPGA: UE_VECTOR_SIZE bf16 ones in params DRAM.
        ones_vec = torch.ones(UE_VECTOR_SIZE, dtype=torch.bfloat16)
        ones_bytes = UE_VECTOR_SIZE * BF16
        self._ones_dram = self.allocate_params_dram(ones_bytes)
        super().dma_write(DMA_DEVICE_H2C, self._ones_dram, ones_vec, ones_bytes)

        # Selector e_0 = [1, 0, 0, ..., 0] (UE_VECTOR_SIZE bf16) for the
        # BF16_DOT_PRODUCT scalar-extraction trick: dot(α_slot, e_0) = α[h]
        # routed straight to LALU register (URAM_WB_DISABLE), letting the
        # subsequent broadcast_mul consume it via BROADCAST_MODE.LALU_RESULT.
        # This replaces the older DMA + RSQRT scalar-load dance.
        e0_vec = torch.zeros(UE_VECTOR_SIZE, dtype=torch.bfloat16)
        e0_vec[0] = 1.0
        self._e0_dram = self.allocate_params_dram(ones_bytes)
        super().dma_write(DMA_DEVICE_H2C, self._e0_dram, e0_vec, ones_bytes)
        # eye(64): row i selects lane i of a 64-lane block in the same dot-product trick
        # (the recurrence's outer product pulls delta[i] into the LALU this way).
        eye_bytes = UE_VECTOR_SIZE * UE_VECTOR_SIZE * BF16
        self._eye64_dram = self.allocate_params_dram(eye_bytes)
        self._rec_ab_vec: Dict[int, tuple] = {}      # S addr -> (alpha vec, beta vec) DRAM
        super().dma_write(DMA_DEVICE_H2C, self._eye64_dram,
                          torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16).contiguous(), eye_bytes)

        # Spreader matrix for α/β scatter.  matmat_mul_core does A @ B^T where
        # B is stored as [N_out, K].  We want output[0, h*N] = y[h] (else 0),
        # which requires B[h*N, h] = 1 (else 0), so B shape = [num_vh*N, N].
        # Same matrix works for both α and β (same num_vh and N).
        N_us = UE_VECTOR_SIZE
        alpha_spreader = torch.zeros(num_vh * N_us, N_us, dtype=torch.bfloat16)
        for h in range(num_vh):
            alpha_spreader[h * N_us, h] = 1.0
        alpha_spreader_bytes = num_vh * N_us * N_us * BF16
        self._alpha_spreader_dram = self.allocate_params_dram(alpha_spreader_bytes)
        super().dma_write(DMA_DEVICE_H2C, self._alpha_spreader_dram,
                          _bf(alpha_spreader.contiguous()), alpha_spreader_bytes)

        # k-pad scatter staging: zeroed [N, _K_PRE_COLS] buffers whose row 0 receives
        # K_L2 each step; their transpose is the k_pad layout (see _emit_k_pad_fpga).
        self._k_pre_dram = []
        _kc = _k_pre_cols(self)
        for _ in range(num_vh * Dk // _kc):
            addr = self.allocate_params_dram(N_us * _kc * BF16)
            super().dma_write(DMA_DEVICE_H2C, addr,
                              _bf(torch.zeros(N_us * _kc)), N_us * _kc * BF16)
            self._k_pre_dram.append(addr)

        # Pre-zero k_pad_dram: already allocated per-layer below; zeros written there.

        # Full-attn: RoPE cos/sin cache for all positions.
        # rope_core_dram cannot be used for rot_dim=64 (N=64 makes half_N=32
        # elements = 64 bytes; eltwise_mul inside rope_core requires 128-byte
        # SRAM alignment, which is impossible at +64-byte offset).  Instead we
        # store three split-padded buffers — each [max_context, rot_dim] bf16,
        # with only the first half_rot positions non-zero — and implement RoPE
        # manually via 6 eltwise ops using 128-byte-aligned full-width slots.
        rot_dim = self.full_rotary_dim  # 64
        half_rot = rot_dim // 2          # 32
        rope_theta_val = self.rope_theta
        inv_freq = 1.0 / (rope_theta_val ** (
            torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))  # [32]
        # cos_pad[pos, 0:32]=cos, cos_pad[pos, 32:64]=0
        # neg_sin_pad[pos, 0:32]=-sin (for x_hi cross-term), [32:64]=0
        # sin_hi_pad[pos, 0:32]=sin (for x_lo cross-term), [32:64]=0
        cos_pad_buf     = torch.zeros(max_context, rot_dim, dtype=torch.bfloat16)
        neg_sin_pad_buf = torch.zeros(max_context, rot_dim, dtype=torch.bfloat16)
        sin_hi_pad_buf  = torch.zeros(max_context, rot_dim, dtype=torch.bfloat16)
        for pos in range(max_context):
            freqs = pos * inv_freq  # keep float32 for trig precision
            c_f32, s_f32 = freqs.cos(), freqs.sin()
            cos_pad_buf[pos, :half_rot]     = c_f32.to(torch.bfloat16)
            neg_sin_pad_buf[pos, :half_rot] = (-s_f32).to(torch.bfloat16)
            sin_hi_pad_buf[pos, :half_rot]  = s_f32.to(torch.bfloat16)
        rope_pad_bytes = max_context * rot_dim * BF16
        self._fa_cos_pad_dram     = self.allocate_tensor_dram(rope_pad_bytes)
        self._fa_neg_sin_pad_dram = self.allocate_tensor_dram(rope_pad_bytes)
        self._fa_sin_hi_pad_dram  = self.allocate_tensor_dram(rope_pad_bytes)
        self.dma_write(DMA_DEVICE_H2C, self._fa_cos_pad_dram,     cos_pad_buf,     rope_pad_bytes)
        self.dma_write(DMA_DEVICE_H2C, self._fa_neg_sin_pad_dram, neg_sin_pad_buf, rope_pad_bytes)
        self.dma_write(DMA_DEVICE_H2C, self._fa_sin_hi_pad_dram,  sin_hi_pad_buf,  rope_pad_bytes)

        # Full-attn: persistent Q_FLASH buffers (zeroed once per layer).
        self._fa_q_flash_dram: Dict[int, int] = {}
        fa_head_dim = self.full_head_dim
        fa_num_q = self.full_num_heads
        q_flash_elems = fa_num_q * T_aligned * fa_head_dim
        q_flash_zeros = _bf(torch.zeros(q_flash_elems))
        q_flash_bytes = q_flash_elems * BF16
        for idx in sorted(self.full_attn_layers):
            addr = self.allocate_tensor_dram(q_flash_bytes)
            self.dma_write(DMA_DEVICE_H2C, addr, q_flash_zeros, q_flash_bytes)
            self._fa_q_flash_dram[idx] = addr

        # §7 shared full-attn flash subroutine: ONE set of fixed operand buffers
        # reused by every (layer, head) call site.  The bucketized flash body is
        # compiled ONCE after the decoder HALT (see compile_decoder); each call
        # site marshals its head's Q/K/V into these fixed buffers, jumps into the
        # shared body, and copies the per-head result out.  Sizes match the
        # largest bucket (full max_context_aligned).  Keeping the exact "full
        # T_aligned flash + causal bias mask" numerics as the prior inline path
        # (bucket selector = T_aligned/UE_VECTOR_SIZE), so output stays
        # bit-identical; only the instruction-bin shrinks (48 inline bodies → 4
        # shared bucket bodies).
        s7_buf_elems = T_aligned * fa_head_dim
        s7_zeros = _bf(torch.zeros(s7_buf_elems))
        self._s7_flash_q   = self.allocate_tensor_dram(s7_buf_elems * BF16)
        self._s7_flash_k   = self.allocate_tensor_dram(s7_buf_elems * BF16)
        self._s7_flash_v   = self.allocate_tensor_dram(s7_buf_elems * BF16)
        self._s7_flash_out = self.allocate_tensor_dram(s7_buf_elems * BF16)
        for _z in (self._s7_flash_q, self._s7_flash_k,
                   self._s7_flash_v, self._s7_flash_out):
            self.dma_write(DMA_DEVICE_H2C, _z, s7_zeros, s7_buf_elems * BF16)
        # PBI bucket dispatcher scratch (seq_len*seq_len BF16) + flash scratch
        # (V^T + partial softmax), sized for the max bucket.
        self._s7_attn_p = self.allocate_tensor_dram(T_aligned * T_aligned * BF16)
        self._s7_flash_scratch = self.allocate_tensor_dram(
            T_aligned * T_aligned * 4 + T_aligned * fa_head_dim * 4)
        # Active only during compile_decoder's capture (set/cleared there).  The
        # load_instructions tensor-layout restore pass runs _forward_range with
        # this False so it takes the legacy inline-flash emission (its capture is
        # discarded; only the identical _alloc_tensor sequence matters).
        self._s7_full_attn_active = False
        self._s7_flash_call_sites: list = []

        # Full-attn: eye(head_dim) for sigmoid gate computation in params DRAM.
        fa_head_dim = self.full_head_dim
        eye_head = _bf(torch.eye(fa_head_dim, dtype=torch.float32))
        eye_head_bytes = fa_head_dim * fa_head_dim * BF16
        self._fa_eye_head_dram = self.allocate_params_dram(eye_head_bytes)
        super().dma_write(DMA_DEVICE_H2C, self._fa_eye_head_dram, eye_head, eye_head_bytes)

        # Per-linear-attn-layer conv1d state ring + scratch tap buffers.
        # State ring: K-1 slots of [conv_dim], slot s holds x[t-(K-1)+s].  New
        # tokens roll in at slot K-2 via FPGA memcpy chain at end of each
        # decode step's conv emit.
        K = self._cfg["lm"]["linear_attn"]["conv_kernel_size"]
        conv_dim = self.lin_conv_dim
        self._conv_K = K
        self._conv_state_dram: Dict[int, int] = {}
        self._conv_weight_tiles_dram: Dict[int, int] = {}
        self._conv_tap_dram: Dict[int, int] = {}
        for idx in sorted(self.linear_attn_layers):
            state_bytes = (K - 1) * conv_dim * BF16
            state_addr = self.allocate_tensor_dram(state_bytes)
            self.dma_write(DMA_DEVICE_H2C, state_addr,
                           _bf(torch.zeros((K - 1) * conv_dim)), state_bytes)
            self._conv_state_dram[idx] = state_addr
            # K scratch tap buffers (one per tap) for the T=1 conv decode path.
            tap_bytes = K * conv_dim * BF16
            tap_addr = self.allocate_tensor_dram(tap_bytes)
            self._conv_tap_dram[idx] = tap_addr
            # Weight tiles: [K, conv_dim] row-major.  tap s reads from
            # wt_addr + s * conv_dim * BF16.  Data is filled AFTER the weight-
            # upload loop below (which is when W_conv1d becomes available).
            wt_bytes = K * conv_dim * BF16
            wt_addr = self.allocate_tensor_dram(wt_bytes)
            self._conv_weight_tiles_dram[idx] = wt_addr

        # FREEZE the tensor-DRAM base: everything allocated above is now
        # permanent; reset_tensor_dram_addr() will only reclaim allocations
        # made above this point.
        self._tensor_dram_base = self._tensor_dram_addr
        reserved_mb = (self._tensor_dram_base - self._params_limit) / (1024 * 1024)
        print(f"  Tensor DRAM reserved for caches: {reserved_mb:.0f} MB")

        # Final norm gamma (Qwen3_5RMSNorm: (1+w) already folded in by extractor).
        self._lm_weight_start = self._next_params_dram_addr   # TEST_RESULT dram_weight_regions
        self._final_norm_gamma = _upload(self, weights["final_norm_gamma"])

        # Per-layer weight upload from pre-extracted dicts.  Each layer's dict
        # in weights["layers"] holds bf16 tensors + (scales, packed) FP4 pairs;
        # the _upload_*_weights helpers turn them into FPGA DRAM addresses.
        self._layer_weights: Dict[int, Dict] = {}
        print(f"  Uploading {self.num_layers} layers' weights ...", flush=True)
        t0 = time.time()
        layer_ex_list = weights["layers"]
        self._lm_host_pairs: Dict[int, tuple] = {}
        self._lm_host_only = (LM_QUANT == "int8")
        for idx in range(self.num_layers):
            ex = layer_ex_list[idx]
            if idx in self.linear_attn_layers:
                self._layer_weights[idx] = _upload_linear_attn_weights(self, ex)
            else:
                self._layer_weights[idx] = _upload_full_attn_weights(self, ex)
            if self._lm_host_only:
                layer_ex_list[idx] = None            # the stash holds the only reference now
            if (idx + 1) % 6 == 0 or idx == self.num_layers - 1:
                used_mb = (self._next_params_dram_addr
                           - self._params_dram_base) / (1024 * 1024)
                print(f"    {idx+1}/{self.num_layers}  "
                      f"params DRAM used: {used_mb:.0f} MB")
        self._lm_host_only = False
        print(f"  Weight upload done ({time.time()-t0:.1f}s).")
        self._lm_weight_end = self._next_params_dram_addr     # TEST_RESULT dram_weight_regions

        # Fill conv weight tiles now that W_conv1d is captured on host.
        # Layout: [K, conv_dim] row-major, tap s at offset s*conv_dim*BF16.
        # For causal conv at position t: out[t] = sum_s w[:, K-1-s] * x[t-s].
        # Tap s=0 corresponds to x[t] (most recent / current token), so its
        # weight row uses w[:, K-1]; tap s=K-1 uses w[:, 0] (oldest history).
        for idx in sorted(self.linear_attn_layers):
            w_host = self._layer_weights[idx]["W_conv1d"].view(conv_dim, K).float()
            w_tiles = torch.stack([w_host[:, K - 1 - s] for s in range(K)], 0)
            wt_bytes = K * conv_dim * BF16
            self.dma_write(DMA_DEVICE_H2C,
                           self._conv_weight_tiles_dram[idx],
                           _bf(w_tiles), wt_bytes)

        # Host-side conv state: last K-1 rows of in_proj_qkv output per layer.
        # Initialized to zeros (matches causal-conv zero-padding at t<0).
        # This mirrors the FPGA state buffer; prefill updates both so that
        # the first decode step finds consistent history on both sides.
        self._conv_state: Dict[int, torch.Tensor] = {}
        for idx in sorted(self.linear_attn_layers):
            self._conv_state[idx] = torch.zeros(K - 1, self.lin_conv_dim,
                                                dtype=torch.float32)

        self._cache_pos = 0
        self._inference_prepared = True

    def _upload_causal_bias(self, T_aligned: int) -> None:
        """(Re)upload a [T_aligned × T_aligned] causal lower-tri mask into
        self._bias_dram.  Called once at prepare_inference; masking of
        positions beyond cache_pos is applied via a per-step narrower slice."""
        bias = torch.full((T_aligned, T_aligned), float("-inf"),
                          dtype=torch.bfloat16)
        bias.masked_fill_(
            torch.tril(torch.ones(T_aligned, T_aligned, dtype=torch.bool)), 0.0)
        self.dma_write(DMA_DEVICE_H2C, self._bias_dram, _bf(bias),
                       T_aligned * T_aligned * BF16)

    # ------------------------------------------------------------------ #
    # Gemma3-compatible public decoder API                               #
    # ------------------------------------------------------------------ #

    def compile_decoder(self, profile: bool = False) -> tuple:
        """Compile the full 24-layer decode pass into a single FPGA binary.

        Uses Gemma3's single-hardware-trigger model: one ``start_capture``,
        all 24 layers emitted in compile mode (position-dependent DMA
        addresses register-patched inline), one ``generate_instruction_halt``,
        then written to program DRAM and saved to disk.

        Returns
        -------
        decoder_bin_path : str
        program_sizes    : list[int]   – [total byte size of binary]
        total_flops      : list[int]   – [FLOPs per decode step]
        """
        bin_path  = self._decoder_bin_path
        meta_path = self._decoder_meta_path
        if profile:
            bin_path = bin_path.replace(".bin", "_profile.bin")
            meta_path = meta_path.replace(".json", "_profile.json")

        # Always compile: program reuse is main()'s --run-from-bin path (programs.bin).
        print("  compile_decoder: emitting single-binary decoder (Option B) ...",
              flush=True)
        t0 = time.time()
        # Both streams must be emitted together. Persisted primary-only ISA
        # cannot recreate the matching worker rounds or private weight copies.
        decoder = self._ensure_decode_sharder()

        # Open ONE global capture and enable compile mode so all inner
        # start_capture / stop_capture / _exec_captured calls become no-ops.
        self._primitive_cache.clear()
        self._rec_cache.clear()
        self.clear_capture_buffer()
        # Directly set capture state (bypass the overridden start_capture
        # which would no-op because _compile_mode isn't set yet).
        self.capture_buffer = []
        self.capture_count  = 0
        self.is_capture_on  = True
        self._compile_mode  = True
        self._profile_compile = profile
        self._profile_checkpoints = []
        if decoder is not None:
            decoder.begin()

        # Old S7 shared full-attn flash subroutine used the removed
        # flash_attention_core/gpr_bucket_idx path. Keep full attention inline so
        # every call goes through flash_attention_core_cached -> unified_attention_core.
        self._s7_full_attn_active = False
        self._s7_flash_call_sites = []
        s7_enabled = False
        if s7_enabled:
            self._isa_reg_counter = 4
            self._s7_gpr_ret_id = self.alloc_isa_reg()   # reg 4
            self._s7_gpr_bucket = self.alloc_isa_reg()   # reg 5
            self._s7_program_base = self.get_program_dram_addr()
            self._s7_num_buckets = self.max_context_aligned // UE_VECTOR_SIZE
            self._s7_full_attn_active = True
            self.generate_instruction_add_set(self._s7_gpr_bucket,
                                               self._s7_num_buckets)

        dummy_x = torch.zeros(1, self.hidden_size)
        with _quiet():
            _forward_range(self, dummy_x, pos_start=0, zero_s=False)

        self.generate_instruction_halt()
        if decoder is not None:
            # Stage programs finalize on the same scheduler later and overwrite its
            # "current" worker list, so the LM keeps its own copy.
            self._lm_worker_programs = list(decoder.finalize())

        self._s7_full_attn_active = False

        self._compile_mode = False
        self._profile_compile = False
        self.is_capture_on = False

        # Write the compiled binary to program DRAM and record addr + size.
        prog_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog_addr)
        prog_size = self.get_capture_instruction_size_bytes()
        self.allocate_program_dram(prog_size)
        self._decoder_prog_addr = prog_addr
        self._decoder_prog_size = prog_size

        # Persist to disk (raw instruction bytes + Gemma3-style JSON).
        bin_bytes = bytearray()
        for inst in self.capture_buffer:
            bin_bytes.extend(inst.get_bytes())
        n_insts = len(self.capture_buffer)
        self.clear_capture_buffer()

        flops = _theoretical_flops_per_step(self, 1)
        meta = {
            "instruction_counts": [n_insts],
            "program_sizes":      [len(bin_bytes)],
            "total_flops":        [int(flops)],
            "controller_layout":  self._controller_layout(),
            "cache_key":          self._decoder_cache_key(),
            "profile_checkpoints": self._profile_checkpoints,
        }
        with open(bin_path, "wb") as f:
            f.write(bin_bytes)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=0)

        bin_mb  = os.path.getsize(bin_path) / (1024 * 1024)
        meta_kb = os.path.getsize(meta_path) / 1024
        print(f"  compile_decoder: {n_insts} instructions, "
              f"{bin_mb:.1f} MB bin + {meta_kb:.0f} KB meta "
              f"({time.time()-t0:.1f}s).")
        return bin_path, [len(bin_bytes)], [int(flops)]

    def load_instructions(self, bin_path: str) -> tuple:
        """Load a compiled decoder binary into FPGA program DRAM.

        Reads the raw instruction bytes from disk, writes them to a fresh
        program DRAM segment, and records ``_decoder_prog_addr`` so
        ``run_decoder`` can trigger execution.  Follows Gemma3's convention:
        returns ``(base_addr, total_byte_size)``.

        Also re-runs compile mode for one step if the in-memory
        ``_decoder_prog_addr`` is 0 (first call after a fresh engine init).
        """
        meta_path = self._decoder_meta_path
        if self._decoder_prog_addr != 0:
            # Already compiled into program DRAM this session.
            return self._decoder_prog_addr, self._decoder_prog_size
        if self.multi_core > 1:
            raise ValueError("multicore decoder must be compiled with its workers in this process")

        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("controller_layout", {}).get("engines", 1) != 1:
            raise ValueError("single-engine loader cannot restore multicore workers")
        if meta.get("cache_key") != self._decoder_cache_key():
            raise ValueError("decoder cache is stale; compile for this code, context, and layout")
        with open(bin_path, "rb") as f:
            bin_bytes = f.read()

        prog_addr = self.get_program_dram_addr()
        # Write raw bytes to program DRAM via a temporary capture.
        insts = _bytes_to_insts(bin_bytes)
        self.capture_buffer = list(insts)
        self.capture_count  = len(insts)
        self.write_captured_instructions_to_dram(prog_addr)
        prog_size = len(bin_bytes)
        self.allocate_program_dram(prog_size)
        self._decoder_prog_addr = prog_addr
        self._decoder_prog_size = prog_size
        self.clear_capture_buffer()

        # Restore tensor DRAM layout so _decoder_X_dram / _decoder_final_norm_dram
        # point to the correct addresses (same allocation sequence as compile).
        if self._decoder_X_dram == 0 or self._decoder_final_norm_dram == 0:
            self._compile_mode = True
            self.capture_buffer = []; self.capture_count = 0; self.is_capture_on = True
            with _quiet():
                dummy_x = torch.zeros(1, self.hidden_size)
                _forward_range(self, dummy_x, pos_start=0, zero_s=False)
            self._compile_mode = False; self.is_capture_on = False
            self.clear_capture_buffer()

        return prog_addr, prog_size

    def _write_decode_bias(self, pos: int) -> None:
        """Attention bias for one decode step: [group_sz, T_aligned] rows at the head
        of _bias_dram, 0 for key positions <= pos and -inf beyond (every query row of
        a KV group is the same current position)."""
        T_al = self.max_context_aligned
        rows = self.full_num_heads // self.full_num_kv_heads
        # one extra row: e_pos, the one-hot of the current position (the transposed value
        # cache's column selector, see _vt_update) -- same DMA write
        bias = torch.full((rows + 1, T_al), float("-inf"), dtype=torch.bfloat16)
        bias[:, : pos + 1] = 0.0
        bias[rows] = 0.0
        bias[rows, pos] = 1.0
        self._epos_dram = self._bias_dram + rows * T_al * BF16
        self.dma_write(DMA_DEVICE_H2C, self._bias_dram, bias, (rows + 1) * T_al * BF16)

    def run_position(self, x_host: torch.Tensor = None) -> torch.Tensor:
        """Run ONE LM position on the device -> final-normed hidden [H] float32.
        x_host [H] is the summed embedding (text token + both audio projectors);
        None means the EMBED program already wrote X_DRAM.  One FPGA trigger of the
        compiled decoder; the delta-rule memory, conv state and KV cache advance on
        the device."""
        if not self._decoder_prog_addr:
            raise RuntimeError("compile_decoder() must run before run_position()")
        if self._cache_pos >= self.max_context:
            raise ValueError("conversation exceeds the compiled max_context")
        H, T_al = self.hidden_size, self.max_context_aligned
        pos = self._cache_pos
        with _quiet():
            # (1) Decode bias: keys <= pos open, the rest -inf.
            self._write_decode_bias(pos)
            # (2) Summed embedding -> X_DRAM.  (No tensor-pointer reset here: the
            # stage programs' buffers are allocated above the LM's and must stay.)
            if x_host is not None:
                self.dma_write(DMA_DEVICE_H2C, self._decoder_X_dram,
                               _bf(x_host.reshape(1, H).float()), H * BF16)
            # (3) Per-position ISA registers (KV-cache row + RoPE table row).
            self._set_position_regs(pos)
            # (4) ONE FPGA trigger: 32 layers + final norm.
            self._step_hw_latency_us = self._execute_decoder_program()
            # (5) Hidden state back to the host (text head + flow head live there).
            hidden = _read_bf(self, self._decoder_final_norm_dram, (H,))
        self._cache_pos += 1
        return hidden

    def read_layer_outputs(self) -> torch.Tensor:
        """Every layer's output [num_layers, H] of the position just run."""
        with _quiet():
            return torch.stack([_read_bf(self, self._layer_out_dram[i], (self.hidden_size,))
                                for i in range(self.num_layers)])

    def reset_state(self) -> None:
        """Zero the S cache, the FPGA-resident conv state, the host-side
        conv state mirror, and the cache position counter.  Call before each
        fresh prompt.  (KV cache contents don't need zeroing — the effective
        mask in the bias already restricts attention to cols ≤ cache_pos.)"""
        s_elems = (self.lin_num_v_heads * self.lin_head_k_dim
                   * self.lin_head_v_dim)
        zeros_s = _bf(torch.zeros(s_elems))
        for addr in self._s_dram.values():
            self.dma_write(DMA_DEVICE_H2C, addr, zeros_s, s_elems * BF16)
        K = self._conv_K
        conv_dim = self.lin_conv_dim
        conv_state_bytes = (K - 1) * conv_dim * BF16
        zeros_conv = _bf(torch.zeros((K - 1) * conv_dim))
        for idx, addr in self._conv_state_dram.items():
            self.dma_write(DMA_DEVICE_H2C, addr, zeros_conv, conv_state_bytes)
        for idx in self._conv_state:
            self._conv_state[idx].zero_()
        for addr in self._vt_cache.values():        # each (position, lane) is ADDED exactly once
            self.dma_write(DMA_DEVICE_H2C, addr, _bf(torch.zeros(self._vt_elems)), self._vt_elems * BF16)
        self._cache_pos = 0


# ============================================================================
# Custom matvec kernels
# ============================================================================

def _emit_step4_matmul_sram_A(ue, B_DRAM: int, A_sram_addr: int,
                              out_sram_addr: int,
                              M: int, K: int, N: int) -> None:
    """Custom step-4 matmul for the Gated DeltaNet outer product, fused with
    the preceding bf16_transpose_core.

    Behavior matches matmat_mul_core(M, K, N, A_DRAM=b_pad_dram, B_DRAM=k_pad_h,
    OUTPUT_DRAM=outer_dram) for Qwen3.5-2B's recurrence shape (M=Dv=128, K=N=64,
    N=Dk=128), but:
      * reads A directly from SRAM at `A_sram_addr` (where bf16_transpose_core
        left its output at the canonical 0x2000 address) — no DMA round-trip
        through `b_pad_dram`.
      * leaves the output in SRAM at `out_sram_addr`; step 5's `eltwise_add_core`
        reads it from SRAM too, skipping the SRAM→DRAM→SRAM hop through
        `outer_dram`.

    Assumes single-chunk execution (M_chunk == M, N_chunk == N).  Verified for
    Qwen3.5-2B's (M=128, K=64, N=128): M_chunk = min(128, URAM_FULL//(K+N_chunk))
    = 128; N_chunk = min(128, URAM_NEAR_FULL//K//64*64) = 128.

    Saves 2 DMAs per head (A-load + output-store) ≈ 576 instructions/token.
    """
    bpe = 2
    # Load B into URAM_B (matches matmat_mul_core's convention).
    ue.accelerator_memory_to_sram(
        accelerator_dram_address=B_DRAM,
        sram_address=0x80000,
        element_size=N * K)
    # Emit M matvecs — A read directly from SRAM, no DMA.
    clear_en = 1
    for output_row in range(M):
        ue.start_queue_for_bf16_matvec_operation(
            max_clear_en=clear_en,
            fmax_context_addr=output_row,
            vector_sram_start_addr=A_sram_addr + output_row * K * bpe,
            matrix_sram_start_addr=0x80000,
            output_sram_wb_addr=out_sram_addr + output_row * N * bpe,
            K=K, N=N,
            bias_enable=False,
            lalu_mode=LALU_MODE.BYPASS,
            lalu_a=0, lalu_b=0)
        clear_en = 0


# ============================================================================
# DMA / capture helpers
# ============================================================================

def _bf(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(torch.bfloat16).contiguous().cpu()

def _pad_to_vec(t: torch.Tensor) -> torch.Tensor:
    """Pad a 1-D bf16 tensor to UE_VECTOR_SIZE (64) elements."""
    assert t.ndim == 1
    n = t.numel()
    if n >= UE_VECTOR_SIZE:
        return t[:UE_VECTOR_SIZE].contiguous()
    out = torch.zeros(UE_VECTOR_SIZE, dtype=torch.bfloat16)
    out[:n] = t
    return out

def _upload(ue, t: torch.Tensor) -> int:
    nb = t.numel() * BF16
    addr = ue.allocate_params_dram(nb)
    ue.dma_write(DMA_DEVICE_H2C, addr, _bf(t), nb)
    return addr

def _upload_fp4(ue, w: torch.Tensor):
    scales, packed = quantize_fp4_64(w)
    s_bytes, d_bytes = scales.numel() * BF16, packed.numel()
    scale_addr = ue.allocate_params_dram(s_bytes)
    ue.dma_write(DMA_DEVICE_H2C, scale_addr, scales, s_bytes)
    data_addr = ue.allocate_params_dram(d_bytes)
    ue.dma_write(DMA_DEVICE_H2C, data_addr, packed, d_bytes)
    return scale_addr, data_addr

def _alloc_tensor(ue, numel: int) -> int:
    return ue.allocate_tensor_dram(numel * BF16)

def _read_bf(ue, addr: int, shape) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    t = torch.zeros(n, dtype=torch.bfloat16)
    ue.dma_read(DMA_DEVICE_C2H, addr, t, n * BF16)
    return t.reshape(*shape).float()

def _emit_alpha_fpga_to_slots(ue, A_RAW_DRAM: int, DT_BIAS_DRAM: int,
                              C_DRAM: int, alpha_dram: int,
                              x_scratch: int, rx_scratch: int, y_scratch: int,
                              num_heads: int) -> None:
    """Emit α-on-FPGA pipeline into the active capture.

    Computes α[h] = exp(-c[h] · softplus(x[h])) for each head, then scatters
    each value into the padded alpha_dram slot so the recurrence's
    scalar-load reads the correct value without a host round-trip.

    Inputs (pre-uploaded to params DRAM, 64-element padded bf16 vectors):
      A_RAW_DRAM   : a_raw from A_pad projection (first num_heads elems valid)
      DT_BIAS_DRAM : dt_bias constants
      C_DRAM       : c = exp(A_log) constants
      alpha_dram   : pre-zeroed slot array [num_heads, 64] bf16; position 0 of
                     each 64-element block receives α[h]

    Scratch DRAM (temporary, UE_VECTOR_SIZE elements each):
      x_scratch, rx_scratch, y_scratch

    softplus is computed via the native identity:
        softplus(x) = relu(x) + log(1 + exp(-|x|))
    using LALU's CLAMP (=ReLU with [0, +inf]) and LOG (=log·clamp(1e-3, +inf))
    modes. The add and log must be emitted separately; see _emit_log1p_add.
    """
    N = UE_VECTOR_SIZE

    # SRAM scratch layout (re-uses slots freed after each sub-op completes;
    # safe because FPGA executes sequentially and recurrence runs AFTER us).
    SA_X     = 0x00000  # x = a_raw + dt_bias                  (URAM_A)
    SB_BIAS  = 0x80000  # dt_bias constant                      (URAM_B)
    SA_RX    = 0x00200  # relu(x)                              (URAM_A)
    SA_NX    = 0x00400  # -x                                   (URAM_A)
    SB_2RX   = 0x80200  # 2·relu(x)                            (URAM_B)
    SA_ABSX  = 0x00600  # |x| = 2·relu(x) - x                  (URAM_A)
    SA_NABSX = 0x00800  # -|x|                                 (URAM_A)
    SA_E     = 0x00A00  # exp(-|x|)                            (URAM_A)
    SB_L1P   = 0x80400  # log(1 + exp(-|x|))                 (URAM_B; eltwise_add needs cross-bank operands)
    SA_SP    = 0x01400  # softplus = relu(x) + log1p           (URAM_A)
    SB_C     = 0x80800  # c = exp(A_log)                        (URAM_B)
    SA_CS    = 0x01600  # c · softplus                         (URAM_A)
    SA_Y     = 0x01800  # y = exp(-c·sp) = α                   (URAM_A)
    SA_TMP   = 0x01A00  # 1-element scatter scratch            (URAM_A)

    def _emit_exp(src_sram, dst_sram, n):
        src_type, src_addr = ue.sram_address_to_uram_address(src_sram)
        dst_type, dst_addr = ue.sram_address_to_uram_address(dst_sram)
        rs = (n + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        ue.ue_arithmetic_op(
            BROADCAST_MODE.SCALAR_IN_REG.value, 0, 1, 0, 0,
            LALU_MODE.BYPASS.value,
            ue.float_to_bf16(0.0),
            dst_type.value, 0, dst_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            UE_MODE.EXP, 0,
            src_addr, 0, rs,
            0, 0, 0,
        )

    def _emit_log1p_add(src_sram, dst_sram, n):
        """Compute dst = log(src + 1.0) using supported, explicit stages."""
        src_type, src_addr = ue.sram_address_to_uram_address(src_sram)
        dst_type, dst_addr = ue.sram_address_to_uram_address(dst_sram)
        rs = (n + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
        # Do not fuse ADD_BROADCAST(+1) with LALU.LOG here. On hardware that
        # path applied the +1 but dropped LOG, turning log1p(x) into 1+x and
        # causing DeltaNet alpha over-decay. Use the tested
        # matmat_mul_core(log_enable=True) path instead.
        ue.ue_arithmetic_op(
            BROADCAST_MODE.SCALAR_IN_REG.value, 0, 1,
            0, 0,
            LALU_MODE.BYPASS.value,
            ue.float_to_bf16(1.0),
            dst_type.value, 0, dst_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            UE_MODE.ADD_BROADCAST, 0,
            src_addr, 0, rs,
            0, 0, 0,
        )
        # Spill src+1 to scratch, apply log through the tested identity-matmul
        # path, then restore relu(x), because matmat_mul_core clobbers SRAM.
        ue.sram_to_accelerator_memory(dst_sram, y_scratch, n)
        ue.matmat_mul_core(M=1, K=n, N=n,
                           A_DRAM_ADDR=y_scratch,
                           B_DRAM_ADDR=ue._identity_dram_addr,
                           OUTPUT_DRAM_ADDR=y_scratch,
                           log_enable=True)
        ue.accelerator_memory_to_sram(y_scratch, dst_sram, n)
        ue.accelerator_memory_to_sram(rx_scratch, SA_RX, n)

    # 1. Load dt_bias and a_raw; x = a_raw + dt_bias
    ue.accelerator_memory_to_sram(DT_BIAS_DRAM, SB_BIAS, N)
    ue.accelerator_memory_to_sram(A_RAW_DRAM,   SA_X,    N)
    ue.eltwise_add_core(SA_X, SB_BIAS, SA_X, N)

    # 2. relu(x) via identity matmul + LALU clamp(0, +inf).  v1.2 dropped
    # `relu_enable`; `clamp_enable=True` configures the LALU with
    # LALU_CLAMP_RELU_A=0, LALU_CLAMP_RELU_B=+inf which is exactly ReLU.
    ue.sram_to_accelerator_memory(SA_X, x_scratch, N)
    ue.matmat_mul_core(M=1, K=N, N=N,
                       A_DRAM_ADDR=x_scratch,
                       B_DRAM_ADDR=ue._identity_dram_addr,
                       OUTPUT_DRAM_ADDR=rx_scratch,
                       clamp_enable=True)
    ue.accelerator_memory_to_sram(rx_scratch, SA_RX, N)
    ue.accelerator_memory_to_sram(x_scratch,  SA_X,  N)  # matmul clobbered SRAM

    # 3. |x| = 2·relu(x) - x
    ue.broadcast_mul(scalar=-1.0, sram_start_addr=SA_X,  sram_wb_addr=SA_NX,  element_size=N)
    ue.broadcast_mul(scalar= 2.0, sram_start_addr=SA_RX, sram_wb_addr=SB_2RX, element_size=N)
    ue.eltwise_add_core(SB_2RX, SA_NX, SA_ABSX, N)

    # 4. Native softplus: softplus(x) = relu(x) + log(1 + exp(-|x|)).
    #    The +1 and LOG are intentionally separate; see _emit_log1p_add.
    ue.broadcast_mul(scalar=-1.0, sram_start_addr=SA_ABSX, sram_wb_addr=SA_NABSX, element_size=N)
    _emit_exp(SA_NABSX, SA_E, N)              # exp(-|x|)
    _emit_log1p_add(SA_E, SB_L1P, N)          # log(1 + exp(-|x|)) → URAM_B
    ue.eltwise_add_core(SA_RX, SB_L1P, SA_SP, N)  # softplus = relu(x) + log1p

    # 5. α = exp(-c · softplus)   (was: y = 1/α = exp(+c · softplus))
    # Recurrence consumes α directly via BF16_DOT_PRODUCT extraction + LALU RELU
    # — RELU(α)=α since α>0, populating LALU register without any 1/x recovery.
    ue.accelerator_memory_to_sram(C_DRAM, SB_C, N)
    ue.eltwise_mul_core(SA_SP, SB_C, SA_CS, N)
    ue.broadcast_mul(scalar=-1.0, sram_start_addr=SA_CS,
                     sram_wb_addr=SA_CS, element_size=N)
    _emit_exp(SA_CS, SA_Y, N)

    # 6. Write y to DRAM (aligned 64-element block).
    ue.sram_to_accelerator_memory(SA_Y, y_scratch, N)

    # 7. Spread y [N] → alpha_dram [num_heads, N] via matmul with a sparse
    #    selector `ue._alpha_spreader_dram` of shape [N, num_heads*N] where
    #    S[h, h*N] = 1 and everything else is 0.  Result:
    #        out[0, h*N]     = sum_k y[k] * S[k, h*N] = y[h]
    #        out[0, h*N + t] = 0   for t > 0
    #    which matches the recurrence's per-head [N]-block RSQRT load layout.
    #
    #    Per-element scatter via `accelerator_memory_to_sram(y_scratch+h*BF16, ...)`
    #    cannot work because DMA requires 128-byte aligned source addresses
    #    (h*2 bytes is unaligned for h>0 and silently reads y_scratch[0]).
    if _REC_BROADCAST_OUTER:
        return          # the recurrence reads alpha[h] from y_scratch by lane (eye-row dot)
    ue.matmat_mul_core(M=1, K=N, N=num_heads * N,
                       A_DRAM_ADDR=y_scratch,
                       B_DRAM_ADDR=ue._alpha_spreader_dram,
                       OUTPUT_DRAM_ADDR=alpha_dram,
                       is_B_quantized=False)


def _emit_inv_beta_fpga_to_slots(ue, BETA_RAW_DRAM: int, beta_dram: int,
                                 y_scratch: int, ones_dram: int,
                                 num_heads: int) -> None:
    """Emit β-on-FPGA pipeline: compute 1/β = 1 + exp(-raw_beta) and scatter
    each value into the padded beta_dram slot so the recurrence scalar-load
    reads the correct 1/β without a host round-trip.

    1/β = sigmoid(raw_beta)^-1 = 1 + exp(-raw_beta).

    SRAM scratch layout (does not conflict with α pipeline at 0x00000..0x01A00):
      SA_BRAW  = 0x02000  raw beta values (num_heads valid, rest zero)
      SA_NEG_B = 0x02200  -raw_beta
      SA_EXPNB = 0x02400  exp(-raw_beta)
      SB_ONES  = 0x82000  constant 1.0 vector
      SA_INV_B = 0x02600  1 + exp(-raw_beta) = 1/β
      SA_TMP   = 0x02800  1-element scatter scratch
    """
    N = UE_VECTOR_SIZE

    SA_BRAW  = 0x02000
    SA_NEG_B = 0x02200
    SA_EXPNB = 0x02400
    SB_ONES  = 0x82000
    SA_INV_B = 0x02600
    SA_TMP   = 0x02800

    def _emit_exp(src_sram, dst_sram, n):
        src_type, src_addr = ue.sram_address_to_uram_address(src_sram)
        dst_type, dst_addr = ue.sram_address_to_uram_address(dst_sram)
        rs = (n + N - 1) // N
        ue.ue_arithmetic_op(
            BROADCAST_MODE.SCALAR_IN_REG.value, 0, 1, 0, 0,
            LALU_MODE.BYPASS.value,
            ue.float_to_bf16(0.0),
            dst_type.value, 0, dst_addr,
            URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            UE_MODE.EXP, 0,
            src_addr, 0, rs,
            0, 0, 0,
        )

    # 1. Load raw beta and ones constant.
    ue.accelerator_memory_to_sram(BETA_RAW_DRAM, SA_BRAW, N)
    ue.accelerator_memory_to_sram(ones_dram,     SB_ONES, N)

    # 2. -raw_beta
    ue.broadcast_mul(scalar=-1.0, sram_start_addr=SA_BRAW, sram_wb_addr=SA_NEG_B,
                     element_size=N)

    # 3. exp(-raw_beta)
    _emit_exp(SA_NEG_B, SA_EXPNB, N)

    # 4. 1 + exp(-raw_beta) = 1/β
    ue.eltwise_add_core(SA_EXPNB, SB_ONES, SA_INV_B, N)

    # 5. Write 1/β to DRAM (aligned).
    ue.sram_to_accelerator_memory(SA_INV_B, y_scratch, N)

    # 6. Spread via matmul with the same spreader as α (identical M=N=num_heads
    #    pattern).  See `_emit_alpha_fpga_to_slots` for the rationale.
    ue.matmat_mul_core(M=1, K=N, N=num_heads * N,
                       A_DRAM_ADDR=y_scratch,
                       B_DRAM_ADDR=ue._alpha_spreader_dram,
                       OUTPUT_DRAM_ADDR=beta_dram,
                       is_B_quantized=False)

    # 7. Per-head invert each slot in-place: 1/β at slot[h, 0] → β at slot[h, 0].
    # The slot has 1/β at pos 0, zeros elsewhere (post-spreader).
    #   (a) RMS over slot gives sum(x²) = (1/β)²;
    #   (b) LALU_RSQRT(scalar=1.0) gives β = 1/sqrt((1/β)²) — held in LALU register;
    #   (c) broadcast_mul reads a pre-loaded e_0=[1,0,...,0] vector and multiplies
    #       it by the LALU value, materialising [β, 0, ..., 0] in SRAM;
    #   (d) DMA that back to the slot — slot now has β at position 0.
    # After this the recurrence consumes β directly via dot_product+RELU,
    # uniform with α (no RSQRT recovery in the recurrence body).
    SA_BETA_INV = 0x02A00
    SA_E0_LOCAL = 0x02C00
    inv_type, inv_addr = ue.sram_address_to_uram_address(SA_BETA_INV)
    e0_type, e0_addr = ue.sram_address_to_uram_address(SA_E0_LOCAL)
    # Load e_0 once for the whole β pipeline call (reused across 16 heads).
    ue.accelerator_memory_to_sram(ue._e0_dram, SA_E0_LOCAL, N)
    for h in range(num_heads):
        slot_addr = beta_dram + h * N * 2
        ue.accelerator_memory_to_sram(slot_addr, SA_BETA_INV, N)
        # RMS+RSQRT — β = 1/(1/β) into LALU register, no URAM writeback.
        ue.ue_arithmetic_op(
            0, 0, 1, 0, 0,
            LALU_MODE.MODE_RSQRT.value,
            ue.float_to_bf19(1.0),
            inv_type.value, 0, 0,
            URAM_WRITE_SRC.URAM_WB_DISABLE.value,
            UE_MODE.RMS, 0, inv_addr, 0, 1, 0, 0, 0,
        )
        # broadcast_mul: e_0 (URAM_A) * β (LALU) → [β,0,...,0] at SA_BETA_INV.
        ue.start_queue_broadcast(
            UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
            SA_E0_LOCAL, SA_BETA_INV, N)
        ue.sram_to_accelerator_memory(SA_BETA_INV, slot_addr, N)


# Recurrence outer product as per-row scalar broadcasts (see Phase C) instead of the
# lane-0 scatter of k and delta + a K=64 matmul per head.
_REC_BROADCAST_OUTER = os.environ.get("HARU_REC", "fused") != "legacy"   # legacy: scatter + K=64 matmul
_REC_FUSED = os.environ.get("HARU_REC", "fused") == "fused"   # one S load + one S store per head

# Attention value path: persistent transposed value cache updated one column per step
# (HARU_ATTN=legacy: unified_attention_core, which re-transposes the whole V cache per call).
_ATTN_VT = os.environ.get("HARU_ATTN", "vt") != "legacy"

_K_PRE_COLS = 2048      # max columns per k-pad transpose: keeps bf16_transpose_core on its 64-row path


def _k_pre_cols(ue) -> int:
    """Columns per k-pad transpose part: 2048 on one engine; with N engines one part per
    engine (num_heads * Dk / N), so the parts line up with the recurrence's head shards."""
    total = ue.lin_num_v_heads * ue.lin_head_k_dim
    cols = min(_K_PRE_COLS, total // max(2, ue.multi_core))
    assert total % cols == 0 and cols % UE_VECTOR_SIZE == 0
    return cols


def _emit_k_pad_fpga(ue, K_L2_DRAM: int, k_pad_dram: int,
                     num_heads: int, Dk: int, N: int) -> None:
    """Scatter K_L2 [num_heads, Dk] into k_pad_dram [num_heads, Dk, N]: element (h, dk)
    lands in lane 0 of its own N-wide row (the layout the outer-product matmul reads).

    That layout is the TRANSPOSE of an [N, num_heads*Dk] matrix whose row 0 is K_L2 and
    whose other rows are zero, so it is a row copy plus bf16_transpose_core, in column
    parts of _K_PRE_COLS.  The inherited form ran one spreader matmul per head
    (M=1, K=Dk, N=Dk*N against a 2 MB selector): 35% of the LM step (measured, 195 ms).
    ue._k_pre_dram[j] are pre-zeroed [N, _K_PRE_COLS] buffers; only row 0 is ever written.
    """
    total, cols = num_heads * Dk, _k_pre_cols(ue)
    assert len(ue._k_pre_dram) == total // cols
    SA = 0x40000

    def part(e, j):
        pre = ue._k_pre_dram[j]
        e.accelerator_memory_to_sram(K_L2_DRAM + j * cols * BF16, SA, cols)
        e.sram_to_accelerator_memory(SA, pre, cols)
        kw = {} if e is ue else dict(IDENTITY_DRAM_ADDR=ue._identity_dram_addr)
        e.bf16_transpose_core(M=N, N=cols, INPUT_DRAM_ADDR=pre,
                              OUTPUT_DRAM_ADDR=k_pad_dram + j * cols * N * BF16, **kw)

    dec = ue._decode_sharder
    if dec is not None and ue._compile_mode:
        dec.scheduler.sharded_region(
            len(ue._k_pre_dram),
            lambda ctx: [part(ctx.unsafe_ue, j) for j in range(ctx.row_offset, ctx.row_offset + ctx.rows)])
    else:
        for j in range(len(ue._k_pre_dram)):
            part(ue, j)


def _emit_rope_split_64(
        ue,
        src_dram: int,
        out_dram: int,
        cos_pad_dram: int,
        neg_sin_pad_dram: int,
        sin_hi_pad_dram: int,
        rot_dim: int,
        pass_len: int,
        load_cos_sin: bool = True,
) -> None:
    """Manual HF RoPE for rot_dim=64 without rope_core_dram.

    rope_core_dram is unusable for N=64 because internally it accesses
    x_sram_addr + half_N*2 = addr+64, which violates the 128-byte SRAM
    alignment required by eltwise_mul_core.

    Layout:  half_rot = rot_dim//2 = 32 elements = 64 bytes.
    Stores x_lo and x_hi each in a 128-byte-aligned 64-element SRAM slot,
    with the upper 32 positions left as garbage (multiplied by zero-padded
    cos/sin, so they vanish in the result).

    SRAM map (all 128-byte aligned):
      URAM_A: SA_X_LO=0x40000  SA_X_HI=0x40080
              SA_OUT_LO=0x40100 SA_OUT_HI=0x40180
              SA_TMP_A=0x40200  SA_PASS=0x40280
      URAM_B: SB_COS=0x80000   SB_NEG_SIN=0x80080
              SB_SIN_HI=0x80100 SB_TMP_B=0x80180

    cos_pad, neg_sin_pad, sin_hi_pad are each rot_dim bf16 elements with
    only positions [0:half_rot] populated (the rest are zero).
    """
    half_rot = rot_dim // 2
    SA_X_LO   = 0x40000
    SA_X_HI   = 0x40080
    SA_OUT_LO  = 0x40100
    SA_OUT_HI  = 0x40180
    SA_TMP_A   = 0x40200
    SA_PASS    = 0x40280
    SB_COS     = 0x80000
    SB_NEG_SIN = 0x80080
    SB_SIN_HI  = 0x80100
    SB_TMP_B   = 0x80180  # bank B temp for eltwise_mul output (add needs A+B inputs)

    if load_cos_sin:
        if getattr(ue, '_compile_mode', False):
            # Register-addressed cos/sin loads: TMP_REG = POS_ROPE_REG + base_addr,
            # DMA source DRAM addr taken from TMP_REG at runtime (PBI-override lowering).
            ue.generate_instruction_add_imm(ue._ISA_POS_ROPE_REG, ue_35bit_addr_shifter(cos_pad_dram),     ue._ISA_TMP_REG)
            ue.accelerator_memory_to_sram(cos_pad_dram,     SB_COS,     rot_dim, general_reg_src=ue._ISA_TMP_REG)
            ue.generate_instruction_add_imm(ue._ISA_POS_ROPE_REG, ue_35bit_addr_shifter(neg_sin_pad_dram), ue._ISA_TMP_REG)
            ue.accelerator_memory_to_sram(neg_sin_pad_dram, SB_NEG_SIN, rot_dim, general_reg_src=ue._ISA_TMP_REG)
            ue.generate_instruction_add_imm(ue._ISA_POS_ROPE_REG, ue_35bit_addr_shifter(sin_hi_pad_dram),  ue._ISA_TMP_REG)
            ue.accelerator_memory_to_sram(sin_hi_pad_dram,  SB_SIN_HI,  rot_dim, general_reg_src=ue._ISA_TMP_REG)
        else:
            ue.accelerator_memory_to_sram(cos_pad_dram,     SB_COS,     rot_dim)
            ue.accelerator_memory_to_sram(neg_sin_pad_dram, SB_NEG_SIN, rot_dim)
            ue.accelerator_memory_to_sram(sin_hi_pad_dram,  SB_SIN_HI,  rot_dim)

    # Load x_lo (first half_rot elements) and x_hi (second half_rot elements).
    # Each occupies a full 128-byte aligned slot; upper 32 positions are
    # garbage but cancel out when multiplied with zero-padded cos/sin.
    ue.accelerator_memory_to_sram(src_dram,                    SA_X_LO, half_rot)
    ue.accelerator_memory_to_sram(src_dram + half_rot * BF16,  SA_X_HI, half_rot)

    # out_lo = x_lo*cos_lo + x_hi*neg_sin_lo
    ue.eltwise_mul_core(SA_X_LO, SB_COS,     SB_TMP_B,  rot_dim)
    ue.eltwise_mul_core(SA_X_HI, SB_NEG_SIN, SA_TMP_A,  rot_dim)
    ue.eltwise_add_core(SA_TMP_A, SB_TMP_B,  SA_OUT_LO, rot_dim)

    # out_hi = x_hi*cos_hi + x_lo*sin_hi  (cos_lo==cos_hi for HF repeated-half)
    ue.eltwise_mul_core(SA_X_HI, SB_COS,    SB_TMP_B,  rot_dim)
    ue.eltwise_mul_core(SA_X_LO, SB_SIN_HI, SA_TMP_A,  rot_dim)
    ue.eltwise_add_core(SA_TMP_A, SB_TMP_B, SA_OUT_HI, rot_dim)

    # Write first half_rot → out_dram[0:half_rot]
    ue.sram_to_accelerator_memory(SA_OUT_LO, out_dram,                    half_rot)
    # Write second half_rot → out_dram[half_rot:rot_dim]
    ue.sram_to_accelerator_memory(SA_OUT_HI, out_dram + half_rot * BF16,  half_rot)

    # Passthrough: x[rot_dim:] → out_dram[rot_dim:]
    if pass_len > 0:
        ue.accelerator_memory_to_sram(src_dram + rot_dim * BF16, SA_PASS, pass_len)
        ue.sram_to_accelerator_memory(SA_PASS, out_dram + rot_dim * BF16, pass_len)


def _exec_captured(ue, timeout: float = 60.0):
    if getattr(ue, '_compile_mode', False):
        # In compile mode: leave instructions in the global capture buffer.
        # Do NOT halt, flush, or execute — compile_decoder does that at the end.
        ue._current_capture_has_patches = False
        ue._pending_scalar_patches.clear()
        return
    ue.generate_instruction_halt()
    ue.stop_capture()
    idx = ue._exec_idx
    ue._exec_idx += 1
    cached_addr = ue._exec_cache.get(idx)
    if cached_addr is None:
        # First sighting of this capture slot — serialize, upload, record.
        # If the capture carries scalar patches (recurrence record OR replay
        # both queue them), mutate Instruction.words before serialization so
        # the written DRAM bytes reflect this step's α/β/k exactly.
        if ue._current_capture_has_patches:
            _apply_word_patches(ue)
        prog_addr = ue.get_program_dram_addr()
        ue.write_captured_instructions_to_dram(prog_addr)
        ue.allocate_program_dram(ue.get_capture_instruction_size_bytes())
        ue._exec_cache[idx] = prog_addr
        if ue._current_capture_has_patches:
            # Snapshot the bytes + precomputed patch offsets/indices.  From
            # the second step onward, per-step scalar patching runs in
            # vectorized numpy over this cached bytearray — skipping the
            # Instruction.get_bytes() serialization loop (~60 ms/capture).
            ue._patched_bytes_cache[idx] = _build_patched_bytes_cache(ue)
    elif ue._current_capture_has_patches:
        _apply_scalar_patches_and_write(ue, idx, cached_addr)
        prog_addr = cached_addr
    else:
        # Byte-identical to the image already in DRAM — skip the DMA write.
        prog_addr = cached_addr
    ue.start_execute_from_dram(prog_addr)
    ue.wait_queue(timeout)
    # HW latency counter (µs) accumulates over all captures in a step —
    # generate() divides theoretical FLOPs by it to report GFLOP/s.
    ue._step_hw_latency_us += ue.report_latency_in_us()
    ue.clear_capture_buffer()
    ue._current_capture_has_patches = False
    ue._pending_scalar_patches.clear()


def _apply_word_patches(ue) -> None:
    """Mutate Instruction.words for every pending scalar patch so a
    subsequent write_captured_instructions_to_dram emits correct bytes.
    Only called on the FIRST write of a patched capture (i.e., the first
    step that flows through this capture); subsequent steps bypass
    Instruction serialization entirely via _apply_scalar_patches_and_write."""
    _f2bf16 = ue.float_to_bf16
    for _, start_inst_idx, patches, alpha, beta, k in ue._pending_scalar_patches:
        alpha_np = alpha.detach().float().cpu().numpy()
        beta_np  = beta.detach().float().cpu().numpy()
        k_np     = k.detach().float().cpu().numpy()
        for inst_idx, kind, t, h, i in patches:
            if kind == 'alpha':
                val = float(alpha_np[t, h])
            elif kind == 'neg_beta':
                val = -float(beta_np[t, h])
            elif kind == 'beta':
                val = float(beta_np[t, h])
            else:  # 'k'
                val = float(k_np[t, h, i])
            enc = _f2bf16(val) & 0x1FFFFF
            w = ue.capture_buffer[start_inst_idx + inst_idx].words
            w[5] = (w[5] & ~(0x3F << 26)) | ((enc & 0x3F) << 26)
            w[6] = (w[6] & ~0x7FFF) | ((enc >> 6) & 0x7FFF)


def _build_patched_bytes_cache(ue) -> dict:
    """Called on the FIRST execute of a patched capture.  Serializes the
    current capture_buffer into a single bytearray, and prebuilds numpy
    index arrays so per-step scalar patching runs in vectorized numpy (vs
    ~40 µs/scalar Python loops).  The scalar field is bf16 (16 bits) spread
    across three bytes at byte offsets (+23, +24, +25) of each instruction:
        byte+23 bits [2:8] ← bf16[0:6]
        byte+24 bits [0:8] ← bf16[6:14]
        byte+25 bits [0:2] ← bf16[14:16]
    """
    inst_bytes = bytearray()
    for inst in ue.capture_buffer:
        inst_bytes.extend(inst.get_bytes())

    # Concatenate patches from every recurrence replay in this capture.
    all_byte_offs, all_kinds, all_t, all_h, all_i = [], [], [], [], []
    kind_to_int = {'alpha': 0, 'neg_beta': 1, 'beta': 2, 'k': 3}
    for _, start_inst_idx, patches, _, _, _ in ue._pending_scalar_patches:
        for inst_idx, scalar_kind, t, h, i in patches:
            all_byte_offs.append((start_inst_idx + inst_idx) * 32)
            all_kinds.append(kind_to_int[scalar_kind])
            all_t.append(t)
            all_h.append(h)
            all_i.append(i if i >= 0 else 0)
    return {
        "bytes":     inst_bytes,
        "byte_offs": np.asarray(all_byte_offs, dtype=np.int64),
        "kinds":     np.asarray(all_kinds, dtype=np.int8),
        "tt":        np.asarray(all_t, dtype=np.int64),
        "hh":        np.asarray(all_h, dtype=np.int64),
        "ii":        np.asarray(all_i, dtype=np.int64),
    }


def _apply_scalar_patches_and_write(ue, idx: int, prog_addr: int) -> None:
    """Apply α/β/k scalar mutations in-place on the cached byte buffer for
    capture `idx`, then DMA the buffer to DRAM.  Vectorized via numpy —
    ~37K scalar writes per step complete in a few ms instead of ~60 ms each
    in a Python loop.

    Scalar encoding in each instruction's 32-byte record (little-endian):
      byte +23, bits [2:8]  ← bf16 bits [0:6]
      byte +24, bits [0:8]  ← bf16 bits [6:14]
      byte +25, bits [0:2]  ← bf16 bits [14:16]
    """
    cache = ue._patched_bytes_cache.get(idx)
    if cache is None:
        ue.write_captured_instructions_to_dram(prog_addr)
        return
    buf: bytearray = cache["bytes"]
    byte_offs = cache["byte_offs"]
    kinds     = cache["kinds"]
    tt        = cache["tt"]
    hh        = cache["hh"]
    ii        = cache["ii"]

    pending = ue._pending_scalar_patches
    if len(pending) != 1:
        raise RuntimeError(
            f"unexpected number of recurrence replays in capture {idx}: "
            f"{len(pending)}; expected exactly 1")
    _, _, _, alpha_host, beta_host, k_host = pending[0]
    alpha_np = alpha_host.detach().float().cpu().numpy()
    beta_np  = beta_host.detach().float().cpu().numpy()
    k_np     = k_host.detach().float().cpu().numpy()

    # Gather per-patch values in one vectorized pass.
    vals = np.empty(byte_offs.shape, dtype=np.float32)
    m_alpha    = (kinds == 0)
    m_neg_beta = (kinds == 1)
    m_beta     = (kinds == 2)
    m_k        = (kinds == 3)
    vals[m_alpha]    = alpha_np[tt[m_alpha], hh[m_alpha]]
    vals[m_neg_beta] = -beta_np[tt[m_neg_beta], hh[m_neg_beta]]
    vals[m_beta]     = beta_np[tt[m_beta], hh[m_beta]]
    vals[m_k]        = k_np[tt[m_k], hh[m_k], ii[m_k]]

    # fp32 → bf16 via round-to-nearest-even on the high 16 bits.
    as_u32  = vals.view(np.uint32)
    rounded = as_u32 + ((as_u32 >> 16) & 1) + 0x7FFF
    enc16   = (rounded >> 16).astype(np.uint16)
    lo6  = (enc16 & 0x3F).astype(np.uint8)
    mid8 = ((enc16 >> 6) & 0xFF).astype(np.uint8)
    hi2  = ((enc16 >> 14) & 0x03).astype(np.uint8)

    # Scatter bf16 bits into bytes +23/+24/+25 of each instruction.
    buf_arr = np.frombuffer(buf, dtype=np.uint8)
    b23_off = byte_offs + 23
    b24_off = byte_offs + 24
    b25_off = byte_offs + 25
    buf_arr[b23_off] = (buf_arr[b23_off] & 0x03) | (lo6 << 2)
    buf_arr[b24_off] = mid8
    buf_arr[b25_off] = (buf_arr[b25_off] & 0xFC) | hi2

    ue.dma_write(DMA_DEVICE_H2C, prog_addr, bytes(buf), len(buf))


def _cached_emit(ue, key, emit_fn) -> None:
    """Emit via `emit_fn`, caching the instruction span it appends to
    `ue.capture_buffer` keyed by `key`.  On subsequent calls with the same
    key, splice the cached Instruction list into the capture buffer instead
    of running emit_fn.  emit_fn must only append to capture_buffer (no
    other side effects).  Used to eliminate the ~50 µs/instruction Python
    emission cost from decode-step hot paths."""
    if getattr(ue, "_compile_mode", False) and getattr(ue, "multi_core", 1) > 1:
        # A cached primary span alone would omit its workers' matching rounds.
        emit_fn()
        return
    cached = ue._primitive_cache.get(key)
    if cached is None:
        start = ue.capture_count
        emit_fn()
        end = ue.capture_count
        ue._primitive_cache[key] = list(ue.capture_buffer[start:end])
        return
    ue.capture_buffer.extend(cached)
    ue.capture_count += len(cached)
    ue._inst_id += len(cached)


# ============================================================================
# Per-layer weight extraction + upload
# ============================================================================
# The flow is split into two phases so the expensive FP4 quantization runs
# once and the results are cached in a binary file under haru_4b_bin/:
#
#   extract(hf_model) → dict of tensors / (scales, packed) tuples     [~20 s]
#   torch.save(extracted, weights_bin)                                [~2 s]
#   upload(extracted → FPGA DRAM)                                      [~5 s]
#
# Subsequent runs: torch.load(weights_bin) + upload, skipping the HF model
# load + quantization entirely.

def _pad_rows(W: torch.Tensor, target_rows: int) -> torch.Tensor:
    pad = target_rows - W.shape[0]
    if pad <= 0:
        return W
    return torch.cat([W, torch.zeros(pad, W.shape[1], dtype=W.dtype)], 0)


def _extract_linear_attn_weights(g, idx: int) -> Dict:
    """Quantize + materialize one Gated-DeltaNet layer's weights on host
    (no FPGA calls).  `g(key)` returns a checkpoint tensor; FP4 projections
    become (scales_bf16, packed_u8) pairs."""
    p = f"lm.layers.{idx}."
    la = p + "linear_attn."
    return dict(
        GAMMA_INPUT=(g(p + "input_layernorm.weight").float() + 1.0).to(torch.bfloat16),
        GAMMA_POST =(g(p + "post_attention_layernorm.weight").float() + 1.0).to(torch.bfloat16),
        GAMMA_GATED=g(la + "norm.weight").float().to(torch.bfloat16),
        Q_QKV =quantize_lm_64(g(la + "in_proj_qkv.weight").float()),
        Q_Z   =quantize_lm_64(g(la + "in_proj_z.weight").float()),
        Q_OUT =quantize_lm_64(g(la + "out_proj.weight").float()),
        Q_GATE=quantize_lm_64(g(p + "mlp.gate_proj.weight").float()),
        Q_UP  =quantize_lm_64(g(p + "mlp.up_proj.weight").float()),
        Q_DOWN=quantize_lm_64(g(p + "mlp.down_proj.weight").float()),
        W_B_PAD=_pad_rows(g(la + "in_proj_b.weight").float(), UE_VECTOR_SIZE).to(torch.bfloat16),
        W_A_PAD=_pad_rows(g(la + "in_proj_a.weight").float(), UE_VECTOR_SIZE).to(torch.bfloat16),
        # Host-resident at decode time (used by α computation + causal conv):
        A_log   =g(la + "A_log").float().clone(),
        dt_bias =g(la + "dt_bias").float().clone(),
        W_conv1d=g(la + "conv1d.weight").float().clone(),
    )


def _extract_full_attn_weights(g, idx: int) -> Dict:
    """Quantize + materialize one full-attn layer's weights on host."""
    p = f"lm.layers.{idx}."
    at = p + "self_attn."
    return dict(
        GAMMA_INPUT=(g(p + "input_layernorm.weight").float() + 1.0).to(torch.bfloat16),
        GAMMA_POST =(g(p + "post_attention_layernorm.weight").float() + 1.0).to(torch.bfloat16),
        GAMMA_Q_N  =(g(at + "q_norm.weight").float() + 1.0).to(torch.bfloat16),
        GAMMA_K_N  =(g(at + "k_norm.weight").float() + 1.0).to(torch.bfloat16),
        Q_Q =quantize_lm_64(g(at + "q_proj.weight").float()),
        Q_K =quantize_lm_64(g(at + "k_proj.weight").float()),
        Q_V =quantize_lm_64(g(at + "v_proj.weight").float()),
        Q_O =quantize_lm_64(g(at + "o_proj.weight").float()),
        Q_G =quantize_lm_64(g(p + "mlp.gate_proj.weight").float()),
        Q_U =quantize_lm_64(g(p + "mlp.up_proj.weight").float()),
        Q_D =quantize_lm_64(g(p + "mlp.down_proj.weight").float()),
    )


def _upload_fp4_pair(ue, pair) -> Tuple[int, int]:
    """Upload a pre-quantized (scales_bf16, packed_u8) pair to FPGA params
    DRAM.  Returns (scale_addr, data_addr)."""
    scales, packed = pair
    if getattr(ue, "_lm_host_only", False):
        return _stash_lm_pair(ue, scales, packed)
    s_bytes = scales.numel() * BF16
    d_bytes = packed.numel()
    scale_addr = ue.allocate_params_dram(s_bytes)
    ue.dma_write(DMA_DEVICE_H2C, scale_addr, scales, s_bytes)
    data_addr = ue.allocate_params_dram(d_bytes)
    ue.dma_write(DMA_DEVICE_H2C, data_addr, packed, d_bytes)
    return scale_addr, data_addr


def _stash_lm_pair(ue, scales, packed) -> Tuple[int, int]:
    """int8 LM: no copy in the shared map.  Keep the host tensors until the sharder
    writes each engine's column block straight into its private window, and hand back
    two KEYS (not DRAM addresses; above any real address) that name the weight."""
    key = (1 << 48) + 2 * len(ue._lm_host_pairs)
    ue._lm_host_pairs[key + 1] = (scales.contiguous(), packed.contiguous(), key)
    return key, key + 1


def _upload_fp4_pair_fused(ue, pairs) -> Tuple[int, int]:
    """Upload a list of (scales, packed) FP4 pairs as ONE contiguous weight,
    concatenated along the output-row dim (i.e. along the flattened-block
    dimension — since `quantize_fp4_64` flattens row-major and blocks never
    span rows, cat([scales_A, scales_B]) and cat([packed_A, packed_B]) is
    exactly what you get from `quantize_fp4_64(cat([W_A, W_B], dim=0))`).

    Returns one (scale_addr, data_addr) pair addressing the fused weight, so
    a single `run_fp4_matmul` with N=sum(N_i) replaces N separate matmuls."""
    scales_all = torch.cat([p[0] for p in pairs], dim=0).contiguous()
    packed_all = torch.cat([p[1] for p in pairs], dim=0).contiguous()
    if getattr(ue, "_lm_host_only", False):
        return _stash_lm_pair(ue, scales_all, packed_all)
    s_bytes = scales_all.numel() * BF16
    d_bytes = packed_all.numel()
    scale_addr = ue.allocate_params_dram(s_bytes)
    ue.dma_write(DMA_DEVICE_H2C, scale_addr, scales_all, s_bytes)
    data_addr = ue.allocate_params_dram(d_bytes)
    ue.dma_write(DMA_DEVICE_H2C, data_addr, packed_all, d_bytes)
    return scale_addr, data_addr


def _split_fp4_k(pair, N: int, K: int):
    """An FP4 [N, K] weight as input-column parts of K <= SCALE_BRAM_ELEMENTS each.
    FP4 blocks are 64 elements along K and never straddle a part boundary, so the parts
    are slices of the already-quantized data: out = sum_i part_i . x[k_i : k_i + Kp]."""
    parts = 1
    while K // parts > user_dma_core.SCALE_BRAM_ELEMENTS:
        parts *= 2
    if parts == 1:
        return [pair]
    Kp = K // parts
    assert K % parts == 0 and Kp % UE_VECTOR_SIZE == 0
    s, d = pair[0].view(N, K // UE_VECTOR_SIZE), pair[1].view(N, -1)      # 4-bit: K/2 bytes, 8-bit: K
    per = d.shape[1] // parts
    return [(s[:, i * Kp // UE_VECTOR_SIZE:(i + 1) * Kp // UE_VECTOR_SIZE].contiguous().view(-1),
             d[:, i * per:(i + 1) * per].contiguous().view(-1)) for i in range(parts)]


def _upload_down(ue, pair, out: Dict, key: str) -> None:
    """Upload down_proj as K-parts: out[key] = [(scale, data), ...], out[f"{key}_{i}"] each."""
    H, I = ue.hidden_size, ue.mlp_dim
    out[key] = [_upload_fp4_pair(ue, p) for p in _split_fp4_k(pair, H, I)]
    for i, addrs in enumerate(out[key]):
        out[f"{key}_{i}"] = addrs


def run_fp4_down(ue, T: int, K: int, N: int, A_DRAM: int, parts: list) -> int:
    """down_proj over K-parts: sum_i fp4(A[:, k_i : k_i + Kp], part_i)."""
    Kp = K // len(parts)
    assert T == 1 or len(parts) == 1, "K-parts read contiguous column slices: single row only"
    acc = None
    for i, (scale, data) in enumerate(parts):
        o = run_fp4_matmul(ue, M=T, K=Kp, N=N, A_DRAM=A_DRAM + i * Kp * BF16,
                           B_SCALE=scale, B_DATA=data, batched=True)
        acc = o if acc is None else run_eltwise_op_dram(ue, acc, o, numel=T * N, op="add", batched=True)
    return acc


def _upload_linear_attn_weights(ue, ex: Dict) -> Dict:
    """DMA a per-extracted linear-attn layer to FPGA; returns DRAM-address
    dict consumed by _run_linear_attn_layer."""
    out = dict(
        GAMMA_INPUT=_upload(ue, ex["GAMMA_INPUT"]),
        GAMMA_POST =_upload(ue, ex["GAMMA_POST"]),
        GAMMA_GATED=_upload(ue, ex["GAMMA_GATED"]),
        Q_QKV =_upload_fp4_pair(ue, ex["Q_QKV"]),
        Q_Z   =_upload_fp4_pair(ue, ex["Q_Z"]),
        Q_OUT =_upload_fp4_pair(ue, ex["Q_OUT"]),
        Q_GATE=_upload_fp4_pair(ue, ex["Q_GATE"]),
        Q_UP  =_upload_fp4_pair(ue, ex["Q_UP"]),
        W_B_PAD=_upload(ue, ex["W_B_PAD"]),
        W_A_PAD=_upload(ue, ex["W_A_PAD"]),
        # in_proj_a rows in lanes 0..31 and in_proj_b rows in lanes 32..63 of ONE N=64
        # projection: half the weight bytes of the two zero-padded ones (T=1 path).
        W_AB_PAD=_upload(ue, torch.cat([ex["W_A_PAD"][:UE_VECTOR_SIZE // 2],
                                        ex["W_B_PAD"][:UE_VECTOR_SIZE // 2]], 0)),
        A_log   =ex["A_log"],
        dt_bias =ex["dt_bias"],
        W_conv1d=ex["W_conv1d"],
        # α-on-FPGA: dt_bias and c=exp(A_log) pre-uploaded padded to UE_VECTOR_SIZE.
        # Stored in params DRAM so they survive reset_tensor_dram_addr().
        DT_BIAS_FPGA=_upload(ue, _pad_to_vec(ex["dt_bias"].to(torch.bfloat16))),
        C_FPGA      =_upload(ue, _pad_to_vec(ex["A_log"].exp().to(torch.bfloat16))),
    )
    _upload_down(ue, ex["Q_DOWN"], out, "Q_DOWN")
    return out


def _upload_full_attn_weights(ue, ex: Dict) -> Dict:
    """DMA a per-extracted full-attn layer to FPGA.

    K and V projections share the same input and row-major FP4 block layout,
    so we upload them in one contiguous chunk (`Q_KV`).  For the T=1 decode
    path, one `run_fp4_matmul(N=2*kv_size)` replaces two separate matmuls.
    The T>1 prefill path still uses Q_K / Q_V separately — those are just
    subpointers into the same fused chunk (zero extra DRAM).
    """
    # Upload K and V as one block, then expose the K-only and V-only subviews.
    Q_KV = _upload_fp4_pair_fused(ue, [ex["Q_K"], ex["Q_V"]])
    k_scales_bytes = ex["Q_K"][0].numel() * BF16
    k_packed_bytes = ex["Q_K"][1].numel()
    Q_K = (Q_KV[0], Q_KV[1])
    Q_V = (Q_KV[0] + k_scales_bytes, Q_KV[1] + k_packed_bytes)
    out = dict(
        GAMMA_INPUT=_upload(ue, ex["GAMMA_INPUT"]),
        GAMMA_POST =_upload(ue, ex["GAMMA_POST"]),
        GAMMA_Q_N  =_upload(ue, ex["GAMMA_Q_N"]),
        GAMMA_K_N  =_upload(ue, ex["GAMMA_K_N"]),
        Q_Q =_upload_fp4_pair(ue, ex["Q_Q"]),
        Q_K =Q_K,  Q_V=Q_V,  Q_KV=Q_KV,
        Q_O =_upload_fp4_pair(ue, ex["Q_O"]),
        Q_G =_upload_fp4_pair(ue, ex["Q_G"]),
        Q_U =_upload_fp4_pair(ue, ex["Q_U"]),
    )
    _upload_down(ue, ex["Q_D"], out, "Q_D")
    return out



# ============================================================================
# Instruction-bin save/load
# ----------------------------------------------------------------------------
# After the first decode step populates the instruction caches, we serialize
# them into the unified haru_4b_bin/programs.bin (decoder section). On subsequent runs we load the
# caches back and DMA the recorded bytes to the same prog_addrs — skipping
# the ~12 s of Python instruction emission on the first decode step.
#
# Instruction objects are serialized as raw 32-byte blobs (their in-memory
# representation is just .words = list of 8 uint32).  On load we rebuild the
# objects via `Instructions()` + struct.unpack.
# ============================================================================

from user_dma_core import Instructions   # noqa: E402


def _bytes_to_insts(b) -> list:
    """Decode a raw decoder-binary blob (32-byte instructions) back into a
    list of Instructions objects.  Used by `load_instructions` to rehydrate
    the pre-compiled decoder binary from disk on repeat runs."""
    import struct as _struct
    out = []
    for off in range(0, len(b), 32):
        inst = Instructions()
        for j in range(8):
            inst.words[j] = _struct.unpack_from("<I", b, off + j * 4)[0]
        out.append(inst)
    return out


# ============================================================================
# FPGA primitive wrappers (one capture each)
# ============================================================================

# Every run_* helper below accepts `batched=False`.  When `batched=True`,
# the helper assumes the caller has already called `ue.start_capture()` and
# will call `_exec_captured(ue)` itself — the helper just emits instructions.
# This lets the layer functions bundle many primitives into one capture and
# one DMA-write/execute round trip, instead of paying that cost per primitive.

def run_rms_norm_dram(ue, M: int, N: int, X_DRAM: int, GAMMA_DRAM: int,
                      batched: bool = False) -> int:
    OUT = _alloc_tensor(ue, M * N)
    if not batched:
        ue.start_capture()
    key = ("rms_norm", M, N, X_DRAM, OUT, GAMMA_DRAM)
    _cached_emit(ue, key, lambda: ue.rms_norm_core_dram(
        M=M, N=N, A_DRAM_ADDR=X_DRAM,
        OUTPUT_DRAM_ADDR=OUT, GAMMA_DRAM_ADDR=GAMMA_DRAM))
    if not batched:
        _exec_captured(ue)
    return OUT


def _get_identity_dram(ue, N: int) -> int:
    if N in ue._identity_matrix_cache:
        return ue._identity_matrix_cache[N]
    addr = _upload(ue, torch.eye(N, dtype=torch.float32))
    ue._identity_matrix_cache[N] = addr
    return addr


def run_silu_dram(ue, X_DRAM: int, numel: int, N: int,
                  batched: bool = False) -> int:
    """Pointwise SiLU through the identity-matmul epilogue on a FLAT 64-wide view of the
    buffer (M = numel / 64 rows against the staged 64 x 64 identity).  The inherited
    form multiplied by eye(conv_dim), streaming a 33-72 MB identity per layer per step
    (11% of the LM step, measured); a pointwise activation is tiling-independent."""
    assert numel % UE_VECTOR_SIZE == 0
    OUT = _alloc_tensor(ue, numel)
    if not batched:
        ue.start_capture()
    key = ("silu64", numel, X_DRAM, OUT)
    _cached_emit(ue, key, lambda: ue.matmat_mul_core(
        M=numel // UE_VECTOR_SIZE, K=UE_VECTOR_SIZE, N=UE_VECTOR_SIZE,
        A_DRAM_ADDR=X_DRAM, B_DRAM_ADDR=ue._identity_dram_addr,
        OUTPUT_DRAM_ADDR=OUT, is_B_quantized=False, silu_enable=True))
    if not batched:
        _exec_captured(ue)
    return OUT


def run_eltwise_op_dram(ue, A_DRAM: int, B_DRAM: int, numel: int,
                        op: str = "mul", batched: bool = False) -> int:
    OUT = _alloc_tensor(ue, numel)
    nbytes = numel * BF16
    if not batched:
        ue.start_capture()
    if op not in ("mul", "add"):
        raise ValueError(f"op must be 'mul' or 'add', got {op!r}")
    key = ("eltwise", op, numel, A_DRAM, B_DRAM, OUT)

    def _emit():
        ue.ue_memcpy_from_dram(A_DRAM, nbytes, MEMCPY_TYPE.URAM.value,
                               URAM_START_ADDR, URAM_SECTION.URAM_A.value)
        ue.ue_memcpy_from_dram(B_DRAM, nbytes, MEMCPY_TYPE.URAM.value,
                               URAM_START_ADDR, URAM_SECTION.URAM_B.value)
        if op == "mul":
            ue.eltwise_mul_core(0x00000, 0x80000, 0x00000, numel)
        else:
            ue.eltwise_add_core(0x00000, 0x80000, 0x00000, numel)
        ue.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value, URAM_SECTION.URAM_A.value,
                             URAM_START_ADDR, OUT, nbytes)

    _cached_emit(ue, key, _emit)
    if not batched:
        _exec_captured(ue)
    return OUT


def run_bf16_matmul(ue, M, K, N, A_DRAM, B_DRAM,
                    silu=False, sigmoid=False, gelu=False,
                    batched: bool = False) -> int:
    OUT = _alloc_tensor(ue, M * N)
    if not batched:
        ue.start_capture()
    key = ("bf16_mm", M, K, N, A_DRAM, B_DRAM, OUT, silu, sigmoid, gelu)
    _cached_emit(ue, key, lambda: ue.matmat_mul_core(
        M=M, K=K, N=N, A_DRAM_ADDR=A_DRAM, B_DRAM_ADDR=B_DRAM,
        OUTPUT_DRAM_ADDR=OUT, is_B_quantized=False,
        silu_enable=silu, sigmoid_enable=sigmoid, gelu_enable=gelu))
    if not batched:
        _exec_captured(ue)
    return OUT


def run_fp4_matmul(ue, M, K, N, A_DRAM, B_SCALE, B_DATA,
                   silu=False, sigmoid=False, gelu=False,
                   batched: bool = False) -> int:
    OUT = _alloc_tensor(ue, M * N)
    if not batched:
        ue.start_capture()
    # §3h (core_changes.md): at M=1 (decode GEMV) use the dedicated
    # quantized_matmat_core — it streams IF4 weights+scales through the
    # dot-product pipeline in N//256 chunks (~24-72 instrs for the big
    # matmuls), vs matmat_mul_core's per-N-tile (N_chunk=32) dequantize+matvec
    # GEMM unroll (~hundreds of instrs/matmul). Same IF4 numerics, far fewer
    # instructions AND faster on HW. This is the single biggest decoder-bin
    # contributor (notes: "MLP gate/up/down FP4 matmuls dominate").
    # Guard K>SCALE_BRAM_ELEMENTS: quantized_matmat_core's
    # N_chunk=(SCALE_BRAM_ELEMENTS//K)*UE_VECTOR_SIZE goes to 0 there and the
    # compile loops forever — fall back to the GEMM kernel. All qwen3.5_2b
    # matmuls have K<=6144<8192 so decode always takes the fast GEMV path;
    # the T>1 prefill/compare path (M>1) stays on the GEMM kernel.
    # Haru: down_proj has K=9216 > SCALE_BRAM_ELEMENTS; quantized_matmat_core's
    # 32-wide strip fallback covers it, so M=1 always takes the GEMV path.
    use_gemv = (M == 1)
    if use_gemv:
        key = ("fp4_gemv", M, K, N, A_DRAM, B_SCALE, B_DATA, OUT, silu, sigmoid, gelu)
        _cached_emit(ue, key, lambda: ue._decode_projection_core(
            M=M, K=K, N=N, A_DRAM_ADDR=A_DRAM, B_DRAM_ADDR=B_DATA,
            OUTPUT_DRAM_ADDR=OUT, SCALE_DRAM_ADDR=B_SCALE,
            data_type=TYPE.IF8 if LM_QUANT == "int8" else TYPE.IF4,
            silu_enable=silu, sigmoid_enable=sigmoid, gelu_enable=gelu))
    else:
        key = ("fp4_mm", M, K, N, A_DRAM, B_SCALE, B_DATA, OUT, silu, sigmoid, gelu)
        _cached_emit(ue, key, lambda: ue.matmat_mul_core(
            M=M, K=K, N=N, A_DRAM_ADDR=A_DRAM, B_DRAM_ADDR=B_DATA,
            OUTPUT_DRAM_ADDR=OUT, is_B_quantized=True,
            SCALE_DRAM_ADDR=B_SCALE, data_type=TYPE.IF4,
            silu_enable=silu, sigmoid_enable=sigmoid, gelu_enable=gelu))
    if not batched:
        _exec_captured(ue)
    return OUT


def run_causal_conv1d_4tap(ue, X_DRAM: int, W_host: torch.Tensor,
                           seq_len: int, conv_dim: int,
                           history: torch.Tensor = None,
                           batched: bool = False
                           ) -> Tuple[int, torch.Tensor]:
    """K-tap causal depthwise conv1d as K shifted eltwise_muls + K-1 adds.

    Args:
        history: optional [K-1, conv_dim] fp32 tensor of the most-recent K-1
            tokens that preceded this slice (i.e. x[-(K-1)], ..., x[-1]).
            Used so decode steps can continue the convolution across calls.
            If None, zeros are used (correct for prefill starting at pos 0).
        batched: if True, caller owns start_capture / _exec_captured and this
            helper emits instructions only.  NOTE: when batched=True, caller
            must have already executed any upstream primitives that produce
            X_DRAM — this helper does a C2H DMA read of X_DRAM to host to
            build the shifted tiles, which requires the data to already be
            materialized on the FPGA.

    Returns:
        (OUT_DRAM addr, new_history [K-1, conv_dim] fp32) — new_history holds
        the last K-1 rows of the concatenated input, ready for the next call.
    """
    T, C = seq_len, conv_dim
    K = W_host.shape[-1]
    elems = T * C
    nbytes = elems * BF16

    x_bf = torch.zeros(elems, dtype=torch.bfloat16)
    ue.dma_read(DMA_DEVICE_C2H, X_DRAM, x_bf, nbytes)
    x_host = x_bf.reshape(T, C).float()

    if history is None:
        history = torch.zeros(K - 1, C, dtype=torch.float32)
    assert history.shape == (K - 1, C)
    x_ext = torch.cat([history, x_host], 0)   # [K-1+T, C]
    w = W_host.view(C, K).float()

    TAP = [_alloc_tensor(ue, elems) for _ in range(K)]
    SHIFT_DRAM, WTILE_DRAM = [], []
    for s in range(K):
        k_idx = (K - 1) - s
        # shifted[t] = x_ext[t + (K-1) - s] for t = 0..T-1.
        start_idx = (K - 1) - s
        x_shifted = x_ext[start_idx:start_idx + T].contiguous()
        saddr = _alloc_tensor(ue, elems)
        ue.dma_write(DMA_DEVICE_H2C, saddr, _bf(x_shifted), nbytes)
        SHIFT_DRAM.append(saddr)
        wt = w[:, k_idx].unsqueeze(0).expand(T, C).contiguous()
        waddr = _alloc_tensor(ue, elems)
        ue.dma_write(DMA_DEVICE_H2C, waddr, _bf(wt), nbytes)
        WTILE_DRAM.append(waddr)

    rows_per_chunk = max(1, URAM_NEAR_FULL_ELEMENTS // C)
    if rows_per_chunk > T:
        rows_per_chunk = T

    if not batched:
        ue.start_capture()
    # Phase 1: K eltwise_muls, tap s → TAP[s].
    for s in range(K):
        for t_start in range(0, T, rows_per_chunk):
            rows = min(rows_per_chunk, T - t_start)
            chunk_elems = rows * C
            chunk_bytes = chunk_elems * BF16
            off_bytes = t_start * C * BF16
            ue.ue_memcpy_from_dram(SHIFT_DRAM[s] + off_bytes, chunk_bytes,
                                   MEMCPY_TYPE.URAM.value,
                                   URAM_START_ADDR, URAM_SECTION.URAM_A.value)
            ue.ue_memcpy_from_dram(WTILE_DRAM[s] + off_bytes, chunk_bytes,
                                   MEMCPY_TYPE.URAM.value,
                                   URAM_START_ADDR, URAM_SECTION.URAM_B.value)
            ue.eltwise_mul_core(0x00000, 0x80000, 0x00000, chunk_elems)
            ue.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value,
                                 URAM_SECTION.URAM_A.value,
                                 URAM_START_ADDR,
                                 TAP[s] + off_bytes, chunk_bytes)
    # Phase 2: accumulate into TAP[0].  Merged into the same capture.
    for s in range(1, K):
        for t_start in range(0, T, rows_per_chunk):
            rows = min(rows_per_chunk, T - t_start)
            chunk_elems = rows * C
            chunk_bytes = chunk_elems * BF16
            off_bytes = t_start * C * BF16
            ue.ue_memcpy_from_dram(TAP[0] + off_bytes, chunk_bytes,
                                   MEMCPY_TYPE.URAM.value,
                                   URAM_START_ADDR, URAM_SECTION.URAM_A.value)
            ue.ue_memcpy_from_dram(TAP[s] + off_bytes, chunk_bytes,
                                   MEMCPY_TYPE.URAM.value,
                                   URAM_START_ADDR, URAM_SECTION.URAM_B.value)
            ue.eltwise_add_core(0x00000, 0x80000, 0x00000, chunk_elems)
            ue.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value,
                                 URAM_SECTION.URAM_A.value,
                                 URAM_START_ADDR,
                                 TAP[0] + off_bytes, chunk_bytes)
    if not batched:
        _exec_captured(ue)
    new_history = x_ext[-(K - 1):].clone() if K > 1 else None
    return TAP[0], new_history


def _emit_conv1d_decode_T1(ue, layer_idx: int, QKV_PROJ_DRAM: int) -> int:
    """Emit the T=1 causal conv1d step directly into the active capture.

    No host round-trip: weights + state + scratch taps live at fixed DRAM
    addresses set up by prepare_inference.  At position t (with t-1, t-2, t-3
    already stored in the K-1 state slots):

        out = sum_{s=0..K-1} w[:, K-1-s] * x_ext[K-1-s]

    where `x_ext[K-1]` is the current token (QKV_PROJ_DRAM) and `x_ext[i<K-1]`
    is state slot `i`.  After computing out, we roll the state ring
    (state[0]←state[1], ..., state[K-2]←x_current) so the next step inherits
    the correct history.

    Returns the DRAM address holding the conv output [conv_dim] bf16.
    """
    C = ue.lin_conv_dim
    K = ue._conv_K
    nbytes = C * BF16
    state_addr   = ue._conv_state_dram[layer_idx]
    weights_addr = ue._conv_weight_tiles_dram[layer_idx]
    tap_addr     = ue._conv_tap_dram[layer_idx]

    def _input_addr(s):
        # s=0 → current token; s>=1 → state slot (K-1-s)
        return QKV_PROJ_DRAM if s == 0 else state_addr + (K - 1 - s) * nbytes

    def _emit():
        # One load each of the K-1 state rows, the current row and the K weight tiles;
        # products and sums stay in SRAM; one store each for the output and the rolled
        # state.  (The inherited form went through DRAM after every multiply and add:
        # 27 DMAs of 16 KB per layer.)
        assert (K + 1) * C <= 131072
        A_ST, A_CUR, A_ACC = 0x00000, (K - 1) * nbytes, K * nbytes     # URAM_A
        B_W, B_P = 0x80000, 0x80000 + K * nbytes                       # URAM_B
        ue.accelerator_memory_to_sram(state_addr, A_ST, (K - 1) * C)
        ue.accelerator_memory_to_sram(QKV_PROJ_DRAM, A_CUR, C)
        ue.accelerator_memory_to_sram(weights_addr, B_W, K * C)
        src = lambda s: A_CUR if s == 0 else A_ST + (K - 1 - s) * nbytes
        ue.eltwise_mul_core(src(0), B_W, A_ACC, C)
        for s in range(1, K):
            ue.eltwise_mul_core(src(s), B_W + s * nbytes, B_P, C)
            ue.eltwise_add_core(A_ACC, B_P, A_ACC, C)
        ue.sram_to_accelerator_memory(A_ACC, tap_addr, C)
        # state <- [state[1..K-2], current]: rows 1..K-1 of the [state, current] block
        ue.sram_to_accelerator_memory(A_ST + nbytes, state_addr, (K - 1) * C)

    key = ("conv1d_T1", layer_idx, QKV_PROJ_DRAM)
    _cached_emit(ue, key, _emit)
    return tap_addr  # tap_buf_0 — accumulated conv output


_CONV_SHARD = os.environ.get("HARU_CONV", "shard") != "primary"


def _emit_conv_silu_T1_sharded(ue, layer_idx: int, QKV_PROJ_DRAM: int) -> int:
    """The T=1 causal conv + SiLU of _emit_conv1d_decode_T1 / run_silu_dram, split by
    channels across the engines: both are per-channel, so each engine takes a slice of
    the conv_dim lanes (its slice of the state rows, the weight tiles and the output).
    Returns the SiLU output address."""
    C, K = ue.lin_conv_dim, ue._conv_K
    nbytes = C * BF16
    state_addr = ue._conv_state_dram[layer_idx]
    weights_addr = ue._conv_weight_tiles_dram[layer_idx]
    tap_addr = ue._conv_tap_dram[layer_idx]
    POST = _alloc_tensor(ue, C)

    def body(ctx):
        e = ctx.unsafe_ue
        n, off = ctx.rows * UE_VECTOR_SIZE, ctx.row_offset * UE_VECTOR_SIZE * BF16
        nb = n * BF16
        A_ST, A_CUR, A_ACC = 0x00000, (K - 1) * nb, K * nb                  # URAM_A
        B_W, B_P = 0x80000, 0x80000 + K * nb                                # URAM_B
        for r in range(K - 1):
            e.accelerator_memory_to_sram(state_addr + r * nbytes + off, A_ST + r * nb, n)
        e.accelerator_memory_to_sram(QKV_PROJ_DRAM + off, A_CUR, n)
        for s in range(K):
            e.accelerator_memory_to_sram(weights_addr + s * nbytes + off, B_W + s * nb, n)
        src = lambda s: A_CUR if s == 0 else A_ST + (K - 1 - s) * nb
        e.eltwise_mul_core(src(0), B_W, A_ACC, n)
        for s in range(1, K):
            e.eltwise_mul_core(src(s), B_W + s * nb, B_P, n)
            e.eltwise_add_core(A_ACC, B_P, A_ACC, n)
        e.sram_to_accelerator_memory(A_ACC, tap_addr + off, n)
        for r in range(K - 1):                       # state <- [state[1..K-2], current]
            e.sram_to_accelerator_memory(A_ST + (r + 1) * nb, state_addr + r * nbytes + off, n)
        e.matmat_mul_core(M=ctx.rows, K=UE_VECTOR_SIZE, N=UE_VECTOR_SIZE,
                          A_DRAM_ADDR=tap_addr + off, B_DRAM_ADDR=ue._identity_dram_addr,
                          OUTPUT_DRAM_ADDR=POST + off, is_B_quantized=False, silu_enable=True)

    ue._decode_sharder.scheduler.sharded_region(C // UE_VECTOR_SIZE, body)
    return POST


def _apply_partial_rotary(x: torch.Tensor, rope_theta: float,
                          rot_dim: int, pos_start: int = 0) -> torch.Tensor:
    """Apply RoPE to the first rot_dim dims of each head at absolute positions
    [pos_start, pos_start+T).  Remaining head dims pass through unchanged."""
    T, Hh, D = x.shape
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rot_dim, 2,
                                                   dtype=torch.float32) / rot_dim))
    pos = torch.arange(pos_start, pos_start + T, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().unsqueeze(1)
    sin = freqs.sin().unsqueeze(1)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin,
                         x1 * sin + x2 * cos], dim=-1)
    return torch.cat([rotated, x_pass], dim=-1)


# ============================================================================
# Per-layer cascaded execution (ports from compare_qwen3.5_2b.py)
# ============================================================================

def _run_linear_attn_layer(ue, X_DRAM: int, layer_idx: int, T: int,
                           zero_s: bool) -> int:
    """One Gated DeltaNet (linear-attention) layer; returns OUT_DRAM.

    Uses `ue._layer_weights[layer_idx]` (pre-uploaded), `ue._s_dram[layer_idx]`
    (persistent S state — updated in place by the recurrence core), and
    `ue._conv_state[layer_idx]` (last K-1 rows of the in_proj_qkv output,
    needed to continue the causal conv1d across calls).

    `zero_s=True` should be passed on the first (prefill) call so the S state
    is re-zeroed; decode steps pass `zero_s=False` to preserve it.
    """
    w = ue._layer_weights[layer_idx]

    H        = ue.hidden_size
    conv_dim = ue.lin_conv_dim
    value_dim= ue.lin_value_dim
    key_dim  = ue.lin_key_dim
    num_vh   = ue.lin_num_v_heads
    num_kh   = ue.lin_num_k_heads
    Dk       = ue.lin_head_k_dim
    Dv       = ue.lin_head_v_dim
    mlp_dim  = ue.mlp_dim

    if T == 1:
        # === DECODE FAST PATH (T=1): single capture covers prenorm + qkv +
        # conv + silu + Q/K/V norms + projections + α + β + k + recurrence +
        # normed + gated + out_proj + residual + MLP + residual.
        # Zero host barriers for the entire layer.
        ue.start_capture()
        PRENORM_DRAM  = run_rms_norm_dram(ue, M=T, N=H, X_DRAM=X_DRAM,
                                          GAMMA_DRAM=w["GAMMA_INPUT"],
                                          batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_lin_pre_norm")
        QKV_PROJ_DRAM = run_fp4_matmul(ue, M=T, K=H, N=conv_dim,
                                       A_DRAM=PRENORM_DRAM,
                                       B_SCALE=w["Q_QKV"][0], B_DATA=w["Q_QKV"][1],
                                       batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_lin_qkv_proj")
        if ue._decode_sharder is not None and ue._compile_mode and _CONV_SHARD:
            POST_SILU_DRAM = _emit_conv_silu_T1_sharded(ue, layer_idx, QKV_PROJ_DRAM)
        else:
            CONV_OUT_DRAM = _emit_conv1d_decode_T1(ue, layer_idx, QKV_PROJ_DRAM)
            POST_SILU_DRAM = run_silu_dram(ue, CONV_OUT_DRAM,
                                           numel=T * conv_dim, N=conv_dim,
                                           batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_lin_conv_silu")
        # Continue without closing capture — fold everything into one exec.
    else:
        # === PREFILL PATH (T>1): keep the vectorized host-tile conv path
        # since it processes T rows per eltwise op in parallel. ===
        ue.start_capture()
        PRENORM_DRAM  = run_rms_norm_dram(ue, M=T, N=H, X_DRAM=X_DRAM,
                                          GAMMA_DRAM=w["GAMMA_INPUT"],
                                          batched=True)
        QKV_PROJ_DRAM = run_fp4_matmul(ue, M=T, K=H, N=conv_dim,
                                       A_DRAM=PRENORM_DRAM,
                                       B_SCALE=w["Q_QKV"][0], B_DATA=w["Q_QKV"][1],
                                       batched=True)
        _exec_captured(ue)

        ue.start_capture()
        CONV_OUT_DRAM, new_hist = run_causal_conv1d_4tap(
            ue, X_DRAM=QKV_PROJ_DRAM, W_host=w["W_conv1d"],
            seq_len=T, conv_dim=conv_dim,
            history=ue._conv_state[layer_idx], batched=True)
        ue._conv_state[layer_idx] = new_hist
        # Sync the new history to the FPGA state ring so the next (decode)
        # step's FPGA-resident conv picks up the right K-1 trailing tokens.
        K_conv = ue._conv_K
        state_bytes = (K_conv - 1) * conv_dim * BF16
        ue.dma_write(DMA_DEVICE_H2C, ue._conv_state_dram[layer_idx],
                     _bf(new_hist.contiguous()), state_bytes)
        POST_SILU_DRAM = run_silu_dram(ue, CONV_OUT_DRAM,
                                       numel=T * conv_dim, N=conv_dim,
                                       batched=True)

    # Q, K, V split.
    # T=1 fast path: POST_SILU_DRAM is a single [conv_dim] row, so Q/K/V are
    #   just fixed byte offsets into the same buffer — no reshape needed.
    # T>1 prefill: [T, conv_dim] row-major means Q for all T tokens is NOT a
    #   contiguous block (it's column slices across rows), so we must read to
    #   host, rearrange, and upload contiguous Q/K/V buffers.
    # Each key head serves `rep` value heads: q and k rows are duplicated up to
    # num_vh rows before the recurrence (HF: repeat_interleave over heads).
    rep = num_vh // num_kh
    assert num_vh == rep * num_kh
    if T == 1:
        Q_SPLIT_DRAM = POST_SILU_DRAM + 0
        K_SPLIT_DRAM = POST_SILU_DRAM + key_dim * BF16
        V_SPLIT_DRAM = POST_SILU_DRAM + 2 * key_dim * BF16
    else:
        _exec_captured(ue)
        post_silu_hw = _read_bf(ue, POST_SILU_DRAM, (T, conv_dim))
        q_flat = post_silu_hw[:, :key_dim].contiguous().reshape(
            T, num_kh, Dk).repeat_interleave(rep, dim=1).reshape(
            T * num_vh, Dk).contiguous()
        k_flat = post_silu_hw[:, key_dim:2 * key_dim].contiguous().reshape(
            T, num_kh, Dk).repeat_interleave(rep, dim=1).reshape(
            T * num_vh, Dk).contiguous()
        v_flat = post_silu_hw[:, 2 * key_dim:].contiguous().reshape(
            T * num_vh, Dv).contiguous()
        Q_SPLIT_DRAM = _alloc_tensor(ue, T * num_vh * Dk)
        K_SPLIT_DRAM = _alloc_tensor(ue, T * num_vh * Dk)
        V_SPLIT_DRAM = _alloc_tensor(ue, T * num_vh * Dv)
        ue.dma_write(DMA_DEVICE_H2C, Q_SPLIT_DRAM, _bf(q_flat),
                     T * num_vh * Dk * BF16)
        ue.dma_write(DMA_DEVICE_H2C, K_SPLIT_DRAM, _bf(k_flat),
                     T * num_vh * Dk * BF16)
        ue.dma_write(DMA_DEVICE_H2C, V_SPLIT_DRAM, _bf(v_flat),
                     T * num_vh * Dv * BF16)
        ue.start_capture()

    # T=1: Q/K_SPLIT hold num_kh rows (pointer offsets into the conv output).
    # T>1: the host split above already duplicated them to num_vh rows.
    qk_rows = num_kh if T == 1 else num_vh
    Q_L2_DRAM = run_rms_norm_dram(ue, M=T * qk_rows, N=Dk,
                                  X_DRAM=Q_SPLIT_DRAM,
                                  GAMMA_DRAM=ue._gamma_q_l2, batched=True)
    K_L2_DRAM = run_rms_norm_dram(ue, M=T * qk_rows, N=Dk,
                                  X_DRAM=K_SPLIT_DRAM,
                                  GAMMA_DRAM=ue._gamma_k_l2, batched=True)
    ue._rec_qk_rep = rep if (T == 1 and _REC_BROADCAST_OUTER) else 1
    if T == 1 and rep > 1 and not _REC_BROADCAST_OUTER:
        # [num_kh, Dk] -> [num_vh, Dk]: one identity-stack matmul per stream
        # (see _qk_dup_dram); head h's row lands on value heads h*rep .. h*rep+rep-1.
        Q_L2_DRAM = run_bf16_matmul(ue, M=num_kh, K=Dk, N=rep * Dk,
                                    A_DRAM=Q_L2_DRAM, B_DRAM=ue._qk_dup_dram,
                                    batched=True)
        K_L2_DRAM = run_bf16_matmul(ue, M=num_kh, K=Dk, N=rep * Dk,
                                    A_DRAM=K_L2_DRAM, B_DRAM=ue._qk_dup_dram,
                                    batched=True)
    # For T=1: BETA_PAD uses sigmoid=False (raw projection) so FPGA can compute
    # 1/β = 1 + exp(-raw_beta) without a host round-trip.
    # For T>1: use sigmoid=True (host reads sigmoid output directly).
    _ab_stacked = (T == 1 and _REC_BROADCAST_OUTER and 2 * num_vh <= UE_VECTOR_SIZE
                   and os.environ.get("HARU_AB", "split") == "stacked")   # stacked: wrong on rare frames (HW, 12 dB)
    if _ab_stacked:
        # One projection for both gates: lanes 0..31 = a_raw, lanes 32..63 = b_raw.
        # The alpha pipeline runs on the whole vector (its upper lanes are unused and
        # stay finite); beta = sigmoid of the same vector, read at lane 32 + h.
        A_PAD_DRAM = run_bf16_matmul(ue, M=T, K=H, N=UE_VECTOR_SIZE,
                                     A_DRAM=PRENORM_DRAM, B_DRAM=w["W_AB_PAD"],
                                     batched=True)
        BETA_PAD_DRAM = run_bf16_matmul(ue, M=1, K=UE_VECTOR_SIZE, N=UE_VECTOR_SIZE,
                                        A_DRAM=A_PAD_DRAM, B_DRAM=ue._identity_dram_addr,
                                        sigmoid=True, batched=True)
    else:
        BETA_PAD_DRAM = run_bf16_matmul(ue, M=T, K=H, N=UE_VECTOR_SIZE,
                                        A_DRAM=PRENORM_DRAM, B_DRAM=w["W_B_PAD"],
                                        sigmoid=(T != 1 or _REC_BROADCAST_OUTER), batched=True)
        A_PAD_DRAM = run_bf16_matmul(ue, M=T, K=H, N=UE_VECTOR_SIZE,
                                     A_DRAM=PRENORM_DRAM, B_DRAM=w["W_A_PAD"],
                                     batched=True)
    SILU_Z_DRAM = run_fp4_matmul(ue, M=T, K=H, N=value_dim,
                                 A_DRAM=PRENORM_DRAM,
                                 B_SCALE=w["Q_Z"][0], B_DATA=w["Q_Z"][1],
                                 silu=True, batched=True)
    ue._profile_checkpoint(f"L{layer_idx}_lin_qk_norm_gates")
    # Persistent S buffer.  Re-zero only on explicit request (first prefill).
    S_DRAM = ue._s_dram[layer_idx]
    if zero_s:
        ue.dma_write(DMA_DEVICE_H2C, S_DRAM,
                     _bf(torch.zeros(num_vh * Dk * Dv)),
                     num_vh * Dk * Dv * BF16)
    CORE_OUT_DRAM = _alloc_tensor(ue, T * num_vh * Dv)
    SCRATCH = _alloc_tensor(ue, num_vh * (2 * Dk * Dv + Dv))

    if T == 1:
        # α, β, k all computed on FPGA — zero host barriers inside the layer.
        # Both the per-step run_decoder path (compile_mode=False) and the
        # single-trigger compile_decoder path (compile_mode=True) share this
        # branch, so switching between them is a one-line capture flag.  The
        # scatter matmul uses a spreader matrix to avoid the unaligned-DMA
        # alignment pitfall (see `_emit_alpha_fpga_to_slots` docstring).
        alpha_dram = ue._alpha_dram_by_s[S_DRAM]
        beta_dram  = ue._beta_dram_by_s[S_DRAM]
        k_pad_dram = ue._k_pad_dram_by_s[S_DRAM]

        _emit_alpha_fpga_to_slots(
            ue,
            A_RAW_DRAM=A_PAD_DRAM,
            DT_BIAS_DRAM=w["DT_BIAS_FPGA"],
            C_DRAM=w["C_FPGA"],
            alpha_dram=alpha_dram,
            x_scratch=ue._alpha_x_dram_by_s[S_DRAM],
            rx_scratch=ue._alpha_rx_dram_by_s[S_DRAM],
            y_scratch=ue._alpha_y_dram_by_s[S_DRAM],
            num_heads=num_vh)
        if _REC_BROADCAST_OUTER:
            # beta = sigmoid(b) straight from the projection's epilogue; the recurrence
            # picks beta[h] / alpha[h] out of the 64-lane vectors by lane, so the
            # 1/beta pipeline, both slot spreaders and the per-head slot loads are gone.
            ue._rec_ab_vec[S_DRAM] = (ue._alpha_y_dram_by_s[S_DRAM], BETA_PAD_DRAM,
                                      UE_VECTOR_SIZE // 2 if _ab_stacked else 0)
        else:
            _emit_inv_beta_fpga_to_slots(
                ue,
                BETA_RAW_DRAM=BETA_PAD_DRAM,
                beta_dram=beta_dram,
                y_scratch=ue._beta_y_dram_by_s[S_DRAM],
                ones_dram=ue._ones_dram,
                num_heads=num_vh)
        ue._profile_checkpoint(f"L{layer_idx}_lin_alpha_beta")
        if not _REC_BROADCAST_OUTER:
            _emit_k_pad_fpga(
                ue,
                K_L2_DRAM=K_L2_DRAM,
                k_pad_dram=k_pad_dram,
                num_heads=num_vh,
                Dk=Dk,
                N=UE_VECTOR_SIZE)
        ue._profile_checkpoint(f"L{layer_idx}_lin_k_pad")
        ue._prof_layer = layer_idx
        alpha_dummy = torch.ones(T, num_vh, dtype=torch.bfloat16)
        beta_dummy  = torch.ones(T, num_vh, dtype=torch.bfloat16)
        k_dummy     = torch.zeros(T, num_vh, Dk, dtype=torch.bfloat16)
        ue.recurrent_gated_delta_rule_core(
            T=T, num_heads=num_vh, Dk=Dk, Dv=Dv,
            Q_DRAM_ADDR=Q_L2_DRAM, K_DRAM_ADDR=K_L2_DRAM,
            V_DRAM_ADDR=V_SPLIT_DRAM,
            S_DRAM_ADDR=S_DRAM, OUT_DRAM_ADDR=CORE_OUT_DRAM,
            SCRATCH_DRAM_ADDR=SCRATCH,
            alpha_host=alpha_dummy,
            beta_host=beta_dummy,
            k_host=k_dummy,
            alpha_on_fpga=True,
            beta_on_fpga=True,
            k_on_fpga=True)
        ue._profile_checkpoint(f"L{layer_idx}_lin_delta_rule")
    else:
        # === PREFILL: host barrier for α/β/k (T>1 path unchanged). ===
        _exec_captured(ue)
        k_l2_hw  = _read_bf(ue, K_L2_DRAM, (T * num_vh, Dk))
        beta_hw  = _read_bf(ue, BETA_PAD_DRAM, (T, UE_VECTOR_SIZE))[:, :num_vh]
        a_raw_hw = _read_bf(ue, A_PAD_DRAM, (T, UE_VECTOR_SIZE))[:, :num_vh]
        alpha_hw = (-w["A_log"].exp() * F.softplus(a_raw_hw + w["dt_bias"])).exp()

        ue.start_capture()
        ue.recurrent_gated_delta_rule_core(
            T=T, num_heads=num_vh, Dk=Dk, Dv=Dv,
            Q_DRAM_ADDR=Q_L2_DRAM, K_DRAM_ADDR=K_L2_DRAM,
            V_DRAM_ADDR=V_SPLIT_DRAM,
            S_DRAM_ADDR=S_DRAM, OUT_DRAM_ADDR=CORE_OUT_DRAM,
            SCRATCH_DRAM_ADDR=SCRATCH,
            alpha_host=alpha_hw.to(torch.bfloat16),
            beta_host=beta_hw.to(torch.bfloat16),
            k_host=k_l2_hw.reshape(T, num_vh, Dk).to(torch.bfloat16))
    NORMED_DRAM = run_rms_norm_dram(ue, M=T * num_vh, N=Dv,
                                    X_DRAM=CORE_OUT_DRAM,
                                    GAMMA_DRAM=w["GAMMA_GATED"], batched=True)
    GATED_DRAM = run_eltwise_op_dram(ue, NORMED_DRAM, SILU_Z_DRAM,
                                     numel=T * value_dim, op="mul",
                                     batched=True)
    OUT_PROJ_DRAM = run_fp4_matmul(ue, M=T, K=value_dim, N=H,
                                   A_DRAM=GATED_DRAM,
                                   B_SCALE=w["Q_OUT"][0], B_DATA=w["Q_OUT"][1],
                                   batched=True)
    RESIDUAL_DRAM = run_eltwise_op_dram(ue, X_DRAM, OUT_PROJ_DRAM,
                                        numel=T * H, op="add", batched=True)
    ue._profile_checkpoint(f"L{layer_idx}_lin_gated_out_proj")
    POST_LN_DRAM = run_rms_norm_dram(ue, M=T, N=H,
                                     X_DRAM=RESIDUAL_DRAM,
                                     GAMMA_DRAM=w["GAMMA_POST"], batched=True)
    ue._profile_checkpoint(f"L{layer_idx}_lin_pre_ffn_norm")
    GATE_DRAM = run_fp4_matmul(ue, M=T, K=H, N=mlp_dim,
                               A_DRAM=POST_LN_DRAM,
                               B_SCALE=w["Q_GATE"][0], B_DATA=w["Q_GATE"][1],
                               silu=True, batched=True)
    UP_DRAM = run_fp4_matmul(ue, M=T, K=H, N=mlp_dim,
                             A_DRAM=POST_LN_DRAM,
                             B_SCALE=w["Q_UP"][0], B_DATA=w["Q_UP"][1],
                             batched=True)
    MULT_DRAM = run_eltwise_op_dram(ue, GATE_DRAM, UP_DRAM,
                                    numel=T * mlp_dim, op="mul", batched=True)
    ue._profile_checkpoint(f"L{layer_idx}_lin_mlp_gateup_mul")
    DOWN_DRAM = run_fp4_down(ue, T, mlp_dim, H, MULT_DRAM, w["Q_DOWN"])
    FINAL_DRAM = run_eltwise_op_dram(ue, RESIDUAL_DRAM, DOWN_DRAM,
                                     numel=T * H, op="add", batched=True)
    ue._profile_checkpoint(f"L{layer_idx}_lin_mlp_down_residual")
    _exec_captured(ue, timeout=180.0)
    return FINAL_DRAM


def _run_full_attn_layer(ue, X_DRAM: int, layer_idx: int, T: int,
                         pos_start: int) -> int:
    """One gated full-attention layer using a persistent KV cache.

    Cache layout per layer: [num_q_heads, max_context_aligned, full_head_dim]
    bf16, already GQA-expanded + RoPE-applied.  On each call the new T tokens
    are normalized, RoPE'd at absolute positions [pos_start, pos_start+T), GQA-
    expanded, and written into the cache at rows [pos_start:pos_start+T].
    Flash attention then runs over the entire max_context_aligned region with
    a causal bias that masks out cols beyond `pos_start+T`.
    """
    w = ue._layer_weights[layer_idx]
    H            = ue.hidden_size
    mlp_dim      = ue.mlp_dim
    full_head_dim= ue.full_head_dim
    num_q_heads  = ue.full_num_heads
    num_kv_heads = ue.full_num_kv_heads
    rotary_dim   = ue.full_rotary_dim
    rope_theta   = ue.rope_theta
    T_aligned    = ue.max_context_aligned

    q_size_flat = num_q_heads * full_head_dim
    q_proj_out  = num_q_heads * full_head_dim * 2
    kv_size     = num_kv_heads * full_head_dim
    group_sz    = num_q_heads // num_kv_heads
    end_pos     = pos_start + T
    head_stride_bytes = T_aligned * full_head_dim * BF16
    row_bytes   = full_head_dim * BF16
    assert end_pos <= ue.max_context, (
        f"pos_start+T={end_pos} exceeds max_context={ue.max_context}")

    K_cache = ue._k_cache[layer_idx]
    V_cache = ue._v_cache[layer_idx]

    if T == 1:
        # ================================================================
        # === DECODE FAST PATH (T=1): ONE capture, ONE exec, zero host barriers.
        # ================================================================
        # SRAM scratch (must not conflict with flash attention internals).
        # 0x40000-0x40400: used by _emit_rope_split_64 (reused sequentially).
        SA_QTMP  = 0x40000  # Q de-interleave scratch           (URAM_A, reused)
        SA_KV_K  = 0x40600  # K for GQA expand                 (URAM_A)
        SA_KV_V  = 0x40800  # V for GQA expand                 (URAM_A)
        SA_ATTN  = 0x40A00  # flash output row extract          (URAM_A)
        SB_GATE  = 0x8C000  # gate scratch                      (URAM_B)

        rot_dim = rotary_dim  # 64

        Q_FLASH_DRAM = ue._fa_q_flash_dram[layer_idx]

        SCRATCH_DRAM   = _alloc_tensor(ue,
                                       T_aligned * T_aligned * 4
                                       + T_aligned * full_head_dim * 4)
        ATTN_CONCAT_DRAM = _alloc_tensor(ue, T * q_size_flat)

        # Decode bias: `group_sz` identical rows, keys <= current position open.
        ue._write_decode_bias(pos_start)

        # Single capture starts here — covers everything through MLP.
        ue.start_capture()

        PRENORM_DRAM = run_rms_norm_dram(ue, M=T, N=H,
                                         X_DRAM=X_DRAM,
                                         GAMMA_DRAM=w["GAMMA_INPUT"],
                                         batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_full_pre_norm")
        Q_PROJ = run_fp4_matmul(ue, M=T, K=H, N=q_proj_out,
                                A_DRAM=PRENORM_DRAM,
                                B_SCALE=w["Q_Q"][0], B_DATA=w["Q_Q"][1],
                                batched=True)
        # Fused K+V matmul: output [T, 2*kv_size], first kv_size bytes = K,
        # next kv_size bytes = V (per row).  Splitting is a pointer offset.
        KV_PROJ = run_fp4_matmul(ue, M=T, K=H, N=2 * kv_size,
                                 A_DRAM=PRENORM_DRAM,
                                 B_SCALE=w["Q_KV"][0], B_DATA=w["Q_KV"][1],
                                 batched=True)
        K_PROJ = KV_PROJ
        ue._profile_checkpoint(f"L{layer_idx}_full_qkv_proj")
        V_PROJ = KV_PROJ + kv_size * BF16
        # Q_PROJ layout: head h occupies [h*head_dim*2 : h*head_dim*2+head_dim]
        # as query, [+head_dim : +2*head_dim] as gate.
        Q_QUERY_DRAM = _alloc_tensor(ue, num_q_heads * full_head_dim)
        for h in range(num_q_heads):
            ue.accelerator_memory_to_sram(
                Q_PROJ + h * full_head_dim * 2 * BF16, SA_QTMP, full_head_dim)
            ue.sram_to_accelerator_memory(
                SA_QTMP, Q_QUERY_DRAM + h * full_head_dim * BF16, full_head_dim)
        Q_NORM_DRAM = run_rms_norm_dram(ue, M=T * num_q_heads, N=full_head_dim,
                                        X_DRAM=Q_QUERY_DRAM,
                                        GAMMA_DRAM=w["GAMMA_Q_N"], batched=True)
        K_NORM_DRAM = run_rms_norm_dram(ue, M=T * num_kv_heads, N=full_head_dim,
                                        X_DRAM=K_PROJ,
                                        GAMMA_DRAM=w["GAMMA_K_N"], batched=True)
        Q_ROPE_DRAM = _alloc_tensor(ue, num_q_heads * full_head_dim)
        pass_len = full_head_dim - rot_dim
        COS_PAD_POS     = ue._fa_cos_pad_dram     + pos_start * rot_dim * BF16
        NEG_SIN_PAD_POS = ue._fa_neg_sin_pad_dram + pos_start * rot_dim * BF16
        SIN_HI_PAD_POS  = ue._fa_sin_hi_pad_dram  + pos_start * rot_dim * BF16
        # In compile mode the add_imm uses these as immediates: pass the base
        # (position 0) so that at runtime TMP = ISA_POS_ROPE_REG + base, which
        # resolves to the correct per-step position.  Non-compile mode uses the
        # position-indexed address directly for the DMA load.
        if ue._compile_mode:
            _cos_arg, _neg_sin_arg, _sin_hi_arg = (
                ue._fa_cos_pad_dram, ue._fa_neg_sin_pad_dram, ue._fa_sin_hi_pad_dram)
        else:
            _cos_arg, _neg_sin_arg, _sin_hi_arg = (
                COS_PAD_POS, NEG_SIN_PAD_POS, SIN_HI_PAD_POS)
        for h in range(num_q_heads):
            src_h = Q_NORM_DRAM + h * full_head_dim * BF16
            out_h = Q_ROPE_DRAM + h * full_head_dim * BF16
            _emit_rope_split_64(ue, src_h, out_h,
                                _cos_arg, _neg_sin_arg, _sin_hi_arg,
                                rot_dim, pass_len, load_cos_sin=(h == 0))

        K_ROPE_DRAM = _alloc_tensor(ue, num_kv_heads * full_head_dim)
        for kh in range(num_kv_heads):
            src_k = K_NORM_DRAM + kh * full_head_dim * BF16
            out_k = K_ROPE_DRAM + kh * full_head_dim * BF16
            _emit_rope_split_64(ue, src_k, out_k,
                                _cos_arg, _neg_sin_arg, _sin_hi_arg,
                                rot_dim, pass_len, load_cos_sin=(kh == 0))
        ue._profile_checkpoint(f"L{layer_idx}_full_qk_norm_rope")
        for kh in range(num_kv_heads):
            src_k = K_ROPE_DRAM + kh * full_head_dim * BF16
            src_v = V_PROJ + kh * full_head_dim * BF16
            ue.accelerator_memory_to_sram(src_k, SA_KV_K, full_head_dim)
            ue.accelerator_memory_to_sram(src_v, SA_KV_V, full_head_dim)
            for rep in range(group_sz):
                qh = kh * group_sz + rep
                dst_k_base = K_cache + qh * head_stride_bytes
                dst_v_base = V_cache + qh * head_stride_bytes
                if ue._compile_mode:
                    ue.generate_instruction_add_imm(ue._ISA_POS_K_REG, ue_35bit_addr_shifter(dst_k_base), ue._ISA_TMP_REG)
                    ue.sram_to_accelerator_memory(SA_KV_K, dst_k_base, full_head_dim, general_reg_src=ue._ISA_TMP_REG)
                    ue.generate_instruction_add_imm(ue._ISA_POS_K_REG, ue_35bit_addr_shifter(dst_v_base), ue._ISA_TMP_REG)
                    ue.sram_to_accelerator_memory(SA_KV_V, dst_v_base, full_head_dim, general_reg_src=ue._ISA_TMP_REG)
                else:
                    ue.sram_to_accelerator_memory(SA_KV_K, dst_k_base + pos_start * row_bytes, full_head_dim)
                    ue.sram_to_accelerator_memory(SA_KV_V, dst_v_base + pos_start * row_bytes, full_head_dim)

        ue._profile_checkpoint(f"L{layer_idx}_full_kv_cache_write")
        # Decode attention over the CURRENT position only (the qwen3_4b / moonshine
        # pattern).  The inherited path ran flash attention for all T_aligned query
        # rows of every head each step and kept one row: 58% of the LM step
        # (measured, 1002 of 1732 ms).  Here each KV group is one call with
        # batch = group size: its queries are already contiguous rows of Q_ROPE_DRAM,
        # its K/V is the group's first cache slab, and the outputs land as contiguous
        # per-head rows of ATTN_ROWS_DRAM.  The bias is `group_sz` identical rows
        # (0 for keys <= pos, -inf beyond), written by the host each step.
        ATTN_ROWS_DRAM = _alloc_tensor(ue, num_q_heads * full_head_dim)
        key_fa = ("attn_T1", layer_idx, Q_ROPE_DRAM, K_cache, V_cache,
                  ATTN_ROWS_DRAM, SCRATCH_DRAM, ue._bias_dram, T_aligned)

        def _attn_heads(e, h0, n, scratch):
            """Queries h0 .. h0+n-1 (one call per run of heads sharing a KV group)."""
            h = h0
            while h < h0 + n:
                g0 = (h // group_sz) * group_sz
                run = min(h0 + n, g0 + group_sz) - h
                e.unified_attention_core(
                    batch=run, aligned_seq_len=T_aligned, head_dim=full_head_dim,
                    Q_DRAM_ADDR=Q_ROPE_DRAM + h * full_head_dim * BF16,
                    K_DRAM_ADDR=K_cache + g0 * head_stride_bytes,
                    V_DRAM_ADDR=V_cache + g0 * head_stride_bytes,
                    BIAS_DRAM_ADDR=ue._bias_dram,
                    OUTPUT_DRAM_ADDR=ATTN_ROWS_DRAM + h * full_head_dim * BF16,
                    SCRATCH_DRAM_ADDR=scratch,
                    IDENTITY_DRAM_ADDR=ue._identity_dram_addr)
                h += run

        def _emit_attn_T1():
            dec = ue._decode_sharder
            if dec is None or not ue._compile_mode:
                _attn_heads(ue, 0, num_q_heads, SCRATCH_DRAM)
                return

            # Query heads are independent: each engine attends for its own heads with a
            # PRIVATE scratch (the core writes V^T and the score rows there).
            def _body(ctx):
                if ctx.engine_idx not in ue._attn_scratch:
                    ue._attn_scratch[ctx.engine_idx] = _alloc_tensor(
                        ue, T_aligned * T_aligned * 4 + T_aligned * full_head_dim * 4)
                _attn_heads(ctx.unsafe_ue, ctx.row_offset, ctx.rows, ue._attn_scratch[ctx.engine_idx])
            dec.scheduler.sharded_region(num_q_heads, _body)
        VT = ue._vt_cache[layer_idx]
        vt_group_bytes = full_head_dim * T_aligned * BF16
        epos_dram = ue._bias_dram + group_sz * T_aligned * BF16

        def _vt_update(e, kh):
            """VT[kh] += v (outer) e_pos: LALU := v[n] (dot product with an eye(64) row), one
            broadcast multiply of the host-written one-hot row per value lane, one add.
            Static addresses only, so it runs on any engine."""
            NV = UE_VECTOR_SIZE
            n_el = full_head_dim * T_aligned
            assert n_el <= 131072, "VT update holds one group's VT in half a URAM bank"
            A_D, A_EP, A_V, B_VT, B_ID = 0x00000, 0x60000, 0x60800, 0x80000, 0xF0000
            e.accelerator_memory_to_sram(ue._eye64_dram, B_ID, NV * NV)
            e.accelerator_memory_to_sram(epos_dram, A_EP, T_aligned)
            e.accelerator_memory_to_sram(V_PROJ + kh * full_head_dim * BF16, A_V, full_head_dim)
            for n in range(full_head_dim):
                _, v_row = e.sram_address_to_uram_address(A_V + (n // NV) * NV * BF16)
                _, m_row = e.sram_address_to_uram_address(B_ID + (n % NV) * NV * BF16)
                e.ue_arithmetic_op(
                    0, 0, 1, 0xFF80, 0x7F80, LALU_MODE.CLAMP.value, 0,
                    URAM_SECTION.URAM_A.value, 0, 0,
                    URAM_WRITE_SRC.URAM_WB_DISABLE.value,
                    UE_MODE.BF16_DOT_PRODUCT, 0, v_row, m_row, 1, 0, 64, 1)
                e.start_queue_broadcast(UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
                                        A_EP, A_D + n * T_aligned * BF16, T_aligned)
            vt = VT + kh * vt_group_bytes
            e.accelerator_memory_to_sram(vt, B_VT, n_el)
            e.eltwise_add_core(A_D, B_VT, A_D, n_el)
            e.sram_to_accelerator_memory(A_D, vt, n_el)

        def _attn_heads_vt(e, h0, n, scratch):
            """unified_attention_core_legacy's own three ops with the persistent VT in place
            of the per-call transpose of the whole V cache."""
            fm, v_fmt, s_fmt, _, q_fmt = e._resolve_attention_formats(None, None, None, None, False)
            score = scratch + full_head_dim * T_aligned * BF16
            sq = score + T_aligned * T_aligned * BF16
            h = h0
            while h < h0 + n:
                g = h // group_sz
                run = min(h0 + n, (g + 1) * group_sz) - h
                e.eltwise_core_dram(M=run, N=full_head_dim, dram_a=Q_ROPE_DRAM + h * full_head_dim * BF16,
                                    dram_b=None, dram_out=sq, mode=UE_MODE.MUL_BROADCAST,
                                    scalar=1.0 / math.sqrt(full_head_dim),
                                    formats=fm.with_formats(output=q_fmt))
                e.matmat_mul_core(M=run, K=full_head_dim, N=T_aligned, A_DRAM_ADDR=sq,
                                  B_DRAM_ADDR=K_cache + g * group_sz * head_stride_bytes,
                                  OUTPUT_DRAM_ADDR=score, softmax_enable=True,
                                  C_DRAM_ADDR=ue._bias_dram, bias_mode="full_matrix",
                                  formats=fm.with_formats(a=q_fmt, output=s_fmt))
                e.matmat_mul_core(M=run, K=T_aligned, N=full_head_dim, A_DRAM_ADDR=score,
                                  B_DRAM_ADDR=VT + g * vt_group_bytes,
                                  OUTPUT_DRAM_ADDR=ATTN_ROWS_DRAM + h * full_head_dim * BF16,
                                  formats=fm.with_formats(a=s_fmt, b=v_fmt))
                h += run

        def _emit_attn_T1_vt():
            dec = ue._decode_sharder
            if dec is None or not ue._compile_mode:
                for kh in range(num_kv_heads):
                    _vt_update(ue, kh)
                _attn_heads_vt(ue, 0, num_q_heads, SCRATCH_DRAM)
                return
            slots = max(num_kv_heads, dec.scheduler.num_engines)      # one KV group per engine
            dec.scheduler.sharded_region(slots, lambda ctx: [
                _vt_update(ctx.unsafe_ue, kh)
                for kh in range(ctx.row_offset, min(num_kv_heads, ctx.row_offset + ctx.rows))])

            def _body(ctx):
                if ctx.engine_idx not in ue._attn_scratch:
                    ue._attn_scratch[ctx.engine_idx] = _alloc_tensor(
                        ue, T_aligned * T_aligned * 4 + T_aligned * full_head_dim * 4)
                _attn_heads_vt(ctx.unsafe_ue, ctx.row_offset, ctx.rows, ue._attn_scratch[ctx.engine_idx])
            dec.scheduler.sharded_region(num_q_heads, _body)

        if _ATTN_VT:
            _cached_emit(ue, key_fa + ("vt",), _emit_attn_T1_vt)
        else:
            _cached_emit(ue, key_fa, _emit_attn_T1)
        ue._profile_checkpoint(f"L{layer_idx}_full_attention")
        # Output gate: sigmoid over the whole [q, gate] row in one flat 64-wide pass (a
        # pointwise activation is tiling-independent), then every head's attention row
        # times its gate inside SRAM.  The inherited form ran one eye(head_dim) matmul
        # (a 128 KB identity load) plus four DMAs per head.
        SIG_ALL_DRAM = _alloc_tensor(ue, q_proj_out)
        key_sig = ("sig_gate_flat_T1", layer_idx, Q_PROJ, SIG_ALL_DRAM)
        _cached_emit(ue, key_sig, lambda: ue.matmat_mul_core(
            M=q_proj_out // UE_VECTOR_SIZE, K=UE_VECTOR_SIZE, N=UE_VECTOR_SIZE,
            A_DRAM_ADDR=Q_PROJ, B_DRAM_ADDR=ue._identity_dram_addr,
            OUTPUT_DRAM_ADDR=SIG_ALL_DRAM, is_B_quantized=False, sigmoid_enable=True))
        ue.accelerator_memory_to_sram(ATTN_ROWS_DRAM, 0x00000, num_q_heads * full_head_dim)
        ue.accelerator_memory_to_sram(SIG_ALL_DRAM, 0x80000, q_proj_out)
        for h in range(num_q_heads):
            a_h = 0x00000 + h * full_head_dim * BF16
            g_h = 0x80000 + (2 * h + 1) * full_head_dim * BF16
            ue.eltwise_mul_core(a_h, g_h, a_h, full_head_dim)
        ue.sram_to_accelerator_memory(0x00000, ATTN_CONCAT_DRAM, num_q_heads * full_head_dim)
        OUT_PROJ_DRAM = run_fp4_matmul(ue, M=T, K=q_size_flat, N=H,
                                       A_DRAM=ATTN_CONCAT_DRAM,
                                       B_SCALE=w["Q_O"][0], B_DATA=w["Q_O"][1],
                                       batched=True)
        RESIDUAL_DRAM = run_eltwise_op_dram(ue, X_DRAM, OUT_PROJ_DRAM,
                                            numel=T * H, op="add", batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_full_o_proj_residual")
        POST_LN_DRAM = run_rms_norm_dram(ue, M=T, N=H,
                                         X_DRAM=RESIDUAL_DRAM,
                                         GAMMA_DRAM=w["GAMMA_POST"], batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_full_pre_ffn_norm")
        GATE_DRAM = run_fp4_matmul(ue, M=T, K=H, N=mlp_dim,
                                   A_DRAM=POST_LN_DRAM,
                                   B_SCALE=w["Q_G"][0], B_DATA=w["Q_G"][1],
                                   silu=True, batched=True)
        UP_DRAM = run_fp4_matmul(ue, M=T, K=H, N=mlp_dim,
                                 A_DRAM=POST_LN_DRAM,
                                 B_SCALE=w["Q_U"][0], B_DATA=w["Q_U"][1],
                                 batched=True)
        MULT_DRAM = run_eltwise_op_dram(ue, GATE_DRAM, UP_DRAM,
                                        numel=T * mlp_dim, op="mul", batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_full_mlp_gateup_mul")
        DOWN_DRAM = run_fp4_down(ue, T, mlp_dim, H, MULT_DRAM, w["Q_D"])
        FINAL_DRAM = run_eltwise_op_dram(ue, RESIDUAL_DRAM, DOWN_DRAM,
                                         numel=T * H, op="add", batched=True)
        ue._profile_checkpoint(f"L{layer_idx}_full_mlp_down_residual")
        _exec_captured(ue, timeout=300.0)
        return FINAL_DRAM

    # ================================================================
    # === PREFILL PATH (T>1): unchanged multi-capture with host barriers ===
    # ================================================================

    # === Capture A: prenorm + Q/K/V projections ===
    ue.start_capture()
    PRENORM_DRAM = run_rms_norm_dram(ue, M=T, N=H,
                                     X_DRAM=X_DRAM, GAMMA_DRAM=w["GAMMA_INPUT"],
                                     batched=True)
    Q_PROJ = run_fp4_matmul(ue, M=T, K=H, N=q_proj_out,
                            A_DRAM=PRENORM_DRAM,
                            B_SCALE=w["Q_Q"][0], B_DATA=w["Q_Q"][1],
                            batched=True)
    K_PROJ = run_fp4_matmul(ue, M=T, K=H, N=kv_size,
                            A_DRAM=PRENORM_DRAM,
                            B_SCALE=w["Q_K"][0], B_DATA=w["Q_K"][1],
                            batched=True)
    V_PROJ = run_fp4_matmul(ue, M=T, K=H, N=kv_size,
                            A_DRAM=PRENORM_DRAM,
                            B_SCALE=w["Q_V"][0], B_DATA=w["Q_V"][1],
                            batched=True)
    _exec_captured(ue)

    # === Host: split query+gate halves, upload query half ===
    q_raw = _read_bf(ue, Q_PROJ, (T, num_q_heads, full_head_dim * 2))
    q_host_preN, gate_host = q_raw[..., :full_head_dim], q_raw[..., full_head_dim:]
    gate_host_flat = gate_host.reshape(T, q_size_flat)
    Q_PRE_NORM_DRAM = _alloc_tensor(ue, T * num_q_heads * full_head_dim)
    ue.dma_write(DMA_DEVICE_H2C, Q_PRE_NORM_DRAM,
                 _bf(q_host_preN.contiguous()),
                 T * num_q_heads * full_head_dim * BF16)

    # === Capture B: Q/K norms (read their outputs to host next) ===
    ue.start_capture()
    Q_NORM = run_rms_norm_dram(ue, M=T * num_q_heads, N=full_head_dim,
                               X_DRAM=Q_PRE_NORM_DRAM,
                               GAMMA_DRAM=w["GAMMA_Q_N"], batched=True)
    K_NORM = run_rms_norm_dram(ue, M=T * num_kv_heads, N=full_head_dim,
                               X_DRAM=K_PROJ, GAMMA_DRAM=w["GAMMA_K_N"],
                               batched=True)
    _exec_captured(ue)

    # === Host: apply partial RoPE, GQA-duplicate K/V, assemble flash input ===
    q_host = _read_bf(ue, Q_NORM, (T, num_q_heads, full_head_dim))
    k_host = _read_bf(ue, K_NORM, (T, num_kv_heads, full_head_dim))
    v_host = _read_bf(ue, V_PROJ, (T, num_kv_heads, full_head_dim))
    q_host = _apply_partial_rotary(q_host, rope_theta, rotary_dim,
                                   pos_start=pos_start)
    k_host = _apply_partial_rotary(k_host, rope_theta, rotary_dim,
                                   pos_start=pos_start)
    k_host = k_host.repeat_interleave(group_sz, dim=1)
    v_host = v_host.repeat_interleave(group_sz, dim=1)

    q_flash_full = torch.zeros(num_q_heads, T_aligned, full_head_dim,
                               dtype=q_host.dtype)
    q_flash_full[:, pos_start:end_pos, :] = q_host.permute(1, 0, 2)
    Q_FLASH_DRAM = _alloc_tensor(ue, num_q_heads * T_aligned * full_head_dim)
    ue.dma_write(DMA_DEVICE_H2C, Q_FLASH_DRAM, _bf(q_flash_full),
                 num_q_heads * T_aligned * full_head_dim * BF16)

    k_new = k_host.permute(1, 0, 2).contiguous()
    v_new = v_host.permute(1, 0, 2).contiguous()
    for h in range(num_q_heads):
        off = h * head_stride_bytes + pos_start * row_bytes
        ue.dma_write(DMA_DEVICE_H2C, K_cache + off,
                     _bf(k_new[h]), T * row_bytes)
        ue.dma_write(DMA_DEVICE_H2C, V_cache + off,
                     _bf(v_new[h]), T * row_bytes)

    bias_host = torch.full((T_aligned, T_aligned), float("-inf"),
                           dtype=torch.bfloat16)
    bias_host.masked_fill_(
        torch.tril(torch.ones(T_aligned, T_aligned, dtype=torch.bool)), 0.0)
    bias_host[:, end_pos:] = float("-inf")
    ue.dma_write(DMA_DEVICE_H2C, ue._bias_dram, _bf(bias_host),
                 T_aligned * T_aligned * BF16)

    FLASH_OUT_DRAM = _alloc_tensor(ue, num_q_heads * T_aligned * full_head_dim)
    SCRATCH_DRAM   = _alloc_tensor(ue,
                                   T_aligned * T_aligned * 4
                                   + T_aligned * full_head_dim * 4)

    # === Capture C: flash attention per head ===
    ue.start_capture()
    key = ("flash", layer_idx, Q_FLASH_DRAM, K_cache, V_cache, FLASH_OUT_DRAM,
           SCRATCH_DRAM, ue._bias_dram, T_aligned)

    def _emit_flash():
        for h in range(num_q_heads):
            ue.flash_attention_core_cached(
                head_dim=full_head_dim, seq_len=T_aligned,
                Q_DRAM_ADDR=Q_FLASH_DRAM + h * head_stride_bytes,
                K_DRAM_ADDR=K_cache + h * head_stride_bytes,
                V_DRAM_ADDR=V_cache + h * head_stride_bytes,
                OUTPUT_DRAM_ADDR=FLASH_OUT_DRAM + h * head_stride_bytes,
                SCRATCH_DRAM_ADDR=SCRATCH_DRAM,
                BIAS_DRAM_ADDR=ue._bias_dram,
            )

    _cached_emit(ue, key, _emit_flash)
    _exec_captured(ue, timeout=300.0)

    # === Host: extract attn output, apply sigmoid(gate), upload ===
    attn_host = _read_bf(ue, FLASH_OUT_DRAM,
                         (num_q_heads, T_aligned, full_head_dim))
    attn_host = (attn_host[:, pos_start:end_pos, :]
                 .permute(1, 0, 2).contiguous()
                 .reshape(T, q_size_flat))
    attn_host = attn_host * torch.sigmoid(gate_host_flat.float())
    ATTN_CONCAT_DRAM = _alloc_tensor(ue, T * q_size_flat)
    ue.dma_write(DMA_DEVICE_H2C, ATTN_CONCAT_DRAM, _bf(attn_host),
                 T * q_size_flat * BF16)

    # === Capture D: out_proj + residual + post_ln + MLP + residual ===
    ue.start_capture()
    OUT_PROJ_DRAM = run_fp4_matmul(ue, M=T, K=q_size_flat, N=H,
                                   A_DRAM=ATTN_CONCAT_DRAM,
                                   B_SCALE=w["Q_O"][0], B_DATA=w["Q_O"][1],
                                   batched=True)
    RESIDUAL_DRAM = run_eltwise_op_dram(ue, X_DRAM, OUT_PROJ_DRAM,
                                        numel=T * H, op="add", batched=True)
    POST_LN_DRAM = run_rms_norm_dram(ue, M=T, N=H,
                                     X_DRAM=RESIDUAL_DRAM,
                                     GAMMA_DRAM=w["GAMMA_POST"], batched=True)
    GATE_DRAM = run_fp4_matmul(ue, M=T, K=H, N=mlp_dim,
                               A_DRAM=POST_LN_DRAM,
                               B_SCALE=w["Q_G"][0], B_DATA=w["Q_G"][1],
                               silu=True, batched=True)
    UP_DRAM = run_fp4_matmul(ue, M=T, K=H, N=mlp_dim,
                             A_DRAM=POST_LN_DRAM,
                             B_SCALE=w["Q_U"][0], B_DATA=w["Q_U"][1],
                             batched=True)
    MULT_DRAM = run_eltwise_op_dram(ue, GATE_DRAM, UP_DRAM,
                                    numel=T * mlp_dim, op="mul", batched=True)
    DOWN_DRAM = run_fp4_down(ue, T, mlp_dim, H, MULT_DRAM, w["Q_D"])
    FINAL_DRAM = run_eltwise_op_dram(ue, RESIDUAL_DRAM, DOWN_DRAM,
                                     numel=T * H, op="add", batched=True)
    _exec_captured(ue)
    return FINAL_DRAM


# ============================================================================
# Top-level forward: summed embedding → 32 layers → final norm (hidden state)
# ============================================================================

def _forward_range(ue: Haru4bUnifiedEngine, x_host: torch.Tensor,
                   pos_start: int, zero_s: bool) -> torch.Tensor:
    """Run the 24-layer stack over T tokens starting at absolute position
    `pos_start`, using pre-uploaded weights and persistent caches.  Returns
    [T, vocab] logits.

    Tensor DRAM is reset before every layer (transient activations only);
    params DRAM cursor is NOT touched (weights live permanently).
    """
    assert x_host.ndim == 2
    T = int(x_host.shape[0])
    H = ue.hidden_size

    with _quiet():
        ue.reset_tensor_dram_addr()
        X_DRAM = _alloc_tensor(ue, T * H)
        ue._decoder_X_dram = X_DRAM   # record for compile_decoder / run_decoder
        if not getattr(ue, '_compile_mode', False):
            ue.dma_write(DMA_DEVICE_H2C, X_DRAM, _bf(x_host), T * H * BF16)

    cur_dram = X_DRAM
    for idx in range(ue.num_layers):
        with _quiet():
            if T > 1:
                # Prefill: read activation to host, reset scratch, re-upload.
                x_prev = _read_bf(ue, cur_dram, (T, H))
                ue.reset_tensor_dram_addr()
                NEXT_X = _alloc_tensor(ue, T * H)
                ue.dma_write(DMA_DEVICE_H2C, NEXT_X, _bf(x_prev), T * H * BF16)
            else:
                # T=1 decode: pass FPGA-side result directly — zero host round-trip.
                # Scratch accumulates across layers (24 layers × small T=1 scratch ≪ DRAM cap).
                NEXT_X = cur_dram
            if idx in ue.linear_attn_layers:
                # Per-major-op profile checkpoints (lin_*) are emitted inside
                # the layer; no single whole-layer checkpoint here.
                cur_dram = _run_linear_attn_layer(
                    ue, NEXT_X, idx, T, zero_s=zero_s)
            else:
                cur_dram = _run_full_attn_layer(
                    ue, NEXT_X, idx, T, pos_start=pos_start)
            ue._layer_out_dram[idx] = cur_dram

    with _quiet():
        FINAL_NORM_DRAM = run_rms_norm_dram(ue, M=T, N=H,
                                            X_DRAM=cur_dram,
                                            GAMMA_DRAM=ue._final_norm_gamma)
        ue._decoder_final_norm_dram = FINAL_NORM_DRAM  # record for compile_decoder / run_decoder
        if getattr(ue, '_compile_mode', False):
            return None  # run_position() reads the hidden state after the binary executes
        final_norm_hw = _read_bf(ue, FINAL_NORM_DRAM, (T, H))

    # Text head + flow head consume the hidden state on the host.
    return final_norm_hw


def _theoretical_flops_by_phase(ue: Haru4bUnifiedEngine, T: int) -> dict:
    """Analytical FLOP count for one forward pass of `T` tokens on Qwen3.5-2B
    LM.  FP4 / BF16 matmuls count 2 FLOPs per MAC (1 mul + 1 add); rms_norm
    counts ~4·N FLOPs per row (sum-of-squares + rsqrt + normalize + gamma).
    Flash attention uses T_aligned = ue.max_context_aligned for key/value
    length (we always run it over the full cache region; early positions are
    bias-masked out).  Useful for reporting GFLOP/s; not an exact instruction
    count but matches the dominant work terms."""
    H            = ue.hidden_size
    conv_dim     = ue.lin_conv_dim
    value_dim    = ue.lin_value_dim
    key_dim      = ue.lin_key_dim
    num_vh       = ue.lin_num_v_heads
    Dk           = ue.lin_head_k_dim
    Dv           = ue.lin_head_v_dim
    mlp_dim      = ue.mlp_dim
    full_head_d  = ue.full_head_dim
    num_q        = ue.full_num_heads
    num_kv       = ue.full_num_kv_heads
    rotary_dim   = ue.full_rotary_dim
    q_proj_out   = 2 * num_q * full_head_d
    kv_size      = num_kv * full_head_d
    q_size_flat  = num_q * full_head_d
    T_aligned    = ue.max_context_aligned

    def rms(T_, N): return 4 * T_ * N
    def mm(T_, K, N): return 2 * T_ * K * N

    # ---- linear-attn layer (Gated DeltaNet) ----
    flops_lin = 0
    flops_lin += rms(T, H)                                   # input_layernorm
    flops_lin += mm(T, H, conv_dim)                          # in_proj_qkv (FP4)
    flops_lin += 2 * T * 4 * conv_dim                        # causal conv1d 4-tap
    flops_lin += mm(T, conv_dim, conv_dim)                   # silu-via-eye matmul (big!)
    flops_lin += rms(T * num_vh, Dk) * 2                     # L2-norm Q and K
    flops_lin += mm(T, H, UE_VECTOR_SIZE) * 2                # β and A projections
    flops_lin += mm(T, H, value_dim)                         # in_proj_z (silu-fused)
    # recurrence: per (t, h) → α·S + 2 matvecs + outer-product + αS+outer
    rec_per_head = 4 * Dk * Dv + 4 * Dk * Dv                 # ≈ 8·Dk·Dv (matvec + outer + sum)
    flops_lin += T * num_vh * rec_per_head
    flops_lin += rms(T * num_vh, Dv)                         # normed rms (RMSNormGated)
    flops_lin += T * value_dim                               # gated eltwise_mul
    flops_lin += mm(T, value_dim, H)                         # out_proj (FP4)
    flops_lin += T * H                                       # residual add
    flops_lin += rms(T, H)                                   # post_attention_layernorm
    flops_lin += mm(T, H, mlp_dim) * 2                       # MLP gate + up (FP4, silu fused on gate)
    flops_lin += T * mlp_dim                                 # gate ⊙ up
    flops_lin += mm(T, mlp_dim, H)                           # MLP down (FP4)
    flops_lin += T * H                                       # residual add

    # ---- full-attn layer ----
    flops_full = 0
    flops_full += rms(T, H)
    flops_full += mm(T, H, q_proj_out)                       # Q proj (FP4, gated double-wide)
    flops_full += mm(T, H, kv_size) * 2                      # K, V projs
    flops_full += rms(T * num_q, full_head_d)                # q_norm
    flops_full += rms(T * num_kv, full_head_d)               # k_norm
    # flash attention per head: Q·Kᵀ (2·T_aligned²·head_dim) + softmax (small) + attn·V
    flops_full += num_q * (4 * T_aligned * T_aligned * full_head_d + 5 * T_aligned * T_aligned)
    flops_full += num_q * mm(T, full_head_d, full_head_d)   # sigmoid-via-eye matmuls
    flops_full += T * q_size_flat                            # sigmoid(gate) × attn
    flops_full += mm(T, q_size_flat, H)                      # O proj (FP4)
    flops_full += T * H                                      # residual add
    flops_full += rms(T, H)
    flops_full += mm(T, H, mlp_dim) * 2                      # MLP gate + up
    flops_full += T * mlp_dim
    flops_full += mm(T, mlp_dim, H)                          # MLP down
    flops_full += T * H

    # ---- final norm + LM head ----
    flops_tail = rms(T, H)          # final norm only; text + flow heads run on the host

    n_lin = len(ue.linear_attn_layers)
    n_full = len(ue.full_attn_layers)
    return {
        "linear_attention_layer": n_lin * flops_lin,
        "full_attention_layer": n_full * flops_full,
        "output_norm": flops_tail,
    }


def _theoretical_flops_by_substep(ue: Haru4bUnifiedEngine, T: int) -> dict:
    """Per-major-op issued FLOPs for ONE linear-attn layer and ONE full-attn
    layer, keyed by the checkpoint-step name the two layer emitters record
    (``lin_*`` / ``full_*``).  The buckets partition exactly the same work as
    :func:`_theoretical_flops_by_phase` (their per-layer sums equal ``flops_lin``
    / ``flops_full`` there), so the finer breakdown reconciles with the coarse
    totals.  Matmul FLOPs count 2/MAC; rms ~4·N/row; flash attention uses
    ``T_aligned`` (the full cache region, early positions bias-masked).  The
    ``*_cache_write`` step is pure DMA and carries 0 FLOPs by design."""
    H            = ue.hidden_size
    conv_dim     = ue.lin_conv_dim
    value_dim    = ue.lin_value_dim
    num_vh       = ue.lin_num_v_heads
    Dk           = ue.lin_head_k_dim
    Dv           = ue.lin_head_v_dim
    mlp_dim      = ue.mlp_dim
    full_head_d  = ue.full_head_dim
    num_q        = ue.full_num_heads
    num_kv       = ue.full_num_kv_heads
    q_proj_out   = 2 * num_q * full_head_d
    kv_size      = num_kv * full_head_d
    q_size_flat  = num_q * full_head_d
    T_aligned    = ue.max_context_aligned

    def rms(T_, N): return 4 * T_ * N
    def mm(T_, K, N): return 2 * T_ * K * N

    rec_per_head = 4 * Dk * Dv + 4 * Dk * Dv  # recurrence: matvecs + outer + sum

    lin = {
        "lin_pre_norm":          rms(T, H),
        "lin_qkv_proj":          mm(T, H, conv_dim),
        "lin_conv_silu":         2 * T * 4 * conv_dim + mm(T, conv_dim, conv_dim),
        "lin_qk_norm_gates":     rms(T * num_vh, Dk) * 2 + mm(T, H, UE_VECTOR_SIZE) * 2
                                 + mm(T, H, value_dim),
        "lin_delta_rule":        T * num_vh * rec_per_head,
        "lin_gated_out_proj":    rms(T * num_vh, Dv) + T * value_dim
                                 + mm(T, value_dim, H) + T * H,
        "lin_pre_ffn_norm":      rms(T, H),
        "lin_mlp_gateup_mul":    mm(T, H, mlp_dim) * 2 + T * mlp_dim,
        "lin_mlp_down_residual": mm(T, mlp_dim, H) + T * H,
    }
    full = {
        "full_pre_norm":          rms(T, H),
        "full_qkv_proj":          mm(T, H, q_proj_out) + mm(T, H, kv_size) * 2,
        "full_qk_norm_rope":      rms(T * num_q, full_head_d) + rms(T * num_kv, full_head_d),
        "full_kv_cache_write":    0,
        "full_attention":         num_q * (4 * T_aligned * T_aligned * full_head_d
                                           + 5 * T_aligned * T_aligned),
        "full_o_proj_residual":   num_q * mm(T, full_head_d, full_head_d)
                                  + T * q_size_flat + mm(T, q_size_flat, H) + T * H,
        "full_pre_ffn_norm":      rms(T, H),
        "full_mlp_gateup_mul":    mm(T, H, mlp_dim) * 2 + T * mlp_dim,
        "full_mlp_down_residual": mm(T, mlp_dim, H) + T * H,
    }
    out = {}
    out.update(lin)
    out.update(full)
    return out


def _theoretical_flops_per_step(ue: Haru4bUnifiedEngine, T: int) -> int:
    return sum(_theoretical_flops_by_phase(ue, T).values())



# ============================================================================
# Haru: weights, host stages, golden replay, live duplex
# ============================================================================
# Host-side plumbing + oracle; no hardware in there.
sys.path.insert(0, str(_THIS.parent))
import haru_4b_cpu_reference as ref                                   # noqa: E402

BIN_DIR = _THIS.parent / "haru_4b_bin"


def _extract_all_weights(checkpoint: str, cfg: dict) -> Dict:
    """Extract + FP4-quantize every LM layer + the final norm from the single
    safetensors checkpoint into a nested dict suitable for torch.save().  Tensors
    are read one at a time, so the 3.6B LM parameters are never resident at once."""
    from safetensors import safe_open
    lm = cfg["lm"]
    linear_layers = set(lm["linear_attn_layer_indices"])
    layers = []
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        for idx in range(lm["num_layers"]):
            if idx in linear_layers:
                layers.append(_extract_linear_attn_weights(f.get_tensor, idx))
            else:
                layers.append(_extract_full_attn_weights(f.get_tensor, idx))
            if (idx + 1) % 4 == 0:
                print(f"    quantized {idx + 1}/{lm['num_layers']} layers", flush=True)
        final_norm = (f.get_tensor("lm.norm.weight").float() + 1.0).to(torch.bfloat16)
    return {"layers": layers, "final_norm_gamma": final_norm}


def load_or_build_weights(checkpoint: str, cfg: dict) -> Dict:
    """haru_4b_bin/params.bin (FP4 LM weights) — built from the checkpoint on the
    first run, reused while the checkpoint size recorded in params.json matches."""
    os.makedirs(BIN_DIR, exist_ok=True)
    tag = "" if LM_QUANT == "fp4" else f"_{LM_QUANT}"
    weights_bin = BIN_DIR / f"params{tag}.bin"
    weights_meta = BIN_DIR / f"params{tag}.json"
    src_size = os.path.getsize(checkpoint)
    if weights_bin.exists() and weights_meta.exists():
        with open(weights_meta) as f:
            meta = json.load(f)
        if meta.get("source_size") == src_size and meta.get("scheme") == LM_QUANT + "_64":
            print(f"  Loading weights from {weights_bin} ...", flush=True)
            t0 = time.time()
            weights = torch.load(weights_bin, weights_only=False, map_location="cpu")
            print(f"  Weights loaded ({time.time()-t0:.1f}s).")
            return weights
        print(f"  {weights_bin} is stale (checkpoint or scheme changed) — rebuilding.")
    print(f"  Extracting + quantizing LM weights from {checkpoint} ...", flush=True)
    t0 = time.time()
    weights = _extract_all_weights(checkpoint, cfg)
    print(f"  Extraction done ({time.time()-t0:.1f}s). Saving to bin ...", flush=True)
    torch.save(weights, weights_bin)
    with open(weights_meta, "w") as f:
        json.dump({"format": "torch.save", "size": os.path.getsize(weights_bin),
                   "hf_model_repo": cfg["paths"]["hf_model_repo"],
                   "num_layers": cfg["lm"]["num_layers"],
                   "scheme": LM_QUANT + "_64", "source_size": src_size}, f)
    print(f"  Wrote {weights_bin} ({os.path.getsize(weights_bin) / (1 << 20):.0f} MB).")
    return weights


def _load_host_state(checkpoint: str) -> Dict:
    """Every tensor EXCEPT the 32 LM layers (those live on the accelerator):
    embedding table, final-norm gain, audio projectors, flow head, codec."""
    from safetensors import safe_open
    out = {}
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith("lm.layers."):
                out[k] = f.get_tensor(k)
    return out


class HaruFpgaModel(ref.HaruReference):
    """The duplex model with the language model on the accelerator.  Embedding sum,
    text head, flow head and codec are the CPU reference's host stages; only the
    two LM entry points are replaced, so ref.DuplexSession drives it unchanged."""

    def __init__(self, state_dict, cfg, ue, device, dtype):
        super().__init__(state_dict, cfg, device=device, dtype=dtype)
        self.ue = ue
        self.step_us = []          # device latency of every LM position

    def lm_new_state(self):
        self.ue.reset_state()
        return {"pos": 0}

    def lm_forward(self, x, state, layer_dump=None):
        rows = []
        for row in x.float().cpu():
            rows.append(self.ue.run_position(row))
            self.step_us.append(self.ue._step_hw_latency_us)
        if layer_dump is not None:
            layer_dump.extend(lo[None] for lo in self.ue.read_layer_outputs())
        state["pos"] += x.shape[0]
        return torch.stack(rows).to(self.device, self.dtype)


def run_golden(ue, golden, threshold: float, layer_frames: int) -> bool:
    """Teacher-forced replay: feed the CPU reference's own LM inputs (prompt
    embeddings, then each live frame's summed embedding) and compare the device's
    hidden state — and, for the first `layer_frames` live frames, every layer's
    output — against the golden.  Inputs never depend on the device's outputs, so
    an error cannot compound through sampling; it CAN compound through the
    delta-rule memory and KV cache, which is exactly what the per-frame series shows."""
    quant = str(golden["lm_quant"]) if "lm_quant" in golden.files else "none"
    if quant != LM_QUANT:
        print(f"  [warn] golden was dumped with --lm-quant {quant}; the device runs {LM_QUANT} weights, "
              f"so SNR below measures quantization, not correctness. Re-dump with --lm-quant {LM_QUANT}.")
    prompt = torch.from_numpy(golden["prompt_embeds"]).float()
    hidden = torch.from_numpy(golden["hidden"]).float()
    lm_in = torch.from_numpy(golden["lm_in"]).float() if "lm_in" in golden.files else prompt[:0]
    layer_out = torch.from_numpy(golden["layer_out"]).float() if "layer_out" in golden.files else None
    n_pos = prompt.shape[0] + lm_in.shape[0]
    if n_pos > ue.max_context:
        raise ValueError(f"golden has {n_pos} positions; compiled max_context is {ue.max_context}")
    linear = ue.linear_attn_layers
    hw_us, results = [], []
    # The LM in bf16 is itself only 15-40 dB from float32 at its last layers (measured on the
    # GPU reference), so a flat SNR against the bf16 golden cannot be met on every frame.
    # With the float32 oracle in the golden, a position passes when the device is no further
    # from the oracle than the bf16 golden is (6 dB slack), or clears the flat threshold.
    oracle = torch.from_numpy(golden["hidden_fp32"]).float() if "hidden_fp32" in golden.files else None
    dev_hidden, fails = [], []
    d_or, g_or = [], []          # device / bf16-golden distance to the fp32 oracle, per position

    def record(name, want, got):
        idx = len(dev_hidden)
        dev_hidden.append(got)
        finite = bool(torch.isfinite(got).all())
        snr = ref.snr_db(want, got) if finite else float("-inf")
        cos = ref.cos_sim(want, got) if finite else float("nan")
        results.append(snr)
        ok = snr >= threshold
        note = ""
        if oracle is not None and finite:
            d, gd = ref.snr_db(oracle[idx], got), ref.snr_db(oracle[idx], want)
            d_or.append(d)
            g_or.append(gd)
            ok = ok or d >= gd - 6.0
            note = f"  | vs fp32: device {d:5.1f}, bf16 golden {gd:5.1f}"
        if not ok:
            fails.append(name)
        flag = "ok" if ok else ("NaN/inf" if not finite else "LOW")
        print(f"  {name:<22s} hidden SNR {snr:7.1f} dB  cos {cos:.6f}{note}  {flag}", flush=True)

    ue.reset_state()
    print(f"  prefill: {prompt.shape[0]} prompt positions ", end="", flush=True)
    got = None
    for i in range(prompt.shape[0]):
        got = ue.run_position(prompt[i])
        hw_us.append(ue._step_hw_latency_us)
        if (i + 1) % 8 == 0:
            print(".", end="", flush=True)
    print(" done")
    record("prompt end -> frame 0", hidden[0], got)

    for t in range(lm_in.shape[0]):
        got = ue.run_position(lm_in[t])
        hw_us.append(ue._step_hw_latency_us)
        if layer_out is not None and t < layer_frames:
            layers = ue.read_layer_outputs()
            print(f"  --- live frame {t}: per-layer output vs golden ---")
            for i in range(ue.num_layers):
                s = ref.snr_db(layer_out[t, i], layers[i]) if torch.isfinite(layers[i]).all() else float("-inf")
                print(f"    L{i:02d} {'delta' if i in linear else 'attn '}  SNR {s:7.1f} dB  "
                      f"cos {ref.cos_sim(layer_out[t, i], layers[i]):.6f}"
                      f"{'' if s >= threshold else '   <-- below threshold'}")
        record(f"live frame {t} -> {t + 1}", hidden[t + 1], got)

    ms = np.array(hw_us) / 1000.0
    print(f"\n  positions: {len(hw_us)}   device time/position: median {np.median(ms):.1f} ms, "
          f"max {ms.max():.1f} ms  (frame budget {ue._cfg['model']['frame_ms']:.1f} ms, LM only)")
    worst = min(results)
    ok = not fails
    if d_or and len(d_or) == len(results):
        # Both are bf16 runs of the same network, each with its own rounding noise, so single
        # positions scatter by several dB either way (the golden's own distance to float32
        # spans ~16-40 dB).  The device passes when its DISTRIBUTION of distances to the
        # oracle is no worse than the golden's by more than 6 dB at the minimum and median.
        dm, gm = float(np.median(d_or)), float(np.median(g_or))
        ok = min(d_or) >= min(g_or) - 6.0 and dm >= gm - 6.0
        print(f"  distance to fp32 oracle: device min {min(d_or):.1f} / median {dm:.1f} dB, "
              f"bf16 golden min {min(g_or):.1f} / median {gm:.1f} dB"
              f"{'' if not fails else '  (single positions outside +-6 dB: ' + str(len(fails)) + ')'}")
    np.savez(BIN_DIR / "device_lm.npz", hidden=torch.stack(dev_hidden).numpy())
    print(f"  hidden SNR vs bf16 golden: min {worst:.1f} dB, median {float(np.median(results)):.1f} dB "
          f"over {len(results)} checked positions -> {'PASS' if ok else 'FAIL: ' + ', '.join(fails)} "
          f"(threshold {threshold:.0f} dB{', or within 6 dB of the golden at the fp32 oracle' if oracle is not None else ''})")
    return ok


def run_live(ue, cfg, args, checkpoint: str, tokenizer_path: str) -> None:
    """Free-running duplex: a recording of the user in, the model's reply out.
    LM on the accelerator; projectors, text sampling, flow head and codec on the host."""
    host_dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if host_dev == "cuda" else torch.float32
    model = HaruFpgaModel(_load_host_state(checkpoint), cfg, ue, host_dev, dtype)
    tok = ref.load_tokenizer(tokenizer_path)
    user_pcm = ref.pad_to_frames(ref.load_audio(args.audio, args.max_seconds))
    n_frames = len(user_pcm) // ref.FRAME_SAMPLES
    reference = None
    if args.reference:
        reference = torch.from_numpy(ref.prepare_reference(
            ref.load_audio(args.reference), cfg["defaults"]["reference_seconds"]))
    print(f"  audio: {args.audio}  {len(user_pcm)/ref.SAMPLE_RATE:.2f}s = {n_frames} frames; host stages on {host_dev}")
    session = ref.DuplexSession(model, tok, args.system_prompt, reference, seed=args.seed,
                                temperature=args.temperature, top_k=args.top_k,
                                speak_first=args.speak_first)
    t0 = time.time()
    reply, tokens, text, times = ref.run_conversation(session, user_pcm)
    dt = time.time() - t0
    ms = np.array(model.step_us) / 1000.0
    silent = sum(t in session.silent for t in tokens)
    print(f"\n>>> {text}\n({n_frames} frames, prompt {session.prompt_length} positions, "
          f"{silent}/{len(tokens)} silent text frames)")
    print(f"  LM device time/position: median {np.median(ms):.1f} ms, max {ms.max():.1f} ms; "
          f"whole frame wall (median): {1000 * float(np.median(times)) if times else 0.0:.1f} ms "
          f"vs {cfg['model']['frame_ms']:.1f} ms budget; total {dt:.1f}s, "
          f"RTF {dt / (len(user_pcm) / ref.SAMPLE_RATE):.2f}")
    import soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    sf.write(args.output, np.stack([user_pcm, reply], axis=1) if args.stereo else reply, ref.SAMPLE_RATE)
    print(f"  reply written: {args.output}")


# ============================================================================
# Haru stages beyond the LM: audio projectors, text head, flow head, codec
# ============================================================================
# Each stage is its own compiled program with fixed DRAM input/output buffers, so
# the host can run them in sequence for a live frame (ENC -> EMBED -> LM -> TEXT ->
# FLOW -> DEC) or one at a time against the golden.  New kernels are compositions
# of the primitives the LM already uses on hardware: bf16 / FP4 matmul (+bias,
# +silu/sigmoid), eps-padded RMSNorm, chunked eltwise mul/add, broadcast-scalar mul.
#
# Codec tensors are channels-last [time rows, channels] bf16.  Stage-0 (32 channels)
# is padded to 64 lanes; padded lanes are zero end to end.

_CH = 131072          # elements per URAM chunk for copies / eltwise (half a bank)
_GELU_SLOT = 32768    # elements per GELU chunk (4 slots in URAM_A, 2 in URAM_B)
_CONV_SLOT = 65536    # elements per depthwise-conv chunk (2 slots per bank)

# Codec lowering switches (each new path has an off switch for bisecting on the board):
#   HARU_CODEC_GELU = exp  : native 64-lane GELU, xp + m * exp(R(m)) (MAXPOOL max + EXP); default
#                     tanh : the previous eltwise + identity-matmul-sigmoid form
#   HARU_CODEC_FUSE = 1    : norm2 -> fc1 -> GELU -> fc2 -> residual stay in URAM for the stages
#                            whose fc weights fit URAM_B next to the GELU scratch (needs GELU = exp)
#   HARU_CODEC_RMS  = batch: RMSNorm rows batched in URAM (one load / one store per round)
#                     row  : one row per DRAM round trip (the previous form)
#   HARU_CODEC_COLS = 1    : --engines > 1, bf16 matmuls with fewer than 16 rows per engine are
#                            split by output COLUMNS (each engine streams 1/N of the weight)
#                            instead of by rows / instead of running on the primary alone
_GELU_MODE = os.environ.get("HARU_CODEC_GELU", "exp")
_FUSE_FFN = os.environ.get("HARU_CODEC_FUSE", "1") != "0"
_RMS_BATCH = os.environ.get("HARU_CODEC_RMS", "batch") != "row"
_COL_SPLIT = os.environ.get("HARU_CODEC_COLS", "1") != "0"
assert _GELU_MODE in ("exp", "tanh"), _GELU_MODE

# Native GELU works on rounds of exactly _GELU_NL URAM lines: the MAXPOOL geometry lives in
# per-launch CSRs (live-csr engines take ONE geometry per program), so every MAXPOOL in every
# program on every engine uses the same (kernel 1x2, out_w = _GELU_NL, row pitch = _GELU_NL).
# URAM_A lines: X [0, NL) | zeros [NL, 2NL) | XN / result [2NL, 3NL) | T [3NL, 4NL) | free [4NL, 4096)
# URAM_B lines: XP [0, NL) | m [NL, 2NL) | free [2NL, 4096)
_GELU_NL = 800
_URAM_LINES = 4096
_LINE = UE_VECTOR_SIZE * BF16


def _sa(line: int) -> int:
    """SRAM address of a URAM_A line."""
    assert 0 <= line < _URAM_LINES, line
    return line * _LINE


def _sb(line: int) -> int:
    """SRAM address of a URAM_B line."""
    assert 0 <= line < _URAM_LINES, line
    return 0x80000 + line * _LINE


def quantize_lm_head_fp4(embed_w: torch.Tensor, rows_per_chunk: int = 4096):
    """FP4_64 of the tied embedding [vocab, H] = the text head's B [N=vocab, K=H].
    Chunked by rows (quantize_fp4_64 materializes [n_blocks, 64, 16]); H is a multiple
    of 64, so chunked == whole-tensor quantization."""
    assert embed_w.shape[1] % 64 == 0
    s_list, p_list = [], []
    for i in range(0, embed_w.shape[0], rows_per_chunk):
        s, p = quantize_fp4_64(embed_w[i:i + rows_per_chunk])
        s_list.append(s)
        p_list.append(p)
    return torch.cat(s_list), torch.cat(p_list)


def _copy(ue, src: int, dst: int, elems: int) -> None:
    """DRAM -> DRAM through URAM_A (load completes before the store, so overlapping
    forward shifts are safe as long as one chunk covers the overlap)."""
    for off in range(0, elems, _CH):
        nb = min(_CH, elems - off) * BF16
        ue.ue_memcpy_from_dram(src + off * BF16, nb, MEMCPY_TYPE.URAM.value,
                               URAM_START_ADDR, URAM_SECTION.URAM_A.value)
        ue.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value, URAM_SECTION.URAM_A.value,
                             URAM_START_ADDR, dst + off * BF16, nb)


def _elt(ue, a: int, b: int, out: int, elems: int, op: str, b_tile: int = 0) -> None:
    """out = a (mul|add) b over `elems` bf16, chunked.  b_tile > 0: b is a buffer of
    b_tile elements holding one per-channel row repeated (gain / bias), reused for
    every chunk; chunks are whole rows, so a short last chunk reads the tile's prefix."""
    step = b_tile if b_tile else _CH
    assert step <= _CH
    for off in range(0, elems, step):
        n = min(step, elems - off)
        nb = n * BF16
        ue.ue_memcpy_from_dram(a + off * BF16, nb, MEMCPY_TYPE.URAM.value,
                               URAM_START_ADDR, URAM_SECTION.URAM_A.value)
        ue.ue_memcpy_from_dram(b if b_tile else b + off * BF16, nb, MEMCPY_TYPE.URAM.value,
                               URAM_START_ADDR, URAM_SECTION.URAM_B.value)
        if op == "mul":
            ue.eltwise_mul_core(0x00000, 0x80000, 0x00000, n)
        else:
            ue.eltwise_add_core(0x00000, 0x80000, 0x00000, n)
        ue.ue_memcpy_to_dram(MEMCPY_TYPE.URAM.value, URAM_SECTION.URAM_A.value,
                             URAM_START_ADDR, out + off * BF16, nb)


def _mm(ue, M: int, K: int, N: int, A: int, B: int, OUT: int, bias: int = None, **act) -> None:
    kw = dict(C_DRAM_ADDR=bias, bias_mode="broadcast_N") if bias is not None else {}
    ue.matmat_mul_core(M=M, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=B, OUTPUT_DRAM_ADDR=OUT,
                       is_B_quantized=False, **kw, **act)


_IF8_WEIGHTS: set = set()      # data addresses of stage weights uploaded as int8


def _mm_fp4(ue, K: int, N: int, A: int, pair, OUT: int, bias: int = None, **act) -> None:
    """M=1 FP4 GEMV (the LM's decode projection path).  pair = (scale_addr, data_addr)."""
    kw = dict(C_DRAM_ADDR=bias, bias_mode="broadcast_N") if bias is not None else {}
    ue._decode_projection_core(M=1, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=pair[1],
                               OUTPUT_DRAM_ADDR=OUT, SCALE_DRAM_ADDR=pair[0],
                               data_type=TYPE.IF8 if pair[1] in _IF8_WEIGHTS else TYPE.IF4,
                               **kw, **act)


def _linear(ue, M: int, K: int, N: int, A: int, W, OUT: int, bias: int = None, **act) -> None:
    """W is a bf16 DRAM address or an FP4 (scale, data) pair.  FP4 rows go one GEMV each."""
    if isinstance(W, tuple):
        for r in range(M):
            _mm_fp4(ue, K, N, A + r * K * BF16, W, OUT + r * N * BF16, bias=bias, **act)
    else:
        _mm(ue, M, K, N, A, W, OUT, bias=bias, **act)


def _rms(ue, M: int, N: int, X: int, OUT: int, gamma: int, eps: float) -> None:
    ue.rms_norm_core_dram(M=M, N=N, A_DRAM_ADDR=X, OUTPUT_DRAM_ADDR=OUT,
                          GAMMA_DRAM_ADDR=gamma, eps=eps)


def _rms_row_op(e, a_line: int, lines: int, N: int) -> None:
    """LALU <- sqrt(N) / sqrt(sum of squares over `lines` URAM_A lines from a_line)."""
    vu_type, vu_addr = e.sram_address_to_uram_address(_sa(a_line))
    e.ue_arithmetic_op(
        0, 0, 1, 0, 0,
        LALU_MODE.MODE_RSQRT.value,
        e.float_to_bf19(float(math.sqrt(N))),
        vu_type, 0, 0,
        URAM_WRITE_SRC.URAM_WB_DISABLE.value,
        UE_MODE.RMS, 0, vu_addr, 0, lines, 0, 0, 0,
    )


def _rms_sram(e, R: int, N: int, a_in: int, a_out: int, tail, gamma_b: int = None) -> None:
    """eps-padded RMSNorm of R rows resident in URAM_A (lines a_in .., row pitch N/64), result
    to URAM_A lines a_out ...  The eps pad [sqrt(N*eps), 0, ...] must sit in the line right
    after the row being reduced, so rows go LAST to FIRST: once row i+1 is normalized (out of
    place) its first input line is dead and takes the pad for row i.  The input block is
    destroyed; line a_in + R*N/64 must be free.  gamma_b: SRAM address of a gain row in URAM_B
    (None = the gain is folded into the consumer's weights)."""
    tail_addr, tail_len = tail
    L = N // UE_VECTOR_SIZE
    assert N % UE_VECTOR_SIZE == 0 and tail_len == UE_VECTOR_SIZE
    assert a_out >= a_in + R * L + 1 or a_out + R * L <= a_in
    for i in range(R - 1, -1, -1):
        row = a_in + i * L
        e.accelerator_memory_to_sram(tail_addr, _sa(row + L), tail_len)
        _rms_row_op(e, row, L + 1, N)
        e.start_queue_broadcast(
            UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
            _sa(row), _sa(a_out + i * L), N)
        if gamma_b is not None:
            e.eltwise_mul_core(_sa(a_out + i * L), gamma_b, _sa(a_out + i * L), N)


def _rms_rows(e, M: int, N: int, X: int, OUT: int, gamma: int, tail) -> None:
    """eps-padded RMSNorm of M rows, DRAM -> DRAM, on ANY engine `e` (worker engines are plain
    UnifiedEngine and lack Haru4bUnifiedEngine's override).  tail = primary._build_eps_tail(N,
    eps).  gamma = None when the gain is folded into the next layer's weights.
    Batched: one load and one store per round of rows, 3 instructions per row (pad, RMS,
    scalar multiply) instead of 5 with two per-row DMAs."""
    if not _RMS_BATCH:
        return _rms_rows_single(e, M, N, X, OUT, gamma, tail)
    L = N // UE_VECTOR_SIZE
    cap = (_URAM_LINES - 1) // (2 * L)                    # in [R*L + 1 pad] + out [R*L]
    assert cap >= 1, f"RMSNorm row of {N} lanes does not fit URAM_A twice"
    if gamma is not None:
        e.accelerator_memory_to_sram(gamma, _sb(0), N)
    for r in range(0, M, cap):
        R = min(cap, M - r)
        e.accelerator_memory_to_sram(X + r * N * BF16, _sa(0), R * N)
        _rms_sram(e, R, N, 0, R * L + 1, tail, _sb(0) if gamma is not None else None)
        e.sram_to_accelerator_memory(_sa(R * L + 1), OUT + r * N * BF16, R * N)


def _rms_rows_single(e, M: int, N: int, X: int, OUT: int, gamma: int, tail) -> None:
    """The previous one-row-per-round-trip form (HARU_CODEC_RMS=row)."""
    tail_addr, tail_len = tail
    padded_row_size = (N + 1 + UE_VECTOR_SIZE - 1) // UE_VECTOR_SIZE
    vector_sram, gamma_sram = 0x00000, 0x80000
    if gamma is not None:
        e.accelerator_memory_to_sram(gamma, gamma_sram, N)
    e.accelerator_memory_to_sram(tail_addr, vector_sram + N * BF16, tail_len)
    for i in range(M):
        e.accelerator_memory_to_sram(X + i * N * BF16, vector_sram, N)
        _rms_row_op(e, 0, padded_row_size, N)
        e.start_queue_broadcast(
            UE_MODE.MUL_BROADCAST, BROADCAST_MODE.LALU_RESULT,
            vector_sram, vector_sram, N)
        if gamma is not None:
            e.eltwise_mul_core(vector_sram, gamma_sram, vector_sram, N)
        e.sram_to_accelerator_memory(vector_sram, OUT + i * N * BF16, N)


def _gelu_tanh(ue, X: int, OUT: int, elems: int, U: int, S: int, identity: int) -> None:
    """GELU in its tanh form, x * sigmoid(1.59577 x + 0.071355 x^3), from eltwise ops
    and the identity-matmul sigmoid (HARU_CODEC_GELU=tanh).  U, S: scratch DRAM of `elems`."""
    G = _GELU_SLOT
    A0, A1, A2, A3 = 0, G * BF16, 2 * G * BF16, 3 * G * BF16
    B0, B1 = 0x80000, 0x80000 + G * BF16
    for off in range(0, elems, G):
        n = min(G, elems - off)
        x = X + off * BF16
        ue.accelerator_memory_to_sram(x, A0, n)
        ue.accelerator_memory_to_sram(x, B0, n)
        ue.eltwise_mul_core(A0, B0, A1, n)                                   # x^2
        ue.eltwise_mul_core(A1, B0, A2, n)                                   # x^3
        ue.broadcast_mul(scalar=0.07135481282852834, sram_start_addr=A2, sram_wb_addr=A2, element_size=n)
        ue.broadcast_mul(scalar=1.5957691216057308, sram_start_addr=A0, sram_wb_addr=B1, element_size=n)
        ue.eltwise_add_core(A2, B1, A3, n)
        ue.sram_to_accelerator_memory(A3, U + off * BF16, n)
    # sigmoid on a flat 64-wide view (the staged identity is 64 x 64)
    ue.matmat_mul_core(M=elems // UE_VECTOR_SIZE, K=UE_VECTOR_SIZE, N=UE_VECTOR_SIZE,
                       A_DRAM_ADDR=U, B_DRAM_ADDR=identity, OUTPUT_DRAM_ADDR=S,
                       is_B_quantized=False, sigmoid_enable=True)
    _elt(ue, X, S, OUT, elems, "mul")


def _gelu_prep(e, zero: int, n: int = 0) -> None:
    """Stage the MAXPOOL zero row (URAM_A lines [NL, 2NL)) and, for a round shorter than
    _GELU_NL lines, zero the unused X lines so the fixed-size MAXPOOL never reads stale data.
    zero: DRAM address of _GELU_NL lines of zeros."""
    NL = _GELU_NL
    used = n // UE_VECTOR_SIZE
    e.accelerator_memory_to_sram(zero, _sa(NL), NL * UE_VECTOR_SIZE)
    if used < NL:
        e.accelerator_memory_to_sram(zero, _sa(used), (NL - used) * UE_VECTOR_SIZE)


def _gelu_sram(e, n: int) -> None:
    """Native GELU of n elements resident in URAM_A lines [0, n/64) -> URAM_A lines [2NL, ..).
    With xp = max(x, 0) and m = -|x|:  GELU(x) = xp + m * exp(R(m)),  exp(R(m)) ~ 1 - Phi(|x|)
    (ref.GELU_EXP_POLY, max error 2.9e-4; ref.gelu_exp is the same op order on the host).
    13 wide ops, no matvec: MAXPOOL 1x2 against the zero row is the per-lane max (the
    flux2_klein VAE SiLU pattern), EXP is per-lane, its argument is always <= r0 < 0.
    Needs _gelu_prep: zeros in lines [NL, 2NL) and finite data in [n/64, NL)."""
    NL = _GELU_NL
    assert n % UE_VECTOR_SIZE == 0 and 0 < n <= NL * UE_VECTOR_SIZE
    X, XN, T, XP, BM = _sa(0), _sa(2 * NL), _sa(3 * NL), _sb(0), _sb(NL)
    r0, r1, r2, r3 = ref.GELU_EXP_POLY
    e.start_queue_for_maxpool2d_operation(act_sram_start_addr=X, output_sram_wb_addr=XP,
                                          kernel_w=1, kernel_h=2, out_w=NL, out_h=1,
                                          w_pad=NL, stride_s=1)             # XP = max(x, 0)
    e.eltwise_sub_core(X, XP, XN, n)                                         # XN = min(x, 0)
    e.eltwise_sub_core(XN, XP, T, n)                                         # m = -|x|
    e.eltwise_sub_core(XN, XP, BM, n)                                        # m again, in URAM_B
    e.broadcast_mul(scalar=r3, sram_start_addr=T, sram_wb_addr=T, element_size=n)
    e.broadcast_add(scalar=r2, sram_start_addr=T, sram_wb_addr=T, element_size=n)
    e.eltwise_mul_core(T, BM, T, n)
    e.broadcast_add(scalar=r1, sram_start_addr=T, sram_wb_addr=T, element_size=n)
    e.eltwise_mul_core(T, BM, T, n)
    e.broadcast_add(scalar=r0, sram_start_addr=T, sram_wb_addr=T, element_size=n)   # R(m)
    e.exp_core(T, T, n)                                                      # 1 - Phi(|x|)
    e.eltwise_mul_core(T, BM, T, n)                                          # m * (1 - Phi(|x|))
    e.eltwise_add_core(T, XP, XN, n)                                         # + xp


def _gelu(e, X: int, OUT: int, elems: int, zero: int) -> None:
    """Native GELU, DRAM -> DRAM, in rounds of _GELU_NL lines (one load, one store each)."""
    G = _GELU_NL * UE_VECTOR_SIZE
    _gelu_prep(e, zero, G)
    for off in range(0, elems, G):
        n = min(G, elems - off)
        e.accelerator_memory_to_sram(X + off * BF16, _sa(0), n)
        if n < G:
            _gelu_prep(e, zero, n)
        _gelu_sram(e, n)
        e.sram_to_accelerator_memory(_sa(2 * _GELU_NL), OUT + off * BF16, n)


def _ffn_round_rows(Cp: int, N1: int) -> int:
    """Rows per round of the URAM-resident FFN, 0 if the stage does not fit: fc1 + fc2
    weights live in URAM_B above the GELU scratch, the norm input (+ pad line) and the
    norm output / fc2 output live in URAM_A above it."""
    L = Cp // UE_VECTOR_SIZE
    if 2 * _GELU_NL + 2 * (N1 * Cp // UE_VECTOR_SIZE) > _URAM_LINES:
        return 0
    if N1 > user_dma_core.BIAS_BRAM_ELEMENTS or N1 * Cp // UE_VECTOR_SIZE > 0xFFF:
        return 0
    return min(_GELU_NL * UE_VECTOR_SIZE // N1, (_URAM_LINES - 4 * _GELU_NL - 1) // (2 * L))


def _ffn_fused(e, d: dict, Y: int, OUT: int, rows: int, Cp: int, tail, zero: int) -> None:
    """OUT = Y + fc2(GELU(fc1(rms(Y)))) over `rows` rows with every intermediate in URAM
    (norm gain folded into W1, ffn gain into W2 / b2).  Per round: load Y, normalize, one
    fc1 matvec per row straight into the GELU's X lines, native GELU, one fc2 matvec per
    row, reload Y into URAM_B for the residual, store.  DRAM traffic per round is 3 row
    blocks instead of the 4C-wide fc1 / GELU buffers going out and back three times."""
    NL, N1 = _GELU_NL, d["N1"]
    L, L1 = Cp // UE_VECTOR_SIZE, N1 // UE_VECTOR_SIZE
    R0 = _ffn_round_rows(Cp, N1)
    assert R0 > 0
    WL = N1 * Cp // UE_VECTOR_SIZE
    b_w1, b_w2 = 2 * NL, 2 * NL + WL                       # URAM_B lines
    a_y = 4 * NL                                           # URAM_A lines: Y rows + pad line
    e.accelerator_memory_to_sram(d["W1"], _sb(b_w1), N1 * Cp)
    e.accelerator_memory_to_sram(d["W2"], _sb(b_w2), N1 * Cp)
    _gelu_prep(e, zero, NL * UE_VECTOR_SIZE)
    for r in range(0, rows, R0):
        R = min(R0, rows - r)
        n = R * N1
        a_v = a_y + R * L + 1                              # norm out, later fc2 out
        if n < NL * UE_VECTOR_SIZE:
            _gelu_prep(e, zero, n)
        e.accelerator_memory_to_sram(Y + r * Cp * BF16, _sa(a_y), R * Cp)
        _rms_sram(e, R, Cp, a_y, a_v, tail)
        e.accelerator_memory_to_bias_sram(d["b1"], N1)
        for i in range(R):                                 # fc1 -> GELU X lines
            e.start_queue_for_bf16_matvec_operation(
                max_clear_en=1 if i == 0 else 0, fmax_context_addr=i,
                vector_sram_start_addr=_sa(a_v + i * L), matrix_sram_start_addr=_sb(b_w1),
                output_sram_wb_addr=_sa(i * L1), K=Cp, N=N1, bias_enable=True)
        _gelu_sram(e, n)
        e.accelerator_memory_to_bias_sram(d["b2"], Cp)
        for i in range(R):                                 # fc2 over the GELU result
            e.start_queue_for_bf16_matvec_operation(
                max_clear_en=1 if i == 0 else 0, fmax_context_addr=i,
                vector_sram_start_addr=_sa(2 * NL + i * L1), matrix_sram_start_addr=_sb(b_w2),
                output_sram_wb_addr=_sa(a_v + i * L), K=N1, N=Cp, bias_enable=True)
        e.accelerator_memory_to_sram(Y + r * Cp * BF16, _sb(0), R * Cp)     # residual
        e.eltwise_add_core(_sa(a_v), _sb(0), _sa(a_v), R * Cp)
        e.sram_to_accelerator_memory(_sa(a_v), OUT + r * Cp * BF16, R * Cp)


def _mm_cols(e, M: int, K: int, N: int, A: int, B: int, OUT: int, c0: int, cols: int, bias: int = None) -> None:
    """Output columns [c0, c0 + cols) of the bf16 matmul OUT[M, N] = A[M, K] . B[N, K]^T (+ bias):
    matmat_mul_core_legacy's own sequence (A rows -> URAM_A, a block of B rows -> URAM_B, one
    matvec per row, one strided store per block) restricted to a column range, so an engine
    streams only its own slice of B.  For layers with too few rows to split by rows."""
    assert cols > 0 and c0 % UE_VECTOR_SIZE == 0 and cols % UE_VECTOR_SIZE == 0 and K % UE_VECTOR_SIZE == 0
    near, full = (_URAM_LINES - 1) * UE_VECTOR_SIZE, _URAM_LINES * UE_VECTOR_SIZE
    Nc = min(cols, (near // K) // UE_VECTOR_SIZE * UE_VECTOR_SIZE)
    assert Nc >= UE_VECTOR_SIZE, f"K={K}: no 64-column block of B fits URAM_B"
    Mc = min(M, full // (K + Nc))
    for i in range(0, M, Mc):
        m = min(Mc, M - i)
        e.accelerator_memory_to_sram(A + i * K * BF16, 0x00000, m * K)
        out_sram = m * K * BF16
        for j in range(c0, c0 + cols, Nc):
            n = min(Nc, c0 + cols - j)
            e.accelerator_memory_to_sram(B + j * K * BF16, 0x80000, n * K)
            if bias is not None:
                e.accelerator_memory_to_bias_sram(bias + j * BF16, n)
            for r in range(m):
                e.start_queue_for_bf16_matvec_operation(
                    max_clear_en=1 if (r == 0 and j == c0) else 0, fmax_context_addr=r,
                    vector_sram_start_addr=r * K * BF16, matrix_sram_start_addr=0x80000,
                    output_sram_wb_addr=out_sram + r * n * BF16, K=K, N=n, bias_enable=bias is not None)
            e.sram_to_accelerator_memory(out_sram, OUT + (i * N + j) * BF16, m * n,
                                         stride_bytes_per_chunk=n * BF16, stride_jump_bytes=N * BF16)


class _Arena:
    """Bump allocator over a fixed tensor-DRAM region, reset per layer.  Two arenas
    ping-pong so a layer's output survives while the next layer runs."""

    def __init__(self, ue, elems: int):
        self.base = ue.allocate_tensor_dram(elems * BF16)
        self.size = elems * BF16
        self.ptr = self.base

    def reset(self):
        self.ptr = self.base

    def alloc(self, elems: int) -> int:
        addr = self.ptr
        self.ptr += ((elems * BF16 + 127) // 128) * 128
        if self.ptr > self.base + self.size:
            raise MemoryError("codec scratch arena overflow")
        return addr


def _compile_program(ue, emit, profile: bool = False) -> Tuple[int, int, Optional[list]]:
    """Capture `emit()` into one program (single trigger), write it to program DRAM.
    Same sequence as compile_decoder; returns (address, size_bytes, worker_programs).
    With --engines > 1 the registered FP4 matmuls inside are column-split across the
    engines; worker_programs is that program's own worker list (None on one engine)."""
    dec = ue._decode_sharder
    workers = None
    ue.clear_capture_buffer()
    ue.capture_buffer = []
    ue.capture_count = 0
    ue.is_capture_on = True
    ue._compile_mode = True
    ue._profile_compile = profile          # HALT + resume address after every _profile_checkpoint
    ue._profile_checkpoints = []
    try:
        if dec is not None:
            dec.begin()
        with _quiet():
            emit()
        ue.generate_instruction_halt()
        if dec is not None:
            workers = list(dec.finalize())
    finally:
        ue._compile_mode = False
        ue.is_capture_on = False
        ue._profile_compile = False
    addr = ue.get_program_dram_addr()
    ue.write_captured_instructions_to_dram(addr)
    size = ue.get_capture_instruction_size_bytes()
    ue.allocate_program_dram(size)
    ue.clear_capture_buffer()
    return addr, size, workers


def _run_program(ue, addr: int, workers: Optional[list] = None, timeout: float = 300.0) -> float:
    """Execute one compiled program (after launching its worker programs, if any);
    returns the primary engine's latency in microseconds."""
    with _quiet():
        if workers is not None:
            ue._decode_sharder.scheduler.start_workers(workers)
        ue.start_execute_from_dram(addr)
        deadline = time.monotonic() + timeout
        while ue.is_queue_busy():
            if time.monotonic() >= deadline:
                raise TimeoutError("Haru stage program did not halt")
            time.sleep(0.0001)
        latency = ue.report_latency_in_us()
        if workers is not None:
            ue._decode_sharder.wait(timeout)
        return latency


def _write(ue, addr: int, t: torch.Tensor) -> None:
    b = _bf(t.reshape(-1))
    with _quiet():
        ue.dma_write(DMA_DEVICE_H2C, addr, b, b.numel() * BF16)


def _read(ue, addr: int, shape) -> torch.Tensor:
    with _quiet():
        return _read_bf(ue, addr, shape)


# ---------------------------------------------------------------------------
# host-side weight preparation for the stages (cached in haru_4b_bin/stages.bin)
# ---------------------------------------------------------------------------

def _b16(t: torch.Tensor) -> torch.Tensor:
    return t.float().to(torch.bfloat16).contiguous()


def _padv(v: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, dtype=torch.float32)
    out[: v.numel()] = v.float().reshape(-1)
    return out


def _maybe_fp4(w: torch.Tensor, thr: int, part: str = "encoder"):
    """Lowered matrix [N, K]: quantized (scales, data) pair at >= thr elements, else bf16."""
    w = w.float().contiguous()
    return quantize_part_64(w, part) if w.numel() >= thr else _b16(w)


def _codec_layers(g, cfg: dict, side: str) -> list:
    """Per-layer lowered weights of one codec stack, in execution order."""
    cd = cfg["codec"]
    thr, eps = cd["fp4_min_elements"], cd["norm_eps"]
    n = len(cd["ratios"])
    base = cd["base_channels"]
    enc = side == "encoder"
    depths = cd["encoder_depths"] if enc else cd["decoder_depths"]
    strides = cd["encoder_strides"] if enc else cd["ratios"]
    ls, lb = float(g("latent_scale").float()), float(g("latent_bias").float())
    P = lambda c: max(c, UE_VECTOR_SIZE)
    layers = []
    for i, depth in enumerate(depths):
        C = (base << i) if enc else (base << (n - i))
        if i == 0 and enc:
            w = g("codec.encoder.stem.weight").float()                       # [32, 1, 7]
            # PCM rows are 64 samples wide: input row r = x[64r - 6 .. 64r + 64) (70 samples in
            # K = 128), output row r = 64 time rows x P(C) channels.  Output (i, c) reads
            # samples i .. i + 6.  The host writes 50 x 128 values per frame instead of the
            # 3200 x 64 im2col (410 KB).
            nl = UE_VECTOR_SIZE
            B = torch.zeros(nl, P(C), 2 * nl)
            for q in range(nl):
                B[q, :C, q:q + 7] = w[:, 0, :]
            layers.append(dict(kind="pcm_stem", B=_b16(B.reshape(nl * P(C), 2 * nl)), Cp=P(C),
                               b=_b16(_padv(g("codec.encoder.stem.bias"), P(C)).repeat(nl))))
        elif i == 0:
            w = g("codec.decoder.stem.weight").float()                       # [2048, 64, 7]
            B = w.permute(0, 2, 1).reshape(C, -1) / ls
            b = g("codec.decoder.stem.bias").float() - lb * w.sum(dim=(1, 2))
            layers.append(dict(kind="latent_stem", B=_b16(B), b=_b16(b), init=lb * ls))
        elif enc:
            s, ci = strides[i - 1], C // 2
            wa, wb = ref.conv_down_split(g(f"codec.encoder.down.{i - 1}.weight").float(), s)
            pad = lambda m: F.pad(m.reshape(C, s, ci), (0, P(ci) - ci)).reshape(C, s * P(ci))
            layers.append(dict(kind="down", s=s, Wa=_maybe_fp4(pad(wa), thr, side), Wb=_maybe_fp4(pad(wb), thr, side),
                               b=_b16(g(f"codec.encoder.down.{i - 1}.bias"))))
        else:
            s, ci = strides[i - 1], C * 2
            cur, prev = ref.conv_up_split(g(f"codec.decoder.up.{i - 1}.weight").float(), s)
            pad = lambda m: F.pad(m.reshape(s, C, ci), (0, 0, 0, P(C) - C)).reshape(s * P(C), ci)
            bias = _padv(g(f"codec.decoder.up.{i - 1}.bias"), P(C)).repeat(s)
            layers.append(dict(kind="up", s=s, Wcur=_maybe_fp4(pad(cur), thr, side),
                               Wprev=_maybe_fp4(pad(prev), thr, side), b=_b16(bias)))
        for j in range(depth):
            p = f"codec.{side}.stages.{i}.{j}"
            gamma = g(p + ".gamma").float()
            k = math.sqrt(C / P(C))                                          # RMS over the padded row
            g1 = g(p + ".norm.weight").float() * k
            g2 = _padv(g(p + ".ffn_norm.weight"), P(C)) * k
            fg = _padv(g(p + ".ffn_gamma"), P(C))
            # layer gain AND the first norm's gain folded into the taps (the conv reads the
            # normalized rows, so tap . (g1 . u) = (tap . g1) . u)
            dw = g(p + ".conv.weight").float()[:, 0, :] * (gamma * g1)[:, None]      # [C, 7]
            w1 = F.pad(g(p + ".fc1.weight").float(), (0, P(C) - C))          # [4C, Cp]
            w2 = F.pad(g(p + ".fc2.weight").float(), (0, 0, 0, P(C) - C))    # [Cp, 4C]
            b2 = _padv(g(p + ".fc2.bias"), P(C))
            # bf16 fc layers take the second norm's gain (W1 columns) and the ffn gain (W2
            # rows, b2).  FP4 layers keep both explicit: folding would change the FP4 codes
            # the golden was quantized with, and those stages have 8 rows or fewer.
            fold = w1.numel() < thr and w2.numel() < thr
            if fold:
                w1, w2, b2 = w1 * g2[None, :], w2 * fg[:, None], b2 * fg
            layers.append(dict(
                kind="block", C=C, eps=eps * C / P(C),
                g2=None if fold else _b16(g2),
                taps=[_padv(dw[:, t], P(C)) for t in range(7)],
                cb=_padv(g(p + ".conv.bias").float() * gamma, P(C)),
                W1=_maybe_fp4(w1, thr, side), b1=_b16(g(p + ".fc1.bias")),
                W2=_maybe_fp4(w2, thr, side), b2=_b16(b2),
                fg=None if fold else fg))
    if enc:
        w = g("codec.encoder.head.weight").float()                           # [64, 2048, 7]
        layers.append(dict(kind="dense", taps=[_b16(w[:, :, t]) for t in range(7)],
                           b=_b16(g("codec.encoder.head.bias"))))
    else:
        w = g("codec.decoder.head.weight").float()                           # [1, 32, 7]
        # PCM out, 64 samples per row: output (r, l) = sample 64r + l reads context rows
        # 64r + l .. 64r + l + 6, so input row r is the 70-row window starting at context
        # row 64r (K = 70 x 64) and B[l] holds the 7 taps at rows l .. l + 6.  The 7 per-tap
        # matmuls produced 3200 x 64 values with one useful lane (410 KB read back).
        nl = UE_VECTOR_SIZE
        B = torch.zeros(nl, nl + 6, nl)
        for l in range(nl):
            B[l, l:l + 7, : w.shape[1]] = w[0].t()                           # [7, 32]
        layers.append(dict(kind="pcm_head", B=_b16(B.reshape(nl, (nl + 6) * nl)),
                           b=_b16(g("codec.decoder.head.bias").float().repeat(nl))))
    return layers


def _extract_stage_weights(checkpoint: str, cfg: dict) -> Dict:
    """Everything outside the 32 LM layers, in device layout: FP4 text head, audio
    projectors, flow head (with its constant conditioning folded), both codec stacks."""
    from safetensors import safe_open
    hd = cfg["head"]
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        g = f.get_tensor
        ls, lb = float(g("latent_scale").float()), float(g("latent_bias").float())
        out = {"latent_scale": ls, "latent_bias": lb}
        print("    text head (tied embedding -> FP4) ...", flush=True)
        out["lm_head"] = quantize_lm_head_fp4(g("lm.embed_tokens.weight"))

        for name, fold in (("model_audio_proj", False), ("user_audio_proj", True)):
            W1, b1 = g(name + ".fc1.weight").float(), g(name + ".fc1.bias").float()
            if fold:        # the user stream arrives as a RAW codec latent: fold (x + lb) * ls
                b1 = b1 + (lb * ls) * W1.sum(dim=1)
                W1 = W1 * ls
            out[name] = dict(W1=_b16(W1), b1=_b16(b1), gamma=_b16(g(name + ".norm.weight")),
                             W2=_b16(g(name + ".fc2.weight")), b2=_b16(g(name + ".fc2.bias")))

        print("    flow head ...", flush=True)
        # One sampling step at a fixed guidance scale: the four scalar embeddings are constants.
        emb = ref.HaruReference({k: g(k) for k in f.keys() if "_embed." in k and k.startswith("head.")},
                                cfg, device="cpu", dtype=torch.float32)
        one = lambda v: torch.full((1,), float(v), dtype=torch.float32)
        c0 = (emb._scalar_embed("t_embed", one(0.0)) + emb._scalar_embed("dt_embed", one(hd["interval_embed"]))
              + emb._scalar_embed("h_embed", one(1.0 / hd["num_steps"]))
              + emb._scalar_embed("omega_embed", one(1.0 - 1.0 / hd["guidance_scale"])))
        H = hd["hidden_size"]
        head = dict(c0=_b16(c0), cond=quantize_part_64(g("head.cond_proj.weight").float(), "flow"),
                    latent=_b16(g("head.latent_proj.weight")), layers=[],
                    final_ada=quantize_part_64(g("head.final.ada.weight").float(), "flow"),
                    # ada emits [shift, scale]: the +1 of (1 + scale) rides in as a bias
                    final_bias=_b16(torch.cat([torch.zeros(H), torch.ones(H)])),
                    ones=_b16(torch.ones(H)), final_proj=_b16(g("head.final.proj.weight")))
        for i in range(hd["num_layers"]):
            p = f"head.layers.{i}."
            head["layers"].append(dict(
                ada=quantize_part_64(g(p + "ada.weight").float(), "flow"),
                ada_bias=_b16(torch.cat([torch.zeros(H), torch.ones(H), torch.zeros(H)])),
                gamma=_b16(g(p + "norm.weight")),
                gate=quantize_part_64(g(p + "ffn.gate_proj.weight").float(), "flow"),
                up=quantize_part_64(g(p + "ffn.up_proj.weight").float(), "flow"),
                down=quantize_part_64(g(p + "ffn.down_proj.weight").float(), "flow")))
        out["head"] = head
        for side in ("encoder", "decoder"):
            print(f"    codec {side} ...", flush=True)
            out[side] = _codec_layers(g, cfg, side)
    return out


def load_or_build_stage_weights(checkpoint: str, cfg: dict) -> Dict:
    os.makedirs(BIN_DIR, exist_ok=True)
    tag = "" if LM_QUANT == "fp4" else f"_{LM_QUANT}"
    wbin, wmeta = BIN_DIR / f"stages{tag}.bin", BIN_DIR / f"stages{tag}.json"
    key = {"source_size": os.path.getsize(checkpoint), "guidance": cfg["head"]["guidance_scale"],
           "fp4_min": cfg["codec"]["fp4_min_elements"], "layout": 3}     # 3: 64-sample PCM rows in / out
    if tag:
        key["quant"] = LM_QUANT
    if wbin.exists() and wmeta.exists():
        with open(wmeta) as f:
            if json.load(f) == key:
                print(f"  Loading stage weights from {wbin} ...", flush=True)
                return torch.load(wbin, weights_only=False, map_location="cpu")
    print("  Preparing text head / projector / flow head / codec weights ...", flush=True)
    t0 = time.time()
    w = _extract_stage_weights(checkpoint, cfg)
    torch.save(w, wbin)
    with open(wmeta, "w") as f:
        json.dump(key, f)
    print(f"  Wrote {wbin} ({os.path.getsize(wbin) / (1 << 20):.0f} MB, {time.time()-t0:.1f}s).")
    return w


# ---------------------------------------------------------------------------
# device stages
# ---------------------------------------------------------------------------

class HaruStages:
    """Uploads the stage weights and compiles one program per stage.

    Fixed DRAM buffers (host-visible):
      PCM_COL [50, 128]    ENC in : rows of 64 samples + 6 of left context
      U_NOISE [64]        ENC in : codec sampling noise added to the latent mean
      USER_MEAN [64]      ENC out; USER_LAT [64] = USER_MEAN + U_NOISE (raw latent)
      TOK_EMB [H], M_LAT [64] (normalized), MASK_M [H], MASK_U [H]   EMBED in
      X [H]               EMBED out = the LM's input row
      HID [H]             LM out (final-normed hidden) = TEXT / FLOW in
      LOGITS [vocab]      TEXT out
      F_NOISE [64]        FLOW in; Z [64] FLOW out (normalized latent), copied to M_LAT
      PCM_OUT [50, 64]     DEC out (3200 samples)
    """

    def __init__(self, ue, w: Dict, cfg: dict, profile_prog: str = None):
        self.ue, self.cfg = ue, cfg
        self.checkpoints = {}
        self.H = ue.hidden_size
        self.V = cfg["lm"]["vocab_size"]
        self.T0 = cfg["model"]["frame_samples"]
        self.eps_proj = cfg["audio_proj"]["norm_eps"]
        self.eps_head = cfg["head"]["norm_eps"]
        H, N = self.H, UE_VECTOR_SIZE
        al = lambda elems: ue.allocate_tensor_dram(elems * BF16)
        # The three buffers the host fills at the start of every live frame are one
        # contiguous block, so they go down in ONE DMA write (a write costs ~0.6 ms
        # whatever its size): [PCM_COL 50 x 128 | U_NOISE 64 | TOK_EMB H].
        pcm_elems = (self.T0 // N) * 2 * N
        self.INBOX = al(pcm_elems + N + H + N)
        self.PCM_COL, self.U_NOISE = self.INBOX, self.INBOX + pcm_elems * BF16
        self.TOK_EMB = self.U_NOISE + N * BF16
        self.F_NOISE = self.TOK_EMB + H * BF16
        self.USER_MEAN, self.USER_LAT = al(N), al(N)
        self.M_LAT, self.MASK_M, self.MASK_U = al(N), al(H), al(H)
        self.LOGITS, self.Z = al(self.V), al(N)
        self.X, self.HID = ue._decoder_X_dram, ue._decoder_final_norm_dram
        self.arenas = [_Arena(ue, 3_200_000), _Arena(ue, 3_200_000)]
        self._arena_i = 0
        self.state_bufs = {"encoder": [], "decoder": []}       # (addr, elems, fill)
        self.prog = {}
        self.us = {}
        if ue._decode_sharder is not None:
            # Codec time rows are addressed by bytes (rows are >= one 128-byte line), so the
            # scheduler's 64-row block rule for row shards does not apply to them.
            ue._decode_sharder.scheduler.allow_unaligned_rows = True
        self.latent_scale, self.latent_bias = w["latent_scale"], w["latent_bias"]

        up = lambda t: _upload(ue, t)
        fp = self._fp
        W = lambda x, K, N, name: fp(x, K, N, name) if isinstance(x, tuple) else up(x)
        ffn = cfg["head"]["ffn_size"]
        self.lm_head = fp(w["lm_head"], H, self.V, "text_head")
        self.proj = {n: {k: up(v) for k, v in w[n].items()} for n in ("model_audio_proj", "user_audio_proj")}
        h = w["head"]
        self.head = dict(c0=up(h["c0"]), cond=fp(h["cond"], H, H, "flow_cond"), latent=up(h["latent"]),
                         final_ada=fp(h["final_ada"], H, 2 * H, "flow_final_ada"),
                         final_bias=up(h["final_bias"]),
                         ones=up(h["ones"]), final_proj=up(h["final_proj"]),
                         layers=[dict(ada=fp(l["ada"], H, 3 * H, f"flow{i}_ada"),
                                      ada_bias=up(l["ada_bias"]), gamma=up(l["gamma"]),
                                      gate=fp(l["gate"], H, ffn, f"flow{i}_gate"),
                                      up=fp(l["up"], H, ffn, f"flow{i}_up"),
                                      down=fp(l["down"], ffn, H, f"flow{i}_down"))
                                 for i, l in enumerate(h["layers"])])
        self.codec = {side: self._upload_codec(w[side], side, W, up) for side in ("encoder", "decoder")}

        for name, emit in (("enc", self._emit_enc), ("embed", self._emit_embed), ("text", self._emit_text),
                           ("flow", self._emit_flow), ("dec", self._emit_dec)):
            t0 = time.time()
            self.prog[name] = _compile_program(ue, emit, profile=(name == profile_prog))
            self.checkpoints[name] = list(ue._profile_checkpoints)
            print(f"    program {name:<5s}: {self.prog[name][1] / (1 << 20):6.2f} MB ({time.time()-t0:.1f}s)",
                  flush=True)
        if (profile_prog is None and getattr(ue, "_decoder_prog_addr", 0)
                and all(n in self.prog for n in ("enc", "embed", "text", "flow", "dec"))):
            t0 = time.time()
            self._compile_frame()
            print(f"    program frame: {self.prog['frame'][1] / (1 << 20):6.2f} MB ({time.time()-t0:.1f}s)",
                  flush=True)
        ones = torch.ones(H)
        _write(ue, self.MASK_M, ones)
        _write(ue, self.MASK_U, ones)
        self.reset_codec("encoder")
        self.reset_codec("decoder")

    def _compile_frame(self) -> None:
        """One program for a whole live frame: ENC -> EMBED -> LM -> TEXT -> FLOW -> DEC.
        Nothing the host computes is needed between the stages (the sampled token only
        feeds the NEXT frame), so a frame is one launch of the eight engines instead of
        six.  The LM section re-emits the decoder at exactly the addresses of the
        standalone LM program (same allocation sequence from the same base), so both
        programs share the state, the caches and the hidden-state buffer."""
        ue = self.ue
        x_addr, hid_addr = ue._decoder_X_dram, ue._decoder_final_norm_dram
        layer_out = dict(ue._layer_out_dram) if isinstance(ue._layer_out_dram, dict) else list(ue._layer_out_dram)
        keep = (self.PCM_OUT, getattr(self, "CAND", None))

        def emit():
            self._emit_enc()
            self._emit_embed()
            cur = ue._tensor_dram_addr
            ue._primitive_cache.clear()
            ue._rec_cache.clear()
            ue._attn_scratch.clear()                 # re-allocated in place, as in compile_decoder
            _forward_range(ue, torch.zeros(1, self.H), pos_start=0, zero_s=False)
            if (ue._decoder_X_dram, ue._decoder_final_norm_dram) != (x_addr, hid_addr) \
                    or ue._tensor_dram_addr > cur:
                raise RuntimeError("frame program: the LM section did not land on the LM's buffers")
            ue._tensor_dram_addr = cur
            self._emit_text()
            self._emit_flow()
            self._emit_dec()

        self.prog["frame"] = _compile_program(ue, emit)
        self.frame_io = dict(PCM_OUT=self.PCM_OUT, CAND=getattr(self, "CAND", None))
        self.PCM_OUT = keep[0]
        if keep[1] is not None:
            self.CAND = keep[1]
        ue._layer_out_dram = layer_out

    # ---- upload ------------------------------------------------------------

    def _fp(self, pair, K: int, N: int, name: str):
        """Upload an FP4 (scales, packed) pair; with --engines > 1 also register it with
        the LM's sharder so its M=1 matmuls are column-split across the engines."""
        addrs = _upload_fp4_pair(self.ue, pair)
        int8 = pair[1].numel() == K * N                  # 4-bit packs two elements per byte
        assert int8 or pair[1].numel() * 2 == K * N
        if int8:
            _IF8_WEIGHTS.add(addrs[1])
        dec = self.ue._decode_sharder
        if dec is not None and K <= user_dma_core.SCALE_BRAM_ELEMENTS:
            dec.add_weight(name, addrs[1], addrs[0], K, N, 1, 0,
                           data_type=TYPE.IF8 if int8 else TYPE.IF4)
        return addrs

    def _upload_codec(self, layers: list, side: str, W, up) -> list:
        ue, N = self.ue, UE_VECTOR_SIZE
        enc = side == "encoder"
        if getattr(self, "ZERO", None) is None:           # MAXPOOL zero row / X-line filler
            self.ZERO = up(torch.zeros(_GELU_NL * N))
        out, T, Cp = [], (self.T0 if enc else 1), N
        for li, L in enumerate(layers):
            tag = f"{side[:3]}{li}"
            d = dict(kind=L["kind"])
            if L["kind"] == "pcm_stem":
                d.update(B=up(L["B"]), b=up(L["b"]))
                Cp = L["Cp"]
            elif L["kind"] == "pcm_head":
                d.update(B=up(L["B"]), b=up(L["b"]), Ci=Cp, ext=self._state(side, (T + 6) * Cp, 0.0))
            elif L["kind"] == "latent_stem":
                Cp = L["B"].shape[0]
                d.update(B=up(L["B"]), b=up(L["b"]), ext=self._state(side, 7 * N, L["init"]))
            elif L["kind"] == "down":
                s = L["s"]
                No = L["b"].numel()
                d.update(s=s, Wa=W(L["Wa"], s * Cp, No, tag + "_a"), Wb=W(L["Wb"], s * Cp, No, tag + "_b"),
                         b=up(L["b"]), Ci=Cp, No=No,
                         ext=self._state(side, (T + s) * Cp, 0.0))
                T, Cp = T // s, No
            elif L["kind"] == "up":
                s = L["s"]
                Nw = L["b"].numel()                               # s * Cout_padded
                d.update(s=s, Wcur=W(L["Wcur"], Cp, Nw, tag + "_cur"), Wprev=W(L["Wprev"], Cp, Nw, tag + "_prev"),
                         b=up(L["b"]), Ci=Cp, Nw=Nw,
                         ext=self._state(side, (T + 1) * Cp, 0.0))
                T, Cp = T * s, Nw // s
            elif L["kind"] == "block":
                rows = max(1, min(T, _CONV_SLOT // Cp))
                tile = lambda v: up(v.reshape(1, Cp).repeat(rows, 1).reshape(-1))
                d.update(eps=L["eps"], rows=rows,
                         g2=None if L["g2"] is None else up(L["g2"]),
                         taps=[tile(t) for t in L["taps"]], cb=tile(L["cb"]),
                         fg=None if L["fg"] is None else tile(L["fg"]),
                         W1=W(L["W1"], Cp, L["b1"].numel(), tag + "_fc1"), b1=up(L["b1"]),
                         W2=W(L["W2"], L["b1"].numel(), Cp, tag + "_fc2"), b2=up(L["b2"]),
                         N1=L["b1"].numel(), ext=self._state(side, (T + 6) * Cp, 0.0))
            else:                                                 # dense k7 conv (codec heads)
                Co, Ci = L["taps"][0].shape
                d.update(taps=[up(t) for t in L["taps"]], b=up(L["b"]), Ci=Ci, Co=Co,
                         ext=self._state(side, (T + 6) * Ci, 0.0))
                Cp = Co
            d.update(T=T, Cp=Cp)                                   # shape AFTER this layer
            out.append(d)
        return out

    def _state(self, side: str, elems: int, fill: float) -> int:
        addr = self.ue.allocate_tensor_dram(elems * BF16)
        self.state_bufs[side].append((addr, elems, fill))
        return addr

    def reset_codec(self, side: str) -> None:
        """Zero (or constant-fill) every streaming context of one codec stack."""
        for addr, elems, fill in self.state_bufs[side]:
            _write(self.ue, addr, torch.full((elems,), float(fill)))

    def _arena(self) -> "_Arena":
        self._arena_i ^= 1
        a = self.arenas[self._arena_i]
        a.reset()
        return a

    # ---- codec emitters ------------------------------------------------------

    def _shard_rows(self, T: int, body) -> None:
        """Run body(engine, row0, rows) over T independent time rows.  With --engines > 1
        the rows are split evenly across the engines inside one sharded region (each engine
        emits the same ops on its own row slice of the shared buffers, own SRAM), and the
        region joins before returning.  One engine, or too few rows: the primary does all."""
        dec = self.ue._decode_sharder
        if dec is None or T < 2 * dec.scheduler.num_engines:
            body(self.ue, 0, T)
            return
        dec.scheduler.sharded_region(T, lambda ctx: body(ctx.unsafe_ue, ctx.row_offset, ctx.rows))

    def _few_rows(self, T: int, *widths) -> bool:
        """True when a bf16 matmul over T rows should be split by output columns: more than
        one engine, fewer than 16 rows each (the engine would mostly be streaming the weight),
        and every output width gives each engine at least one 64-column block."""
        dec = self.ue._decode_sharder
        if dec is None or not _COL_SPLIT:
            return False
        ne = dec.scheduler.num_engines
        return T // ne < 16 and all(w // UE_VECTOR_SIZE >= ne for w in widths)

    def _shard_cols(self, N: int, body) -> None:
        """Run body(engine, col0, cols) over the N output columns of a matmul, split across
        the engines in whole 64-column blocks inside one column-sharded region (joined)."""
        self.ue._decode_sharder.scheduler.col_sharded_region(
            N, lambda ctx: body(ctx.unsafe_ue, ctx.col_offset, ctx.cols) if ctx.cols else None)

    def _dwconv(self, e, d: dict, X: int, Y: int, row0: int, rows: int, Cp: int) -> None:
        """Y = X + bias + sum_k tap_k * EXT[rows k .. k+T) over rows [row0, row0+rows):
        depthwise causal k7 conv with the block's residual.  The chunk's EXT rows (its own
        plus the 6 before) are loaded ONCE and stay in URAM_A; each tap multiplies a
        row-shifted view of them (acc in URAM_A, tap tile and products in URAM_B)."""
        RB = Cp * BF16
        for c0 in range(0, rows, d["rows"]):
            r = row0 + c0
            nr = min(d["rows"], rows - c0)
            n = nr * Cp
            A0, A1 = 0, (nr + 6) * RB
            B0, B1 = 0x80000, 0x80000 + n * BF16
            assert A1 + n * BF16 <= 0x80000 and 2 * n * BF16 <= 0x80000
            e.accelerator_memory_to_sram(d["ext"] + r * RB, A0, (nr + 6) * Cp)
            e.accelerator_memory_to_sram(d["cb"], A1, n)                      # acc = bias
            for k in range(7):
                e.accelerator_memory_to_sram(d["taps"][k], B0, n)
                e.eltwise_mul_core(A0 + k * RB, B0, B1, n)
                e.eltwise_add_core(A1, B1, A1, n)
            e.accelerator_memory_to_sram(X + r * RB, B0, n)                   # residual
            e.eltwise_add_core(A1, B0, A1, n)
            e.sram_to_accelerator_memory(A1, Y + r * RB, n)

    def _block(self, d: dict, X: int, T: int, Cp: int) -> int:
        ue, ar = self.ue, self._arena()
        n, N1 = T * Cp, d["N1"]
        tile, RB, FB = d["rows"] * Cp, Cp * BF16, N1 * BF16
        tail = ue._build_eps_tail(Cp, d["eps"])
        fp4 = isinstance(d["W1"], tuple) or isinstance(d["W2"], tuple)
        fused = (_FUSE_FFN and _GELU_MODE == "exp" and _RMS_BATCH and not fp4 and d["g2"] is None
                 and d["fg"] is None and _ffn_round_rows(Cp, N1) > 0)
        Y, OUT = ar.alloc(n), ar.alloc(n)
        if not fused:
            NORM2, F2 = ar.alloc(n), ar.alloc(n)
            F1, G = ar.alloc(T * N1), ar.alloc(T * N1)
            if _GELU_MODE == "tanh":
                U, S, ident = ar.alloc(T * N1), ar.alloc(T * N1), ue._identity_dram_addr

        def cp(e, op):                       # profile HALTs: single-engine compile only
            if e is ue:
                ue._profile_checkpoint(f"C{Cp}x{T}_{op}")

        def norm_in(e, r0, rows):            # row-independent; writes this engine's EXT rows directly
            _rms_rows(e, rows, Cp, X + r0 * RB, d["ext"] + (6 + r0) * RB, None, tail)
            cp(e, "rms")

        def pre(e, r0, rows):                # reads EXT rows written by other engines: needs the join above
            self._dwconv(e, d, X, Y, r0, rows, Cp)
            cp(e, "dwconv")
            if fused:
                _ffn_fused(e, d, Y + r0 * RB, OUT + r0 * RB, rows, Cp, tail, self.ZERO)
                cp(e, "ffn")
                return
            _rms_rows(e, rows, Cp, Y + r0 * RB, NORM2 + r0 * RB, d["g2"], tail)
            cp(e, "rms")

        def gelu(e, r0, rows):
            if _GELU_MODE == "tanh":
                _gelu_tanh(e, F1 + r0 * FB, G + r0 * FB, rows * N1, U + r0 * FB, S + r0 * FB, ident)
            else:
                _gelu(e, F1 + r0 * FB, G + r0 * FB, rows * N1, self.ZERO)
            cp(e, "gelu")

        def post(e, r0, rows):
            if d["fg"] is not None:          # FP4 stages: explicit ffn gain
                _elt(e, F2 + r0 * RB, d["fg"], F2 + r0 * RB, rows * Cp, "mul", b_tile=tile)
            _elt(e, Y + r0 * RB, F2 + r0 * RB, OUT + r0 * RB, rows * Cp, "add")
            cp(e, "gain_residual")

        def body(e, r0, rows):
            lin = _linear if e is ue else _mm     # FP4 GEMVs exist on the primary only
            pre(e, r0, rows)
            if fused:
                return
            lin(e, rows, Cp, N1, NORM2 + r0 * RB, d["W1"], F1 + r0 * FB, bias=d["b1"])
            cp(e, "fc1")
            gelu(e, r0, rows)
            lin(e, rows, N1, Cp, G + r0 * FB, d["W2"], F2 + r0 * RB, bias=d["b2"])
            cp(e, "fc2")
            post(e, r0, rows)

        if fp4:
            norm_in(ue, 0, T)                # FP4 stages (1024 / 2048 channels): column-sharded GEMVs
            body(ue, 0, T)
        elif not fused and self._few_rows(T, N1, Cp):
            # few rows, big bf16 weights (512 channels x 40 rows): rows for the conv / norm, COLUMNS
            # for fc1 / fc2 so an engine streams 1/n of each weight instead of all of it
            self._shard_rows(T, norm_in)
            self._shard_rows(T, pre)
            self._shard_cols(N1, lambda e, c0, cols: _mm_cols(e, T, Cp, N1, NORM2, d["W1"], F1, c0, cols, bias=d["b1"]))
            gelu(ue, 0, T)
            self._shard_cols(Cp, lambda e, c0, cols: _mm_cols(e, T, N1, Cp, G, d["W2"], F2, c0, cols, bias=d["b2"]))
            post(ue, 0, T)
        else:
            self._shard_rows(T, norm_in)
            self._shard_rows(T, body)
        _copy(ue, d["ext"] + T * RB, d["ext"], 6 * Cp)                        # keep the last 6 rows
        return OUT

    def _dense(self, d: dict, X: int, T: int) -> int:
        """Dense causal k7 conv as 7 per-tap matmuls over shifted row windows (output
        rows are independent, so they are row-sharded like the blocks)."""
        ue, ar = self.ue, self._arena()
        Ci, Co = d["Ci"], d["Co"]
        _copy(ue, X, d["ext"] + 6 * Ci * BF16, T * Ci)
        ACC, P = ar.alloc(T * Co), ar.alloc(T * Co)

        def body(e, r0, rows):
            a, p = ACC + r0 * Co * BF16, P + r0 * Co * BF16
            _mm(e, rows, Ci, Co, d["ext"] + r0 * Ci * BF16, d["taps"][0], a, bias=d["b"])
            for k in range(1, 7):
                _mm(e, rows, Ci, Co, d["ext"] + (r0 + k) * Ci * BF16, d["taps"][k], p)
                _elt(e, a, p, a, rows * Co, "add")

        self._shard_rows(T, body)
        _copy(ue, d["ext"] + T * Ci * BF16, d["ext"], 6 * Ci)
        return ACC

    def _stack(self, side: str, X: int, T: int) -> int:
        ue, Cp = self.ue, UE_VECTOR_SIZE
        for d in self.codec[side]:
            kind = d["kind"]
            if kind == "pcm_stem":
                OUT = self._arena().alloc(T * d["Cp"])
                n, R = UE_VECTOR_SIZE, T // UE_VECTOR_SIZE                    # R rows of 64 samples
                self._shard_rows(R, lambda e, r0, rows, d=d, X=X, OUT=OUT, n=n: _mm(
                    e, rows, 2 * n, n * d["Cp"], X + r0 * 2 * n * BF16, d["B"],
                    OUT + r0 * n * d["Cp"] * BF16, bias=d["b"]))
            elif kind == "pcm_head":
                n, Ci, R = UE_VECTOR_SIZE, d["Ci"], T // UE_VECTOR_SIZE
                _copy(ue, X, d["ext"] + 6 * Ci * BF16, T * Ci)
                OUT = self._arena().alloc(T)

                def head(e, r0, rows, d=d, OUT=OUT, n=n, Ci=Ci):
                    for r in range(r0, r0 + rows):                           # windows overlap: one row each
                        _mm(e, 1, (n + 6) * Ci, n, d["ext"] + r * n * Ci * BF16, d["B"],
                            OUT + r * n * BF16, bias=d["b"])
                self._shard_rows(R, head)
                _copy(ue, d["ext"] + T * Ci * BF16, d["ext"], 6 * Ci)
            elif kind == "latent_stem":
                _copy(ue, X, d["ext"] + 6 * UE_VECTOR_SIZE * BF16, UE_VECTOR_SIZE)
                OUT = self._arena().alloc(d["Cp"])
                _mm(ue, 1, 7 * UE_VECTOR_SIZE, d["Cp"], d["ext"], d["B"], OUT, bias=d["b"])
                _copy(ue, d["ext"] + UE_VECTOR_SIZE * BF16, d["ext"], 6 * UE_VECTOR_SIZE)
            elif kind == "down":
                ar, s, Ci, No = self._arena(), d["s"], d["Ci"], d["No"]
                M, K = T // s, s * Ci
                _copy(ue, X, d["ext"] + K * BF16, T * Ci)
                O1, O2, OUT = ar.alloc(M * No), ar.alloc(M * No), ar.alloc(M * No)

                def conv(e, r0, rows, d=d, K=K, No=No, O1=O1, O2=O2, OUT=OUT):
                    lin = _linear if e is ue else _mm
                    o = r0 * No * BF16
                    lin(e, rows, K, No, d["ext"] + r0 * K * BF16, d["Wa"], O1 + o)
                    lin(e, rows, K, No, d["ext"] + (r0 + 1) * K * BF16, d["Wb"], O2 + o, bias=d["b"])
                    _elt(e, O1 + o, O2 + o, OUT + o, rows * No, "add")

                if isinstance(d["Wa"], tuple):
                    conv(ue, 0, M)                 # FP4: column-sharded GEMVs on the primary
                elif self._few_rows(M, No):        # few output rows: split the bf16 weights by columns
                    def conv_cols(e, c0, cols, d=d, M=M, K=K, No=No, O1=O1, O2=O2):
                        _mm_cols(e, M, K, No, d["ext"], d["Wa"], O1, c0, cols)
                        _mm_cols(e, M, K, No, d["ext"] + K * BF16, d["Wb"], O2, c0, cols, bias=d["b"])
                    self._shard_cols(No, conv_cols)
                    _elt(ue, O1, O2, OUT, M * No, "add")
                else:
                    self._shard_rows(M, conv)
                _copy(ue, d["ext"] + T * Ci * BF16, d["ext"], K)              # last s rows
            elif kind == "up":
                ar, Ci, Nw = self._arena(), d["Ci"], d["Nw"]
                _copy(ue, X, d["ext"] + Ci * BF16, T * Ci)
                O1, O2, OUT = ar.alloc(T * Nw), ar.alloc(T * Nw), ar.alloc(T * Nw)

                def convt(e, r0, rows, d=d, Ci=Ci, Nw=Nw, O1=O1, O2=O2, OUT=OUT):
                    lin = _linear if e is ue else _mm
                    o = r0 * Nw * BF16
                    lin(e, rows, Ci, Nw, d["ext"] + r0 * Ci * BF16, d["Wprev"], O1 + o)          # rows t-1
                    lin(e, rows, Ci, Nw, d["ext"] + (r0 + 1) * Ci * BF16, d["Wcur"], O2 + o, bias=d["b"])
                    _elt(e, O1 + o, O2 + o, OUT + o, rows * Nw, "add")

                if isinstance(d["Wcur"], tuple):
                    convt(ue, 0, T)
                elif self._few_rows(T, Nw):
                    def convt_cols(e, c0, cols, d=d, T=T, Ci=Ci, Nw=Nw, O1=O1, O2=O2):
                        _mm_cols(e, T, Ci, Nw, d["ext"], d["Wprev"], O1, c0, cols)
                        _mm_cols(e, T, Ci, Nw, d["ext"] + Ci * BF16, d["Wcur"], O2, c0, cols, bias=d["b"])
                    self._shard_cols(Nw, convt_cols)
                    _elt(ue, O1, O2, OUT, T * Nw, "add")
                else:
                    self._shard_rows(T, convt)
                _copy(ue, d["ext"] + T * Ci * BF16, d["ext"], Ci)             # last input row
            elif kind == "block":
                OUT = self._block(d, X, T, Cp)
            else:
                OUT = self._dense(d, X, T)
            if kind != "block":
                ue._profile_checkpoint(f"C{d['Cp']}x{d['T']}_{kind}")
            X, T, Cp = OUT, d["T"], d["Cp"]
        return X

    def _emit_enc(self) -> None:
        mean = self._stack("encoder", self.PCM_COL, self.T0)
        _copy(self.ue, mean, self.USER_MEAN, UE_VECTOR_SIZE)
        _elt(self.ue, self.USER_MEAN, self.U_NOISE, self.USER_LAT, UE_VECTOR_SIZE, "add")

    def _emit_dec(self) -> None:
        self.PCM_OUT = self._stack("decoder", self.Z, 1)

    # ---- embedding sum, text head, flow head ---------------------------------

    def _emit_embed(self) -> None:
        """X = TOK_EMB + mask_m * proj_m(M_LAT) + mask_u * proj_u(USER_LAT)."""
        ue, H, N = self.ue, self.H, UE_VECTOR_SIZE
        al = lambda: ue.allocate_tensor_dram(H * BF16)
        acc = self.TOK_EMB
        for name, lat, mask in (("model_audio_proj", self.M_LAT, self.MASK_M),
                                ("user_audio_proj", self.USER_LAT, self.MASK_U)):
            p = self.proj[name]
            T1, T2, T3, T4, T5 = al(), al(), al(), al(), al()
            _mm(ue, 1, N, H, lat, p["W1"], T1, bias=p["b1"])
            _rms(ue, 1, H, T1, T2, p["gamma"], self.eps_proj)
            if ue._decode_sharder is not None and _COL_SPLIT:
                # one row against a 13 MB bf16 matrix is bound by the weight stream:
                # each engine streams only its own output columns
                self._shard_cols(H, lambda e, c0, cols, p=p, T2=T2, T3=T3: _mm_cols(
                    e, 1, H, H, T2, p["W2"], T3, c0, cols, bias=p["b2"]))
            else:
                _mm(ue, 1, H, H, T2, p["W2"], T3, bias=p["b2"])
            _elt(ue, T3, mask, T4, H, "mul")
            _elt(ue, acc, T4, T5, H, "add")
            acc = T5
        _copy(ue, acc, self.X, H)

    def _emit_text(self) -> None:
        _mm_fp4(self.ue, self.H, self.V, self.HID, self.lm_head, self.LOGITS)
        # Candidate map for the host's re-rank: CAND[j] = max of the logits at token ids
        # j, j + 51200, j + 102400, ...  (per-lane max of 800-line blocks, the codec GELU's
        # MAXPOOL geometry).  The host reads 102 KB of maxima instead of 497 KB of logits
        # (C2H runs at ~135 MB/s: 3.7 ms per frame for the full logits), takes the best
        # slots and recomputes those tokens' logits exactly.
        ue, NL, n = self.ue, _GELU_NL, UE_VECTOR_SIZE
        if not hasattr(self, "ZERO"):
            return
        lines = self.V // n
        self.CAND = ue.allocate_tensor_dram(NL * n * BF16)
        self.cand_stride = NL * n

        def load(k, slot):
            have = min(NL, lines - k * NL)
            if have < NL:                                    # short last block: zeros behind it
                ue.accelerator_memory_to_sram(self.ZERO, _sa(slot * NL), NL * n)
            ue.accelerator_memory_to_sram(self.LOGITS + k * NL * n * BF16, _sa(slot * NL), have * n)

        acc = 0
        load(0, 0)
        for k in range(1, -(-lines // NL)):
            load(k, acc + 1)
            out = 2 - acc                                    # slots: acc, acc + 1 -> the free one
            ue.start_queue_for_maxpool2d_operation(
                act_sram_start_addr=_sa(acc * NL), output_sram_wb_addr=_sa(out * NL),
                kernel_w=1, kernel_h=2, out_w=NL, out_h=1, w_pad=NL, stride_s=1)
            acc = out
        ue.sram_to_accelerator_memory(_sa(acc * NL), self.CAND, NL * n)

    def _emit_flow(self) -> None:
        """One MeanFlow step: Z = F_NOISE + velocity(F_NOISE | HID); then M_LAT <- Z."""
        ue, H, N, hd = self.ue, self.H, UE_VECTOR_SIZE, self.head
        ffn = self.cfg["head"]["ffn_size"]
        al = lambda elems=H: ue.allocate_tensor_dram(elems * BF16)
        C = al()
        _mm_fp4(ue, H, H, self.HID, hd["cond"], C, bias=hd["c0"], silu_enable=True)
        x = al()
        _mm(ue, 1, N, H, self.F_NOISE, hd["latent"], x)

        def modulated(xin, ada, shift_off, scale_off, gamma):
            """rms(x) * gamma * (1 + scale) + shift, with (1 + scale) already in `ada`."""
            n, u1, u2 = al(), al(), al()
            _rms(ue, 1, H, xin, n, gamma, self.eps_head)
            _elt(ue, n, ada + scale_off * H * BF16, u1, H, "mul")
            _elt(ue, u1, ada + shift_off * H * BF16, u2, H, "add")
            return u2

        for L in hd["layers"]:
            ada = al(3 * H)                                   # [shift, 1 + scale, gate]
            _mm_fp4(ue, H, 3 * H, C, L["ada"], ada, bias=L["ada_bias"])
            u = modulated(x, ada, 0, 1, L["gamma"])
            g, p, m, dn, dg, xn = al(ffn), al(ffn), al(ffn), al(), al(), al()
            _mm_fp4(ue, H, ffn, u, L["gate"], g, silu_enable=True)
            _mm_fp4(ue, H, ffn, u, L["up"], p)
            _elt(ue, g, p, m, ffn, "mul")
            _mm_fp4(ue, ffn, H, m, L["down"], dn)
            _elt(ue, dn, ada + 2 * H * BF16, dg, H, "mul")
            _elt(ue, x, dg, xn, H, "add")
            x = xn
        ada = al(2 * H)                                       # [shift, 1 + scale]
        _mm_fp4(ue, H, 2 * H, C, hd["final_ada"], ada, bias=hd["final_bias"])
        u = modulated(x, ada, 0, 1, hd["ones"])
        v = al(N)
        _mm(ue, 1, H, N, u, hd["final_proj"], v)
        _elt(ue, self.F_NOISE, v, self.Z, N, "add")
        _copy(ue, self.Z, self.M_LAT, N)

    # ---- host-side stage runners ----------------------------------------------

    def run(self, name: str) -> None:
        addr, _, workers = self.prog[name]
        self.us[name] = _run_program(self.ue, addr, workers)

    def pcm_col(self, frame: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
        """One user frame as [T0 / 64, 128]: row r = x[64r - 6 .. 64r + 64) (tail = the previous
        6 samples), zero-padded to 128."""
        n = UE_VECTOR_SIZE
        x = torch.cat([tail.float(), frame.float()])
        col = torch.zeros(self.T0 // n, 2 * n)
        col[:, :n + 6] = x.unfold(0, n + 6, n)
        return col


# ---------------------------------------------------------------------------
# per-stage golden checks (teacher-forced: every stage gets the golden's inputs)
# ---------------------------------------------------------------------------

def _report(name: str, want: torch.Tensor, got: torch.Tensor, threshold: float, results: list) -> None:
    finite = bool(torch.isfinite(got).all())
    snr = ref.snr_db(want, got) if finite else float("-inf")
    cos = ref.cos_sim(want, got) if finite else float("nan")
    results.append(snr)
    flag = "ok" if snr >= threshold else ("NaN/inf" if not finite else "LOW")
    print(f"  {name:<26s} SNR {snr:7.1f} dB  cos {cos:.6f}  {flag}", flush=True)


def run_stage_golden(st: "HaruStages", golden, embed_w: torch.Tensor, stages: set,
                     threshold: float, frames: int) -> bool:
    """Run each non-LM stage on the golden's own inputs and compare its output.
    ENC and DEC are streaming, so they replay every frame in order from a reset state."""
    ue, N, T0 = st.ue, UE_VECTOR_SIZE, st.T0
    for flag in ("head_quant", "codec_quant"):
        if flag in golden.files and str(golden[flag]) != "fp4":
            print(f"  [warn] golden {flag}={golden[flag]}: dump it with --device-exact, or the SNR "
                  "below includes quantization / GELU-form differences.")
    g = lambda k: torch.from_numpy(golden[k]).float()
    ok = True
    n_live = golden["lm_in"].shape[0] if "lm_in" in golden.files else 0
    us = lambda name: f"{st.us[name] / 1000.0:.1f} ms"
    dev_out = {}          # streaming-stage outputs, saved for offline comparison

    if "enc" in stages and n_live:
        print("  --- ENC: user PCM frame -> latent mean (streaming) ---")
        res, pcm, mean, lat = [], g("user_pcm"), g("user_mean"), g("user_latent")
        # Near-silent input makes the bf16 encoder ill-conditioned (RMSNorm amplifies rounding
        # noise): the golden itself is then only ~10 dB from its float32 oracle.  Such frames
        # are reported but not gated; a frame counts as conditioned when the golden agrees with
        # the oracle to threshold + 10 dB.
        oracle = g("user_mean_fp32") if "user_mean_fp32" in golden.files else None
        loose = 0
        st.reset_codec("encoder")
        tail = torch.zeros(6)
        for t in range(n_live):
            frame = pcm[t * T0:(t + 1) * T0]
            _write(ue, st.PCM_COL, st.pcm_col(frame, tail))
            _write(ue, st.U_NOISE, lat[t] - mean[t])
            tail = frame[-6:]
            st.run("enc")
            got = _read(ue, st.USER_MEAN, (N,))
            dev_out.setdefault("enc_mean", []).append(got)
            if oracle is not None and ref.snr_db(oracle[t], mean[t]) < threshold + 10.0:
                loose += 1
                print(f"  enc frame {t:<15d} ill-conditioned (near-silent input): golden vs fp32 oracle "
                      f"{ref.snr_db(oracle[t], mean[t]):.1f} dB, device vs oracle {ref.snr_db(oracle[t], got):.1f} dB "
                      "- not gated")
            elif t < frames or t == n_live - 1 or ref.snr_db(mean[t], got) < threshold:
                _report(f"enc frame {t}", mean[t], got, threshold, res)
            else:
                res.append(ref.snr_db(mean[t], got))
        print(f"  enc: min {min(res):.1f} dB over {len(res)} gated frames ({loose} ill-conditioned), "
              f"device {us('enc')}/frame")
        ok = ok and min(res) >= threshold

    if "embed" in stages and n_live:
        print("  --- EMBED: token embedding + both audio projectors -> LM input ---")
        res, toks, z, lat, want = [], golden["token_ids"], g("latent_norm"), g("user_latent"), g("lm_in")
        for t in range(min(frames, n_live)):
            _write(ue, st.TOK_EMB, embed_w[int(toks[t])].float())
            _write(ue, st.M_LAT, z[t])
            _write(ue, st.USER_LAT, lat[t])
            st.run("embed")
            _report(f"embed frame {t}", want[t], _read(ue, st.X, (st.H,)), threshold, res)
        print(f"  embed: device {us('embed')}/frame")
        ok = ok and min(res) >= threshold

    hidden = g("hidden")
    if "text" in stages and "logits" in golden.files:
        print("  --- TEXT: hidden -> tied-embedding logits (FP4 on device vs bf16 golden) ---")
        res, want = [], g("logits")
        for t in range(min(frames, want.shape[0])):
            _write(ue, st.HID, hidden[t])
            st.run("text")
            got = _read(ue, st.LOGITS, (st.V,))
            _report(f"text frame {t}", want[t], got, threshold, res)
            top = lambda x: set(torch.topk(x, 25).indices.tolist())
            print(f"      argmax {'same' if int(got.argmax()) == int(want[t].argmax()) else 'DIFFERENT'}, "
                  f"top-25 overlap {len(top(got) & top(want[t]))}/25")
        print(f"  text: device {us('text')}/frame")
        ok = ok and min(res) >= threshold

    if "flow" in stages:
        print("  --- FLOW: hidden + noise -> normalized audio latent ---")
        res, noise, want = [], g("noise"), g("latent_norm")
        for t in range(min(frames, hidden.shape[0])):
            _write(ue, st.HID, hidden[t])
            _write(ue, st.F_NOISE, noise[t])
            st.run("flow")
            _report(f"flow frame {t}", want[t], _read(ue, st.Z, (N,)), threshold, res)
        print(f"  flow: device {us('flow')}/frame")
        ok = ok and min(res) >= threshold

    if "dec" in stages:
        print("  --- DEC: normalized latent -> PCM frame (streaming) ---")
        res, z, pcm = [], g("latent_norm"), g("reply_pcm")
        # Same rule as the LM: with the float32 oracle, a frame passes when the device is no
        # further from the oracle than the bf16 golden is (6 dB slack) or clears the threshold.
        oracle = g("reply_pcm_fp32") if "reply_pcm_fp32" in golden.files else None
        dec_fail = 0
        st.reset_codec("decoder")
        for t in range(z.shape[0]):
            _write(ue, st.Z, z[t])
            st.run("dec")
            got = _read(ue, st.PCM_OUT, (T0,))
            dev_out.setdefault("dec_pcm", []).append(got)
            want = pcm[t * T0:(t + 1) * T0]
            s = ref.snr_db(want, got) if torch.isfinite(got).all() else float("-inf")
            res.append(s)
            good, note = s >= threshold, ""
            if oracle is not None and s > float("-inf"):
                o = oracle[t * T0:(t + 1) * T0]
                d, gd = ref.snr_db(o, got), ref.snr_db(o, want)
                good = good or d >= gd - 6.0
                note = f"  | vs fp32: device {d:5.1f}, bf16 golden {gd:5.1f}"
            dec_fail += not good
            if t < frames or t == z.shape[0] - 1 or s < threshold:
                print(f"  dec frame {t:<17d} SNR {s:7.1f} dB{note}  {'ok' if good else 'LOW'}", flush=True)
        print(f"  dec: min {min(res):.1f} dB vs bf16 golden over {len(res)} frames, {dec_fail} failing, "
              f"device {us('dec')}/frame")
        ok = ok and dec_fail == 0
    if dev_out:
        np.savez(BIN_DIR / "device_stages.npz", **{k: torch.stack(v).numpy() for k, v in dev_out.items()})
    return ok


# ---------------------------------------------------------------------------
# full-device duplex session
# ---------------------------------------------------------------------------

class DeviceSession:
    """The whole model on the accelerator.  The host keeps what is not model
    arithmetic: the embedding-table row lookup, noise draws, text sampling (DRY,
    top-k, the float32 PAD/EOP pair), im2col of the incoming PCM, and audio I/O."""

    def __init__(self, st: HaruStages, embed_w: torch.Tensor, tokenizer, cfg: dict, args,
                 host_text_head: bool = False):
        self.st, self.ue, self.E, self.cfg = st, st.ue, embed_w, cfg
        m, sp = cfg["model"], cfg["sampling"]
        self.pad, self.eop, self.eos = m["pad_token_id"], m["eop_token_id"], m["eos_token_id"]
        self.silent = {self.pad, self.eop}
        self.banned = sorted(self.silent | {self.eos})
        self.stream_ids = torch.tensor([self.pad, self.eop])
        self.temperature, self.top_k, self.top_p = args.temperature, args.top_k, sp["top_p"]
        self.dry = ref.DryState(sp["dry"], set(self.banned))
        self.detok = ref.StreamDetokenizer(tokenizer, self.silent)
        self.tokenizer = tokenizer
        self.gen = torch.Generator().manual_seed(args.seed)
        self.noise_std = cfg["codec"]["latent_std"] / cfg["codec"]["sample_noise_div"]
        self.host_text_head = host_text_head
        self.rerank = int(getattr(args, "text_rerank", 0))
        self.ls, self.lb = st.latent_scale, st.latent_bias
        self.us = {k: [] for k in ("enc", "embed", "lm", "text", "flow", "dec")}
        self.force_text = 0
        self.prompt_length = 0

    def _run(self, name: str) -> None:
        self.st.run(name)
        self.us[name].append(self.st.us[name])

    def _lm(self) -> torch.Tensor:
        hidden = self.ue.run_position(None)            # X was written by the EMBED program
        self.us["lm"].append(self.ue._step_hw_latency_us)
        return hidden

    def _encode_clip(self, pcm: torch.Tensor) -> torch.Tensor:
        """Whole clip -> latent means [frames, 64], from zero codec state (frame by frame)."""
        st, T0 = self.st, self.st.T0
        st.reset_codec("encoder")
        pcm = torch.cat([pcm.float(), torch.zeros((-len(pcm)) % T0)])
        tail, means = torch.zeros(6), []
        _write(self.ue, st.U_NOISE, torch.zeros(UE_VECTOR_SIZE))
        for i in range(0, len(pcm), T0):
            frame = pcm[i:i + T0]
            _write(self.ue, st.PCM_COL, st.pcm_col(frame, tail))
            tail = frame[-6:]
            self._run("enc")
            means.append(_read(self.ue, st.USER_MEAN, (UE_VECTOR_SIZE,)))
        st.reset_codec("encoder")
        return torch.stack(means)

    def _sample_latent(self, mean: torch.Tensor) -> torch.Tensor:
        scale = torch.randn(1, 1, 1, generator=self.gen)
        noise = torch.randn(1, mean.shape[0], mean.shape[1], generator=self.gen)
        return mean + (scale * self.noise_std * noise)[0]

    def start(self, system_prompt: str, reference, speak_first: bool):
        """Prompt (system card, then the voice reference on the model stream) -> frame 0."""
        st, ue, D = self.st, self.ue, UE_VECTOR_SIZE
        card = []
        if system_prompt:
            card = self.tokenizer.encode(f"<|im_start|>system\n{system_prompt}<|im_end|>\n",
                                         add_special_tokens=False).ids
        ref_lat = None
        if reference is not None and len(reference):
            ref_lat = self._sample_latent(self._encode_clip(reference))
        n_ref = 0 if ref_lat is None else ref_lat.shape[0]
        grid = [self.pad, self.eop] if speak_first else []
        if not card and not n_ref and not grid:
            grid = [self.pad]
        tokens = card + ([self.pad] * (n_ref - 1) + [self.eop] if n_ref else []) + grid
        n, n_card, n_grid = len(tokens), len(card), len(grid)
        silence = tone = None
        if n_grid:
            silence = self._encode_clip(torch.zeros(16 * st.T0))[-1]
            tone = silence
            whole = 0 if reference is None else len(reference) // st.T0
            if ref_lat is not None and whole:
                energy = reference[: whole * st.T0].reshape(whole, -1).square().mean(dim=1)
                tone = ref_lat[int(energy.argmin())]
        self.force_text = 1 if speak_first else 0
        self.ue.reset_state()
        st.reset_codec("decoder")
        zeros_h, ones_h = torch.zeros(st.H), torch.ones(st.H)
        hidden = None
        for i in range(n):
            raw_m = ref_lat[i - n_card] if n_card <= i < n_card + n_ref else (tone if i >= n - n_grid else None)
            raw_u = silence if i >= n - n_grid else None
            _write(ue, st.TOK_EMB, self.E[tokens[i]].float())
            _write(ue, st.M_LAT, torch.zeros(D) if raw_m is None else (raw_m + self.lb) * self.ls)
            _write(ue, st.USER_LAT, torch.zeros(D) if raw_u is None else raw_u)
            _write(ue, st.MASK_M, ones_h if i >= n_card else zeros_h)
            _write(ue, st.MASK_U, ones_h if i >= n - n_grid else zeros_h)
            self._run("embed")
            hidden = self._lm()
        _write(ue, st.MASK_M, ones_h)
        _write(ue, st.MASK_U, ones_h)
        self.prompt_length = n
        return self._emit(hidden)

    def step(self, frame: torch.Tensor, tail: torch.Tensor):
        """One user frame in -> the next model frame out."""
        st, ue = self.st, self.ue
        scale = torch.randn(1, 1, 1, generator=self.gen)
        noise = torch.randn(1, 1, UE_VECTOR_SIZE, generator=self.gen)
        inbox = [st.pcm_col(frame, tail).reshape(-1), (scale * self.noise_std * noise).reshape(-1),
                 self.E[self.token].float()]
        if "frame" in st.prog and not self.host_text_head and self.rerank:
            return self._step_frame(inbox)
        _write(ue, st.INBOX, torch.cat(inbox))
        self._run("enc")                               # USER_LAT = mean + noise
        self._run("embed")                             # M_LAT still holds the last flow output
        return self._emit(self._lm())

    def _step_frame(self, inbox: list):
        """A live frame as ONE device program (HaruStages._compile_frame).  The flow noise
        is drawn before the token is sampled (it has to be on the device first), which is
        the one difference from the stage-by-stage draw order."""
        st, ue = self.st, self.ue
        _write(ue, st.INBOX, torch.cat(inbox + [torch.randn(1, UE_VECTOR_SIZE, generator=self.gen)[0]]))
        pos = ue._cache_pos
        if pos >= ue.max_context:
            raise ValueError("conversation exceeds the compiled max_context")
        with _quiet():
            ue._write_decode_bias(pos)
            ue._set_position_regs(pos)
        addr, _, workers = st.prog["frame"]
        self.us.setdefault("frame", []).append(_run_program(ue, addr, workers))
        ue._cache_pos += 1
        hidden = _read(ue, st.HID, (st.H,))
        io = st.frame_io
        ch = 12800                                     # C2H: 25.6 KB pieces (see _emit)
        cmap = torch.cat([_read(ue, io["CAND"] + o * BF16, (min(ch, st.cand_stride - o),))
                          for o in range(0, st.cand_stride, ch)])
        cand = (cmap.topk(self.rerank).indices[:, None]
                + st.cand_stride * torch.arange(-(-st.V // st.cand_stride))).flatten()
        cand = cand[cand < st.V]
        logits = torch.full((1, st.V), float("-inf"))
        logits[0, cand] = hidden.float() @ self.E[cand].float().T
        self.dry.apply(logits[0])
        logits[:, self.stream_ids] = hidden.float() @ self.E[self.stream_ids].float().T
        if self.force_text > 0:
            logits[:, self.banned] = float("-inf")
            self.force_text -= 1
        # every other logit is -inf: sample over the candidates only (softmax + top-k over
        # 248320 entries is ~1 ms of host time per frame)
        ids = torch.unique(torch.cat([cand, self.stream_ids]))
        token = int(ids[int(ref.sample_token(logits[:, ids], self.temperature, self.top_k,
                                             self.top_p, self.gen))])
        audio = _read(ue, io["PCM_OUT"], (st.T0,)).clamp(-1.0, 1.0)
        self.token = token
        self.dry.update(token)
        return audio.numpy(), token, self.detok.push(token)

    def _emit(self, hidden: torch.Tensor):
        st, ue = self.st, self.ue
        if self.host_text_head:
            logits = (hidden.float() @ self.E.float().T)[None]
        else:
            self._run("text")
            if self.rerank and hasattr(st, "CAND"):
                # best slots of the device's candidate map -> their tokens -> exact logits
                ch = int(os.environ.get("HARU_CAND_CHUNK", 12800))   # C2H reads over ~100 KB take a fixed ~3.4 ms; 25.6 KB pieces do not
                cmap = torch.cat([_read(ue, st.CAND + o * BF16, (min(ch, st.cand_stride - o),))
                                  for o in range(0, st.cand_stride, ch)])
                slots = cmap.topk(self.rerank).indices
                cand = (slots[:, None] + st.cand_stride * torch.arange(-(-st.V // st.cand_stride))).flatten()
                cand = cand[cand < st.V]
                logits = torch.full((1, st.V), float("-inf"))
                logits[0, cand] = hidden.float() @ self.E[cand].float().T
            else:
                logits = _read(ue, st.LOGITS, (st.V,))[None]
            if self.rerank and not hasattr(st, "CAND"):
                # The device's text head is FP4 (logits 26 dB from the bf16 head, top-1 87%):
                # enough to FIND the likely tokens, too coarse to sample from (it showed as
                # "and and and" loops).  Its top `rerank` candidates get their logits
                # recomputed in float32 from the hidden state, the same treatment upstream
                # gives PAD / EOP below; top-k sampling only ever looks at the best 25.
                cand = logits[0].topk(self.rerank).indices
                exact = torch.full_like(logits, float("-inf"))
                exact[0, cand] = hidden.float() @ self.E[cand].float().T
                logits = exact
        self.dry.apply(logits[0])
        # PAD / EOP in float32 from the hidden state: closer than bf16 or FP4 resolves
        logits[:, self.stream_ids] = hidden.float() @ self.E[self.stream_ids].float().T
        if self.force_text > 0:
            logits[:, self.banned] = float("-inf")
            self.force_text -= 1
        token = int(ref.sample_token(logits, self.temperature, self.top_k, self.top_p, self.gen))
        _write(ue, st.F_NOISE, torch.randn(1, UE_VECTOR_SIZE, generator=self.gen)[0])
        self._run("flow")                              # Z, and M_LAT <- Z for the next position
        self._run("dec")
        audio = _read(ue, st.PCM_OUT, (st.T0,)).clamp(-1.0, 1.0)
        self.token = token
        self.dry.update(token)
        return audio.numpy(), token, self.detok.push(token)


def run_device_live(st: HaruStages, embed_w, cfg, args, tokenizer_path: str) -> None:
    """Free-running duplex with every model stage on the accelerator."""
    tok = ref.load_tokenizer(tokenizer_path)
    user = torch.from_numpy(ref.pad_to_frames(ref.load_audio(args.audio, args.max_seconds)))
    T0 = st.T0
    n_frames = len(user) // T0
    reference = None
    if args.reference:
        reference = torch.from_numpy(ref.prepare_reference(
            ref.load_audio(args.reference), cfg["defaults"]["reference_seconds"]))
    print(f"  audio: {args.audio}  {len(user)/ref.SAMPLE_RATE:.2f}s = {n_frames} frames")
    sess = DeviceSession(st, embed_w, tok, cfg, args, host_text_head=args.host_text_head)
    t0 = time.time()
    frames = [sess.start(args.system_prompt, reference, args.speak_first)]
    tail = torch.zeros(6)
    t_prompt = time.time() - t0
    walls = []
    prof = {}
    if os.environ.get("HARU_HOSTPROF"):
        # where the host's share of a live frame goes (wall time per call site)
        def _timed(name, fn):
            def w(*a, **k):
                t = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    prof[name] = prof.get(name, 0.0) + time.perf_counter() - t
            return w
        g = globals()
        g["_write"], g["_read"] = _timed("dma_write", _write), _timed("dma_read", _read)
        st.pcm_col = _timed("pcm_im2col", st.pcm_col)
        st.run = _timed("stage_run(enc,embed,text,flow,dec)", st.run)
        sess.ue.run_position = _timed("lm_run_position", sess.ue.run_position)
        sess.ue._write_decode_bias = _timed("  lm:bias_write", sess.ue._write_decode_bias)
        sess.ue._set_position_regs = _timed("  lm:set_regs", sess.ue._set_position_regs)
        sess.ue._execute_decoder_program = _timed("  lm:execute", sess.ue._execute_decoder_program)
        _raw_read = sess.ue.dma_read
        def _sized_read(dev, addr, buf, size, _f=_raw_read):
            t = time.perf_counter()
            try:
                return _f(dev, addr, buf, size)
            finally:
                k = f"  raw dma_read {'>=100KB' if size >= 100_000 else '<100KB'}"
                prof[k] = prof.get(k, 0.0) + time.perf_counter() - t
        sess.ue.dma_read = _sized_read
        ref.sample_token = _timed("sample_token", ref.sample_token)
        sess.dry.apply = _timed("dry_apply", sess.dry.apply)
    cprof = None
    if os.environ.get("HARU_CPROFILE"):
        import cProfile
        cprof = cProfile.Profile()
        cprof.enable()
    for i in range(n_frames - 1):
        frame = user[i * T0:(i + 1) * T0]
        t1 = time.perf_counter()
        frames.append(sess.step(frame, tail))
        walls.append((time.perf_counter() - t1) * 1000.0)
        tail = frame[-6:]
    if cprof is not None:
        import pstats
        cprof.disable()
        pstats.Stats(cprof).sort_stats("tottime").print_stats(14)
        pstats.Stats(cprof).sort_stats("cumulative").print_stats(26)
    dt = time.time() - t0
    reply = np.concatenate([f[0] for f in frames])
    tokens = [f[1] for f in frames]
    text = "".join(f[2] for f in frames).strip()
    silent = sum(t in sess.silent for t in tokens)
    print(f"\n>>> {text}\n({n_frames} frames, prompt {sess.prompt_length} positions, "
          f"{silent}/{len(tokens)} silent text frames)")
    total = 0.0
    for name, v in sess.us.items():
        if v:
            med = float(np.median(v)) / 1000.0
            if name == "frame":
                total = med                            # live frames ran as one program
            elif "frame" not in sess.us:
                total += med
            print(f"  {name:<6s} device time: median {med:8.1f} ms  ({len(v)} runs)")
    budget = cfg["model"]["frame_ms"]
    print(f"  one live frame, device time (sum of medians): {total:.1f} ms vs {budget:.1f} ms budget")
    if walls:
        w = np.array(walls)
        print(f"  one live frame, WALL clock (host + device): median {np.median(w):.1f} ms, "
              f"p95 {np.percentile(w, 95):.1f}, max {w.max():.1f}  -> host overhead "
              f"{np.median(w) - total:.1f} ms, live RTF {np.median(w) / budget:.2f}, "
              f"{int((w > budget).sum())}/{len(w)} frames over budget")
    if prof and walls:
        print("  host profile, ms per live frame (wall, includes the device time of the runs):")
        for k, v in sorted(prof.items(), key=lambda kv: -kv[1]):
            print(f"    {k:<38s} {1000.0 * v / len(walls):7.2f}")
    print(f"  prompt ({sess.prompt_length} positions + reference encode): {t_prompt:.1f}s; "
          f"whole run {dt:.1f}s")
    import soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    sf.write(args.output, np.stack([user.numpy(), reply], axis=1) if args.stereo else reply, ref.SAMPLE_RATE)
    print(f"  reply written: {args.output}")


def run_lm_profile(ue, golden, positions: int) -> None:
    """Where one LM position spends its device time.  The LM is compiled with a HALT
    after every major op (compile_decoder(profile=True)); each segment is run and
    timed on its own, on real golden inputs so the state is realistic.  Single engine."""
    xs = torch.cat([torch.from_numpy(golden["prompt_embeds"]).float(),
                    torch.from_numpy(golden["lm_in"]).float()])[:positions]
    cps = list(ue._profile_checkpoints) + [["final_norm", None]]
    H, T_al = ue.hidden_size, ue.max_context_aligned
    per = {}
    ue.reset_state()
    for x in xs:
        pos = ue._cache_pos
        with _quiet():
            ue._write_decode_bias(pos)
            ue.dma_write(DMA_DEVICE_H2C, ue._decoder_X_dram, _bf(x.reshape(1, H)), H * BF16)
            ue.isa_add_set_core(ue._ISA_POS_K_REG, ue_35bit_addr_shifter(pos * ue.full_head_dim * BF16))
            ue.isa_add_set_core(ue._ISA_POS_ROPE_REG, ue_35bit_addr_shifter(pos * ue.full_rotary_dim * BF16))
        addr = ue._decoder_prog_addr
        # Multi-engine: the workers run their whole program once per position and wait
        # on the round flags while the primary sits at a HALT, so each segment's time
        # is the primary's time including the joins it waits for.
        if ue._decode_sharder is not None:
            with _quiet():
                ue._decode_sharder.scheduler.start_workers(ue._lm_worker_programs)
        for name, resume in cps:
            per.setdefault(name, []).append(_run_program(ue, addr, None))
            if resume is not None:
                addr = int(resume, 16)
        if ue._decode_sharder is not None:
            with _quiet():
                ue._decode_sharder.wait(300.0)
        ue._cache_pos += 1
    med = {k: float(np.median(v)) / 1000.0 for k, v in per.items()}
    total = sum(med.values())
    by_op = {}
    for name, ms in med.items():
        op = name.split("_", 1)[1] if name.startswith("L") and "_" in name else name
        by_op[op] = by_op.get(op, 0.0) + ms
    print(f"\n  LM device time per position: {total:.1f} ms (median over {len(xs)} positions, "
          f"{len(cps)} segments)\n  by op, summed over layers:")
    for op, ms in sorted(by_op.items(), key=lambda kv: -kv[1]):
        print(f"    {op:<26s} {ms:8.1f} ms  {100 * ms / total:5.1f}%")
    lin = [sum(v for k, v in med.items() if k.startswith(f"L{i}_")) for i in sorted(ue.linear_attn_layers)]
    full = [sum(v for k, v in med.items() if k.startswith(f"L{i}_")) for i in sorted(ue.full_attn_layers)]
    print(f"  per delta layer: {np.mean(lin):.1f} ms x {len(lin)};  per attention layer: "
          f"{np.mean(full):.1f} ms x {len(full)}")
    out = BIN_DIR / "haru_4b_lm_profile.json"
    with open(out, "w") as f:
        json.dump({"per_segment_ms": med, "by_op_ms": by_op, "total_ms": total,
                   "positions": len(xs), "max_context": ue.max_context}, f, indent=1)
    print(f"  written: {out}")


def run_codec_profile(st: "HaruStages", golden, name: str, frames: int) -> None:
    """Per-op device time of the ENC or DEC program (compiled with a HALT after every op)."""
    ue, T0 = st.ue, st.T0
    cps = st.checkpoints[name] + [["tail", None]]
    per = {}
    side = "encoder" if name == "enc" else "decoder"
    st.reset_codec(side)
    pcm, z = torch.from_numpy(golden["user_pcm"]).float(), torch.from_numpy(golden["latent_norm"]).float()
    tail = torch.zeros(6)
    for t in range(frames):
        if name == "enc":
            frame = pcm[t * T0:(t + 1) * T0]
            _write(ue, st.PCM_COL, st.pcm_col(frame, tail))
            _write(ue, st.U_NOISE, torch.zeros(UE_VECTOR_SIZE))
            tail = frame[-6:]
        else:
            _write(ue, st.Z, z[t])
        addr = st.prog[name][0]
        for i, (cname, resume) in enumerate(cps):
            per.setdefault((i, cname), []).append(_run_program(ue, addr, None))
            if resume is not None:
                addr = int(resume, 16)
    med = {k: float(np.median(v)) / 1000.0 for k, v in per.items()}
    total = sum(med.values())
    by_op, by_stage = {}, {}
    for (_, cname), ms in med.items():
        stage, op = cname.split("_", 1) if "_" in cname else (cname, cname)
        by_op[op] = by_op.get(op, 0.0) + ms
        by_stage[stage] = by_stage.get(stage, 0.0) + ms
    print(f"\n  {name.upper()} device time per frame: {total:.1f} ms ({len(cps)} segments, median of {frames} frames)")
    print("  by op:")
    for op, ms in sorted(by_op.items(), key=lambda kv: -kv[1]):
        print(f"    {op:<16s} {ms:8.1f} ms  {100 * ms / total:5.1f}%")
    print("  by stage (channels x rows):")
    for stg, ms in sorted(by_stage.items(), key=lambda kv: -kv[1]):
        print(f"    {stg:<16s} {ms:8.1f} ms  {100 * ms / total:5.1f}%")
    with open(BIN_DIR / f"haru_4b_{name}_profile.json", "w") as f:
        json.dump({"by_op_ms": by_op, "by_stage_ms": by_stage, "total_ms": total}, f, indent=1)


def _load_embedding(checkpoint: str) -> torch.Tensor:
    """The tied embedding table stays on the host (bf16, 1.27 GB): token-row lookup
    for the LM input and the two float32 PAD/EOP logits."""
    from safetensors import safe_open
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        return f.get_tensor("lm.embed_tokens.weight")


class _Tee:
    """Mirror stdout into haru_4b_bin/last_run.log so a run can be read back afterwards."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "w", buffering=1)

    def write(self, s):
        self.file.write(s)
        return self.stream.write(s)

    def flush(self):
        self.file.flush()
        self.stream.flush()

    def isatty(self):
        return False


def main():
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    os.makedirs(BIN_DIR, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, BIN_DIR / "last_run.log")
    print("argv:", " ".join(sys.argv[1:]))
    all_stages = "enc,embed,lm,text,flow,dec"
    ap = argparse.ArgumentParser(description="Haru-4B full-duplex speech on FPGA")
    ap.add_argument("--device", type=str, default="alveo",
                    choices=["bittware", "rk", "puzhi", "alinx", "alveo", "kintex7", "efinix"],
                    help="FPGA board profile.")
    ap.add_argument("--dev", type=str, default=cfg["defaults"]["dev"], help="DMA device name.")
    ap.add_argument("--engines", type=int, default=1,
                    help="engines for every FP4 matmul (LM projections, text head, flow head, large "
                         "codec layers): controller-private column shards. The recurrence, attention, "
                         "norms, eltwise ops and the bf16 codec stages stay on the primary engine.")
    ap.add_argument("--mode", choices=["golden", "live", "profile"], default="golden",
                    help="golden: teacher-forced replay of haru_4b_bin/cpu_golden.npz, one SNR gate per "
                         "stage (default). live: free-running duplex, wav in -> wav out. "
                         "profile: per-op device time of one LM position (single engine).")
    ap.add_argument("--profile-positions", type=int, default=4)
    ap.add_argument("--profile-stage", choices=["lm", "enc", "dec"], default="lm",
                    help="profile mode: which program to time op by op.")
    ap.add_argument("--stages", default=all_stages,
                    help=f"golden mode: comma list of stages to check (default {all_stages}).")
    ap.add_argument("--lm-only", action="store_true",
                    help="compile only the LM (skip projector / text / flow / codec programs); "
                         "golden checks the LM, live runs the other stages on the host.")
    ap.add_argument("--host-text-head", action="store_true",
                    help="live: compute the logits on the host instead of the FP4 text head on the device.")
    ap.add_argument("--max-context", type=int, default=cfg["lm"]["max_context_size"],
                    help="compiled position capacity (prompt + frames).")
    ap.add_argument("--golden", default=str(_THIS.parent / cfg["paths"]["golden_file"]))
    ap.add_argument("--snr-threshold", type=float, default=20.0,
                    help="golden mode: minimum SNR (dB) of every checked stage output.")
    ap.add_argument("--layer-frames", type=int, default=1,
                    help="golden mode: live frames that also get a per-layer LM SNR table.")
    ap.add_argument("--frames", type=int, default=4,
                    help="golden mode: frames printed per stage (streaming stages still run all).")
    ap.add_argument("--audio", default=ref.DEFAULT_AUDIO, help="live: recording of the user.")
    ap.add_argument("--reference", help="live: voice the model speaks with.")
    ap.add_argument("--system-prompt", default="", help="live: character card text.")
    ap.add_argument("--speak-first", action="store_true", help="live: the model opens the conversation.")
    ap.add_argument("--stereo", action="store_true", help="live: user left channel, model right.")
    ap.add_argument("--output", default=str(BIN_DIR / "haru_4b_fpga_reply.wav"))
    ap.add_argument("--max-seconds", type=float, default=cfg["defaults"]["max_seconds"])
    ap.add_argument("--seed", type=int, default=cfg["defaults"]["seed"])
    ap.add_argument("--temperature", type=float, default=cfg["sampling"]["temperature"])
    ap.add_argument("--top-k", type=int, default=cfg["sampling"]["top_k"])
    ap.add_argument("--text-rerank", type=int, default=96,
                    help="live mode: recompute the logits of the device text head's top N tokens in "
                         "float32 on the host before sampling (0 = sample the FP4 logits as they are).")
    ap.add_argument("--lm-quant", choices=["fp4", "int8", "fit4"], default="fp4",
                    help="Weight codec. int8 is the quality setting: LM, flow head and codec decoder in "
                         "8-bit (29 / 30 / 36 dB from the unquantized model; fp4 is 4 / 6 / 14 dB), "
                         "codec encoder and text head stay FP4. Needs --engines 8 and a golden dumped "
                         "with --device-exact --lm-quant int8 (default haru_4b_bin/cpu_golden_int8.npz).")
    args = ap.parse_args()
    global LM_QUANT
    LM_QUANT = args.lm_quant
    if LM_QUANT == "int8":
        if args.engines != 8:
            ap.error("--lm-quant int8 needs --engines 8")
        if args.golden == str(BIN_DIR / "cpu_golden.npz") or args.golden.endswith("haru_4b_bin/cpu_golden.npz"):
            args.golden = str(BIN_DIR / "cpu_golden_int8.npz")
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    if stages - set(all_stages.split(",")):
        ap.error(f"--stages takes a comma list of {all_stages}")
    if args.mode == "profile":
        if args.engines != 1 and args.profile_stage != "lm":
            ap.error("--mode profile of a codec stage is single-engine; omit --engines")
        args.lm_only = args.profile_stage == "lm"
    if args.lm_only:
        stages &= {"lm"}

    golden = None
    if args.mode in ("golden", "profile"):
        if not os.path.exists(args.golden):
            raise SystemExit(f"golden not found: {args.golden}\n  run: python models/haru_4b/"
                             "haru_4b_cpu_reference.py --device-exact --dump-golden ...")
        golden = np.load(args.golden)

    set_dma_device("efinix" if args.device == "efinix" else args.dev)
    global DMA_DEVICE_H2C, DMA_DEVICE_C2H
    DMA_DEVICE_H2C = user_dma_core.DMA_DEVICE_H2C
    DMA_DEVICE_C2H = user_dma_core.DMA_DEVICE_C2H
    user_dma_core.configure_clock_from_hardware()

    print("=" * 78)
    print(f"  Haru-4B on FPGA ({args.mode} mode, {args.engines} engine(s), max_context {args.max_context})")
    print("=" * 78)

    files = ref.ensure_weights()
    checkpoint = files["model.safetensors"]
    weights = load_or_build_weights(checkpoint, cfg)
    stage_w = None if args.lm_only else load_or_build_stage_weights(checkpoint, cfg)

    print("  FPGA init ...", end=" ", flush=True)
    layout = {}
    if args.engines == 1:
        dl = cfg["dram_layout"]
        layout = dict(tensor_dram_base=int(dl["tensor_dram_base"], 16),
                      program_dram_base=int(dl["program_dram_base"], 16))
    with _quiet():
        ue = Haru4bUnifiedEngine(device='cpu', multi_core=args.engines, **layout)
        from multi_engine_decode import reset_engine_queues
        reset_engine_queues(args.engines)
    print("ok.")

    t0 = time.time()
    with _quiet():
        ue._preallocate_identity_matrix()
        ue.prepare_inference(weights, max_context=args.max_context)
    del weights
    print(f"  LM weights + state on device ({time.time()-t0:.1f}s).", flush=True)
    t0 = time.time()
    with _quiet():
        ue.compile_decoder(profile=(args.mode == "profile" and args.profile_stage == "lm"))
    print(f"  LM program: {ue._decoder_prog_size / (1 << 20):.1f} MB ({time.time()-t0:.1f}s).", flush=True)

    # Stage buffers come from the same tensor bump pointer as the LM's activations,
    # so they are allocated here, before anything runs, and never reset.
    st = None
    if not args.lm_only:
        t0 = time.time()
        print("  Stage weights + programs:", flush=True)
        st = HaruStages(ue, stage_w, cfg,
                        profile_prog=args.profile_stage if args.mode == "profile" else None)
        del stage_w
        used = lambda a, b: (a - b) / (1 << 20)
        print(f"  stages ready ({time.time()-t0:.1f}s). DRAM used: params "
              f"{used(ue._next_params_dram_addr, ue._params_dram_base):.0f} MB, tensor "
              f"{used(ue._tensor_dram_addr, ue._params_limit):.0f} MB, program "
              f"{used(ue.get_program_dram_addr(), ue._program_dram_base):.0f} MB", flush=True)

    if args.mode == "profile":
        if args.profile_stage == "lm":
            run_lm_profile(ue, golden, args.profile_positions)
        else:
            run_codec_profile(st, golden, args.profile_stage, args.profile_positions)
        return
    if args.mode == "golden":
        ok = True
        if st is not None and stages - {"lm"}:
            ok = run_stage_golden(st, golden, _load_embedding(checkpoint), stages,
                                  args.snr_threshold, args.frames) and ok
        if "lm" in stages:
            print("  --- LM: summed embedding -> hidden state, 32 layers ---")
            ok = run_golden(ue, golden, args.snr_threshold, args.layer_frames) and ok
        print(f"\n  {'PASS' if ok else 'FAIL'}: stages {sorted(stages)} at {args.snr_threshold:.0f} dB")
        sys.exit(0 if ok else 1)
    if st is None:
        run_live(ue, cfg, args, checkpoint, files["tokenizer.json"])
    else:
        run_device_live(st, _load_embedding(checkpoint), cfg, args, files["tokenizer.json"])


if __name__ == "__main__":
    main()
