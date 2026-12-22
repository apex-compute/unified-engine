#!/usr/bin/env python3
"""Alpamayo 2 Edge on the accelerator (FPGA path), 1..N engines.

Whole model on the device: SigLIP2 vision encoder -> projector -> Cosmos3-Edge LM prefill ->
reasoning decode -> flow-matching action expert. Host side: tokenizer / embedding lookup, token
pick from the logits, Fourier features + Euler update of the action, unicycle integration.

Vision encoder
  * Every image is its own attention sequence (22 images, 2 shapes: 20x36 = 720 patches,
    14x26 = 364). Per image: patch embed + position table -> 27 layers -> post-layernorm ->
    its rows of VIS_OUT, the packed (11568, 1152) tensor in the processor's 2x2 block-major
    order (the projector's 2x2 merge is a reshape of four adjacent rows).
  * Padding obligations (config hw_notes):
      seq       720 -> 768, 364 -> 384 (128-multiple). Pad rows carry copies of real patch rows
                (a zero row makes LayerNorm emit NaN); pad KEY columns are masked with -1e38.
      head_dim  72 -> 128 for Q.K^T: q/k/v are projected at the real 1152 and the matmul's strip
                write-back drops each head's 72 lanes at the start of a 128-lane slot. q carries
                sqrt(128/72) so the core's 1/sqrt(128) score scale is right. P.V runs at the real
                72 straight into the token-major result (no inverse permute, no trim).
      mlp       4304 -> 4352: zero rows in fc1 (+bias), zero columns in fc2.
  * GELU: the hardware activation is x*sigmoid(1.702x); the model uses tanh-GELU. The gate
    therefore compares against the reference run with hw_gelu=True (implementation check) and
    reports the distance to the published model separately.

Multi-engine (--engines, default: every core the bitstream reports)
  Engines meet in master/worker rounds (MultiEngineScheduler release / join, the moonshine / ACT
  recipe); between two rounds the primary may run alone. Nothing an engine reads inside a round
  is written by another engine in that round.
    vision     WHOLE IMAGES per engine: every engine runs the full single-engine pipeline on its
               own images with private scratch; one round for the stage.
    projector  token rows split across engines; one round.
    prefill    two rounds per layer: [row shard: the previous layer's o/MLP tail + this layer's
               norm, q/k/v, RoPE] then [KV-head shard: cache store, Q gather, attention].
    decode,    M = 1 and M = 64 cannot be row-split, so the matmuls split their OUTPUT COLUMNS
    expert     (a column block of B is a contiguous row block: no weight copy) and attention splits
               by KV head; the one-row norms / RoPE / adds run on the primary between rounds.
  The model map sits above the engines' private 512 MiB windows (model_multicore_layout); written
  scratch (vision buffers, attention V^T / scores / scaled Q) lives in each engine's window.

Usage (from models/):
  python alpamayo2_edge/alpamayo2_edge_test.py                                    # everything
  python alpamayo2_edge/alpamayo2_edge_test.py --engines 1                        # single engine
  python alpamayo2_edge/alpamayo2_edge_test.py --host-vision                      # LM + decode + expert
  python alpamayo2_edge/alpamayo2_edge_test.py --host-vision --stop-at prefill    # LM prefill only
  python alpamayo2_edge/alpamayo2_edge_test.py --stop-at vision --images 2        # first 2 images
  python alpamayo2_edge/alpamayo2_edge_test.py --staged vision --image-index 3    # op by op (1 engine)
  python alpamayo2_edge/alpamayo2_edge_test.py --host-vision --staged prefill --stop-after P0.out
"""
import argparse
import builtins
import json
import math
import os
import sys
import time
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, _HERE)

_original_print = builtins.print
_SILENT_MODE = False


def _quiet_print(*args, **kwargs):
    if not _SILENT_MODE:
        _original_print(*args, **kwargs)


builtins.print = _quiet_print

import torch
from safetensors.torch import load_file

import user_dma_core
from user_dma_core import DRAM_INSTRUCTION_ADDR, TYPE, UE_MODE, UE_VECTOR_SIZE, UnifiedEngine
from multi_engine_shard import MultiEngineScheduler, PrivateArena, model_multicore_layout
from nn_lib import eltwise_add_core_dram, layer_norm_core_dram_post_add
import nn_lib
from ue_sram import bank_bytes, bank_elements
from nn_lib import (strassen_if4_slab_cells, strassen_levels, strassen_matmul_core_dram, strassen_online_items,
                    strassen_online_sum_count, strassen_online_sums_core, strassen_online_tree, strassen_scratch_elements,
                    strassen_weight_tree)

from alpamayo2_edge_cpu_reference import (  # host oracle + weight loading; no hardware in there
    AIP, EXP, LM, PROJ, STAT_KEYS, VIS, Alpamayo2EdgeRef, KVCache, cos_sim, resolve_model_dir, snr_db, synthetic_inputs,
)

# A2E_CONFIG: a variant of this model (models/apex-alpamini) runs this file's emitters on its own config.
with open(os.environ.get("A2E_CONFIG") or os.path.join(_HERE, "alpamayo2_edge_config.json")) as _f:
    CFG = json.load(_f)

V = CFG["vision"]
VH, VN, VD, VDP = V["hidden_size"], V["num_heads"], V["head_dim"], V["head_dim_padded"]
VI, VIP, VDEPTH, PATCH_DIM = V["intermediate_size"], V["intermediate_size_padded"], V["num_layers"], V["patch_dim"]
# o_proj's input width: a matmul needs K in whole 64-lane blocks. 16 heads x 72 = 1152 already is;
# a tower pruned to 12 heads (864) pads to 896 with zero weight columns over lanes nothing writes
# (the same trick as the MLP's 4304 -> 4352).
VOW = -(-VN * VD // 64) * 64
C = CFG["connector"]
PJ_IN, PJ_HID, PJ_OUT, MERGE2 = C["input_size"], C["hidden_size"], C["output_size"], C["pixel_shuffle_scale_factor"] ** 2
T, X = CFG["lm"], CFG["action_expert"]
LH, LML, QH, KVH, HD, LI, VOCAB = (T["hidden_size"], T["num_layers"], T["num_heads"], T["num_kv_heads"],
                                   T["head_dim"], T["intermediate_size"], T["vocab_size"])
LQW, KVW = QH * HD, KVH * HD            # 2048 query lanes, 1024 key / value lanes (LM and expert alike)
EH, EI, NWAY = X["hidden_size"], X["intermediate_size"], X["num_action_tokens"]
BPE = 2
# Norm / softmax epsilons (LALU param_a), from the active config (A2E_CONFIG), which mirrors the HF
# config.json, or from the host reference (alpamayo2_edge_cpu_reference.py) where HF hard-codes them.
LM_RMS_EPS = T["rms_norm_eps"]                      # vlm text_config.rms_norm_eps (LM decoder norms)
EXP_RMS_EPS = X.get("rms_norm_eps", LM_RMS_EPS)     # expert_config.llm_config.rms_norm_eps (expert stack + final norm)
VIS_LN_EPS = V["layer_norm_eps"]                    # vlm vision_config.layer_norm_eps (layer_norm1/2, post_layernorm)
PROJ_LN_EPS = C.get("layer_norm_eps", 1e-6)         # projector pre-norm: reference hard-codes 1e-6
ADAPTER_LN_EPS = 1e-6                               # alpamini parallel-adapter norm (alpamini_cpu_reference.py)
AIP_EPS = 1e-5                                      # action_in_proj trunk RMSNorms + output LayerNorm (reference)
SOFTMAX_EPSILON = 1e-10                              # softmax guard: 1 / (eps + sum(exp)); fully masked row -> 0, not NaN


def _pj_k_parts():
    """Input-column (K) parts of the projector fc2 (K = 11520): 1 on a full bank (the
    kernel takes K <= 16320); on half / quarter depth the kernel takes K <= 8192, so fc2
    runs as K-slices, each a matmat_mul_core, add-reduced (the vision MLP's `parts`).
    The count follows the live strip capacity: K/64 <= ue_dot_z_rows() / min strip."""
    z = user_dma_core.ue_dot_z_rows()
    strip = 8 if user_dma_core.URAM_ROWS <= user_dma_core.engine_config.URAM_HW_ROWS // 4 else 16
    p = 1
    while (PJ_HID // p) // UE_VECTOR_SIZE > z // strip or PJ_HID % (p * UE_VECTOR_SIZE):
        p += 1
    return p


def _fit_rows(cap, row_elems):
    """Rows of `row_elems` elements per SRAM bounce: the full-depth `cap`, fewer when the
    live (half / quarter) activation bank cannot hold cap rows. Read at emit time."""
    return max(1, min(cap, bank_elements() // row_elems))


SEQ_ALIGN = 128            # flash score rows want a 128-element pitch (LocateAnything MoonViT)
MASK_VALUE = -1e38         # proven flash-bias mask value

# Multi-engine DRAM map: N private 512 MiB windows from 0, then this model's contiguous map.
MODEL_BYTES = 4 << 30              # params | tensors | programs, the single-engine offsets rebased
PRIVATE_TENSOR_BYTES = 128 << 20   # per engine: vision scratch (~43 MB) + attention scratch (~24 MB)
PRIVATE_ISA_BYTES = 256 << 20      # per engine: its share of the unrolled vision program dominates
ZERO_CHUNK = 1 << 26               # elements per zero-fill DMA

# Strassen matmuls (nn_lib §10, fp16 intermediates). On by default: vision o_proj and fc2 and
# projector fc2 at level 1 (bf16, stored leaves), and the six prefill matmuls (4-bit, online
# leaves, see ST_LM_LEVEL). Board, 8 engines, one plan: 73.2 s plain -> 72.5 s with the vision
# ops -> 69.6 s with the prefill too, same tokens and trajectory. --strassen-level 0 turns it off,
# --strassen-ops / A2E_STRASSEN_OPS pick the layers. These module values are the default for
# every user of this file (the sim driver too).
ST_ALL_OPS = ("v.o", "v.fc2", "pj.fc2", "lm.q", "lm.k", "lm.v", "lm.o", "lm.fc1", "lm.fc2")
ST_DEFAULT_OPS = ST_ALL_OPS
ST_LEVEL = 1
ST_OPS, ST_MIN_ROWS = ST_DEFAULT_OPS, 64
PJ_ST_ROWS = 384        # most projector rows one Strassen call takes (bounds its private scratch)
ST_LAYERS = None        # None: every layer. --probe: only the probed layer gets Strassen weights (level 3 of all does not fit)
st_on = lambda li: ST_LAYERS is None or li in ST_LAYERS
# lm.* (prefill, 4-bit) uses online leaves at the levels of ST_LM_LEVEL, whatever --strassen-level
# says: the IF4 weight is stored once, as 2^level input-column slabs, the Strassen cells are row
# ranges of the slabs, and the board makes the sum leaves before each run of matmuls, in one fp16
# buffer set per op that every layer reuses. Decode reads the same slabs, one dot per slab,
# summed (_mm_slabs). lm.fc1 carries its ReLU. Board, one prefill layer, all six ops: 1350 ->
# 1235 ms; q / o gain the same at level 1 and 2 (0.94x), fc1 / fc2 more at level 2 (0.85x vs 0.91x).
ST_LM_LEVEL = {"q": 1, "k": 1, "v": 1, "o": 1, "fc1": 2, "fc2": 2}
if ST_LEVEL and os.environ.get("A2E_STRASSEN_OPS"):     # for users of this file with no command line (the sim driver)
    ST_OPS = tuple(o for o in os.environ["A2E_STRASSEN_OPS"].split(",") if o)
    assert all(o in ST_ALL_OPS for o in ST_OPS), f"A2E_STRASSEN_OPS: unknown entry in {ST_OPS}"
    print(f"Strassen on {', '.join(ST_OPS)} (A2E_STRASSEN_OPS)")
# The vision leaf copies and the prefill sum buffers need room, so with Strassen on the tensor
# and program regions move up: weights 2752 MB (the default ops use 2731), tensors keep 1024 MB,
# programs 320 MB (one plan: 80 MB on the primary, 87 MB in a worker's private window). The
# frame-cache path (sim/edge_device_cached.py) compiles extra vision programs and keeps a reserve.
ST_LAYOUT = {"tensor_dram_base": 0xAC000000, "program_dram_base": 0xEC000000}


FRONT = ("vision", "projector", "scatter_img", "prefill", "build_vt")     # the default front half: one stream, this order


def st_level(K, N):
    """Deepest level <= ST_LEVEL the shape allows."""
    return strassen_levels(K, N, ST_LEVEL)


_FP4_VALUES = [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_FP4_CODES = [15, 14, 13, 12, 11, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7]


def if4_pack(W):
    """quant_lib.quantize("if4", W) on the GPU (same bytes): W [N, K] -> (data, scales, N, K)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    N, K = W.shape
    b16 = lambda t: t.to(torch.bfloat16).float()
    vals = torch.tensor(_FP4_VALUES, device=dev)
    codes = torch.tensor(_FP4_CODES, device=dev, dtype=torch.uint8)
    data, scales = [], []
    step = max(1, (1 << 21) // K)
    for r in range(0, N, step):
        blk = b16(W[r: r + step].to(dev)).view(-1, K // 64, 64)
        amax = blk.abs().amax(-1).clamp(min=1e-8)
        si, sf = b16(amax / 7.0)[..., None], b16(amax / 6.0)[..., None]
        qi = (blk / si).round().clamp(-8, 7)
        idx = ((blk / sf)[..., None] - vals).abs().argmin(-1)
        use_i = (blk - qi * si).pow(2).sum(-1) <= (blk - vals[idx] * sf).pow(2).sum(-1)
        nib = torch.where(use_i[..., None], (qi.to(torch.int16) & 0xF).to(torch.uint8), codes[idx]).view(-1, K)
        data.append((nib[:, 0::2] | (nib[:, 1::2] << 4)).cpu())
        scales.append(torch.where(use_i, -si[..., 0], sf[..., 0]).to(torch.bfloat16).cpu())
    return (torch.cat(data).numpy().tobytes(), torch.cat(scales).view(torch.int16).numpy().tobytes(), N, K)


def init_hang_prevention(ue):
    """5-step hardware clear. MUST stay identical to run_from_bin.py (see skill gotchas)."""
    halt = bytes(64)
    ue.dma_write(ue.h2c_device, DRAM_INSTRUCTION_ADDR, halt, len(halt))
    print("[Init] HALT written to instruction DRAM base")


def _pad_seq(n):
    return ((n + SEQ_ALIGN - 1) // SEQ_ALIGN) * SEQ_ALIGN


ATTN = ("scale", "score", "pv")     # what "attn" stands for
# The vision MLP runs as VMLP fc1 / fc2 pairs over a quarter of the hidden lanes each: a matmul
# with a wide input loses throughput (--probe, one fc2 of 720 rows: K 4352 88% of peak, 4 x 1088 95%).
VMLP = next(p for p in (4, 5, 6, 3, 2, 1) if VIP % (p * 64) == 0)       # 4352 -> 4 x 1088; 3200 -> 5 x 640


class Eng:
    """Emit context of one engine: the engine object, its index, the registers its current
    round primed (r_M = the row count its row-wise ops run at, r_row = vision q/k/v row pitch)."""

    def __init__(self, ue, e):
        self.ue, self.e, self.r_M, self.r_row = ue, e, None, None


class Alpamayo2Edge_UnifiedEngine(UnifiedEngine):
    def __init__(self, dev=None, engines=1):
        lay = CFG["dram_layout"]
        bases = {k: int(lay[k], 16) for k in ("params_dram_base", "tensor_dram_base", "program_dram_base")}
        self.NE = engines
        if ST_LEVEL:
            bases.update(ST_LAYOUT)
        windows = None
        if engines > 1:
            windows, model_base = model_multicore_layout(engines, model_bytes=MODEL_BYTES)
            bases = {k: v + model_base for k, v in bases.items()}
        kw = dict(bases)
        if dev:
            kw["device_name"] = dev
        # Built before any weight upload: the constructor's DRAM self-test stomps 16 KB at DRAM start.
        super().__init__(**kw)
        init_hang_prevention(self)
        self.tensor_base, self.tensor_limit = bases["tensor_dram_base"], bases["program_dram_base"]
        self.program_base, self.program_limit = bases["program_dram_base"], bases["params_dram_base"] + MODEL_BYTES
        self.arena = self.sched = None
        if engines > 1:
            # Scheduler (and its worker engines) FIRST, flags cleared FIRST: both can reset an engine,
            # and a reset re-runs the DRAM self-test over whatever sits at DRAM_START_ADDR.
            self.arena = PrivateArena(engines, windows=windows, isa_bytes=PRIVATE_ISA_BYTES,
                                      tensor_bytes=PRIVATE_TENSOR_BYTES)
            self.sched = MultiEngineScheduler(
                self, num_engines=engines, arena=self.arena, allow_unaligned_rows=True,
                handshake="four_phase", region_rendezvous="master_worker", allow_more_than_two_engines=True)
            self.sched.preclear_flags()
            for w in self.sched.workers:        # keep kernel-allocated constants off each window's first 64 KB
                w.allocate_params_dram(64 << 10)    # (DRAM_START_ADDR, the self-test's target, starts a window)
            print(self.arena.describe())
            print(f"[layout] {engines} engines; model map params 0x{bases['params_dram_base']:X} / "
                  f"tensors 0x{self.tensor_base:X} / programs 0x{self.program_base:X}")
        self.eng = [Eng(ue, e) for e, ue in enumerate(self.sched.engines if self.sched else [self])]
        self.buf = {}                                   # shared buffers (model tensor arena)
        self.pbuf = [dict() for _ in range(engines)]    # written scratch, one copy per engine
        self.prog, self.wprog, self.hw_us = {}, {}, {}
        self.emit, self.defer = {}, set()               # emitters kept; streams in defer are not compiled alone
        # matmul FLOPs (2*M*K*N, attention's two matmuls included) each program EXECUTES, all engines
        self._flops_acc, self.flops, self.done_flops = 0, {}, {}
        self.kv_only_last = True                        # prefill's last layer stops at its K/V (--full-last-layer)
        self.causal_blocks = 8                          # prefill attention in this many causal blocks (--causal-blocks 1 = whole)
        self._attn_parts = ("store", "vt", "attn")      # --profile narrows this to time one part
        self._vattn_parts = ("attn",)                   # same, vision attention (--probe)

    # ---------------------------------------------------------------- plumbing

    def _store(self, t):
        """bf16, unless the tensor already is fp16 (the Strassen leaves): that is uploaded as it is."""
        t = (t if t.dtype == torch.float16 else t.to(torch.bfloat16)).contiguous().flatten()
        addr = self.get_params_dram_addr()
        self.dma_to_accelerator_memory(addr, t)
        self.allocate_params_dram(t.numel() * BPE)
        return addr

    def _zero(self, addr, elements):
        for off in range(0, elements, ZERO_CHUNK):
            n = min(ZERO_CHUNK, elements - off)
            self.dma_to_accelerator_memory(addr + off * BPE, torch.zeros(n, dtype=torch.bfloat16))

    def _alloc(self, elements, zero=False):
        addr = self.allocate_tensor_dram(elements * BPE, align_bytes=128 if ST_LEVEL else 64)
        assert self.get_tensor_dram_addr() <= self.tensor_limit, "tensor arena ran into the program arena"
        if zero:
            self._zero(addr, elements)
        return addr

    def _palloc(self, name, elements):
        """Scratch an op WRITES: one zero-filled copy per engine (fresh private DRAM holds NaN
        patterns). Single-engine: the model's own tensor arena."""
        self.private_bytes = getattr(self, "private_bytes", 0) + elements * BPE
        for e in range(self.NE):
            if self.NE == 1:
                addr = self._alloc(elements, zero=True)
            else:
                addr = self.arena.alloc_tensor(e, elements * BPE + (64 if ST_LEVEL else 0), name)
                addr = (addr + 127) & ~127 if ST_LEVEL else addr        # Strassen's strided writes need whole lines
                self._zero(addr, elements)
            self.pbuf[e][name] = addr

    def _split(self, total, align=UE_VECTOR_SIZE):
        """[(offset, count)] per engine, in whole `align` blocks; an engine may get 0."""
        assert total % align == 0, f"{total} is not a multiple of {align}"
        base, rem = divmod(total // align, self.NE)
        counts = [(base + (i < rem)) * align for i in range(self.NE)]
        return [(sum(counts[:i]), counts[i]) for i in range(self.NE)]

    def _round(self, body):
        """One master/worker round: body(E) on every engine, fenced on both sides. Every engine
        takes part in every round (one with nothing to do still meets the rendezvous)."""
        if self.NE == 1:
            body(self.eng[0])
            return
        S = self.sched
        S.release()
        body(self.eng[0])
        for e in S.worker_indices():
            S.begin_worker_round(e)
            body(self.eng[e])
            S.end_worker_round(e)
        S.join()

    def _compile(self, name, emit, parallel=False):
        """capture -> HALT -> next program slot. parallel: the workers get a program of their own."""
        global _SILENT_MODE
        self.emit[name] = emit
        if name in self.defer:                          # becomes part of the merged "front" stream
            return None
        t0 = time.time()
        par = parallel and self.NE > 1
        flops0 = self._flops_acc
        _SILENT_MODE = True
        try:
            self.start_capture()
            if par:
                self.sched.begin_program()
            emit()
            if par:
                self.wprog[name] = self.sched.finalize()
            self.stop_capture()
            self.generate_instruction_halt()
            size = self.get_capture_instruction_size_bytes()
            addr = self.get_program_dram_addr()
            self.write_captured_instructions_to_dram(addr)
            self.allocate_program_dram(size)
            self.clear_capture_buffer()
        finally:
            _SILENT_MODE = False
        assert self.get_program_dram_addr() <= self.program_limit, "program arena overflow"
        self.prog[name] = addr
        self.flops[name] = self._flops_acc - flops0
        if size > (1 << 20):
            print(f"[compile {name}] primary {size // 32} instr ({size / 2**20:.1f} MB) @0x{addr:X}, {time.time() - t0:.1f}s")
        return addr

    def front_compile(self):
        """vision -> projector -> image scatter -> prefill -> V^T build as ONE stream: one launch,
        no host step in between (everything the host writes for them is in DRAM before the launch)."""
        t0 = time.time()
        self._compile("front", lambda: [self.emit[n]() for n in FRONT], parallel=True)
        self._report_programs("front (merged)", t0)

    def _run_transient(self, emit, timeout):
        """Capture one op group into the (unallocated) top of the program arena and run it now."""
        global _SILENT_MODE
        _SILENT_MODE = True
        try:
            self.clear_inst_id()
            self.start_capture()
            emit()
            self.stop_capture()
            self.generate_instruction_halt()
            addr = self.get_program_dram_addr()
            self.write_captured_instructions_to_dram(addr)
            self.clear_capture_buffer()
        finally:
            _SILENT_MODE = False
        return self._exec_addr(addr, timeout)

    def _exec_addr(self, addr, timeout=300.0):
        t0 = time.perf_counter()
        self.start_execute_from_dram(addr)
        self.wait_queue(timeout)
        wall = time.perf_counter() - t0
        us = self.report_latency_in_us()
        wrap = (2 ** 32) * self._clock_period_ns / 1e3      # 32-bit cycle counter wraps (~24 s)
        while us + wrap / 2 < wall * 1e6:
            us += wrap
        return us

    def _exec(self, name, timeout=300.0):
        if name in self.wprog:                  # workers first, every run: they halt with the program
            self.sched.start_workers(self.wprog[name])
        us = self._exec_addr(self.prog[name], timeout)
        self.hw_us[name] = us
        self.done_flops[name] = self.done_flops.get(name, 0) + self.flops.get(name, 0)
        return us

    def _report_programs(self, what, t0):
        used = self.get_program_dram_addr() - self.program_base
        line = f"{what} compiled in {time.time() - t0:.1f}s, primary program DRAM {used / 2**20:.1f} MB"
        if self.NE > 1:
            line += "; workers " + ", ".join(f"{w.get_program_dram_usage() / 2**20:.1f}" for w in self.sched.workers) + " MB"
        print(line)

    # ---------------------------------------------------------------- Strassen matmul
    # nn_lib.strassen_matmul_core_dram (see nn_lib §10 for how it works and its limits). Here:
    # the weight tree per layer, the private scratch, and the rows a level cannot take.

    def _st_node(self, W, b, L, scr):
        """One bf16 layer's Strassen weights (stored fp16 leaves); None when the shape allows no level."""
        if L == 0:
            return None
        return {"tree": strassen_weight_tree(W, b, L, self._store, self._store), "L": L, "scr": scr}

    def _st_scratch(self, scr, uses):
        """Private scratch for every depth. uses: [(rows, K, N, L)] of the layers sharing it."""
        self.st_rows = getattr(self, "st_rows", {})
        self.st_rows[scr] = max((u[0] for u in uses), default=0)       # most rows one call may take (_st_rows checks)
        for d in range(max((u[3] for u in uses), default=0)):
            live = [strassen_scratch_elements(m, K, N, L)[d] for m, K, N, L in uses if L > d]
            self._palloc(f"{scr}_X{d}", max(x for x, _ in live))
            self._palloc(f"{scr}_P{d}", max(p for _, p in live))

    def _st_rows(self, E, n, K, N, A, node, OUT, native, act=None):
        """One layer on n rows: Strassen on the largest multiple of 2^L rows, the plain matmul
        native(rows, A, OUT) on what is left (it reads its row count from E.r_M).
        act: the layer's fused activation (matmat_mul_core arguments), or None."""
        L, B = node["L"], self.pbuf[E.e]
        ns = n - n % (1 << L)
        assert ns <= self.st_rows[node["scr"]], f"Strassen scratch {node['scr']} holds {self.st_rows[node['scr']]} rows, asked for {ns}"
        if ns:
            self._flops_acc += 7 ** L * 2 * (ns >> L) * (K >> L) * (N >> L)
            strassen_matmul_core_dram(E.ue, ns, K, N, A, node["tree"], OUT,
                                      [(B[f"{node['scr']}_X{d}"], B[f"{node['scr']}_P{d}"]) for d in range(L)],
                                      activation=act or None, identity_addr=self.buf["IDENTITY"] if act else None)
        if n > ns:
            keep, E.r_M = E.r_M, E.ue.alloc_isa_reg()
            E.ue.generate_instruction_add_set(E.r_M, n - ns)
            native(n - ns, A + ns * K * BPE, OUT + ns * N * BPE)
            E.ue.release_isa_reg()
            E.r_M = keep

    # ---------------------------------------------------------------- vision: weights

    def vision_weight_init(self, ref, shapes):
        """Upload the SigLIP2 tower in bf16. `shapes`: unique (grid_h, grid_w) of the input."""
        w = {k: v.float().cpu() for k, v in ref.w.items() if k.startswith(VIS)}
        q_scale = math.sqrt(VDP / VD)
        st = self._store

        def rows(t, n):       # pad a Linear's output rows / a bias
            out = torch.zeros((n,) + tuple(t.shape[1:]))
            out[: t.shape[0]] = t
            return out

        def cols(t, n):       # pad a Linear's input columns
            out = torch.zeros(t.shape[0], n)
            out[:, : t.shape[1]] = t
            return out

        # Strassen layers: the 7 weight combinations replace the plain weight unless some image has a
        # row count the level cannot split (those rows then run the plain matmul).
        Lv = {"o": st_level(VOW, VH) if "v.o" in ST_OPS else 0, "fc2": st_level(VIP, VH) if "v.fc2" in ST_OPS else 0}
        self.v_st = [(max(gh * gw for gh, gw in shapes), K, VH, Lv[op]) for op, K in (("o", VOW), ("fc2", VIP)) if Lv[op]]
        self.pj_level = st_level(PJ_HID, PJ_OUT) if "pj.fc2" in ST_OPS else 0
        if self.pj_level:                           # the projector shares the vision scratch (one "SV" set per engine)
            self.v_st.append((PJ_ST_ROWS, PJ_HID, PJ_OUT, self.pj_level))
        plain = lambda op: not Lv[op] or any((gh * gw) % (1 << Lv[op]) for gh, gw in shapes)
        split = lambda t, parts: [st(c.contiguous()) for c in t.split(VIP // parts, dim=1)]
        self.vw = {"patch_w": st(w[VIS + "embeddings.patch_embedding.weight"]),
                   "patch_b": st(w[VIS + "embeddings.patch_embedding.bias"]),
                   "post_w": st(w[VIS + "post_layernorm.weight"]),
                   "post_b": st(w[VIS + "post_layernorm.bias"]),
                   "layers": [], "pos": {}}
        for li in range(VDEPTH):
            p = f"{VIS}encoder.layers.{li}."
            a = p + "self_attn."
            # V has no bias on the device: softmax rows sum to 1, so P.(V + b_v) = P.V + b_v, and
            # b_v goes through o_proj as a constant -> part of the o_proj bias.
            o_b = w[a + "out_proj.bias"] + w[a + "out_proj.weight"] @ w[a + "v_proj.bias"]
            w_o = cols(w[a + "out_proj.weight"], VOW)
            Lo, Lf = (Lv["o"], Lv["fc2"]) if st_on(li) else (0, 0)
            parts = 1 if Lf else VMLP                   # Strassen takes fc2 whole
            self.vw["layers"].append({
                "ln1_w": st(w[p + "layer_norm1.weight"]), "ln1_b": st(w[p + "layer_norm1.bias"]),
                "q": st(w[a + "q_proj.weight"] * q_scale), "q_b": st(w[a + "q_proj.bias"] * q_scale),
                "k": st(w[a + "k_proj.weight"]), "k_b": st(w[a + "k_proj.bias"]),
                "v": st(w[a + "v_proj.weight"]),
                "o": st(w_o) if plain("o") or not Lo else None, "o_b": st(o_b),
                "st_o": self._st_node(w_o, o_b, Lo, "SV"),
                "st_fc2": self._st_node(cols(w[p + "mlp.fc2.weight"], VIP), w[p + "mlp.fc2.bias"], Lf, "SV"),
                "ln2_w": st(w[p + "layer_norm2.weight"]), "ln2_b": st(w[p + "layer_norm2.bias"]),
                "fc1": st(rows(w[p + "mlp.fc1.weight"], VIP)), "fc1_b": st(rows(w[p + "mlp.fc1.bias"], VIP)),
                "fc2": split(cols(w[p + "mlp.fc2.weight"], VIP), parts) if plain("fc2") or not Lf else None, "fc2_b": st(w[p + "mlp.fc2.bias"]),
                "mlp_parts": parts,
            })
            if p + "adapter.adapter_down.weight" in w:      # a parallel adapter on the block (alpamini): see _encoder_steps
                d = p + "adapter.adapter_"
                assert w[d + "down.weight"].shape[0] % UE_VECTOR_SIZE == 0, "adapter rank must be whole 64-lane blocks"
                self.vw["layers"][-1]["ad"] = {
                    "rank": w[d + "down.weight"].shape[0],
                    "ln_w": st(w[d + "norm.weight"]), "ln_b": st(w[d + "norm.bias"]),
                    "down": st(w[d + "down.weight"]), "down_b": st(w[d + "down.bias"]),
                    "up": st(w[d + "up.weight"]), "up_b": st(w[d + "up.bias"])}
        # Learned 16x16 position grid, resized per shape on the host (a constant of the shape).
        for gh, gw in shapes:
            pos = ref.vision_pos_embed(torch.tensor([[1, gh, gw]])).float().cpu()
            self.vw["pos"][(gh, gw)] = st(rows(pos, _pad_seq(gh * gw)))
        note = "".join(f", Strassen level {L} on {'o_proj' if K == VOW else 'fc2' if K == VIP else 'projector fc2'}" for _, K, _, L in self.v_st)
        print(f"vision weights stored (bf16{note}): params DRAM {self.get_params_dram_usage() / 2**20:.0f} MB")

    # ---------------------------------------------------------------- vision: tensors

    def vision_tensor_init(self, grids):
        """grids: [(grid_h, grid_w)] per image, in prompt order."""
        self.images = []
        pix_off = out_off = 0
        for gh, gw in grids:
            n = gh * gw
            self.images.append(dict(key=(gh, gw), n=n, N=_pad_seq(n), pix_off=pix_off, out_off=out_off))
            pix_off += _pad_seq(n)
            out_off += n
        self.total_real = out_off
        NM = max(im["N"] for im in self.images)
        b = self.buf
        b["IDENTITY"] = self._alloc(UE_VECTOR_SIZE * UE_VECTOR_SIZE)
        self.dma_to_accelerator_memory(b["IDENTITY"], torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16).flatten())
        b["PIX"] = self._alloc(pix_off * PATCH_DIM)
        b["OUT"] = self._alloc(out_off * VH, zero=True)
        for name in ("EMB", "IO_A", "IO_B", "NORM", "O_PROJ", "RESID", "MLP_OUT", "POST"):
            self._palloc(name, NM * VH)
        self._palloc("MLP", NM * VIP)
        # q/k token-major [N, VN*128] and head-major [VN, N, 128]. Only the 72 real lanes of a
        # slot are ever written, at shape-independent offsets, so the pad lanes are zeroed once.
        for name in ("Q", "K", "Q_HM", "K_HM"):
            self._palloc(name, NM * VN * VDP)
        self._palloc("VV_T", VN * VD * NM)              # V^T of every head: [VN*72, N], head h = rows [72h, 72h + 72)
        self._palloc("ATTN", NM * VOW)                  # [N, VOW]: lanes past VN*72 stay zero
        self._palloc("ATTN_SCRATCH", NM * NM + NM * VDP)
        self._st_scratch("SV", self.v_st)
        self.mask = {}
        for im in self.images:
            if im["key"] in self.mask:
                continue
            N, n = im["N"], im["n"]
            bias = torch.zeros(N, dtype=torch.bfloat16)        # the same for every query row
            bias[n:] = MASK_VALUE
            self.mask[im["key"]] = self._alloc(N)
            self.dma_to_accelerator_memory(self.mask[im["key"]], bias)
        print(f"vision tensors: {(self.get_tensor_dram_addr() - self.tensor_base) / 2**20:.0f} MB shared "
              f"({len(self.images)} images, {self.total_real} patches)")

    def vision_upload_pixels(self, pixel_values):
        """pixel_values (total_real, 768) -> per-image padded slots; pad rows repeat real rows."""
        for im in self.images:
            px = pixel_values[im["out_off"] : im["out_off"] + im["n"]]
            reps = -(-im["N"] // im["n"])
            slot = px.repeat(reps, 1)[: im["N"]].to(torch.bfloat16).contiguous()
            self.dma_to_accelerator_memory(self.buf["PIX"] + im["pix_off"] * PATCH_DIM * BPE, slot.flatten())

    # ---------------------------------------------------------------- vision: op emitters

    def _prime(self, E, N):
        """Runtime registers of one image's ops on engine E."""
        ue = E.ue
        ue.reset_isa_reg_counter()
        E.r_M = ue.alloc_isa_reg()
        ue.generate_instruction_add_set(E.r_M, N)
        E.r_row = ue.alloc_isa_reg()                          # row pitch of the head-padded q/k/v
        ue.generate_instruction_add_set(E.r_row, VN * VDP)

    def _mm(self, E, M, K, N, A, W, OUT, bias, gelu=False, strip=False):
        kw = dict(strip_cols=VD, strip_out_stride=VDP, gpr_out_row_stride_reg=E.r_row) if strip else {}
        self._flops_acc += 2 * M * K * N
        E.ue.matmat_mul_core(M=M, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=W, OUTPUT_DRAM_ADDR=OUT,
                             C_DRAM_ADDR=bias, bias_mode="broadcast_N", gelu_enable=gelu,
                             gpr_M_reg=E.r_M, **kw)

    @staticmethod
    def _transpose_10(ue, src, dst, d0, d1, last):
        """[d0, d1, last] -> [d1, d0, last] by strided gather (strided scatter is wrong on device)."""
        step = _fit_rows(d0, last)                    # d0 (one bounce) unless the live bank is smaller
        for i1 in range(d1):
            for a in range(0, d0, step):
                t = min(step, d0 - a)
                ue.accelerator_memory_to_sram(
                    accelerator_dram_address=src + (a * d1 + i1) * last * BPE, sram_address=0x00000,
                    element_size=t * last, stride_bytes_per_chunk=last * BPE, stride_jump_bytes=d1 * last * BPE)
                ue.sram_to_accelerator_memory(
                    sram_address=0x00000, accelerator_dram_address=dst + (i1 * d0 + a) * last * BPE,
                    element_size=t * last)

    def _attention_head(self, E, n, N, q, k, v_t, bias, out, out_row_stride):
        """One head: softmax(Q K^T / sqrt(128) + bias) V, v_t = its V^T [72, N]. Q.K^T contracts over the padded 128,
        P.V writes the real 72 lanes at the caller's row pitch (LocateAnything's split_hd).
        n real query rows against N (128-aligned) keys: pad rows are keys only, and masked."""
        ue, regs = E.ue, []

        def reg(val):
            r = ue.alloc_isa_reg()
            regs.append(r)
            ue.generate_instruction_add_set(r, val)
            return r

        batch_reg, seq_reg, qk_reg, v_reg, stride_reg = reg(n), reg(N), reg(VDP), reg(VD), reg(out_row_stride)
        want = lambda p: p in self._vattn_parts or ("attn" in self._vattn_parts and p in ATTN)    # --probe times the parts apart
        self._flops_acc += 2 * n * VDP * N * want("score") + 2 * n * N * VD * want("pv")
        score = self.pbuf[E.e]["ATTN_SCRATCH"]
        scaled_q = score + N * N * BPE
        if want("scale"):
            ue.eltwise_core_dram(M=n, N=VDP, dram_a=q, dram_b=None, dram_out=scaled_q,
                                 mode=UE_MODE.MUL_BROADCAST, scalar=1.0 / math.sqrt(VDP), gpr_M_reg=batch_reg)
        if want("score"):       # bias = one row (it only hides the pad keys): loaded once, not per query row
            ue.matmat_mul_core(M=n, K=VDP, N=N, A_DRAM_ADDR=scaled_q, B_DRAM_ADDR=k, OUTPUT_DRAM_ADDR=score,
                               softmax_enable=True, softmax_epsilon=SOFTMAX_EPSILON, C_DRAM_ADDR=bias, bias_mode="broadcast_N",
                               gpr_M_reg=batch_reg)      # K, N fixed: one strided write-back, not a DMA per row
        if want("pv"):
            ue.matmat_mul_core(M=n, K=N, N=VD, A_DRAM_ADDR=score, B_DRAM_ADDR=v_t, OUTPUT_DRAM_ADDR=out,
                               gpr_M_reg=batch_reg, gpr_K_reg=seq_reg, gpr_N_reg=v_reg,
                               gpr_out_row_stride_reg=stride_reg)
        for _ in regs:
            ue.release_isa_reg()

    def _encoder_steps(self, E, key, n, N):
        """The encoder for one shape on engine E's private buffers, as
        [(label, emit, check_addr, check_shape)]. The compiled stream and the staged runner both
        replay this list, so they cannot drift apart.
        Every row-wise op runs on the n real rows only; the pad rows [n, N) exist as attention
        KEYS alone (zero / stale-finite K and V rows behind a -1e38 bias)."""
        b, ue, steps = self.pbuf[E.e], E.ue, []
        head_bytes = N * VDP * BPE

        def add(label, emit, addr=None, shape=None):
            steps.append((label, emit, addr, shape))

        for li in range(VDEPTH):
            la = self.vw["layers"][li]
            h_in, h_out = (b["IO_A"], b["IO_B"]) if li % 2 == 0 else (b["IO_B"], b["IO_A"])
            L = f"L{li}"
            add(f"{L}.norm1", lambda h_in=h_in, la=la: ue.layer_norm_core_dram(epsilon=VIS_LN_EPS,
                M=n, N=VH, A_DRAM_ADDR=h_in, OUTPUT_DRAM_ADDR=b["NORM"],
                GAMMA_DRAM_ADDR=la["ln1_w"], BETA_DRAM_ADDR=la["ln1_b"]), b["NORM"], (n, VH))
            for pj in "qk":
                dst = b[pj.upper()]
                add(f"{L}.{pj}_proj", lambda pj=pj, la=la, dst=dst: self._mm(
                    E, n, VH, VN * VD, b["NORM"], la[pj], dst, la[pj + "_b"], strip=True), dst, (n, VN * VDP))

            def v_t(la=la):     # V^T = W_v . X^T in one matmul (A = the weight, B = the rows): the layout P.V reads,
                r = ue.alloc_isa_reg()      # with no head pad, permute or transpose (--probe: 57.8 -> 50.2 ms)
                ue.generate_instruction_add_set(r, VN * VD)
                self._flops_acc += 2 * VN * VD * VH * N
                ue.matmat_mul_core(M=VN * VD, K=VH, N=N, A_DRAM_ADDR=la["v"], B_DRAM_ADDR=b["NORM"],
                                   OUTPUT_DRAM_ADDR=b["VV_T"], C_DRAM_ADDR=None, bias_mode="broadcast_N", gpr_M_reg=r)
                ue.release_isa_reg()
            add(f"{L}.v_t", v_t, b["VV_T"], (VN * VD, N))
            for pj in "QK":
                add(f"{L}.perm_{pj.lower()}", lambda pj=pj: self._transpose_10(
                    ue, b[pj], b[pj + "_HM"], d0=N, d1=VN, last=VDP), b[pj + "_HM"], (VN * N, VDP))
            for h in range(VN):
                last = h == VN - 1
                add(f"{L}.attn_h{h}", lambda h=h: self._attention_head(
                    E, n, N, b["Q_HM"] + h * head_bytes, b["K_HM"] + h * head_bytes, b["VV_T"] + h * VD * N * BPE,
                    self.mask[key], b["ATTN"] + h * VD * BPE, out_row_stride=VOW),
                    b["ATTN"] if last else None, (n, VOW) if last else None)
            o_mm = lambda rows, a, o, la=la: self._mm(E, rows, VOW, VH, a, la["o"], o, la["o_b"])
            fc2_mm = lambda rows, a, o, la=la: self._mm(E, rows, VIP, VH, a, la["fc2"][0], o, la["fc2_b"])
            if la["st_o"]:
                o_mm = lambda rows, a, o, la=la, f=o_mm: self._st_rows(E, rows, VOW, VH, a, la["st_o"], o, f)
            if la["st_fc2"]:
                fc2_mm = lambda rows, a, o, la=la, f=fc2_mm: self._st_rows(E, rows, VIP, VH, a, la["st_fc2"], o, f)
            add(f"{L}.o_proj", lambda f=o_mm: f(n, b["ATTN"], b["O_PROJ"]), b["O_PROJ"], (n, VH))
            add(f"{L}.norm2", lambda h_in=h_in, la=la: layer_norm_core_dram_post_add(
                ue, epsilon=VIS_LN_EPS, M=n, N=VH, A_DRAM_ADDR=h_in, B_DRAM_ADDR=b["O_PROJ"],
                ADDOUTPUT_DRAM_ADDR=b["RESID"], NORMOUTPUT_DRAM_ADDR=b["NORM"],
                GAMMA_DRAM_ADDR=la["ln2_w"], BETA_DRAM_ADDR=la["ln2_b"]), b["NORM"], (n, VH))
            parts = la["mlp_parts"]
            KP = VIP // parts                           # hidden lanes of one part; part j is rows [N] x [KP] of MLP

            def fc1(la=la, parts=parts, KP=KP):
                for j in range(parts):
                    self._mm(E, n, VH, KP, b["NORM"], la["fc1"] + j * KP * VH * BPE, b["MLP"] + j * N * KP * BPE,
                             la["fc1_b"] + j * KP * BPE, gelu=True)

            def fc2(la=la, parts=parts, KP=KP, whole=fc2_mm):
                if parts == 1:
                    return whole(n, b["MLP"], b["MLP_OUT"])
                acc = b["MLP_OUT"] if parts % 2 else b["NORM"]      # the running sum ends in MLP_OUT
                self._mm(E, n, KP, VH, b["MLP"], la["fc2"][0], acc, la["fc2_b"])
                for j in range(1, parts):
                    nxt = b["NORM"] if acc == b["MLP_OUT"] else b["MLP_OUT"]
                    self._mm(E, n, KP, VH, b["MLP"] + j * N * KP * BPE, la["fc2"][j], b["O_PROJ"], None)
                    eltwise_add_core_dram(ue, size=n * VH, A_DRAM_ADDR=acc, B_DRAM_ADDR=b["O_PROJ"], OUTPUT_DRAM_ADDR=nxt)
                    acc = nxt

            add(f"{L}.fc1", fc1, b["MLP"], (n, KP))
            add(f"{L}.fc2", fc2, b["MLP_OUT"], (n, VH))
            ad, tail = la.get("ad"), b["MLP_OUT"]
            if ad:
                # Parallel adapter: block output += up(gelu(down(LayerNorm(block input)))). The buffers
                # are the ones the block is done with: NORM (norm, then the sum), MLP (the rank-wide
                # hidden rows), O_PROJ (the adapter's output).
                add(f"{L}.ad_norm", lambda h_in=h_in, ad=ad: ue.layer_norm_core_dram(epsilon=ADAPTER_LN_EPS,
                    M=n, N=VH, A_DRAM_ADDR=h_in, OUTPUT_DRAM_ADDR=b["NORM"],
                    GAMMA_DRAM_ADDR=ad["ln_w"], BETA_DRAM_ADDR=ad["ln_b"]), b["NORM"], (n, VH))
                add(f"{L}.ad_down", lambda ad=ad: self._mm(E, n, VH, ad["rank"], b["NORM"], ad["down"], b["MLP"],
                                                         ad["down_b"], gelu=True), b["MLP"], (n, ad["rank"]))
                add(f"{L}.ad_up", lambda ad=ad: self._mm(E, n, ad["rank"], VH, b["MLP"], ad["up"], b["O_PROJ"], ad["up_b"]),
                    b["O_PROJ"], (n, VH))
                add(f"{L}.ad_add", lambda: eltwise_add_core_dram(
                    ue, size=n * VH, A_DRAM_ADDR=b["MLP_OUT"], B_DRAM_ADDR=b["O_PROJ"], OUTPUT_DRAM_ADDR=b["NORM"]),
                    b["NORM"], (n, VH))
                tail = b["NORM"]
            add(f"{L}.out", lambda h_out=h_out, tail=tail: eltwise_add_core_dram(
                ue, size=n * VH, A_DRAM_ADDR=b["RESID"], B_DRAM_ADDR=tail, OUTPUT_DRAM_ADDR=h_out),
                h_out, (n, VH))
        final = b["IO_A"] if VDEPTH % 2 == 0 else b["IO_B"]
        add("post_norm", lambda: ue.layer_norm_core_dram(epsilon=VIS_LN_EPS,
            M=n, N=VH, A_DRAM_ADDR=final, OUTPUT_DRAM_ADDR=b["POST"],
            GAMMA_DRAM_ADDR=self.vw["post_w"], BETA_DRAM_ADDR=self.vw["post_b"]), b["POST"], (n, VH))
        return steps

    def _emit_pre(self, E, im):
        """Patch embed (768 -> 1152, bias) + learned position table -> layer-0 input."""
        b, N = self.pbuf[E.e], im["n"]            # real rows only
        self._prime(E, N)
        self._mm(E, N, PATCH_DIM, VH, self.buf["PIX"] + im["pix_off"] * PATCH_DIM * BPE,
                 self.vw["patch_w"], b["EMB"], self.vw["patch_b"])
        eltwise_add_core_dram(E.ue, size=N * VH, A_DRAM_ADDR=b["EMB"],
                              B_DRAM_ADDR=self.vw["pos"][im["key"]], OUTPUT_DRAM_ADDR=b["IO_A"])

    def _emit_post(self, E, im, rows_per_chunk=128):
        """POST[:n] -> the image's rows of VIS_OUT (whole rows; 1152 lanes = 18 SRAM rows each)."""
        src, dst = self.pbuf[E.e]["POST"], self.buf["OUT"] + im["out_off"] * VH * BPE
        rows_per_chunk = _fit_rows(rows_per_chunk, VH)
        for r0 in range(0, im["n"], rows_per_chunk):
            take = min(rows_per_chunk, im["n"] - r0)
            E.ue.accelerator_memory_to_sram(accelerator_dram_address=src + r0 * VH * BPE,
                                            sram_address=0x00000, element_size=take * VH)
            E.ue.sram_to_accelerator_memory(sram_address=0x00000,
                                            accelerator_dram_address=dst + r0 * VH * BPE, element_size=take * VH)

    @staticmethod
    def _vkind(label):
        tail = label.split(".")[-1]
        if "norm" in tail:
            return "norm"
        if tail.startswith("perm"):
            return "perm"
        if tail.startswith("attn"):
            return "attn"
        return "elt" if tail in ("out", "ad_add") else "mm"

    def _emit_image(self, E, i, only=None):
        """only (profiling): emit just the ops of one kind -- "io" | "norm" | "mm" | "perm" | "attn" | "elt"."""
        im = self.images[i]
        if only in (None, "io"):
            self._emit_pre(E, im)
        else:
            self._prime(E, im["n"])
        for label, op, _, _ in self._encoder_steps(E, im["key"], im["n"], im["N"]):
            if only is None or self._vkind(label) == only:
                op()
        if only in (None, "io"):
            self._emit_post(E, im)

    def profile_vision(self):
        """Where the vision stage spends its time: re-run it with only one kind of op emitted (same
        images per engine). Timing only -- it leaves garbage behind, so call it after the real run."""
        full = self.hw_us["vision"]
        variants = [("patch embed + copy out", "io", None), ("layer norms (norm2 adds the residual)", "norm", None),
                    ("matmuls (q/k/V^T/o/fc1/fc2)", "mm", None), ("q/k head permutes", "perm", None),
                    ("attn: scale + scores + P.V", "attn", ("attn",)),
                    ("final residual add", "elt", None)]
        print(f"\nprofile: vision = {full / 1e6:.1f} s on {self.NE} engine{'s' if self.NE > 1 else ''} "
              f"(each line re-runs the stage with one kind of op)")
        for label, only, parts in variants:
            self._vattn_parts = parts or ("attn",)
            name = f"prof_vision_{label}"
            self._compile(name, lambda only=only: self._round(
                lambda E: [self._emit_image(E, i, only) for i in self.assign[E.e]]), parallel=True)
            us = self._exec(name, timeout=3600.0)
            print(f"  {label:38s} {us / 1e6:6.2f} s  ({100 * us / (full or 1):4.0f}% of the stage)")
        self._vattn_parts = ("attn",)

    # ---------------------------------------------------------------- vision: compile / run

    def assign_images(self, image_ids):
        """Whole images per engine, longest first onto the least-loaded engine. Cost ~ N^1.1
        (measured single-engine: 20.0 s at 768 rows, 9.3 s at 384). -> image ids per engine."""
        load, assign = [0.0] * self.NE, [[] for _ in range(self.NE)]
        for i in sorted(image_ids, key=lambda i: -self.images[i]["N"]):
            e = min(range(self.NE), key=lambda e: load[e])
            assign[e].append(i)
            load[e] += self.images[i]["N"] ** 1.1
        return assign

    # Measured 2026-11-18, 8 engines: one image through the tower ~ 12.1 ms x N^1.1 (18.1 s at
    # N = 768, 8.5 s at 384); the projector ~ 4.15 ms per image token.
    VIS_MS, PJ_MS = 12.1, 4.15

    def image_tokens(self, i):
        """Image i -> (first token, token count) in IMG."""
        im = self.images[i]
        assert im["out_off"] % MERGE2 == 0 and im["n"] % MERGE2 == 0
        return im["out_off"] // MERGE2, im["n"] // MERGE2

    def plan_images(self, image_ids):
        """-> (assign, early, late). Whole images cannot be dealt out evenly (two large ones take
        ~1.1 s longer than one large + two small), so an engine that would wait projects its own
        images while the others still encode -- early[e]: image ids, as many as fit without making
        it the last to finish. late[e]: [(first token, count)], the remaining tokens split evenly;
        they run as a second round (they read image rows other engines wrote)."""
        assign = self.assign_images(image_ids)
        load = [sum(self.VIS_MS * self.images[i]["N"] ** 1.1 for i in a) for a in assign]
        end, early, rest = max(load) * 1.002, [[] for _ in assign], []
        for e, a in enumerate(assign):
            for i in a:
                cost = self.PJ_MS * self.image_tokens(i)[1]
                if load[e] + cost <= end and self.NE > 1:
                    early[e].append(i)
                    load[e] += cost
                else:
                    rest.append(i)
        ranges = [self.image_tokens(i) for i in sorted(rest)]
        base, rem = divmod(sum(n for _, n in ranges), self.NE)
        late, e, room = [[] for _ in assign], 0, base + (rem > 0)
        for t0, n in ranges:
            while n:
                take = min(n, room)
                if take:
                    late[e].append((t0, take))
                t0, n, room = t0 + take, n - take, room - take
                if room == 0 and e + 1 < self.NE:
                    e += 1
                    room = base + (e < rem)
        return assign, early, late

    def emit_vision(self, assign, early):
        """Round 1: every engine encodes its images, then projects the ones in early."""
        self._round(lambda E: [self._emit_image(E, i) for i in assign[E.e]]
                    + [self.emit_projector(E, *self.image_tokens(i)) for i in early[E.e]])

    def emit_late(self, late):
        """Round 2: the image tokens round 1 left."""
        self._round(lambda E: [self.emit_projector(E, t0, n) for t0, n in late[E.e]])

    def vision_compile(self, image_ids):
        t0 = time.time()
        self.assign, self.early, self.late = self.plan_images(image_ids)
        self._compile("vision", lambda: self.emit_vision(self.assign, self.early), parallel=True)
        if self.NE > 1:
            print("vision images per engine: " + " | ".join(",".join(map(str, a)) or "-" for a in self.assign))
            print("  projected in the same round: " + " | ".join(",".join(map(str, a)) or "-" for a in self.early)
                  + f"; {sum(n for l in self.late for _, n in l)} tokens left for the projector round")
        self._report_programs("vision", t0)

    def vision_read(self, i):
        im = self.images[i]
        return self.dma_from_accelerator_memory(self.buf["OUT"] + im["out_off"] * VH * BPE, (im["n"], VH)).float()

    # ---------------------------------------------------------------- vision: sharded (every image split across engines)
    # Whole images per engine leave engines idle when one image dominates: with the frame cache at
    # 10 Hz a plan's new frames are 1 front tele (768 rows) + 1 front wide + 4 small ones, and the
    # tele frame alone set the round (13.3 s while the other engines finished in 1-2 s). The
    # sharded stream treats the set's images as ONE row space (image k at rows [off_k, off_k + N_k),
    # pad rows included) and runs the tower the way the prefill runs the LM, two rounds a layer:
    #   A  row shard   equal 64-row slices: the previous layer's tail (o_proj, norm2, MLP, adapter,
    #                  residual) + this layer's norm1 and q / k (token-major, shared SQ / SK) and the
    #                  slice's V^T COLUMNS (shared SVVT, N-shard write with the image's row pitch)
    #   B  query shard equal-cost query-row slices (cost ~ rows x the image's key count), all heads:
    #                  gather the head's Q rows and K, scores + P.V -> shared SATTN rows
    # then one more A (the last tail + post-norm -> the real rows of OUT) and one projector round
    # (tokens split evenly). An engine only ever writes whole rows (SQ / SK / SATTN / OUT rows are
    # whole 128-byte lines) or V^T column blocks of 64 elements at 64-element offsets, so no two
    # engines share a DRAM line inside a round, and everything read across engines was written in
    # an earlier round. The private IO buffers keep an engine's rows from one layer to the next.
    SH_ROWS, SH_QROWS, SH_CHUNK = 64, 32, 640       # round A slice unit, round B block, rows per op call (Strassen holds 720)

    def vision_shard_init(self):
        """Shared and private buffers of the sharded stream, sized for every image at once."""
        if "SQ" in self.buf:
            return
        R = sum(im["N"] for im in self.images)
        for name, n in (("SQ", R * VN * VDP), ("SK", R * VN * VDP), ("SATTN", R * VOW), ("SVVT", VN * VD * R)):
            self.buf[name] = self._alloc(n, zero=True)          # zero: the 64 pad lanes of a q / k slot stay 0
        self.sh_rows_max = -(-R // (self.SH_ROWS * self.NE)) * self.SH_ROWS
        for name in ("SIO_A", "SIO_B"):
            self._palloc(name, self.sh_rows_max * VH)
        assert self.get_tensor_dram_addr() <= self.tensor_limit
        print(f"vision shard buffers: {4 * R * VN * VDP + 2 * R * VOW + 2 * VN * VD * R >> 20} MB shared, "
              f"{2 * self.sh_rows_max * VH * BPE >> 20} MB per engine")

    def plan_vision_shards(self, image_ids):
        """image_ids -> the plan emit_vision_sharded runs: row space, row slices, query slices, projector ranges."""
        ims = [self.images[i] for i in image_ids]
        offs, g = [], 0
        for im in ims:
            offs.append(g)
            g += im["N"]
        R = g
        rows = self._split(R, self.SH_ROWS)
        # round B: query blocks of real rows, weighted by keys (+ a fixed per-row part), cut into NE runs
        blocks = [(k, q0, min(self.SH_QROWS, im["n"] - q0)) for k, im in enumerate(ims) for q0 in range(0, im["n"], self.SH_QROWS)]
        w = [qn * (ims[k]["N"] + 2 * VDP) for k, _, qn in blocks]
        total, acc, attn = sum(w), 0.0, [[] for _ in range(self.NE)]
        for (k, q0, qn), wt in zip(blocks, w):
            e = min(self.NE - 1, int((acc + wt / 2) * self.NE / total))
            acc += wt
            items = attn[e]
            if items and items[-1][0] == k and items[-1][2] == q0:
                items[-1][2] = q0 + qn
            else:
                items.append([k, q0, q0 + qn])
        loads = [sum((q1 - q0) * (ims[k]["N"] + 2 * VDP) for k, q0, q1 in a) for a in attn]
        # projector: every token of the set, split evenly (a call stays inside one image)
        ranges = [self.image_tokens(i) for i in image_ids]
        base, rem = divmod(sum(n for _, n in ranges), self.NE)
        pj, e, room = [[] for _ in range(self.NE)], 0, base + (rem > 0)
        for t0, n in ranges:
            while n:
                take = min(n, room)
                if take:
                    pj[e].append((t0, take))
                t0, n, room = t0 + take, n - take, room - take
                if room == 0 and e + 1 < self.NE:
                    e += 1
                    room = base + (e < rem)
        return dict(ids=list(image_ids), ims=ims, offs=offs, R=R, rows=rows, attn=attn, pj=pj,
                    balance=(max(c for _, c in rows) * self.NE / R, max(loads) * self.NE / total))

    @staticmethod
    def _segments(plan, g0, g1):
        """Global rows [g0, g1) -> [(image k, first row in the image, end row, offset in the range)]."""
        out = []
        for k, (im, off) in enumerate(zip(plan["ims"], plan["offs"])):
            a, b = max(g0, off), min(g1, off + im["N"])
            if a < b:
                out.append((k, a - off, b - off, a - g0))
        return out

    def emit_vision_sharded(self, plan):
        assert self.sh_rows_max >= max(c for _, c in plan["rows"])
        for li in range(VDEPTH + 1):
            self._round(lambda E, li=li: self._shard_rows(E, plan, li))
            if li < VDEPTH:
                self._round(lambda E, li=li: self._shard_attn(E, plan, li))
        self._round(lambda E: [self.emit_projector(E, t0, n) for t0, n in plan["pj"][E.e]])

    def _shard_rows(self, E, plan, li):
        """Round A of layer li (li == VDEPTH: the last tail + post-norm + copy-out) on E's row slice."""
        g0, cnt = plan["rows"][E.e]
        if cnt == 0:
            return
        b, sb, ue = self.pbuf[E.e], self.buf, E.ue
        self._prime(E, min(cnt, self.SH_CHUNK))
        r_vm, r_vs = ue.alloc_isa_reg(), ue.alloc_isa_reg()
        ue.generate_instruction_add_set(r_vm, VN * VD)
        IO = (b["SIO_A"], b["SIO_B"])
        for c0 in range(0, cnt, self.SH_CHUNK):
            n, G = min(self.SH_CHUNK, cnt - c0), g0 + c0
            segs = self._segments(plan, G, G + n)
            if li == 0:                                                     # patch embed + position table
                for k, a, _e, c in segs:
                    im, sn = plan["ims"][k], _e - a
                    ue.generate_instruction_add_set(E.r_M, sn)
                    self._mm(E, sn, PATCH_DIM, VH, sb["PIX"] + (im["pix_off"] + a) * PATCH_DIM * BPE,
                             self.vw["patch_w"], b["EMB"] + c * VH * BPE, self.vw["patch_b"])
                    eltwise_add_core_dram(ue, size=sn * VH, A_DRAM_ADDR=b["EMB"] + c * VH * BPE,
                                          B_DRAM_ADDR=self.vw["pos"][im["key"]] + a * VH * BPE,
                                          OUTPUT_DRAM_ADDR=IO[0] + (c0 + c) * VH * BPE)
            ue.generate_instruction_add_set(E.r_M, n)
            if li > 0:
                self._shard_tail(E, li - 1, n, G, IO[(li - 1) % 2] + c0 * VH * BPE, IO[li % 2] + c0 * VH * BPE)
            h = IO[li % 2] + c0 * VH * BPE
            if li == VDEPTH:                                                # post-norm, real rows -> OUT
                ue.layer_norm_core_dram(epsilon=VIS_LN_EPS, M=n, N=VH, A_DRAM_ADDR=h, OUTPUT_DRAM_ADDR=b["POST"],
                                        GAMMA_DRAM_ADDR=self.vw["post_w"], BETA_DRAM_ADDR=self.vw["post_b"])
                rpc = _fit_rows(128, VH)
                for k, a, _e, c in segs:
                    im = plan["ims"][k]
                    for r0 in range(a, min(_e, im["n"]), rpc):
                        take = min(rpc, im["n"] - r0, _e - r0)
                        ue.accelerator_memory_to_sram(accelerator_dram_address=b["POST"] + (c + r0 - a) * VH * BPE,
                                                      sram_address=0x00000, element_size=take * VH)
                        ue.sram_to_accelerator_memory(sram_address=0x00000, element_size=take * VH,
                                                      accelerator_dram_address=sb["OUT"] + (im["out_off"] + r0) * VH * BPE)
                continue
            la = self.vw["layers"][li]
            ue.layer_norm_core_dram(epsilon=VIS_LN_EPS, M=n, N=VH, A_DRAM_ADDR=h, OUTPUT_DRAM_ADDR=b["NORM"],
                                    GAMMA_DRAM_ADDR=la["ln1_w"], BETA_DRAM_ADDR=la["ln1_b"])
            for pj in "qk":
                self._mm(E, n, VH, VN * VD, b["NORM"], la[pj], sb["S" + pj.upper()] + G * VN * VDP * BPE, la[pj + "_b"], strip=True)
            for k, a, _e, c in segs:                    # V^T columns [a, _e) of image k: rows of the image's pitch apart
                im, off = plan["ims"][k], plan["offs"][k]
                ue.generate_instruction_add_set(r_vs, im["N"])
                self._flops_acc += 2 * VN * VD * VH * (_e - a)
                ue.matmat_mul_core(M=VN * VD, K=VH, N=_e - a, A_DRAM_ADDR=la["v"], B_DRAM_ADDR=b["NORM"] + c * VH * BPE,
                                   OUTPUT_DRAM_ADDR=sb["SVVT"] + (VN * VD * off + a) * BPE, C_DRAM_ADDR=None,
                                   bias_mode="broadcast_N", gpr_M_reg=r_vm, gpr_out_row_stride_reg=r_vs)
        ue.release_isa_reg()
        ue.release_isa_reg()

    def _shard_tail(self, E, li, n, G, h_in, h_out):
        """Layer li after attention on n rows (global G..): o_proj, norm2 + residual, MLP, adapter, residual -> h_out.
        The ops of _encoder_steps on a row slice; the MLP parts sit n rows apart."""
        b, ue, la = self.pbuf[E.e], E.ue, self.vw["layers"][li]
        o_mm = lambda rows, a, o: self._mm(E, rows, VOW, VH, a, la["o"], o, la["o_b"])
        fc2_mm = lambda rows, a, o: self._mm(E, rows, VIP, VH, a, la["fc2"][0], o, la["fc2_b"])
        if la["st_o"]:
            o_mm = lambda rows, a, o, f=o_mm: self._st_rows(E, rows, VOW, VH, a, la["st_o"], o, f)
        if la["st_fc2"]:
            fc2_mm = lambda rows, a, o, f=fc2_mm: self._st_rows(E, rows, VIP, VH, a, la["st_fc2"], o, f)
        o_mm(n, self.buf["SATTN"] + G * VOW * BPE, b["O_PROJ"])
        layer_norm_core_dram_post_add(ue, epsilon=VIS_LN_EPS, M=n, N=VH, A_DRAM_ADDR=h_in, B_DRAM_ADDR=b["O_PROJ"],
                                      ADDOUTPUT_DRAM_ADDR=b["RESID"], NORMOUTPUT_DRAM_ADDR=b["NORM"],
                                      GAMMA_DRAM_ADDR=la["ln2_w"], BETA_DRAM_ADDR=la["ln2_b"])
        parts = la["mlp_parts"]
        KP = VIP // parts
        for j in range(parts):
            self._mm(E, n, VH, KP, b["NORM"], la["fc1"] + j * KP * VH * BPE, b["MLP"] + j * n * KP * BPE,
                     la["fc1_b"] + j * KP * BPE, gelu=True)
        if parts == 1:
            fc2_mm(n, b["MLP"], b["MLP_OUT"])
        else:
            acc = b["MLP_OUT"] if parts % 2 else b["NORM"]
            self._mm(E, n, KP, VH, b["MLP"], la["fc2"][0], acc, la["fc2_b"])
            for j in range(1, parts):
                nxt = b["NORM"] if acc == b["MLP_OUT"] else b["MLP_OUT"]
                self._mm(E, n, KP, VH, b["MLP"] + j * n * KP * BPE, la["fc2"][j], b["O_PROJ"], None)
                eltwise_add_core_dram(ue, size=n * VH, A_DRAM_ADDR=acc, B_DRAM_ADDR=b["O_PROJ"], OUTPUT_DRAM_ADDR=nxt)
                acc = nxt
        tail = b["MLP_OUT"]
        ad = la.get("ad")
        if ad:
            ue.layer_norm_core_dram(epsilon=ADAPTER_LN_EPS, M=n, N=VH, A_DRAM_ADDR=h_in, OUTPUT_DRAM_ADDR=b["NORM"],
                                    GAMMA_DRAM_ADDR=ad["ln_w"], BETA_DRAM_ADDR=ad["ln_b"])
            self._mm(E, n, VH, ad["rank"], b["NORM"], ad["down"], b["MLP"], ad["down_b"], gelu=True)
            self._mm(E, n, ad["rank"], VH, b["MLP"], ad["up"], b["O_PROJ"], ad["up_b"])
            eltwise_add_core_dram(ue, size=n * VH, A_DRAM_ADDR=b["MLP_OUT"], B_DRAM_ADDR=b["O_PROJ"], OUTPUT_DRAM_ADDR=b["NORM"])
            tail = b["NORM"]
        eltwise_add_core_dram(ue, size=n * VH, A_DRAM_ADDR=b["RESID"], B_DRAM_ADDR=tail, OUTPUT_DRAM_ADDR=h_out)

    def _shard_attn(self, E, plan, li):
        """Round B of layer li: E's query slices, every head: gather Q rows / K, scores + P.V -> SATTN rows."""
        b, sb, ue = self.pbuf[E.e], self.buf, E.ue
        ue.reset_isa_reg_counter()
        row = VN * VDP * BPE                            # bytes between two tokens in SQ / SK
        for k, q0, q1 in plan["attn"][E.e]:
            im, off = plan["ims"][k], plan["offs"][k]
            N, m = im["N"], q1 - q0
            for h in range(VN):
                for src, dst, rows in ((sb["SQ"] + (off + q0) * row, b["Q_HM"], m), (sb["SK"] + off * row, b["K_HM"], N)):
                    step = _fit_rows(rows, VDP)       # all rows in one bounce unless the live bank is smaller
                    for r0 in range(0, rows, step):
                        t = min(step, rows - r0)
                        ue.accelerator_memory_to_sram(accelerator_dram_address=src + r0 * row + h * VDP * BPE,
                                                      sram_address=0x00000, element_size=t * VDP,
                                                      stride_bytes_per_chunk=VDP * BPE, stride_jump_bytes=row)
                        ue.sram_to_accelerator_memory(sram_address=0x00000, accelerator_dram_address=dst + r0 * VDP * BPE,
                                                      element_size=t * VDP)
                self._attention_head(E, m, N, b["Q_HM"], b["K_HM"], sb["SVVT"] + (VN * VD * off + h * VD * N) * BPE,
                                     self.mask[im["key"]], sb["SATTN"] + ((off + q0) * VOW + h * VD) * BPE, out_row_stride=VOW)

    # ---------------------------------------------------------------- projector

    def projector_init(self, ref):
        w, st = ref.w, self._store
        self.pw = {"ln_w": st(w[PROJ + "norm.weight"]), "ln_b": st(w[PROJ + "norm.bias"]),
                   "fc1": st(w[PROJ + "linear_fc1.weight"]), "fc1_b": st(w[PROJ + "linear_fc1.bias"]),
                   "fc2": st(w[PROJ + "linear_fc2.weight"]), "fc2_b": st(w[PROJ + "linear_fc2.bias"])}
        # fc2 (11520 -> 2048, no activation) on Strassen; the plain weight stays for odd rows and short calls.
        # fc1 carries the fused GELU, which the Strassen routine cannot apply.
        self.pw["st_fc2"] = self._st_node(w[PROJ + "linear_fc2.weight"], w[PROJ + "linear_fc2.bias"], getattr(self, "pj_level", 0), "SV")
        # Reduced-depth SRAM: fc2's K-slices as their own contiguous weights (see _pj_k_parts).
        parts = _pj_k_parts()
        self.pw["k_parts"] = parts
        if parts > 1:
            self.pw["fc2_k"] = [st(c.contiguous()) for c in w[PROJ + "linear_fc2.weight"].split(PJ_HID // parts, dim=1)]
        tokens = self.total_real // MERGE2
        self.buf["PJ_LN"] = self._alloc(self.total_real * VH)
        self.buf["PJ_HID"] = self._alloc(tokens * PJ_HID)
        self.buf["IMG"] = self._alloc(tokens * PJ_OUT)
        print(f"projector stored: params DRAM {self.get_params_dram_usage() / 2**20:.0f} MB")

    def projector_compile(self, rows):
        """rows: patch rows of VIS_OUT to project (a multiple of 4). The 2x2 merge is the
        reinterpretation of (rows, 1152) as (rows / 4, 4608): block-major patch order. This is the
        part vision_compile's round did not already project (plan_images), split evenly."""
        done = sum(self.image_tokens(i)[1] for a in self.early for i in a) + sum(n for l in self.late for _, n in l)
        assert done == rows // MERGE2, f"{done} tokens planned vs {rows // MERGE2}"
        self._compile("projector", lambda: self.emit_late(self.late), parallel=True)

    def emit_projector(self, E, t0, n):
        """The projector on tokens [t0, t0 + n) on engine E: their 4 n patch rows of VIS_OUT -> IMG."""
        b, pw, ue = self.buf, self.pw, E.ue
        self._flops_acc += 2 * n * PJ_IN * PJ_HID + 2 * n * PJ_HID * PJ_OUT
        ue.reset_isa_reg_counter()
        r_tok = ue.alloc_isa_reg()
        ue.generate_instruction_add_set(r_tok, n)
        ue.layer_norm_core_dram(epsilon=PROJ_LN_EPS, M=n * MERGE2, N=VH, A_DRAM_ADDR=b["OUT"] + t0 * PJ_IN * BPE,
                                OUTPUT_DRAM_ADDR=b["PJ_LN"] + t0 * PJ_IN * BPE,
                                GAMMA_DRAM_ADDR=pw["ln_w"], BETA_DRAM_ADDR=pw["ln_b"])
        parts = pw["k_parts"]
        if parts > 1:
            # Reduced-depth SRAM: fc1 in `parts` output-column planes [n, KP] (n rows apart in
            # PJ_HID, as the vision MLP lays them), then fc2 as KP-wide K-slices, add-reduced.
            # This call's PJ_LN rows (n x 4608, dead after fc1) are the two [n, 2048] partials.
            KP = PJ_HID // parts
            a_ln, a_hid = b["PJ_LN"] + t0 * PJ_IN * BPE, b["PJ_HID"] + t0 * PJ_HID * BPE
            a_img = b["IMG"] + t0 * PJ_OUT * BPE
            for j in range(parts):
                ue.matmat_mul_core(M=n, K=PJ_IN, N=KP, A_DRAM_ADDR=a_ln, B_DRAM_ADDR=pw["fc1"] + j * KP * PJ_IN * BPE,
                                   OUTPUT_DRAM_ADDR=a_hid + j * n * KP * BPE, C_DRAM_ADDR=pw["fc1_b"] + j * KP * BPE,
                                   bias_mode="broadcast_N", gelu_enable=True, gpr_M_reg=r_tok)
            alt, part = a_ln, a_ln + n * PJ_OUT * BPE
            acc = a_img if parts % 2 else alt
            ue.matmat_mul_core(M=n, K=KP, N=PJ_OUT, A_DRAM_ADDR=a_hid, B_DRAM_ADDR=pw["fc2_k"][0],
                               OUTPUT_DRAM_ADDR=acc, C_DRAM_ADDR=pw["fc2_b"], bias_mode="broadcast_N", gpr_M_reg=r_tok)
            for j in range(1, parts):
                nxt = alt if acc == a_img else a_img
                ue.matmat_mul_core(M=n, K=KP, N=PJ_OUT, A_DRAM_ADDR=a_hid + j * n * KP * BPE, B_DRAM_ADDR=pw["fc2_k"][j],
                                   OUTPUT_DRAM_ADDR=part, gpr_M_reg=r_tok)
                eltwise_add_core_dram(ue, size=n * PJ_OUT, A_DRAM_ADDR=acc, B_DRAM_ADDR=part, OUTPUT_DRAM_ADDR=nxt)
                acc = nxt
            return
        ue.matmat_mul_core(M=n, K=PJ_IN, N=PJ_HID, A_DRAM_ADDR=b["PJ_LN"] + t0 * PJ_IN * BPE, B_DRAM_ADDR=pw["fc1"],
                           OUTPUT_DRAM_ADDR=b["PJ_HID"] + t0 * PJ_HID * BPE, C_DRAM_ADDR=pw["fc1_b"],
                           bias_mode="broadcast_N", gelu_enable=True, gpr_M_reg=r_tok)
        fc2 = lambda rows, a, o, r: ue.matmat_mul_core(M=rows, K=PJ_HID, N=PJ_OUT, A_DRAM_ADDR=a, B_DRAM_ADDR=pw["fc2"],
                                                       OUTPUT_DRAM_ADDR=o, C_DRAM_ADDR=pw["fc2_b"], bias_mode="broadcast_N", gpr_M_reg=r)
        a_hid, a_img = b["PJ_HID"] + t0 * PJ_HID * BPE, b["IMG"] + t0 * PJ_OUT * BPE
        if pw["st_fc2"] is None or n < ST_MIN_ROWS:
            fc2(n, a_hid, a_img, r_tok)
            return
        self._flops_acc -= 2 * n * PJ_HID * PJ_OUT          # counted by _st_rows / the tail below instead
        keep, E.r_M = E.r_M, None
        for r0 in range(0, n, PJ_ST_ROWS):                  # Strassen in bounded row blocks; an odd row runs plain
            rows = min(PJ_ST_ROWS, n - r0)
            E.r_M = ue.alloc_isa_reg()
            ue.generate_instruction_add_set(E.r_M, rows)

            def native(m, a, o):
                self._flops_acc += 2 * m * PJ_HID * PJ_OUT
                fc2(m, a, o, E.r_M)
            if rows < ST_MIN_ROWS:
                native(rows, a_hid + r0 * PJ_HID * BPE, a_img + r0 * PJ_OUT * BPE)
            else:
                self._st_rows(E, rows, PJ_HID, PJ_OUT, a_hid + r0 * PJ_HID * BPE, pw["st_fc2"], a_img + r0 * PJ_OUT * BPE, native)
            ue.release_isa_reg()
        E.r_M = keep

    def projector_read(self, rows):
        return self.dma_from_accelerator_memory(self.buf["IMG"], (rows // MERGE2, PJ_OUT)).float()

    # ---------------------------------------------------------------- staged runner (1 engine)

    def _staged(self, steps, prime, n_real, n_pad, ref_for, stop_after=None, timeout=300.0):
        """One op per program: NaN-check every op that names an output, SNR-check where
        `ref_for(label)` returns a reference. Pad rows are excluded from every statistic."""
        assert self.NE == 1, "staged runs are single-engine"
        for label, op, addr, shape in steps:
            def emit(op=op):
                prime()
                op()
            self._run_transient(emit, timeout)
            if addr is not None:
                t = self.dma_from_accelerator_memory(addr, shape).float()
                real = t[:n_real] if shape[0] == n_pad else t
                nan, inf = int(torch.isnan(real).sum()), int(torch.isinf(real).sum())
                line = f"  [{label:14s}] {str(tuple(shape)):>14s} nan={nan} inf={inf} absmax={float(real.abs().max()):.4g}"
                ref = ref_for(label)
                if ref is not None:
                    line += f"  snr={snr_db(ref, real):6.1f} dB cos={cos_sim(ref, real):.5f}"
                print(line)
                assert nan == 0 and inf == 0, f"NaN/Inf at '{label}'"
            if label == stop_after:
                print(f"stopped after {label}")
                return False
        return True

    def vision_run_staged(self, i, ref_embed, ref_layers, ref_out, stop_after=None):
        """One image, op by op. ref_*: the host reference with hw_gelu=True for this image."""
        im, E = self.images[i], self.eng[0]
        N, n = im["N"], im["n"]
        self._run_transient(lambda: self._emit_pre(E, im), 120.0)
        emb = self.dma_from_accelerator_memory(self.pbuf[0]["IO_A"], (n, VH)).float()
        print(f"  [embed] snr={snr_db(ref_embed, emb):.1f} dB cos={cos_sim(ref_embed, emb):.5f}")

        def ref_for(label):
            if label.endswith(".out"):
                return ref_layers[int(label[1:].split(".")[0])]
            return ref_out if label == "post_norm" else None

        if self._staged(self._encoder_steps(E, im["key"], n, N), lambda: self._prime(E, n), n, N, ref_for, stop_after):
            print("staged run complete")

    # ================================================================ LM + action expert
    #
    # KV cache: [layer][kv_head][KV_CAP][128], keys already rotated. Slot map (KV_CAP = S + 128):
    #   [0, P)            prompt (prefill; P = prompt length - 1)
    #   [P, S)            decode tokens, appended one per step (S = P + 1 + max_new, 128-aligned)
    #   [S, S + 64)       the 64 action tokens of the current denoise step (never kept)
    #   KV_CAP - 1        the token being decoded: its K/V are written to this FIXED slot so the
    #                     decode program has no position-dependent address; a tiny per-position
    #                     program copies it to its real slot after the step.
    # Attention always spans a fixed, 128-aligned KV length and validity is a host-written bias
    # (-1e38 on disabled slots), so slot order never matters (keys carry their RoPE already).
    # One op table serves all three modes: prefill (M = S rows, IF4, row shards), decode (M = 1,
    # IF4, column shards), expert (M = 64, hidden 512, bf16, column shards).

    def _qstore(self, pack):
        """(data_bytes, scale_bytes, N, K) IF4 pack -> (data_addr, scale_addr)."""
        data, scale = pack[0], pack[1]
        s_addr = self.get_params_dram_addr()
        self.dma_write(self.h2c_device, s_addr, scale, len(scale))
        self.allocate_params_dram(len(scale))
        d_addr = self.get_params_dram_addr()
        self.dma_write(self.h2c_device, d_addr, torch.frombuffer(bytearray(data), dtype=torch.uint8), len(data))
        self.allocate_params_dram(len(data))
        return (d_addr, s_addr)

    def lm_weight_init(self, ref, packs):
        w, st, q = ref.w, self._store, self._qstore
        self.l_st = set()

        def weight(key):
            """-> (weight, Strassen node or None). Plain: the IF4 pack as it is. With Strassen:
            the pack as input-column slabs (a list) and its cells as row ranges of them."""
            li, slot = key.split(".", 1)
            data, scales, N, K = packs[key]
            op = slot.split(".")[0]
            L = strassen_levels(K, N, ST_LM_LEVEL[op]) if ST_LEVEL and f"lm.{op}" in ST_OPS and st_on(int(li)) else 0
            if not L:
                return q(packs[key]), None
            self.l_st.add((K, N, L))
            slabs, cells = strassen_if4_slab_cells(data, scales, N, K, L, lambda d, s_, n, k, t=None: q((d, s_, n, k)))
            return slabs, {"L": L, "scr": "SL", "cells": cells, "n": N >> L, "k": K >> L, "slot": slot}
        self.lw = {"norm": st(w[LM + "norm.weight"]), "head": q(packs["head"]), "layers": []}
        for li in range(LML):
            p = f"{LM}layers.{li}."
            ws = {name: weight(f"{li}.{name}") for name in ("q", "k", "v", "o")}
            fc = {name: [weight(f"{li}.{name}.{i}") for i in range(2)] for name in ("fc1", "fc2")}
            self.lw["layers"].append({
                "ln1": st(w[p + "input_layernorm.weight"]), "ln2": st(w[p + "post_attention_layernorm.weight"]),
                **{name: ws[name][0] for name in ws}, **{name: [x[0] for x in fc[name]] for name in fc},
                "st": {**{name: ws[name][1] for name in ws}, **{name: [x[1] for x in fc[name]] for name in fc}},
            })
        self.l_st = sorted(self.l_st)
        sums = {}               # the on-chip sum leaves: one fp16 buffer set per op, reused by every layer.
        #                         In the weight region (~245 MB at ST_LM_LEVEL): the tensor arena has no room for them.

        def room(elements):
            return self.allocate_params_dram(elements * BPE, align_bytes=128)
        for lw in self.lw["layers"]:
            for nd in [x for v in lw["st"].values() for x in (v if isinstance(v, list) else [v]) if x]:
                if nd["slot"] not in sums:
                    sums[nd["slot"]] = [room(nd["n"] * nd["k"]) for _ in range(strassen_online_sum_count(nd["L"]))]
                nd["sums"] = sums[nd["slot"]]
                nd["tree"] = strassen_online_tree(nd["cells"], nd["sums"], nd["L"])
        note = f", Strassen online leaves (K, N, level): {self.l_st}" if self.l_st else ""
        print(f"LM weights stored (IF4{note}): params DRAM {self.get_params_dram_usage() / 2**20:.0f} MB")

    def expert_weight_init(self, ref):
        w, st = ref.w, self._store

        def pad(t, shape):
            out = torch.zeros(shape)
            out[tuple(slice(0, s) for s in t.shape)] = t.float().cpu()
            return out

        self.ew = {"norm": st(w[EXP + "norm.weight"]),
                   "out": st(pad(w["expert.action_out_proj.weight"], (UE_VECTOR_SIZE, EH))),
                   "out_b": st(pad(w["expert.action_out_proj.bias"], (UE_VECTOR_SIZE,))),
                   "t0": st(pad(w[AIP + "encoder.trunk.0.weight"], (EH, UE_VECTOR_SIZE))),
                   "t0_b": st(w[AIP + "encoder.trunk.0.bias"]), "t2": st(w[AIP + "encoder.trunk.2.weight"]),
                   "t3": st(w[AIP + "encoder.trunk.3.weight"]), "t3_b": st(w[AIP + "encoder.trunk.3.bias"]),
                   "t5": st(w[AIP + "encoder.trunk.5.weight"]),
                   "t6": st(w[AIP + "encoder.trunk.6.weight"]), "t6_b": st(w[AIP + "encoder.trunk.6.bias"]),
                   "ln_w": st(w[AIP + "norm.weight"]), "ln_b": st(w[AIP + "norm.bias"]), "layers": []}
        for li in range(LML):
            p = f"{EXP}layers.{li}."
            a = p + "self_attn."
            self.ew["layers"].append({
                "ln1": st(w[p + "input_layernorm.weight"]), "ln2": st(w[p + "post_attention_layernorm.weight"]),
                "q": st(w[a + "q_proj.weight"]), "k": st(w[a + "k_proj.weight"]), "v": st(w[a + "v_proj.weight"]),
                "o": st(w[a + "o_proj.weight"]), "fc1": [st(w[p + "mlp.fc1.weight"])], "fc2": [st(w[p + "mlp.fc2.weight"])],
            })
        end = self.get_params_dram_addr()
        assert end <= self.tensor_base, f"params 0x{end:X} ran into the tensor arena"
        print(f"expert weights stored (bf16): params DRAM {self.get_params_dram_usage() / 2**20:.0f} MB")

    def lm_tensor_init(self, P, max_new):
        self.P = P
        S = self.S = _pad_seq(P + 1 + max_new)
        CAP = self.KV_CAP = S + 128
        self.E0, self.CUR = S, CAP - 1
        b = self.buf
        for name in ("X_A", "X_B", "LNORM", "LO", "RES", "MA", "MB", "LQ", "ATT"):
            b[name] = self._alloc(S * LH)
        b["LK"], b["LV"] = self._alloc(S * KVW), self._alloc(S * KVW)
        b["Q_HM"] = self._alloc(S * LH)                 # head-major; each head's block has one writer
        b["HA"], b["HB"] = self._alloc(S * LI // 2), self._alloc(S * LI // 2)
        b["MASK_PRE"] = self._alloc(S * S)
        b["MASK_DEC"] = self._alloc(CAP)
        b["MASK_EXP"] = self._alloc(NWAY * CAP)
        b["ROPE_PRE"], b["ROPE_CUR"], b["ROPE_EXP"] = self._alloc(S * 2 * HD), self._alloc(2 * HD), self._alloc(NWAY * 2 * HD)
        b["HID"], b["LOGITS"] = self._alloc(LH), self._alloc(VOCAB)
        b["FEAT"], b["E1"], b["E2"], b["VOUT"] = (self._alloc(NWAY * UE_VECTOR_SIZE), self._alloc(NWAY * EH),
                                                  self._alloc(NWAY * EH), self._alloc(NWAY * UE_VECTOR_SIZE))
        # attention scratch is written by every engine at once: V^T, scores / probabilities, scaled Q
        self._palloc("V_T", HD * CAP)
        self._palloc("SCORE", S * S)
        self._palloc("SQ", S * HD)
        # prefill rows per engine, for the longest prompt S can hold: the sim recompiles for other
        # prompt lengths without coming back here (sized for this P alone, a longer prompt overran
        # the scratch: wrong rows, and NaN on a freshly reset board)
        self._st_scratch("SL", [(-(-S // self.NE), K, N, L) for K, N, L in self.l_st if L])
        self._palloc("SLAB", LI // 2)                   # _mm_slabs: the running sum's second buffer (widest output)
        # Zeroed: slots no stage ever writes are masked, but still flow through V^T and P.V.
        kv = LML * KVH * CAP * HD
        b["KC"], b["VC"] = self._alloc(kv, zero=True), self._alloc(kv, zero=True)
        # Persistent V^T [layer][kv_head][128][KV_CAP] for decode / expert: built once after prefill,
        # then only the 64-slot block a step wrote is refreshed (a full re-transpose was 62% of a token).
        b["VT"] = self._alloc(kv)
        b["EYE"] = self._alloc(HD * HD)
        self.dma_to_accelerator_memory(b["EYE"], torch.eye(HD, dtype=torch.bfloat16).flatten())
        mask = torch.full((S, S), MASK_VALUE).triu(1).to(torch.bfloat16)      # causal
        self.dma_to_accelerator_memory(b["MASK_PRE"], mask.flatten())
        # Prefill attention in causal blocks: query rows [r0, r0 + rows) against keys [0, kv) only --
        # the keys after a row are masked, so their scores are never used (--probe, one layer:
        # 318 ms whole, 187 ms in 8 blocks). (r0, rows, kv, offset of the block's [rows, kv] mask).
        # The blocks cover all S rows and the emitter clips them to the prompt: the sim recompiles
        # for other prompt lengths without coming back here (cut at this P, a longer prompt's last
        # rows got no attention at all: stale rows, NaN on a freshly reset board).
        self.causal, r0, off = [], 0, 0
        for i in range(self.causal_blocks if self.causal_blocks > 1 else 0):
            kv = min(S, -(-S * (i + 1) // self.causal_blocks // 128) * 128)       # 128-aligned key counts
            rows = kv - r0
            if rows > 0:
                self.causal.append((r0, rows, kv, off))
                r0, off = r0 + rows, off + rows * kv
        if self.causal:
            b["MASK_BLK"] = self._alloc(off)
            self.dma_to_accelerator_memory(b["MASK_BLK"], torch.cat([mask[r:r + n, :kv].flatten() for r, n, kv, _ in self.causal]))
        line = f"LM tensors: S={S} KV_CAP={CAP}, shared tensor arena {(self.get_tensor_dram_addr() - self.tensor_base) / 2**20:.0f} MB"
        if self.NE > 1:
            line += f", private {self.private_bytes / 2**20:.0f} MB / engine"
        print(line)

    def _kv(self, name, layer, kvh, slot=0):
        return self.buf[name] + ((layer * KVH + kvh) * self.KV_CAP + slot) * HD * BPE

    def _vt(self, layer, kvh):
        return self.buf["VT"] + (layer * KVH + kvh) * HD * self.KV_CAP * BPE

    def _vt_refresh(self, E, layer, kvh, slot):
        """V^T columns of the 64-slot block holding `slot` <- that block of V: I(128) . V_blk^T
        written as 128 rows of 64 at the V^T row pitch (the output-stride path column shards use)."""
        ue, blk = E.ue, slot // UE_VECTOR_SIZE * UE_VECTOR_SIZE
        regs = [ue.alloc_isa_reg() for _ in range(4)]
        for r, val in zip(regs, (HD, HD, UE_VECTOR_SIZE, self.KV_CAP)):
            ue.generate_instruction_add_set(r, val)
        ue.matmat_mul_core(M=HD, K=HD, N=UE_VECTOR_SIZE, A_DRAM_ADDR=self.buf["EYE"],
                           B_DRAM_ADDR=self._kv("VC", layer, kvh, blk), OUTPUT_DRAM_ADDR=self._vt(layer, kvh) + blk * BPE,
                           gpr_M_reg=regs[0], gpr_K_reg=regs[1], gpr_N_reg=regs[2], gpr_out_row_stride_reg=regs[3])
        for _ in regs:
            ue.release_isa_reg()

    def lm_write_rope(self, name, cos, sin):
        """cos / sin (rows, 128) from the reference -> engine rows [cos(128) | -sin(64) | sin(64)]."""
        cos, sin = cos.float().cpu(), sin.float().cpu()
        half = HD // 2
        table = torch.cat([cos, -sin[:, :half], sin[:, half:]], -1).to(torch.bfloat16)
        self.dma_to_accelerator_memory(self.buf[name], table.flatten())

    def lm_write_mask(self, name, rows, valid):
        """Bias rows over the KV slots: 0 on `valid` (bool, KV_CAP), -1e38 elsewhere."""
        row = torch.where(valid, torch.tensor(0.0), torch.tensor(MASK_VALUE)).to(torch.bfloat16)
        self.dma_to_accelerator_memory(self.buf[name], row.repeat(rows))

    # ---------------------------------------------------------------- LM: op emitters

    @staticmethod
    def _prime_rows(E, M):
        """Start of a round body / a solo run: r_M = the rows this engine's row-wise ops cover."""
        E.ue.reset_isa_reg_counter()
        E.r_M = E.ue.alloc_isa_reg()
        E.ue.generate_instruction_add_set(E.r_M, M)

    @staticmethod
    def _wshard(W, K, c0):
        """Weight rows [c0, ...) = output columns [c0, ...): a contiguous row block of B (N x K)."""
        if isinstance(W, tuple):                        # IF4: two nibbles per element, one scale per 64
            return (W[0] + (c0 * K) // 2, W[1] + ((c0 * K) // UE_VECTOR_SIZE) * BPE)
        return W + c0 * K * BPE

    def _mmw(self, E, M, K, N, A, W, OUT, bias=None, out_stride=None, **act):
        """Matmul against an IF4 pack (data_addr, scale_addr) or a bf16 weight address.
        out_stride: full output row width when this call writes a column block of wider rows."""
        ue = E.ue
        kw = dict(act)
        r = None
        self._flops_acc += 2 * M * K * N
        if out_stride is not None:
            r = ue.alloc_isa_reg()
            ue.generate_instruction_add_set(r, out_stride)
            kw["gpr_out_row_stride_reg"] = r
        if isinstance(W, tuple) and M == 1 and bias is None:
            # Decode: the fused 1-pass streaming quantized dot (HW-validated at M == 1; the kernel
            # qwen3 / gemma3 / moonshine decode with). matmat_mul_core's IF4 path is 2-pass
            # (dequantize, then multiply), which doubles the work on a weight-streaming-bound row.
            ue.quantized_matmat_core(M=1, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=W[0], OUTPUT_DRAM_ADDR=OUT,
                                     SCALE_DRAM_ADDR=W[1], data_type=TYPE.IF4, **kw)
        elif isinstance(W, tuple):
            ue.matmat_mul_core(M=M, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=W[0], OUTPUT_DRAM_ADDR=OUT,
                               C_DRAM_ADDR=bias, bias_mode="broadcast_N", is_B_quantized=True,
                               data_type=TYPE.IF4, SCALE_DRAM_ADDR=W[1], gpr_M_reg=E.r_M, **kw)
        else:
            ue.matmat_mul_core(M=M, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=W, OUTPUT_DRAM_ADDR=OUT,
                               C_DRAM_ADDR=bias, bias_mode="broadcast_N", gpr_M_reg=E.r_M, **kw)
        if r is not None:
            ue.release_isa_reg()

    def _mm_slabs(self, E, n, K, N, c0, cn, A, slabs, OUT, act):
        """Plain matmul, output columns [c0, c0 + cn) of N, against a weight stored as input-column
        slabs: one row at a time, one 1-pass quantized dot per slab, each taking the sum so far
        as a full-matrix bias (two buffers, ping-pong, ending in OUT); the activation goes on the
        last. This is decode (board: +0.87 ms per token at 4 slabs, +0.37 at 2); in prefill only
        the rows Strassen leaves over."""
        g, k, part = len(slabs), K // len(slabs), self.pbuf[E.e]["SLAB"]
        self._flops_acc += 2 * n * K * cn
        for r in range(n):
            out = OUT + (r * N + c0) * BPE
            for j, slab in enumerate(slabs):
                wd, ws = self._wshard(slab, k, c0)
                dst, prev = (out, part) if (g - 1 - j) % 2 == 0 else (part, out)
                E.ue.quantized_matmat_core(M=1, K=k, N=cn, A_DRAM_ADDR=A + (r * K + j * k) * BPE, B_DRAM_ADDR=wd,
                                           OUTPUT_DRAM_ADDR=dst, SCALE_DRAM_ADDR=ws, data_type=TYPE.IF4,
                                           **(dict(C_DRAM_ADDR=prev, bias_mode="full_matrix") if j else {}),
                                           **(act if j == g - 1 else {}))

    @staticmethod
    def _gather(ue, src, col, ncols, rows, dst, rows_per_chunk=1024):
        """Column `col` (128 lanes) of a token-major [rows, ncols*128] buffer -> contiguous [rows, 128]."""
        row_bytes = HD * BPE
        rows_per_chunk = _fit_rows(rows_per_chunk, HD)
        for r0 in range(0, rows, rows_per_chunk):
            take = min(rows_per_chunk, rows - r0)
            stride = dict(stride_bytes_per_chunk=row_bytes, stride_jump_bytes=ncols * row_bytes) if take > 1 else {}
            ue.accelerator_memory_to_sram(accelerator_dram_address=src + (r0 * ncols + col) * row_bytes,
                                          sram_address=0x00000, element_size=take * HD, **stride)
            ue.sram_to_accelerator_memory(sram_address=0x00000, accelerator_dram_address=dst + r0 * row_bytes,
                                          element_size=take * HD)

    def _lm_attention(self, E, M, kv_len, q, k, v_t, mask, out, parts=("attn",), row_mask=False):
        """One query head: softmax(Q K^T / sqrt(128) + mask) V over kv_len slots, written into its
        128 columns of the token-major [M, 2048] result. v_t: this KV head's V^T [128, kv_len]."""
        ue, p, regs = E.ue, self.pbuf[E.e], []

        def reg(val):
            r = ue.alloc_isa_reg()
            regs.append(r)
            ue.generate_instruction_add_set(r, val)
            return r

        batch_reg, seq_reg, hd_reg, stride_reg = reg(M), reg(kv_len), reg(HD), reg(LQW)
        want = lambda part: part in parts or ("attn" in parts and part in ATTN)       # --probe times the parts apart
        self._flops_acc += 2 * M * HD * kv_len * (want("score") + want("pv"))
        if want("scale"):
            ue.eltwise_core_dram(M=M, N=HD, dram_a=q, dram_b=None, dram_out=p["SQ"], mode=UE_MODE.MUL_BROADCAST,
                                 scalar=1.0 / math.sqrt(HD), gpr_M_reg=batch_reg)
        if want("score"):       # row_mask: every row of the mask is the same, so one row is loaded once
            ue.matmat_mul_core(M=M, K=HD, N=kv_len, A_DRAM_ADDR=p["SQ"], B_DRAM_ADDR=k, OUTPUT_DRAM_ADDR=p["SCORE"],
                               softmax_enable=True, softmax_epsilon=SOFTMAX_EPSILON, C_DRAM_ADDR=mask, bias_mode="broadcast_N" if row_mask else "full_matrix",
                               gpr_M_reg=batch_reg)      # K, N fixed: one strided write-back, not a DMA per row
        if want("pv"):
            ue.matmat_mul_core(M=M, K=kv_len, N=HD, A_DRAM_ADDR=p["SCORE"], B_DRAM_ADDR=v_t, OUTPUT_DRAM_ADDR=out,
                               gpr_M_reg=batch_reg, gpr_K_reg=seq_reg, gpr_N_reg=hd_reg,
                               gpr_out_row_stride_reg=stride_reg)
        for _ in regs:
            ue.release_isa_reg()

    def _layer_ops(self, tag, layer, M, H, wl, x_in, x_out, rope, slot0, kv_len, mask, kv_only=False, blocks=None):
        """One decoder layer (LM or expert) as an ordered op table:
            (label, kind, fn(E, r0, n, c0, cn), check_addr, check_shape)
        kind ("row",)    row-wise op on rows [r0, r0 + n)
             ("mm", N)   matmul on rows [r0, r0 + n) producing output columns [c0, c0 + cn) of N
             ("heads",)  attention for the KV heads engine E owns (reads every row)
        Consecutive "mm" ops never read each other's output, so a column round may hold a run of
        them. This call's K/V rows go to KV slots [slot0, slot0 + M); attention spans kv_len.
        kv_only: store this layer's K and V and stop (the last prefill layer: its output is read
        by nothing -- decode and the expert only attend to its K/V).
        blocks: self.causal -- attention runs block by block against the keys each block can see."""
        b, ops = self.buf, []
        L = f"{tag}{layer}"
        parts = len(wl["fc1"])
        I = (LI if H == LH else EI) // parts
        hbuf, mbuf = (b["HA"], b["HB"]), (b["MA"], b["MB"])
        group = QH // KVH

        def row(label, fn, addr, shape):
            ops.append((f"{L}.{label}", ("row",), lambda E, r0, n, c0, cn: fn(E, r0, n), addr, shape))

        S = wl.get("st", {})

        def mm(label, K, N, A, W, OUT, st=None, **act):
            def plain(E, n, c0, cn, a, out):                             # a, out: the first of the n rows
                if isinstance(W, list):                                   # a weight stored as slabs (Strassen layers)
                    self._mm_slabs(E, n, K, N, c0, cn, a, W, out, act)
                else:
                    self._mmw(E, n, K, cn, a, self._wshard(W, K, c0), out + c0 * BPE,
                              out_stride=N if (cn < N and n > 1) else None, **act)

            def fn(E, r0, n, c0, cn):
                if st is not None and cn == N and n >= ST_MIN_ROWS:       # prefill rows; decode / expert stay plain
                    self._st_rows(E, n, K, N, A + r0 * K * BPE, st, OUT + r0 * N * BPE,
                                  lambda rows, a, o: plain(E, rows, 0, N, a, o), act)
                    return
                plain(E, n, c0, cn, A + r0 * K * BPE, OUT + r0 * N * BPE)
            fn.st = st              # _emit_ops makes its weight sums before the round that runs it
            ops.append((f"{L}.{label}", ("mm", N), fn, OUT, (M, N)))

        eps = EXP_RMS_EPS if tag == "E" else LM_RMS_EPS      # expert stack vs LM stack (P / D / S)

        def norm(label, src, dst, gamma):
            row(label, lambda E, r0, n: E.ue.rms_norm_core_dram(epsilon=eps,
                M=n, N=H, A_DRAM_ADDR=src + r0 * H * BPE, OUTPUT_DRAM_ADDR=dst + r0 * H * BPE,
                GAMMA_DRAM_ADDR=gamma, gpr_M_reg=E.r_M), dst, (M, H))

        def eltwise(label, a, c, out, mode, W):
            row(label, lambda E, r0, n: E.ue.eltwise_core_dram(
                M=n, N=W, dram_a=a + r0 * W * BPE, dram_b=c + r0 * W * BPE, dram_out=out + r0 * W * BPE,
                mode=mode, gpr_M_reg=E.r_M), out, (M, W))

        def rope_op(label, name, heads):
            row(label, lambda E, r0, n: E.ue.rope_hf_core_dram_gqa(
                M=n, group_size=heads, N=HD, input_dram_addr=b[name] + r0 * heads * HD * BPE,
                output_dram_addr=b[name] + r0 * heads * HD * BPE, cos_dram_addr=rope + r0 * 2 * HD * BPE,
                sin_dram_addr=rope + r0 * 2 * HD * BPE + HD * BPE, gpr_M_reg=E.r_M), b[name], (M, heads * HD))

        def attention(E, r0, n, c0, cn):
            ue = E.ue
            for kvh in range(KVH):
                if kvh % self.NE != E.e:
                    continue
                parts = ("store",) if kv_only and "store" in self._attn_parts else () if kv_only else self._attn_parts
                if "store" in parts:
                    self._gather(ue, b["LK"], kvh, KVH, M, self._kv("KC", layer, kvh, slot0))
                    self._gather(ue, b["LV"], kvh, KVH, M, self._kv("VC", layer, kvh, slot0))
                persistent = kv_len == self.KV_CAP          # decode / expert; prefill transposes the slots it attends to
                v_t = self._vt(layer, kvh) if persistent else self.pbuf[E.e]["V_T"]
                heads = [kvh * group + g for g in range(0 if kv_only else group)]
                if "store" in parts:
                    for h in heads:
                        self._gather(ue, b["LQ"], h, QH, M, b["Q_HM"] + h * M * HD * BPE)
                for r0b, rows, kv, moff in (blocks or [(0, M, kv_len, 0)]) if heads else []:
                    rows = min(rows, M - r0b)               # a causal block past the prompt's last row
                    if rows <= 0:
                        continue
                    if "vt" in parts and persistent:
                        self._vt_refresh(E, layer, kvh, slot0)
                    elif "vt" in parts:
                        r = ue.alloc_isa_reg()
                        ue.generate_instruction_add_set(r, kv)
                        ue.bf16_transpose_core(M=kv, N=HD, INPUT_DRAM_ADDR=self._kv("VC", layer, kvh), OUTPUT_DRAM_ADDR=v_t,
                                               IDENTITY_DRAM_ADDR=b["IDENTITY"], gpr_M_reg=r)
                        ue.release_isa_reg()
                    for h in heads:
                        self._lm_attention(E, rows, kv, b["Q_HM"] + (h * M + r0b) * HD * BPE, self._kv("KC", layer, kvh), v_t,
                                           (b["MASK_BLK"] if blocks else mask) + moff * BPE,
                                           b["ATT"] + (r0b * LQW + h * HD) * BPE, parts=parts, row_mask=tag == "E")

        norm("norm1", x_in, b["LNORM"], wl["ln1"])
        if not kv_only:
            mm("q", H, LQW, b["LNORM"], wl["q"], b["LQ"], st=S.get("q"))
        mm("k", H, KVW, b["LNORM"], wl["k"], b["LK"], st=S.get("k"))
        mm("v", H, KVW, b["LNORM"], wl["v"], b["LV"], st=S.get("v"))
        if not kv_only:
            rope_op("rope_q", "LQ", QH)
        rope_op("rope_k", "LK", KVH)
        ops.append((f"{L}.attn", ("heads",), attention, b["ATT"], (M, LQW)))
        if kv_only:
            return ops
        mm("o", LQW, H, b["ATT"], wl["o"], b["LO"], st=S.get("o"))
        eltwise("res", x_in, b["LO"], b["RES"], UE_MODE.ELTWISE_ADD, H)
        norm("norm2", b["RES"], b["LNORM"], wl["ln2"])
        for i in range(parts):        # relu^2 MLP; the LM's 9216 runs as two 4608 halves (IF4 K <= 8192)
            mm(f"fc1_{i}", H, I, b["LNORM"], wl["fc1"][i], hbuf[i], st=S["fc1"][i] if S else None,
               clamp_enable=True, clamp_min=0.0, clamp_max=float("inf"))
        for i in range(parts):
            eltwise(f"sq_{i}", hbuf[i], hbuf[i], hbuf[i], UE_MODE.ELTWISE_MUL, I)
        for i in range(parts):
            mm(f"fc2_{i}", I, H, hbuf[i], wl["fc2"][i], mbuf[i], st=S["fc2"][i] if S else None)
        if parts == 2:
            eltwise("fc2_sum", b["MA"], b["MB"], b["MA"], UE_MODE.ELTWISE_ADD, H)
        eltwise("out", b["RES"], b["MA"], x_out, UE_MODE.ELTWISE_ADD, H)
        return ops

    def _stack_ops(self, tag, M, H, weights, rope, slot0, kv_len, mask, kv_only_last=False, blocks=None):
        """All 28 layers, x ping-ponging X_A -> X_B -> ...; returns (ops, final x address).
        kv_only_last: the last layer only stores its K/V; x is then the output of the layer before."""
        b, ops, x = self.buf, [], self.buf["X_A"]
        for li in range(LML):
            nxt = b["X_B"] if x == b["X_A"] else b["X_A"]
            last = kv_only_last and li == LML - 1
            ops += self._layer_ops(tag, li, M, H, weights[li], x, nxt, rope, slot0, kv_len, mask, kv_only=last, blocks=blocks)
            x = x if last else nxt
        return ops, x

    def _emit_ops(self, ops, M, mode, only=None):
        """Schedule an op table onto the engines.
        mode "rows": every run of row / mm ops is ONE row-sharded round (an engine's rows never
                     leave its lane, so a layer's tail and the next layer's head share a round).
        mode "cols": every run of mm ops is one column-sharded round; row ops between them are
                     row-sharded (M / engines rows each) when M divides, else run on the primary.
                     "solo" ops (whole-buffer emitters) always run on the primary.
        Attention is always its own round, split by KV head.
        only (profiling): emit the full round structure but only the ops of that kind --
        "row" | "mm" | "heads" | "none" (rendezvous alone)."""
        keep = lambda kind: only is None or only == kind
        i = 0
        while i < len(ops):
            kind = ops[i][1][0]
            j = i + 1
            if kind == "heads":
                def body(E, op=ops[i]):
                    self._prime_rows(E, M)
                    if keep("heads"):
                        op[2](E, 0, M, None, None)
                self._round(body)
            elif mode == "rows":
                while j < len(ops) and ops[j][1][0] != "heads":
                    j += 1
                shards = self._split(M, 1)      # balanced; a row count need not be a 64-multiple
                nodes = [op[2].st for op in ops[i:j] if getattr(op[2], "st", None)]
                if nodes and keep("mm") and max(n for _, n in shards) >= ST_MIN_ROWS:
                    def sums(E, nodes=nodes):   # Strassen online leaves: the weight sums of this run, dealt over the engines
                        for nd in nodes:
                            items = strassen_online_items(nd["n"], nd["k"], nd["L"])
                            strassen_online_sums_core(E.ue, nd["cells"], nd["n"], nd["k"], nd["sums"], nd["L"], items[E.e::self.NE])
                    self._round(sums)

                def body(E, run=ops[i:j], shards=shards):
                    r0, n = shards[E.e]
                    if n == 0:
                        return
                    self._prime_rows(E, n)
                    for _, k, fn, _, _ in run:
                        if keep(k[0]):
                            fn(E, r0, n, 0, k[1] if k[0] == "mm" else None)
                self._round(body)
            elif kind == "row" and self.NE > 1 and M > 1 and M % self.NE == 0:
                while j < len(ops) and ops[j][1][0] == "row":       # expert: M / NE rows per engine
                    j += 1

                def body(E, run=ops[i:j], n=M // self.NE):
                    self._prime_rows(E, n)
                    for _, _, fn, _, _ in run:
                        if keep("row"):
                            fn(E, E.e * n, n, None, None)
                self._round(body)
            elif kind in ("row", "solo"):                           # primary alone, every row
                while j < len(ops) and ops[j][1][0] == kind:
                    j += 1
                E0 = self.eng[0]
                self._prime_rows(E0, M)
                for _, _, fn, _, _ in ops[i:j]:
                    if keep("row"):
                        fn(E0, 0, M, None, None)
            else:
                while j < len(ops) and ops[j][1][0] == "mm":
                    j += 1

                def body(E, run=ops[i:j]):
                    self._prime_rows(E, M)
                    for _, k, fn, _, _ in run:
                        c0, cn = self._split(k[1])[E.e]
                        if cn and keep("mm"):
                            fn(E, 0, M, c0, cn)
                self._round(body)
            i = j

    def _ops_as_steps(self, ops, M):
        """The op table as single-engine staged steps (full rows, full columns)."""
        E0 = self.eng[0]

        def step(fn, k):
            nd = getattr(fn, "st", None)
            if nd and M >= ST_MIN_ROWS:                 # Strassen online leaves: this op's weight sums first
                strassen_online_sums_core(E0.ue, nd["cells"], nd["n"], nd["k"], nd["sums"], nd["L"])
            fn(E0, 0, M, 0, k[1] if k[0] == "mm" else None)
        return [(label, lambda fn=fn, k=k: step(fn, k), addr, shape) for label, k, fn, addr, shape in ops]

    # ---------------------------------------------------------------- LM: compile

    def lm_compile(self, image_runs, max_new, decode=True):
        """image_runs: [(prompt row, first image-embed row, count)] of the image placeholders.
        decode=False: no token-by-token decode programs (alpamini's one-shot reasoning pass)."""
        b, S, CAP = self.buf, self.S, self.KV_CAP
        t0 = time.time()

        def scatter():        # projector output -> the image rows of the prompt embedding
            rpc = _fit_rows(64, LH)
            for row, src, n in image_runs:
                for r0 in range(0, n, rpc):
                    take = min(rpc, n - r0)
                    self.accelerator_memory_to_sram(accelerator_dram_address=b["IMG"] + (src + r0) * LH * BPE,
                                                    sram_address=0x00000, element_size=take * LH)
                    self.sram_to_accelerator_memory(sram_address=0x00000,
                                                    accelerator_dram_address=b["X_A"] + (row + r0) * LH * BPE,
                                                    element_size=take * LH)
        self._compile("scatter_img", scatter)

        # Real prompt rows only: the pad rows [P, S) stay in the KV length as masked keys (slots the
        # decode tokens later fill), but nothing is computed for them.
        P = self.P
        ops, self.prefill_out = self._stack_ops("P", P, LH, self.lw["layers"], b["ROPE_PRE"], 0, S, b["MASK_PRE"],
                                                kv_only_last=self.kv_only_last, blocks=self.causal)
        self._compile("prefill", lambda ops=ops: self._emit_ops(ops, P, "rows"), parallel=True)

        def build_vt():       # every KV head's whole V -> the persistent V^T, once per inference
            def body(E):
                self._prime_rows(E, 1)
                r = E.ue.alloc_isa_reg()
                E.ue.generate_instruction_add_set(r, CAP)
                for layer in range(LML):
                    for kvh in range(KVH):
                        if kvh % self.NE == E.e:
                            E.ue.bf16_transpose_core(M=CAP, N=HD, INPUT_DRAM_ADDR=self._kv("VC", layer, kvh),
                                                     OUTPUT_DRAM_ADDR=self._vt(layer, kvh),
                                                     IDENTITY_DRAM_ADDR=b["IDENTITY"], gpr_M_reg=r)
            self._round(body)
        self._compile("build_vt", build_vt, parallel=True)

        self.stage_ops = {}
        if decode:
            ops, x = self._stack_ops("D", 1, LH, self.lw["layers"], b["ROPE_CUR"], self.CUR, CAP, b["MASK_DEC"])
            ops.append(("D.norm", ("row",), lambda E, r0, n, c0, cn, x=x: E.ue.rms_norm_core_dram(epsilon=LM_RMS_EPS,
                M=1, N=LH, A_DRAM_ADDR=x, OUTPUT_DRAM_ADDR=b["HID"], GAMMA_DRAM_ADDR=self.lw["norm"], gpr_M_reg=E.r_M),
                b["HID"], (1, LH)))
            ops.append(("D.head", ("mm", VOCAB), lambda E, r0, n, c0, cn: self._mmw(
                E, 1, LH, cn, b["HID"], self._wshard(self.lw["head"], LH, c0), b["LOGITS"] + c0 * BPE), b["LOGITS"], (1, VOCAB)))
            self._compile("decode", lambda ops=ops: self._emit_ops(ops, 1, "cols"), parallel=True)
            self.stage_ops["decode"] = (ops, 1)

        for slot in range(self.P, self.P + 1 + max_new) if decode else ():      # CUR slot -> the token's real slot, by KV head
            def append(slot=slot):
                def body(E):
                    self._prime_rows(E, 1)
                    for layer in range(LML):
                        for kvh in range(KVH):
                            if kvh % self.NE != E.e:
                                continue
                            for name in ("KC", "VC"):
                                E.ue.accelerator_memory_to_sram(accelerator_dram_address=self._kv(name, layer, kvh, self.CUR),
                                                                sram_address=0x00000, element_size=HD)
                                E.ue.sram_to_accelerator_memory(sram_address=0x00000,
                                                                accelerator_dram_address=self._kv(name, layer, kvh, slot),
                                                                element_size=HD)
                            self._vt_refresh(E, layer, kvh, slot)
                self._round(body)
            self._compile(f"append_{slot}", append, parallel=True)

        # action expert: action_in_proj trunk (primary) -> 28 expert layers -> norm -> velocity head
        e, n = self.ew, NWAY
        solo = lambda label, fn, addr, shape: (label, ("solo",), lambda E, r0, nn, c0, cn: fn(E), addr, shape)
        rms = lambda E, src, dst, gamma, eps=AIP_EPS: E.ue.rms_norm_core_dram(epsilon=eps, M=n, N=EH, A_DRAM_ADDR=src, OUTPUT_DRAM_ADDR=dst,
                                                                GAMMA_DRAM_ADDR=gamma, gpr_M_reg=E.r_M)
        V64 = UE_VECTOR_SIZE
        ops = [
            solo("A.t0", lambda E: self._mmw(E, n, V64, EH, b["FEAT"], e["t0"], b["E1"], e["t0_b"], silu_enable=True), b["E1"], (n, EH)),
            solo("A.t2", lambda E: rms(E, b["E1"], b["E2"], e["t2"]), b["E2"], (n, EH)),
            solo("A.t3", lambda E: self._mmw(E, n, EH, EH, b["E2"], e["t3"], b["E1"], e["t3_b"], silu_enable=True), b["E1"], (n, EH)),
            solo("A.t5", lambda E: rms(E, b["E1"], b["E2"], e["t5"]), b["E2"], (n, EH)),
            solo("A.t6", lambda E: self._mmw(E, n, EH, EH, b["E2"], e["t6"], b["E1"], e["t6_b"]), b["E1"], (n, EH)),
            solo("A.ln", lambda E: E.ue.layer_norm_core_dram(epsilon=AIP_EPS, M=n, N=EH, A_DRAM_ADDR=b["E1"], OUTPUT_DRAM_ADDR=b["X_A"],
                                                           GAMMA_DRAM_ADDR=e["ln_w"], BETA_DRAM_ADDR=e["ln_b"]), b["X_A"], (n, EH)),
        ]
        layers, x = self._stack_ops("E", n, EH, e["layers"], b["ROPE_EXP"], self.E0, CAP, b["MASK_EXP"])
        ops += layers
        ops += [
            solo("E.norm", lambda E, x=x: rms(E, x, b["E1"], e["norm"], eps=EXP_RMS_EPS), b["E1"], (n, EH)),
            solo("E.vel", lambda E: self._mmw(E, n, EH, V64, b["E1"], e["out"], b["VOUT"], e["out_b"]), b["VOUT"], (n, V64)),
        ]
        self._compile("expert", lambda ops=ops: self._emit_ops(ops, n, "cols"), parallel=True)
        self.stage_ops["expert"] = (ops, n)
        self._report_programs("LM + expert", t0)

    def profile(self, stage):
        """Where one decode step / one denoise step spends its time: re-run the stage's program
        with only one kind of op emitted (same rounds, same shards). Timing only -- the data
        these partial programs leave behind is meaningless, so call this after the real run."""
        ops, M = self.stage_ops[stage]
        variants = [("rendezvous only", "none", None), ("row ops", "row", None), ("matmuls", "mm", None),
                    ("attn: K/V/Q store + gather", "heads", ("store",)), ("attn: V^T block update", "heads", ("vt",)),
                    ("attn: scale + scores + P.V", "heads", ("attn",))]
        full = self._exec(stage)
        print(f"\nprofile: one {stage} step = {full / 1e3:.1f} ms on {self.NE} engine{'s' if self.NE > 1 else ''} "
              f"(each line re-runs the step with one kind of op; rendezvous is in every line)")
        base = None
        for label, only, parts in variants:
            self._attn_parts = parts or ("store", "vt", "attn")
            name = f"prof_{stage}_{label}"
            self._compile(name, lambda only=only: self._emit_ops(ops, M, "cols", only=only), parallel=True)
            us = self._exec(name)
            base = us if base is None else base
            net = us if only == "none" else us - base
            print(f"  {label:28s} {us / 1e3:8.1f} ms   net of rendezvous {net / 1e3:8.1f} ms  ({100 * net / (full or 1):4.0f}% of the step)")
        self._attn_parts = ("store", "vt", "attn")

    def probe(self, layer=0):
        """--probe: ONE layer of the vision tower and ONE layer of prefill, op by op, each op a
        short program of its own (the model is never run). Three timings per op:
          all    every engine doing its share
          half   the same at half the rows (vision: the small image shape instead of the large)
          solo   engine 0 doing its share while the others idle
        all/half ~ 2: time follows the rows. all/half ~ 1: a fixed cost per op.
        all/solo > 1: the engines slow each other down (they share the memory).
        Times are net of an empty round. lost = time - FLOPs / peak."""
        NE, b = self.NE, self.buf
        peak = NE * 128 / self._clock_period_ns * 1e3                       # FLOP / us, every engine

        def solo(emit):
            def run():
                full = self._round
                self._round = lambda body: full(lambda E: body(E) if E.e == 0 else None)
                try:
                    emit()
                finally:
                    del self._round
            return run

        def time_of(name, emit):
            self._compile(name, emit, parallel=True)
            return self._exec(name), self.flops[name]

        def table(title, rows, empty):
            """rows: [(label, emit_all, emit_half, parts)]; empty: (emit_all, emit_half)."""
            base = [time_of(f"probe {title} empty {i}", e)[0] if e else 0.0 for i, e in enumerate(empty)]
            base.append(time_of(f"probe {title} empty solo", solo(empty[0]))[0])
            print(f"\nprobe: {title} (empty round {base[0] / 1e3:.2f} ms, taken off every line)")
            print(f"  {'op':16s} {'all ms':>9} {'GFLOP':>8} {'util':>5} {'lost ms':>8} | {'half ms':>8} {'all/half':>8} | {'solo ms':>8} {'all/solo':>8}")
            total = 0.0
            for label, e_all, e_half, parts in rows:
                self._attn_parts, self._vattn_parts = parts or ("store", "vt", "attn"), parts or ("attn",)
                us, fl = time_of(f"probe {title} {label}", e_all)
                half = time_of(f"probe {title} {label} half", e_half)[0] - base[1] if e_half else None
                one = time_of(f"probe {title} {label} solo", solo(e_all))[0] - base[2]
                us -= base[0]
                total += us if label != "whole layer" and (parts is None or parts[0] in ("store", "vt", "attn")) else 0.0
                ratio = lambda x: f"{us / x:8.2f}" if x and x > 0 else f"{'-':>8}"
                print(f"  {label:16s} {us / 1e3:9.2f} {fl / 1e9:8.2f} {100 * fl / (us * peak) if us > 0 else 0:4.0f}% "
                      f"{(us - fl / peak) / 1e3:8.2f} | {half / 1e3 if half is not None else 0:8.2f} {ratio(half)} | {one / 1e3:8.2f} {ratio(one)}")
            print(f"  sum of the ops {total / 1e3:.2f} ms")
            self._attn_parts, self._vattn_parts = ("store", "vt", "attn"), ("attn",)

        # ---- vision: every engine runs the same image shape on its private buffers
        big = max(self.images, key=lambda im: im["n"])
        small = min(self.images, key=lambda im: im["n"])
        group = lambda label: "perm" if label.split(".")[1].startswith("perm") else "attn" if ".attn" in label else label.split(".")[1]

        def vemit(im, want):
            def body(E):
                self._prime(E, im["n"])
                for label, op, _, _ in self._encoder_steps(E, im["key"], im["n"], im["N"]):
                    if label.startswith(f"L{layer}.") and want in (None, group(label)):
                        op()
            return lambda: self._round(body)

        vempty = lambda im: (lambda: self._round(lambda E: self._prime(E, im["n"])))
        both = lambda f, *a: (f(big, *a), f(small, *a) if small["n"] < big["n"] else None)
        for im in (big, small):                                             # real rows into the layer's input
            self._compile("probe pre", lambda im=im: self._round(lambda E: self._emit_pre(E, im)), parallel=True)
            self._exec("probe pre")
        vrows = [(g, *both(vemit, g), p) for g, p in
                 [("norm1", None), ("q_proj", None), ("k_proj", None), ("v_t", None), ("perm", None),
                  ("attn", ("attn",)), *[("attn", p) for p in (("scale",), ("score",), ("pv",))], ("o_proj", None), ("norm2", None), ("fc1", None),
                  ("fc2", None), ("out", None)]]
        vrows = [(f"attn {p[0]}" if p else g, a, h, p) for g, a, h, p in vrows] + [("whole layer", *both(vemit, None), None)]
        table(f"vision layer {layer}, {big['n']} patches per engine (half = {small['n']})", vrows, both(vempty))

        # ---- prefill: the prompt's rows split over the engines
        P = self.P
        def lm(M):
            ops = self._stack_ops("P", M, LH, self.lw["layers"], b["ROPE_PRE"], 0, self.S, b["MASK_PRE"])[0]
            return [op for op in ops if op[0].startswith(f"P{layer}.")]
        full, half = lm(P), lm(P // 2)
        emit = lambda ops, M, only=None: (lambda: self._emit_ops(ops, M, "rows", only=only))
        rows = []
        for a, h in zip(full, half):
            name = a[0].split(".")[1]
            for p in ((("store",), ("vt",), ("attn",), ("scale",), ("score",), ("pv",)) if name == "attn" else (None,)):
                rows.append((f"attn {p[0]}" if p else name, emit([a], P), emit([h], P // 2), p))
        rows.append(("whole layer", emit(full, P), emit(half, P // 2), None))
        table(f"prefill layer {layer}, {P} rows over {NE} engines (half = {P // 2})", rows,
              (emit(full[:1], P, "none"), emit(half[:1], P // 2, "none")))

        # ---- one decode token and one denoise step: each op of all 28 layers back to back (a single
        # layer's op is too short to time). Column shards; "solo" = engine 0's columns alone.
        CAP, bf = self.KV_CAP, torch.bfloat16
        self.lm_write_mask("MASK_DEC", 1, torch.ones(CAP, dtype=torch.bool))
        self.lm_write_mask("MASK_EXP", NWAY, torch.ones(CAP, dtype=torch.bool))
        for name, n in (("ROPE_CUR", 2 * HD), ("ROPE_EXP", NWAY * 2 * HD), ("FEAT", NWAY * UE_VECTOR_SIZE)):
            self.dma_to_accelerator_memory(b[name], torch.zeros(n, dtype=bf))
        for stage, tag in (("decode", "D"), ("expert", "E")):
            ops, M = self.stage_ops[stage]
            cols = lambda sel, only=None, M=M: (lambda: self._emit_ops(sel, M, "cols", only=only))
            rows = []
            for name in dict.fromkeys(op[0].split(".")[1] for op in ops if op[0].startswith(f"{tag}0.")):
                sel = [op for op in ops if op[0][0] == tag and op[0][1:].split(".")[0].isdigit() and op[0].split(".")[1] == name]
                for p in ((("store",), ("vt",), ("attn",), ("scale",), ("score",), ("pv",)) if name == "attn" else (None,)):
                    rows.append((f"attn {p[0]}" if p else name, cols(sel), None, p))
            rows.append(("whole layer", cols(ops), None, None))        # here: the whole step, as it runs
            table(f"one {stage} step, {M} row{'s' if M > 1 else ''}, each op x {LML} layers (last line: the real step)", rows,
                  (cols(ops[:1], "none"), None))

        # ---- attention scores: the kernel writes the raw scores to DRAM, reads them back, normalises
        # and writes them again. "copy" is one read + one write of the same score matrix: what one
        # of those round trips costs. (No plain, softmax-free version of this matmul here: with
        # K = 128 it takes the board down -- every register reads 0xffffffff -- twice on 2026-11-18.)
        print("\nprobe: attention scores against one DRAM read + write of the score matrix (all heads of one layer / step)")
        CH = min(1 << 17, bank_elements())              # elements per DRAM <-> SRAM transfer

        def copy(ue, addr, elements):
            for e0 in range(0, elements, CH):
                take = min(CH, elements - e0)
                ue.accelerator_memory_to_sram(accelerator_dram_address=addr + e0 * BPE, sram_address=0x00000, element_size=take)
                ue.sram_to_accelerator_memory(sram_address=0x00000, accelerator_dram_address=addr + e0 * BPE, element_size=take)

        def vis(kind):
            def body(E):
                n, N, pb = big["n"], big["N"], self.pbuf[E.e]
                self._prime(E, n)
                score = pb["ATTN_SCRATCH"]
                for h in range(VN):
                    if kind == "copy":
                        copy(E.ue, score, n * N)
                        continue
                    self._flops_acc += 2 * n * VDP * N
                    kw = dict(softmax_enable=True, softmax_epsilon=SOFTMAX_EPSILON, C_DRAM_ADDR=self.mask[big["key"]], bias_mode="broadcast_N") if kind == "softmax" else {}
                    E.ue.matmat_mul_core(M=n, K=VDP, N=N, A_DRAM_ADDR=score + N * N * BPE, B_DRAM_ADDR=pb["K_HM"] + h * N * VDP * BPE,
                                         OUTPUT_DRAM_ADDR=score, gpr_M_reg=E.r_M, **kw)
            return lambda: self._round(body)

        def lm(kind, M, kv, mask, nl, row_mask):
            def body(E):
                self._prime_rows(E, M)
                pv = self.pbuf[E.e]
                for li in range(nl):
                    for kvh in range(KVH):
                        if kvh % NE != E.e:
                            continue
                        for _ in range(QH // KVH):
                            if kind == "copy":
                                copy(E.ue, pv["SCORE"], M * kv)
                                continue
                            self._flops_acc += 2 * M * HD * kv
                            kw = dict(softmax_enable=True, softmax_epsilon=SOFTMAX_EPSILON, C_DRAM_ADDR=mask, bias_mode="broadcast_N" if row_mask else "full_matrix") if kind == "softmax" else {}
                            E.ue.matmat_mul_core(M=M, K=HD, N=kv, A_DRAM_ADDR=pv["SQ"], B_DRAM_ADDR=self._kv("KC", li, kvh),
                                                 OUTPUT_DRAM_ADDR=pv["SCORE"], gpr_M_reg=E.r_M, **kw)
            return lambda: self._round(body)

        cases = [(f"vision, {big['n']} x {big['N']} keys, {VN} heads", vis),
                 (f"prefill, {P} x {self.S} keys, {QH} heads", lambda k: lm(k, P, self.S, b["MASK_PRE"], 1, False)),
                 (f"expert, {NWAY} x {CAP} keys, {QH} heads x {LML} layers", lambda k: lm(k, NWAY, CAP, b["MASK_EXP"], LML, True))]
        for what, make in cases:
            us, fl = time_of(f"probe sm {what} softmax", make("softmax"))
            print(f"  {what:44s} softmax {us / 1e3:8.2f} ms | FLOPs / peak {fl / peak / 1e3:8.2f} ms", end="", flush=True)
            print(f" | copy {time_of(f'probe sm {what} copy', make('copy'))[0] / 1e3:7.2f} ms", flush=True)

    def lm_read_kv(self, name, layer, n):
        return self.dma_from_accelerator_memory(self._kv(name, layer, 0), (KVH, self.KV_CAP, HD))[:, :n].float()


# ----------------------------------------------------------------------------- host weight prep

def prepare_lm_if4(ref):
    """IF4 packs of the LM matmuls and the lm_head (cached on disk), and the SAME dequantized
    weights installed into the reference so the oracle predicts the device."""
    import quant_lib
    bin_dir = Path(_HERE) / "alpamayo2_edge_bin"
    path = bin_dir / "lm_if4.pt"
    half = LI // 2

    def sources():
        yield "head", "vlm.lm_head.weight", None
        for li in range(LML):
            p = f"{LM}layers.{li}."
            for short, name in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj")):
                yield f"{li}.{short}", p + name + ".weight", None
            for i in range(2):      # fc1 by output rows, fc2 by input columns (64-aligned: blocks intact)
                yield f"{li}.fc1.{i}", p + "mlp.fc1.weight", (slice(i * half, (i + 1) * half), slice(None))
                yield f"{li}.fc2.{i}", p + "mlp.fc2.weight", (slice(None), slice(i * half, (i + 1) * half))

    if path.exists():
        packs = torch.load(path, weights_only=False)
        print(f"IF4 packs loaded from {path}")
    else:
        t0, packs = time.time(), {}
        for key, name, sl in sources():
            t = ref.w[name] if sl is None else ref.w[name][sl]
            data, scale = quant_lib.quantize("if4", t.float().cpu().to(torch.bfloat16).contiguous(), block_size=64)
            packs[key] = (data, scale, t.shape[0], t.shape[1])
        bin_dir.mkdir(exist_ok=True)
        torch.save(packs, path)
        print(f"IF4 packs built in {time.time() - t0:.0f}s -> {path}")
    for key, name, sl in sources():
        data, scale, n, k = packs[key]
        deq = quant_lib.dequant("if4", data, scale, n, k).to(ref.w[name].device, ref.w[name].dtype)
        if sl is None:
            ref.w[name] = deq
        else:
            ref.w[name][sl] = deq
    return packs


# ----------------------------------------------------------------------------- driver

def pick_sample(path):
    """A real-clip golden if one has been captured, else the synthetic one (real photographs
    through NVIDIA's processor at the driving resolutions)."""
    if path == "none":
        return None
    if path:
        return Path(path).expanduser()
    root = Path("~/a2e_golden").expanduser()
    have = sorted(d for d in root.glob("*") if (d / "packed.safetensors").exists())
    real = [d for d in have if not d.name.startswith("synthetic")]
    return (real or have)[0] if have else None      # None: the reference's built-in synthetic input


def utilization(ue, stage, programs, us):
    """One line: executed matmul FLOPs of a stage against the raw peak of the engines in use."""
    flops = sum(ue.done_flops.get(p, 0) for p in programs)
    peak = ue.NE * 128 * 1e3 / ue._clock_period_ns / 1e3                 # GFLOPS
    rate = flops / us / 1e3 if us else 0.0                               # FLOP / us -> GFLOPS
    ue.util = getattr(ue, "util", {})
    ue.util[stage] = (flops, us, rate, rate / peak)
    print(f"  [util] {stage}: {flops / 1e12:.2f} TFLOP in {us / 1e6:.1f} s = {rate:.0f} GFLOPS, "
          f"{100 * rate / peak:.0f}% of the {peak:.0f} GFLOPS peak ({ue.NE} engine{'s' if ue.NE > 1 else ''})")


def report(name, ref, got, extra=""):
    s, c = snr_db(ref, got), cos_sim(ref, got)
    print(f"  {name:22s} {str(tuple(got.shape)):>16s}  snr {s:6.1f} dB  cos {c:.5f}  {extra}")
    return s, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", default=CFG["defaults"]["dev"])
    ap.add_argument("--engines", default="max", help="engine count, or 'max' = every core the bitstream reports")
    ap.add_argument("--golden", default=None, help="sample dir with packed.safetensors (default: a real clip if captured, else synthetic)")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--ref-device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stop-at", choices=["vision", "prefill", "decode", "expert"], default="expert",
                    help="last stage to run on the device")
    ap.add_argument("--host-vision", action="store_true",
                    help="skip the device vision encoder + projector; upload the reference's image embeddings")
    ap.add_argument("--images", type=int, default=None, help="with --stop-at vision: run only the first K images")
    ap.add_argument("--staged", choices=["vision", "prefill"], default=None,
                    help="op by op with NaN + per-layer SNR checks, single engine (vision: one image)")
    ap.add_argument("--image-index", type=int, default=0, help="image for --staged vision")
    ap.add_argument("--stop-after", default=None, help="--staged: stop after this label, e.g. L0.attn_h0 / P0.out")
    ap.add_argument("--teacher", action="store_true",
                    help="decode NVIDIA's golden tokens instead of picking greedily, so the trajectory "
                         "compares like for like with the golden (leaves only the 4-bit / GELU effects)")
    ap.add_argument("--no-profile", dest="profile", action="store_false",
                    help="skip the per-op-kind timing of one decode step and one denoise step that follows the run")
    ap.add_argument("--profile-vision", action="store_true",
                    help="after the run, time the vision stage by op kind (recompiles it 7 times; adds a few minutes)")
    ap.add_argument("--full-last-layer", action="store_true",
                    help="prefill computes the whole last layer. Default: only its K/V (nothing reads the rest)")
    ap.add_argument("--causal-blocks", type=int, default=8,
                    help="prefill attention in this many causal blocks (1 = every query row against every key)")
    ap.add_argument("--probe", action="store_true",
                    help="do not run the model: time one vision layer and one prefill layer op by op (see probe())")
    ap.add_argument("--probe-layer", type=int, default=0)
    ap.add_argument("--split-front", action="store_true",
                    help="launch vision, projector, image scatter, prefill and the V^T build one by one (per-stage times "
                         "and the prompt-embedding check). Default: one merged instruction stream, one launch")
    ap.add_argument("--strassen-level", type=int, default=None, choices=(0, 1, 2, 3),
                    help="Strassen depth for the layers in --strassen-ops (0 = off; default 1); a layer whose widths "
                         "cannot split that deep uses the deepest level they allow")
    ap.add_argument("--strassen-ops", default=None,
                    help=f"comma list of {', '.join(ST_ALL_OPS)} (v = vision tower, pj = projector, lm = prefill); "
                         f"default {','.join(ST_DEFAULT_OPS)}")
    ap.add_argument("--max-new", type=int, default=CFG["model"]["max_new_tokens"])
    ap.add_argument("--steps", type=int, default=CFG["action_expert"]["flow_steps"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-snr", type=float, default=20.0, help="vision / projector gate vs the hw-gelu reference (dB)")
    ap.add_argument("--min-cos", type=float, default=0.99)
    ap.add_argument("--max-traj-err", type=float, default=0.5, help="gate: max |xyz error| vs the device-equivalent reference (m)")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                    help="not supported: this script always compiles and never writes or loads a program image")
    args = ap.parse_args()
    if args.run_from_bin:
        sys.exit("--run-from-bin: alpamayo2_edge_test.py has no program-image cache (it always compiles); "
                 "there is nothing to replay")
    if args.probe:
        args.max_new = 1
    vision_only = args.stop_at == "vision" or args.staged == "vision"
    global ST_LEVEL, ST_OPS, ST_LAYERS
    ST_LAYERS = (args.probe_layer,) if args.probe else None
    if args.strassen_level is not None or args.strassen_ops is not None:
        ST_LEVEL = 1 if args.strassen_level is None else args.strassen_level
        ST_OPS = (tuple(o for o in args.strassen_ops.split(",") if o) if args.strassen_ops else ST_DEFAULT_OPS) if ST_LEVEL else ()
    assert all(o in ST_ALL_OPS for o in ST_OPS), f"--strassen-ops: unknown entry in {ST_OPS}"
    if ST_LEVEL:
        print(f"Strassen level {ST_LEVEL} on {', '.join(ST_OPS)}")

    sample = pick_sample(args.golden)
    if sample is None:      # no captured sample (capture needs NVIDIA's code): small built-in input, no NVIDIA comparison
        packed, golden = synthetic_inputs(Alpamayo2EdgeRef(resolve_model_dir(args.model_dir), prefixes=("none",))), None
    else:
        packed = load_file(str(sample / "packed.safetensors"))
        golden = load_file(str(sample / "golden.safetensors")) if (sample / "golden.safetensors").exists() else None
    pixels = packed["tokenized_data.pixel_values"].float()
    grid = packed["tokenized_data.image_grid_thw"].long()
    grids = [(int(h), int(w)) for _, h, w in grid.tolist()]
    sizes = [h * w for h, w in grids]
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    print(f"sample {sample}: {len(grids)} images, {sum(sizes)} patches")

    # Oracle = the host reference made device-equivalent: hw GELU in vision / projector, IF4 LM.
    dtype = torch.bfloat16 if args.ref_device.startswith("cuda") else torch.float32
    ref = Alpamayo2EdgeRef(resolve_model_dir(args.model_dir), device=args.ref_device, dtype=dtype,
                           prefixes=(VIS, PROJ) if vision_only else None)
    if golden is not None and not vision_only:      # the constants NVIDIA's model really held
        ref.freqs = golden["freqs"].float().to(ref.dev)
        ref.stats = dict(zip(STAT_KEYS, golden["act_stats"].float().tolist()))
    image_ids = [args.image_index] if args.staged == "vision" else list(range(len(grids)))[: args.images if vision_only else None]

    def reference(i, hw_gelu):
        stages, layers = {}, []
        out = ref.vision_encode(pixels[starts[i] : starts[i] + sizes[i]], grid[i : i + 1],
                                stages=stages, hw_gelu=hw_gelu, layer_outs=layers)
        return stages["vision_embed"], layers, out

    user_dma_core.set_dma_device(args.dev)
    user_dma_core.configure_clock_from_hardware()
    # lm.* Strassen makes its weight sums online (nn_lib): three pieces in URAM_A, sized to the
    # live bank by strassen_piece_elements(), so every depth keeps Strassen (guard only).
    if any(o.startswith("lm.") for o in ST_OPS) and 3 * 2 * nn_lib.strassen_piece_elements() > bank_bytes():
        ST_OPS = tuple(o for o in ST_OPS if not o.startswith("lm."))
        print(f"reduced-depth SRAM: lm.* Strassen off (online sums do not fit the bank); Strassen on {', '.join(ST_OPS) or 'nothing'}")
    if "pj.fc2" in ST_OPS and _pj_k_parts() > 1:   # the projector fc2 runs as K-slices instead (emit_projector)
        ST_OPS = tuple(o for o in ST_OPS if o != "pj.fc2")
    cores = getattr(user_dma_core, "ANDROMEDA_CORE_COUNT", None) or 1
    engines = 1 if args.staged else (cores if args.engines == "max" else int(args.engines))
    assert 1 <= engines <= cores, f"--engines {engines} but the bitstream reports {cores} core(s)"
    print(f"engines: {engines} of {cores}")
    ue = Alpamayo2Edge_UnifiedEngine(dev=args.dev, engines=engines)
    mhz = 1e3 / ue._clock_period_ns
    print(f"clock {mhz:.1f} MHz -> raw peak {engines * 128 * mhz / 1e3:.1f} GFLOPS ({engines} x 128 FLOP/cycle)")
    # One stream for the front half unless a mode needs its stages one at a time.
    args.merge_front = not (args.split_front or args.host_vision or args.staged or vision_only or args.profile_vision)
    ue.kv_only_last, ue.causal_blocks = not args.full_last_layer, args.causal_blocks
    if args.merge_front:
        ue.defer = set(FRONT)
    ue.vision_weight_init(ref, sorted(set(grids)))
    ue.vision_tensor_init(grids)
    ue.vision_upload_pixels(pixels)

    if args.staged == "vision":
        with torch.no_grad():
            emb, layers, out = reference(args.image_index, hw_gelu=True)
        ue.vision_run_staged(args.image_index, emb, layers, out, stop_after=args.stop_after)
        return

    ok, hw_ms = True, {}
    hw_s = lambda k: f"hw {hw_ms[k] / 1e3:.1f} s" if k in hw_ms else "hw time in 'front'"
    rows = sum(sizes[i] for i in image_ids)
    ue.projector_init(ref)

    # ------------------------------------------------------------ vision + projector
    if args.host_vision:
        with torch.no_grad():
            img_ref = ref.project(ref.vision_encode(pixels, grid, hw_gelu=True), hw_gelu=True)
        ue.dma_to_accelerator_memory(ue.buf["IMG"], img_ref.to(torch.bfloat16).cpu().contiguous().flatten())
        img = img_ref.float().cpu()
        print("vision + projector: SKIPPED on the device (--host-vision), reference image embeddings uploaded")
    else:
        ue.vision_compile(image_ids)
        ue.projector_compile(rows)
        if not args.merge_front:
            hw_ms["vision"] = ue._exec("vision", timeout=3600.0) / 1e3
            hw_ms["projector"] = ue._exec("projector") / 1e3
            utilization(ue, "vision", ["vision"], hw_ms["vision"] * 1e3)
            utilization(ue, "projector", ["projector"], hw_ms["projector"] * 1e3)

        def check_vision():         # read the vision / projector outputs back and gate them; -> image embeddings
            nonlocal ok
            print(f"\n{'image':>5} {'grid':>6} | vs hw-gelu ref: {'snr dB':>7} {'cos':>8} | vs published: {'snr dB':>7} {'cos':>8}")
            hw, pub, got = [], [], []
            with torch.no_grad():
                for i in image_ids:
                    dev_out = ue.vision_read(i)
                    r_hw, r_pub = reference(i, True)[2].float().cpu(), reference(i, False)[2].float().cpu()
                    hw.append(r_hw); pub.append(r_pub); got.append(dev_out)
                    s, c = snr_db(r_hw, dev_out), cos_sim(r_hw, dev_out)
                    bad = bool(torch.isnan(dev_out).any()) or s < args.min_snr or c < args.min_cos
                    ok &= not bad
                    print(f"{i:5d} {grids[i][0]:>3}x{grids[i][1]:<2} | {s:23.1f} {c:8.5f} | "
                          f"{snr_db(r_pub, dev_out):21.1f} {cos_sim(r_pub, dev_out):8.5f}{'  FAIL' if bad else ''}")
                hw, pub, got = torch.cat(hw), torch.cat(pub), torch.cat(got)
                print(f"\nall {len(image_ids)} images: vs hw-gelu ref {snr_db(hw, got):.1f} dB cos {cos_sim(hw, got):.5f} | "
                      f"vs published {snr_db(pub, got):.1f} dB cos {cos_sim(pub, got):.5f} | {hw_s('vision')}")
                # Projector: isolated (reference projector fed the DEVICE vision output) and end to end.
                img = ue.projector_read(rows)
                on = lambda t: t.to(ref.dev, ref.dt)
                iso, e2e_hw, e2e_pub = (ref.project(on(got), hw_gelu=True).float().cpu(),
                                        ref.project(on(hw), hw_gelu=True).float().cpu(), ref.project(on(pub)).float().cpu())
            s, c = snr_db(iso, img), cos_sim(iso, img)
            proj_bad = bool(torch.isnan(img).any()) or s < args.min_snr or c < args.min_cos
            ok &= not proj_bad
            print(f"projector {tuple(img.shape)} {hw_s('projector')}: isolated {s:.1f} dB cos {c:.5f}{'  FAIL' if proj_bad else ''} | "
                  f"end to end vs hw-gelu ref {snr_db(e2e_hw, img):.1f} dB cos {cos_sim(e2e_hw, img):.5f} | "
                  f"vs published {snr_db(e2e_pub, img):.1f} dB cos {cos_sim(e2e_pub, img):.5f}")
            return img
        if not args.merge_front:
            img = check_vision()
    if vision_only:
        print(f"hw ms: {hw_ms}")
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    # ------------------------------------------------------------ LM setup
    ids = packed["tokenized_data.input_ids"][0]
    types = packed["tokenized_data.mm_token_type_ids"][0]
    L = ids.shape[0]
    P = L - 1                                   # the last prompt token is the first decode step
    packs = prepare_lm_if4(ref)
    ue.lm_weight_init(ref, packs)
    del packs
    ue.expert_weight_init(ref)
    ue.lm_tensor_init(P, args.max_new)
    S, CAP = ue.S, ue.KV_CAP
    pos, delta = ref.mrope_positions(types, grid)
    emb_table = ref.w[LM + "embed_tokens.weight"]

    # prompt embeddings: text rows from the host table, image rows scattered on the device from
    # the projector output. Pad rows [P, S) repeat text rows (finite, never attended by real rows).
    is_img = ids == ref.image_token
    x = emb_table[ids.to(ref.dev)].float().cpu()
    x[is_img] = 0
    text_rows = torch.nonzero(~is_img[:P]).flatten()
    x_pad = torch.cat([x[:P], x[text_rows[torch.arange(S - P) % len(text_rows)]]])
    ue.dma_to_accelerator_memory(ue.buf["X_A"], x_pad.to(torch.bfloat16).contiguous().flatten())
    runs, src, i = [], 0, 0
    while i < P:
        if is_img[i]:
            j = i
            while j < P and is_img[j]:
                j += 1
            runs.append((i, src, j - i))
            src, i = src + j - i, j
        else:
            i += 1
    assert src == rows // MERGE2, f"{src} image placeholders vs {rows // MERGE2} image embeddings"
    slot_pos = torch.cat([pos[:, :P], (torch.arange(P, S) + delta).expand(3, -1)], 1)
    ue.lm_write_rope("ROPE_PRE", *ref.rope_cos_sin(slot_pos))
    ue.lm_compile(runs, args.max_new)
    if args.probe:
        ue.probe(args.probe_layer)
        return
    if args.merge_front:        # one launch: vision -> projector -> image scatter -> prefill -> V^T build
        ue.front_compile()
        hw_ms["front"] = ue._exec("front", timeout=3600.0) / 1e3
        utilization(ue, "front", ["front"], hw_ms["front"] * 1e3)
        img = check_vision()

    # ------------------------------------------------------------ prefill
    with torch.no_grad():
        embeds = ref.embed_prompt(ids, img.to(ref.dev, ref.dt))
        cache = KVCache(ref.n_lm, ref.kv_heads, L + args.max_new + 1, ref.hd, ref.dev, ref.dt)
        ref_layers = []
        ref.lm_forward(embeds[:P], pos[:, :P], cache, layer_outs=ref_layers)
    print("\nLM (reference = IF4 weights, fed the device's image embeddings)")
    if not args.merge_front:    # merged: the layers have already overwritten X_A
        ue._exec("scatter_img")
        emb_dev = ue.dma_from_accelerator_memory(ue.buf["X_A"], (S, LH)).float()[:P]
        report("prompt embeddings", embeds[:P].float().cpu(), emb_dev)

    if args.staged == "prefill":
        ops, _ = ue._stack_ops("P", P, LH, ue.lw["layers"], ue.buf["ROPE_PRE"], 0, S, ue.buf["MASK_PRE"])
        ref_for = lambda label: ref_layers[int(label[1:].split(".")[0])].float().cpu() if label.endswith(".out") else None
        if ue._staged(ue._ops_as_steps(ops, P), lambda: ue._prime_rows(ue.eng[0], P), P, S, ref_for, args.stop_after, timeout=600.0):
            print("staged prefill complete")
        return

    if not args.merge_front:
        hw_ms["prefill"] = (ue._exec("prefill", timeout=3600.0) + ue._exec("build_vt")) / 1e3
    x_dev = ue.dma_from_accelerator_memory(ue.prefill_out, (S, LH)).float()[:P]
    last = LML - 1 - ue.kv_only_last                # the last layer whose output exists on the device
    s, c = report(f"prefill layer {last}", ref_layers[last].float().cpu(), x_dev, hw_s("prefill"))
    ok &= not bool(torch.isnan(x_dev).any())
    if not args.merge_front:
        utilization(ue, "prefill", ["prefill"], hw_ms["prefill"] * 1e3)
    for layer in (0, LML - 1):
        for name, store in (("KC", cache.K), ("VC", cache.V)):
            report(f"{name[0].lower()} cache layer {layer}", store[layer, :, :P].float().cpu(), ue.lm_read_kv(name, layer, P))
    if args.stop_at == "prefill":
        print(f"hw ms: {hw_ms}")
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    # ------------------------------------------------------------ decode (greedy on device logits)
    head = ref.w["vlm.lm_head.weight"]
    tok, index, out, agree, dec_us = int(ids[-1]), P, [], 0, 0.0
    dec_step_us = []                # device latency of every decode step (decode + KV append), for TEST_RESULT
    teacher = golden["generated_ids"].tolist() if (args.teacher and golden is not None) else None
    assert not args.teacher or teacher is not None, "--teacher needs a golden.safetensors with generated_ids"
    slots = torch.arange(CAP)
    print("\ndecode")
    while True:
        ue.dma_to_accelerator_memory(ue.buf["X_A"], emb_table[tok].to(torch.bfloat16).cpu().contiguous())
        ue.lm_write_rope("ROPE_CUR", *ref.rope_cos_sin(torch.full((3, 1), index + delta)))
        ue.lm_write_mask("MASK_DEC", 1, (slots < index) | (slots == ue.CUR))
        dec_step_us.append(ue._exec("decode") + ue._exec(f"append_{index}"))
        dec_us += dec_step_us[-1]
        with torch.no_grad():
            h = ref.lm_forward(emb_table[tok][None], torch.full((3, 1), index + delta), cache)
        if out and out[-1] == ref.anchor:
            break
        logits = ue.dma_from_accelerator_memory(ue.buf["LOGITS"], (VOCAB,)).float()
        ref_logits = torch.nn.functional.linear(h[0], head).float().cpu()
        nxt, ref_nxt = ref.pick(logits, "greedy", None, 0.6, 0.98), ref.pick(ref_logits, "greedy", None, 0.6, 0.98)
        agree += nxt == ref_nxt
        if teacher is not None:
            assert len(out) < len(teacher), "the golden token list ended without the anchor"
            nxt = teacher[len(out)]
        print(f"  step {len(out):2d} token {nxt:6d} (reference {ref_nxt:6d})  logits snr {snr_db(ref_logits, logits):5.1f} dB")
        ok &= not bool(torch.isnan(logits).any())
        if len(out) == args.max_new - 1 and nxt != ref.anchor:
            print(f"  no <|traj_future_start|> within {args.max_new} tokens: forcing it so the expert still runs")
            nxt = ref.anchor
        out.append(nxt)
        tok, index = nxt, index + 1
    n_cached = index + 1
    hw_ms["decode"] = dec_us / 1e3
    utilization(ue, "decode", ["decode"], dec_us)
    print(f"  {len(out)} tokens{' (teacher-forced: NVIDIA golden)' if teacher else ''}, device pick agrees with the "
          f"reference's pick on {agree}/{len(out)}, hw {dec_us / 1e6:.1f} s")
    if golden is not None:
        print(f"  NVIDIA golden tokens: {golden['generated_ids'].tolist()}\n  device tokens:        {out}")
    try:
        from transformers import AutoTokenizer
        print("  reasoning:", AutoTokenizer.from_pretrained(str(ref.dir)).decode(out[:-1]))
    except Exception as exc:        # the text is cosmetic; never fail the run on it
        print(f"  (reasoning text not decoded: {exc})")
    if args.stop_at == "decode":
        print(f"hw ms: {hw_ms}")
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    # ------------------------------------------------------------ action expert
    # Host per Euler step: Fourier features of the current action (no sin/cos core) and the update.
    n = NWAY
    ue.lm_write_rope("ROPE_EXP", *ref.rope_cos_sin((n_cached + delta + torch.arange(n)).expand(3, n)))
    ue.lm_write_mask("MASK_EXP", n, (slots < n_cached) | ((slots >= ue.E0) & (slots < ue.E0 + n)))
    if golden is not None and "x_steps" in golden:
        x0 = golden["x_steps"][0].float()
    else:
        x0 = torch.randn(n, 2, generator=torch.Generator().manual_seed(args.seed))
    ts = torch.linspace(0.0, 1.0, args.steps + 1)
    xa, exp_us, v_dev = x0.clone(), 0.0, []
    for i in range(args.steps):
        xd = xa.to(ref.dev)
        f = torch.cat([ref.fourier(xd[:, 0]), ref.fourier(xd[:, 1]), ref.fourier(ts[i].to(ref.dev)).expand(n, -1)], -1)
        feat = torch.zeros(n, UE_VECTOR_SIZE)
        feat[:, : f.shape[1]] = f.float().cpu()
        ue.dma_to_accelerator_memory(ue.buf["FEAT"], feat.to(torch.bfloat16).flatten())
        exp_us += ue._exec("expert")
        v = ue.dma_from_accelerator_memory(ue.buf["VOUT"], (n, UE_VECTOR_SIZE)).float()[:, :2]
        ok &= not bool(torch.isnan(v).any())
        v_dev.append(v)
        xa = xa + (ts[i + 1] - ts[i]) * v
    hw_ms["expert"] = exp_us / 1e3
    with torch.no_grad():
        st = {}
        cache.n = n_cached
        act_ref = ref.denoise(cache, delta, x0, args.steps, st).float().cpu()
    hist_xyz = packed["traj_data.ego_history_xyz"].reshape(-1, 3)
    hist_rot = packed["traj_data.ego_history_rot"].reshape(-1, 3, 3)
    xyz_dev, _ = ref.action_to_traj(xa, hist_xyz, hist_rot)
    xyz_ref, _ = ref.action_to_traj(act_ref, hist_xyz, hist_rot)
    print("\naction expert")
    v_ref = st["v_steps"].float().cpu()
    print("  v per step dB:", " ".join(f"{snr_db(v_ref[i], v_dev[i]):.0f}" for i in range(args.steps)))
    report("action", act_ref, xa, f"hw {exp_us / 1e6:.1f} s")
    utilization(ue, "expert", ["expert"], exp_us)
    err = float((xyz_dev - xyz_ref).abs().max())
    report("trajectory xyz", xyz_ref, xyz_dev, f"max |err| {err:.3f} m vs device-equivalent reference")
    ok &= err <= args.max_traj_err
    if golden is not None and "pred_xyz" in golden:
        g = golden["pred_xyz"].float().reshape(-1, 3)
        print(f"  vs NVIDIA golden (teacher noise; tokens {'equal' if out == golden['generated_ids'].tolist() else 'DIFFER'}): "
              f"max |err| {float((xyz_dev - g).abs().max()):.3f} m, snr {snr_db(g, xyz_dev):.1f} dB")
    if "gt_xyz" in (golden or {}):
        gt = golden["gt_xyz"].float().reshape(-1, 3)
        k = min(50, gt.shape[0], xyz_dev.shape[0])
        print(f"  ADE@5s vs logged future: {float((xyz_dev[:k, :2] - gt[:k, :2]).norm(dim=-1).mean()):.3f} m")

    print(f"\nhw time ({engines} engine{'s' if engines > 1 else ''}): " + ", ".join(f"{k} {v / 1e3:.1f} s" for k, v in hw_ms.items())
          + f" | total {sum(hw_ms.values()) / 1e3:.1f} s")
    print(f"\n{'stage':10s} {'TFLOP':>8} {'time s':>8} {'GFLOPS':>8} {'of peak':>8}")
    for stage, (fl, us, rate, frac) in ue.util.items():
        print(f"{stage:10s} {fl / 1e12:8.2f} {us / 1e6:8.1f} {rate:8.0f} {100 * frac:7.0f}%")
    fl, us = sum(v[0] for v in ue.util.values()), sum(v[1] for v in ue.util.values())
    peak = ue.NE * 128 * 1e3 / ue._clock_period_ns / 1e3
    print(f"{'total':10s} {fl / 1e12:8.2f} {us / 1e6:8.1f} {fl / us / 1e3 if us else 0:8.0f} {100 * (fl / us / 1e3 if us else 0) / peak:7.0f}%   "
          f"(matmul FLOPs incl. attention; norms, RoPE and elementwise ops are not counted)")
    if args.profile:
        ue.profile("decode")
        ue.profile("expert")
    if args.profile_vision and "vision" in ue.hw_us:
        ue.profile_vision()
    # one machine-readable line for model_auto_test.py. Stages = the [util] table above: hw_s is the
    # device latency counter summed over the stage's launches, gflop the matmul FLOPs (incl. attention;
    # norms, RoPE and elementwise ops are not counted) of the programs executed in it.
    peak_gflops = user_dma_core.CORE_CLOCK_FREQ_HZ * 128 / 1e9 * engines if user_dma_core.CORE_CLOCK_FREQ_HZ else peak
    counts = {"decode": f" ({len(dec_step_us)} steps)", "expert": f" ({args.steps} steps)"}
    stages = [{"name": stage + counts.get(stage, ""), "hw_s": us_ / 1e6, "gflop": fl_ / 1e9,
               "gflops": (fl_ / us_ / 1e3) if us_ else None,
               "pct_peak": (100 * fl_ / us_ / 1e3 / peak_gflops) if us_ else None}
              for stage, (fl_, us_, _rate, _frac) in ue.util.items()]
    avg_gflops = (fl / us / 1e3) if us else None
    noise = "NVIDIA golden x_steps[0]" if (golden is not None and "x_steps" in golden) else f"seed {args.seed}"
    result = {"passed": bool(ok), "traj_max_err_m": round(err, 4), "tokens": len(out),
              "engines": engines, "hw_s": round(sum(hw_ms.values()) / 1e3, 1),
              "input": (f"sample {sample if sample is not None else 'built-in synthetic'}: {len(grids)} camera images "
                        f"(patch grids {'/'.join(f'{h}x{w}' for h, w in grids)}, {sum(sizes)} patches), "
                        f"{L} prompt tokens, ego history {tuple(hist_xyz.shape)}, expert noise {noise}"),
              "output": (f"trajectory xyz {tuple(xyz_dev.shape)}, max |err| {err:.3f} m vs device-equivalent reference; "
                         f"{len(out)} tokens decoded ({agree}/{len(out)} agree with the reference pick), "
                         f"{args.steps} flow steps"),
              "peak_gflops": peak_gflops, "stages": stages,
              "total_hw_s": us / 1e6, "total_gflop": fl / 1e9, "avg_gflops": avg_gflops,
              "avg_pct_peak": (100 * avg_gflops / peak_gflops) if avg_gflops is not None else None,
              # P prompt rows are prefilled; the last prompt token is the first decode step. Rates are
              # decode steps per second of DEVICE time (the host loop also runs the reference model).
              "prefill_tokens": int(P), "decoded_tokens": len(out),
              "decode_first_tok_s": (1e6 / dec_step_us[0]) if dec_step_us and dec_step_us[0] else None,
              "decode_avg_tok_s": (len(dec_step_us) * 1e6 / dec_us) if dec_us else None}
    # weights live once, in the primary's params region (all engines read that copy); the workers'
    # params windows only hold kernel constants
    result["dram_weight_regions"] = [[getattr(ue, "_params_dram_base", 0), getattr(ue, "_next_params_dram_addr", 0)]]
    print("TEST_RESULT:" + json.dumps(result))
    print("PASS" if ok else f"FAIL (gates: vision/projector snr >= {args.min_snr} dB, no NaN, trajectory max err <= {args.max_traj_err} m)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
