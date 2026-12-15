#!/usr/bin/env python3
"""
ACT (Action Chunking Transformer, LeRobot) inference on the Unified Engine.

Inference graph (VAE encoder is train-only; latent z = 0):
  per camera: ResNet-18 (BN folded) -> 15x20x512 feature map -> 1x1 proj -> 300 tokens
  tokens = [latent_proj(0), state_proj(state), cam0 (300), cam1 (300)]      S = 602 -> 640
  4 x post-norm encoder layers (8 heads x 64, FFN 3200 ReLU)
  1 x post-norm decoder layer over 100 (-> 128) zero queries + learned query pos
  final LayerNorm -> action head 512 -> ACTION_DIM                           -> (100, ACTION_DIM)

Inputs come from act_bin/ (self-generated on first run; act_export.py in the lerobot env
can optionally replace them with a real checkpoint + CPU golden reference.npz):
  act_weights.pt  fp32 state_dict + host-precomputed positional tables
  reference.npz   the exact model inputs used for the golden run + CPU intermediates

Usage:
  python act_test.py --engines 8        # compile + dump programs (params.bin reused if current)
  python act_test.py --engines 8 --run-from-bin   # load cached programs + run, no compile
  python act_test.py --engines 8 --profile   # per-section ms / GFLOP / utilization
  python act_test.py --cleanup          # drop cached params/programs
  python act_test.py --dev xdma0 --device kintex7

Bins (act_bin/): params.bin is the weight blob (engine-count independent); programs_e<N>/ holds
the primary + worker instruction streams and the compile-time constants for N engines. The cache
key is the weights file + a hash of this source, so stale bins are never loaded. Every run
compiles and re-dumps programs_e<N>/; only --run-from-bin loads it (error if missing or stale).

Execution model: one instruction stream per engine, one host launch per inference. Every stage
is a sharded region replayed on all engines (MultiEngineScheduler, master/worker four-phase
barrier). The two camera backbones run concurrently on NE/2 engines each.

Layout / kernel conventions:
  * conv activations are HWC "padded grids" [(H+2)*(W+2), C] with a zero border that is never
    written (only real pixels are computed).
  * every 3x3 conv is the on-chip window kernel (conv3x3_rows): input rows + halo resident in
    URAM A, the 3x3 window assembled per pixel by SRAM copies, one matvec per (N-strip, K-group)
    against resident weights. Bias rides in a ones-column block of the weights; residuals and
    K-group partials go through the bias BRAM. Big-weight convs shard by output channel.
  * stem 7x7/s2: host space-to-depth(4) of the image (48 -> 64 ch) turns it into a 3x3 window
    conv over the 120x160 super-grid, one per sub-pixel plane; maxpool folds the 9 plane taps
    on-chip with max(a, b) = b + relu(a - b) (ReLU = identity-matvec clamp).
  * transformer: token rows sharded across engines, attention sharded by head; fused Q/K/V and
    o_proj with head scatter/gather via strided DMA.
"""
import builtins
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))

import numpy as np
import torch

_original_print = builtins.print
_SILENT_MODE = False


def quiet_print(*args, **kwargs):
    if _SILENT_MODE:
        return
    _original_print(*args, **kwargs)


builtins.print = quiet_print

import user_dma_core
import ue_sram
from user_dma_core import (
    DMA_DEVICE_H2C, DMA_DEVICE_C2H, DRAM_INSTRUCTION_ADDR,
    set_dma_device, UnifiedEngine, UE_MODE,
)

_BPE = 2
NEG_INF = float("-inf")

ACT_PARAMS_BASE = 0x00000000
ACT_TENSOR_BASE = 0x40000000
ACT_PROGRAM_BASE = 0x80000000


def pad64(x: int) -> int:
    return ((x + 63) // 64) * 64


def snr_db(ref: np.ndarray, hw: np.ndarray) -> float:
    ref = ref.astype(np.float64).ravel()
    err = ref - hw.astype(np.float64).ravel()
    den = np.linalg.norm(err)
    if den == 0:
        return float("inf")
    return 20.0 * math.log10(np.linalg.norm(ref) / den)


# ---------------------------------------------------------------------------
# Geometry of a padded HWC grid
# ---------------------------------------------------------------------------

class Grid:
    """Zero-bordered HWC activation: rows = (H+2)*(W+2), each C wide."""

    def __init__(self, H: int, W: int, C: int):
        self.H, self.W, self.C = H, W, C
        self.Hp, self.Wp = H + 2, W + 2

    @property
    def rows(self) -> int:
        # + one slack row: the conv window of the last output row reads one grid row past H+1
        return self.Hp * self.Wp + self.Wp + 2

    @property
    def numel(self) -> int:
        return self.rows * self.C

    def idx(self, h: int, w: int) -> int:
        """Grid row index of interior pixel (h, w), 0-based interior coords."""
        return (h + 1) * self.Wp + (w + 1)

    @property
    def conv_M(self) -> int:
        """Grid rows spanned by the interior (used by the dense 1x1 downsample matmul)."""
        return self.H * self.Wp


# ---------------------------------------------------------------------------
# Engine subclass
# ---------------------------------------------------------------------------

class ACT_UnifiedEngine(UnifiedEngine):
    D, NH, HD, FF = 512, 8, 64, 3200
    N_ENC, N_DEC = 4, 1
    CHUNK, CHP = 100, 128           # decoder queries, padded
    N_CAMS = 2
    IMG_H, IMG_W = 480, 640
    STATE_DIM = ACTION_DIM = 6   # 5 arm joints + gripper
    LATENT = 32
    FEAT_H, FEAT_W = 15, 20
    S = 2 + N_CAMS * FEAT_H * FEAT_W  # 602
    SP = pad64(S)                    # 640
    BN_EPS = 1e-5
    # lerobot ACT: every encoder/decoder norm is nn.LayerNorm(dim_model) -> torch default eps 1e-5
    # (lerobot/policies/act/modeling_act.py norm1/norm2/norm3/norm).
    LN_EPS = 1e-5
    SOFTMAX_EPS = 1e-10

    # ResNet-18 stage table (after the stem+pool at 120x160x64)
    STAGES = [  # (name, C_out, stride, H_out, W_out)
        ("layer1", 64, 1, 120, 160),
        ("layer2", 128, 2, 60, 80),
        ("layer3", 256, 2, 30, 40),
        ("layer4", 512, 2, 15, 20),
    ]

    BIN_SUBDIR = "act_bin"
    USE_BIN_CACHE = True    # params.bin once + programs per engine count (act_bin/programs_e<N>/)
    DMA_CHUNK_BYTES = 1 * 1024 * 1024

    # Worker engine arenas (absolute DRAM): above the primary's program region, 128 MB each.
    WORKER_ARENA_BASE = 0x90000000
    WORKER_ARENA_STRIDE = 0x08000000
    WORKER_TENSOR_OFF = 0x01000000
    WORKER_PROGRAM_OFF = 0x04000000

    def __init__(self, script_dir: str = SCRIPT_DIR, num_engines: int = 1, conv_router: bool = False):
        super().__init__(params_dram_base=ACT_PARAMS_BASE,
                         tensor_dram_base=ACT_TENSOR_BASE,
                         program_dram_base=ACT_PROGRAM_BASE)
        self.NE = num_engines
        self.conv_router = conv_router  # layer2-4 3x3/s1 convs via conv2d_auto(strategy="wino")
        self.SNE = num_engines          # engines in the current shard group (backbone: NE/2 per camera)
        self.EOFF = 0                   # global index of the group's first engine (per-engine scratch)
        self.sched = None
        self.worker_progs = []
        if num_engines > 1:
            from multi_engine_shard import MultiEngineScheduler
            self.sched = MultiEngineScheduler(
                self, num_engines=num_engines,
                worker_dram_base=self.WORKER_ARENA_BASE, worker_dram_stride=self.WORKER_ARENA_STRIDE,
                worker_tensor_offset=self.WORKER_TENSOR_OFF, worker_program_offset=self.WORKER_PROGRAM_OFF,
                allow_unaligned_rows=True, handshake="four_phase", region_rendezvous="master_worker")
        self.script_dir = script_dir
        with open(os.path.join(script_dir, "act_config.json")) as f:
            self.cfg = json.load(f)
        self.bin_dir = os.path.join(script_dir, self.BIN_SUBDIR)

        self.cache_meta = self.load_params() if self.USE_BIN_CACHE else None
        self.params_from_bin = self.cache_meta is not None
        if not self.params_from_bin:
            self.weight_init()
        self.tensor_init()
        from models.controller_replicas import ControllerReplicas
        self._controller_replicas = ControllerReplicas(self, num_engines)
        self._controller_weight_end = self.get_params_dram_addr()

    # ------------------------------------------------------------------
    # DRAM helpers
    # ------------------------------------------------------------------

    def _alloc_param(self, t: torch.Tensor) -> int:
        t = t.to(torch.bfloat16).contiguous()
        addr = self.get_params_dram_addr()
        self.allocate_params_dram(t.numel() * _BPE)
        self.dma_to_accelerator_memory(addr, t)
        return addr

    def _alloc_tensor(self, numel: int, zero: bool = False) -> int:
        addr = self.allocate_tensor_dram(numel * _BPE)
        if zero:
            self._zero_fill(addr, numel)
        return addr

    def _zero_fill(self, addr: int, numel: int) -> None:
        chunk = self.DMA_CHUNK_BYTES // _BPE
        z = torch.zeros(min(chunk, numel), dtype=torch.bfloat16)
        off = 0
        while off < numel:
            n = min(chunk, numel - off)
            self.dma_to_accelerator_memory(addr + off * _BPE, z[:n].contiguous())
            off += n

    def _write_bf16(self, addr: int, t: torch.Tensor) -> None:
        self.dma_to_accelerator_memory(addr, t.to(torch.bfloat16).contiguous())

    def _read_bf16(self, addr: int, numel: int) -> torch.Tensor:
        buf = bytearray(numel * _BPE)
        self.dma_read(DMA_DEVICE_C2H, addr, buf, numel * _BPE)
        return user_dma_core.tensor_from_le_bytes(buf, torch.bfloat16).float()

    def write_captured_instructions_to_dram(self, start_addr: int = DRAM_INSTRUCTION_ADDR) -> int:
        """Chunked override (large instruction streams segfault the single-shot DMA)."""
        if not self.capture_buffer or self.capture_count == 0:
            return 0
        total = self.capture_count * 32
        data = bytes(b"".join(inst.get_bytes() for inst in self.capture_buffer))
        off = 0
        while off < total:
            n = min(self.DMA_CHUNK_BYTES, total - off)
            self.dma_write(DMA_DEVICE_H2C, start_addr + off, data[off:off + n], n)
            off += n
        return total

    # ------------------------------------------------------------------
    # Weights
    # ------------------------------------------------------------------

    def _fold_bn(self, sd: dict, conv: str, bn: str):
        w = sd[conv + ".weight"]
        g, b = sd[bn + ".weight"], sd[bn + ".bias"]
        m, v = sd[bn + ".running_mean"], sd[bn + ".running_var"]
        s = g / torch.sqrt(v + self.BN_EPS)
        return w * s[:, None, None, None], b - m * s

    def _alloc_stem(self, w7: torch.Tensor, b7: torch.Tensor) -> list[dict]:
        """7x7/s2 stem on a space-to-depth(4) image, one 3x3 window conv per sub-pixel plane.

        Output pixel (2H+a', 2W+b') reads image rows 4(H+dH)+a with ky = 4*dH + a - 2*a' + 3
        (0..6 valid), same for columns -> a 3x3 tap-conv over the 120x160 super-grid whose tap
        (dH,dW) weight is (64 out, 64 s2d-channels ((a*4+b)*3 + c)), zero outside the kernel.
        """
        Cout = w7.shape[0]
        planes = []
        for ap in range(2):
            for bp in range(2):
                w9 = torch.zeros(Cout, 64, 3, 3)
                for dH in (-1, 0, 1):
                    for dW in (-1, 0, 1):
                        for a in range(4):
                            ky = 4 * dH + a - 2 * ap + 3
                            if not 0 <= ky <= 6:
                                continue
                            for b in range(4):
                                kx = 4 * dW + b - 2 * bp + 3
                                if not 0 <= kx <= 6:
                                    continue
                                for c in range(3):
                                    w9[:, (a * 4 + b) * 3 + c, dH + 1, dW + 1] = w7[:, c, ky, kx]
                planes.append(self._alloc_conv3x3(w9, b7))
        return planes

    def _alloc_linear(self, sd: dict, prefix: str, K_pad: int | None = None, N_pad: int | None = None):
        w, b = sd[prefix + ".weight"], sd[prefix + ".bias"]
        if w.dim() == 4:  # 1x1 conv
            w = w[:, :, 0, 0]
        N, K = w.shape
        Kp, Np = K_pad or K, N_pad or N
        wp = torch.zeros(Np, Kp)
        wp[:N, :K] = w
        bp = torch.zeros(Np)
        bp[:N] = b
        return self._alloc_param(wp), self._alloc_param(bp)

    def _alloc_mha(self, sd: dict, prefix: str) -> dict:
        """nn.MultiheadAttention -> full-width Q/K/V weights (N=512 each, split by head after
        the matmul) and the o_proj weight (K=512, heads gathered before the matmul)."""
        D = self.D
        w_in, b_in = sd[prefix + ".in_proj_weight"], sd[prefix + ".in_proj_bias"]
        wo, bo = sd[prefix + ".out_proj.weight"], sd[prefix + ".out_proj.bias"]
        out = {}
        for name, base in (("q", 0), ("k", D), ("v", 2 * D)):
            out[name] = (self._alloc_param(w_in[base:base + D]), self._alloc_param(b_in[base:base + D]))
        out["o"] = (self._alloc_param(wo.contiguous()), self._alloc_param(bo))
        return out

    def _alloc_ln(self, sd: dict, prefix: str):
        return self._alloc_param(sd[prefix + ".weight"]), self._alloc_param(sd[prefix + ".bias"])

    def weight_init(self) -> None:
        sd = torch.load(os.path.join(self.script_dir, self.cfg["paths"]["weights_pt"]), weights_only=False)
        dims = sd.pop("_dims")
        assert tuple(dims["feat_hw"]) == (self.FEAT_H, self.FEAT_W), dims["feat_hw"]
        self.weights_source = dims["checkpoint"]

        # --- constants ---
        self.ZERO_ROW = self._alloc_param(torch.zeros(3 * 512))         # >= 3*Cin (SRAM conv copies), >= D
        ones_blk = torch.zeros(64); ones_blk[0] = 1.0
        self.ONES_BLOCK = self._alloc_param(ones_blk)                    # staging-row bias block (1.0 in column 0)
        self.IDENTITY_64 = self._alloc_param(torch.eye(64))
        self.IDENTITY_128 = self._alloc_param(torch.eye(128))
        self.LATENT_IN = self._alloc_param(torch.zeros(64))              # z = 0, K padded 32 -> 64
        enc_pos = torch.zeros(self.SP, self.D)
        enc_pos[:self.S] = sd["_enc_pos"]
        self.ENC_POS = self._alloc_param(enc_pos)
        dec_pos = torch.zeros(self.CHP, self.D)
        dec_pos[:self.CHUNK] = sd["_dec_pos"]
        self.DEC_POS = self._alloc_param(dec_pos)
        enc_mask = torch.zeros(self.SP, self.SP)
        enc_mask[:, self.S:] = NEG_INF
        self.ENC_MASK = self._alloc_param(enc_mask)
        dec_mask = torch.zeros(self.CHP, self.CHP)
        dec_mask[:, self.CHUNK:] = NEG_INF
        self.DEC_MASK = self._alloc_param(dec_mask)

        # --- backbone (BN folded) ---
        w7, b7 = self._fold_bn(sd, "backbone.conv1", "backbone.bn1")
        self.STEM = self._alloc_stem(w7, b7)
        self.BB = []
        for name, cout, stride, _, _ in self.STAGES:
            blocks = []
            for i in range(2):
                p = f"backbone.{name}.{i}"
                w1, b1 = self._fold_bn(sd, p + ".conv1", p + ".bn1")
                w2, b2 = self._fold_bn(sd, p + ".conv2", p + ".bn2")
                blk = {"conv1": self._alloc_conv3x3(w1, b1), "conv2": self._alloc_conv3x3(w2, b2)}
                if self.conv_router and stride == 2:     # layer2-4: float weights for the router
                    if i:
                        blk["conv1_f"] = (w1, b1)
                    blk["conv2_f"] = (w2, b2)
                if i == 0 and stride == 2:
                    wd, bd = self._fold_bn(sd, p + ".downsample.0", p + ".downsample.1")
                    blk["down"] = self._alloc_param(wd[:, :, 0, 0])
                    blk["bd"] = self._alloc_param(bd)
                blocks.append(blk)
            self.BB.append(blocks)

        # --- token projections ---
        self.LATENT_PROJ = self._alloc_linear(sd, "encoder_latent_input_proj", K_pad=64)
        self.STATE_PROJ = self._alloc_linear(sd, "encoder_robot_state_input_proj", K_pad=64)
        self.IMG_PROJ = self._alloc_linear(sd, "encoder_img_feat_input_proj")

        # --- transformer ---
        self.ENC = []
        for i in range(self.N_ENC):
            p = f"encoder.layers.{i}"
            self.ENC.append({
                "attn": self._alloc_mha(sd, p + ".self_attn"),
                "ffn1": self._alloc_linear(sd, p + ".linear1"),
                "ffn2": self._alloc_linear(sd, p + ".linear2"),
                "ln1": self._alloc_ln(sd, p + ".norm1"),
                "ln2": self._alloc_ln(sd, p + ".norm2"),
            })
        self.DEC = []
        for i in range(self.N_DEC):
            p = f"decoder.layers.{i}"
            self.DEC.append({
                "self": self._alloc_mha(sd, p + ".self_attn"),
                "cross": self._alloc_mha(sd, p + ".multihead_attn"),
                "ffn1": self._alloc_linear(sd, p + ".linear1"),
                "ffn2": self._alloc_linear(sd, p + ".linear2"),
                "ln1": self._alloc_ln(sd, p + ".norm1"),
                "ln2": self._alloc_ln(sd, p + ".norm2"),
                "ln3": self._alloc_ln(sd, p + ".norm3"),
            })
        self.DEC_NORM = self._alloc_ln(sd, "decoder.norm")
        self.ACTION_HEAD = self._alloc_linear(sd, "action_head", N_pad=64)
        self._wino_cache = {}

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------

    def tensor_init(self) -> None:
        SP, CHP, D, FF, HD = self.SP, self.CHP, self.D, self.FF, self.HD
        # Backbone grids (zeroed: the program only ever re-zeroes borders it dirties)
        self.IMG = Grid(120, 160, 64)
        self.IMG_DRAM = [self._alloc_tensor(self.IMG.numel, zero=True) for _ in range(self.N_CAMS)]
        # per camera so both backbones can run concurrently
        self.STEM_PLANES = [[self._alloc_tensor(self.IMG.numel, zero=True) for _ in range(4)] for _ in range(self.N_CAMS)]
        self.POOL_G = Grid(120, 160, 64)
        self.POOL_DRAM = [self._alloc_tensor(self.POOL_G.numel, zero=True) for _ in range(self.N_CAMS)]
        self.POOL_TMP = [self._alloc_tensor(self.POOL_G.numel, zero=True) for _ in range(self.N_CAMS)]
        self.STAGE_G = [Grid(H, W, cout) for name, cout, stride, H, W in self.STAGES]
        self.STAGE_BUF = [[{k: self._alloc_tensor(g.numel, zero=True) for k in ("A", "B", "T", "R")}
                           for g in self.STAGE_G] for _ in range(self.N_CAMS)]
        # stride-2 tap gather scratch: padded output grid x C_in, worst case over stages
        gather_elems = max(Grid(H, W, 1).rows * self.STAGE_G[i - 1].C
                           for i, (_, _, st, H, W) in enumerate(self.STAGES) if st == 2)
        self.GATHER_DRAM_ALL = [self._alloc_tensor(gather_elems, zero=True) for _ in range(self.N_CAMS)]
        self.GATHER_DRAM = self.GATHER_DRAM_ALL[0]
        self.FEAT_DENSE = [self._alloc_tensor(self.FEAT_H * self.FEAT_W * D) for _ in range(self.N_CAMS)]

        # Tokens / encoder
        self.X = self._alloc_tensor(SP * D, zero=True)       # residual stream (pad rows stay 0)
        self.QK = self._alloc_tensor(SP * D)                  # x + pos
        self.X1 = self._alloc_tensor(SP * D)
        self.O = self._alloc_tensor(SP * D)
        self.H1 = self._alloc_tensor(SP * FF)
        self.QH = [self._alloc_tensor(SP * HD) for _ in range(self.NH)]
        self.KH = [self._alloc_tensor(SP * HD) for _ in range(self.NH)]
        self.VH = [self._alloc_tensor(SP * HD) for _ in range(self.NH)]
        self.AH = [self._alloc_tensor(SP * HD) for _ in range(self.NH)]
        self.ATT_SCRATCH = [self._alloc_tensor(HD * SP + SP * SP + SP * HD) for _ in range(self.NE)]  # per engine
        self.PF = self._alloc_tensor(SP * D)     # fused projection staging [rows, 512] (row-disjoint per engine)
        # K-split partial spill: one row per pixel of the largest K-split chunk (layer4: <=15x20 px x 128)
        self.KSPLIT_SPILL = [self._alloc_tensor(self.FEAT_H * self.FEAT_W * 128) for _ in range(self.NE)]   # per engine
        self.STATE_IN = self._alloc_tensor(64, zero=True)

        # Decoder
        self.DIN = self._alloc_tensor(CHP * D, zero=True)     # zero queries (constant)
        self.DQK = self._alloc_tensor(CHP * D)
        self.D1 = self._alloc_tensor(CHP * D)
        self.D2 = self._alloc_tensor(CHP * D)
        self.DO = self._alloc_tensor(CHP * D)
        self.DH1 = self._alloc_tensor(CHP * FF)
        self.DQH = [self._alloc_tensor(CHP * HD) for _ in range(self.NH)]
        self.DKH = [self._alloc_tensor(CHP * HD) for _ in range(self.NH)]
        self.DVH = [self._alloc_tensor(CHP * HD) for _ in range(self.NH)]
        self.DAH = [self._alloc_tensor(CHP * HD) for _ in range(self.NH)]
        self.D3 = self._alloc_tensor(CHP * D)                 # last decoder layer out (pre final norm)
        self.DEC_OUT = self._alloc_tensor(CHP * D)
        self.ACT_OUT = self._alloc_tensor(CHP * 64)
        if self.conv_router:
            self.WINO_ARENA = [self._alloc_tensor(self.WINO_ARENA_BYTES // _BPE) for _ in range(self.NE)]

    # ------------------------------------------------------------------
    # Bin cache
    # ------------------------------------------------------------------

    # Layout: act_bin/params.bin + params.json (weights, engine-count independent) and
    # act_bin/programs_e<NE>/{primary.bin, worker<i>.bin, meta.json} per engine count. Tensor
    # addresses are a deterministic function of NE (same allocation order), so a cached program
    # is valid whenever weights (mtime) and NE match.

    def _weights_stamp(self) -> str:
        """Cache key: weights file (size+mtime) and a hash of this source file, so a program
        compiled by older emitter code is never loaded against new buffer layouts."""
        import hashlib
        wp = os.path.join(self.script_dir, self.cfg["paths"]["weights_pt"])
        st = os.stat(wp)
        with open(os.path.abspath(__file__), "rb") as f:
            code = hashlib.sha1(f.read()).hexdigest()[:10]
        rows = f":r{ue_sram.bank_rows()}" if ue_sram.is_reduced() else ""   # plan + programs depend on depth
        return f"{st.st_size}:{int(st.st_mtime)}:{code}{rows}"

    def _prog_dir(self) -> str:
        return os.path.join(self.bin_dir, f"programs_e{self.NE}" + ("_wino" if self.conv_router else ""))

    def _dma_dump(self, addr: int, size: int, path: str) -> None:
        with open(path, "wb") as f:
            off = 0
            while off < size:
                n = min(self.DMA_CHUNK_BYTES, size - off)
                buf = bytearray(n)
                self.dma_read(DMA_DEVICE_C2H, addr + off, buf, n)
                f.write(buf)
                off += n

    def _dma_load(self, addr: int, path: str) -> int:
        with open(path, "rb") as f:
            off = 0
            while True:
                data = f.read(self.DMA_CHUNK_BYTES)
                if not data:
                    break
                self.dma_write(DMA_DEVICE_H2C, addr + off, data, len(data))
                off += len(data)
        return off

    def dump_params(self):
        os.makedirs(self.bin_dir, exist_ok=True)
        total = getattr(self, "_params_weights_end", None) or self.get_params_dram_usage()
        self._dma_dump(self._params_dram_base, total, os.path.join(self.bin_dir, "params.bin"))
        with open(os.path.join(self.bin_dir, "params.json"), "w") as f:
            json.dump({"size": total, "source": self.weights_source, "stamp": self._weights_stamp(),
                       }, f)
        _original_print(f"  Params dumped: {total / 1024**2:.1f} MB -> act_bin/params.bin")

    def load_params(self):
        """Load params.bin if present and matching the weights file; returns its meta or None."""
        bp, mp = (os.path.join(self.bin_dir, n) for n in ("params.bin", "params.json"))
        if not (os.path.exists(bp) and os.path.exists(mp)):
            return None
        with open(mp) as f:
            meta = json.load(f)
        if meta.get("stamp") != self._weights_stamp():
            _original_print("  cached bins are stale (weights or emitter source changed) -> recompiling")
            return None
        n = self._dma_load(self._params_dram_base, bp)
        self.allocate_params_dram(n)
        self.weights_source = meta.get("source", "?")
        _original_print(f"  Params loaded: {n / 1024**2:.1f} MB from act_bin/params.bin ({self.weights_source})")
        return meta

    def dump_programs(self, program_addr: int):
        d = self._prog_dir()
        os.makedirs(d, exist_ok=True)
        size = self.get_program_dram_usage()
        self._dma_dump(program_addr, size, os.path.join(d, "primary.bin"))
        # compile-time constants the kernels allocated: primary tail past the weights, worker arenas
        tail0, tail1 = self._params_weights_end, self.get_params_dram_usage()
        if tail1 > tail0:
            self._dma_dump(self._params_dram_base + tail0, tail1 - tail0, os.path.join(d, "primary_consts.bin"))
        workers = []
        if self.sched is not None:
            for i, w in enumerate(self.sched.workers):
                wsize = w.get_program_dram_usage()
                self._dma_dump(self.worker_progs[i], wsize, os.path.join(d, f"worker{i}.bin"))
                pused = w.get_params_dram_usage()
                if pused:
                    self._dma_dump(w._params_dram_base, pused, os.path.join(d, f"worker{i}_consts.bin"))
                workers.append({"addr": self.worker_progs[i], "size": wsize, "params_used": pused})
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"engines": self.NE, "primary_addr": program_addr, "primary_size": size,
                       "num_instructions": self.last_num_instructions, "workers": workers,
                       "flops": getattr(self, "_flops", None),      # model FLOPs of this program (TEST_RESULT)
                       "consts_offset": tail0, "consts_size": tail1 - tail0,
                       "stamp": self._weights_stamp(),
                       "controller_replicas": self._controller_replicas.manifest()}, f)
        tot = size + sum(w["size"] for w in workers)
        _original_print(f"  Programs dumped: {tot / 1024**2:.1f} MB -> act_bin/programs_e{self.NE}/")

    def load_programs(self) -> int | None:
        d = self._prog_dir()
        mp = os.path.join(d, "meta.json")
        if not os.path.exists(mp):
            return None
        with open(mp) as f:
            meta = json.load(f)
        if meta.get("stamp") != self._weights_stamp() or meta.get("engines") != self.NE:
            return None
        try:
            self._controller_replicas.restore(meta.get("controller_replicas"))
        except ValueError:
            return None   # primary/worker ISA must be rebuilt for the live map
        if meta.get("consts_size", 0):
            n = self._dma_load(self._params_dram_base + meta["consts_offset"], os.path.join(d, "primary_consts.bin"))
            self.allocate_params_dram(n)
        addr = self.get_program_dram_addr()
        assert addr == meta["primary_addr"], (addr, meta["primary_addr"])
        n = self._dma_load(addr, os.path.join(d, "primary.bin"))
        self.allocate_program_dram(n)
        self.last_num_instructions = meta.get("num_instructions", 0)
        self._flops = meta.get("flops")     # None for a cache dumped before the count was persisted
        self.worker_progs = []
        if self.sched is not None:
            for i, w in enumerate(self.sched.workers):
                wa = w.get_program_dram_addr()
                assert wa == meta["workers"][i]["addr"]
                wn = self._dma_load(wa, os.path.join(d, f"worker{i}.bin"))
                w.allocate_program_dram(wn)
                if meta["workers"][i].get("params_used", 0):
                    pn = self._dma_load(w._params_dram_base, os.path.join(d, f"worker{i}_consts.bin"))
                    w.allocate_params_dram(pn)
                self.worker_progs.append(wa)
        tot = n + sum(w["size"] for w in meta["workers"])
        _original_print(f"  Programs loaded: {tot / 1024**2:.1f} MB from act_bin/programs_e{self.NE}/")
        return addr

    # ------------------------------------------------------------------
    # Multi-engine plumbing
    #
    # Every emit helper takes the emitting engine `ue` explicitly (the primary is `self`,
    # workers are plain UnifiedEngines sharing the same DRAM). Work is split by GRID ROWS
    # (backbone) or TOKEN ROWS (transformer) across NE engines; attention is split by head.
    # `self.region(body)` replays body(ue, engine_idx) once per engine inside one barrier
    # -free region; `join=False` chains regions in the same lane without a rendezvous.
    # ------------------------------------------------------------------

    def _split(self, n: int, i: int) -> tuple[int, int]:
        """Contiguous slice i of SNE (the current shard group's engine count) over n items."""
        base, rem = divmod(n, self.SNE)
        start = i * base + min(i, rem)
        return start, start + base + (1 if i < rem else 0)

    def region(self, body, join: bool = True) -> None:
        if self.sched is None:
            body(self, 0)
            return
        self.sched.sharded_region(64 * self.NE, lambda ctx: body(ctx.unsafe_ue, ctx.engine_idx), join=join)

    # ------------------------------------------------------------------
    # Kernel wrappers
    # ------------------------------------------------------------------

    def _prime_M(self, ue, M: int) -> int:
        """Runtime-M PBI: re-arm the scratch allocators above the held M-reg and set M."""
        r = getattr(ue, "_pbi_M_reg", None)
        if r is None:
            r = ue._pbi_M_reg = ue.alloc_isa_reg()
        ue._isa_reg_counter = r + 1
        ue.reset_inst_ptr_counter()
        ue.generate_instruction_add_set(dst_reg_idx=r, immediate_value=M)
        return r

    def _controller_weight_address(self, ue, address, size):
        if self._params_dram_base <= address < address + size <= self._controller_weight_end:
            engine_index = (ue._base_addr - self._base_addr) // 0x10000
            return self._controller_replicas.address(engine_index, address, size)
        return address

    def mm(self, ue, M, K, N, A, B, OUT, C=None, mode="broadcast_N", relu=False):
        """OUT = A[M,K] @ B[N,K]^T (+ C) (ReLU). C: bias[N] or full [M,N]."""
        if M <= 0:
            return
        self._flops += 2 * M * K * N
        # Only immutable weight-phase params are replicated. Attention matrices
        # and any compile-time/runtime constants retain their original addresses.
        B = self._controller_weight_address(ue, B, K * N * _BPE)
        r = self._prime_M(ue, M) if M > 1 else None   # M=1 token projections stay on the legacy path
        ue.matmat_mul_core(M=M, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=B, OUTPUT_DRAM_ADDR=OUT,
                           C_DRAM_ADDR=C, bias_mode=mode, clamp_enable=relu, gpr_M_reg=r)

    def add(self, ue, M, N, A, B, OUT):
        if M > 0:
            ue.eltwise_core_dram(M, N, A, B, OUT, UE_MODE.ELTWISE_ADD)

    def sub(self, ue, M, N, A, B, OUT):
        if M > 0:
            ue.eltwise_core_dram(M, N, A, B, OUT, UE_MODE.ELTWISE_SUB)

    def relu(self, ue, numel, A, OUT):
        """Standalone ReLU: identity-matmul clamp on a flat 64-wide view (activation_core gotcha)."""
        assert numel % 64 == 0
        if numel == 0:
            return
        r = self._prime_M(ue, numel // 64)
        ue.activation_core(M=numel // 64, N=64, A_DRAM_ADDR=A, OUTPUT_DRAM_ADDR=OUT,
                           IDENTITY_DRAM_ADDR=self.IDENTITY_64, activation="clamp", gpr_M_reg=r)

    def ln(self, ue, M, A, OUT, gb):
        if M > 0:
            r = self._prime_M(ue, M)
            ue.layer_norm_core_dram(M=M, N=self.D, A_DRAM_ADDR=A, OUTPUT_DRAM_ADDR=OUT,
                                    GAMMA_DRAM_ADDR=gb[0], BETA_DRAM_ADDR=gb[1], ZEROS_DRAM_ADDR=self.ZERO_ROW,
                                    gpr_M_reg=r, epsilon=self.LN_EPS)

    def memcpy(self, ue, SRC, DST, numel):
        off = 0
        while off < numel:
            n = min(ue_sram.near_full_elements(), numel - off)
            ue.accelerator_memory_to_sram(SRC + off * _BPE, 0x00000, n)
            ue.sram_to_accelerator_memory(0x00000, DST + off * _BPE, n)
            off += n

    def attention(self, ue, ei, q_rows, kv_rows, Q, K, V, MASK, OUT):
        self._flops += 2 * 2 * q_rows * kv_rows * self.HD          # QK^T and PV
        ue.unified_attention_core(batch=q_rows, aligned_seq_len=kv_rows, head_dim=self.HD,
                                  Q_DRAM_ADDR=Q, K_DRAM_ADDR=K, V_DRAM_ADDR=V,
                                  BIAS_DRAM_ADDR=MASK, OUTPUT_DRAM_ADDR=OUT,
                                  SCRATCH_DRAM_ADDR=self.ATT_SCRATCH[ei],
                                  IDENTITY_DRAM_ADDR=self.IDENTITY_64,
                                  softmax_epsilon=self.SOFTMAX_EPS)

    # ------------------------------------------------------------------
    # Conv building blocks (padded-grid layout, sharded by grid rows)
    # ------------------------------------------------------------------

    def zero_borders(self, ue, buf: int, g: Grid, h0: int, h1: int) -> None:
        """Re-zero grid columns 0 and W+1 for output rows h0..h1-1 plus grid row h1+1: the dense
        downsample matmul writes the border cells of its row span (and the (h1+1, 0) cell), which
        must read back as zero padding. Shards may overlap on row h1+1; both write zeros."""
        ue.accelerator_memory_to_sram(self.ZERO_ROW, 0x00000, g.C)
        for r in range(h0 + 1, min(h1 + 2, g.Hp)):
            for c in (0, g.Wp - 1):
                ue.sram_to_accelerator_memory(0x00000, buf + (r * g.Wp + c) * g.C * _BPE, g.C)

    # ------------------------------------------------------------------
    # SRAM-window conv (all 3x3 convs of the net)
    # ------------------------------------------------------------------
    SRAM_STRIP_MAX = 200 * 1024      # weight-strip elements (N_s x K_g) allowed in a full URAM B

    @classmethod
    def _strip_max(cls) -> int:
        """Weight-strip elements allowed in URAM B at the live bank depth (SRAM_STRIP_MAX on full)."""
        return ue_sram.scaled(cls.SRAM_STRIP_MAX)
    COL_SHARD_MIN_WEIGHT_BYTES = 1 << 20   # convs with more weight than this shard by output channel

    def _conv_plan(self, conv: dict, Cin: int, Cout: int):
        """Choose K-groups (tap subsets) and the N-strip width so one weight strip fits URAM B.
        Returns (groups, N_s) with groups = [(taps, k_cols_in_group)]; the bias ones-column rides
        in the LAST group (its K is +64)."""
        strip_max = self._strip_max()
        taps_all = [t for g in conv["groups"] for t in g[0]]
        K1 = len(taps_all) * Cin + 64
        for N_s in (Cout, 512, 256, 128, 64):
            if N_s <= Cout and Cout % N_s == 0 and N_s * K1 <= strip_max:
                return [(taps_all, K1)], N_s
        # K-split by dy row (3 taps each); pick the widest strip that fits the largest group
        rows = [[t for t in taps_all if t // 3 == dy] for dy in range(3)]
        rows = [r for r in rows if r]
        groups = [(r, len(r) * Cin + (64 if i == len(rows) - 1 else 0)) for i, r in enumerate(rows)]
        Kmax = max(k for _, k in groups)
        for N_s in (256, 128, 64):
            if N_s <= Cout and Cout % N_s == 0 and N_s * Kmax <= strip_max:
                return groups, N_s
        # reduced SRAM depth: K-split per tap (one tap per group; never reached on a full bank)
        groups = [([t], Cin + (64 if i == len(taps_all) - 1 else 0)) for i, t in enumerate(taps_all)]
        Kmax = Cin + 64
        for N_s in (256, 128, 64):
            if N_s <= Cout and Cout % N_s == 0 and N_s * Kmax <= strip_max:
                return groups, N_s
        raise AssertionError(f"no SRAM conv plan for Cin={Cin} Cout={Cout}")

    def _alloc_conv3x3(self, w: torch.Tensor, b: torch.Tensor) -> dict:
        """w: (Cout, Cin, 3, 3) -> weights packed per SRAM-conv plan.

        Weight matrix of group g is [Cout, K_g] = its taps' (Cout, Cin) slices concatenated along
        K in tap order; the LAST group carries an extra 64-wide block whose column 0 is the bias
        (the staging row has a matching 1.0 there). Taps whose weights are identically zero
        (stem sub-pixel planes) are dropped. Returns {"groups": [(taps, addr, K_g)], "N_s": N_s}.
        """
        Cout, Cin = w.shape[:2]
        active = [t for t in range(9) if bool(w[:, :, t // 3, t % 3].abs().sum() > 0)]
        plan, N_s = self._conv_plan({"groups": [(active, None, None)]}, Cin, Cout)
        groups = []
        for gi, (taps, Kg) in enumerate(plan):
            blocks = [w[:, :, t // 3, t % 3] for t in taps]
            if gi == len(plan) - 1:
                bias_blk = torch.zeros(Cout, 64)
                bias_blk[:, 0] = b
                blocks.append(bias_blk)
            B = torch.cat(blocks, dim=1).contiguous()
            assert B.shape[1] == Kg
            groups.append((taps, self._alloc_param(B), Kg))
        return {"groups": groups, "N_s": N_s, "Cin": Cin, "Cout": Cout}

    def _conv_shard(self, ei: int, conv: dict, go: Grid):
        """(output rows h0..h1, N-strip indices) this engine owns. Big-weight convs split output
        channels across engines (each streams only its strips' weights) and rows across the rest;
        small-weight convs split rows only."""
        Cout, N_s = go.C, conv["N_s"]
        n_strips = Cout // N_s
        w_elems = sum(Cout * Kg for _, _, Kg in conv["groups"])
        n_col = 1
        if w_elems * _BPE > self.COL_SHARD_MIN_WEIGHT_BYTES:
            n_col = max(d for d in (1, 2, 4, 8) if d <= self.SNE and self.SNE % d == 0 and n_strips % d == 0)
        n_row = self.SNE // n_col
        cs, rs = ei % n_col, ei // n_col
        base, rem = divmod(go.H, n_row)
        h0 = rs * base + min(rs, rem)
        h1 = h0 + base + (1 if rs < rem else 0)
        return h0, h1, range(cs * n_strips // n_col, (cs + 1) * n_strips // n_col)

    @staticmethod
    def _tap_runs(taps: list[int], Cin: int):
        """Consecutive dx taps of one dy row are ONE contiguous input run -> one SRAM copy each.
        Returns [(dy, dx_first, run_len, k_col)]."""
        out, j = [], 0
        while j < len(taps):
            t, run = taps[j], 1
            while j + run < len(taps) and taps[j + run] == t + run and (t + run) // 3 == t // 3:
                run += 1
            out.append((t // 3 - 1, t % 3 - 1, run, j * Cin))
            j += run
        return out

    def conv3x3_rows(self, ue, ei, in_buf, out_buf, g: Grid, go: Grid, conv: dict, relu: bool,
                     stride: int = 1, residual: int | None = None) -> None:
        """3x3 conv (pad 1, stride 1|2) for this engine's shard, entirely on-chip.

        Per chunk of output rows: the input grid rows those outputs read are DMA'd into URAM A
        once; for each output PIXEL the 3x3 window is assembled in a staging row by SRAM copies
        (eltwise add against a zero row in URAM B -- the only on-chip copy primitive), then one
        matvec per (N-strip, K-group) against the resident weight strip. Bias rides in the
        weights' ones-column block. The bias BRAM carries the residual (group 0) and the K-group
        partials (spilled per pixel to a per-engine DRAM row and reloaded), so the last group's
        matvec sees conv + b + residual and applies the ReLU in its clamp epilogue. Only real
        pixels are computed and written back (strided DMA per row per strip): borders stay zero.
        """
        from user_dma_core import LALU_MODE
        Cin, Cout, Wp_in, W = g.C, go.C, g.Wp, go.W
        groups, N_s = conv["groups"], conv["N_s"]
        h0, h1, strips = self._conv_shard(ei, conv, go)
        if h1 <= h0:
            return
        Kmax = max(Kg for _, _, Kg in groups)
        Kst = sum(Kg for _, _, Kg in groups)                # staging row holds every group's block
        g_runs = [self._tap_runs(taps, Cin) for taps, _, _ in groups]
        g_kofs = [sum(Kg for _, _, Kg in groups[:i]) for i in range(len(groups))]
        spill = self.KSPLIT_SPILL[self.EOFF + ei]
        lalu_a, lalu_b = ue.float_to_bf16(0.0), ue.float_to_bf16(float("inf"))

        # URAM B: weight strip + zero row.  URAM A: input rows, staging row, output chunk.
        B_W, B_Z = 0x80000, 0x80000 + N_s * Kmax * _BPE
        near_full = ue_sram.near_full_elements()
        assert N_s * Kmax + 3 * Cin <= near_full

        def a_need(rows):
            nin = (rows + 2 if stride == 1 else 2 * rows + 2) * Wp_in * Cin
            return nin + Kst + rows * W * N_s
        rows_per = h1 - h0
        while rows_per > 1 and a_need(rows_per) > near_full:
            rows_per -= 1
        assert a_need(rows_per) <= near_full, (rows_per, a_need(rows_per))
        ue.accelerator_memory_to_sram(self.ZERO_ROW, B_Z, 3 * Cin)

        for c0 in range(h0, h1, rows_per):
            rows = min(h1, c0 + rows_per) - c0
            m = rows * W
            in_row0 = c0 if stride == 1 else 2 * c0
            nin_rows = rows + 2 if stride == 1 else 2 * rows + 2
            A_IN = 0x00000
            A_ST = nin_rows * Wp_in * Cin * _BPE
            A_OUT = A_ST + ((Kst * _BPE + 127) // 128) * 128
            ue.accelerator_memory_to_sram(in_buf + in_row0 * Wp_in * Cin * _BPE, A_IN, nin_rows * Wp_in * Cin)
            ue.accelerator_memory_to_sram(self.ONES_BLOCK, A_ST + (Kst - 64) * _BPE, 64)
            for si in strips:
                for gi, (taps, B_addr, Kg) in enumerate(groups):
                    last_g = gi == len(groups) - 1
                    source = B_addr + si * N_s * Kg * _BPE
                    source = self._controller_weight_address(ue, source, N_s * Kg * _BPE)
                    ue.accelerator_memory_to_sram(source, B_W, N_s * Kg)
                    for i in range(m):
                        h, w = c0 + i // W, i % W
                        for dy, dx, run, kcol in g_runs[gi]:
                            if stride == 1:
                                pix = (h - c0 + 1 + dy) * Wp_in + (w + 1 + dx)
                            else:
                                pix = (2 * (h - c0) + 1 + dy) * Wp_in + (2 * w + 1 + dx)
                            ue.eltwise_add_core(A_IN + pix * Cin * _BPE, B_Z, A_ST + (g_kofs[gi] + kcol) * _BPE, run * Cin)
                        use_bias = True
                        if gi == 0 and residual is not None:
                            ue.accelerator_memory_to_bias_sram(residual + (go.idx(h, w) * Cout + si * N_s) * _BPE, N_s)
                        elif gi > 0:
                            ue.accelerator_memory_to_bias_sram(spill + i * N_s * _BPE, N_s)
                        else:
                            use_bias = False
                        self._flops += 2 * Kg * N_s
                        ue.start_queue_for_bf16_matvec_operation(
                            max_clear_en=0, fmax_context_addr=0,
                            vector_sram_start_addr=A_ST + g_kofs[gi] * _BPE, matrix_sram_start_addr=B_W,
                            output_sram_wb_addr=A_OUT + i * N_s * _BPE, K=Kg, N=N_s,
                            bias_enable=use_bias,
                            lalu_mode=LALU_MODE.CLAMP if (relu and last_g) else LALU_MODE.BYPASS,
                            lalu_a=lalu_a, lalu_b=lalu_b)
                        if not last_g:
                            ue.sram_to_accelerator_memory(A_OUT + i * N_s * _BPE, spill + i * N_s * _BPE, N_s)
                for r in range(rows):       # write back this strip's rows, real pixels only
                    ue.sram_to_accelerator_memory(A_OUT + r * W * N_s * _BPE,
                                                  out_buf + (go.idx(c0 + r, 0) * Cout + si * N_s) * _BPE, W * N_s,
                                                  stride_bytes_per_chunk=N_s * _BPE, stride_jump_bytes=Cout * _BPE)

    WINO_ARENA_BYTES = 8 << 20      # --conv-router: per-engine dense output band + Winograd scratch

    def conv3x3_wino(self, ue, ei, in_buf, out_buf, g: Grid, wb, residual: int | None = None) -> None:
        """--conv-router: 3x3/s1 conv + ReLU (after the residual) via conv2d_auto(strategy="wino"). The padded
        grid is the router's input map as is; the dense output band lands in this engine's arena, then one
        contiguous read + one strided write per SRAM chunk moves it into out_buf's interior (+ residual)."""
        t0, t1 = self._split((g.H + 1) // 2, ei)            # Winograd bands start on even rows
        h0, h1 = 2 * t0, min(2 * t1, g.H)
        if h1 <= h0:
            return
        C, W, row = g.C, g.W, g.W * g.C
        arena = self.WINO_ARENA[self.EOFF + ei]
        dense = ((h1 - h0) * row * _BPE + 127) // 128 * 128
        self._flops += ue.conv2d_auto(
            strategy="wino", weight=wb[0], bias=wb[1], ACT_DRAM_ADDR=in_buf, OUTPUT_DRAM_ADDR=arena - h0 * row * _BPE,
            c_in=C, in_h=g.H, in_w=W, kernel_h=3, kernel_w=3, stride_s=1, pad=1, oc_count=C,
            relu_enable=residual is None, band=(h0, h1, 0, W), params_ue=self, cache=self._wino_cache,
            scratch_addr=arena + dense, scratch_bytes=self.WINO_ARENA_BYTES - dense) * (h1 - h0) // g.H
        strided = dict(stride_bytes_per_chunk=row * _BPE, stride_jump_bytes=g.Wp * C * _BPE)
        step = ue_sram.near_full_elements() // row
        for r0 in range(h0, h1, step):
            n = min(step, h1 - r0) * row
            src, dst = arena + (r0 - h0) * row * _BPE, out_buf + g.idx(r0, 0) * C * _BPE
            if residual is None:
                ue.accelerator_memory_to_sram(src, 0x00000, n)
                ue.sram_to_accelerator_memory(0x00000, dst, n, **strided)
            else:
                ue.accelerator_memory_to_sram(residual + g.idx(r0, 0) * C * _BPE, 0x00000, n, **strided)
                ue.accelerator_memory_to_sram(src, 0x80000, n)
                ue.eltwise_add_core(0x00000, 0x80000, 0x80000, n)
                ue.sram_to_accelerator_memory(0x80000, dst, n, **strided)
        if residual is not None:                            # band span incl. its inner (zero) border cells
            a = out_buf + g.idx(h0, 0) * C * _BPE
            self.relu(ue, ((h1 - h0 - 1) * g.Wp + W) * C, a, a)

    def conv1x1_s2_rows(self, ue, ei, in_buf, out_buf, g: Grid, go: Grid, w, bias) -> None:
        """Downsample 1x1/s2 for this engine's output rows: strided gather -> dense scratch -> matmul."""
        h0, h1 = self._split(go.H, ei)
        if h1 <= h0:
            return
        for h in range(h0, h1):
            src = in_buf + g.idx(2 * h, 0) * g.C * _BPE
            ue.accelerator_memory_to_sram(src, 0x00000, go.W * g.C,
                                          stride_bytes_per_chunk=g.C * _BPE, stride_jump_bytes=2 * g.C * _BPE)
            ue.sram_to_accelerator_memory(0x00000, self.GATHER_DRAM + go.idx(h, 0) * g.C * _BPE, go.W * g.C)
        r0, M = h0 * go.Wp, (h1 - h0) * go.Wp
        self.mm(ue, M, g.C, go.C, self.GATHER_DRAM + (go.idx(0, 0) + r0) * g.C * _BPE, w,
                out_buf + (go.idx(0, 0) + r0) * go.C * _BPE, C=bias)
        self.zero_borders(ue, out_buf, go, h0, h1)

    def maxpool_rows(self, ue, ei, planes: list[int], out_buf: int, tmp_buf: int, g: Grid) -> None:
        """3x3/s2/pad1 max over the 240x320 stem output stored as 4 sub-pixel planes (plane
        a'*2+b' holds pixel (2H+a', 2W+b')), for this engine's output rows. Output (h, w) reads
        pixel rows 2h+dy: dy=-1 -> plane row 1 at super-row h-1; dy=0/1 -> plane 0/1 at h.
        Border planes are zero and inputs are post-ReLU so a zero pad equals -inf pad.

        SRAM-resident: the running max lives in URAM B for a chunk of rows; each tap is DMA'd
        into URAM A and folded with max(a, out) = out + relu(a - out), where the ReLU is the
        identity-matvec clamp (LALU CLAMP only exists on the matvec path). DRAM traffic is
        one read per tap + one write, instead of 24 full passes."""
        h0, h1 = self._split(g.H, ei)
        if h1 <= h0:
            return
        C = g.C
        assert C == 64
        r0, M = h0 * g.Wp, (h1 - h0) * g.Wp
        base = g.idx(0, 0) + r0
        taps = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                pa, oh = (1, -1) if dy == -1 else (dy, 0)
                pb, ow = (1, -1) if dx == -1 else (dx, 0)
                taps.append(planes[pa * 2 + pb] + (base + oh * g.Wp + ow) * C * _BPE)
        ROWB = C * _BPE
        CH = ue_sram.scaled(1024)                   # rows per chunk (1024 on a full bank)
        A_TAP, A_TMP, A_RELU = 0x00000, CH * ROWB, 2 * CH * ROWB
        B_OUT, B_EYE = 0x80000, 0x80000 + CH * ROWB
        ue.accelerator_memory_to_sram(self.IDENTITY_64, B_EYE, 64 * 64)
        lalu_a, lalu_b = ue.float_to_bf16(0.0), ue.float_to_bf16(float("inf"))
        from user_dma_core import LALU_MODE
        for c0 in range(0, M, CH):
            m = min(CH, M - c0)
            ue.accelerator_memory_to_sram(taps[0] + c0 * ROWB, B_OUT, m * C)
            for a in taps[1:]:
                ue.accelerator_memory_to_sram(a + c0 * ROWB, A_TAP, m * C)
                ue.eltwise_sub_core(A_TAP, B_OUT, A_TMP, m * C)              # tmp = a - out
                for i in range(m):                                           # relu(tmp) row by row
                    ue.start_queue_for_bf16_matvec_operation(
                        max_clear_en=0, fmax_context_addr=0,
                        vector_sram_start_addr=A_TMP + i * ROWB, matrix_sram_start_addr=B_EYE,
                        output_sram_wb_addr=A_RELU + i * ROWB, K=64, N=64,
                        lalu_mode=LALU_MODE.CLAMP, lalu_a=lalu_a, lalu_b=lalu_b)
                ue.eltwise_add_core(A_RELU, B_OUT, B_OUT, m * C)              # out += relu(a - out)
            ue.sram_to_accelerator_memory(B_OUT, out_buf + (base + c0) * ROWB, m * C)
        self.zero_borders(ue, out_buf, g, h0, h1)

    def _block_stages(self, x_in, bufs, g_in: Grid, g_out: Grid, w, stride):
        """ResNet BasicBlock as two stages (callables of (ue, ei)): conv1 (+downsample) | conv2+res."""
        if "conv1_f" in w:
            s1 = lambda ue, ei: self.conv3x3_wino(ue, ei, x_in, bufs["T"], g_out, w["conv1_f"])
        elif stride == 1:
            s1 = lambda ue, ei: self.conv3x3_rows(ue, ei, x_in, bufs["T"], g_in, g_out, w["conv1"], True)
        else:
            def s1(ue, ei):
                self.conv3x3_rows(ue, ei, x_in, bufs["T"], g_in, g_out, w["conv1"], True, stride=2)
                self.conv1x1_s2_rows(ue, ei, x_in, bufs["R"], g_in, g_out, w["down"], w["bd"])
        res = x_in if stride == 1 else bufs["R"]
        s2 = lambda ue, ei: self.conv3x3_rows(ue, ei, bufs["T"], bufs["out"], g_out, g_out, w["conv2"], True, residual=res)
        if "conv2_f" in w:
            s2 = lambda ue, ei: self.conv3x3_wino(ue, ei, bufs["T"], bufs["out"], g_out, w["conv2_f"], residual=res)
        return [s1, s2], bufs["out"]

    def backbone_stages(self, cam: int) -> list:
        """ResNet-18 + token projection for one camera as an ordered list of stage callables.
        Stage k only reads buffers written by stages < k, so consecutive stages need a barrier
        and nothing inside a stage does. Per-camera buffers keep the two cameras independent."""
        g = self.IMG
        st = [lambda ue, ei: [self.conv3x3_rows(ue, ei, self.IMG_DRAM[cam], self.STEM_PLANES[cam][sub], g, g, self.STEM[sub], True)
                              for sub in range(4)],
              lambda ue, ei: self.maxpool_rows(ue, ei, self.STEM_PLANES[cam], self.POOL_DRAM[cam], self.POOL_TMP[cam], self.POOL_G)]
        x, g_in = self.POOL_DRAM[cam], self.POOL_G
        for si, (name, cout, stride, H, W) in enumerate(self.STAGES):
            g_out, sb, wb = self.STAGE_G[si], self.STAGE_BUF[cam][si], self.BB[si]
            s_, x = self._block_stages(x, {"T": sb["T"], "R": sb["R"], "out": sb["A"]}, g_in, g_out, wb[0], stride)
            st += s_
            s_, x = self._block_stages(x, {"T": sb["T"], "R": sb["R"], "out": sb["B"]}, g_out, g_out, wb[1], 1)
            st += s_
            g_in = g_out
        D, g4, feat = self.D, self.STAGE_G[-1], x

        def tokens(ue, ei):
            # padded grid -> dense (h w) token rows -> 1x1 projection straight into X
            h0, h1 = self._split(self.FEAT_H, ei)
            for h in range(h0, h1):
                self.memcpy(ue, feat + g4.idx(h, 0) * D * _BPE, self.FEAT_DENSE[cam] + h * self.FEAT_W * D * _BPE,
                            self.FEAT_W * D)
            n = (h1 - h0) * self.FEAT_W
            self.mm(ue, n, D, D, self.FEAT_DENSE[cam] + h0 * self.FEAT_W * D * _BPE, self.IMG_PROJ[0],
                    self.X + (2 + cam * self.FEAT_H * self.FEAT_W + h0 * self.FEAT_W) * D * _BPE, C=self.IMG_PROJ[1])
        st.append(tokens)
        return st

    def backbones(self, stop_after_stem: bool = False) -> None:
        """Both cameras' backbones concurrently, each on its own engine group (NE/2 engines):
        halves the barrier count and keeps every engine busy on every stage. (A one-stage stagger
        to overlap DRAM-bound and compute-bound stages was measured slower: sum of pairwise maxima
        exceeds the sum of stages.) With NE < 2 the cameras run sequentially on all engines."""
        stages = [self.backbone_stages(c) for c in range(self.N_CAMS)]
        if stop_after_stem:
            stages = [st[:1] for st in stages]
        if self.NE < 2:
            for cam in range(self.N_CAMS):
                self.GATHER_DRAM = self.GATHER_DRAM_ALL[cam]
                for stage in stages[cam]:
                    self.region(stage)
            return
        half = self.NE // 2
        n = len(stages[0])
        for r in range(n):                          # region r: stage r of both cameras

            def body(ue, ei, r=r):
                cam, local = ei // half, ei % half
                if local < half:
                    self.SNE, self.GATHER_DRAM, self.EOFF = half, self.GATHER_DRAM_ALL[cam], cam * half
                    try:
                        stages[cam][r](ue, local)
                    finally:
                        self.SNE, self.GATHER_DRAM, self.EOFF = self.NE, self.GATHER_DRAM_ALL[0], 0
            self.region(body)

    # ------------------------------------------------------------------
    # Transformer (token rows sharded; attention sharded by head)
    # ------------------------------------------------------------------

    def _rows(self, ei, total, width):
        """(row0, nrows, byte offset) of this engine's token-row shard of a [total, width] buffer."""
        r0, r1 = self._split(total, ei)
        return r0, r1 - r0, r0 * width * _BPE

    def _heads_proj(self, ue, ei, total, SRC_QK, SRC_V, w, QH, KH, VH, want=("q", "k", "v")):
        """Q/K/V for this engine's token rows: one full-width matmul each into PF, then the 8
        head column blocks are scattered to the per-head [rows, 64] buffers with strided reads."""
        D, HD = self.D, self.HD
        r0, n, offD = self._rows(ei, total, D)
        offH = r0 * HD * _BPE
        for name, src, dst in (("q", SRC_QK, QH), ("k", SRC_QK, KH), ("v", SRC_V, VH)):
            if name not in want:
                continue
            wf, bf = w[name]
            self.mm(ue, n, D, D, src + offD, wf, self.PF + offD, C=bf)
            for h in range(self.NH):
                ue.accelerator_memory_to_sram(self.PF + offD + h * HD * _BPE, 0x00000, n * HD,
                                              stride_bytes_per_chunk=HD * _BPE, stride_jump_bytes=D * _BPE)
                ue.sram_to_accelerator_memory(0x00000, dst[h] + offH, n * HD)

    def _out_proj(self, ue, ei, total, w, AH, OUT):
        """Gather the 8 per-head [rows, 64] outputs into PF [rows, 512], then one K=512 matmul."""
        D, HD = self.D, self.HD
        r0, n, offD = self._rows(ei, total, D)
        offH = r0 * HD * _BPE
        for h in range(self.NH):
            ue.accelerator_memory_to_sram(AH[h] + offH, 0x00000, n * HD)
            ue.sram_to_accelerator_memory(0x00000, self.PF + offD + h * HD * _BPE, n * HD,
                                          stride_bytes_per_chunk=HD * _BPE, stride_jump_bytes=D * _BPE)
        self.mm(ue, n, D, D, self.PF + offD, w["o"][0], OUT + offD, C=w["o"][1])

    def _heads_attention(self, ue, ei, q_rows, kv_rows, QH, KH, VH, MASK, AH):
        """Head h on engine h % NE (8 heads over 8 engines = one head each)."""
        for h in range(self.NH):
            if h % self.NE == ei:
                self.attention(ue, ei, q_rows, kv_rows, QH[h], KH[h], VH[h], MASK, AH[h])

    def encoder_layer(self, w):
        SP, D, FF = self.SP, self.D, self.FF

        def proj(ue, ei):
            r0, n, offD = self._rows(ei, SP, D)
            self.add(ue, n, D, self.X + offD, self.ENC_POS + offD, self.QK + offD)       # q = k = x + pos
            self._heads_proj(ue, ei, SP, self.QK, self.X, w["attn"], self.QH, self.KH, self.VH)
        self.region(proj)
        self.region(lambda ue, ei: self._heads_attention(ue, ei, SP, SP, self.QH, self.KH, self.VH, self.ENC_MASK, self.AH))

        def post(ue, ei):
            r0, n, offD = self._rows(ei, SP, D)
            offF = r0 * FF * _BPE
            self._out_proj(ue, ei, SP, w["attn"], self.AH, self.O)
            self.add(ue, n, D, self.O + offD, self.X + offD, self.O + offD)
            self.ln(ue, n, self.O + offD, self.X1 + offD, w["ln1"])
            self.mm(ue, n, D, FF, self.X1 + offD, w["ffn1"][0], self.H1 + offF, C=w["ffn1"][1], relu=True)
            self.mm(ue, n, FF, D, self.H1 + offF, w["ffn2"][0], self.O + offD, C=w["ffn2"][1])
            self.add(ue, n, D, self.O + offD, self.X1 + offD, self.O + offD)
            self.ln(ue, n, self.O + offD, self.X + offD, w["ln2"])
        self.region(post)

    def decoder_layer(self, w, X_IN, X_OUT):
        SP, CHP, D, FF = self.SP, self.CHP, self.D, self.FF

        def self_proj(ue, ei):
            r0, n, offD = self._rows(ei, CHP, D)
            self.add(ue, n, D, X_IN + offD, self.DEC_POS + offD, self.DQK + offD)
            self._heads_proj(ue, ei, CHP, self.DQK, X_IN, w["self"], self.DQH, self.DKH, self.DVH)
        self.region(self_proj)
        self.region(lambda ue, ei: self._heads_attention(ue, ei, CHP, CHP, self.DQH, self.DKH, self.DVH, self.DEC_MASK, self.DAH))

        def cross_proj(ue, ei):
            r0, n, offD = self._rows(ei, CHP, D)
            self._out_proj(ue, ei, CHP, w["self"], self.DAH, self.DO)
            self.add(ue, n, D, self.DO + offD, X_IN + offD, self.DO + offD)
            self.ln(ue, n, self.DO + offD, self.D1 + offD, w["ln1"])
            # cross-attention inputs: q = d1 + dec_pos (own rows), k = enc + enc_pos, v = enc (token rows)
            self.add(ue, n, D, self.D1 + offD, self.DEC_POS + offD, self.DQK + offD)
            self._heads_proj(ue, ei, CHP, self.DQK, None, w["cross"], self.DQH, None, None, want=("q",))
            s0, sn, soffD = self._rows(ei, SP, D)
            self.add(ue, sn, D, self.X + soffD, self.ENC_POS + soffD, self.QK + soffD)
            self._heads_proj(ue, ei, SP, self.QK, self.X, w["cross"], None, self.KH, self.VH, want=("k", "v"))
        self.region(cross_proj)
        self.region(lambda ue, ei: self._heads_attention(ue, ei, CHP, SP, self.DQH, self.KH, self.VH, self.ENC_MASK, self.DAH))

        def post(ue, ei):
            r0, n, offD = self._rows(ei, CHP, D)
            offF = r0 * FF * _BPE
            self._out_proj(ue, ei, CHP, w["cross"], self.DAH, self.DO)
            self.add(ue, n, D, self.DO + offD, self.D1 + offD, self.DO + offD)
            self.ln(ue, n, self.DO + offD, self.D2 + offD, w["ln2"])
            self.mm(ue, n, D, FF, self.D2 + offD, w["ffn1"][0], self.DH1 + offF, C=w["ffn1"][1], relu=True)
            self.mm(ue, n, FF, D, self.DH1 + offF, w["ffn2"][0], self.DO + offD, C=w["ffn2"][1])
            self.add(ue, n, D, self.DO + offD, self.D2 + offD, self.DO + offD)
            self.ln(ue, n, self.DO + offD, X_OUT + offD, w["ln3"])
        self.region(post)

    # ------------------------------------------------------------------
    # Whole program
    # ------------------------------------------------------------------

    def compile_full_fused(self, stop_after: str | None = None) -> int:
        """stop_after (profiling): "stem" | "backbone0" | "backbone" | "encoder" -> HALT early."""
        self._flops = 0            # model FLOPs emitted (matmuls, attention, SRAM-conv matvecs)
        self._params_weights_end = self.get_params_dram_usage()   # kernels may allocate constants past here
        self.start_capture()
        self._pbi_M_reg = self.alloc_isa_reg()
        if self.sched is not None:
            self.sched.begin_program()
        D, SP = self.D, self.SP
        g4 = self.STAGE_G[-1]

        if stop_after == "stem":
            self.backbones(stop_after_stem=True)
            return self._finish_program()
        if stop_after == "backbone0":
            stop_after = "backbone"          # cameras run concurrently now; no cam0-only prefix
        self.backbones()
        if stop_after == "backbone":
            return self._finish_program()
        self.mm(self, 1, 64, D, self.LATENT_IN, self.LATENT_PROJ[0], self.X, C=self.LATENT_PROJ[1])
        self.mm(self, 1, 64, D, self.STATE_IN, self.STATE_PROJ[0], self.X + D * _BPE, C=self.STATE_PROJ[1])

        for w in self.ENC:
            self.encoder_layer(w)

        if stop_after == "encoder":
            return self._finish_program()
        x_in = self.DIN
        for i, w in enumerate(self.DEC):
            self.decoder_layer(w, x_in, self.D3)
            x_in = self.D3

        def head(ue, ei):
            r0, n, offD = self._rows(ei, self.CHP, D)
            self.ln(ue, n, self.D3 + offD, self.DEC_OUT + offD, self.DEC_NORM)
            self.mm(ue, n, D, 64, self.DEC_OUT + offD, self.ACTION_HEAD[0], self.ACT_OUT + r0 * 64 * _BPE,
                    C=self.ACTION_HEAD[1])
        self.region(head)
        return self._finish_program()

    def _finish_program(self) -> int:
        if self.sched is not None:
            self.worker_progs = self.sched.finalize()
        self.stop_capture()
        self.generate_instruction_halt()
        self.last_num_instructions = self.capture_count
        prog_addr = self.get_program_dram_addr()
        self.write_captured_instructions_to_dram(prog_addr)
        self.allocate_program_dram(self.get_capture_instruction_size_bytes())
        self.clear_capture_buffer()
        return prog_addr

    # ------------------------------------------------------------------
    # Host-side I/O
    # ------------------------------------------------------------------

    def image_to_grid(self, img: np.ndarray) -> torch.Tensor:
        """(3, 480, 640) -> space-to-depth(4) padded grid (122*162, 64) bf16, channel (a*4+b)*3+c."""
        t = torch.from_numpy(np.ascontiguousarray(img)).float()
        C, H, W = t.shape
        s2d = t.reshape(C, H // 4, 4, W // 4, 4).permute(1, 3, 2, 4, 0).reshape(H // 4, W // 4, 48)
        g = self.IMG
        grid = torch.zeros(g.Hp, g.Wp, 64)
        grid[1:-1, 1:-1, :48] = s2d
        grid = torch.cat([grid.reshape(-1, 64), torch.zeros(g.rows - g.Hp * g.Wp, 64)])  # + slack rows
        return grid.to(torch.bfloat16)

    def grid_to_chw(self, buf: int, g: Grid) -> np.ndarray:
        t = self._read_bf16(buf, g.Hp * g.Wp * g.C).reshape(g.Hp, g.Wp, g.C)
        return t[1:-1, 1:-1].permute(2, 0, 1).numpy()

    def run(self, images: np.ndarray, state: np.ndarray, program_addr: int, timeout: float = 600.0):
        for cam in range(self.N_CAMS):
            self._write_bf16(self.IMG_DRAM[cam], self.image_to_grid(images[cam]))
        s = torch.zeros(64)
        s[:self.STATE_DIM] = torch.from_numpy(state).float()
        self._write_bf16(self.STATE_IN, s)
        t0 = time.perf_counter()
        if self.sched is not None:
            self.sched.start_workers(self.worker_progs)
        self.start_execute_from_dram(program_addr)
        self.wait_queue(timeout)
        self.last_inference_seconds = time.perf_counter() - t0
        self.last_device_seconds = self.report_latency_in_us() / 1e6     # device latency counter (primary)
        out = self._read_bf16(self.ACT_OUT, self.CHP * 64).reshape(self.CHP, 64)
        return out[:self.CHUNK, :self.ACTION_DIM].numpy()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def generate_weights(path: str, seed: int = 0) -> None:
    """Self-seed act_bin/act_weights.pt with random-init ACT weights (no lerobot, no export
    step). Shapes match lerobot ACT / torchvision ResNet-18 exactly as weight_init() reads
    them; the golden-reference path (reference.npz from act_export.py) is optional."""
    E = ACT_UnifiedEngine
    g = torch.Generator().manual_seed(seed)
    sd = {}

    def rn(*shape, std=None):
        t = torch.randn(*shape, generator=g)
        fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        return t * (std if std is not None else 1.0 / np.sqrt(fan_in))

    def bn(prefix, c):
        sd[prefix + ".weight"] = 1.0 + 0.1 * torch.randn(c, generator=g)
        sd[prefix + ".bias"] = 0.1 * torch.randn(c, generator=g)
        sd[prefix + ".running_mean"] = 0.1 * torch.randn(c, generator=g)
        sd[prefix + ".running_var"] = 0.75 + 0.5 * torch.rand(c, generator=g)

    def linear(prefix, n, k):
        sd[prefix + ".weight"] = rn(n, k)
        sd[prefix + ".bias"] = 0.02 * torch.randn(n, generator=g)

    def ln(prefix, d=E.D):
        sd[prefix + ".weight"] = torch.ones(d)
        sd[prefix + ".bias"] = torch.zeros(d)

    def mha(prefix):
        sd[prefix + ".in_proj_weight"] = rn(3 * E.D, E.D)
        sd[prefix + ".in_proj_bias"] = 0.02 * torch.randn(3 * E.D, generator=g)
        linear(prefix + ".out_proj", E.D, E.D)

    # ResNet-18 backbone
    sd["backbone.conv1.weight"] = rn(64, 3, 7, 7)
    bn("backbone.bn1", 64)
    cin = 64
    for name, cout, stride, _, _ in E.STAGES:
        for i in range(2):
            p = f"backbone.{name}.{i}"
            sd[p + ".conv1.weight"] = rn(cout, cin if i == 0 else cout, 3, 3)
            bn(p + ".bn1", cout)
            sd[p + ".conv2.weight"] = rn(cout, cout, 3, 3)
            bn(p + ".bn2", cout)
            if i == 0 and stride == 2:
                sd[p + ".downsample.0.weight"] = rn(cout, cin, 1, 1)
                bn(p + ".downsample.1", cout)
        cin = cout

    # token projections + transformer
    linear("encoder_latent_input_proj", E.D, E.LATENT)
    linear("encoder_robot_state_input_proj", E.D, E.STATE_DIM)
    sd["encoder_img_feat_input_proj.weight"] = rn(E.D, 512, 1, 1)
    sd["encoder_img_feat_input_proj.bias"] = 0.02 * torch.randn(E.D, generator=g)
    for i in range(E.N_ENC):
        p = f"encoder.layers.{i}"
        mha(p + ".self_attn"); linear(p + ".linear1", E.FF, E.D); linear(p + ".linear2", E.D, E.FF)
        ln(p + ".norm1"); ln(p + ".norm2")
    for i in range(E.N_DEC):
        p = f"decoder.layers.{i}"
        mha(p + ".self_attn"); mha(p + ".multihead_attn")
        linear(p + ".linear1", E.FF, E.D); linear(p + ".linear2", E.D, E.FF)
        ln(p + ".norm1"); ln(p + ".norm2"); ln(p + ".norm3")
    ln("decoder.norm")
    linear("action_head", E.ACTION_DIM, E.D)

    sd["_enc_pos"] = 0.1 * torch.randn(E.S, E.D, generator=g)
    sd["_dec_pos"] = 0.1 * torch.randn(E.CHUNK, E.D, generator=g)
    sd["_dims"] = {"dim_model": E.D, "n_heads": E.NH, "dim_ff": E.FF, "n_enc": E.N_ENC, "n_dec": E.N_DEC,
                   "chunk": E.CHUNK, "latent": E.LATENT, "state_dim": E.STATE_DIM, "action_dim": E.ACTION_DIM,
                   "n_cams": E.N_CAMS, "img_hw": (E.IMG_H, E.IMG_W), "feat_hw": (E.FEAT_H, E.FEAT_W),
                   "cams": [f"observation.images.cam{i}" for i in range(E.N_CAMS)],
                   "checkpoint": f"random(seed={seed}, self-generated)"}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(sd, path)


def generate_inputs(seed: int = 0):
    """Seeded random inputs (same recipe as act_export.py: seed+1, rand images, randn state)."""
    E = ACT_UnifiedEngine
    torch.manual_seed(seed + 1)
    images = torch.stack([torch.rand(1, 3, E.IMG_H, E.IMG_W) for _ in range(E.N_CAMS)], 0)[:, 0]
    state = torch.randn(1, E.STATE_DIM)[0]
    return images.numpy(), state.numpy()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="ACT accelerator inference + timing.")
    ap.add_argument("--dev", default="xdma0")
    ap.add_argument("--device", default="kintex7")
    ap.add_argument("--cleanup", action="store_true", help="delete cached params/programs in act_bin/")
    ap.add_argument("--rows", type=int, default=5, help="action-chunk rows to print")
    ap.add_argument("--runs", type=int, default=3, help="timed HW runs after the first")
    ap.add_argument("--engines", type=int, default=2, help="number of engines to shard across (pass 8 for the full box)")
    ap.add_argument("--profile", action="store_true", help="time stem / backbone / encoder prefixes")
    ap.add_argument("--debug", action="store_true", help="per-stage SNRs vs the CPU reference + NaN localizer")
    ap.add_argument("--conv-router", action="store_true",
                    help="layer2-4 3x3/s1 convs via conv2d_auto(strategy='wino') (own programs_e<N>_wino/ cache)")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                    help="skip compile; load act_bin/programs_e<N>/ (error if missing or stale). "
                         "Default: compile and re-dump.")
    args = ap.parse_args()
    if args.run_from_bin and args.profile:
        ap.error("--profile always compiles; it cannot be combined with --run-from-bin")

    bin_dir = os.path.join(SCRIPT_DIR, ACT_UnifiedEngine.BIN_SUBDIR)
    if args.cleanup:
        import shutil
        for n in ("params.bin", "params.json"):
            p = os.path.join(bin_dir, n)
            if os.path.exists(p):
                os.remove(p)
        for d in [x for x in os.listdir(bin_dir) if x.startswith("programs_e")] if os.path.isdir(bin_dir) else []:
            shutil.rmtree(os.path.join(bin_dir, d))
        _original_print("[cleanup] removed cached params/programs")

    weights_path = os.path.join(bin_dir, "act_weights.pt")
    if not os.path.exists(weights_path):
        _original_print(f"[weights] {weights_path} missing -> generating random-init ACT weights (seed 0)")
        generate_weights(weights_path, seed=0)
    # reference.npz (CPU golden from act_export.py, lerobot env) is OPTIONAL: with it the
    # run reports SNR vs CPU; without it, the same seeded inputs are used and the pass
    # criterion is a finite, non-zero action chunk.
    ref_path = os.path.join(bin_dir, "reference.npz")
    if os.path.exists(ref_path):
        ref = dict(np.load(ref_path))
    else:
        images, state = generate_inputs(seed=0)
        ref = {"images": images, "state": state}
        _original_print("[reference] no reference.npz -> running without CPU golden (finite-output check only)")

    global _SILENT_MODE
    _SILENT_MODE = True
    set_dma_device("efinix" if args.device == "efinix" else args.dev)
    global DMA_DEVICE_H2C, DMA_DEVICE_C2H
    DMA_DEVICE_H2C = user_dma_core.DMA_DEVICE_H2C
    DMA_DEVICE_C2H = user_dma_core.DMA_DEVICE_C2H
    user_dma_core.configure_clock_from_hardware()
    _original_print(user_dma_core.hardware_info_summary())

    t0 = time.perf_counter()
    ue = ACT_UnifiedEngine(num_engines=args.engines, conv_router=args.conv_router)
    # weights are already in DRAM: the reset's DRAM self-test would overwrite the first 16 KB of them
    ue.software_reset(run_dram_self_test=False)
    if ue.sched is not None:
        ue.sched.preclear_flags()
    t1 = time.perf_counter()
    _original_print(f"  Weights+tensors: {t1 - t0:.2f}s  (params {ue.get_params_dram_usage() / 1024**2:.1f} MB, "
                    f"tensors {ue.get_tensor_dram_usage() / 1024**2:.1f} MB)")

    if args.profile:
        if ue.params_from_bin:
            # profiling always compiles: rebuild the weight addresses (same order -> same DRAM)
            ue.reset_params_dram_addr()
            ue.weight_init()
        # peak = engines x 64 MACs x 2 FLOP x clock
        clk_ghz = 1.0 / (ue._clock_period_ns or 2.727)
        peak = args.engines * 64 * 2 * clk_ghz          # GFLOPS
        _original_print(f"  [profile] peak {peak:.1f} GFLOPS ({args.engines} engines x 64 MAC @ {clk_ghz*1e3:.0f} MHz)")
        _original_print(f"  {'section':12s} {'ms':>8s} {'GFLOP':>8s} {'GFLOPS':>8s} {'util':>6s}")
        prev_t, prev_f, last = 0.0, 0, "start"
        for stage in ("stem", "backbone", "encoder", None):
            ue.reset_isa_reg_counter(); ue.reset_inst_ptr_counter(); ue._pbi_M_reg = None
            if ue.sched is not None:
                for w_ in ue.sched.workers:
                    w_._pbi_M_reg = None
            pa = ue.compile_full_fused(stop_after=stage)
            ue.run(ref["images"], ref["state"], pa); ue.run(ref["images"], ref["state"], pa)
            t, f = ue.last_inference_seconds * 1000, ue._flops
            dt, df = t - prev_t, f - prev_f
            name = {"stem": "stem x2cam", "backbone": "resnet x2cam", "encoder": "encoder x4",
                    None: "decoder+head"}[stage]
            gf = df / 1e9
            _original_print(f"  {name:12s} {dt:8.1f} {gf:8.2f} {gf / (dt / 1e3):8.1f} {100 * gf / (dt / 1e3) / peak:5.0f}%")
            prev_t, prev_f = t, f
        gf = prev_f / 1e9
        _original_print(f"  {'TOTAL':12s} {prev_t:8.1f} {gf:8.2f} {gf / (prev_t / 1e3):8.1f} {100 * gf / (prev_t / 1e3) / peak:5.0f}%")
        return
    prog_addr = ue.load_programs() if (ue.USE_BIN_CACHE and args.run_from_bin) else None
    if prog_addr is None and args.run_from_bin:
        _original_print(f"ERROR: --run-from-bin: {os.path.relpath(ue._prog_dir(), SCRIPT_DIR)}/ missing or stale "
                        f"(weights/source/engine count changed); run without --run-from-bin first")
        sys.exit(1)
    if prog_addr is None:
        if ue.params_from_bin:
            # weights are in DRAM but their compile-time addresses are not: rebuild them
            ue.reset_params_dram_addr()
            ue.weight_init()
        prog_addr = ue.compile_full_fused()
        t2 = time.perf_counter()
        _original_print(f"  Compile: {t2 - t1:.2f}s  ({ue.last_num_instructions:,} primary instructions, "
                        f"{ue.get_program_dram_usage() / 1024**2:.1f} MB; {args.engines} engine(s))")
        if ue.USE_BIN_CACHE:
            if not ue.params_from_bin:
                ue.dump_params()
            ue.dump_programs(prog_addr)
    else:
        t2 = time.perf_counter()
        _original_print(f"  Program load: {t2 - t1:.2f}s  ({ue.last_num_instructions:,} primary instructions; "
                        f"{args.engines} engine(s), cached)")

    actions = ue.run(ref["images"], ref["state"], prog_addr)
    times = [ue.last_inference_seconds]
    dev_times = [ue.last_device_seconds]
    for _ in range(args.runs):
        ue.run(ref["images"], ref["state"], prog_addr)
        times.append(ue.last_inference_seconds)
        dev_times.append(ue.last_device_seconds)
    _original_print(f"  Inference (pure HW): first {times[0] * 1000:.1f} ms, "
                    f"steady {np.median(times[1:]) * 1000 if len(times) > 1 else float('nan'):.1f} ms")

    has_ref = "actions" in ref
    results = {"hw_ms": float(np.median(times[1:]) * 1000 if len(times) > 1 else times[0] * 1000),
               "actions_finite": bool(np.isfinite(actions).all()),
               "actions_absmax": float(np.nanmax(np.abs(actions))) if actions.size else 0.0}
    if has_ref:
        results["actions_snr_db"] = snr_db(ref["actions"], actions)
        _original_print(f"  actions SNR: {results['actions_snr_db']:.1f} dB")
    else:
        _original_print(f"  actions finite: {results['actions_finite']}  absmax: {results['actions_absmax']:.4f}")

    if args.debug and has_ref:
        g4 = ue.STAGE_G[-1]
        feat_hw = ue.grid_to_chw(ue.STAGE_BUF[-1][-1]["B"], g4)
        results["feat_cam1_snr_db"] = snr_db(ref["feat"][-1], feat_hw)
        results["pool_cam1_snr_db"] = snr_db(ref["pool"][-1], ue.grid_to_chw(ue.POOL_DRAM[-1], ue.POOL_G))
        for si, name in enumerate(("layer1", "layer2", "layer3")):
            results[f"{name}_cam1_snr_db"] = snr_db(ref[name][-1], ue.grid_to_chw(ue.STAGE_BUF[-1][si]["B"], ue.STAGE_G[si]))
        enc_hw = ue._read_bf16(ue.X, ue.SP * ue.D).reshape(ue.SP, ue.D)[:ue.S].numpy()
        results["enc_out_snr_db"] = snr_db(ref["enc_out"], enc_hw)
        dec_hw = ue._read_bf16(ue.DEC_OUT, ue.CHP * ue.D).reshape(ue.CHP, ue.D)[:ue.CHUNK].numpy()
        results["dec_out_snr_db"] = snr_db(ref["dec_out"], dec_hw)  # both post decoder.norm
        for k, v in results.items():
            if k.endswith("_snr_db"):
                _original_print(f"  {k}: {v:.1f} dB")
        # NaN localizer: first bad buffer per stage (T = conv1 out, R = downsample, A/B = block0/1 out)
        _original_print("  non-finite counts per stage buffer (last cam):")
        for si, (name, *_ ) in enumerate(ue.STAGES):
            g = ue.STAGE_G[si]
            cnt = {k: int((~torch.isfinite(ue._read_bf16(ue.STAGE_BUF[-1][si][k], g.Hp * g.Wp * g.C))).sum())
                   for k in ("T", "R", "A", "B")}
            _original_print(f"    {name} {g.H}x{g.W}x{g.C}: {cnt}")

    np.set_printoptions(precision=4, suppress=True, linewidth=140)
    if has_ref:
        _original_print(f"\n  Action chunk ({ue.CHUNK} x {ue.ACTION_DIM}), first {args.rows} rows, CPU reference | HW:")
        for t in range(min(args.rows, ue.CHUNK)):
            _original_print(f"  t={t:3d}  {ref['actions'][t]}  |  {actions[t]}")
        _original_print(f"  ... max |CPU-HW| over the chunk: {float(np.abs(ref['actions'] - actions).max()):.4f}")
    else:
        _original_print(f"\n  Action chunk ({ue.CHUNK} x {ue.ACTION_DIM}), first {args.rows} rows, HW:")
        for t in range(min(args.rows, ue.CHUNK)):
            _original_print(f"  t={t:3d}  {actions[t]}")
    # ---- shared report keys (model_auto_test.py). One fused program = one stage. hw_s is the
    # device latency counter (median of the steady runs, like hw_ms; first run if --runs 0);
    # gflop is the compile-time model FLOP count of that program (matmuls, attention and conv
    # matvecs -- norms / elementwise ops are not counted, same as --profile).
    hw_s = float(np.median(dev_times[1:]) if len(dev_times) > 1 else dev_times[0])
    flops = getattr(ue, "_flops", None)
    gflop = flops / 1e9 if flops is not None else None
    gflops = gflop / hw_s if (gflop is not None and hw_s > 0) else None
    peak = user_dma_core.CORE_CLOCK_FREQ_HZ * 128 / 1e9 * args.engines if user_dma_core.CORE_CLOCK_FREQ_HZ else None
    pct = 100.0 * gflops / peak if (gflops is not None and peak) else None
    src = "act_bin/reference.npz (act_export.py)" if os.path.exists(ref_path) else "generate_inputs(seed=0)"
    results["input"] = (f"observation from {src}: {ue.N_CAMS} camera images 3x{ue.IMG_H}x{ue.IMG_W} + "
                        f"state[{ue.STATE_DIM}]; weights act_bin/act_weights.pt")
    results["output"] = (f"action chunk {actions.shape[0]}x{actions.shape[1]}, min {float(np.nanmin(actions)):.4f} "
                         f"max {float(np.nanmax(actions)):.4f}, finite={results['actions_finite']}"
                         + (f", SNR {results['actions_snr_db']:.1f} dB vs CPU reference" if has_ref else ""))
    results.update({
        "engines": args.engines, "peak_gflops": peak,
        "stages": [{"name": "act (resnet x2cam + encoder + decoder, one program)", "hw_s": hw_s, "gflop": gflop,
                    "gflops": gflops, "pct_peak": pct}],
        "total_hw_s": hw_s, "total_gflop": gflop, "avg_gflops": gflops, "avg_pct_peak": pct,
        "hw_runs": len(dev_times), "first_hw_s": float(dev_times[0])})
    try:   # weights: primary [params base, weights end) + the per-engine controller replicas of them
        # (not the constants the kernels allocate past the weights, nor the workers' constant arenas)
        _wregions = [(ue._params_dram_base, ue._controller_weight_end)]
        for _src, _size, _addrs in ue._controller_replicas.records:
            _wregions += [(_a, _a + _size) for _a in set(_addrs)]
        results["dram_weight_regions"] = [[int(_a), int(_b)] for _a, _b in (_wregions)]
    except Exception:
        results["dram_weight_regions"] = None
    _original_print("TEST_RESULT:" + json.dumps(results))


if __name__ == "__main__":
    main()
