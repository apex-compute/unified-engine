#!/usr/bin/env python3
"""comma.ai Springbok on the Unified Engine (FPGA path).

One 20 Hz model step is ONE captured program:

    stem (4x4 patch matmul) -> ConvNeXt-XL, 36 blocks in 4 stages -> head -> 32 tokens x 512
    -> point policy on the mean token (lane lines, road edges, meta, pose, ...)
    -> two temporal policies over 9 frames x 32 tokens = 288 rows (4 transformer layers each)
       -> plan / lead / desire_state (off_policy) and action (on_policy)

How each model op is staged on the engine:
  conv 4x4/s4, 2x2/s2, 1x1   matmul on [pixels, K] patches (the stem's patch cut is done by the host
                             on the input image; the 2x2 cut is a strided copy on the device)
  depthwise 7x7              49 eltwise multiply-accumulates: the activation lives in a zero-bordered
                             [H+6, W+6, C] buffer, so tap (ky, kx) of a run of pixels is one plain
                             read at a shifted address; per-channel tap weights are tiled to match
  LayerNorm (any width)      layer_norm_core_dram (no epsilon; see the config's hw_notes)
  GELU / SiLU                fused in the matmul that feeds them
  token mean                 scale by 1/32, then 5 halving eltwise adds
  +desire / traffic / action_t embeddings
                             the three small encoders as one block-diagonal matmul pair on
                             [288, 256] condition rows the host writes
  qk-LayerNorm attention     q / k as [288 x 8, 64] rows through LayerNorm, then causal attention
                             per head with a [288, 320] additive mask
  queues, output layout      host

Multi-engine (--engines N): every engine runs its own stream between barriers.
  * pixel / token rows are split across the engines for the depthwise conv, norms and adds;
  * a matmul is split over rows when it has at least as many rows as output columns (stages 0-1),
    otherwise over output columns in 64-lane blocks;
  * attention runs one (policy, head) per engine; the output heads run one per engine.

Usage (conda env apex-compute; weights first: python models/springbok/springbok_prepare.py --format bf16):
    python models/springbok/springbok_test.py --dev xdma0 --engines 1
    python models/springbok/springbok_test.py --dev xdma0 --engines max
    python models/springbok/springbok_test.py --dev xdma0 --engines max --profile
    python models/springbok/springbok_test.py --dev xdma0 --engines max --run-from-bin

No board: models/springbok/utility/host_emulator.py runs this file against a torch model of the engine
ops (same arguments), checking every address, the numerics and cross-engine races.

A policy process uses the same path, with the queues kept for it:

    from springbok_test import open_driver
    drv = open_driver(dev="xdma0", engines="max")                 # needs springbok_bin/ only
    outputs = drv.step(new_img, desire, traffic_convention, action_t)   # [1, 18452], the ONNX layout
"""
import builtins
import hashlib
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(os.path.dirname(SCRIPT_DIR)), SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

_original_print = builtins.print
_SILENT_MODE = False


def quiet_print(*args, **kwargs):
    """Drop the kernels' per-op chatter while compiling. Only stdout: Python 3.13 prints uncaught
    tracebacks through print(file=sys.stderr), and silencing those hides every error."""
    if _SILENT_MODE and kwargs.get("file") in (None, sys.stdout):
        return
    _original_print(*args, **kwargs)


builtins.print = quiet_print

import ue_sram
import user_dma_core
from user_dma_core import UE_MODE, UnifiedEngine, set_dma_device

import springbok_cpu_reference as ref

_BPE = 2
NEG_INF = float("-inf")
HD = ref.HEAD_DIM                                   # 64
NH = ref.HEADS                                      # 8
D = ref.D                                           # 512
TOK = ref.N_TOK                                     # 32 tokens per frame
T = ref.N_FRAMES * ref.N_TOK                        # 288 temporal rows
T_PAD = -(-T // 64) * 64                            # 320 key rows in the attention kernel
STAGES = ((32, 64, 256), (16, 32, 512), (8, 16, 1024), (4, 8, 2048))     # (H, W, C) per ConvNeXt stage
PAD = 3                                             # depthwise 7x7 border
POLICIES = ("off_policy", "on_policy")
TEMPORAL_HEADS = {"off_policy": ("plan", "lead", "lead_prob", "desire_state"), "on_policy": ("action",)}
POINT_HEADS = ("lane_lines", "lane_lines_prob", "road_edges", "meta", "desire_pred", "road_transform",
               "wide_from_device_euler")            # one matmul, in this column order
HEAD_WIDTH = {k: b - a for k, (a, b) in ref.OUTPUT_SLICES.items()}

BIN_DIR = os.path.join(SCRIPT_DIR, "springbok_bin")
CONFIG_PATH = os.path.join(SCRIPT_DIR, "springbok_config.json")


def pad64(n: int) -> int:
    return -(-n // 64) * 64


def load_port_config() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def source_stamp() -> str:
    """Hash of everything that decides the DRAM layout and the program: a bin made by older
    code is never loaded against a newer layout."""
    h = hashlib.sha1()
    for name in ("springbok_test.py", "springbok_cpu_reference.py", "springbok_config.json"):
        with open(os.path.join(SCRIPT_DIR, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def read_params_meta() -> dict:
    """springbok_bin/params.json, or a clear error when the bins are missing or stale."""
    path = os.path.join(BIN_DIR, "params.json")
    if not os.path.exists(path) or not os.path.exists(os.path.join(BIN_DIR, "params.bin")):
        raise FileNotFoundError(f"{BIN_DIR}: no params bin; run springbok_test.py once without --run-from-bin")
    with open(path) as f:
        meta = json.load(f)
    if meta.get("stamp") != source_stamp():
        raise RuntimeError(f"{BIN_DIR}: bins were made by different source; run springbok_test.py once "
                           "without --run-from-bin")
    return meta


def _hex(cfg: dict, key: str) -> int:
    return int(cfg["dram_layout"][key], 16)


class WeightFile:
    """springbok_weights.bin + .json as written by springbok_prepare.py: name -> float32 tensor."""

    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path}: run  python models/springbok/springbok_prepare.py --format bf16")
        with open(path.rsplit(".", 1)[0] + ".json") as f:
            self.manifest = json.load(f)
        self.raw = np.memmap(path, dtype=np.uint8, mode="r")

    def __call__(self, name: str) -> torch.Tensor:
        m = self.manifest[name]
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[m["dtype"]]
        words = np.array(self.raw[m["offset"]:m["offset"] + m["size"]]).view(np.int16)
        return torch.from_numpy(words).view(dtype).float().reshape(m["shape"])


class SpringbokEngine(UnifiedEngine):
    """Compiler + runtime for one model step (this object is engine 0)."""

    DMA_CHUNK_BYTES = 1 * 1024 * 1024
    DW_TILE_EL = 65536                               # elements of one tiled depthwise tap / bias row

    def __init__(self, port_cfg: dict, num_engines: int = 1):
        super().__init__(params_dram_base=_hex(port_cfg, "params_dram_base"),
                         tensor_dram_base=_hex(port_cfg, "tensor_dram_base"),
                         program_dram_base=_hex(port_cfg, "program_dram_base"))
        self.port_cfg = port_cfg
        self.NE = int(num_engines)
        self.sched = None
        self.worker_progs = []
        if self.NE > 1:
            from multi_engine_shard import MultiEngineScheduler
            self.sched = MultiEngineScheduler(
                self, num_engines=self.NE,
                worker_dram_base=_hex(port_cfg, "worker_arena_base"),
                worker_dram_stride=_hex(port_cfg, "worker_arena_stride"),
                worker_tensor_offset=_hex(port_cfg, "worker_tensor_offset"),
                worker_program_offset=_hex(port_cfg, "worker_program_offset"),
                allow_unaligned_rows=True, allow_more_than_two_engines=True,
                handshake="four_phase", region_rendezvous="master_worker")
        self._flops = 0
        self.last_num_instructions = 0

    # ------------------------------------------------------------------
    # DRAM helpers
    # ------------------------------------------------------------------
    def _alloc_param(self, t: torch.Tensor) -> int:
        t = t.to(torch.bfloat16).contiguous()
        addr = self.allocate_params_dram(t.numel() * _BPE, align_bytes=128)
        self._write_bf16(addr, t)
        return addr

    def _alloc_tensor(self, numel: int) -> int:
        """Zero-filled: kernels over-read into slack and fresh DRAM does not read as zero."""
        addr = self.allocate_tensor_dram(numel * _BPE, align_bytes=4096)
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
        t = t.to(torch.bfloat16).contiguous().flatten()
        chunk = self.DMA_CHUNK_BYTES // _BPE
        for off in range(0, t.numel(), chunk):
            self.dma_to_accelerator_memory(addr + off * _BPE, t[off:off + chunk].contiguous())

    def _read_bf16(self, addr: int, rows: int, width: int) -> torch.Tensor:
        n = rows * width * _BPE
        buf = bytearray(n)
        got = self.dma_read(user_dma_core.DMA_DEVICE_C2H, addr, buf, n)
        assert got == n, f"DRAM read at 0x{addr:X}: {got} of {n} bytes"
        return user_dma_core.tensor_from_le_bytes(buf, torch.bfloat16).float().reshape(rows, width)

    def _write_program(self, addr: int) -> int:
        """Chunked write of the primary's captured program."""
        data = bytes(b"".join(inst.get_bytes() for inst in self.capture_buffer))
        for off in range(0, len(data), self.DMA_CHUNK_BYTES):
            n = min(self.DMA_CHUNK_BYTES, len(data) - off)
            got = self.dma_write(user_dma_core.DMA_DEVICE_H2C, addr + off, data[off:off + n], n)
            assert got == n, f"program write at 0x{addr + off:X}: {got} of {n} bytes"
        return len(data)

    # ------------------------------------------------------------------
    # Bins: params.bin (the weights as they sit in DRAM) once, programs per engine count
    # ------------------------------------------------------------------
    def _dma_dump(self, addr: int, size: int, path: str) -> None:
        with open(path, "wb") as f:
            for off in range(0, size, self.DMA_CHUNK_BYTES):
                n = min(self.DMA_CHUNK_BYTES, size - off)
                buf = bytearray(n)
                got = self.dma_read(user_dma_core.DMA_DEVICE_C2H, addr + off, buf, n)
                assert got == n, f"DRAM read at 0x{addr + off:X}: {got} of {n} bytes"
                f.write(buf)

    def _dma_load(self, addr: int, path: str, size: int) -> None:
        assert os.path.getsize(path) == size, f"{path}: {os.path.getsize(path)} bytes, meta says {size}"
        with open(path, "rb") as f:
            for off in range(0, size, self.DMA_CHUNK_BYTES):
                data = f.read(self.DMA_CHUNK_BYTES)
                got = self.dma_write(user_dma_core.DMA_DEVICE_H2C, addr + off, data, len(data))
                assert got == len(data), f"DRAM write at 0x{addr + off:X}: {got} of {len(data)} bytes"

    def _prog_dir(self) -> str:
        return os.path.join(BIN_DIR, f"programs_e{self.NE}")

    def dump_bins(self, prog_addr: int) -> None:
        """After a compile: the weights, this engine count's programs, and the constants the
        kernels placed in DRAM while compiling (primary: past the weights; workers: their arenas)."""
        d = self._prog_dir()
        os.makedirs(d, exist_ok=True)
        base, stamp = self._params_dram_base, source_stamp()
        self._dma_dump(base, self.params_end - base, os.path.join(BIN_DIR, "params.bin"))
        with open(os.path.join(BIN_DIR, "params.json"), "w") as f:
            json.dump({"stamp": stamp, "size": self.params_end - base}, f)
        consts = self.get_params_dram_addr() - self.params_end
        if consts:
            self._dma_dump(self.params_end, consts, os.path.join(d, "primary_consts.bin"))
        size = self.get_program_dram_addr() - prog_addr
        self._dma_dump(prog_addr, size, os.path.join(d, "primary.bin"))
        workers = []
        for i, w in enumerate(self.sched.workers if self.sched is not None else []):
            wsize = w.get_program_dram_addr() - self.worker_progs[i]
            self._dma_dump(self.worker_progs[i], wsize, os.path.join(d, f"worker{i}.bin"))
            used = w.get_params_dram_usage()
            if used:
                self._dma_dump(w._params_dram_base, used, os.path.join(d, f"worker{i}_consts.bin"))
            workers.append({"addr": self.worker_progs[i], "size": wsize, "consts": used})
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"stamp": stamp, "engines": self.NE, "primary_addr": prog_addr, "primary_size": size,
                       "consts": consts, "tensor_end": self.get_tensor_dram_addr(), "workers": workers,
                       "flops": self._flops, "num_instructions": self.last_num_instructions}, f)
        total = self.params_end - base + size + sum(w["size"] for w in workers)
        _original_print(f"  Bins dumped: {total / 1024**2:.1f} MB -> {os.path.relpath(BIN_DIR, SCRIPT_DIR)}/")

    def load_params(self, meta: dict) -> None:
        """params.bin -> DRAM, in place of the weights file. meta: read_params_meta()."""
        self._dma_load(self._params_dram_base, os.path.join(BIN_DIR, "params.bin"), meta["size"])

    def load_programs(self) -> int:
        """This engine count's programs -> DRAM, in place of compile_step. Call after tensor_init."""
        d = self._prog_dir()
        mp = os.path.join(d, "meta.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"{d}: no programs for {self.NE} engine(s); run springbok_test.py "
                                    f"--engines {self.NE} once without --run-from-bin")
        with open(mp) as f:
            meta = json.load(f)
        if meta["stamp"] != source_stamp() or meta["engines"] != self.NE:
            raise RuntimeError(f"{d}: programs were made by different source or engine count; recompile")
        assert meta["tensor_end"] == self.get_tensor_dram_addr(), "tensor arena differs from the compiled one"
        if meta["consts"]:
            self._dma_load(self.params_end, os.path.join(d, "primary_consts.bin"), meta["consts"])
            self.allocate_params_dram(meta["consts"], align_bytes=1)
        addr = self.get_program_dram_addr()
        assert addr == meta["primary_addr"], f"program base 0x{addr:X}, bin was compiled at 0x{meta['primary_addr']:X}"
        self._dma_load(addr, os.path.join(d, "primary.bin"), meta["primary_size"])
        self.allocate_program_dram(meta["primary_size"])
        self.worker_progs = []
        workers = self.sched.workers if self.sched is not None else []
        assert len(workers) == len(meta["workers"])
        for i, (w, wm) in enumerate(zip(workers, meta["workers"])):
            wa = w.get_program_dram_addr()
            assert wa == wm["addr"], f"worker {i} program base 0x{wa:X}, bin was compiled at 0x{wm['addr']:X}"
            self._dma_load(wa, os.path.join(d, f"worker{i}.bin"), wm["size"])
            w.allocate_program_dram(wm["size"])
            if wm["consts"]:
                self._dma_load(w._params_dram_base, os.path.join(d, f"worker{i}_consts.bin"), wm["consts"])
                w.allocate_params_dram(wm["consts"])
            self.worker_progs.append(wa)
        self._flops, self.last_num_instructions = meta["flops"], meta["num_instructions"]
        return addr

    # ------------------------------------------------------------------
    # Weights. wf: WeightFile, or None to only walk the same allocations (the data is then
    # loaded from params.bin). Every address is a pure function of the shapes.
    # ------------------------------------------------------------------
    def weight_init(self, wf: "WeightFile | None") -> None:
        if wf is None:
            P = lambda shape, make: self.allocate_params_dram(int(np.prod(shape)) * _BPE, align_bytes=128)
        else:
            def P(shape, make):
                t = make()
                assert tuple(t.shape) == tuple(shape), f"weight shape {tuple(t.shape)}, expected {tuple(shape)}"
                return self._alloc_param(t)
        W = lambda name: wf(name)
        vec = lambda name, n: P((n,), lambda: W(name))
        mat = lambda name, n, k: P((n, k), lambda: W(name))
        lnp = lambda name, n: (vec(name + ".weight", n), vec(name + ".bias", n))

        def padded(name, n, n_pad, k=None, scale=None):
            """Output head weight [n, k] or bias [n] -> n_pad rows, times the head's scale."""
            def make():
                t = W(name)
                if scale is not None:
                    t = t * (W(scale)[:, None] if t.dim() == 2 else W(scale))
                out = torch.zeros((n_pad, k) if k else (n_pad,))
                out[:n] = t
                return out
            return P((n_pad, k) if k else (n_pad,), make)

        def res(prefix):                              # pre-LN residual MLP, no biases
            return {"ln": lnp(prefix + ".norm", D), "fc": mat(prefix + ".c_fc.weight", 2 * D, D),
                    "proj": mat(prefix + ".c_proj.weight", D, 2 * D)}

        self.IDENTITY = P((64, 64), lambda: torch.eye(64))
        self.INV_N = {n: P((n,), lambda n=n: torch.full((n,), 1.0 / n)) for n in (64, 256, 512, 1024, 2048)}

        # ---- vision
        e, low = "vision.encoder.", "vision.lowered."
        self.STEM_W, self.STEM_B = mat(low + "stem.weight", 256, 384), vec(low + "stem.bias", 256)
        self.STEM_LN = lnp(e + "stem.1", 256)
        self.BLK, self.DOWN = [], {}
        for s, depth in enumerate(ref.DEPTHS):
            C = STAGES[s][2]
            if s:
                Cp = STAGES[s - 1][2]
                self.DOWN[s] = {"ln": lnp(f"{e}stages.{s}.downsample.0", Cp),
                                "w": mat(f"{low}down{s}.weight", C, 4 * Cp), "b": vec(f"{low}down{s}.bias", C)}
            blocks = []
            for b in range(depth):
                bp, key = f"{e}stages.{s}.blocks.{b}", f"{low}s{s}b{b}"

                def tiles(bp=bp, key=key, C=C):
                    # the lowered depthwise weight is block-diagonal [groups, G, 49 * G], K ordered
                    # (tap, in channel): its diagonal is the per-channel 7x7 kernel
                    blk = W(key + ".dw.weight")
                    ng, G = blk.shape[0], blk.shape[1]
                    taps = blk.view(ng, G, 49, G).diagonal(dim1=1, dim2=3).permute(0, 2, 1).reshape(C, 49)
                    rows = torch.cat([taps.T, W(bp + ".conv_dw.bias")[None]])            # [50, C]
                    return rows.repeat(1, self.DW_TILE_EL // C)
                blocks.append({
                    "tiles": P((50, self.DW_TILE_EL), tiles),        # 49 taps (ky, kx) then the bias
                    "ln": lnp(bp + ".norm", C),
                    "fc1": (mat(bp + ".mlp.fc1.weight", 4 * C, C), vec(bp + ".mlp.fc1.bias", 4 * C)),
                    "fc2": (mat(key + ".fc2.weight", C, 4 * C), vec(key + ".fc2.bias", C))})
            self.BLK.append(blocks)
        self.HEAD_LN = lnp(e + "head.norm", 2048)
        self.HEAD_W, self.HEAD_B = mat(low + "head.weight", D, 2048), vec(low + "head.bias", D)

        # ---- point policy
        pp = "point_policy."
        self.PT = {"mlp1": res(pp + "summarizer.mlp1"), "mlp2": res(pp + "summarizer.mlp2"),
                   "pose_mlp": res(pp + "hydra.head_mlp.pose")}
        n_pt = sum(HEAD_WIDTH[k] for k in POINT_HEADS)
        self.PT_N = pad64(n_pt)
        fl = pp + "hydra.final_layer."

        def cat_point(suffix):
            def make():
                t = torch.cat([W(fl + k + suffix) for k in POINT_HEADS])
                out = torch.zeros((self.PT_N,) + tuple(t.shape[1:]))
                out[:n_pt] = t
                return out
            return make
        self.PT["final_w"] = P((self.PT_N, D), cat_point(".weight"))
        self.PT["final_b"] = P((self.PT_N,), cat_point(".bias"))
        sc = pp + "hydra.scale_layer.pose.scale"
        self.PT["pose_w"] = padded(fl + "pose.weight", 12, 64, D, sc)
        self.PT["pose_b"] = padded(fl + "pose.bias", 12, 64, None, sc)

        # ---- temporal policies
        self.TP = {}
        for name in POLICIES:
            ts, hp = f"{name}.temporal_summarizer", f"{name}.temporal_hydra"
            p = {"mlp1": res(ts + ".mlp1"), "mlp2": res(ts + ".mlp2")}
            # mlp1 sees the raw history rows: its LayerNorm runs without beta, is masked, and gets
            # beta added as a full [288, 512] tile (see the config's hw_notes)
            p["beta1"] = P((T, D), lambda ts=ts: W(ts + ".mlp1.norm.bias").repeat(T, 1))

            def cond_w1(ts=ts):                       # the three encoders' first layers, block-diagonal
                w = torch.zeros(3 * D, ref.COND_K)
                w[:D, :200] = W(ts + ".desire_encoder.net.0.weight")
                w[D:2 * D, 200:202] = W(ts + ".traffic_encoder.net.0.weight")
                w[2 * D:, 202:204] = W(ts + ".action_t_encoder.net.0.weight")
                return w
            enc = ("desire_encoder", "traffic_encoder", "action_t_encoder")
            p["c1_w"] = P((3 * D, ref.COND_K), cond_w1)
            p["c1_b"] = P((3 * D,), lambda ts=ts: torch.cat([W(f"{ts}.{k}.net.0.bias") for k in enc]))
            p["c2_w"] = P((D, 3 * D), lambda ts=ts: torch.cat([W(f"{ts}.{k}.net.2.weight") for k in enc], 1))
            p["pos"] = P((T, D), lambda ts=ts: (W(ts + ".temporal_pos") + W(ts + ".spatial_pos_embedding.weight")).reshape(T, D))
            p["layers"] = []
            for i in range(4):
                lp = f"{ts}.transformer.layers.{i}"
                L = {"ln1": lnp(lp + ".attention.norm", D), "ln2": lnp(lp + ".mlp.norm", D),
                     "qn": lnp(lp + ".attention.q_norm", HD), "kn": lnp(lp + ".attention.k_norm", HD)}
                for j, nm in enumerate("qkv"):        # c_attn's output is [q | k | v]
                    L[nm] = (P((D, D), lambda lp=lp, j=j: W(lp + ".attention.c_attn.weight")[j * D:(j + 1) * D]),
                             P((D,), lambda lp=lp, j=j: W(lp + ".attention.c_attn.bias")[j * D:(j + 1) * D]))
                L["o"] = (mat(lp + ".attention.c_proj.weight", D, D), vec(lp + ".attention.c_proj.bias", D))
                L["fc"] = (mat(lp + ".mlp.c_fc.weight", 2 * D, D), vec(lp + ".mlp.c_fc.bias", 2 * D))
                L["proj"] = (mat(lp + ".mlp.c_proj.weight", D, 2 * D), vec(lp + ".mlp.c_proj.bias", D))
                p["layers"].append(L)
            p["heads"] = {}
            for k in TEMPORAL_HEADS[name]:
                n, n_pad = HEAD_WIDTH[k], pad64(HEAD_WIDTH[k])
                sc = f"{hp}.scale_layer.{k}.scale" if k in ("plan", "lead", "action") else None
                p["heads"][k] = {"mlp": res(f"{hp}.head_mlp.{k}"), "n": n_pad,
                                 "w": padded(f"{hp}.final_layer.{k}.weight", n, n_pad, D, sc),
                                 "b": padded(f"{hp}.final_layer.{k}.bias", n, n_pad, None, sc)}
            self.TP[name] = p

        def att_mask():                                # token-causal; the 32 pad key rows are masked too
            m = torch.full((T, T_PAD), NEG_INF)
            m[:, :T] = torch.where(torch.arange(T)[:, None] >= torch.arange(T)[None], 0.0, NEG_INF)
            return m
        self.ATT_MASK = P((T, T_PAD), att_mask)
        self.params_end = self.get_params_dram_addr()
        assert self.params_end <= self._tensor_dram_base, "weights run into the tensor arena"

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------
    def tensor_init(self) -> None:
        Tz, NE = self._alloc_tensor, self.NE
        # host inputs
        self.PIX = Tz(2048 * 384)
        self.FEATS = Tz(T * D)                       # rows 0..255 history (host), 256..287 this frame's tokens (device)
        self.FEATS_LN = Tz(T * D)                    # the same with zero rows swapped for a dummy row
        self.KEEP = Tz(T * D)                        # 0 on those rows, 1 elsewhere
        self.COND_IN = Tz(T * ref.COND_K)
        self.TOKENS = self.FEATS + (T - TOK) * D * _BPE
        # vision
        self.STEM_OUT = Tz(2048 * 256)
        self.XP, self.DW, self.LNB, self.F1, self.F2 = [], [], [], [], []
        self.DLN, self.PATCH, self.DOUT = {}, {}, {}
        for s, (H, Wd, C) in enumerate(STAGES):
            self.XP.append([Tz((H + 2 * PAD) * (Wd + 2 * PAD) * C) for _ in range(2)])    # border stays zero
            self.DW.append(Tz(H * Wd * C))
            self.LNB.append(Tz(H * Wd * C))
            self.F1.append(Tz(H * Wd * 4 * C))
            self.F2.append(Tz(H * Wd * C))
            if s:
                Hp, Wp, Cp = STAGES[s - 1]
                self.DLN[s] = Tz(Hp * Wp * Cp)
                self.PATCH[s] = Tz(H * Wd * 4 * Cp)
                self.DOUT[s] = Tz(H * Wd * C)
        self.HLN = Tz(TOK * 2048)
        self.LN_ZEROS = [Tz(2048) for _ in range(NE)]
        # temporal policies
        self.TB = {}
        for name in POLICIES:
            b = {k: Tz(T * D) for k in ("n0", "n1", "xn", "h2", "x1", "x2", "x3", "x", "cond",
                                        "q", "k", "v", "qn", "kn", "att", "o")}
            b["h1"] = Tz(T * 2 * D)
            b["ch"] = Tz(T * 3 * D)
            self.TB[name] = b
        # per engine: one head's q / k / v / out (the 32 pad key rows are never written, so they
        # stay zero) and the attention kernel's scratch
        self.HQ = [Tz(T * HD) for _ in range(NE)]
        self.HK = [Tz(T_PAD * HD) for _ in range(NE)]
        self.HV = [Tz(T_PAD * HD) for _ in range(NE)]
        self.HO = [Tz(T * HD) for _ in range(NE)]
        self.ATT_SCRATCH = [Tz((HD + T_PAD) * T_PAD + T * HD + 4096) for _ in range(NE)]
        # output heads: every chain has its own scratch, so they can run on any engine
        mlp = lambda: {"n": Tz(D), "h1": Tz(2 * D), "h2": Tz(D), "y": Tz(D)}
        self.PM = Tz(TOK * D)                        # tokens / 32, summed in place into row 0
        self.PTB = {"mlp1": mlp(), "mlp2": mlp(), "pose_mlp": mlp(), "final": Tz(self.PT_N), "pose": Tz(64)}
        self.HB = {name: {k: {"mlp": mlp(), "out": Tz(self.TP[name]["heads"][k]["n"])}
                          for k in TEMPORAL_HEADS[name]} for name in POLICIES}
        assert self.get_tensor_dram_addr() <= self._program_dram_base, "tensor arena runs into the program region"

    # ------------------------------------------------------------------
    # Engine split helpers
    # ------------------------------------------------------------------
    def _split(self, n: int, i: int) -> tuple[int, int]:
        """Contiguous share i of n items over the engines: (start, count)."""
        base, rem = divmod(n, self.NE)
        return i * base + min(i, rem), base + (1 if i < rem else 0)

    def _segs(self, H: int, Wd: int, ei: int) -> list[tuple[int, int, int]]:
        """Engine ei's share of an H x Wd grid in raster order, as (row, first column, pixels) runs."""
        p, n = self._split(H * Wd, ei)
        end, out = p + n, []
        while p < end:
            h, w = divmod(p, Wd)
            cnt = min(Wd - w, end - p)
            out.append((h, w, cnt))
            p += cnt
        return out

    def row_split(self, M: int, N: int) -> bool:
        """A matmul with at least as many rows as output columns is split over rows: each engine then
        reads only its own rows, so it can share a region with the row-local ops around it."""
        return self.NE == 1 or M >= N

    def _tile(self, ei: int, M: int, N: int, rot: int = 0) -> tuple[int, int, int, int]:
        """(row0, rows, col0, cols) of a matmul's [M, N] output that engine ei computes.
        Columns go in 64-lane blocks. rot rotates which engines get the blocks of an uneven split."""
        ne, nb = self.NE, N // 64
        assert N % 64 == 0
        if ne == 1:
            return 0, M, 0, N
        if self.row_split(M, N):
            r0, m = self._split(M, ei)
            return r0, m, 0, N
        p = (ei - rot) % ne
        if nb % ne == 0:
            per = nb // ne
            return 0, M, p * per * 64, per * 64
        half = ne // 2
        balance = nb / (ne * -(-nb // ne))
        if ne % 2 == 0 and half >= 2 and nb % half == 0 and M >= 2 and balance < 0.9:
            per = nb // half                              # 2 row groups x ne/2 column groups
            rg, cg = ei // half, ei % half
            m0 = M // 2
            return (0, m0, cg * per * 64, per * 64) if rg == 0 else (m0, M - m0, cg * per * 64, per * 64)
        base, rem = divmod(nb, ne)
        return 0, M, (p * base + min(p, rem)) * 64, (base + (1 if p < rem else 0)) * 64

    def region(self, body) -> None:
        """body(ue, engine_idx) once per engine, then a barrier: the next region may read anything."""
        if self.sched is None:
            body(self, 0)
            return
        self.sched.sharded_region(64 * self.NE, lambda ctx: body(ctx.unsafe_ue, ctx.engine_idx), join=True)

    def chain(self, steps) -> None:
        """steps: (body, local). Consecutive local bodies (each engine reads only what it wrote
        itself in this region, or what an earlier region wrote) share one region; any other body
        gets a region of its own."""
        group = []

        def flush():
            if group:
                fns = list(group)
                group.clear()
                self.region(lambda ue, ei: [f(ue, ei) for f in fns])
        for fn, local in steps:
            if local:
                group.append(fn)
            else:
                flush()
                self.region(fn)
        flush()

    # ------------------------------------------------------------------
    # Kernel wrappers
    # ------------------------------------------------------------------
    def _prime_M(self, ue, M: int) -> int:
        """One held row-count register per engine: re-arm the scratch allocators above it, set M."""
        r = getattr(ue, "_pbi_M_reg", None)
        if r is None:
            r = ue._pbi_M_reg = ue.alloc_isa_reg()
        ue._isa_reg_counter = r + 1
        ue.reset_inst_ptr_counter()
        ue.generate_instruction_add_set(dst_reg_idx=r, immediate_value=M)
        return r

    def mm(self, ue, ei, M, K, N, A, B, OUT, C=None, rot=0, gelu=False, silu=False) -> None:
        """OUT[M, N] = A[M, K] @ B[N, K]^T (+ C[N]) (activation): this engine's tile of it."""
        r0, m, c0, n = self._tile(ei, M, N, rot)
        if m <= 0 or n <= 0:
            return
        self._flops += 2 * m * K * n
        r = self._prime_M(ue, m)
        kw = {}
        if n != N:                                        # a column block of the wider output
            stride = ue.alloc_isa_reg()
            ue.generate_instruction_add_set(stride, N)
            kw["gpr_out_row_stride_reg"] = stride
        ue.matmat_mul_core(M=m, K=K, N=n, A_DRAM_ADDR=A + r0 * K * _BPE, B_DRAM_ADDR=B + c0 * K * _BPE,
                           OUTPUT_DRAM_ADDR=OUT + (r0 * N + c0) * _BPE,
                           C_DRAM_ADDR=None if C is None else C + c0 * _BPE, bias_mode="broadcast_N",
                           gelu_enable=gelu, silu_enable=silu, gpr_M_reg=r, **kw)
        if n != N:
            ue.release_isa_reg()

    def mm1(self, ue, K, N, A, B, OUT, C=None, gelu=False) -> None:
        """One row, one engine: the static path."""
        self._flops += 2 * K * N
        ue.matmat_mul_core(M=1, K=K, N=N, A_DRAM_ADDR=A, B_DRAM_ADDR=B, OUTPUT_DRAM_ADDR=OUT,
                           C_DRAM_ADDR=C, bias_mode="broadcast_N", gelu_enable=gelu)

    def ln_at(self, ue, ei, m, N, A, OUT, gb) -> None:
        """LayerNorm over m rows of width N at explicit addresses. gb = (gamma, beta or None)."""
        ue.layer_norm_core_dram(M=m, N=N, A_DRAM_ADDR=A, OUTPUT_DRAM_ADDR=OUT,
                                GAMMA_DRAM_ADDR=gb[0], BETA_DRAM_ADDR=gb[1], gpr_M_reg=self._prime_M(ue, m),
                                ZEROS_DRAM_ADDR=self.LN_ZEROS[ei], INV_N_DRAM_ADDR=self.INV_N[N])

    def ln(self, ue, ei, M, N, A, OUT, gb) -> None:
        """This engine's rows of a contiguous [M, N] LayerNorm."""
        r0, m = self._split(M, ei)
        if m:
            self.ln_at(ue, ei, m, N, A + r0 * N * _BPE, OUT + r0 * N * _BPE, gb)

    def elt(self, ue, ei, M, N, A, B, OUT, mode) -> None:
        r0, m = self._split(M, ei)
        if m:
            off = r0 * N * _BPE
            ue.eltwise_core_dram(M=m, N=N, dram_a=A + off, dram_b=B + off, dram_out=OUT + off, mode=mode,
                                 gpr_M_reg=self._prime_M(ue, m))

    def add(self, ue, ei, M, N, A, B, OUT) -> None:
        self.elt(ue, ei, M, N, A, B, OUT, UE_MODE.ELTWISE_ADD)

    def copy(self, ue, src, dst, numel) -> None:
        cap, off = ue_sram.near_full_elements(), 0
        while off < numel:
            n = min(cap, numel - off)
            ue.accelerator_memory_to_sram(src + off * _BPE, 0x00000, n)
            ue.sram_to_accelerator_memory(0x00000, dst + off * _BPE, n)
            off += n

    def add_at(self, ue, A, B, OUT, numel) -> None:
        """OUT = A + B over a flat run at explicit addresses (the rows of a padded grid)."""
        cap, off, bank_b = ue_sram.near_full_elements(), 0, ue_sram.b_base()
        while off < numel:
            n = min(cap, numel - off)
            ue.accelerator_memory_to_sram(A + off * _BPE, 0x00000, n)
            ue.accelerator_memory_to_sram(B + off * _BPE, bank_b, n)
            ue.eltwise_add_core(0x00000, bank_b, 0x00000, n)
            ue.sram_to_accelerator_memory(0x00000, OUT + off * _BPE, n)
            off += n

    def gather_head(self, ue, src, width, head, rows, dst) -> None:
        """Head column block of a token-major [rows, width] buffer -> contiguous [rows, 64]."""
        ue.accelerator_memory_to_sram(src + head * HD * _BPE, 0x00000, rows * HD,
                                      stride_bytes_per_chunk=HD * _BPE, stride_jump_bytes=width * _BPE)
        ue.sram_to_accelerator_memory(0x00000, dst, rows * HD)

    def scatter_head(self, ue, src, dst, width, head, rows) -> None:
        ue.accelerator_memory_to_sram(src, 0x00000, rows * HD)
        ue.sram_to_accelerator_memory(0x00000, dst + head * HD * _BPE, rows * HD,
                                      stride_bytes_per_chunk=HD * _BPE, stride_jump_bytes=width * _BPE)

    def attention(self, ue, ei) -> None:
        """One head: HQ [288, 64], HK / HV [320, 64] -> HO [288, 64]; scores scaled by 1/sqrt(64)."""
        self._flops += 4 * T * T_PAD * HD
        ue.unified_attention_core(batch=T, aligned_seq_len=T_PAD, head_dim=HD,
                                  Q_DRAM_ADDR=self.HQ[ei], K_DRAM_ADDR=self.HK[ei], V_DRAM_ADDR=self.HV[ei],
                                  BIAS_DRAM_ADDR=self.ATT_MASK, OUTPUT_DRAM_ADDR=self.HO[ei],
                                  SCRATCH_DRAM_ADDR=self.ATT_SCRATCH[ei], IDENTITY_DRAM_ADDR=self.IDENTITY)

    # ------------------------------------------------------------------
    # Vision
    # ------------------------------------------------------------------
    @staticmethod
    def _px(s: int, buf: int, h: int, w: int) -> int:
        """Address of interior pixel (h, w) in a stage's zero-bordered grid."""
        _, Wd, C = STAGES[s]
        return buf + ((h + PAD) * (Wd + 2 * PAD) + w + PAD) * C * _BPE

    def depthwise(self, ue, ei, s: int, src: int, tiles: int) -> None:
        """DW[s][pixels of this engine] = bias + sum over the 49 taps of src(shifted) * tap weight.

        A chunk is a raster run of the bordered grid: tap (ky, kx) of the whole run is one read
        starting (ky, kx) pixels earlier than the run's own interior address. The border pixels
        inside a multi-row run are computed and dropped."""
        H, Wd, C = STAGES[s]
        Wp = Wd + 2 * PAD
        cap = min(self.DW_TILE_EL, ue_sram.scaled(0x40000) // _BPE) // C        # pixels per chunk
        A, TMP = ue_sram.sram(0x00000), ue_sram.sram(0x40000)                   # bank A
        B, ACC = ue_sram.sram(0x80000), ue_sram.sram(0xC0000)                   # bank B
        segs = self._segs(H, Wd, ei)
        i = 0
        while i < len(segs):
            h0, w0, _ = segs[i]
            span = lambda k: (segs[k][0] - h0) * Wp + segs[k][1] + segs[k][2] - w0
            j = i
            while j + 1 < len(segs) and span(j + 1) <= cap:
                j += 1
            n = span(j) * C
            assert span(j) <= cap, f"depthwise run of {span(j)} pixels does not fit {cap}"
            ue.accelerator_memory_to_sram(tiles + 49 * self.DW_TILE_EL * _BPE, ACC, n)
            for t in range(49):
                ky, kx = divmod(t, 7)
                ue.accelerator_memory_to_sram(src + ((h0 + ky) * Wp + w0 + kx) * C * _BPE, A, n)
                ue.accelerator_memory_to_sram(tiles + t * self.DW_TILE_EL * _BPE, B, n)
                ue.eltwise_mul_core(A, B, TMP, n)
                ue.eltwise_add_core(TMP, ACC, ACC, n)
            for h, w, cnt in segs[i:j + 1]:
                ue.sram_to_accelerator_memory(ACC + ((h - h0) * Wp + w - w0) * C * _BPE,
                                              self.DW[s] + (h * Wd + w) * C * _BPE, cnt * C)
                self._flops += 2 * 49 * cnt * C
            i = j + 1

    def emit_vision(self) -> None:
        # stem: [2048, 384] patches -> 256 channels -> LayerNorm into stage 0's bordered grid
        assert self.row_split(2048, 256)

        def stem(ue, ei):
            self.mm(ue, ei, 2048, 384, 256, self.PIX, self.STEM_W, self.STEM_OUT, C=self.STEM_B)
            for h, w, cnt in self._segs(32, 64, ei):
                self.ln_at(ue, ei, cnt, 256, self.STEM_OUT + (h * 64 + w) * 256 * _BPE,
                           self._px(0, self.XP[0][0], h, w), self.STEM_LN)
        self.region(stem)

        for s, depth in enumerate(ref.DEPTHS):
            H, Wd, C = STAGES[s]
            P = H * Wd
            if s:
                self._emit_downsample(s)
            for b in range(depth):
                L, src, dst = self.BLK[s][b], self.XP[s][b % 2], self.XP[s][(b + 1) % 2]

                def front(ue, ei, s=s, L=L, src=src, P=P, C=C):
                    self.depthwise(ue, ei, s, src, L["tiles"])
                    self.ln(ue, ei, P, C, self.DW[s], self.LNB[s], L["ln"])

                def fc1(ue, ei, s=s, L=L, P=P, C=C):
                    self.mm(ue, ei, P, C, 4 * C, self.LNB[s], L["fc1"][0], self.F1[s], C=L["fc1"][1], gelu=True)

                def fc2(ue, ei, s=s, L=L, P=P, C=C):
                    self.mm(ue, ei, P, 4 * C, C, self.F1[s], L["fc2"][0], self.F2[s], C=L["fc2"][1])

                def tail(ue, ei, s=s, src=src, dst=dst, H=H, Wd=Wd, C=C):
                    for h, w, cnt in self._segs(H, Wd, ei):
                        self.add_at(ue, self._px(s, src, h, w), self.F2[s] + (h * Wd + w) * C * _BPE,
                                    self._px(s, dst, h, w), cnt * C)
                        self._flops += cnt * C
                self.chain([(front, True), (fc1, self.row_split(P, 4 * C)), (fc2, self.row_split(P, C)), (tail, True)])

        # head: LayerNorm + 1x1 conv -> this frame's 32 tokens, written straight into the feature rows
        s = len(STAGES) - 1
        H, Wd, C = STAGES[s]
        src = self.XP[s][ref.DEPTHS[s] % 2]

        def head_ln(ue, ei):
            for h, w, cnt in self._segs(H, Wd, ei):
                self.ln_at(ue, ei, cnt, C, self._px(s, src, h, w), self.HLN + (h * Wd + w) * C * _BPE, self.HEAD_LN)
        self.chain([(head_ln, True),
                    (lambda ue, ei: self.mm(ue, ei, TOK, C, D, self.HLN, self.HEAD_W, self.TOKENS, C=self.HEAD_B),
                     self.row_split(TOK, D))])

    def _emit_downsample(self, s: int) -> None:
        """LayerNorm, then the 2x2/s2 conv as a patch matmul, into stage s's bordered grid."""
        H, Wd, C = STAGES[s]
        Hp, Wpv, Cp = STAGES[s - 1]
        src, Dn = self.XP[s - 1][ref.DEPTHS[s - 1] % 2], self.DOWN[s]

        def pre(ue, ei):
            # patch (i, j) = [x(2i, 2j) | x(2i, 2j+1) | x(2i+1, 2j) | x(2i+1, 2j+1)]: each source row
            # of a run lands as 2-pixel pieces, one per patch row
            for i, j, cnt in self._segs(H, Wd, ei):
                for dy in range(2):
                    lnb = self.DLN[s] + ((2 * i + dy) * Wpv + 2 * j) * Cp * _BPE
                    self.ln_at(ue, ei, 2 * cnt, Cp, self._px(s - 1, src, 2 * i + dy, 2 * j), lnb, Dn["ln"])
                    ue.accelerator_memory_to_sram(lnb, 0x00000, 2 * cnt * Cp)
                    ue.sram_to_accelerator_memory(0x00000, self.PATCH[s] + ((i * Wd + j) * 4 + dy * 2) * Cp * _BPE,
                                                  2 * cnt * Cp, stride_bytes_per_chunk=2 * Cp * _BPE,
                                                  stride_jump_bytes=4 * Cp * _BPE)

        def conv(ue, ei):
            self.mm(ue, ei, H * Wd, 4 * Cp, C, self.PATCH[s], Dn["w"], self.DOUT[s], C=Dn["b"])

        def place(ue, ei):
            for h, w, cnt in self._segs(H, Wd, ei):
                self.copy(ue, self.DOUT[s] + (h * Wd + w) * C * _BPE, self._px(s, self.XP[s][0], h, w), cnt * C)
        self.chain([(pre, True), (conv, self.row_split(H * Wd, C)), (place, True)])

    # ------------------------------------------------------------------
    # Temporal policies (both in every region) and the output heads
    # ------------------------------------------------------------------
    def emit_policies(self) -> None:
        TP, TB = self.TP, self.TB
        both = lambda fn: (lambda ue, ei: [fn(ue, ei, TP[name], TB[name], i) for i, name in enumerate(POLICIES)])
        ROT = 4                                        # second policy's column blocks start half a turn later

        def cond1(ue, ei):
            for i, name in enumerate(POLICIES):
                self.mm(ue, ei, T, ref.COND_K, 3 * D, self.COND_IN, TP[name]["c1_w"], TB[name]["ch"],
                        C=TP[name]["c1_b"], silu=True, rot=i * ROT)
            if ei == 0:                                # this frame's tokens join the LayerNorm copy of the history
                self.copy(ue, self.TOKENS, self.FEATS_LN + (T - TOK) * D * _BPE, TOK * D)
        self.region(cond1)

        def enter(ue, ei, W, B, i):
            self.mm(ue, ei, T, 3 * D, D, B["ch"], W["c2_w"], B["cond"], rot=i * ROT)
            self.ln(ue, ei, T, D, self.FEATS_LN, B["n0"], (W["mlp1"]["ln"][0], None))
            self.elt(ue, ei, T, D, B["n0"], self.KEEP, B["n1"], UE_MODE.ELTWISE_MUL)
            self.add(ue, ei, T, D, B["n1"], W["beta1"], B["xn"])
        self.region(both(enter))

        def res_tail(key):                             # fc (+GELU) and proj of a residual MLP: xn -> h2
            self.region(both(lambda ue, ei, W, B, i: self.mm(ue, ei, T, D, 2 * D, B["xn"], W[key]["fc"], B["h1"],
                                                             gelu=True, rot=i * ROT)))
            self.region(both(lambda ue, ei, W, B, i: self.mm(ue, ei, T, 2 * D, D, B["h1"], W[key]["proj"], B["h2"],
                                                             rot=i * ROT)))
        res_tail("mlp1")

        def mid(ue, ei, W, B, i):
            self.add(ue, ei, T, D, self.FEATS, B["h2"], B["x1"])
            self.ln(ue, ei, T, D, B["x1"], B["xn"], W["mlp2"]["ln"])
        self.region(both(mid))
        res_tail("mlp2")

        def embed(ue, ei, W, B, i):
            self.add(ue, ei, T, D, B["x1"], B["h2"], B["x2"])
            self.add(ue, ei, T, D, B["x2"], W["pos"], B["x3"])
            self.add(ue, ei, T, D, B["x3"], B["cond"], B["x"])
            self.ln(ue, ei, T, D, B["x"], B["xn"], W["layers"][0]["ln1"])
        self.region(both(embed))

        units = [(name, h) for name in POLICIES for h in range(NH)]
        for li in range(4):
            def qkv(ue, ei, W, B, i, li=li):
                for nm in "qkv":
                    w, b = W["layers"][li][nm]
                    self.mm(ue, ei, T, D, D, B["xn"], w, B[nm], C=b, rot=i * ROT)
            self.region(both(qkv))

            def qk_norm(ue, ei, W, B, i, li=li):       # every (token, head) row of q and k is one 64-wide row
                self.ln(ue, ei, T * NH, HD, B["q"], B["qn"], W["layers"][li]["qn"])
                self.ln(ue, ei, T * NH, HD, B["k"], B["kn"], W["layers"][li]["kn"])
            self.region(both(qk_norm))

            def att(ue, ei):
                u0, n = self._split(len(units), ei)
                for name, h in units[u0:u0 + n]:
                    B = TB[name]
                    self.gather_head(ue, B["qn"], D, h, T, self.HQ[ei])
                    self.gather_head(ue, B["kn"], D, h, T, self.HK[ei])
                    self.gather_head(ue, B["v"], D, h, T, self.HV[ei])
                    self.attention(ue, ei)
                    self.scatter_head(ue, self.HO[ei], B["att"], D, h, T)
            self.region(att)

            self.region(both(lambda ue, ei, W, B, i, li=li: self.mm(
                ue, ei, T, D, D, B["att"], W["layers"][li]["o"][0], B["o"], C=W["layers"][li]["o"][1], rot=i * ROT)))

            def after_att(ue, ei, W, B, i, li=li):
                self.add(ue, ei, T, D, B["x"], B["o"], B["x1"])
                self.ln(ue, ei, T, D, B["x1"], B["xn"], W["layers"][li]["ln2"])
            self.region(both(after_att))

            self.region(both(lambda ue, ei, W, B, i, li=li: self.mm(
                ue, ei, T, D, 2 * D, B["xn"], W["layers"][li]["fc"][0], B["h1"], C=W["layers"][li]["fc"][1],
                gelu=True, rot=i * ROT)))
            self.region(both(lambda ue, ei, W, B, i, li=li: self.mm(
                ue, ei, T, 2 * D, D, B["h1"], W["layers"][li]["proj"][0], B["h2"], C=W["layers"][li]["proj"][1],
                rot=i * ROT)))

            def after_mlp(ue, ei, W, B, i, li=li):
                self.add(ue, ei, T, D, B["x1"], B["h2"], B["x"])
                if li + 1 < 4:
                    self.ln(ue, ei, T, D, B["x"], B["xn"], W["layers"][li + 1]["ln1"])
            self.region(both(after_mlp))

        # output heads: six independent one-row chains, one per engine in turn
        def res1(ue, ei, x, W, S):                     # y = x + proj(gelu(fc(LayerNorm(x))))
            self.ln_at(ue, ei, 1, D, x, S["n"], W["ln"])
            self.mm1(ue, D, 2 * D, S["n"], W["fc"], S["h1"], gelu=True)
            self.mm1(ue, 2 * D, D, S["h1"], W["proj"], S["h2"])
            ue.eltwise_core_dram(M=1, N=D, dram_a=x, dram_b=S["h2"], dram_out=S["y"], mode=UE_MODE.ELTWISE_ADD)
            return S["y"]

        def point(ue, ei):
            W, S = self.PT, self.PTB
            ue.eltwise_core_dram(M=TOK, N=D, dram_a=self.TOKENS, dram_b=None, dram_out=self.PM,
                                 mode=UE_MODE.MUL_BROADCAST, scalar=1.0 / TOK)
            m = TOK // 2
            while m >= 1:                              # rows 0..m-1 += rows m..2m-1, down to one row
                ue.eltwise_core_dram(M=m, N=D, dram_a=self.PM, dram_b=self.PM + m * D * _BPE, dram_out=self.PM,
                                     mode=UE_MODE.ELTWISE_ADD)
                m //= 2
            x = res1(ue, ei, res1(ue, ei, self.PM, W["mlp1"], S["mlp1"]), W["mlp2"], S["mlp2"])
            self.mm1(ue, D, self.PT_N, x, W["final_w"], S["final"], C=W["final_b"])
            self.mm1(ue, D, 64, res1(ue, ei, x, W["pose_mlp"], S["pose_mlp"]), W["pose_w"], S["pose"], C=W["pose_b"])

        def temporal_head(name, k):
            def run(ue, ei):
                W, S = TP[name]["heads"][k], self.HB[name][k]
                last = TB[name]["x"] + (T - 1) * D * _BPE
                self.mm1(ue, D, W["n"], res1(ue, ei, last, W["mlp"], S["mlp"]), W["w"], S["out"], C=W["b"])
            return run
        chains = [temporal_head(name, k) for name in POLICIES for k in TEMPORAL_HEADS[name]] + [point]

        def heads(ue, ei):
            for j, run in enumerate(chains):
                if j % self.NE == ei:
                    run(ue, ei)
        self.region(heads)

    # ------------------------------------------------------------------
    # Compile / run
    # ------------------------------------------------------------------
    def emit_step(self, stop_after: str | None = None) -> None:
        self.emit_vision()
        if stop_after != "vision":
            self.emit_policies()

    def compile_step(self, stop_after: str | None = None) -> int:
        """stop_after (profiling): "vision" -> HALT after the tokens."""
        self._flops = 0
        self.start_capture()
        self._pbi_M_reg = self.alloc_isa_reg()
        if self.sched is not None:
            self.sched.begin_program()
        self.emit_step(stop_after)
        if self.sched is not None:
            self.worker_progs = self.sched.finalize()
            limit = _hex(self.port_cfg, "worker_arena_stride") - _hex(self.port_cfg, "worker_program_offset")
            for w in self.sched.workers:
                assert w.get_program_dram_usage() <= limit, "a worker program overruns its arena"
        self.stop_capture()
        self.generate_instruction_halt()
        self.last_num_instructions = self.capture_count
        prog_addr = self.get_program_dram_addr()
        size = self._write_program(prog_addr)
        self.allocate_program_dram(size)
        self.clear_capture_buffer()
        if self.sched is not None:
            assert self.get_program_dram_addr() <= _hex(self.port_cfg, "worker_arena_base"), \
                "the primary program runs into the worker arenas"
        return prog_addr

    def reset_compile_state(self) -> None:
        """Before compiling another program in the same process (--profile)."""
        self.reset_isa_reg_counter()
        self.reset_inst_ptr_counter()
        self._pbi_M_reg = None
        if self.sched is not None:
            for w in self.sched.workers:
                w._pbi_M_reg = None

    def write_inputs(self, inp: dict) -> None:
        """inp: springbok_cpu_reference.device_inputs(...)[0]."""
        hist_rows = T - TOK
        self._write_bf16(self.PIX, inp["pix"])
        self._write_bf16(self.FEATS, inp["hist"])
        self._write_bf16(self.FEATS_LN, inp["hist_ln"])
        self._write_bf16(self.KEEP, inp["keep"][:, None].expand(T, D))
        self._write_bf16(self.COND_IN, inp["cond"])
        assert inp["hist"].shape == (hist_rows, D) and inp["pix"].shape == (2048, 384)
        z = torch.zeros(2048)
        for addr in self.LN_ZEROS:
            self._write_bf16(addr, z)

    def execute(self, program_addr: int, timeout: float = 120.0) -> None:
        t0 = time.perf_counter()
        if self.sched is not None:
            self.sched.start_workers(self.worker_progs)
        self.start_execute_from_dram(program_addr)
        self.wait_queue(timeout)
        self.last_wall_seconds = time.perf_counter() - t0
        self.last_device_seconds = self.report_latency_in_us() / 1e6
        if self.sched is not None:
            for w in self.sched.workers:
                w.wait_queue(timeout)

    def read_tokens(self) -> torch.Tensor:
        return self._read_bf16(self.TOKENS, TOK, D)

    def read_heads(self) -> dict:
        """Every output head as the ONNX names it (1-D float32)."""
        out = {}
        flat = self._read_bf16(self.PTB["final"], 1, self.PT_N)[0]
        o = 0
        for k in POINT_HEADS:
            out[k] = flat[o:o + HEAD_WIDTH[k]]
            o += HEAD_WIDTH[k]
        out["pose"] = self._read_bf16(self.PTB["pose"], 1, 64)[0, :HEAD_WIDTH["pose"]]
        for name in POLICIES:
            for k in TEMPORAL_HEADS[name]:
                out[k] = self._read_bf16(self.HB[name][k]["out"], 1, self.TP[name]["heads"][k]["n"])[0, :HEAD_WIDTH[k]]
        return out


# ---------------------------------------------------------------------------
# Bring-up shared by the test and a policy process
# ---------------------------------------------------------------------------

def bring_up(dev: str, engines: str | int, from_bin: bool = False):
    """Device init in the one order that is safe, then weights + activations.
    from_bin False: weights from springbok_weights.bin (the caller compiles next).
    from_bin True: everything from springbok_bin/params.bin + programs_e<N>/.
    Returns (engine, program address or None)."""
    port_cfg = load_port_config()
    meta = read_params_meta() if from_bin else None
    set_dma_device(dev)
    user_dma_core.configure_clock_from_hardware()
    _original_print(user_dma_core.hardware_info_summary())
    cores = user_dma_core.ANDROMEDA_CORE_COUNT or 1
    n = cores if engines == "max" else int(engines)
    assert 1 <= n <= cores, f"engines = {n}: the board has {cores}"
    ue = SpringbokEngine(port_cfg, num_engines=n)
    ue.software_reset()                 # before any weight is in DRAM: its self-test writes at the DRAM start
    if ue.sched is not None:
        ue.sched.preclear_flags()
    if from_bin:
        ue.weight_init(None)
        assert ue.params_end - ue._params_dram_base == meta["size"], "params.bin does not match this layout"
        ue.load_params(meta)
        ue.tensor_init()
        return ue, ue.load_programs()
    ue.weight_init(WeightFile(os.path.join(SCRIPT_DIR, port_cfg["weights_bin"])))
    ue.tensor_init()
    return ue, None


def run_step(ue: SpringbokEngine, prog_addr: int, new_img, desire, traffic_convention, action_t, state,
             timeout: float = 120.0):
    """One model step on the board with the host's queues: (outputs [1, 18452], next state)."""
    inp, img_q, desire_q = ref.device_inputs(new_img, desire, traffic_convention, action_t, state)
    ue.write_inputs(inp)
    ue.execute(prog_addr, timeout)
    return ref.finish_step(ue.read_heads(), ue.read_tokens(), state, img_q, desire_q)


class SpringbokDriver:
    """One loaded board: step() is a whole 20 Hz model step, queues kept here."""

    def __init__(self, ue: SpringbokEngine, prog_addr: int):
        self.ue, self.prog_addr = ue, prog_addr
        self.reset()

    def reset(self) -> None:
        self.state = {"state_img_q": torch.zeros(2, 5, 6, 128, 256, dtype=torch.uint8),
                      "state_desire_q": torch.zeros(132, 1, 8),
                      "state_feat_q": torch.zeros(128, 1, TOK * D)}

    def step(self, new_img, desire, traffic_convention, action_t, timeout: float = 30.0) -> np.ndarray:
        """new_img uint8 [2, 6, 128, 256], desire [8], traffic_convention [1, 2], action_t [1, 2]
        -> outputs [1, 18452] float32 (the ONNX `outputs` layout, see OUTPUT_SLICES)."""
        args = [torch.as_tensor(np.asarray(v)) for v in (new_img, desire, traffic_convention, action_t)]
        outputs, self.state = run_step(self.ue, self.prog_addr, args[0], args[1].float(), args[2].float(),
                                       args[3].float(), self.state, timeout)
        return outputs.numpy()

    @property
    def last_device_seconds(self) -> float:
        return self.ue.last_device_seconds


def open_driver(dev: str = "xdma0", engines: str | int = "max") -> SpringbokDriver:
    """Load the board from springbok_bin/ (params.bin + programs, no compile) and return a ready driver."""
    global _SILENT_MODE
    _SILENT_MODE = True
    ue, prog_addr = bring_up(dev, engines, from_bin=True)
    return SpringbokDriver(ue, prog_addr)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def load_case(args, port_cfg: dict) -> dict:
    """The step under test and its host reference (engine arithmetic), cached in springbok_bin/."""
    path = os.path.join(BIN_DIR, f"case_seed{args.seed}_warm{args.warm}.npz")
    if os.path.exists(path):
        _original_print(f"[reference] {os.path.relpath(path, SCRIPT_DIR)}")
        return dict(np.load(path))
    from springbok_matmul_staged import make_case
    onnx = os.path.join(SCRIPT_DIR, port_cfg["onnx"])
    _original_print(f"[reference] running the host reference ({args.warm} warm-up step(s) + 1) from {os.path.basename(onnx)}")
    case = make_case(onnx, args.seed, args.warm)
    np.savez(path, **case)
    return case


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Springbok on the accelerator: correctness per output + timing.")
    ap.add_argument("--dev", default="xdma0")
    ap.add_argument("--engines", default="max", help="engines to run on: a number, or max for every engine on the board")
    ap.add_argument("--runs", type=int, default=3, help="timed runs after the first")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random test frames")
    ap.add_argument("--warm", type=int, default=0,
                    help="reference steps run first to fill the queues (0: the first step after start-up, "
                         "8 history frames still empty; 32 fills them all)")
    ap.add_argument("--profile", action="store_true", help="time vision and the policies separately")
    ap.add_argument("--min-snr", type=float, default=20.0,
                    help="pass mark in dB vs the host reference, for the tokens and for plan / action")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                    help="skip the weights file and the compile: load springbok_bin/params.bin + programs")
    args = ap.parse_args()
    if args.run_from_bin and args.profile:
        ap.error("--profile always compiles; it cannot be combined with --run-from-bin")

    port_cfg = load_port_config()
    case = load_case(args, port_cfg)
    step_in = [torch.from_numpy(case[k]) for k in ("new_img", "desire", "traffic_convention", "action_t")]
    state = {k[3:]: torch.from_numpy(v) for k, v in case.items() if k.startswith("in.")}
    want = torch.from_numpy(case["outputs"])

    global _SILENT_MODE
    _SILENT_MODE = True
    t0 = time.perf_counter()
    ue, prog_addr = bring_up(args.dev, args.engines, from_bin=args.run_from_bin)
    engines = ue.NE
    t1 = time.perf_counter()
    _original_print(f"  Weights+tensors: {t1 - t0:.2f}s  (params {ue.get_params_dram_usage() / 1024**2:.1f} MB, "
                    f"tensors {ue.get_tensor_dram_usage() / 1024**2:.1f} MB)")
    clk_hz = user_dma_core.CORE_CLOCK_FREQ_HZ
    peak = clk_hz * 128 / 1e9 * engines if clk_hz else None
    inp = ref.device_inputs(*step_in, state)[0]

    if args.profile:
        _original_print(f"  [profile] {engines} engine(s), peak {peak:.1f} GFLOPS")
        _original_print(f"  {'stage':10s} {'ms':>8s} {'GFLOP':>8s} {'GFLOPS':>8s} {'of peak':>8s}")
        prev_t, prev_f = 0.0, 0
        for stage in ("vision", None):
            ue.reset_compile_state()
            pa = ue.compile_step(stop_after=stage)
            times = []
            for _ in range(max(2, args.runs)):
                ue.write_inputs(inp)
                ue.execute(pa)
                times.append(ue.last_device_seconds)
            t, f = float(np.median(times[1:])) * 1e3, ue._flops
            dt, gf = max(t - prev_t, 1e-6), (f - prev_f) / 1e9
            _original_print(f"  {stage or 'policies':10s} {dt:8.1f} {gf:8.2f} {gf / (dt / 1e3):8.1f} "
                            f"{100 * gf / (dt / 1e3) / peak:7.0f}%")
            prev_t, prev_f = t, f
        gf = prev_f / 1e9
        _original_print(f"  {'TOTAL':10s} {prev_t:8.1f} {gf:8.2f} {gf / (prev_t / 1e3):8.1f} "
                        f"{100 * gf / (prev_t / 1e3) / peak:7.0f}%")
        return

    if prog_addr is None:
        prog_addr = ue.compile_step()
        t2 = time.perf_counter()
        _original_print(f"  Compile: {t2 - t1:.2f}s  ({ue.last_num_instructions:,} primary instructions, "
                        f"{ue.get_program_dram_usage() / 1024**2:.1f} MB; {engines} engine(s))")
        ue.dump_bins(prog_addr)
    else:
        _original_print(f"  Loaded from bins: {ue.last_num_instructions:,} primary instructions; {engines} engine(s)")

    wall, dev = [], []
    for _ in range(1 + args.runs):
        got, _next = run_step(ue, prog_addr, *step_in, state)
        wall.append(ue.last_wall_seconds)
        dev.append(ue.last_device_seconds)
    hw_s = float(np.median(dev[1:]) if len(dev) > 1 else dev[0])
    _original_print(f"  Step (device): first {dev[0] * 1e3:.1f} ms, steady {hw_s * 1e3:.1f} ms "
                    f"(host wall {np.median(wall[1:] or wall) * 1e3:.1f} ms)")

    _original_print(f"\n  {'output':24s} {'width':>6s} {'SNR dB':>8s} {'cos':>8s}   (vs the host reference, engine arithmetic)")
    snr = {}
    for k, (a, b) in ref.OUTPUT_SLICES.items():
        if k == "pad":
            continue
        s, c = ref.snr_db(want[0, a:b], got[0, a:b]), ref.cos_sim(want[0, a:b], got[0, a:b])
        snr[k] = s
        bad = "" if np.isfinite(s) else "   <-- not finite"
        _original_print(f"  {k:24s} {b - a:6d} {s:8.1f} {c:8.4f}{bad}")
    finite = bool(torch.isfinite(got).all())
    a0, a1 = ref.OUTPUT_SLICES["action"]
    np.set_printoptions(precision=4, suppress=True, linewidth=150)
    _original_print(f"\n  action (lat, long accel mean + std), reference | board: "
                    f"{want[0, a0:a1].numpy()}  |  {got[0, a0:a1].numpy()}")

    gate = {k: snr[k] for k in ("hidden_state", "plan", "action")}
    worst = min(gate.values()) if all(np.isfinite(v) for v in gate.values()) else float("nan")
    ok = finite and np.isfinite(worst) and worst >= args.min_snr
    gflop = ue._flops / 1e9
    gflops = gflop / hw_s if hw_s > 0 else None
    pct = 100.0 * gflops / peak if (gflops and peak) else None
    _original_print(f"\n  {hw_s * 1e3:.1f} ms per step on {engines} engine(s): {gflop:.2f} GFLOP executed, "
                    f"{gflops:.1f} GFLOPS" + (f" = {pct:.0f}% of peak ({peak:.1f})" if pct is not None else ""))
    _original_print(f"  {'PASS' if ok else 'FAIL'}: tokens {gate['hidden_state']:.1f} dB, plan {gate['plan']:.1f} dB, "
                    f"action {gate['action']:.1f} dB (pass mark {args.min_snr:.0f} dB)")
    results = {
        "pass": ok, "outputs_finite": finite, "output_snr_db": snr, "hw_ms": hw_s * 1e3, "engines": engines,
        "peak_gflops": peak,
        "input": f"random frames seed {args.seed}, {args.warm} warm-up step(s): new_img uint8 [2, 6, 128, 256] + "
                 "desire[8] + traffic_convention[2] + action_t[2] + queues",
        "output": f"outputs [1, {want.shape[1]}], finite={finite}, worst gated output {worst:.1f} dB vs host reference",
        "stages": [{"name": "springbok (vision + point + 2 temporal policies, one program)", "hw_s": hw_s,
                    "gflop": gflop, "gflops": gflops, "pct_peak": pct}],
        "total_hw_s": hw_s, "total_gflop": gflop, "avg_gflops": gflops, "avg_pct_peak": pct,
        "hw_runs": len(dev), "first_hw_s": float(dev[0]),
        "dram_weight_regions": [[int(ue._params_dram_base), int(ue.params_end)]]}
    _original_print("TEST_RESULT:" + json.dumps(results))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
