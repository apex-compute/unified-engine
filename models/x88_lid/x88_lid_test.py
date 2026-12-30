#!/usr/bin/env python3
"""pi0.5 x88 lid policy on the Unified Engine (FPGA path).

Two 640x480 camera frames + 6 joint values -> 50 actions. One decision is ONE captured program:

    vision tower (8 layers, both cameras stacked: 2 x 64 patches = 128 rows) -> projection
    -> 167-row prefix (64 + 64 image rows, up to 39 prompt rows)
    -> language model (6 layers; the last one only makes K / V)
    -> 2 flow steps of the 6-layer action expert (50 rows) -> actions

The host does only what the hand-off gives to the host: image resize / patch cut, the prompt's
token rows, the noise, the per-decision masks and action positions, action un-normalisation.

Multi-engine (--engines N): every engine runs its own stream between barriers.
  * matmuls: an (r row groups) x (c column groups) grid with r * c = N. Columns go in 64-lane
    blocks; c is the largest divisor of N that also divides the block count, so every engine gets
    the same share (1152 = 18 blocks on 8 engines -> 4 row groups x 2 column groups).
  * attention: the language model and the expert have ONE key / value head, so the engines split
    the QUERY rows of each head and all read the same K / V. The tower splits (camera, head).
  * norms / residual adds / gate*up / RoPE: split over rows.

Usage (conda env apex-compute):
    python models/x88_lid/x88_lid_test.py --dev xdma0 --engines 1
    python models/x88_lid/x88_lid_test.py --dev xdma0 --engines max
    python models/x88_lid/x88_lid_test.py --dev xdma0 --engines max --profile
    python models/x88_lid/x88_lid_test.py --dev xdma0 --engines max --run-from-bin

Every compiling run dumps x88_lid_bin/ (params.bin once, programs per engine count). --run-from-bin
loads those instead of the weights file and the compiler; a policy server uses the same path:

    from x88_lid_test import open_policy
    policy = open_policy(dev="xdma0", engines="max")            # needs x88_lid_bin/ only
    actions = policy.decide(top_rgb, wrist_rgb, state)          # (50, 6) numpy, degrees / gripper
"""
import builtins
import hashlib
import json
import math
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

import user_dma_core
from user_dma_core import UE_MODE, UnifiedEngine, set_dma_device

import x88_lid_cpu_reference as ref

_BPE = 2
NEG_INF = float("-inf")
HD = ref.HEAD_DIM            # 256: language model and action expert
VHD = ref.VIS_HEAD_DIM       # 72: vision tower
VHP = 128                    # the 128-lane slot a tower head sits in
NORM_EPS = ref.NORM_EPS
SOFTMAX_EPS = 1e-10

BIN_DIR = os.path.join(SCRIPT_DIR, "x88_lid_bin")


def source_stamp() -> str:
    """Hash of everything that decides the DRAM layout and the program: a bin made by older
    code is never loaded against a newer layout."""
    h = hashlib.sha1()
    for name in ("x88_lid_test.py", "x88_lid_cpu_reference.py", "x88_lid_config.json"):
        with open(os.path.join(SCRIPT_DIR, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def read_params_meta() -> dict:
    """x88_lid_bin/params.json, or a clear error when the bins are missing or stale."""
    path = os.path.join(BIN_DIR, "params.json")
    if not os.path.exists(path) or not os.path.exists(os.path.join(BIN_DIR, "params.bin")):
        raise FileNotFoundError(f"{BIN_DIR}: no params bin; run x88_lid_test.py once without --run-from-bin")
    with open(path) as f:
        meta = json.load(f)
    if meta.get("stamp") != source_stamp():
        raise RuntimeError(f"{BIN_DIR}: bins were made by different source; run x88_lid_test.py once "
                           "without --run-from-bin")
    return meta


def _hex(cfg: dict, key: str) -> int:
    return int(cfg["dram_layout"][key], 16)


class X88LidEngine(UnifiedEngine):
    """Compiler + runtime for one decision (this object is engine 0)."""

    DMA_CHUNK_BYTES = 1 * 1024 * 1024
    STAGES = ("vision", "prefix", "denoise")

    def __init__(self, port_cfg: dict, model_cfg: dict, num_engines: int = 1):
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
        v, lm, ae, tok = model_cfg["vision"], model_cfg["lm"], model_cfg["expert"], model_cfg["tokens"]
        assert lm["head_dim"] == ae["head_dim"] == HD and v["head_dim"] == VHD
        assert lm["kv_heads"] == ae["kv_heads"] == 1
        # vision
        self.NCAM = len(model_cfg["cameras"])
        self.VP = v["patches"]                           # rows per camera (64)
        self.VROWS = self.NCAM * self.VP                 # both cameras stacked (128)
        self.VD, self.VH, self.VL = v["hidden"], v["heads"], v["num_layers"]
        self.VM = v["mlp"][0]
        assert all(m == self.VM for m in v["mlp"]) and self.VH * VHD == self.VD and self.VP == 64
        self.VQW = self.VH * VHP                         # q / k / v width with every head in a 128-lane slot (2048)
        self.PATCH_REAL = 3 * v["patch"] * v["patch"]    # 588
        self.PATCH_K = -(-self.PATCH_REAL // 64) * 64    # 640
        # language model
        self.LD, self.LL = lm["hidden"], lm["num_layers"]
        self.LQ = lm["query_heads"][0]
        self.LMLP = lm["mlp"][0]
        assert all(h == self.LQ for h in lm["query_heads"]) and all(m == self.LMLP for m in lm["mlp"])
        assert v["out"] == self.LD
        self.MAXP = len(tok["head"]) + 6 * 4 + len(tok["tail"])   # longest prompt: six 3-digit bins (39)
        self.TP = self.VROWS + self.MAXP                 # prefix rows the program always runs (167)
        self.KS_P = -(-self.TP // 64) * 64               # prefix key rows, padded (192)
        # action expert
        self.ED, self.EQ, self.EL = ae["hidden"], ae["query_heads"], ae["num_layers"]
        self.EMLP = ae["mlp"][0]
        assert all(m == self.EMLP for m in ae["mlp"]) and self.EL == self.LL
        self.A = model_cfg["chunk"]
        self.AD, self.ADP = model_cfg["action_dim"], 64  # action width and its padded width
        self.STEPS = model_cfg["flow_steps"]
        self.KS_E = -(-(self.TP + self.A) // 64) * 64    # expert key rows: prefix + own, padded (256)
        for name, n in (("vision hidden", self.VD), ("vision mlp", self.VM), ("lm hidden", self.LD),
                        ("lm mlp", self.LMLP), ("expert hidden", self.ED), ("expert mlp", self.EMLP)):
            assert n % 64 == 0, f"{name} = {n} is not a 64-multiple"
        self._flops = 0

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

    def dump_bins(self, prog_addr: int, model: "ref.X88LidReference") -> None:
        """After a compile: the weights, this engine count's programs, and the constants the
        kernels placed in DRAM while compiling (primary: past the weights; workers: their arenas)."""
        d = self._prog_dir()
        os.makedirs(d, exist_ok=True)
        base, stamp = self._params_dram_base, source_stamp()
        self._dma_dump(base, self.params_end - base, os.path.join(BIN_DIR, "params.bin"))
        with open(os.path.join(BIN_DIR, "params.json"), "w") as f:
            json.dump({"stamp": stamp, "size": self.params_end - base, "param_sizes": self._param_sizes,
                       "model_cfg": model.cfg, "stats": model.io.stats_json}, f)
        torch.save(model.io.embed.clone(), os.path.join(BIN_DIR, "token_rows.pt"))     # the host's 23 rows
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
        """params.bin -> DRAM, in place of weight_init. meta: read_params_meta()."""
        self._dma_load(self._params_dram_base, os.path.join(BIN_DIR, "params.bin"), meta["size"])
        self.weight_init(None)                           # the same allocations, nothing written
        assert self.params_end - self._params_dram_base == meta["size"], "params.bin does not match this layout"

    def load_programs(self) -> int:
        """This engine count's programs -> DRAM, in place of compile_decision. Call after tensor_init."""
        d = self._prog_dir()
        mp = os.path.join(d, "meta.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"{d}: no programs for {self.NE} engine(s); run x88_lid_test.py "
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
    # Weights (bf16, padded to the device's lane multiples)
    # ------------------------------------------------------------------
    @staticmethod
    def _pad(t: torch.Tensor, rows: int | None = None, cols: int | None = None) -> torch.Tensor:
        """Zero-pad a weight [N, K] (or a vector [N]) to rows x cols."""
        if t.dim() == 1:
            out = torch.zeros(rows if rows is not None else t.shape[0])
            out[:t.shape[0]] = t
            return out
        out = torch.zeros(rows if rows is not None else t.shape[0], cols if cols is not None else t.shape[1])
        out[:t.shape[0], :t.shape[1]] = t
        return out

    def _head_rows(self, t: torch.Tensor) -> torch.Tensor:
        """Tower q / k / v weight [1152, K] or bias [1152]: each head's 72 outputs -> a 128-lane slot."""
        shape = (self.VH, VHD) + tuple(t.shape[1:])
        out = torch.zeros((self.VH, VHP) + tuple(t.shape[1:]))
        out[:, :VHD] = t.reshape(shape)
        return out.reshape((self.VQW,) + tuple(t.shape[1:]))

    def _head_cols(self, t: torch.Tensor) -> torch.Tensor:
        """Tower output projection [N, 1152]: its 72 inputs per head -> a 128-lane slot (zero columns)."""
        out = torch.zeros(t.shape[0], self.VH, VHP)
        out[:, :, :VHD] = t.reshape(t.shape[0], self.VH, VHD)
        return out.reshape(t.shape[0], self.VQW)

    def weight_init(self, model: "ref.X88LidReference | None") -> None:
        """model None: walk the same allocations without writing (the weights came from params.bin)."""
        if model is None:
            sizes = self._param_sizes
            it = iter(sizes)
            P = lambda t=None: self.allocate_params_dram(next(it) * _BPE, align_bytes=128)
            w = None
        else:
            self._param_sizes = sizes = []

            def P(t):
                sizes.append(t.numel())
                return self._alloc_param(t)
            w = model.w
        pad = self._pad
        ED, STEPS = self.ED, self.STEPS

        def W(fn):
            """A weight tensor, or nothing when only the addresses are wanted."""
            return None if w is None else fn()

        self.IDENTITY = P(W(lambda: torch.eye(64)))
        self.LN_INV = P(W(lambda: torch.full((self.VD,), 1.0 / self.VD)))

        # ---- vision tower
        self.PATCH_W = P(W(lambda: pad(w["patch.weight"].flatten(1), cols=self.PATCH_K)))
        self.PATCH_B = P(W(lambda: w["patch.bias"]))
        self.VTAB = P(W(lambda: w["pos"].repeat(self.NCAM, 1)))          # the same table for each camera
        lin = lambda name: (P(W(lambda: w[name + ".weight"])), P(W(lambda: w[name + ".bias"])))
        hr = lambda name: (P(W(lambda: self._head_rows(w[name + ".weight"]))),
                           P(W(lambda: self._head_rows(w[name + ".bias"]))))
        self.VIS = []
        for i in range(self.VL):
            p = f"tower.{i}."
            self.VIS.append({
                "ln1": lin(p + "ln1"), "ln2": lin(p + "ln2"),
                "q": hr(p + "q"), "k": hr(p + "k"), "v": hr(p + "v"),
                "o": (P(W(lambda: self._head_cols(w[p + "o.weight"]))), P(W(lambda: w[p + "o.bias"]))),
                "fc1": lin(p + "fc1"), "fc2": lin(p + "fc2")})
        self.POST_LN = lin("post_ln")
        self.PROJ = lin("proj")

        # ---- language model: the norm weight is stored as an offset from 1
        self.LMW = []
        for i in range(self.LL):
            p = f"lm.{i}."
            L = {"g1": P(W(lambda: 1 + w[p + "n1.weight"])),
                 "k": P(W(lambda: w[p + "k.weight"])), "v": P(W(lambda: w[p + "v.weight"]))}
            if i < self.LL - 1:
                L.update({"q": P(W(lambda: w[p + "q.weight"])), "o": P(W(lambda: w[p + "o.weight"])),
                          "g2": P(W(lambda: 1 + w[p + "n2.weight"])),
                          "gate": P(W(lambda: w[p + "gate.weight"])), "up": P(W(lambda: w[p + "up.weight"])),
                          "down": P(W(lambda: w[p + "down.weight"]))})
            self.LMW.append(L)

        # ---- action expert. The time embedding is the same for every action row, so each norm's
        # scale / shift / gate is a constant per flow step:
        #   scale  -> the norm weight (1 + scale)
        #   shift  -> the bias of every matmul that reads the norm (W @ shift)
        #   gate   -> the rows of the output projection / MLP down projection of that branch
        conds = [None] * STEPS if w is None else [model.cond(1.0 - s / STEPS) for s in range(STEPS)]
        nc = lambda name, s: model.norm_consts(name, conds[s])           # (scale, shift, gate)
        self.AEW = []
        for i in range(self.EL):
            p = f"expert.{i}."
            L = {n: P(W(lambda: w[p + n + ".weight"])) for n in ("q", "k", "v", "gate", "up")}
            for s in range(STEPS):
                c1 = W(lambda: nc(p + "n1", s))
                c2 = W(lambda: nc(p + "n2", s))
                L[s] = {
                    "g1": P(W(lambda: 1 + c1[0])),
                    "qb": P(W(lambda: w[p + "q.weight"] @ c1[1])),
                    "kb": P(W(lambda: w[p + "k.weight"] @ c1[1])),
                    "vb": P(W(lambda: w[p + "v.weight"] @ c1[1])),
                    "o": P(W(lambda: w[p + "o.weight"] * c1[2][:, None])),
                    "g2": P(W(lambda: 1 + c2[0])),
                    "gateb": P(W(lambda: w[p + "gate.weight"] @ c2[1])),
                    "upb": P(W(lambda: w[p + "up.weight"] @ c2[1])),
                    "down": P(W(lambda: w[p + "down.weight"] * c2[2][:, None]))}
            self.AEW.append(L)
        self.AIN_W = P(W(lambda: pad(w["action_in.weight"], cols=self.ADP)))
        self.AIN_B = P(W(lambda: w["action_in.bias"]))
        # x <- x - v / steps: the -1 / steps rides in the output projection (a power of two here)
        dt = -1.0 / STEPS
        self.AOUT_W = P(W(lambda: pad(w["action_out.weight"] * dt, rows=self.ADP)))
        self.FIN = []
        for s in range(STEPS):
            cf = W(lambda: nc("expert_norm", s))
            self.FIN.append({"g": P(W(lambda: 1 + cf[0])),
                             "b": P(W(lambda: pad((w["action_out.weight"] @ cf[1] + w["action_out.bias"]) * dt,
                                                  rows=self.ADP)))})

        # ---- constant tables
        self.ROPE_PRE = P(W(lambda: ref.rope_table(torch.arange(self.KS_P))))          # row = prefix position
        self.VBIAS = P(W(lambda: torch.zeros(self.VP, 64)))                             # the tower masks nothing
        self.params_end = self.get_params_dram_addr()
        assert self.params_end <= self._tensor_dram_base, "weights run into the tensor arena"

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------
    def tensor_init(self) -> None:
        Tz, NE = self._alloc_tensor, self.NE
        VR, VD, TP, LD, A, ED = self.VROWS, self.VD, self.TP, self.LD, self.A, self.ED
        lqw, eqw = self.LQ * HD, self.EQ * HD                                            # 1024, 2048
        # host inputs
        self.PIX = Tz(VR * self.PATCH_K)
        self.X = [Tz(A * self.ADP) for _ in range(self.STEPS + 1)]                       # X[0] = noise
        self.PBIAS = Tz(TP * self.KS_P)                  # prefix: -inf on the unused prompt rows
        self.SBIAS = Tz(A * self.KS_E)                   # expert: -inf on those and on the pad rows
        self.ROPE_ACT = Tz(A * 2 * HD)                   # action positions follow the real prefix length
        # vision
        for name in ("VPE", "VX0", "VXN", "VO", "VX1", "VF2", "VX2", "VPOST"):
            setattr(self, name, Tz(VR * VD))
        for name in ("VQ", "VK", "VV", "VATT"):
            setattr(self, name, Tz(VR * self.VQW))
        self.VF1 = Tz(VR * self.VM)
        self.LN_ZEROS = [Tz(VD) for _ in range(NE)]
        # prefix
        for name in ("PX0", "PXN", "PO", "PX1", "PX2", "PD"):
            setattr(self, name, Tz(TP * LD))
        self.PQ, self.PATT = Tz(TP * lqw), Tz(TP * lqw)
        for name in ("PG", "PU", "PGU"):
            setattr(self, name, Tz(TP * self.LMLP))
        # per layer K (after RoPE) / V, one head: rows 0..TP-1 from the language model, rows
        # TP..TP+A-1 written by the expert layer of the same index in every flow step
        self.KC = [Tz(self.KS_E * HD) for _ in range(self.LL)]
        self.VC = [Tz(self.KS_E * HD) for _ in range(self.LL)]
        # denoise
        for name in ("EH0", "EN", "EO", "E1", "E2", "EDN", "FN"):
            setattr(self, name, Tz(A * ED))
        self.EQB, self.EATT = Tz(A * eqw), Tz(A * eqw)
        for name in ("EG", "EU", "EGU"):
            setattr(self, name, Tz(A * self.EMLP))
        self.VELDT = [Tz(A * self.ADP) for _ in range(self.STEPS)]
        # per engine: one head's queries / outputs, the tower's gathered K / V, the attention scratch
        self.HQ = [Tz(self.KS_P * HD) for _ in range(NE)]
        self.HO = [Tz(self.KS_P * HD) for _ in range(NE)]
        self.HK = [Tz(64 * VHP) for _ in range(NE)]
        self.HV = [Tz(64 * VHP) for _ in range(NE)]
        S = self.KS_E
        self.ATT_SCRATCH = [Tz((HD + S) * S + self.KS_P * HD + 4096) for _ in range(NE)]
        assert self.get_tensor_dram_addr() <= self._program_dram_base, "tensor arena runs into the program region"

    # ------------------------------------------------------------------
    # Engine split helpers
    # ------------------------------------------------------------------
    def _split(self, n: int, i: int, parts: int | None = None) -> tuple[int, int]:
        """Contiguous share i of n items over `parts` (default: the engines): (start, count)."""
        base, rem = divmod(n, parts or self.NE)
        return i * base + min(i, rem), base + (1 if i < rem else 0)

    def _tile(self, ei: int, M: int, N: int, rows_only: bool = False) -> tuple[int, int, int, int]:
        """(row0, rows, col0, cols) of a matmul's [M, N] output that engine ei computes: an r x c grid
        with r * c = engines, columns in 64-lane blocks, c the largest divisor of the engine count
        that also divides the block count (so every engine gets the same number of blocks)."""
        ne, nb = self.NE, N // 64
        assert N % 64 == 0
        c = 1 if rows_only else max(d for d in range(1, ne + 1) if ne % d == 0 and nb % d == 0)
        rg, cg = divmod(ei, c)
        r0, m = self._split(M, rg, ne // c)
        per = nb // c
        return r0, m, cg * per * 64, per * 64

    def _units(self, ei: int, groups: int, rows: int) -> list:
        """groups x rows query rows, split contiguously over the engines: this engine's
        [(group, first row, row count)]."""
        u, n = self._split(groups * rows, ei)
        end, out = u + n, []
        while u < end:
            g, r = divmod(u, rows)
            m = min(rows - r, end - u)
            out.append((g, r, m))
            u += m
        return out

    def region(self, body) -> None:
        """body(ue, engine_idx) once per engine, then a barrier: the next region may read anything."""
        if self.sched is None:
            body(self, 0)
            return
        self.sched.sharded_region(64 * self.NE, lambda ctx: body(ctx.unsafe_ue, ctx.engine_idx), join=True)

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

    def mm(self, ue, ei, M, K, N, A, B, OUT, C=None, gelu=False, rows_only=False, out_stride=None) -> tuple:
        """OUT[M, N] = A[M, K] @ B[N, K]^T (+ C[N]) (GELU): this engine's tile of it. Returns the tile's
        (row0, rows). out_stride: the output buffer's row width when it is wider than N."""
        r0, m, c0, n = self._tile(ei, M, N, rows_only)
        if m <= 0 or n <= 0:
            return r0, 0
        self._flops += 2 * m * K * n
        r = self._prime_M(ue, m)
        width = out_stride or N
        kw = {}
        if n != width:                                    # a column block of a wider output row
            stride = ue.alloc_isa_reg()
            ue.generate_instruction_add_set(stride, width)
            kw["gpr_out_row_stride_reg"] = stride
        ue.matmat_mul_core(M=m, K=K, N=n, A_DRAM_ADDR=A + r0 * K * _BPE, B_DRAM_ADDR=B + c0 * K * _BPE,
                           OUTPUT_DRAM_ADDR=OUT + (r0 * width + c0) * _BPE,
                           C_DRAM_ADDR=None if C is None else C + c0 * _BPE, bias_mode="broadcast_N",
                           gelu_enable=gelu, gpr_M_reg=r, **kw)
        if n != width:
            ue.release_isa_reg()
        return r0, m

    def ln(self, ue, ei, M, N, A, OUT, gb) -> None:
        r0, m = self._split(M, ei)
        if m:
            off = r0 * N * _BPE
            ue.layer_norm_core_dram(M=m, N=N, A_DRAM_ADDR=A + off, OUTPUT_DRAM_ADDR=OUT + off,
                                    GAMMA_DRAM_ADDR=gb[0], BETA_DRAM_ADDR=gb[1], gpr_M_reg=self._prime_M(ue, m),
                                    ZEROS_DRAM_ADDR=self.LN_ZEROS[ei], INV_N_DRAM_ADDR=self.LN_INV,
                                    epsilon=NORM_EPS)

    def rms(self, ue, ei, M, N, A, OUT, gamma) -> None:
        r0, m = self._split(M, ei)
        if m:
            off = r0 * N * _BPE
            ue.rms_norm_core_dram(M=m, N=N, A_DRAM_ADDR=A + off, OUTPUT_DRAM_ADDR=OUT + off,
                                  GAMMA_DRAM_ADDR=gamma, gpr_M_reg=self._prime_M(ue, m), epsilon=NORM_EPS)

    def elt(self, ue, ei, M, N, A, B, OUT, mode) -> None:
        r0, m = self._split(M, ei)
        if m:
            off = r0 * N * _BPE
            ue.eltwise_core_dram(M=m, N=N, dram_a=A + off, dram_b=B + off, dram_out=OUT + off, mode=mode,
                                 gpr_M_reg=self._prime_M(ue, m))

    def add(self, ue, ei, M, N, A, B, OUT) -> None:
        self.elt(ue, ei, M, N, A, B, OUT, UE_MODE.ELTWISE_ADD)

    def rope_rows(self, ue, rows, buf, table) -> None:
        """RoPE in place over `rows` 256-lane rows; table row i = [cos | sin] of row i."""
        ue.rope_hf_core_dram(M=rows, N=HD, input_dram_addr=buf, output_dram_addr=buf,
                             cos_dram_addr=table, sin_dram_addr=table + HD * _BPE, gpr_M_reg=self._prime_M(ue, rows))

    def gather(self, ue, src, width, col, lanes, rows, dst) -> None:
        """`lanes` columns starting at `col` of a token-major [rows, width] buffer -> contiguous [rows, lanes]."""
        ue.accelerator_memory_to_sram(src + col * _BPE, 0x00000, rows * lanes,
                                      stride_bytes_per_chunk=lanes * _BPE, stride_jump_bytes=width * _BPE)
        ue.sram_to_accelerator_memory(0x00000, dst, rows * lanes)

    def scatter(self, ue, src, dst, width, col, lanes, rows) -> None:
        ue.accelerator_memory_to_sram(src, 0x00000, rows * lanes)
        ue.sram_to_accelerator_memory(0x00000, dst + col * _BPE, rows * lanes,
                                      stride_bytes_per_chunk=lanes * _BPE, stride_jump_bytes=width * _BPE)

    def attention(self, ue, ei, q_rows, kv_rows, hd, K, V, bias, q_scale=None) -> None:
        """One head's rows: HQ[ei] [q_rows, hd] over K / V [kv_rows, hd] -> HO[ei] [q_rows, hd]."""
        self._flops += 4 * q_rows * kv_rows * hd
        ue.unified_attention_core(batch=q_rows, aligned_seq_len=kv_rows, head_dim=hd,
                                  Q_DRAM_ADDR=self.HQ[ei], K_DRAM_ADDR=K, V_DRAM_ADDR=V,
                                  BIAS_DRAM_ADDR=bias, OUTPUT_DRAM_ADDR=self.HO[ei],
                                  SCRATCH_DRAM_ADDR=self.ATT_SCRATCH[ei], IDENTITY_DRAM_ADDR=self.IDENTITY,
                                  q_scale=q_scale, softmax_epsilon=SOFTMAX_EPS)

    # ------------------------------------------------------------------
    # Vision tower: both cameras stacked as 128 rows
    # ------------------------------------------------------------------
    def emit_vision(self) -> None:
        VR, VP, VD, VM, VH, VQW = self.VROWS, self.VP, self.VD, self.VM, self.VH, self.VQW
        cam = lambda buf, c, width: buf + c * VP * width * _BPE

        self.region(lambda ue, ei: self.mm(ue, ei, VR, self.PATCH_K, VD, self.PIX, self.PATCH_W, self.VPE,
                                           C=self.PATCH_B))

        def head(ue, ei):
            self.add(ue, ei, VR, VD, self.VPE, self.VTAB, self.VX0)
            self.ln(ue, ei, VR, VD, self.VX0, self.VXN, self.VIS[0]["ln1"])
        self.region(head)

        for i, L in enumerate(self.VIS):
            x_in = self.VX0 if i == 0 else self.VX2
            next_norm = (self.VXN, self.VIS[i + 1]["ln1"]) if i + 1 < self.VL else (self.VPOST, self.POST_LN)

            def qkv(ue, ei, L=L):
                for name, dst in (("q", self.VQ), ("k", self.VK), ("v", self.VV)):
                    self.mm(ue, ei, VR, VD, VQW, self.VXN, L[name][0], dst, C=L[name][1])
            self.region(qkv)

            def att(ue, ei):
                have = None
                for g, r0, m in self._units(ei, self.NCAM * VH, VP):
                    c, h = divmod(g, VH)
                    if g != have:                         # this (camera, head)'s keys and values
                        have = g
                        self.gather(ue, cam(self.VK, c, VQW), VQW, h * VHP, VHP, VP, self.HK[ei])
                        self.gather(ue, cam(self.VV, c, VQW), VQW, h * VHP, VHP, VP, self.HV[ei])
                    self.gather(ue, cam(self.VQ, c, VQW) + r0 * VQW * _BPE, VQW, h * VHP, VHP, m, self.HQ[ei])
                    self.attention(ue, ei, m, 64, VHP, self.HK[ei], self.HV[ei], self.VBIAS,
                                   q_scale=1.0 / math.sqrt(VHD))
                    self.scatter(ue, self.HO[ei], cam(self.VATT, c, VQW) + r0 * VQW * _BPE, VQW, h * VHP, VHP, m)
            self.region(att)

            self.region(lambda ue, ei, L=L: self.mm(ue, ei, VR, VQW, VD, self.VATT, L["o"][0], self.VO, C=L["o"][1]))

            def mid(ue, ei, L=L, x_in=x_in):
                self.add(ue, ei, VR, VD, x_in, self.VO, self.VX1)
                self.ln(ue, ei, VR, VD, self.VX1, self.VXN, L["ln2"])
            self.region(mid)

            self.region(lambda ue, ei, L=L: self.mm(ue, ei, VR, VD, VM, self.VXN, L["fc1"][0], self.VF1,
                                                    C=L["fc1"][1], gelu=True))
            self.region(lambda ue, ei, L=L: self.mm(ue, ei, VR, VM, VD, self.VF1, L["fc2"][0], self.VF2,
                                                    C=L["fc2"][1]))

            def tail(ue, ei, nn=next_norm):
                self.add(ue, ei, VR, VD, self.VX1, self.VF2, self.VX2)
                self.ln(ue, ei, VR, VD, self.VX2, nn[0], nn[1])
            self.region(tail)

        # projection: the 128 image rows of the prefix (not scaled; the prompt rows come from the host)
        self.region(lambda ue, ei: self.mm(ue, ei, VR, VD, self.LD, self.VPOST, self.PROJ[0], self.PX0,
                                           C=self.PROJ[1]))

    # ------------------------------------------------------------------
    # Language model over the 167-row prefix
    # ------------------------------------------------------------------
    def emit_prefix(self) -> None:
        TP, D, M_, NQ = self.TP, self.LD, self.LMLP, self.LQ
        qw = NQ * HD
        self.region(lambda ue, ei: self.rms(ue, ei, TP, D, self.PX0, self.PXN, self.LMW[0]["g1"]))
        for i, L in enumerate(self.LMW):
            last = i == self.LL - 1
            x_in = self.PX0 if i == 0 else self.PX2

            def kvq(ue, ei, L=L, i=i, last=last):
                # K by rows, so each engine can rotate its own rows right away
                r0, m = self.mm(ue, ei, TP, D, HD, self.PXN, L["k"], self.KC[i], rows_only=True)
                if m:
                    self.rope_rows(ue, m, self.KC[i] + r0 * HD * _BPE, self.ROPE_PRE + r0 * 2 * HD * _BPE)
                self.mm(ue, ei, TP, D, HD, self.PXN, L["v"], self.VC[i])
                if not last:
                    self.mm(ue, ei, TP, D, qw, self.PXN, L["q"], self.PQ)
            self.region(kvq)
            if last:
                break

            def att(ue, ei, i=i):
                for h, r0, m in self._units(ei, NQ, TP):
                    self.gather(ue, self.PQ + r0 * qw * _BPE, qw, h * HD, HD, m, self.HQ[ei])
                    self.rope_rows(ue, m, self.HQ[ei], self.ROPE_PRE + r0 * 2 * HD * _BPE)
                    self.attention(ue, ei, m, self.KS_P, HD, self.KC[i], self.VC[i],
                                   self.PBIAS + r0 * self.KS_P * _BPE)
                    self.scatter(ue, self.HO[ei], self.PATT + r0 * qw * _BPE, qw, h * HD, HD, m)
            self.region(att)

            self.region(lambda ue, ei, L=L: self.mm(ue, ei, TP, qw, D, self.PATT, L["o"], self.PO))

            def mid(ue, ei, L=L, x_in=x_in):
                self.add(ue, ei, TP, D, x_in, self.PO, self.PX1)
                self.rms(ue, ei, TP, D, self.PX1, self.PXN, L["g2"])
            self.region(mid)

            def gate_up(ue, ei, L=L):
                self.mm(ue, ei, TP, D, M_, self.PXN, L["gate"], self.PG, gelu=True)
                self.mm(ue, ei, TP, D, M_, self.PXN, L["up"], self.PU)
            self.region(gate_up)
            self.region(lambda ue, ei: self.elt(ue, ei, TP, M_, self.PG, self.PU, self.PGU, UE_MODE.ELTWISE_MUL))
            self.region(lambda ue, ei, L=L: self.mm(ue, ei, TP, M_, D, self.PGU, L["down"], self.PD))

            def tail(ue, ei, g=self.LMW[i + 1]["g1"]):
                self.add(ue, ei, TP, D, self.PX1, self.PD, self.PX2)
                self.rms(ue, ei, TP, D, self.PX2, self.PXN, g)
            self.region(tail)

    # ------------------------------------------------------------------
    # Action expert: one flow step
    # ------------------------------------------------------------------
    def emit_flow_step(self, s: int) -> None:
        A, TP, ED, EM, NQ = self.A, self.TP, self.ED, self.EMLP, self.EQ
        qw = NQ * HD
        own = TP * HD * _BPE                              # the expert's own key / value rows sit after the prefix rows
        self.region(lambda ue, ei: self.mm(ue, ei, A, self.ADP, ED, self.X[s], self.AIN_W, self.EH0, C=self.AIN_B))
        self.region(lambda ue, ei: self.rms(ue, ei, A, ED, self.EH0, self.EN, self.AEW[0][s]["g1"]))

        for i, L in enumerate(self.AEW):
            S = L[s]
            x_in = self.EH0 if i == 0 else self.E2
            next_norm = (self.EN, self.AEW[i + 1][s]["g1"]) if i + 1 < self.EL else (self.FN, self.FIN[s]["g"])

            def qkv(ue, ei, L=L, S=S, i=i):
                r0, m = self.mm(ue, ei, A, ED, HD, self.EN, L["k"], self.KC[i] + own, C=S["kb"], rows_only=True)
                if m:
                    self.rope_rows(ue, m, self.KC[i] + own + r0 * HD * _BPE, self.ROPE_ACT + r0 * 2 * HD * _BPE)
                self.mm(ue, ei, A, ED, HD, self.EN, L["v"], self.VC[i] + own, C=S["vb"])
                self.mm(ue, ei, A, ED, qw, self.EN, L["q"], self.EQB, C=S["qb"])
            self.region(qkv)

            def att(ue, ei, i=i):
                for h, r0, m in self._units(ei, NQ, A):
                    self.gather(ue, self.EQB + r0 * qw * _BPE, qw, h * HD, HD, m, self.HQ[ei])
                    self.rope_rows(ue, m, self.HQ[ei], self.ROPE_ACT + r0 * 2 * HD * _BPE)
                    self.attention(ue, ei, m, self.KS_E, HD, self.KC[i], self.VC[i],
                                   self.SBIAS + r0 * self.KS_E * _BPE)
                    self.scatter(ue, self.HO[ei], self.EATT + r0 * qw * _BPE, qw, h * HD, HD, m)
            self.region(att)

            self.region(lambda ue, ei, S=S: self.mm(ue, ei, A, qw, ED, self.EATT, S["o"], self.EO))

            def mid(ue, ei, S=S, x_in=x_in):
                self.add(ue, ei, A, ED, x_in, self.EO, self.E1)
                self.rms(ue, ei, A, ED, self.E1, self.EN, S["g2"])
            self.region(mid)

            def gate_up(ue, ei, L=L, S=S):
                self.mm(ue, ei, A, ED, EM, self.EN, L["gate"], self.EG, C=S["gateb"], gelu=True)
                self.mm(ue, ei, A, ED, EM, self.EN, L["up"], self.EU, C=S["upb"])
            self.region(gate_up)
            self.region(lambda ue, ei: self.elt(ue, ei, A, EM, self.EG, self.EU, self.EGU, UE_MODE.ELTWISE_MUL))
            self.region(lambda ue, ei, S=S: self.mm(ue, ei, A, EM, ED, self.EGU, S["down"], self.EDN))

            def tail(ue, ei, nn=next_norm):
                self.add(ue, ei, A, ED, self.E1, self.EDN, self.E2)
                self.rms(ue, ei, A, ED, self.E2, nn[0], nn[1])
            self.region(tail)

        self.region(lambda ue, ei: self.mm(ue, ei, A, ED, self.ADP, self.FN, self.AOUT_W, self.VELDT[s],
                                           C=self.FIN[s]["b"]))
        self.region(lambda ue, ei: self.add(ue, ei, A, self.ADP, self.X[s], self.VELDT[s], self.X[s + 1]))

    # ------------------------------------------------------------------
    # Compile / run
    # ------------------------------------------------------------------
    def compile_decision(self, stop_after: str | None = None) -> int:
        """stop_after (profiling): "vision" | "prefix" -> HALT early."""
        self._flops = 0
        self.start_capture()
        self._pbi_M_reg = self.alloc_isa_reg()
        if self.sched is not None:
            self.sched.begin_program()
        self.emit_vision()
        if stop_after != "vision":
            self.emit_prefix()
            if stop_after != "prefix":
                for s in range(self.STEPS):
                    self.emit_flow_step(s)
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

    def write_inputs(self, patches: torch.Tensor, prompt_rows: torch.Tensor, pad_row: torch.Tensor,
                     noise: torch.Tensor) -> int:
        """patches (cams, 64, 588), prompt_rows (n, 2048) already scaled, noise (50, 32). Returns the
        real prefix length. Everything that depends on that length is written here."""
        VR, TP, A = self.VROWS, self.TP, self.A
        n = prompt_rows.shape[0]
        assert n <= self.MAXP, f"prompt of {n} rows, the program holds {self.MAXP}"
        T = VR + n
        pix = torch.zeros(VR, self.PATCH_K)
        pix[:, :self.PATCH_REAL] = patches.reshape(VR, self.PATCH_REAL)
        self._write_bf16(self.PIX, pix)
        rows = pad_row.expand(self.MAXP, -1).clone()
        rows[:n] = prompt_rows
        self._write_bf16(self.PX0 + VR * self.LD * _BPE, rows)
        self._write_bf16(self.X[0], self._pad(noise, rows=A, cols=self.ADP))
        m = torch.zeros(TP, self.KS_P)
        m[:, T:] = NEG_INF                               # unused prompt rows and the pad up to 192
        self._write_bf16(self.PBIAS, m)
        m = torch.zeros(A, self.KS_E)
        m[:, T:TP] = NEG_INF                             # unused prompt rows
        m[:, TP + A:] = NEG_INF                          # pad after the expert's own rows
        self._write_bf16(self.SBIAS, m)
        self._write_bf16(self.ROPE_ACT, ref.rope_table(T + torch.arange(A)))
        z = torch.zeros(self.VD)
        for addr in self.LN_ZEROS:
            self._write_bf16(addr, z)
        return T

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

    def read_actions_norm(self) -> torch.Tensor:
        return self._read_bf16(self.X[self.STEPS], self.A, self.ADP)[:, :6]

    def read_stages(self, T: int) -> dict:
        """The stages the package's golden file names that are still in DRAM, real rows only."""
        out = {}
        px0 = self._read_bf16(self.PX0, self.VROWS, self.LD)
        out["vision.top"], out["vision.wrist"] = px0[:self.VP], px0[self.VP:]
        for i in range(self.LL):
            out[f"lm.{i}.k"] = self._read_bf16(self.KC[i], self.TP, HD)[:T]
            out[f"lm.{i}.v"] = self._read_bf16(self.VC[i], self.TP, HD)[:T]
        out[f"lm.{self.LL - 2}.out"] = self._read_bf16(self.PX2, self.TP, self.LD)[:T]
        for s in range(self.STEPS):
            out[f"velocity.step{s}"] = self._read_bf16(self.VELDT[s], self.A, self.ADP)[:, :self.AD] * (-self.STEPS)
        out["actions_normalised"] = self.read_actions_norm()
        return out


# ---------------------------------------------------------------------------
# Bring-up shared by the test and a policy server
# ---------------------------------------------------------------------------

def bring_up(dev: str, engines: str | int, model: "ref.X88LidReference | None" = None):
    """Device init in the one order that is safe, then weights + activations.
    model given: weights from the package (the caller compiles next). model None: everything from
    x88_lid_bin/, programs included. Returns (engine, host io, program address or None)."""
    port_cfg = ref.load_port_config()
    meta = read_params_meta() if model is None else None
    set_dma_device(dev)
    user_dma_core.configure_clock_from_hardware()
    _original_print(user_dma_core.hardware_info_summary())
    cores = user_dma_core.ANDROMEDA_CORE_COUNT or 1
    n = cores if engines == "max" else int(engines)
    assert 1 <= n <= cores, f"engines = {n}: the board has {cores}"
    ue = X88LidEngine(port_cfg, meta["model_cfg"] if model is None else model.cfg, num_engines=n)
    ue.software_reset()                 # before any weight is in DRAM: its self-test writes at the DRAM start
    if ue.sched is not None:
        ue.sched.preclear_flags()
    if model is None:
        ue._param_sizes = meta["param_sizes"]
        ue.load_params(meta)
        ue.tensor_init()
        io = ref.HostIO(meta["stats"], meta["model_cfg"], torch.load(os.path.join(BIN_DIR, "token_rows.pt")))
        return ue, io, ue.load_programs()
    ue.weight_init(model)
    ue.tensor_init()
    return ue, model.io, None


class X88LidPolicy:
    """One loaded board: decide() is a whole decision."""

    def __init__(self, ue: X88LidEngine, io: "ref.HostIO", prog_addr: int):
        self.ue, self.io, self.prog_addr = ue, io, prog_addr

    def decide(self, top_rgb, wrist_rgb, state, noise=None, timeout: float = 30.0) -> np.ndarray:
        """Two 480x640x3 uint8 frames + (6,) joint values -> (50, 6) actions. noise: (50, 32), drawn if None."""
        ue, io = self.ue, self.io
        patches = torch.stack([io.patches(io.preprocess(top_rgb)), io.patches(io.preprocess(wrist_rgb))])
        noise = torch.randn(ue.A, ue.AD) if noise is None else torch.as_tensor(noise).float()
        ue.write_inputs(patches, io.prompt_rows(io.prompt_ids(state)), io.pad_row(), noise)
        ue.execute(self.prog_addr, timeout)
        return io.unnormalize_actions(ue.read_actions_norm()).numpy()

    @property
    def last_device_seconds(self) -> float:
        return self.ue.last_device_seconds


def open_policy(dev: str = "xdma0", engines: str | int = "max") -> X88LidPolicy:
    """Load the board from x88_lid_bin/ (no weights file, no compile) and return a ready policy."""
    global _SILENT_MODE
    _SILENT_MODE = True
    ue, io, prog_addr = bring_up(dev, engines, model=None)
    return X88LidPolicy(ue, io, prog_addr)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(description="x88 lid policy on the accelerator: correctness per stage + timing.")
    ap.add_argument("--dev", default="xdma0")
    ap.add_argument("--engines", default="max", help="engines to run on: a number, or max for every engine on the board")
    ap.add_argument("--runs", type=int, default=5, help="timed runs after the first")
    ap.add_argument("--frame", type=int, default=0, choices=(0, 1), help="which golden frame to run")
    ap.add_argument("--profile", action="store_true", help="time vision / prefix / denoise separately")
    ap.add_argument("--min-snr", type=float, default=20.0, help="pass mark for the action chunk, dB vs the host reference")
    ap.add_argument("--rows", type=int, default=5, help="action rows to print")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                    help="skip the weights file and the compile: load x88_lid_bin/ (error if missing or stale)")
    args = ap.parse_args()
    if args.run_from_bin and args.profile:
        ap.error("--profile always compiles; it cannot be combined with --run-from-bin")

    port_cfg = ref.load_port_config()
    _original_print(f"[reference] {ref.package_dir(port_cfg)}  frame {args.frame}")
    model = ref.X88LidReference(hw_gelu=True)
    io = model.io
    golden = ref.load_golden()
    top, wrist, state, noise = ref.golden_inputs(golden, args.frame)
    want = model.run(top, wrist, state, noise)
    gold = {k: golden[f"frame{args.frame}.{k}"].float() for k in want if f"frame{args.frame}.{k}" in golden}
    patches = torch.stack([want["patches.top"], want["patches.wrist"]])
    prompt_rows, pad_row = io.prompt_rows(want["token_rows"]), io.pad_row()

    global _SILENT_MODE
    _SILENT_MODE = True
    t0 = time.perf_counter()
    # --run-from-bin: the board is loaded from the bins alone; `model` above is only the oracle
    ue, _io, prog_addr = bring_up(args.dev, args.engines, model=None if args.run_from_bin else model)
    engines = ue.NE
    t1 = time.perf_counter()
    _original_print(f"  Weights+tensors: {t1 - t0:.2f}s  (params {ue.get_params_dram_usage() / 1024**2:.1f} MB, "
                    f"tensors {ue.get_tensor_dram_usage() / 1024**2:.1f} MB)")
    clk_hz = user_dma_core.CORE_CLOCK_FREQ_HZ
    peak = clk_hz * 128 / 1e9 * engines if clk_hz else None

    if args.profile:
        _original_print(f"  [profile] {engines} engine(s), peak {peak:.1f} GFLOPS")
        _original_print(f"  {'stage':10s} {'ms':>8s} {'GFLOP':>8s} {'GFLOPS':>8s} {'of peak':>8s}")
        prev_t, prev_f = 0.0, 0
        for stage in ("vision", "prefix", None):
            ue.reset_compile_state()
            pa = ue.compile_decision(stop_after=stage)
            times = []
            for _ in range(max(2, args.runs)):
                ue.write_inputs(patches, prompt_rows, pad_row, noise)
                ue.execute(pa)
                times.append(ue.last_device_seconds)
            t, f = float(np.median(times[1:])) * 1e3, ue._flops
            dt, gf = max(t - prev_t, 1e-6), (f - prev_f) / 1e9
            _original_print(f"  {stage or 'denoise':10s} {dt:8.1f} {gf:8.2f} {gf / (dt / 1e3):8.1f} "
                            f"{100 * gf / (dt / 1e3) / peak:7.0f}%")
            prev_t, prev_f = t, f
        gf = prev_f / 1e9
        _original_print(f"  {'TOTAL':10s} {prev_t:8.1f} {gf:8.2f} {gf / (prev_t / 1e3):8.1f} "
                        f"{100 * gf / (prev_t / 1e3) / peak:7.0f}%")
        return

    if prog_addr is None:
        prog_addr = ue.compile_decision()
        t2 = time.perf_counter()
        _original_print(f"  Compile: {t2 - t1:.2f}s  ({ue.last_num_instructions:,} primary instructions, "
                        f"{ue.get_program_dram_usage() / 1024**2:.1f} MB; {engines} engine(s))")
        ue.dump_bins(prog_addr, model)
    else:
        _original_print(f"  Loaded from bins: {ue.last_num_instructions:,} primary instructions; {engines} engine(s)")

    wall, dev = [], []
    T = 0
    for _ in range(1 + args.runs):
        T = ue.write_inputs(patches, prompt_rows, pad_row, noise)
        ue.execute(prog_addr)
        wall.append(ue.last_wall_seconds)
        dev.append(ue.last_device_seconds)
    hw_s = float(np.median(dev[1:]) if len(dev) > 1 else dev[0])
    _original_print(f"  Decision (device): first {dev[0] * 1e3:.1f} ms, steady {hw_s * 1e3:.1f} ms "
                    f"(host wall {np.median(wall[1:] or wall) * 1e3:.1f} ms); prefix {T} of {ue.TP} rows")

    got = ue.read_stages(T)
    got["actions"] = io.unnormalize_actions(got["actions_normalised"])
    _original_print(f"\n  {'stage':20s} {'SNR dB':>8s} {'cos':>8s}   (vs the host reference with the device GELU)")
    stage_snr = {}
    for k in got:
        s, c = ref.snr_db(want[k], got[k]), ref.cos_sim(want[k], got[k])
        stage_snr[k] = s
        bad = "" if math.isfinite(s) else "   <-- not finite"
        _original_print(f"  {k:20s} {s:8.1f} {c:8.4f}{bad}")
    act_snr = stage_snr["actions"]
    gold_snr = ref.snr_db(gold["actions"], got["actions"])
    finite = bool(torch.isfinite(got["actions"]).all())
    _original_print(f"\n  actions vs golden file (exact GELU): {gold_snr:.1f} dB; "
                    f"host reference vs golden: {ref.snr_db(gold['actions'], want['actions']):.1f} dB")
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    _original_print(f"\n  Actions, first {args.rows} of {ue.A} rows, host reference | board:")
    for r in range(min(args.rows, ue.A)):
        _original_print(f"  t={r:2d}  {want['actions'][r].numpy()}  |  {got['actions'][r].numpy()}")
    _original_print(f"  max |reference - board| over the chunk: "
                    f"{float((want['actions'] - got['actions']).abs().max()):.3f}")

    gflop = ue._flops / 1e9
    gflops = gflop / hw_s if hw_s > 0 else None
    pct = 100.0 * gflops / peak if (gflops and peak) else None
    ok = finite and math.isfinite(act_snr) and act_snr >= args.min_snr
    _original_print(f"\n  {hw_s * 1e3:.1f} ms per decision on {engines} engine(s): {gflop:.2f} GFLOP executed, "
                    f"{gflops:.1f} GFLOPS" + (f" = {pct:.0f}% of peak ({peak:.1f})" if pct is not None else ""))
    _original_print(f"  {'PASS' if ok else 'FAIL'}: actions {act_snr:.1f} dB (pass mark {args.min_snr:.0f} dB)")
    results = {
        "pass": ok, "actions_finite": finite, "actions_snr_db": act_snr, "actions_vs_golden_snr_db": gold_snr,
        "stage_snr_db": stage_snr, "hw_ms": hw_s * 1e3, "engines": engines, "peak_gflops": peak,
        "input": f"golden frame {args.frame}: 2 camera images 480x640x3 + state[6] + noise[50x32]",
        "output": f"action chunk {ue.A}x6, finite={finite}, {act_snr:.1f} dB vs host reference",
        "stages": [{"name": "x88_lid (vision + prefix + 2 flow steps, one program)", "hw_s": hw_s, "gflop": gflop,
                    "gflops": gflops, "pct_peak": pct}],
        "total_hw_s": hw_s, "total_gflop": gflop, "avg_gflops": gflops, "avg_pct_peak": pct,
        "hw_runs": len(dev), "first_hw_s": float(dev[0]),
        "dram_weight_regions": [[int(ue._params_dram_base), int(ue.params_end)]]}
    _original_print("TEST_RESULT:" + json.dumps(results))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
