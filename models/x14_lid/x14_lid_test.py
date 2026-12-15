#!/usr/bin/env python3
"""x14 lid policy on the Unified Engine (FPGA path).

Two 640x480 camera frames + 6 joint values -> 50 actions. One decision is ONE captured program:

    vision (8 layers, both cameras stacked: 2 x (48 patches + 8 registers) = 112 rows)
    -> 2x2 merge + connector -> 30-row prefix (12 + 12 image, 5 text, 1 state)
    -> language model (10 layers; the last one only makes K/V) -> cross K/V for the odd expert layers
    -> 2 flow steps of the 10-layer action expert (50 rows) -> actions

The host does only what the hand-off gives to the host: image resize / patch cut, state
normalisation, the 5 fixed prompt rows, the noise, and action un-normalisation.

Multi-engine (--engines N): every engine runs its own stream between barriers.
  * matmuls: split over OUTPUT COLUMNS in 64-lane blocks, each engine writing its block of the wide
    output (rows are few, 30 / 50 / 112, so a row split would make every engine stream the whole
    weight). Widths whose block count does not divide (768 = 12 blocks on 8 engines) use 2 row
    groups x N/2 column groups instead.
  * attention: one (camera, head) or head per engine in turn; each engine gathers its heads into
    private buffers, runs them, and scatters the result back.
  * norms / residual adds / gate*up: split over rows.

Usage (conda env apex-compute):
    python models/x14_lid/x14_lid_test.py --dev xdma0 --engines 1
    python models/x14_lid/x14_lid_test.py --dev xdma0 --engines max
    python models/x14_lid/x14_lid_test.py --dev xdma0 --engines max --profile
    python models/x14_lid/x14_lid_test.py --dev xdma0 --engines max --run-from-bin

Every compiling run dumps x14_lid_bin/ (params.bin once, programs per engine count). --run-from-bin
loads those instead of the weights file and the compiler; a policy server uses the same path:

    from x14_lid_test import open_policy
    policy = open_policy(dev="xdma0", engines="max")            # needs x14_lid_bin/ only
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
from nn_lib import silu_core_dram

import x14_lid_cpu_reference as ref

_BPE = 2
NEG_INF = float("-inf")
HD = 64                      # head dim, every stage


BIN_DIR = os.path.join(SCRIPT_DIR, "x14_lid_bin")


def source_stamp() -> str:
    """Hash of everything that decides the DRAM layout and the program: a bin made by older
    code is never loaded against a newer layout."""
    h = hashlib.sha1()
    for name in ("x14_lid_test.py", "x14_lid_cpu_reference.py", "x14_lid_config.json"):
        with open(os.path.join(SCRIPT_DIR, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def read_params_meta() -> dict:
    """x14_lid_bin/params.json, or a clear error when the bins are missing or stale."""
    path = os.path.join(BIN_DIR, "params.json")
    if not os.path.exists(path) or not os.path.exists(os.path.join(BIN_DIR, "params.bin")):
        raise FileNotFoundError(f"{BIN_DIR}: no params bin; run x14_lid_test.py once without --run-from-bin")
    with open(path) as f:
        meta = json.load(f)
    if meta.get("stamp") != source_stamp():
        raise RuntimeError(f"{BIN_DIR}: bins were made by different source; run x14_lid_test.py once "
                           "without --run-from-bin")
    return meta


def _hex(cfg: dict, key: str) -> int:
    return int(cfg["dram_layout"][key], 16)


class X14LidEngine(UnifiedEngine):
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
        v, lm, ae = model_cfg["vision"], model_cfg["lm"], model_cfg["expert"]
        assert v["head_dim"] == lm["head_dim"] == ae["head_dim"] == HD
        # vision
        self.NCAM = len(model_cfg["cameras"])
        self.VP, self.VREG = v["patches"], v["registers"]
        self.VT = self.VP + self.VREG                    # rows per camera (56)
        self.VROWS = self.NCAM * self.VT                 # both cameras stacked (112)
        self.VD, self.VH, self.VM, self.VL = v["hidden"], v["heads"], v["mlp"], v["num_layers"]
        self.PATCH_K = 3 * v["patch"] * v["patch"]
        self.GRID_H, self.GRID_W = v["grid"]
        self.TOK = v["tokens_per_camera"]
        # language model
        self.LD, self.LQ, self.LKV, self.LM_, self.LL = lm["hidden"], lm["heads"], lm["kv_heads"], lm["mlp"], lm["num_layers"]
        self.T = lm["prefix_len"]
        self.NTEXT = len(model_cfg["prompt_token_ids"])
        assert self.T == self.NCAM * self.TOK + self.NTEXT + 1
        # action expert (hidden 720 runs in 768 lanes)
        self.ED = ae["hidden"]
        self.EP = -(-self.ED // 64) * 64
        self.EM, self.EL = ae["mlp"], ae["num_layers"]
        self.A = model_cfg["chunk"]
        self.AD, self.ADP = 32, 64                       # action / state width and its padded width
        self.STEPS = model_cfg["flow_steps"]
        self.S_SEQ = -(-(self.T + self.A) // 64) * 64    # self-attention key rows, padded (128)
        for name, n in (("vision hidden", self.VD), ("vision mlp", self.VM), ("patch", self.PATCH_K),
                        ("lm hidden", self.LD), ("lm mlp", self.LM_), ("expert mlp", self.EM)):
            assert n % 64 == 0, f"{name} = {n} is not a 64-multiple"
        assert self.VT <= 64 and self.T <= 64 and self.A <= 64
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

    def dump_bins(self, prog_addr: int, model: "ref.X14LidReference") -> None:
        """After a compile: the weights, this engine count's programs, and the constants the
        kernels placed in DRAM while compiling (primary: past the weights; workers: their arenas)."""
        d = self._prog_dir()
        os.makedirs(d, exist_ok=True)
        base, stamp = self._params_dram_base, source_stamp()
        self._dma_dump(base, self.params_end - base, os.path.join(BIN_DIR, "params.bin"))
        with open(os.path.join(BIN_DIR, "params.json"), "w") as f:
            json.dump({"stamp": stamp, "size": self.params_end - base, "text_addr": self.TEXT,
                       "model_cfg": model.cfg, "stats": model.io.stats_json}, f)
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
        self.allocate_params_dram(meta["size"])
        self.params_end = self.get_params_dram_addr()
        self.TEXT = meta["text_addr"]

    def load_programs(self) -> int:
        """This engine count's programs -> DRAM, in place of compile_decision. Call after tensor_init."""
        d = self._prog_dir()
        mp = os.path.join(d, "meta.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"{d}: no programs for {self.NE} engine(s); run x14_lid_test.py "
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

    def weight_init(self, model: "ref.X14LidReference") -> None:
        w, P, pad = model.w, self._alloc_param, self._pad
        EP, ED = self.EP, self.ED
        self.IDENTITY = P(torch.eye(64))
        self.LN_INV = P(torch.full((self.VD,), 1.0 / self.VD))

        # ---- vision
        e = ref.VIS + "embeddings."
        self.PATCH_W = P(w[e + "patch_embedding.weight"].flatten(1))
        self.PATCH_B = P(w[e + "patch_embedding.bias"])
        # added to [patch rows | zero rows]: position embedding for the patches, the register
        # tokens themselves for the 8 register rows; the same block for each camera
        self.VTAB = P(torch.cat([w[e + "position_embedding.weight"], w["registers"]]).repeat(self.NCAM, 1))
        lin = lambda name: (P(w[name + ".weight"]), P(w[name + ".bias"]))
        self.VIS = []
        for i in range(self.VL):
            p = f"{ref.VIS}encoder.layers.{i}."
            self.VIS.append({
                "ln1": lin(p + "layer_norm1"), "ln2": lin(p + "layer_norm2"),
                "q": lin(p + "self_attn.q_proj"), "k": lin(p + "self_attn.k_proj"),
                "v": lin(p + "self_attn.v_proj"), "o": lin(p + "self_attn.out_proj"),
                "fc1": lin(p + "mlp.fc1"), "fc2": lin(p + "mlp.fc2")})
        self.POST_LN = lin(ref.VIS + "post_layernorm")
        # connector output is scaled by sqrt(hidden) in the prefix: folded into the weight
        self.CONN_W = P(w[ref.CONNECTOR + ".weight"] * math.sqrt(self.LD))
        self.STATE_W = P(pad(w["model.state_proj.weight"], cols=self.ADP))
        self.STATE_B = P(w["model.state_proj.bias"])

        # ---- language model
        self.LMW = []
        for i in range(self.LL):
            p = f"{ref.LM}layers.{i}."
            L = {"g1": P(w[p + "input_layernorm.weight"]),
                 "k": P(w[p + "self_attn.k_proj.weight"]), "v": P(w[p + "self_attn.v_proj.weight"])}
            if i < self.LL - 1:
                L.update({"q": P(w[p + "self_attn.q_proj.weight"]), "o": P(w[p + "self_attn.o_proj.weight"]),
                          "g2": P(w[p + "post_attention_layernorm.weight"]),
                          "gate": P(w[p + "mlp.gate_proj.weight"]), "up": P(w[p + "mlp.up_proj.weight"]),
                          "down": P(w[p + "mlp.down_proj.weight"])})
            self.LMW.append(L)

        # ---- action expert: K = 720 gets zero columns, N = 720 gets zero rows; RMSNorm divides by
        # sqrt(mean over 768 lanes), so its weight carries sqrt(720/768)
        gam = lambda name: P(pad(w[name] * math.sqrt(ED / EP), rows=EP))
        self.AEW = []
        for i in range(self.EL):
            p = f"{ref.AE}layers.{i}."
            kv_cols = EP if i % 2 == 0 else None                 # odd layers project the prefix K/V (320 wide)
            self.AEW.append({
                "g1": gam(p + "input_layernorm.weight"), "g2": gam(p + "post_attention_layernorm.weight"),
                "q": P(pad(w[p + "self_attn.q_proj.weight"], cols=EP)),
                "k": P(pad(w[p + "self_attn.k_proj.weight"], cols=kv_cols)),
                "v": P(pad(w[p + "self_attn.v_proj.weight"], cols=kv_cols)),
                "o": P(pad(w[p + "self_attn.o_proj.weight"], rows=EP)),
                "gate": P(pad(w[p + "mlp.gate_proj.weight"], cols=EP)),
                "up": P(pad(w[p + "mlp.up_proj.weight"], cols=EP)),
                "down": P(pad(w[p + "mlp.down_proj.weight"], rows=EP))})
        self.AE_NORM = gam(ref.AE + "norm.weight")
        self.AIN_W = P(pad(w["model.action_in_proj.weight"], rows=EP, cols=self.ADP))
        self.AIN_B = P(pad(w["model.action_in_proj.bias"], rows=EP))
        # action_time_mlp_in reads [action embedding | time embedding]; the time half is the same
        # for every row of a step, so it becomes that step's bias
        wt, bt = w["model.action_time_mlp_in.weight"], w["model.action_time_mlp_in.bias"]
        self.TIN_W = P(pad(wt[:, :ED], rows=EP, cols=EP))
        self.TIN_B = [P(pad(wt[:, ED:] @ ref.time_embedding(1.0 - s / self.STEPS, ED) + bt, rows=EP))
                      for s in range(self.STEPS)]
        self.TOUT_W = P(pad(w["model.action_time_mlp_out.weight"], rows=EP, cols=EP))
        self.TOUT_B = P(pad(w["model.action_time_mlp_out.bias"], rows=EP))
        # x <- x - v / steps: the -1/steps rides in the output projection (a power of two here)
        dt = -1.0 / self.STEPS
        self.AOUT_W = P(pad(w["model.action_out_proj.weight"] * dt, rows=self.ADP, cols=EP))
        self.AOUT_B = P(pad(w["model.action_out_proj.bias"] * dt, rows=self.ADP))

        # ---- constant tables
        self.ROPE_POS = P(ref.rope_table(torch.arange(self.S_SEQ)))                    # row = position
        self.ROPE_PK = P(ref.rope_table(torch.arange(self.T).repeat_interleave(self.LKV)))  # row = (token, kv head)
        T, A = self.T, self.A
        m = torch.zeros(self.VT, 64); m[:, self.VT:] = NEG_INF
        self.VBIAS = P(m)
        m = torch.zeros(T, 64); m[:, T:] = NEG_INF; m[:T - 1, T - 1] = NEG_INF          # only state sees state
        self.PBIAS = P(m)
        m = torch.full((A, self.S_SEQ), NEG_INF); m[:, :T] = 0
        r = torch.arange(A)
        m[:, T:T + A] = torch.where(r[:, None] >= r[None], 0.0, NEG_INF)                # causal among actions
        self.SBIAS = P(m)
        m = torch.zeros(A, 64); m[:, T:] = NEG_INF
        self.CBIAS = P(m)
        self.TEXT = P(model.text_rows())                 # the 5 prompt rows, already scaled
        self.params_end = self.get_params_dram_addr()
        assert self.params_end <= self._tensor_dram_base, "weights run into the tensor arena"

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------
    def tensor_init(self) -> None:
        Tz, NE = self._alloc_tensor, self.NE
        VR, VD, T, LD, A, EP = self.VROWS, self.VD, self.T, self.LD, self.A, self.EP
        kvw = self.LKV * HD                                                              # 320
        qw = self.LQ * HD                                                                # 960
        # host inputs
        self.PIX = Tz(self.NCAM * self.VP * self.PATCH_K)
        self.STATE_IN = Tz(self.ADP)
        self.X = [Tz(A * self.ADP) for _ in range(self.STEPS + 1)]                       # X[0] = noise
        # vision
        self.VPE = Tz(VR * VD)                           # patch rows written, register rows stay zero
        for name in ("VX0", "VXN", "VQ", "VK", "VV", "VATT", "VO", "VX1", "VF2", "VX2", "VPOST"):
            setattr(self, name, Tz(VR * VD))
        self.VF1 = Tz(VR * self.VM)
        self.SHUF = Tz(self.NCAM * self.TOK * 4 * VD)
        self.LN_ZEROS = [Tz(VD) for _ in range(NE)]
        # prefix
        for name in ("PX0", "PXN", "PQ", "PATT", "PO", "PX1", "PX2", "PD"):
            setattr(self, name, Tz(T * LD))
        for name in ("PG", "PU", "PGU"):
            setattr(self, name, Tz(T * self.LM_))
        self.KC = [Tz(T * kvw) for _ in range(self.LL)]  # per layer K (after RoPE) / V: read by the expert
        self.VC = [Tz(T * kvw) for _ in range(self.LL)]
        self.XK = {i: Tz(T * kvw) for i in range(1, self.EL, 2)}
        self.XV = {i: Tz(T * kvw) for i in range(1, self.EL, 2)}
        # denoise
        for name in ("AIN", "TM", "TS", "EH0", "EN", "EO", "E1", "E2", "EDN", "FN"):
            setattr(self, name, Tz(A * EP))
        self.EQ, self.EATT = Tz(A * qw), Tz(A * qw)
        self.EK, self.EV = Tz(A * kvw), Tz(A * kvw)
        for name in ("EG", "EU", "EGU"):
            setattr(self, name, Tz(A * self.EM))
        self.VELDT = [Tz(A * self.ADP) for _ in range(self.STEPS)]
        # per engine: head buffers of each attention shape (their pad rows are never written, so
        # they stay zero) and the attention kernel's scratch
        head = lambda rows: {k: [Tz(rows * HD) for _ in range(NE)] for k in ("q", "k", "v", "o")}
        self.HV, self.HP, self.HC = head(64), head(64), head(64)
        self.HS = head(self.S_SEQ)
        S = self.S_SEQ
        self.ATT_SCRATCH = [Tz((HD + S) * S + 64 * HD + 4096) for _ in range(NE)]
        # the prompt rows of the prefix never change
        self._write_bf16(self.PX0 + self.NCAM * self.TOK * LD * _BPE, self._read_bf16(self.TEXT, self.NTEXT, LD))
        assert self.get_tensor_dram_addr() <= self._program_dram_base, "tensor arena runs into the program region"

    # ------------------------------------------------------------------
    # Engine split helpers
    # ------------------------------------------------------------------
    def _split(self, n: int, i: int) -> tuple[int, int]:
        """Contiguous share i of n items over the engines: (start, count)."""
        base, rem = divmod(n, self.NE)
        return i * base + min(i, rem), base + (1 if i < rem else 0)

    def _tile(self, ei: int, M: int, N: int, rot: int = 0) -> tuple[int, int, int, int]:
        """(row0, rows, col0, cols) of a matmul's [M, N] output that engine ei computes.
        Columns go in 64-lane blocks. rot rotates which engines get the blocks of an uneven split,
        so several small matmuls in one region land on different engines."""
        ne, nb = self.NE, N // 64
        assert N % 64 == 0
        if ne == 1:
            return 0, M, 0, N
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

    def ln(self, ue, ei, M, N, A, OUT, gb) -> None:
        r0, m = self._split(M, ei)
        if m:
            off = r0 * N * _BPE
            ue.layer_norm_core_dram(M=m, N=N, A_DRAM_ADDR=A + off, OUTPUT_DRAM_ADDR=OUT + off,
                                    GAMMA_DRAM_ADDR=gb[0], BETA_DRAM_ADDR=gb[1], gpr_M_reg=self._prime_M(ue, m),
                                    ZEROS_DRAM_ADDR=self.LN_ZEROS[ei], INV_N_DRAM_ADDR=self.LN_INV)

    def rms(self, ue, ei, M, N, A, OUT, gamma) -> None:
        r0, m = self._split(M, ei)
        if m:
            off = r0 * N * _BPE
            ue.rms_norm_core_dram(M=m, N=N, A_DRAM_ADDR=A + off, OUTPUT_DRAM_ADDR=OUT + off,
                                  GAMMA_DRAM_ADDR=gamma, gpr_M_reg=self._prime_M(ue, m))

    def elt(self, ue, ei, M, N, A, B, OUT, mode) -> None:
        r0, m = self._split(M, ei)
        if m:
            off = r0 * N * _BPE
            ue.eltwise_core_dram(M=m, N=N, dram_a=A + off, dram_b=B + off, dram_out=OUT + off, mode=mode,
                                 gpr_M_reg=self._prime_M(ue, m))

    def add(self, ue, ei, M, N, A, B, OUT) -> None:
        self.elt(ue, ei, M, N, A, B, OUT, UE_MODE.ELTWISE_ADD)

    def rope_rows(self, ue, rows, buf, table) -> None:
        """RoPE in place over `rows` 64-lane rows; table row i = [cos | sin] of row i."""
        ue.rope_hf_core_dram(M=rows, N=HD, input_dram_addr=buf, output_dram_addr=buf,
                             cos_dram_addr=table, sin_dram_addr=table + HD * _BPE, gpr_M_reg=self._prime_M(ue, rows))

    def copy(self, ue, src, dst, numel) -> None:
        ue.accelerator_memory_to_sram(src, 0x00000, numel)
        ue.sram_to_accelerator_memory(0x00000, dst, numel)

    def gather_head(self, ue, src, width, head, rows, dst) -> None:
        """Head column block of a token-major [rows, width] buffer -> contiguous [rows, 64]."""
        ue.accelerator_memory_to_sram(src + head * HD * _BPE, 0x00000, rows * HD,
                                      stride_bytes_per_chunk=HD * _BPE, stride_jump_bytes=width * _BPE)
        ue.sram_to_accelerator_memory(0x00000, dst, rows * HD)

    def scatter_head(self, ue, src, dst, width, head, rows) -> None:
        ue.accelerator_memory_to_sram(src, 0x00000, rows * HD)
        ue.sram_to_accelerator_memory(0x00000, dst + head * HD * _BPE, rows * HD,
                                      stride_bytes_per_chunk=HD * _BPE, stride_jump_bytes=width * _BPE)

    def attention(self, ue, ei, q_rows, kv_rows, bufs, bias) -> None:
        """One head: bufs q [q_rows, 64], k / v [kv_rows, 64] -> o [q_rows, 64]."""
        self._flops += 4 * q_rows * kv_rows * HD
        ue.unified_attention_core(batch=q_rows, aligned_seq_len=kv_rows, head_dim=HD,
                                  Q_DRAM_ADDR=bufs["q"][ei], K_DRAM_ADDR=bufs["k"][ei], V_DRAM_ADDR=bufs["v"][ei],
                                  BIAS_DRAM_ADDR=bias, OUTPUT_DRAM_ADDR=bufs["o"][ei],
                                  SCRATCH_DRAM_ADDR=self.ATT_SCRATCH[ei], IDENTITY_DRAM_ADDR=self.IDENTITY)

    # ------------------------------------------------------------------
    # Vision: both cameras stacked as 112 rows
    # ------------------------------------------------------------------
    def emit_vision(self) -> None:
        VR, VT, VD, VM, VH = self.VROWS, self.VT, self.VD, self.VM, self.VH
        cam = lambda buf, c: buf + c * VT * VD * _BPE

        def embed(ue, ei):
            for c in range(self.NCAM):
                self.mm(ue, ei, self.VP, self.PATCH_K, VD, self.PIX + c * self.VP * self.PATCH_K * _BPE,
                        self.PATCH_W, cam(self.VPE, c), C=self.PATCH_B)
        self.region(embed)

        def head(ue, ei):
            self.add(ue, ei, VR, VD, self.VPE, self.VTAB, self.VX0)
            self.ln(ue, ei, VR, VD, self.VX0, self.VXN, self.VIS[0]["ln1"])
        self.region(head)

        units = [(c, h) for c in range(self.NCAM) for h in range(VH)]
        for i, L in enumerate(self.VIS):
            x_in = self.VX0 if i == 0 else self.VX2
            next_norm = (self.VXN, self.VIS[i + 1]["ln1"]) if i + 1 < self.VL else (self.VPOST, self.POST_LN)

            def qkv(ue, ei, L=L):
                for name, dst in (("q", self.VQ), ("k", self.VK), ("v", self.VV)):
                    self.mm(ue, ei, VR, VD, VD, self.VXN, L[name][0], dst, C=L[name][1])
            self.region(qkv)

            def att(ue, ei):
                u0, n = self._split(len(units), ei)
                for c, h in units[u0:u0 + n]:
                    for name, src in (("q", self.VQ), ("k", self.VK), ("v", self.VV)):
                        self.gather_head(ue, cam(src, c), VD, h, VT, self.HV[name][ei])
                    self.attention(ue, ei, VT, 64, self.HV, self.VBIAS)
                    self.scatter_head(ue, self.HV["o"][ei], cam(self.VATT, c), VD, h, VT)
            self.region(att)

            self.region(lambda ue, ei, L=L: self.mm(ue, ei, VR, VD, VD, self.VATT, L["o"][0], self.VO, C=L["o"][1]))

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

        # 2x2 merge: output row (by, bx) = [token(2by, 2bx), (2by, 2bx+1), (2by+1, 2bx), (2by+1, 2bx+1)];
        # the two tokens of one grid row are neighbours, so each copy moves a pair
        jobs = [(c, by, dy, bx) for c in range(self.NCAM) for by in range(self.GRID_H // 2)
                for dy in range(2) for bx in range(self.GRID_W // 2)]

        def merge(ue, ei):
            for j, (c, by, dy, bx) in enumerate(jobs):
                if j % self.NE != ei:
                    continue
                src = cam(self.VPOST, c) + ((2 * by + dy) * self.GRID_W + 2 * bx) * VD * _BPE
                row = c * self.TOK + by * (self.GRID_W // 2) + bx
                self.copy(ue, src, self.SHUF + (row * 4 + dy * 2) * VD * _BPE, 2 * VD)
        self.region(merge)

        def connect(ue, ei):
            self.mm(ue, ei, self.NCAM * self.TOK, 4 * VD, self.LD, self.SHUF, self.CONN_W, self.PX0)
            if ei == 0:                                   # the state row of the prefix (one row: static path)
                self._flops += 2 * self.ADP * self.LD
                ue.matmat_mul_core(M=1, K=self.ADP, N=self.LD, A_DRAM_ADDR=self.STATE_IN, B_DRAM_ADDR=self.STATE_W,
                                   OUTPUT_DRAM_ADDR=self.PX0 + (self.T - 1) * self.LD * _BPE,
                                   C_DRAM_ADDR=self.STATE_B, bias_mode="broadcast_N")
        self.region(connect)

    # ------------------------------------------------------------------
    # Language model over the 30-row prefix
    # ------------------------------------------------------------------
    def emit_prefix(self) -> None:
        T, D, M_, NQ, NKV = self.T, self.LD, self.LM_, self.LQ, self.LKV
        kvw, qw, grp = NKV * HD, NQ * HD, NQ // NKV
        self.region(lambda ue, ei: self.rms(ue, ei, T, D, self.PX0, self.PXN, self.LMW[0]["g1"]))
        for i, L in enumerate(self.LMW):
            last = i == self.LL - 1
            x_in = self.PX0 if i == 0 else self.PX2

            def kvq(ue, ei, L=L, i=i, last=last):
                self.mm(ue, ei, T, D, kvw, self.PXN, L["k"], self.KC[i], rot=0)
                self.mm(ue, ei, T, D, kvw, self.PXN, L["v"], self.VC[i], rot=NKV % self.NE)
                if not last:
                    self.mm(ue, ei, T, D, qw, self.PXN, L["q"], self.PQ, rot=(2 * NKV) % self.NE)
            self.region(kvq)

            def rope_k(ue, ei, i=i):
                r0, m = self._split(T * NKV, ei)
                if m:
                    self.rope_rows(ue, m, self.KC[i] + r0 * HD * _BPE, self.ROPE_PK + r0 * 2 * HD * _BPE)
            self.region(rope_k)
            if last:
                break

            def att(ue, ei, i=i):
                h0, n = self._split(NQ, ei)
                have = None
                for h in range(h0, h0 + n):
                    if h // grp != have:
                        have = h // grp
                        self.gather_head(ue, self.KC[i], kvw, have, T, self.HP["k"][ei])
                        self.gather_head(ue, self.VC[i], kvw, have, T, self.HP["v"][ei])
                    self.gather_head(ue, self.PQ, qw, h, T, self.HP["q"][ei])
                    self.rope_rows(ue, T, self.HP["q"][ei], self.ROPE_POS)
                    self.attention(ue, ei, T, 64, self.HP, self.PBIAS)
                    self.scatter_head(ue, self.HP["o"][ei], self.PATT, qw, h, T)
            self.region(att)

            self.region(lambda ue, ei, L=L: self.mm(ue, ei, T, qw, D, self.PATT, L["o"], self.PO))

            def mid(ue, ei, L=L, x_in=x_in):
                self.add(ue, ei, T, D, x_in, self.PO, self.PX1)
                self.rms(ue, ei, T, D, self.PX1, self.PXN, L["g2"])
            self.region(mid)

            def gate_up(ue, ei, L=L):
                self.mm(ue, ei, T, D, M_, self.PXN, L["gate"], self.PG, silu=True)
                self.mm(ue, ei, T, D, M_, self.PXN, L["up"], self.PU)
            self.region(gate_up)
            self.region(lambda ue, ei: self.elt(ue, ei, T, M_, self.PG, self.PU, self.PGU, UE_MODE.ELTWISE_MUL))
            self.region(lambda ue, ei, L=L: self.mm(ue, ei, T, M_, D, self.PGU, L["down"], self.PD))

            def tail(ue, ei, g=self.LMW[i + 1]["g1"]):
                self.add(ue, ei, T, D, self.PX1, self.PD, self.PX2)
                self.rms(ue, ei, T, D, self.PX2, self.PXN, g)
            self.region(tail)

        # odd expert layers attend to the prefix K/V through their own projections
        def cross(ue, ei):
            n = 0
            for i in range(1, self.EL, 2):
                for name, src, dst in (("k", self.KC, self.XK), ("v", self.VC, self.XV)):
                    self.mm(ue, ei, T, kvw, kvw, src[i], self.AEW[i][name], dst[i], rot=(n * NKV) % self.NE)
                    n += 1
        self.region(cross)

    # ------------------------------------------------------------------
    # Action expert: one flow step
    # ------------------------------------------------------------------
    def emit_flow_step(self, s: int) -> None:
        A, T, EP, EM, NQ, NKV = self.A, self.T, self.EP, self.EM, self.LQ, self.LKV
        kvw, qw, grp = NKV * HD, NQ * HD, NQ // NKV
        self.region(lambda ue, ei: self.mm(ue, ei, A, self.ADP, EP, self.X[s], self.AIN_W, self.AIN, C=self.AIN_B))
        self.region(lambda ue, ei: self.mm(ue, ei, A, EP, EP, self.AIN, self.TIN_W, self.TM, C=self.TIN_B[s]))

        def time_silu(ue, ei):
            r0, m = self._split(A * EP // 64, ei)
            if m:
                silu_core_dram(ue, M=m, N=64, A_DRAM_ADDR=self.TM + r0 * 64 * _BPE,
                               OUTPUT_DRAM_ADDR=self.TS + r0 * 64 * _BPE, IDENTITY_DRAM_ADDR=self.IDENTITY,
                               gpr_M_reg=self._prime_M(ue, m))
        self.region(time_silu)
        self.region(lambda ue, ei: self.mm(ue, ei, A, EP, EP, self.TS, self.TOUT_W, self.EH0, C=self.TOUT_B))
        self.region(lambda ue, ei: self.rms(ue, ei, A, EP, self.EH0, self.EN, self.AEW[0]["g1"]))

        for i, L in enumerate(self.AEW):
            even = i % 2 == 0
            x_in = self.EH0 if i == 0 else self.E2
            next_norm = (self.EN, self.AEW[i + 1]["g1"]) if i + 1 < self.EL else (self.FN, self.AE_NORM)

            def qkv(ue, ei, L=L, even=even):
                self.mm(ue, ei, A, EP, qw, self.EN, L["q"], self.EQ, rot=(2 * NKV) % self.NE)
                if even:
                    self.mm(ue, ei, A, EP, kvw, self.EN, L["k"], self.EK, rot=0)
                    self.mm(ue, ei, A, EP, kvw, self.EN, L["v"], self.EV, rot=NKV % self.NE)
            self.region(qkv)

            def att_self(ue, ei, i=i):
                h0, n = self._split(NQ, ei)
                have = None
                tail_off = T * HD * _BPE                              # action rows sit after the prefix rows
                for h in range(h0, h0 + n):
                    if h // grp != have:
                        have = h // grp
                        self.gather_head(ue, self.KC[i], kvw, have, T, self.HS["k"][ei])
                        self.gather_head(ue, self.EK, kvw, have, A, self.HS["k"][ei] + tail_off)
                        self.rope_rows(ue, A, self.HS["k"][ei] + tail_off, self.ROPE_POS + T * 2 * HD * _BPE)
                        self.gather_head(ue, self.VC[i], kvw, have, T, self.HS["v"][ei])
                        self.gather_head(ue, self.EV, kvw, have, A, self.HS["v"][ei] + tail_off)
                    self.gather_head(ue, self.EQ, qw, h, A, self.HS["q"][ei])
                    self.rope_rows(ue, A, self.HS["q"][ei], self.ROPE_POS + T * 2 * HD * _BPE)
                    self.attention(ue, ei, A, self.S_SEQ, self.HS, self.SBIAS)
                    self.scatter_head(ue, self.HS["o"][ei], self.EATT, qw, h, A)

            def att_cross(ue, ei, i=i):
                h0, n = self._split(NQ, ei)
                have = None
                for h in range(h0, h0 + n):
                    if h // grp != have:
                        have = h // grp
                        self.gather_head(ue, self.XK[i], kvw, have, T, self.HC["k"][ei])
                        self.gather_head(ue, self.XV[i], kvw, have, T, self.HC["v"][ei])
                    self.gather_head(ue, self.EQ, qw, h, A, self.HC["q"][ei])
                    self.rope_rows(ue, A, self.HC["q"][ei], self.ROPE_POS)
                    self.attention(ue, ei, A, 64, self.HC, self.CBIAS)
                    self.scatter_head(ue, self.HC["o"][ei], self.EATT, qw, h, A)
            self.region(att_self if even else att_cross)

            self.region(lambda ue, ei, L=L: self.mm(ue, ei, A, qw, EP, self.EATT, L["o"], self.EO))

            def mid(ue, ei, L=L, x_in=x_in):
                self.add(ue, ei, A, EP, x_in, self.EO, self.E1)
                self.rms(ue, ei, A, EP, self.E1, self.EN, L["g2"])
            self.region(mid)

            def gate_up(ue, ei, L=L):
                self.mm(ue, ei, A, EP, EM, self.EN, L["gate"], self.EG, silu=True)
                self.mm(ue, ei, A, EP, EM, self.EN, L["up"], self.EU)
            self.region(gate_up)
            self.region(lambda ue, ei: self.elt(ue, ei, A, EM, self.EG, self.EU, self.EGU, UE_MODE.ELTWISE_MUL))
            self.region(lambda ue, ei, L=L: self.mm(ue, ei, A, EM, EP, self.EGU, L["down"], self.EDN))

            def tail(ue, ei, nn=next_norm):
                self.add(ue, ei, A, EP, self.E1, self.EDN, self.E2)
                self.rms(ue, ei, A, EP, self.E2, nn[0], nn[1])
            self.region(tail)

        self.region(lambda ue, ei: self.mm(ue, ei, A, EP, self.ADP, self.FN, self.AOUT_W, self.VELDT[s], C=self.AOUT_B))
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

    def write_inputs(self, patches: torch.Tensor, state32: torch.Tensor, noise: torch.Tensor) -> None:
        """patches (cams, 48, 3072), normalised state (32,), noise (50, 32)."""
        self._write_bf16(self.PIX, patches)
        self._write_bf16(self.STATE_IN, self._pad(state32, rows=self.ADP))
        self._write_bf16(self.X[0], self._pad(noise, rows=self.A, cols=self.ADP))
        z = torch.zeros(self.VD)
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

    def read_actions_norm(self) -> torch.Tensor:
        return self._read_bf16(self.X[self.STEPS], self.A, self.ADP)[:, :6]

    def read_stages(self) -> dict:
        """Every stage the package's golden file names, read back from DRAM (real rows only)."""
        out = {}
        post = self._read_bf16(self.VPOST, self.VROWS, self.VD)
        px0 = self._read_bf16(self.PX0, self.T, self.LD)
        for c, name in enumerate(("top", "wrist")):
            out[f"vision_{name}"] = post[c * self.VT:c * self.VT + self.VP]
            out[f"tokens_{name}"] = px0[c * self.TOK:(c + 1) * self.TOK] / math.sqrt(self.LD)
        out["prefix_in"] = px0
        for i in range(self.LL):
            out[f"prefix_k{i}"] = self._read_bf16(self.KC[i], self.T, self.LKV * HD).reshape(self.T, self.LKV, HD)
            out[f"prefix_v{i}"] = self._read_bf16(self.VC[i], self.T, self.LKV * HD).reshape(self.T, self.LKV, HD)
        for s in range(self.STEPS):
            out[f"velocity{s}"] = self._read_bf16(self.VELDT[s], self.A, self.ADP)[:, :self.AD] * (-self.STEPS)
        out["actions_norm"] = self.read_actions_norm()
        return out


# ---------------------------------------------------------------------------
# Bring-up shared by the test and a policy server
# ---------------------------------------------------------------------------

def bring_up(dev: str, engines: str | int, model: "ref.X14LidReference | None" = None):
    """Device init in the one order that is safe, then weights + activations.
    model given: weights from the package (the caller compiles next). model None: everything from
    x14_lid_bin/, programs included. Returns (engine, host io, program address or None)."""
    port_cfg = ref.load_port_config()
    meta = read_params_meta() if model is None else None
    set_dma_device(dev)
    user_dma_core.configure_clock_from_hardware()
    _original_print(user_dma_core.hardware_info_summary())
    cores = user_dma_core.ANDROMEDA_CORE_COUNT or 1
    n = cores if engines == "max" else int(engines)
    assert 1 <= n <= cores, f"engines = {n}: the board has {cores}"
    ue = X14LidEngine(port_cfg, meta["model_cfg"] if model is None else model.cfg, num_engines=n)
    ue.software_reset()                 # before any weight is in DRAM: its self-test writes at the DRAM start
    if ue.sched is not None:
        ue.sched.preclear_flags()
    if model is None:
        ue.load_params(meta)
        ue.tensor_init()
        return ue, ref.HostIO(meta["stats"]), ue.load_programs()
    ue.weight_init(model)
    ue.tensor_init()
    return ue, model.io, None


class X14LidPolicy:
    """One loaded board: decide() is a whole decision."""

    def __init__(self, ue: X14LidEngine, io: "ref.HostIO", prog_addr: int):
        self.ue, self.io, self.prog_addr = ue, io, prog_addr

    def decide(self, top_rgb, wrist_rgb, state, noise=None, timeout: float = 30.0) -> np.ndarray:
        """Two 480x640x3 uint8 frames + (6,) joint values -> (50, 6) actions. noise: (50, 32), drawn if None."""
        ue = self.ue
        patches = torch.stack([self.io.preprocess(top_rgb), self.io.preprocess(wrist_rgb)])
        noise = torch.randn(ue.A, ue.AD) if noise is None else torch.as_tensor(noise).float()
        ue.write_inputs(patches, self.io.normalize_state(state), noise)
        ue.execute(self.prog_addr, timeout)
        return self.io.unnormalize_actions(ue.read_actions_norm()).numpy()

    @property
    def last_device_seconds(self) -> float:
        return self.ue.last_device_seconds


def open_policy(dev: str = "xdma0", engines: str | int = "max") -> X14LidPolicy:
    """Load the board from x14_lid_bin/ (no weights file, no compile) and return a ready policy."""
    global _SILENT_MODE
    _SILENT_MODE = True
    ue, io, prog_addr = bring_up(dev, engines, model=None)
    return X14LidPolicy(ue, io, prog_addr)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    import argparse
    ap = argparse.ArgumentParser(description="x14 lid policy on the accelerator: correctness per stage + timing.")
    ap.add_argument("--dev", default="xdma0")
    ap.add_argument("--engines", default="max", help="engines to run on: a number, or max for every engine on the board")
    ap.add_argument("--runs", type=int, default=5, help="timed runs after the first")
    ap.add_argument("--frame", type=int, default=0, choices=(0, 1), help="which golden frame to run")
    ap.add_argument("--profile", action="store_true", help="time vision / prefix / denoise separately")
    ap.add_argument("--min-snr", type=float, default=20.0, help="pass mark for the action chunk, dB vs the host reference")
    ap.add_argument("--rows", type=int, default=5, help="action rows to print")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                    help="skip the weights file and the compile: load x14_lid_bin/ (error if missing or stale)")
    args = ap.parse_args()
    if args.run_from_bin and args.profile:
        ap.error("--profile always compiles; it cannot be combined with --run-from-bin")

    port_cfg = ref.load_port_config()
    _original_print(f"[reference] {ref.package_dir(port_cfg)}  frame {args.frame}")
    model = ref.X14LidReference(hw_gelu=True)
    golden = ref.load_golden()
    top, wrist, state, noise = ref.golden_inputs(golden, args.frame)
    want = model.run(top, wrist, state, noise)
    gold = {k: golden[f"frame{args.frame}.{k}"].float() for k in want}
    patches = torch.stack([want["patches_top"], want["patches_wrist"]])
    state32 = model.normalize_state(state)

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
                ue.write_inputs(patches, state32, noise)
                ue.execute(pa)
                times.append(ue.last_device_seconds)
            t, f = float(np.median(times[1:])) * 1e3, ue._flops
            dt, gf = t - prev_t, (f - prev_f) / 1e9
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
    for _ in range(1 + args.runs):
        ue.write_inputs(patches, state32, noise)
        ue.execute(prog_addr)
        wall.append(ue.last_wall_seconds)
        dev.append(ue.last_device_seconds)
    hw_s = float(np.median(dev[1:]) if len(dev) > 1 else dev[0])
    _original_print(f"  Decision (device): first {dev[0] * 1e3:.1f} ms, steady {hw_s * 1e3:.1f} ms "
                    f"(host wall {np.median(wall[1:] or wall) * 1e3:.1f} ms)")

    got = ue.read_stages()
    got["actions"] = model.unnormalize_actions(got["actions_norm"])
    _original_print(f"\n  {'stage':14s} {'SNR dB':>8s} {'cos':>8s}   (vs the host reference with the device GELU)")
    stage_snr = {}
    for k in got:
        s, c = ref.snr_db(want[k], got[k]), ref.cos_sim(want[k], got[k])
        stage_snr[k] = s
        bad = "" if math.isfinite(s) else "   <-- not finite"
        _original_print(f"  {k:14s} {s:8.1f} {c:8.4f}{bad}")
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
        "stages": [{"name": "x14_lid (vision + prefix + 2 flow steps, one program)", "hw_s": hw_s, "gflop": gflop,
                    "gflops": gflops, "pct_peak": pct}],
        "total_hw_s": hw_s, "total_gflop": gflop, "avg_gflops": gflops, "avg_pct_peak": pct,
        "hw_runs": len(dev), "first_hw_s": float(dev[0]),
        "dram_weight_regions": [[int(ue._params_dram_base), int(ue.params_end)]]}
    _original_print("TEST_RESULT:" + json.dumps(results))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
