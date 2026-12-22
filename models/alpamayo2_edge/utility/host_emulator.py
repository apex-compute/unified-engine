"""Host emulator (no board): runs alpamayo2_edge_test.main() against a torch model of the engine ops.

Fake `user_dma_core`, `nn_lib` and `multi_engine_shard` are injected BEFORE the test module is
imported, so the real device layer is never imported. What it checks:
  * every address / stride / shard offset / mask / slot the port computes (ops execute on a
    byte-addressed model of the tensor arenas, which start as NaN so unwritten reads show up);
  * a runtime register always equals the static dimension it overrides;
  * multi-engine: the master/worker round protocol, that a worker only runs inside its own round,
    that private windows are touched by their owner only, and -- the race detector -- that inside
    a round no engine reads or writes a byte another engine writes.
What it cannot check: that a hardware op behaves the way this file assumes it does.

  python alpamayo2_edge/utility/host_emulator.py --host-vision            # 8 engines (mock reports 8 cores)
  python alpamayo2_edge/utility/host_emulator.py --host-vision --engines 1
  A2E_TEST_MODULE=<module> selects the test module (default alpamayo2_edge_test).
"""
import enum
import importlib
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

_MODEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(_MODEL)))
import quant_lib
from storage_format import StorageFormat, TensorFormats     # plain data classes, no hardware


def _dtype(fmt):
    """Storage format of an operand (None = bf16) -> torch dtype."""
    return torch.float16 if fmt == StorageFormat.FP16 else torch.bfloat16

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAN_BITS = 0x7FC0
CORES = int(os.environ.get("A2E_MOCK_CORES", "8"))
WINDOW = 512 << 20
DRAM_INSTRUCTION_ADDR = 0xDEAD0000


class TYPE(enum.IntEnum):
    IF4 = 1


class UE_MODE(enum.IntEnum):
    ELTWISE_MUL = 2
    ELTWISE_ADD = 4
    MUL_BROADCAST = 6
    ADD_BROADCAST = 10
    ELTWISE_SUB = 13


# ----------------------------------------------------------------------------- memory + races

class Mem:
    """Tensor DRAM: the model arena plus every engine's private tensor window."""

    def __init__(self):
        self.regions = []            # (base, size_bytes, int16 tensor, owner engine or None)

    def add(self, base, size, owner=None):
        self.regions.append((base, size, torch.full((size // 2,), NAN_BITS, dtype=torch.int16), owner))

    def find(self, addr, nbytes, who, what):
        for base, size, data, owner in self.regions:
            if base <= addr < base + size:
                assert addr + nbytes <= base + size, f"{what} runs off its region @0x{addr:X}+{nbytes}"
                assert (addr - base) % 2 == 0
                assert owner is None or who is None or owner == who, \
                    f"engine {who} {what} engine {owner}'s private window @0x{addr:X}"
                return data, (addr - base) // 2
        return None, None

    def holds(self, addr):
        return any(base <= addr < base + size for base, size, _, _ in self.regions)


class Race:
    """Inside a round: per-engine read / write byte intervals; checked at join."""

    def __init__(self):
        self.active, self.cur, self.rounds, self.checked = False, 0, 0, 0
        self.w, self.r = {}, {}

    def log(self, table, e, starts, length):
        if self.active:
            table.setdefault(e, []).append((np.asarray(starts, dtype=np.int64).reshape(-1), int(length)))

    @staticmethod
    def _merged(batches):
        if not batches:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        s = np.concatenate([b[0] for b in batches])
        e = np.concatenate([b[0] + b[1] for b in batches])
        order = np.argsort(s, kind="stable")
        s, e = s[order], np.maximum.accumulate(e[order])
        new = np.ones(len(s), bool)
        new[1:] = s[1:] > e[:-1]
        idx = np.flatnonzero(new)
        return s[idx], e[np.append(idx[1:] - 1, len(s) - 1)]

    def check(self):
        writes = {e: self._merged(b) for e, b in self.w.items()}
        touched = {e: self._merged(self.w.get(e, []) + self.r.get(e, [])) for e in set(self.w) | set(self.r)}
        for a, (ws, we) in writes.items():
            if not len(ws):
                continue
            for b, (xs, xe) in touched.items():
                if a == b or not len(xs):
                    continue
                i = np.searchsorted(ws, xe, side="left") - 1
                hit = (i >= 0) & (we[np.maximum(i, 0)] > xs)
                if hit.any():
                    k = int(np.flatnonzero(hit)[0])
                    raise AssertionError(f"RACE in round {self.rounds}: engine {b} touches 0x{int(xs[k]):X}..0x{int(xe[k]):X}, "
                                         f"which engine {a} writes in the same round")
        self.checked += 1
        self.w, self.r = {}, {}


MEM, RACE, PARAMS, DEQ = Mem(), Race(), {}, {}


class UnifiedEngine:
    def __init__(self, params_dram_base=0, tensor_dram_base=0, program_dram_base=0, device_name=None, _idx=0, **kw):
        self.idx = _idx
        self.pb, self.tb, self.gb = params_dram_base, tensor_dram_base, program_dram_base
        self._p, self._t, self._g = self.pb, self.tb, self.gb
        self.h2c_device = "mock"
        self._clock_period_ns = 5.0
        self.sram, self.regs, self._rc = {}, {}, 1
        if _idx == 0:
            MEM.add(self.tb, self.gb - self.tb)

    # --- allocators
    def get_params_dram_addr(self): return self._p
    def allocate_params_dram(self, n): a = self._p; self._p += n; return a
    def get_params_dram_usage(self): return self._p - self.pb
    def get_tensor_dram_addr(self): return self._t
    def allocate_tensor_dram(self, n, label=None, align_bytes=64):
        assert self.idx == 0, "worker tensor allocations go through the PrivateArena"
        self._t = -(-self._t // align_bytes) * align_bytes
        a = self._t; self._t += n; assert n % 2 == 0; return a
    def get_program_dram_addr(self): return self._g
    def allocate_program_dram(self, n, label=None): a = self._g; self._g += n; return a
    def get_program_dram_usage(self): return self._g - self.gb

    # --- device-side memory access (logged for the race detector)
    def _turn(self):
        assert (self.idx == RACE.cur) if RACE.active else (self.idx == 0), \
            f"engine {self.idx} runs an op outside its round (active={RACE.active}, turn={RACE.cur})"

    def rd(self, addr, n, log=True, fmt=None, raw=False):
        """fmt: the storage format the op reads this operand as (bf16 when None). raw: the 16-bit
        words as they are (memory copies do not interpret them)."""
        self._turn()
        dt = _dtype(fmt)
        data, o = MEM.find(addr, n * 2, self.idx, "reads")
        if data is None:
            base = max(a for a in PARAMS if a <= addr)      # a read may start inside a stored tensor (bias shard)
            t, off = PARAMS[base], (addr - base) // 2
            assert (addr - base) % 2 == 0 and t.numel() >= off + n, f"param read {n} @0x{addr:X} runs past the tensor @0x{base:X}"
            if raw:
                return t.flatten()[off:off + n].contiguous().view(torch.int16).clone()
            assert t.dtype == dt, f"param @0x{base:X} is stored as {t.dtype} but read as {dt}"
            return t.flatten()[off:off + n].to(DEV).float()
        if log:
            RACE.log(RACE.r, self.idx, [addr], n * 2)
        return data[o:o + n].clone() if raw else data[o:o + n].view(dt).to(DEV).float()

    def wr(self, addr, t, fmt=None, raw=False):
        self._turn()
        t = t.flatten().cpu() if raw else t.flatten().to(_dtype(fmt)).cpu().view(torch.int16)
        data, o = MEM.find(addr, t.numel() * 2, self.idx, "writes")
        assert data is not None, f"device write outside the tensor arenas @0x{addr:X}"
        RACE.log(RACE.w, self.idx, [addr], t.numel() * 2)
        data[o:o + t.numel()] = t

    # --- host DMA
    def dma_to_accelerator_memory(self, addr, data):
        assert data.dtype in (torch.bfloat16, torch.float16)
        if MEM.holds(addr):
            flat = data.flatten()
            store, o = MEM.find(addr, flat.numel() * 2, None, "host write")
            store[o:o + flat.numel()] = flat.contiguous().view(torch.int16)
        else:
            PARAMS[addr] = data.flatten().clone()

    def dma_from_accelerator_memory(self, addr, shape, dtype=None):
        n = 1
        for s in shape:
            n *= s
        store, o = MEM.find(addr, n * 2, None, "host read")
        return store[o:o + n].view(torch.bfloat16 if dtype is None else dtype).reshape(shape).clone()

    def dma_write(self, device, addr, data, size):
        if addr == DRAM_INSTRUCTION_ADDR:
            return
        PARAMS[addr] = bytes(data) if isinstance(data, (bytes, bytearray)) else bytes(data.numpy().tobytes())

    def weight(self, W, N, K, fmt=None):
        """Rows of an IF4 pack (data_addr, scale_addr) or a bf16 weight. A shard address is
        resolved against the pack that contains it, so shard offset arithmetic is checked too."""
        if isinstance(W, tuple):
            d_addr, s_addr = W
            base = max(a for a in DEQ if a[0] <= d_addr)
            full = DEQ[base]
            assert full.shape[1] == K, f"IF4 pack K={full.shape[1]} used with K={K}"
            off = (d_addr - base[0]) * 2
            assert off % K == 0, "IF4 data shard does not start on a row"
            c0 = off // K
            assert (s_addr - base[1]) == (c0 * K // 64) * 2, "IF4 scale shard offset does not match the data shard"
            assert c0 + N <= full.shape[0], "IF4 shard runs past the weight"
            return full[c0:c0 + N].to(DEV).float()
        base = max(a for a in PARAMS if a <= W)
        t = PARAMS[base]
        assert t.dtype == _dtype(fmt), f"weight @0x{base:X} is stored as {t.dtype} but read as {_dtype(fmt)}"
        off = (W - base) // 2
        assert (W - base) % (2 * K) == 0 and off + N * K <= t.numel(), \
            f"weight shard @0x{W:X} ({N}x{K}) does not sit on rows of the tensor @0x{base:X} ({t.numel()} elements)"
        return t[off:off + N * K].to(DEV).float().reshape(N, K)

    # --- regs / flags
    def reset_isa_reg_counter(self): self._rc = 1
    def alloc_isa_reg(self):
        r = self._rc; self._rc += 1; assert r <= 63; return r
    def release_isa_reg(self): self._rc -= 1
    def generate_instruction_add_set(self, r, v): self.regs[r] = v

    def _reg(self, r, static, what):
        if r is not None:
            assert self.regs[r] == static, f"{what}: register holds {self.regs[r]}, static arg is {static}"

    # --- ops
    def matmat_mul_core(self, M, K, N, A_DRAM_ADDR, B_DRAM_ADDR, OUTPUT_DRAM_ADDR, softmax_enable=False, C_DRAM_ADDR=None,
                        bias_mode="broadcast_N", is_B_quantized=False, data_type=None, SCALE_DRAM_ADDR=None,
                        gelu_enable=False, silu_enable=False, clamp_enable=False, clamp_min=0.0, clamp_max=float("inf"),
                        gpr_M_reg=None, gpr_K_reg=None, gpr_N_reg=None, gpr_out_row_stride_reg=None,
                        strip_cols=None, strip_out_stride=None, formats=None, softmax_epsilon=None):
        fa, fb, fo, fc = [getattr(formats, k, None) for k in ("a", "b", "output", "bias")]
        for r, v, w in ((gpr_M_reg, M, "M"), (gpr_K_reg, K, "K"), (gpr_N_reg, N, "N")):
            self._reg(r, v, w)
        assert K % 64 == 0, f"K={K}"
        if softmax_enable:
            assert N % 64 == 0
        A = self.rd(A_DRAM_ADDR, M * K, fmt=fa).reshape(M, K)
        if is_B_quantized:
            assert data_type == TYPE.IF4 and K <= 8192
            W = self.weight((B_DRAM_ADDR, SCALE_DRAM_ADDR), N, K)
        elif MEM.holds(B_DRAM_ADDR):
            W = self.rd(B_DRAM_ADDR, N * K, fmt=fb).reshape(N, K)
        else:
            W = self.weight(B_DRAM_ADDR, N, K, fb)
        Y = A @ W.T
        if C_DRAM_ADDR is not None:
            Y = Y + (self.rd(C_DRAM_ADDR, N, fmt=fc) if bias_mode == "broadcast_N" else self.rd(C_DRAM_ADDR, M * N, fmt=fc).reshape(M, N))
        if softmax_enable:
            if softmax_epsilon is None:
                Y = torch.softmax(Y, -1)
            else:                               # LALU param_a: exp / (eps + sum(exp))
                e = torch.exp(Y - Y.amax(-1, keepdim=True))
                Y = e / (softmax_epsilon + e.sum(-1, keepdim=True))
        if gelu_enable:
            Y = Y * torch.sigmoid(1.702 * Y)
        if silu_enable:
            Y = F.silu(Y)
        if clamp_enable:
            Y = Y.clamp(clamp_min, clamp_max)
        if strip_cols is not None:
            stride = self.regs[gpr_out_row_stride_reg]
            assert stride == (N // strip_cols) * strip_out_stride
            cols = (torch.arange(N) // strip_cols) * strip_out_stride + torch.arange(N) % strip_cols
            self._scatter(OUTPUT_DRAM_ADDR, Y, stride, cols, fo)
        elif gpr_out_row_stride_reg is not None:
            assert OUTPUT_DRAM_ADDR % 8 == 0, "row-stride write-back needs an 8-byte aligned output (HW-proven at 144 B head offsets)"
            self._scatter(OUTPUT_DRAM_ADDR, Y, self.regs[gpr_out_row_stride_reg], torch.arange(N), fo)
        else:
            self.wr(OUTPUT_DRAM_ADDR, Y, fo)

    def quantized_matmat_core(self, M, K, N, A_DRAM_ADDR, B_DRAM_ADDR, OUTPUT_DRAM_ADDR, SCALE_DRAM_ADDR, data_type=None,
                              clamp_enable=False, clamp_min=0.0, clamp_max=float("inf")):
        """Fused 1-pass IF4 matmul, static path (the port uses it at M == 1 only)."""
        assert M == 1 and data_type == TYPE.IF4 and K % 64 == 0 and N % 64 == 0 and K <= 8192
        Y = self.rd(A_DRAM_ADDR, K).reshape(1, K) @ self.weight((B_DRAM_ADDR, SCALE_DRAM_ADDR), N, K).T
        if clamp_enable:
            Y = Y.clamp(clamp_min, clamp_max)
        self.wr(OUTPUT_DRAM_ADDR, Y)

    def _scatter(self, addr, Y, stride, cols, fmt=None, raw=False):
        self._turn()
        M = Y.shape[0]
        span = (M - 1) * stride + int(cols.max()) + 1
        data, o = MEM.find(addr, span * 2, self.idx, "writes")
        assert data is not None, f"device write outside the tensor arenas @0x{addr:X}"
        idx = (torch.arange(M)[:, None] * stride + cols[None, :]).flatten() + o
        data[idx] = Y.flatten().cpu() if raw else Y.flatten().to(_dtype(fmt)).cpu().view(torch.int16)
        lo, hi = int(cols.min()), int(cols.max()) + 1
        RACE.log(RACE.w, self.idx, addr + (np.arange(M) * stride + lo) * 2, (hi - lo) * 2)

    def layer_norm_core_dram(self, M, N, A_DRAM_ADDR, OUTPUT_DRAM_ADDR, GAMMA_DRAM_ADDR=None, BETA_DRAM_ADDR=None,
                             epsilon=None, **kw):
        assert not kw, f"unmodelled layer_norm arguments {list(kw)}"
        x = self.rd(A_DRAM_ADDR, M * N).reshape(M, N)
        eps = 1e-6 if epsilon is None else epsilon
        self.wr(OUTPUT_DRAM_ADDR, F.layer_norm(x, (N,), self.rd(GAMMA_DRAM_ADDR, N), self.rd(BETA_DRAM_ADDR, N), eps))

    def rms_norm_core_dram(self, M, N, A_DRAM_ADDR, OUTPUT_DRAM_ADDR, GAMMA_DRAM_ADDR, gpr_M_reg=None, epsilon=None):
        self._reg(gpr_M_reg, M, "rms M")
        x = self.rd(A_DRAM_ADDR, M * N).reshape(M, N)
        eps = 1e-5 if epsilon is None else epsilon
        self.wr(OUTPUT_DRAM_ADDR, self.rd(GAMMA_DRAM_ADDR, N) * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    def rope_hf_core_dram_gqa(self, M, group_size, N, input_dram_addr, output_dram_addr, cos_dram_addr, sin_dram_addr, gpr_M_reg=None):
        self._reg(gpr_M_reg, M, "rope M")
        assert sin_dram_addr == cos_dram_addr + N * 2
        x = self.rd(input_dram_addr, M * group_size * N).reshape(M, group_size, N)
        tab = self.rd(cos_dram_addr, M * 2 * N).reshape(M, 1, 2 * N)
        rot = torch.cat([x[..., N // 2:], x[..., : N // 2]], -1)
        self.wr(output_dram_addr, x * tab[..., :N] + rot * tab[..., N:])

    def eltwise_core_dram(self, M, N, dram_a, dram_b, dram_out, mode, gpr_M_reg=None, scalar=None, formats=None):
        fa, fb, fo = [getattr(formats, k, None) for k in ("a", "b", "output")]
        self._reg(gpr_M_reg, M, "eltwise M")
        a = self.rd(dram_a, M * N, fmt=fa)
        if mode == UE_MODE.MUL_BROADCAST:
            y = a * scalar
        else:
            b = self.rd(dram_b, M * N, fmt=fb)
            y = a + b if mode == UE_MODE.ELTWISE_ADD else a - b if mode == UE_MODE.ELTWISE_SUB else a * b
        self.wr(dram_out, y, fo)

    def bf16_transpose_core(self, M, N, INPUT_DRAM_ADDR, OUTPUT_DRAM_ADDR, IDENTITY_DRAM_ADDR=None, gpr_M_reg=None):
        self._reg(gpr_M_reg, M, "transpose M")
        assert torch.equal(self.rd(IDENTITY_DRAM_ADDR, 4096).reshape(64, 64), torch.eye(64, device=DEV))
        self.wr(OUTPUT_DRAM_ADDR, self.rd(INPUT_DRAM_ADDR, M * N).reshape(M, N).T.contiguous())

    def accelerator_memory_to_sram(self, accelerator_dram_address, sram_address, element_size, stride_bytes_per_chunk=0, stride_jump_bytes=0):
        assert element_size <= 262144 and element_size % 64 == 0, f"SRAM load of {element_size} elements"
        if stride_bytes_per_chunk:
            assert stride_bytes_per_chunk % 32 == 0 and stride_jump_bytes % 2 == 0
            ce, je = stride_bytes_per_chunk // 2, stride_jump_bytes // 2
            chunks = element_size // ce
            span = self.rd(accelerator_dram_address, (chunks - 1) * je + ce, log=False, raw=True)
            span = F.pad(span, (0, chunks * je - span.numel()))
            self.sram[sram_address] = span.reshape(chunks, je)[:, :ce].reshape(-1)
            RACE.log(RACE.r, self.idx, accelerator_dram_address + np.arange(chunks) * stride_jump_bytes, stride_bytes_per_chunk)
        else:
            self.sram[sram_address] = self.rd(accelerator_dram_address, element_size, raw=True)

    def sram_to_accelerator_memory(self, sram_address, accelerator_dram_address, element_size, stride_bytes_per_chunk=0, stride_jump_bytes=0):
        assert self.sram[sram_address].numel() == element_size
        if stride_bytes_per_chunk:      # whole 128-byte lines only (a chunk starting or ending inside a line corrupts on HW)
            assert stride_bytes_per_chunk % 128 == 0 and stride_jump_bytes % 128 == 0 and accelerator_dram_address % 128 == 0
            ce, je = stride_bytes_per_chunk // 2, stride_jump_bytes // 2
            self._scatter(accelerator_dram_address, self.sram[sram_address].reshape(-1, ce), je, torch.arange(ce), raw=True)
            return
        self.wr(accelerator_dram_address, self.sram[sram_address], raw=True)


# ----------------------------------------------------------------------------- nn_lib

def eltwise_add_core_dram(ue, size, A_DRAM_ADDR, B_DRAM_ADDR, OUTPUT_DRAM_ADDR):
    ue.wr(OUTPUT_DRAM_ADDR, ue.rd(A_DRAM_ADDR, size) + ue.rd(B_DRAM_ADDR, size))


def layer_norm_core_dram_post_add(ue, M, N, A_DRAM_ADDR, B_DRAM_ADDR, ADDOUTPUT_DRAM_ADDR, NORMOUTPUT_DRAM_ADDR,
                                  GAMMA_DRAM_ADDR=None, BETA_DRAM_ADDR=None, *, epsilon=None):
    s = ue.rd(A_DRAM_ADDR, M * N) + ue.rd(B_DRAM_ADDR, M * N)
    ue.wr(ADDOUTPUT_DRAM_ADDR, s)
    eps = 1e-6 if epsilon is None else epsilon
    ue.wr(NORMOUTPUT_DRAM_ADDR, F.layer_norm(s.reshape(M, N), (N,), ue.rd(GAMMA_DRAM_ADDR, N), ue.rd(BETA_DRAM_ADDR, N), eps))


# ----------------------------------------------------------------------------- multi_engine_shard

def model_multicore_layout(num_engines, model_bytes=2 << 30, **kw):
    assert 1 <= num_engines <= CORES and model_bytes % (16 << 20) == 0
    assert num_engines * WINDOW + model_bytes <= 8 << 30, "private windows + model map exceed the 8 GiB board"
    return [(i * WINDOW, WINDOW) for i in range(num_engines)], num_engines * WINDOW


class PrivateArena:
    def __init__(self, num_engines, windows=None, isa_bytes=16 << 20, tensor_bytes=16 << 20, **kw):
        assert len(windows) == num_engines and isa_bytes + tensor_bytes + (16 << 20) <= WINDOW
        self.num_engines, self.tensor_bytes, self.isa_bytes = num_engines, tensor_bytes, isa_bytes
        self.tensor_base = [b + n - tensor_bytes for b, n in windows]
        self.isa_base = [t - isa_bytes for t in self.tensor_base]
        self.weight_base = [b for b, _ in windows]
        self._cur = list(self.tensor_base)
        for e, t in enumerate(self.tensor_base):
            MEM.add(t, tensor_bytes, owner=e)

    def alloc_tensor(self, e, size, what):
        addr = (self._cur[e] + 63) & ~63
        if addr + size > self.tensor_base[e] + self.tensor_bytes:
            raise MemoryError(f"{what}: engine {e} private tensor window overflow")
        self._cur[e] = addr + size
        return addr

    def describe(self):
        return f"[mock arena] {self.num_engines} private windows, tensor {self.tensor_bytes >> 20} MB, ISA {self.isa_bytes >> 20} MB each"


class MultiEngineScheduler:
    def __init__(self, primary, num_engines=2, arena=None, handshake=None, region_rendezvous=None, **kw):
        assert handshake == "four_phase" and region_rendezvous == "master_worker" and arena is not None
        self.primary, self.num_engines = primary, num_engines
        self.workers = [UnifiedEngine(params_dram_base=arena.weight_base[i], tensor_dram_base=arena.tensor_base[i],
                                      program_dram_base=arena.isa_base[i], _idx=i) for i in range(1, num_engines)]
        self.engines = [primary] + self.workers
        self._open, self._seen, self._progs, self.precleared = False, None, 0, False

    def worker_indices(self): return list(range(1, self.num_engines))
    def preclear_flags(self): self.precleared = True
    def begin_program(self):
        assert not self._open and not RACE.active
        self._open = True
    def finalize(self):
        assert self._open and not RACE.active, "finalize() inside an open round"
        self._open = False
        self._progs += 1
        return [(self._progs << 20) | i for i in self.worker_indices()]
    def start_workers(self, progs): assert self.precleared and len(progs) == self.num_engines - 1

    def release(self):
        assert not RACE.active, "release() inside an open round"
        RACE.active, RACE.cur, self._seen = True, 0, set()
        RACE.rounds += 1
    def begin_worker_round(self, e):
        assert RACE.active and RACE.cur == 0 and e not in self._seen
        RACE.cur = e
    def end_worker_round(self, e):
        assert RACE.cur == e
        self._seen.add(e)
        RACE.cur = 0
    def join(self):
        assert RACE.active and self._seen == set(self.worker_indices()), "a worker skipped the round"
        RACE.active = False
        RACE.check()


def _module(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m


_module("user_dma_core", UnifiedEngine=UnifiedEngine, TYPE=TYPE, UE_MODE=UE_MODE, UE_VECTOR_SIZE=64,
        DRAM_INSTRUCTION_ADDR=DRAM_INSTRUCTION_ADDR, ANDROMEDA_CORE_COUNT=CORES,
        set_dma_device=lambda *a, **k: None, configure_clock_from_hardware=lambda: 0.0)
# The Strassen section of the real nn_lib.py is pure composition of engine ops: run it as is.
_ST = {"torch": torch, "UE_MODE": UE_MODE, "TYPE": TYPE, "URAM_A_BASE": 0,
       "StorageFormat": StorageFormat, "TensorFormats": TensorFormats, "Callable": object}
_src = open(os.path.join(os.path.dirname(os.path.dirname(_MODEL)), "nn_lib.py")).read()
if "def strassen_levels" in _src:
    exec("from __future__ import annotations\n" + _src[_src.index("def strassen_levels"):_src.index("def store_weight")], _ST)
_module("nn_lib", eltwise_add_core_dram=eltwise_add_core_dram, layer_norm_core_dram_post_add=layer_norm_core_dram_post_add,
        **{k: v for k, v in _ST.items() if k.startswith("strassen")})
_module("multi_engine_shard", MultiEngineScheduler=MultiEngineScheduler, PrivateArena=PrivateArena,
        model_multicore_layout=model_multicore_layout)

sys.path.insert(0, _MODEL)
T = importlib.import_module(os.environ.get("A2E_TEST_MODULE", "alpamayo2_edge_test"))
E = T.Alpamayo2Edge_UnifiedEngine


def _qstore(self, pack):
    """Keep the dequantized weight next to its addresses (the device op reads rows of it)."""
    addrs = _qstore_real(self, pack)
    DEQ[addrs] = quant_lib.dequant("if4", pack[0], pack[1], pack[2], pack[3]).to(torch.bfloat16)
    return addrs


def _compile(self, name, emit, parallel=False):       # programs run eagerly when executed
    self.emit[name] = emit
    if name in self.defer:                            # --merge-front: part of the "front" stream
        return None
    self.prog[name] = emit
    if parallel and self.NE > 1:
        self.sched.begin_program()
        self.wprog[name] = self.sched.finalize()
    return 0


def _exec(self, name, timeout=0):
    if name in self.wprog:
        self.sched.start_workers(self.wprog[name])
    f0 = self._flops_acc
    with torch.no_grad():
        self.prog[name]()
    assert not RACE.active, f"program {name} ended inside a round"
    self.hw_us[name] = 0.0
    self.flops[name] = self._flops_acc - f0
    self.done_flops[name] = self.done_flops.get(name, 0) + self.flops[name]
    return 0.0


def _run_transient(self, emit, timeout=0):
    with torch.no_grad():
        emit()
    return 0.0


_qstore_real = E._qstore
E._qstore, E._compile, E._exec, E._run_transient = _qstore, _compile, _exec, _run_transient
sys.argv = ["emulator"] + sys.argv[1:]
try:
    T.main()
finally:
    print(f"[emulator] {RACE.rounds} rounds, {RACE.checked} race-checked")
