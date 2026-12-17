"""Host emulator (no board): runs springbok_test.main() against a torch model of the engine ops.

Fake `user_dma_core`, `ue_sram` and `multi_engine_shard` are injected BEFORE the test module is
imported, so the real device layer is never imported. What it checks:
  * every address / stride / shard offset / mask the port computes: ops execute on a byte-addressed
    model of the tensor arena (which starts as NaN, so a read of anything unwritten shows up) and
    of the two activation SRAM banks;
  * numerics: operands are read as bf16, computed in float32, stored as bf16; LayerNorm has no
    epsilon (a zero-variance row is NaN, as on the board); GELU is x * sigmoid(1.702 x);
  * a runtime register always equals the static dimension it overrides;
  * multi-engine: inside a region no engine reads or writes a byte another engine writes.
What it cannot check: that a hardware op behaves the way this file assumes it does.

  python models/springbok/utility/host_emulator.py                 # 8 engines (mock reports 8 cores)
  python models/springbok/utility/host_emulator.py --engines 1
  python models/springbok/utility/host_emulator.py --warm 32       # every history frame filled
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

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAN_BITS = 0x7FC0
CORES = int(os.environ.get("SPRINGBOK_MOCK_CORES", "8"))
BANK_EL = 4096 * 64                 # one activation bank, full depth
B_BASE = 0x80000


class UE_MODE(enum.IntEnum):
    ELTWISE_MUL = 2
    ELTWISE_ADD = 4
    MUL_BROADCAST = 6
    ADD_BROADCAST = 10
    ELTWISE_SUB = 13


# ----------------------------------------------------------------------------- memory + races

class Mem:
    """Tensor DRAM."""

    def __init__(self):
        self.regions = []            # (base, size_bytes, int16 tensor)

    def add(self, base, size):
        self.regions.append((base, size, torch.full((size // 2,), NAN_BITS, dtype=torch.int16)))

    def find(self, addr, nbytes, what):
        for base, size, data in self.regions:
            if base <= addr < base + size:
                assert addr + nbytes <= base + size, f"{what} runs off the tensor arena @0x{addr:X}+{nbytes}"
                assert (addr - base) % 2 == 0
                return data, (addr - base) // 2
        return None, None

    def holds(self, addr):
        return any(base <= addr < base + size for base, size, _ in self.regions)


class Race:
    """Inside a region: per-engine read / write byte intervals; checked at the barrier."""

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
                    raise AssertionError(f"RACE in region {self.rounds}: engine {b} touches 0x{int(xs[k]):X}..0x{int(xe[k]):X}, "
                                         f"which engine {a} writes in the same region")
        self.checked += 1
        self.w, self.r = {}, {}


MEM, RACE, PARAMS = Mem(), Race(), {}
OPS = {}


def _count(name):
    OPS[name] = OPS.get(name, 0) + 1


class UnifiedEngine:
    def __init__(self, params_dram_base=0, tensor_dram_base=0, program_dram_base=0, device_name=None, _idx=0, **kw):
        self.idx = _idx
        self._params_dram_base, self._tensor_dram_base, self._program_dram_base = params_dram_base, tensor_dram_base, program_dram_base
        self._p, self._t, self._g = params_dram_base, tensor_dram_base, program_dram_base
        self.sram = torch.full((2 * BANK_EL,), NAN_BITS, dtype=torch.int16)
        self.regs, self._isa_reg_counter = {}, 1
        if _idx == 0:
            MEM.add(tensor_dram_base, program_dram_base - tensor_dram_base)

    # --- allocators
    def get_params_dram_addr(self): return self._p
    def allocate_params_dram(self, n, label=None, align_bytes=64):
        self._p = -(-self._p // align_bytes) * align_bytes
        self._open_param = None                     # the next host write starts a new stored tensor
        a = self._p; self._p += n; return a
    def get_params_dram_usage(self): return self._p - self._params_dram_base
    def get_tensor_dram_addr(self): return self._t
    def allocate_tensor_dram(self, n, label=None, align_bytes=64):
        assert self.idx == 0
        self._t = -(-self._t // align_bytes) * align_bytes
        a = self._t; self._t += n; assert n % 2 == 0; return a
    def get_tensor_dram_usage(self): return self._t - self._tensor_dram_base
    def get_program_dram_addr(self): return self._g
    def allocate_program_dram(self, n, label=None, align_bytes=64): a = self._g; self._g += n; return a
    def get_program_dram_usage(self): return self._g - self._program_dram_base
    def software_reset(self, **kw): pass

    # --- device-side memory access (logged for the race detector)
    def _turn(self):
        assert (self.idx == RACE.cur) if RACE.active else (self.idx == 0), \
            f"engine {self.idx} runs an op outside its turn (active={RACE.active}, turn={RACE.cur})"

    def rd(self, addr, n, log=True, raw=False):
        self._turn()
        data, o = MEM.find(addr, n * 2, "read")
        if data is None:
            base = max(a for a in PARAMS if a <= addr)      # a read may start inside a stored tensor
            t, off = PARAMS[base], (addr - base) // 2
            assert (addr - base) % 2 == 0 and t.numel() >= off + n, f"param read {n} @0x{addr:X} runs past the tensor @0x{base:X}"
            if raw:
                return t[off:off + n].contiguous().view(torch.int16).clone()
            return t[off:off + n].to(DEV).float()
        if log:
            RACE.log(RACE.r, self.idx, [addr], n * 2)
        return data[o:o + n].clone() if raw else data[o:o + n].view(torch.bfloat16).to(DEV).float()

    def wr(self, addr, t, raw=False):
        self._turn()
        t = t.flatten().cpu() if raw else t.flatten().to(torch.bfloat16).cpu().view(torch.int16)
        data, o = MEM.find(addr, t.numel() * 2, "write")
        assert data is not None, f"device write outside the tensor arena @0x{addr:X}"
        RACE.log(RACE.w, self.idx, [addr], t.numel() * 2)
        data[o:o + t.numel()] = t

    # --- host DMA
    def dma_to_accelerator_memory(self, addr, data):
        assert data.dtype == torch.bfloat16
        flat = data.flatten()
        if MEM.holds(addr):
            store, o = MEM.find(addr, flat.numel() * 2, "host write")
            store[o:o + flat.numel()] = flat.contiguous().view(torch.int16)
            return
        # weights arrive in 1 MB pieces: join a piece onto the tensor it continues
        for base, t in PARAMS.items():
            if base + t.numel() * 2 == addr and getattr(self, "_open_param", None) == base:
                PARAMS[base] = torch.cat([t, flat])
                return
        PARAMS[addr] = flat.clone()
        self._open_param = addr

    def dma_read(self, device, addr, buf, n):
        store, o = MEM.find(addr, n, "host read")
        assert store is not None, f"host read outside the tensor arena @0x{addr:X}"
        buf[:n] = store[o:o + n // 2].numpy().tobytes()
        return n

    # --- regs
    def reset_isa_reg_counter(self): self._isa_reg_counter = 1
    def reset_inst_ptr_counter(self): pass
    def alloc_isa_reg(self):
        r = self._isa_reg_counter; self._isa_reg_counter += 1; assert r <= 15, "register file exhausted"; return r
    def release_isa_reg(self): self._isa_reg_counter -= 1
    def generate_instruction_add_set(self, dst_reg_idx, immediate_value): self.regs[dst_reg_idx] = immediate_value

    def _reg(self, r, static, what):
        if r is not None:
            assert 1 <= r <= 15 and self.regs[r] == static, f"{what}: register holds {self.regs[r]}, static arg is {static}"

    def _weight(self, addr, N, K):
        if MEM.holds(addr):
            return self.rd(addr, N * K).reshape(N, K)
        base = max(a for a in PARAMS if a <= addr)
        t, off = PARAMS[base], (addr - base) // 2
        assert (addr - base) % (2 * K) == 0 and off + N * K <= t.numel(), \
            f"weight shard @0x{addr:X} ({N}x{K}) does not sit on rows of the tensor @0x{base:X} ({t.numel()} elements)"
        return t[off:off + N * K].to(DEV).float().reshape(N, K)

    # --- ops
    def matmat_mul_core(self, M, K, N, A_DRAM_ADDR, B_DRAM_ADDR, OUTPUT_DRAM_ADDR, softmax_enable=False, C_DRAM_ADDR=None,
                        bias_mode="broadcast_N", gelu_enable=False, silu_enable=False, gpr_M_reg=None,
                        gpr_out_row_stride_reg=None):
        _count("matmul")
        self._reg(gpr_M_reg, M, "matmul M")
        assert K % 64 == 0 and N % 64 == 0, f"K={K} N={N}"
        assert K // 64 <= 255, f"K={K} is past the kernel's strip limit"
        A = self.rd(A_DRAM_ADDR, M * K).reshape(M, K)
        Y = A @ self._weight(B_DRAM_ADDR, N, K).T
        if C_DRAM_ADDR is not None:
            assert bias_mode == "broadcast_N"
            Y = Y + self.rd(C_DRAM_ADDR, N)
        if gelu_enable:
            Y = Y * torch.sigmoid(1.702 * Y)
        if silu_enable:
            Y = F.silu(Y)
        if gpr_out_row_stride_reg is not None:
            assert gpr_M_reg is not None and OUTPUT_DRAM_ADDR % 8 == 0
            self._scatter(OUTPUT_DRAM_ADDR, Y, self.regs[gpr_out_row_stride_reg], N)
        else:
            self.wr(OUTPUT_DRAM_ADDR, Y)

    def _scatter(self, addr, Y, stride, width, raw=False):
        """Rows of `width` elements written every `stride` elements."""
        self._turn()
        M = Y.shape[0]
        span = (M - 1) * stride + width
        data, o = MEM.find(addr, span * 2, "write")
        assert data is not None, f"device write outside the tensor arena @0x{addr:X}"
        idx = (torch.arange(M)[:, None] * stride + torch.arange(width)[None, :]).flatten() + o
        data[idx] = Y.flatten().cpu() if raw else Y.flatten().to(torch.bfloat16).cpu().view(torch.int16)
        RACE.log(RACE.w, self.idx, addr + np.arange(M) * stride * 2, width * 2)

    def layer_norm_core_dram(self, M, N, A_DRAM_ADDR, OUTPUT_DRAM_ADDR, GAMMA_DRAM_ADDR=None, BETA_DRAM_ADDR=None,
                             gpr_M_reg=None, ZEROS_DRAM_ADDR=None, INV_N_DRAM_ADDR=None):
        _count("layer_norm")
        self._reg(gpr_M_reg, M, "layer_norm M")
        assert N % 64 == 0 and N <= 65536 and GAMMA_DRAM_ADDR is not None and INV_N_DRAM_ADDR is not None
        assert not self.rd(ZEROS_DRAM_ADDR, N, log=False).any(), "LayerNorm zeros row is not zero"
        inv_n = self.rd(INV_N_DRAM_ADDR, N)
        assert torch.allclose(inv_n, torch.full_like(inv_n, 1.0 / N), rtol=1e-2), f"1/N vector is not 1/{N}"
        x = self.rd(A_DRAM_ADDR, M * N).reshape(M, N)
        xc = x - x.mean(-1, keepdim=True)
        y = xc * torch.rsqrt(xc.pow(2).mean(-1, keepdim=True))          # no epsilon: 0 * inf = NaN
        y = y * self.rd(GAMMA_DRAM_ADDR, N)
        if BETA_DRAM_ADDR is not None:
            y = y + self.rd(BETA_DRAM_ADDR, N)
        self.wr(OUTPUT_DRAM_ADDR, y)

    def eltwise_core_dram(self, M, N, dram_a, dram_b, dram_out, mode, gpr_M_reg=None, scalar=None):
        _count("eltwise")
        self._reg(gpr_M_reg, M, "eltwise M")
        assert N % 64 == 0
        a = self.rd(dram_a, M * N)
        if mode == UE_MODE.MUL_BROADCAST:
            assert dram_b is None
            y = a * scalar
        else:
            b = self.rd(dram_b, M * N)
            y = a + b if mode == UE_MODE.ELTWISE_ADD else a - b if mode == UE_MODE.ELTWISE_SUB else a * b
        self.wr(dram_out, y)

    def unified_attention_core(self, batch, aligned_seq_len, head_dim, Q_DRAM_ADDR, K_DRAM_ADDR, V_DRAM_ADDR,
                               BIAS_DRAM_ADDR, OUTPUT_DRAM_ADDR, SCRATCH_DRAM_ADDR, IDENTITY_DRAM_ADDR=None):
        _count("attention")
        S = aligned_seq_len
        assert batch <= S and S % 64 == 0 and head_dim == 64
        assert torch.equal(self.rd(IDENTITY_DRAM_ADDR, 4096).reshape(64, 64), torch.eye(64, device=DEV))
        q = self.rd(Q_DRAM_ADDR, batch * head_dim).reshape(batch, head_dim) * head_dim ** -0.5
        k = self.rd(K_DRAM_ADDR, S * head_dim).reshape(S, head_dim)
        v = self.rd(V_DRAM_ADDR, S * head_dim).reshape(S, head_dim)
        p = torch.softmax(q @ k.T + self.rd(BIAS_DRAM_ADDR, batch * S).reshape(batch, S), -1)
        # the kernel's scratch: V^T, the score matrix, the scaled q
        self.wr(SCRATCH_DRAM_ADDR, torch.zeros((head_dim + S) * S + batch * head_dim))
        self.wr(OUTPUT_DRAM_ADDR, p @ v)

    # --- activation SRAM (two banks of BANK_EL elements; bank B at B_BASE)
    def _sram(self, addr, n):
        assert addr % 128 == 0, f"SRAM address 0x{addr:X} is not on a row"
        bank, off = (1, addr - B_BASE) if addr >= B_BASE else (0, addr)
        assert off // 2 + n <= BANK_EL, f"SRAM run 0x{addr:X}+{n} elements leaves its bank"
        o = bank * BANK_EL + off // 2
        return bank, slice(o, o + n)

    def accelerator_memory_to_sram(self, accelerator_dram_address, sram_address, element_size, stride_bytes_per_chunk=0, stride_jump_bytes=0):
        _count("dram->sram")
        assert element_size % 64 == 0, f"SRAM load of {element_size} elements"
        _, sl = self._sram(sram_address, element_size)
        if stride_bytes_per_chunk:
            assert stride_bytes_per_chunk % 32 == 0 and stride_jump_bytes % 32 == 0
            assert (element_size * 2) % stride_bytes_per_chunk == 0
            ce, je = stride_bytes_per_chunk // 2, stride_jump_bytes // 2
            chunks = element_size // ce
            span = self.rd(accelerator_dram_address, (chunks - 1) * je + ce, log=False, raw=True)
            span = F.pad(span, (0, chunks * je - span.numel()))
            self.sram[sl] = span.reshape(chunks, je)[:, :ce].reshape(-1)
            RACE.log(RACE.r, self.idx, accelerator_dram_address + np.arange(chunks) * stride_jump_bytes, stride_bytes_per_chunk)
        else:
            self.sram[sl] = self.rd(accelerator_dram_address, element_size, raw=True)

    def sram_to_accelerator_memory(self, sram_address, accelerator_dram_address, element_size, stride_bytes_per_chunk=0, stride_jump_bytes=0):
        _count("sram->dram")
        _, sl = self._sram(sram_address, element_size)
        data = self.sram[sl]
        if stride_bytes_per_chunk:      # whole 128-byte lines only (a chunk starting or ending inside a line corrupts on HW)
            assert stride_bytes_per_chunk % 128 == 0 and stride_jump_bytes % 128 == 0 and accelerator_dram_address % 128 == 0
            assert stride_bytes_per_chunk < (1 << 17) and stride_jump_bytes < (1 << 21)
            assert (element_size * 2) % stride_bytes_per_chunk == 0
            ce, je = stride_bytes_per_chunk // 2, stride_jump_bytes // 2
            self._scatter(accelerator_dram_address, data.reshape(-1, ce), je, ce, raw=True)
            return
        self.wr(accelerator_dram_address, data, raw=True)

    def _eltwise_sram(self, a, b, out, n, fn):
        self._turn()
        (ba, sa), (bb, sb), (_, so) = self._sram(a, n), self._sram(b, n), self._sram(out, n)
        assert ba != bb, "eltwise operands must sit in different banks"
        y = fn(self.sram[sa].view(torch.bfloat16).float(), self.sram[sb].view(torch.bfloat16).float())
        self.sram[so] = y.to(torch.bfloat16).view(torch.int16)

    def eltwise_mul_core(self, a, b, out, element_size):
        _count("sram mul")
        self._eltwise_sram(a, b, out, element_size, torch.mul)

    def eltwise_add_core(self, a, b, out, element_size):
        _count("sram add")
        self._eltwise_sram(a, b, out, element_size, torch.add)


# ----------------------------------------------------------------------------- multi_engine_shard

class _Ctx:
    def __init__(self, ue, idx):
        self.unsafe_ue, self.ue, self.engine_idx = ue, ue, idx


class MultiEngineScheduler:
    def __init__(self, primary, num_engines=2, handshake=None, region_rendezvous=None, **kw):
        assert handshake == "four_phase" and region_rendezvous == "master_worker"
        self.primary, self.num_engines = primary, num_engines
        self.workers = [UnifiedEngine(_idx=i) for i in range(1, num_engines)]
        self.engines = [primary] + self.workers
        self._open, self.precleared = False, False

    def preclear_flags(self): self.precleared = True
    def begin_program(self):
        assert not self._open and not RACE.active
        self._open = True
    def finalize(self):
        assert self._open and not RACE.active
        self._open = False
        return [0] * (self.num_engines - 1)
    def start_workers(self, progs): assert self.precleared and len(progs) == self.num_engines - 1

    def sharded_region(self, M, body, join=True):
        assert self._open and not RACE.active and join
        RACE.active = True
        RACE.rounds += 1
        for i, ue in enumerate(self.engines):
            RACE.cur = i
            body(_Ctx(ue, i))
        RACE.active, RACE.cur = False, 0
        RACE.check()


def _module(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m


def _from_le_bytes(raw, dtype):
    return torch.frombuffer(bytearray(raw), dtype=torch.int16).view(dtype)


_module("user_dma_core", UnifiedEngine=UnifiedEngine, UE_MODE=UE_MODE, UE_VECTOR_SIZE=64,
        ANDROMEDA_CORE_COUNT=CORES, CORE_CLOCK_FREQ_HZ=333.33e6, DMA_DEVICE_C2H="mock", DMA_DEVICE_H2C="mock",
        set_dma_device=lambda *a, **k: None, configure_clock_from_hardware=lambda: 0.0,
        hardware_info_summary=lambda: f"[emulator] {CORES} cores, torch on {DEV}", tensor_from_le_bytes=_from_le_bytes)
_module("ue_sram", sram=lambda addr, nbytes=0: addr, scaled=lambda n: n, b_base=lambda: B_BASE,
        near_full_elements=lambda: BANK_EL - 64)
_module("multi_engine_shard", MultiEngineScheduler=MultiEngineScheduler)

sys.path.insert(0, _MODEL)
T = importlib.import_module("springbok_test")
E = T.SpringbokEngine


def _compile_step(self, stop_after=None):          # the program runs eagerly when executed
    self._stop_after = stop_after
    return 0


def _execute(self, program_addr, timeout=0.0):
    self._flops = 0
    if self.sched is not None:
        self.sched.begin_program()
    with torch.no_grad():
        self.emit_step(self._stop_after)
    if self.sched is not None:
        self.sched.start_workers(self.sched.finalize())
    assert not RACE.active
    self.last_wall_seconds, self.last_device_seconds = 1.0, 1.0


E.compile_step, E.execute, E.dump_bins = _compile_step, _execute, lambda self, prog_addr: None
E.reset_compile_state = lambda self: None

if __name__ == "__main__":
    sys.argv = ["emulator"] + sys.argv[1:]
    try:
        T.main()
    finally:
        T._original_print(f"[emulator] {RACE.rounds} regions, {RACE.checked} race-checked; ops: {OPS}")
