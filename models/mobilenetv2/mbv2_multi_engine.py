"""--engines N support shared by the two MobileNetV2 harnesses (224 classifier, SSD-FPNLite 640).

Both are conv nets in HWC layout whose every op is computed per whole image row, so one
axis serves the whole program: each engine takes a contiguous block of output rows.
Every channel count is padded to 64, so a pixel is a whole number of 128 B lines and two
engines never write the two halves of one line.

The program is a list of master/worker ROUNDS, each ending in a full fence. A round holds
ops on one row partition with no cross-engine read inside it; an op that reads rows
another engine wrote (a 3x3 depthwise halo, an upsample feeding a different partition,
a write over rows another engine still reads) starts a new round. A round whose rows are
fewer than the engines runs on engine 0 only, and consecutive such rounds are merged into
one, so the tail of the network costs one rendezvous instead of one per layer.

At --engines 1 nothing here emits anything: every round body runs once on the model's
engine with the full row range, in program order, so the program is the original one.
"""

import torch

import user_dma_core

from multi_engine_shard import MultiEngineScheduler, PrivateArena, model_multicore_layout


def _chunked_isa_writer(ue, chunk_bytes: int):
    """A write_captured_instructions_to_dram for a worker engine that flushes in bounded
    DMA writes (the harnesses' own override does the same for the primary)."""
    def write(start_addr=user_dma_core.DRAM_INSTRUCTION_ADDR):
        if not ue.capture_buffer or ue.capture_count == 0:
            return 0
        data = b"".join(inst.get_bytes() for inst in ue.capture_buffer)
        offset = 0
        while offset < len(data):
            n = min(chunk_bytes, len(data) - offset)
            ue.dma_write(user_dma_core.DMA_DEVICE_H2C, start_addr + offset,
                         data[offset:offset + n], n)   # read at call time: set by set_dma_device
            offset += n
        return len(data)
    return write


class RowShardMixin:
    """Mix into a UnifiedEngine subclass; call _me_construct() INSTEAD of super().__init__()."""

    # Multi-engine map: the single-engine map (params / tensors / programs, 1 GiB each from
    # offset 0) moves as one block above the private windows. Worker window:
    # [ params | ISA | tensors ]: workers allocate no params; the tensor slice holds their
    # private im2col and depthwise accumulator (13 MB for SSD block 0); the rest is ISA.
    MODEL_MAP_BYTES = 3 << 30
    SINGLE_MAP_BYTES = 4 << 30          # --engines 1: the original 4 GiB map, unchanged
    WORKER_PARAMS_BYTES = 32 << 20
    WORKER_TENSOR_BYTES = 32 << 20

    def _me_construct(self, engines: int, params_base: int, tensor_base: int,
                      program_base: int, base_init) -> None:
        """Build the engine (base_init(**bases)), and under N > 1 the private windows and
        the scheduler, BEFORE anything is uploaded: building a worker engine runs a 16 KB
        DRAM self-test at DRAM_START_ADDR, which may land inside the shifted model map."""
        assert engines >= 1, f"engines must be >= 1, got {engines}"
        self.NE = engines
        self._shard_active = False   # True only while compile_full_fused emits the N streams
        self._solo_now = False       # True while a merged engine-0-only round body runs
        self._solo_queue = []
        self.worker_progs = []
        self._flags_cleared = False
        self.arena = None
        self.sched = None
        if engines == 1:
            base_init(params_dram_base=params_base, tensor_dram_base=tensor_base,
                      program_dram_base=program_base)
            self._model_end = params_base + self.SINGLE_MAP_BYTES
            return
        windows, model_base = model_multicore_layout(engines, model_bytes=self.MODEL_MAP_BYTES)
        shift = model_base - params_base
        base_init(params_dram_base=params_base + shift, tensor_dram_base=tensor_base + shift,
                  program_dram_base=program_base + shift)
        self._model_end = model_base + self.MODEL_MAP_BYTES
        stride = windows[0][1]
        self.arena = PrivateArena(engines, windows=windows,
                                  isa_bytes=stride - self.WORKER_PARAMS_BYTES - self.WORKER_TENSOR_BYTES,
                                  tensor_bytes=self.WORKER_TENSOR_BYTES)
        self.sched = MultiEngineScheduler(
            self, num_engines=engines, arena=self.arena,
            allow_unaligned_rows=True, handshake="four_phase",
            region_rendezvous="master_worker", allow_more_than_two_engines=True)
        for i, r in enumerate(self.arena.regions):
            assert r.base + self.arena.stride <= self._params_dram_base, (
                f"engine {i} window 0x{r.base:X} overlaps the model map at "
                f"0x{self._params_dram_base:X}")
        for wk in self.sched.workers:
            wk.write_captured_instructions_to_dram = _chunked_isa_writer(wk, 1 << 20)
        print(self.arena.describe())
        print(f"  [layout] model map 0x{self._params_dram_base:X} (params) / "
              f"0x{self._tensor_dram_base:X} (tensors) / 0x{self._program_dram_base:X} "
              f"(programs) .. 0x{self._model_end:X}")

    # ---- per-engine scratch ------------------------------------------------------

    def _me_register(self, scratch: list) -> None:
        """Zero-filled private copies, for every worker, of each (name, addr, bytes) buffer
        written as scratch at a fixed address (fresh HBM reads as NaN)."""
        if self.sched is None:
            return
        for name, addr, nbytes in scratch:
            self.sched.register_per_engine(
                name, addr, nbytes, init_tensor=torch.zeros(nbytes // 2, dtype=torch.bfloat16))

    def _pe(self, name: str, addr: int, e: int) -> int:
        """Engine e's copy of a registered scratch buffer (the model's address at N == 1
        and in engine-0-only rounds, where e is 0)."""
        return self.sched.per_engine_addr(name, e) if self._shard_active else addr

    # ---- partitions ----------------------------------------------------------------

    def _rows(self, H: int, e: int) -> tuple:
        """Engine e's contiguous block (h0, h1) of H image rows, balanced to within one row.
        Full range at N == 1 and in engine-0-only rounds; (h, h) = empty."""
        if not self._shard_active or self._solo_now:
            return 0, H
        base, rem = divmod(H, self.NE)
        h0 = e * base + min(e, rem)
        return h0, h0 + base + (1 if e < rem else 0)

    def _region(self, body, H: int) -> None:
        """One round: body(ue, e) emits engine e's share on ue (never on self) and picks its
        rows with _rows(). H is the largest row count in the round: below the engine count
        the round runs on engine 0 only and is merged with its engine-0-only neighbours.
        At N == 1 the body runs at once on this engine."""
        if not self._shard_active:
            body(self, 0)
            return
        if H < self.NE:
            self._solo_queue.append(body)
            return
        self._flush_solo()
        self.sched.sharded_region(64 * self.NE,
                                  lambda ctx: body(ctx.unsafe_ue, ctx.engine_idx), join=True)

    def _flush_solo(self) -> None:
        if not self._solo_queue:
            return
        bodies, self._solo_queue = self._solo_queue, []

        def run(ue, e):
            if e != 0:
                return
            self._solo_now = True
            try:
                for b in bodies:
                    b(ue, 0)
            finally:
                self._solo_now = False
        self.sched.sharded_region(64 * self.NE,
                                  lambda ctx: run(ctx.unsafe_ue, ctx.engine_idx), join=True)

    # ---- program open / close ------------------------------------------------------

    def _me_begin(self) -> None:
        """Call right after the primary's start_capture()."""
        if self.sched is None:
            return
        self.sched.begin_program()
        self._shard_active = True
        self._solo_queue = []

    def _me_sync_workers(self, **attrs) -> None:
        """After the primary reserved its fixed registers: reserve the same numbers on the
        workers (begin_program reset their counters to 1) and copy the kernel-path
        attributes the op helpers read off the engine they emit on."""
        if self.sched is None:
            return
        for wk in self.sched.workers:
            wk._isa_reg_counter = self._isa_reg_counter
            for k, v in attrs.items():
                setattr(wk, k, v)

    def _me_finish(self) -> None:
        """Close the last round, halt and flush the worker programs (before the primary's
        stop_capture), and bounds-check every worker's allocations."""
        if self.sched is None:
            return
        try:
            self._flush_solo()
            self.worker_progs = self.sched.finalize()
            for i, wk in enumerate(self.sched.workers, start=1):
                r = self.arena.region(i)
                assert wk.get_params_dram_addr() <= r.weight_limit, (
                    f"worker {i} params end 0x{wk.get_params_dram_addr():X} runs into its "
                    f"ISA slice 0x{r.weight_limit:X}")
                assert wk.get_tensor_dram_addr() <= r.tensor_base + self.arena.tensor_bytes, (
                    f"worker {i} tensors end 0x{wk.get_tensor_dram_addr():X} run past its "
                    f"tensor slice 0x{r.tensor_base:X}+0x{self.arena.tensor_bytes:X}")
        finally:
            self._shard_active = False

    def _me_abort(self) -> None:
        if self.sched is not None and self._shard_active:
            self._shard_active = False
            self._solo_queue = []
            self.sched.abort_program()

    def _check_program_bounds(self) -> None:
        end = self.get_program_dram_addr()
        assert end <= self._model_end, (
            f"program region end 0x{end:X} runs past the model map end 0x{self._model_end:X}")

    # ---- run -------------------------------------------------------------------------

    def _me_start_workers(self) -> None:
        """Before starting the primary, every run: workers first."""
        if self.sched is None:
            return
        if not self._flags_cleared:
            self.sched.preclear_flags()   # recovers engines a killed run left spinning
            self._flags_cleared = True
        self.sched.start_workers(self.worker_progs)

    def _me_wait_workers(self, timeout: float) -> None:
        """After the primary halted, before any readback."""
        if self.sched is None:
            return
        for i, wk in enumerate(self.sched.workers, start=1):
            wk.wait_queue(timeout)
            assert not wk.is_queue_busy(), f"worker engine {i} did not halt"


def resolve_engines(arg) -> int:
    """--engines N|max against the core count HW_INFO reports (call after
    configure_clock_from_hardware). A worker that does not exist never raises its flag
    and the primary spins forever at the first barrier."""
    cores = user_dma_core.ANDROMEDA_CORE_COUNT
    if str(arg).lower() == "max":
        assert cores is not None, "--engines max: HW_INFO reports no core count"
        n = int(cores)
    else:
        n = int(arg)
    assert n >= 1, f"--engines {n}: need at least 1"
    assert cores is None or n <= int(cores), f"--engines {n} but the bitstream reports {cores} core(s)"
    if n > 1:
        from multi_engine_decode import reset_engine_queues
        reset_engine_queues(n)
    return n
