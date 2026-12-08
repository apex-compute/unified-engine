"""Multi-engine execution for the whole-graph convolution compiler.

Shared by every model that compiles through ``_WholeGraphEngine`` in
``yolov5_precompiled.py``: yolov5s, yolov5n, yolo26n, yolo26s and unet.

SHAPE OF A MULTI-ENGINE IMAGE
-----------------------------
* Engine 0 (the primary) runs the original whole-graph program, still at its
  fixed address inside the MODEL arena, still ending in exactly one HALT.
* Engines 1..N-1 (workers) each run one worker program. Worker programs, a
  shared flag-clear stub and per-engine scratch live in the WORKER arena
  (``WORKER_ARENA_BASE``..``WORKER_ARENA_LIMIT``), clear of the INPUT, MODEL
  and TENSOR arenas. Weights, activations and the shared scratch stay where the
  single-engine plan puts them: DRAM is one flat address space, so a row or
  channel split needs no copies.
* Each graph op that has enough independent work is one
  ``MultiEngineScheduler.sharded_region`` (the four-phase master/worker
  round). The op's work items (conv tiles x output-channel chunks, max-pool row
  blocks, DMA rounds, ...) are split contiguously across engines and the round
  closes with ``join=True`` before the next op, so every op reads inputs that
  every engine finished writing (halo rows included). Ops with fewer than two
  work items, and ops that are not row-local (yolo26 attention, the U-Net conv
  router), run on the primary alone between rounds; the workers wait in
  ``CHECK_SET`` meanwhile.

``num_engines == 1`` passes straight through: no scheduler, no worker, no
flag instruction, and every emitter is called exactly as before.

The compile is offline (``_WholeGraphEngine`` never opens a device), so the
scheduler is built over offline worker emitters passed in through
``workers=``; it never constructs a ``UnifiedEngine`` at compile time. At run
time :class:`WorkerRuntime` builds the live worker handles, uploads the worker
images, zero-fills per-engine scratch, pre-clears the flags and starts the
workers before the primary on every run.
"""

from __future__ import annotations

import bisect
import hashlib
import struct
import time

import torch

import user_dma_core


MULTI_ENGINE_ABI = "andromeda-whole-graph-multi-engine-v1"
MAX_ENGINES = 12
ENGINE_BASE_STRIDE = 0x10000

# The live engine the runners construct keeps the default program cursor at
# DRAM_INSTRUCTION_ADDR; leave 16 MiB of guard band above it so nothing that
# allocates from that cursor can land on a worker program.
WORKER_ARENA_BASE = user_dma_core.DRAM_INSTRUCTION_ADDR + (16 << 20)   # 0xD1000000
WORKER_ARENA_LIMIT = 0x100000000
_STUB_RESERVE = 1 << 20          # flag-clear stub page at the arena base
_SLOT_ALIGN = 1 << 20
_ZERO_CHUNK_BYTES = 4 << 20


def _align_up(value: int, alignment: int) -> int:
    return ((int(value) + int(alignment) - 1) // int(alignment)) * int(alignment)


# --------------------------------------------------------------- the flag --
def parse_engines(value):
    """argparse ``type=`` for ``--engines N|max``: returns an int or ``"max"``."""
    text = str(value).strip().lower()
    if text == "max":
        return "max"
    try:
        count = int(text)
    except ValueError:
        raise ValueError(f"--engines takes an integer or 'max', got {value!r}") from None
    if not 1 <= count <= MAX_ENGINES:
        raise ValueError(f"--engines must be 1..{MAX_ENGINES} or 'max', got {count}")
    return count


def board_engine_count(*, dev: str | None = None, device: str | None = None) -> int:
    """Engines the loaded bitstream reports in HW_INFO (reads the board)."""
    if dev is not None or device is not None:
        user_dma_core.set_dma_device("efinix" if device == "efinix" else (dev or "xdma0"))
    if user_dma_core.ANDROMEDA_CORE_COUNT is None:
        user_dma_core.configure_clock_from_hardware()
    cores = user_dma_core.ANDROMEDA_CORE_COUNT
    if not isinstance(cores, int) or cores < 1:
        raise RuntimeError(f"HW_INFO does not report a usable engine count ({cores!r})")
    return cores


def resolve_engines(value, *, dev: str | None = None, device: str | None = None) -> int:
    """Turn ``--engines`` into a count; ``max`` asks the board."""
    value = parse_engines(value) if not isinstance(value, int) else value
    if value == "max":
        return board_engine_count(dev=dev, device=device)
    return int(value)


def require_board_engines(engines: int) -> None:
    """FLAG_CHECK has no timeout: asking for more engines than exist hangs."""
    cores = board_engine_count()
    if engines > cores:
        raise RuntimeError(
            f"this image needs {engines} engines but HW_INFO reports {cores}")


def engine_suffix(engines: int) -> str:
    """Bin-name suffix: ``""`` for one engine (the historical names), else ``_e<N>``."""
    engines = int(engines)
    return "" if engines == 1 else f"_e{engines}"


# ---------------------------------------------------------- partitioning --
def partition(weights, parts: int) -> list[tuple[int, int]]:
    """Split ``range(len(weights))`` into ``parts`` contiguous ranges of near-equal
    total weight. Ranges may be empty (that engine still joins the round)."""
    count = len(weights)
    prefix = [0]
    for weight in weights:
        prefix.append(prefix[-1] + max(0, int(weight)))
    total = prefix[-1]
    bounds = [0]
    for k in range(1, parts):
        if total == 0:
            cut = (count * k) // parts
        else:
            target = total * k / parts
            cut = bisect.bisect_left(prefix, target)
            if cut > 0 and target - prefix[cut - 1] < prefix[min(cut, count)] - target:
                cut -= 1
        bounds.append(min(count, max(bounds[-1], cut)))
    bounds.append(count)
    return [(bounds[k], bounds[k + 1]) for k in range(parts)]


# --------------------------------------------------------- compile side --
class EngineGroup:
    """The engines one whole-graph program is emitted for.

    ``primary`` is the model's own ``_WholeGraphEngine``; ``make_engine(address)``
    builds an offline worker emitter whose program starts at ``address`` and that
    records (instead of DMAs) what ``finalize`` writes.
    """

    def __init__(self, primary, num_engines: int, *, make_engine,
                 worker_scratch_bytes: int = 0,
                 arena_base: int = WORKER_ARENA_BASE,
                 arena_limit: int = WORKER_ARENA_LIMIT,
                 slots: list[dict] | None = None,
                 flag_clear_address: int | None = None):
        num_engines = int(num_engines)
        if not 1 <= num_engines <= MAX_ENGINES:
            raise ValueError(f"engines must be 1..{MAX_ENGINES}, got {num_engines}")
        self.primary = primary
        self.num_engines = num_engines
        self.sched = None
        self.slots: list[dict] = []
        self._make_engine = make_engine
        self.arena_base = int(arena_base)
        self.arena_limit = int(arena_limit)
        self.flag_clear_address = None
        self.regions = 0
        self.primary_only_ops = 0
        self._programs: list[bytes] = []
        if num_engines == 1:
            return
        if slots is not None:
            # Caller-placed slots (BigCodec): the caller owns the disjointness
            # checks against its own arenas. Programs may be emitted at a
            # provisional address and moved later with :meth:`place`.
            if len(slots) != num_engines - 1:
                raise ValueError("one explicit slot per worker engine is required")
            keys = ("engine", "scratch_address", "scratch_bytes",
                    "program_address", "program_limit")
            self.slots = [{key: int(slot[key]) for key in keys} for slot in slots]
            if [slot["engine"] for slot in self.slots] != list(range(1, num_engines)):
                raise ValueError("explicit slots must list engines 1..N-1 in order")
            workers = [make_engine(slot["program_address"]) for slot in self.slots]
            from multi_engine_shard import MultiEngineScheduler
            self.sched = MultiEngineScheduler(
                primary, num_engines=num_engines, workers=workers,
                allow_unaligned_rows=True, allow_more_than_two_engines=True,
                handshake="four_phase", region_rendezvous="master_worker")
            self.flag_clear_address = (self.arena_base if flag_clear_address is None
                                       else int(flag_clear_address))
            return
        if self.arena_base < user_dma_core.DRAM_INSTRUCTION_ADDR or \
                self.arena_limit > WORKER_ARENA_LIMIT:
            raise ValueError("worker arena must lie above the TENSOR arena and below 4 GiB")
        scratch = _align_up(worker_scratch_bytes, _SLOT_ALIGN)
        slots_base = self.arena_base + _STUB_RESERVE
        slot_bytes = ((self.arena_limit - slots_base) // (num_engines - 1)) \
            // _SLOT_ALIGN * _SLOT_ALIGN
        if slot_bytes < scratch + _SLOT_ALIGN:
            raise RuntimeError(
                f"{num_engines} engines need {scratch >> 20} MiB scratch + program per "
                f"worker; the worker arena only gives {slot_bytes >> 20} MiB each")
        for engine in range(1, num_engines):
            base = slots_base + (engine - 1) * slot_bytes
            self.slots.append({
                "engine": engine,
                "scratch_address": base,
                "scratch_bytes": scratch,
                "program_address": base + scratch,
                "program_limit": base + slot_bytes,
            })
        workers = [make_engine(slot["program_address"]) for slot in self.slots]
        from multi_engine_shard import MultiEngineScheduler
        # workers= keeps the scheduler from constructing (device-backed) engines:
        # it only emits into the offline emitters handed to it.
        self.sched = MultiEngineScheduler(
            primary, num_engines=num_engines, workers=workers,
            allow_unaligned_rows=True, allow_more_than_two_engines=True,
            handshake="four_phase", region_rendezvous="master_worker")
        self.flag_clear_address = self.arena_base

    @property
    def single(self) -> bool:
        return self.sched is None

    @property
    def workers(self) -> list:
        return [] if self.sched is None else list(self.sched.workers)

    def scratch(self, engine_index: int, primary_address: int) -> int:
        """Per-engine scratch: the primary keeps its own address, workers get theirs."""
        if engine_index == 0:
            return int(primary_address)
        slot = self.slots[engine_index - 1]
        if not slot["scratch_bytes"]:
            raise RuntimeError("this compile reserved no per-engine worker scratch")
        return slot["scratch_address"]

    def scratch_bytes(self, engine_index: int) -> int:
        return 0 if engine_index == 0 else self.slots[engine_index - 1]["scratch_bytes"]

    def begin(self) -> None:
        """Open the worker captures; the primary capture must already be on."""
        if self.sched is not None:
            self.sched.begin_program()

    def abort(self) -> None:
        if self.sched is not None:
            self.sched.abort_program()

    def finish(self) -> None:
        """Close every worker program (HALT) and keep its bytes. Before the primary HALT."""
        if self.sched is None:
            return
        addresses = self.sched.finalize()
        self._programs = []
        for slot, worker, address in zip(self.slots, self.sched.workers, addresses):
            blob = getattr(worker, "written_program", None)
            if blob is None or address != slot["program_address"] \
                    or getattr(worker, "written_address", None) != address:
                raise RuntimeError(f"worker {slot['engine']} program was not captured")
            if not blob or len(blob) % 64:
                raise RuntimeError(f"worker {slot['engine']} program is empty or misaligned")
            if address + len(blob) > slot["program_limit"]:
                raise RuntimeError(
                    f"worker {slot['engine']} program ({len(blob)} B) overruns its slot")
            self._programs.append(bytes(blob))

    @property
    def program_sizes(self) -> list[int]:
        """Worker program sizes in bytes (after :meth:`finish`)."""
        return [len(blob) for blob in self._programs]

    def place(self, program_addresses, *, flag_clear_address: int,
              arena_base: int, arena_limit: int) -> None:
        """Move finished worker programs to their final addresses (after :meth:`finish`).

        Only absolute jump immediates depend on a program's address; they are
        rewritten by :func:`relocate_program`. Every address keeps its offset
        modulo 64, so the emitter's jump-alignment NOPs stay valid.
        """
        if self.sched is None:
            return
        program_addresses = [int(address) for address in program_addresses]
        if len(program_addresses) != len(self._programs):
            raise ValueError("one final address per worker program is required")
        moved = []
        for slot, blob, address in zip(self.slots, self._programs, program_addresses):
            moved.append(relocate_program(blob, slot["program_address"], address))
            slot["program_address"] = address
            slot["program_limit"] = address + len(blob)
        self._programs = moved
        self.flag_clear_address = int(flag_clear_address)
        self.arena_base, self.arena_limit = int(arena_base), int(arena_limit)

    # ------------------------------------------------------------ emission
    def on_primary(self, emit) -> None:
        """An op that stays on engine 0: emitted between rounds, workers wait."""
        if self.sched is not None:
            self.primary_only_ops += 1
        emit(self.primary)

    def parallel(self, count: int, emit, weights=None) -> None:
        """Split ``count`` work items across the engines in one round.

        ``emit(engine, engine_index, items)`` emits the items in ``items`` (a
        ``range``) on ``engine``. With one engine, or fewer than two items, the
        primary emits ``range(count)`` with no rendezvous.
        """
        count = int(count)
        if count <= 0:
            return
        if self.sched is None or count < 2:
            if self.sched is not None:
                self.primary_only_ops += 1
            emit(self.primary, 0, range(count))
            return
        if weights is None:
            weights = [1] * count
        if len(weights) != count:
            raise ValueError("one weight per work item is required")
        parts = partition(weights, self.num_engines)

        def body(ctx):
            lo, hi = parts[ctx.engine_idx]
            if hi > lo:
                emit(ctx.unsafe_ue, ctx.engine_idx, range(lo, hi))

        # M = 64 rows per engine only satisfies split_rows; the body splits the
        # op's own work items. join=True: the next op may read any engine's rows.
        self.sched.sharded_region(64 * self.num_engines, body, join=True)
        self.regions += 1

    # ------------------------------------------------------------ manifest
    def manifest(self, primary_program_address: int, primary_program_size: int) -> dict | None:
        """The artifact record: engine count, every engine's program and scratch."""
        if self.sched is None:
            return None
        from multi_engine_shard import RENDEZVOUS_SIG
        stub_engine = self._make_engine(self.flag_clear_address)
        stub_engine.start_capture()
        stub_engine.generate_instruction_flag_clear()
        stub_engine.generate_instruction_halt()
        stub_engine.stop_capture()
        stub = b"".join(inst.get_bytes() for inst in stub_engine.capture_buffer)
        images = [_image_entry(self.flag_clear_address, stub)]
        programs = [{"engine": 0, "address": int(primary_program_address),
                     "size": int(primary_program_size)}]
        workers = []
        for slot, blob in zip(self.slots, self._programs):
            images.append(_image_entry(slot["program_address"], blob))
            programs.append({"engine": slot["engine"],
                             "address": slot["program_address"], "size": len(blob)})
            workers.append({
                "engine": slot["engine"],
                "program_address": slot["program_address"],
                "program_size": len(blob),
                "program_limit": slot["program_limit"],
                "program_sha256": hashlib.sha256(blob).hexdigest(),
                "scratch_address": slot["scratch_address"],
                "scratch_bytes": slot["scratch_bytes"],
            })
        return {
            "abi": MULTI_ENGINE_ABI,
            "rendezvous": RENDEZVOUS_SIG,
            "engines": self.num_engines,
            "engine_base_stride": ENGINE_BASE_STRIDE,
            "arena_base": self.arena_base,
            "arena_limit": self.arena_limit,
            "flag_clear_address": self.flag_clear_address,
            "programs": programs,
            "workers": workers,
            "regions": self.regions,
            "primary_only_ops": self.primary_only_ops,
            "images": images,
        }


def relocate_program(blob: bytes, old_base: int, new_base: int) -> bytes:
    """Rebase a closed program: rewrite every absolute jump target by the move.

    Relative jumps, data addresses and every other instruction are unchanged.
    Register-indirect jumps cannot be rebased and are refused, as is any
    absolute jump that leaves the program.
    """
    old_base, new_base = int(old_base), int(new_base)
    if old_base % 64 or new_base % 64:
        raise ValueError("program bases must be 64-byte aligned")
    size = len(blob)
    if size % user_dma_core.INSTRUCTION_SIZE_BYTES:
        raise ValueError("program is not a whole number of instructions")
    if old_base == new_base:
        return bytes(blob)
    absolute = (user_dma_core.JUMP_MODE_ABSOLUTE, user_dma_core.JUMP_MODE_JNZ,
                user_dma_core.JUMP_MODE_JZ)
    indirect = (user_dma_core.JUMP_MODE_REG_ABS, user_dma_core.JUMP_MODE_REG_RELA)
    data = bytearray(blob)
    for offset in range(0, size, user_dma_core.INSTRUCTION_SIZE_BYTES):
        word0, word1, word2 = struct.unpack_from("<3I", data, offset)
        if (word0 >> 8) & 0xF != user_dma_core.INSTRUCTION_JUMP:
            continue
        mode = word1 & 0xF
        if mode in indirect:
            raise ValueError("register-indirect jumps cannot be relocated")
        if mode not in absolute:
            continue
        target = (((word1 >> 22) & 0x3FF) | ((word2 & 0x3FFFFF) << 10)) << 3
        if not old_base <= target < old_base + size:
            raise ValueError(f"absolute jump to {target:#x} leaves the program")
        immediate = (target - old_base + new_base) >> 3
        if immediate >> 32:
            raise ValueError("relocated jump target exceeds the immediate field")
        word1 = (word1 & ~(0x3FF << 22) & 0xFFFFFFFF) | ((immediate & 0x3FF) << 22)
        word2 = (word2 & ~0x3FFFFF & 0xFFFFFFFF) | (immediate >> 10)
        struct.pack_into("<2I", data, offset + 4, word1, word2)
    return bytes(data)


def _image_entry(address: int, blob: bytes) -> dict:
    data = (torch.frombuffer(bytearray(blob), dtype=torch.uint8).clone()
            if blob else torch.empty(0, dtype=torch.uint8))
    return {"address": int(address), "size": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(), "data": data}


def manifest_descriptor(multi: dict) -> dict:
    """JSON-safe view of a multi-engine record (image bytes are bound by sha256)."""
    result = {key: value for key, value in multi.items() if key != "images"}
    result["images"] = [{key: value for key, value in image.items() if key != "data"}
                        for image in multi["images"]]
    return result


def engine_count(hardware: dict) -> int:
    """Engines a compiled whole-graph hardware section was built for."""
    multi = hardware.get("multi_engine") if isinstance(hardware, dict) else None
    return 1 if multi is None else int(multi["engines"])


# ------------------------------------------------------------- run side --
class WorkerRuntime:
    """Live worker engines for one multi-engine image; inert for one engine.

    Order (every run): ``start()`` (pre-clear flags if needed, start the
    workers) -> the caller starts the primary and waits for its HALT ->
    ``wait()`` for every worker queue before any readback.
    """

    def __init__(self, ue, multi: dict | None, *, timeout_s: float = 300.0):
        self.ue = ue
        self.multi = multi
        self.engines = 1 if multi is None else int(multi["engines"])
        self.timeout_s = float(timeout_s)
        self.workers: list = []
        self.sched = None
        self.worker_starts = 0
        self.upload_writes = 0
        self.upload_bytes = 0
        self.upload_seconds = 0.0
        self.scratch_zero_writes = 0
        self._needs_preclear = True
        if self.engines == 1:
            return
        require_board_engines(self.engines)
        stride = int(multi["engine_base_stride"])
        base = int(getattr(ue, "_base_addr", user_dma_core.UE_0_BASE_ADDR))
        mode = getattr(ue, "conv_geometry_mode", user_dma_core.CONV_GEOMETRY_LIVE_CSR)
        # init_unified_engine stays off (the default): no DRAM self-test, so
        # building the workers here cannot stomp the input/model arenas.
        self.workers = [
            user_dma_core.UnifiedEngine(
                BASE_ADDR=base + index * stride,
                clock_period_ns=getattr(ue, "_clock_period_ns", None),
                conv_geometry_mode=mode)
            for index in range(1, self.engines)]
        # Queue reset on the workers only (the caller already reset engine 0):
        # a bare SW_RESET register write, no DRAM side effects.
        for index, worker in enumerate(self.workers, start=1):
            worker.write_reg32(user_dma_core.UE_QUEUE_CTRL_ADDR, 0x80008000)
            deadline = time.monotonic() + 1.0
            while worker.is_queue_busy():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"engine {index} remains busy after queue reset")
                time.sleep(0.01)
        from multi_engine_shard import MultiEngineScheduler
        self.sched = MultiEngineScheduler(
            ue, num_engines=self.engines, workers=self.workers,
            allow_more_than_two_engines=True,
            handshake="four_phase", region_rendezvous="master_worker")
        # preclear_flags launches this precompiled CLEAR+HALT stub on every
        # engine instead of writing a fresh one at each engine's program cursor.
        for engine in self.sched.engines:
            engine._flag_clear_addr = int(multi["flag_clear_address"])

    def load(self) -> None:
        """Upload the stub + worker programs and zero every worker's scratch."""
        if self.engines == 1:
            return
        started = time.perf_counter_ns()
        for image in self.multi["images"]:
            data = image["data"]
            written = self.ue.dma_write(self.ue.h2c_device, int(image["address"]),
                                        data, data.numel())
            if written != data.numel():
                raise RuntimeError(
                    f"worker image at {int(image['address']):#x}: wrote {written} "
                    f"of {data.numel()} bytes")
            self.upload_writes += 1
            self.upload_bytes += int(written)
        zero = None
        for worker in self.multi["workers"]:
            size = int(worker["scratch_bytes"])
            if not size:
                continue
            if zero is None:
                zero = torch.zeros(_ZERO_CHUNK_BYTES, dtype=torch.uint8)
            address = int(worker["scratch_address"])
            for offset in range(0, size, _ZERO_CHUNK_BYTES):
                take = min(_ZERO_CHUNK_BYTES, size - offset)
                written = self.ue.dma_write(self.ue.h2c_device, address + offset,
                                            zero[:take], take)
                if written != take:
                    raise RuntimeError(f"zero-filling engine {worker['engine']} scratch failed")
                self.scratch_zero_writes += 1
        self.upload_seconds = (time.perf_counter_ns() - started) / 1e9
        self._needs_preclear = True

    def check_idle(self) -> None:
        for index, worker in enumerate(self.workers, start=1):
            if worker.is_queue_busy():
                raise RuntimeError(f"cannot start: worker engine {index} is busy")

    def start(self) -> None:
        """Pre-clear flags (first run / after a failed run), then start every worker."""
        if self.engines == 1:
            return
        if self._needs_preclear:
            self.sched.preclear_flags()
        self.check_idle()
        self._needs_preclear = True          # until this run is seen to finish
        addresses = [int(worker["program_address"]) for worker in self.multi["workers"]]
        self.sched.start_workers(addresses)
        self.worker_starts += len(addresses)

    def wait(self, deadline: float | None = None) -> None:
        """Wait for every worker queue to go idle (before any readback)."""
        if self.engines == 1:
            return
        deadline = time.monotonic() + self.timeout_s if deadline is None else deadline
        for index, worker in enumerate(self.workers, start=1):
            while worker.is_queue_busy():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"worker engine {index} never went idle")
                time.sleep(0.0001)
        self._needs_preclear = False
