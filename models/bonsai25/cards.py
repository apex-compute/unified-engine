"""Run resident tensor-parallel programs and relay opaque BF16 vectors."""
import contextlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

from .model import CARDS, HIDDEN

VECTOR_BYTES = HIDDEN * 2


class Exchange:
    """One writer per rank, double buffered so peers can finish reading a round."""

    def __init__(self, rank, shared, barrier):
        self.rank = rank
        self.barrier = barrier
        data = memoryview(shared).cast("B")
        self.slots = [data[i:i + VECTOR_BYTES] for i in range(0, len(data), VECTOR_BYTES)]
        self.round = 0

    def bind(self, engine):
        # Keep both channels open for the lifetime of this device worker.
        self.reader = open(engine.c2h_device, "r+b", buffering=0)
        self.writer = open(engine.h2c_device, "r+b", buffering=0)

    def transfer(self, engine, source, dest, *, embedding=False):
        base = (self.round % 2) * CARDS
        self.round += 1
        if not embedding or self.rank == 0:
            engine.check_range(source, VECTOR_BYTES)
            data = os.pread(self.reader.fileno(), VECTOR_BYTES, source)
            if len(data) != VECTOR_BYTES:
                raise OSError(f"Short FPGA read at {source:#x}")
            self.slots[base + self.rank][:] = data
        self.barrier.wait(timeout=30)
        if embedding and self.rank == 0:
            return
        # The local partial is still in the projection output buffer. Send
        # just the peer's vector, preserving every BF16 payload bit.
        peer = self.slots[base + 1 - self.rank]
        engine.check_range(dest, VECTOR_BYTES)
        if os.pwrite(self.writer.fileno(), peer, dest) != VECTOR_BYTES:
            raise OSError(f"Short FPGA write at {dest:#x}")


def _init(rank, shared, barrier):
    global exchange
    exchange = Exchange(rank, shared, barrier)


def _load(device, directory, cfg):
    global stage
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        from .decoder import Stage
        stage = Stage.load(device, exchange.rank, directory, cfg)
        exchange.bind(stage.e)
    return stage.resident_bytes


def _step(position, token, logits):
    try:
        return stage.step(position, token, logits, exchange)
    except BaseException:
        exchange.barrier.abort()
        raise


class Cards(contextlib.ExitStack):
    def __init__(self, devices, directory, cfg):
        super().__init__()
        count = len(devices)
        if count != CARDS or len(set(devices)) != count:
            raise ValueError("Select two distinct XDMA devices")
        self.devices = list(devices)
        self.launches = [0] * count
        ctx = multiprocessing.get_context("spawn")
        self.shared = ctx.RawArray("B", 2 * count * VECTOR_BYTES)
        self.barrier = ctx.Barrier(count)
        try:
            self.workers = [self.enter_context(ProcessPoolExecutor(
                1, mp_context=ctx, initializer=_init, initargs=(rank, self.shared, self.barrier)))
                for rank in range(count)]
            loads = [w.submit(_load, dev, directory, cfg) for w, dev in zip(self.workers, devices)]
            self.resident_bytes = sum(f.result() for f in loads)
        except BaseException:
            self.close()
            raise

    def step(self, token, position, logits):
        jobs = [worker.submit(_step, position, token, logits) for worker in self.workers]
        for rank, job in enumerate(jobs):
            output, launches = job.result()
            self.launches[rank] += launches
        return output  # Only the final rank runs the vocabulary head.

    def counters(self):
        return dict(zip(self.devices, self.launches))
