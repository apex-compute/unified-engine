"""Strict hardware I/O and the same driver connected to the opaque RTL SDK."""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
import struct
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Bonsai always targets the INT2 profile; do not replace an explicit legacy setting.
os.environ.setdefault('ANDROMEDA_INT2', '1')
import user_dma_core as core


def validate_memory_window(base, size):
    """Keep every allocation inside the engine's 32-bit byte address space."""
    if (type(base) is not int or type(size) is not int or base < 0 or size <= 0
            or base % 256 or size % 256 or base + size > 1 << 32):
        raise ValueError('DRAM window must be 256-byte aligned and fit in 32-bit addresses')


def buffer_bytes(buffer, size):
    if isinstance(buffer, torch.Tensor):
        raw = core.tensor_le_bytes(buffer)
    else:
        raw = bytes(buffer)
    if len(raw) < size:
        raise ValueError(f"buffer has {len(raw)} bytes, requested {size}")
    return raw[:size]


class HardwareEngine(core.UnifiedEngine):
    """Fail on short DMA/register I/O instead of continuing with stale tensors."""

    dram_base = 0x80000000
    dram_bytes = 2 * 1024**3

    def __init__(self, *, dram_base=None, dram_bytes=None, **kwargs):
        self.dram_base = self.dram_base if dram_base is None else dram_base
        self.dram_bytes = self.dram_bytes if dram_bytes is None else dram_bytes
        validate_memory_window(self.dram_base, self.dram_bytes)
        super().__init__(**kwargs)

    def check_range(self, address, size):
        if size < 0 or address < self.dram_base or address + size > self.dram_base + self.dram_bytes:
            raise ValueError(f"DRAM access outside model window: {address:#x} + {size}")

    def dma_write(self, device, address, buffer, size):
        self.check_range(address, size)
        raw = buffer_bytes(buffer, size)
        count = super().dma_write(self.h2c_device, address, raw, size)
        if count != size:
            raise OSError(f"short DMA write at {address:#x}: {count}/{size}")
        return count

    def dma_read(self, device, address, buffer, size):
        self.check_range(address, size)
        # Validate the whole read before copying, preserving the destination on
        # short I/O. The shared copy helper also handles host byte order.
        if isinstance(buffer, torch.Tensor):
            if buffer.device.type != 'cpu' or not buffer.is_contiguous():
                raise ValueError('DMA destination must be a contiguous CPU tensor')
            destination = buffer.detach().reshape(-1).view(torch.uint8)
            capacity = destination.numel()
        else:
            destination = memoryview(buffer).cast('B')
            if destination.readonly:
                raise ValueError('DMA destination must be writable')
            capacity = len(destination)
        if size > capacity:
            raise ValueError(f'DMA destination has {capacity} bytes, requested {size}')
        if size == 0:
            return 0
        fd = os.open(self.c2h_device, os.O_RDWR)
        try:
            raw = bytearray(size)
            for offset in range(0, size, core.DMA_MAX_CHUNK_BYTES):
                want = min(core.DMA_MAX_CHUNK_BYTES, size - offset)
                # XDMA does not advance its file position after a transfer.
                os.lseek(fd, address + offset, os.SEEK_SET)
                chunk = os.read(fd, want)
                if len(chunk) != want:
                    raise OSError(f"short DMA read at {address + offset:#x}: {len(chunk)}/{want}")
                raw[offset:offset + want] = chunk
        finally:
            os.close(fd)
        core.dma_copy_into(buffer if isinstance(buffer, torch.Tensor) else destination, raw, size)
        return size

    def user_write_reg32(self, address, value):
        offset = address + self._base_addr - core.AXI_LITE_TRANSLATION_OFFSET
        if os.pwrite(self._get_user_fd(), struct.pack(core.REG32_FORMAT, value & 0xffffffff), offset) != 4:
            raise OSError("short register write")

    def user_read_reg32(self, address):
        offset = address + self._base_addr - core.AXI_LITE_TRANSLATION_OFFSET
        raw = os.pread(self._get_user_fd(), 4, offset)
        if len(raw) != 4:
            raise OSError("short register read")
        return struct.unpack(core.REG32_FORMAT, raw)[0]

    def close(self):
        if self._user_fd is not None:
            os.close(self._user_fd)
            self._user_fd = None

    def execute(self, program_addr, *, timeout=120.0, max_cycles=100_000_000):
        self.write_reg32(core.UE_INT_REG, 1)
        self.start_execute_from_dram(program_addr)
        deadline = time.monotonic() + timeout
        while (self.read_reg32(core.UE_INT_REG) & 3) != 2 or self.is_queue_busy():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Bonsai program at {program_addr:#x} timed out")
            time.sleep(.001)


class SimulationEngine(HardwareEngine):
    """AXI simulation of generated instructions; no Python operation emulation."""

    dram_base = 0

    def __init__(self, library, **kwargs):
        self.lib = C.CDLL(str(Path(library).resolve()))
        signatures = {
            'ue_sim_spec_json': (C.c_char_p, []),
            'ue_sim_spec_sha256': (C.c_char_p, []),
            'ue_sim_create': (C.c_void_p, [C.c_char_p, C.c_char_p]),
            'ue_sim_reset': (C.c_int, [C.c_void_p]),
            'ue_sim_destroy': (None, [C.c_void_p]),
            'ue_sim_error': (C.c_char_p, [C.c_void_p]),
            'ue_sim_write32': (C.c_int, [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint8]),
            'ue_sim_read32': (C.c_int, [C.c_void_p, C.c_uint32, C.POINTER(C.c_uint32)]),
            'ue_sim_load': (C.c_int, [C.c_void_p, C.c_uint64, C.c_void_p, C.c_size_t]),
            'ue_sim_read_memory': (C.c_int, [C.c_void_p, C.c_uint64, C.c_void_p, C.c_size_t]),
            'ue_sim_wait_halt': (C.c_int, [C.c_void_p, C.c_uint64]),
            'ue_sim_cycles': (C.c_uint64, [C.c_void_p]),
        }
        for name, (result, args) in signatures.items():
            fn = getattr(self.lib, name)
            fn.restype, fn.argtypes = result, args
        self.spec = json.loads(self.lib.ue_sim_spec_json())
        if self.spec['architecture']['max_n'] != 128:
            raise ValueError("Bonsai INT2 requires a 128-lane simulator")
        self.dram_bytes = min(self.spec['profile']['dram_bytes'], 4 * 1024**3)
        core.UE_AXI_DATA_WIDTH_BITS = self.spec['profile']['axi_data_width']
        self.handle = self.lib.ue_sim_create(self.lib.ue_sim_spec_sha256(), None)
        if not self.handle:
            raise RuntimeError("failed to create RTL simulator")
        self._check(self.lib.ue_sim_reset(self.handle))
        kwargs.setdefault('clock_period_ns', 1000 / self.spec['profile']['clock_mhz'])
        kwargs.setdefault('params_dram_base', 0x100000)
        kwargs.setdefault('tensor_dram_base', 0x1000000)
        kwargs.setdefault('program_dram_base', self.dram_bytes - 16 * 1024**2)
        super().__init__(**kwargs)

    def _check(self, result):
        if result != 0:
            message = self.lib.ue_sim_error(self.handle)
            raise RuntimeError(message.decode() if message else "RTL simulator error")

    def close(self):
        if getattr(self, 'handle', None):
            self.lib.ue_sim_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def user_write_reg32(self, address, value):
        self._check(self.lib.ue_sim_write32(self.handle, address, value, 15))

    def user_read_reg32(self, address):
        value = C.c_uint32()
        self._check(self.lib.ue_sim_read32(self.handle, address, C.byref(value)))
        return value.value

    def dma_write(self, device, address, buffer, size):
        self.check_range(address, size)
        raw = buffer_bytes(buffer, size)
        self._check(self.lib.ue_sim_load(self.handle, address, raw, size))
        return size

    def dma_read(self, device, address, buffer, size):
        self.check_range(address, size)
        raw = C.create_string_buffer(size)
        self._check(self.lib.ue_sim_read_memory(self.handle, address, raw, size))
        if isinstance(buffer, torch.Tensor):
            dest = buffer.view(torch.uint8).reshape(-1)
            if dest.numel() < size:
                raise ValueError("DMA destination too short")
            core.dma_copy_into(buffer, raw.raw, size)
        else:
            buffer[:size] = raw.raw
        return size

    @property
    def cycles(self):
        return self.lib.ue_sim_cycles(self.handle)

    def execute(self, program_addr, *, timeout=120.0, max_cycles=100_000_000):
        self.write_reg32(core.UE_INT_REG, 1)
        self.start_execute_from_dram(program_addr)
        self._check(self.lib.ue_sim_wait_halt(self.handle, max_cycles))


class CaptureEngine(core.UnifiedEngine):
    """Compile/inspect a model without opening an FPGA or pretending to run it."""

    dram_base = 0x80000000
    dram_bytes = 2 * 1024**3

    def __init__(self, *, axi_width=256, dram_base=0x80000000,
                 dram_bytes=2 * 1024**3, **kwargs):
        if axi_width not in (256, 512):
            raise ValueError("AXI width must be 256 or 512")
        validate_memory_window(dram_base, dram_bytes)
        self.dram_base, self.dram_bytes = dram_base, dram_bytes
        core.UE_AXI_DATA_WIDTH_BITS = axi_width
        kwargs.setdefault('clock_period_ns', 4)
        super().__init__(**kwargs)
        self.setup_writes = {}

    def dma_write(self, device, address, buffer, size):
        self.setup_writes[address] = buffer_bytes(buffer, size)
        return size

    def dma_read(self, *args, **kwargs):
        raise RuntimeError("capture backend cannot execute/read model tensors")

    def user_read_reg32(self, *args):
        raise RuntimeError("capture backend cannot read hardware registers")

    def user_write_reg32(self, *args):
        raise RuntimeError("capture backend cannot write hardware registers")

    def execute(self, *args, **kwargs):
        raise RuntimeError("capture backend cannot execute model instructions")
