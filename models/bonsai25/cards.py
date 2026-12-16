"""Row-parallel native INT2 projection of PrismML's folded ternary matrices."""
import contextlib
import multiprocessing
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from safetensors import safe_open

def row_slice(rows, rank, count):
    if rows % 128 or rows < count * 128:
        raise ValueError(f"Cannot split {rows} rows across {count} 128-lane cards")
    return slice(128 * ((rows // 128 * rank) // count), 128 * ((rows // 128 * (rank + 1)) // count))


# Each little-endian MLX field stores w + 1. The native INT2 datapath
# expects the low two bits of w, with one positive BF16 scale per 128 weights.
source = np.arange(256, dtype=np.uint16)
_INT2 = np.zeros(256, dtype=np.uint8)
_INVALID = np.zeros(256, dtype=bool)
for shift in (0, 2, 4, 6):
    code = (source >> shift) & 3
    _INVALID |= code == 3
    _INT2 |= (((code - 1) & 3) << shift).astype(np.uint8)


def pack_rows(weights, path, rows):
    key = "language_model." + path
    words = weights.get_slice(key + ".weight")[rows].numpy()
    scale = weights.get_slice(key + ".scales")[rows]
    bias = weights.get_slice(key + ".biases")[rows]
    if (words.dtype != np.uint32 or scale.shape != (len(words), words.shape[1] // 8)
            or not torch.equal(-scale, bias) or not torch.isfinite(scale).all() or (scale < 0).any()):
        raise ValueError(f"Unexpected ternary packing or affine parameters in {path}")
    raw = words.view(np.uint8)
    if _INVALID[raw].any():
        raise ValueError(f"Non-ternary weight code in {path}")
    return torch.from_numpy(_INT2[raw]), scale.bfloat16()


class Card:
    # Low memory is shared by all programs. Pin as many shards as will fit
    # above the staging area. Overflow weights live in an anonymous file.
    X, Y, PROGRAM, STAGING = 0x10000, 0x200000, 0x800000, 0x8000000

    def __init__(self, device, rank, count, directory, modules):
        import user_dma_core as u
        torch.set_num_threads(1)
        u.set_dma_device(device)
        u.configure_clock_from_hardware()
        info = u.read_hardware_info()
        if u.UE_VECTOR_SIZE != 128 or info.vector_size != 128 or not info.queue_mode or info.dram_size_gb < 4:
            raise RuntimeError(f"{device} is incompatible with the INT2 runner: {info}")
        self.geometry_regs = (u.UE_CONV_GEOM_ADDR, u.UE_CONV_CTRL_ADDR, u.UE_CONV_STRIDE_ADDR, u.UE_CONV_PIXSTEP_ADDR)
        self.live_geometry = None
        self.int_reg = u.UE_INT_REG
        self.ue = u.UnifiedEngine()
        self.ue.software_reset(run_dram_self_test=False)
        limit = 4 << 30
        self.spill = tempfile.TemporaryFile()
        self.entries = {}
        self.calls = 0
        self.launches = 0
        with safe_open(directory / "model.safetensors", framework="pt") as weights:
            shards = []
            for mod in modules:
                if mod["embedding"]:
                    continue
                path = mod["path"]
                n, words = weights.get_slice("language_model." + path + ".weight").get_shape()
                rows = row_slice(n, rank, count)
                k, height = words * 16, rows.stop - rows.start
                if k % 128 or self.X + k * 2 > self.Y or self.Y + height * 2 > self.PROGRAM:
                    raise ValueError(f"Projection {path} exceeds the GEMV buffer dimensions")
                size = height * (k // 4 + k // 64)
                shards.append((path, rows, k, height, size))
            weights_start = self.STAGING + max(s[-1] for s in shards)
            cursor = weights_start
            if cursor >= limit:
                raise ValueError("Largest projection exceeds available card memory")
            program = self.PROGRAM
            for path, rows, k, height, size in shards:
                data, scales = pack_rows(weights, path, rows)
                if cursor + size <= limit:
                    addr, offset = cursor, None
                    cursor += size
                    self.write(addr, data)
                    self.write(addr + data.numel(), scales)
                else:
                    addr, offset = self.STAGING, self.spill.tell()
                    self.spill.write(memoryview(data.numpy()).cast("B"))
                    self.spill.write(memoryview(scales.view(torch.uint16).numpy()).cast("B"))
                programs = {}
                # The language-model head receives only the final hidden state.
                batches = (1,) if path == 'lm_head' else (1, 2, 4, 8, 16, 32)
                for batch in batches:
                    if (self.X + batch * k * 2 > self.Y or self.Y + batch * height * 2 > self.PROGRAM
                            or batch * (k + 128) * 2 > u.URAM_BANK_BYTES):
                        continue
                    ue = self.ue
                    ue.clear_capture_buffer()
                    ue.clear_inst_id()
                    ue.start_capture()
                    self.capture_projection(batch, k, height, addr, addr + data.numel())
                    ue.generate_instruction_halt()
                    ue.stop_capture()
                    length = (ue.get_capture_instruction_size_bytes() + 63) // 64 * 64
                    if program + length > self.STAGING:
                        raise ValueError("Captured projections exceed reserved space")
                    if ue.write_captured_instructions_to_dram(program) != length:
                        raise OSError(f"Incomplete program upload for {path}")
                    # The legacy capture programs live geometry registers on the host.
                    # Restore this shape when switching between captured programs.
                    programs[batch] = (program, ue._capture_conv_geometry)
                    program += length
                self.entries[path] = (programs, height, k, offset, size)
        self.spill.flush()
        self.info = (device, len(self.entries), self.spill.tell(), cursor - weights_start)

    def capture_projection(self, rows, k, n, weights, scales):
        import user_dma_core as u
        ue = self.ue
        if rows == 1:
            ue.quantized_matmat_core(M=1, K=k, N=n, A_DRAM_ADDR=self.X, B_DRAM_ADDR=weights,
                                     SCALE_DRAM_ADDR=scales, OUTPUT_DRAM_ADDR=self.Y, data_type=u.TYPE.INT2)
            return
        groups = k // u.UE_VECTOR_SIZE
        # A 1xW INT2 convolution computes rows independent dot products, replaying
        # each weight strip from SRAM across all tokens. Factor very wide inputs
        # across taps to fit the 7-bit channel-tile field.
        width = next((w for w in range(1, 16) if groups % w == 0 and groups // w <= 127), None)
        if width is None:
            raise ValueError(f"Input width {k} exceeds the INT2 convolution geometry")
        strip = min(128, u.SCALE_BRAM_ELEMENTS // groups, u.URAM_BANK_BYTES // (k // 4))
        if strip < 1:
            raise ValueError(f"One {k}-element weight row exceeds scale or activation SRAM")
        strip = 1 << (strip.bit_length() - 1)
        out_sram = rows * k * 2
        ue.accelerator_memory_to_sram(self.X, 0, rows * k)
        for column in range(0, n, strip):
            count = min(strip, n - column)
            ue.accelerator_memory_to_scale_sram(scales + column * groups * 2, count * groups)
            ue.start_queue_for_conv2d_operation(
                act_sram_start_addr=0, output_sram_wb_addr=out_sram,
                weights_dram_addr=weights + column * (k // 4), kernel_w=width, kernel_h=1,
                ct=groups // width, oc_count=count, out_w=1, out_h=rows, w_pad=width,
                stride_s=1, data_type=u.TYPE.INT2, weight_reuse=True,
            )
            ue.sram_to_accelerator_memory(out_sram, self.Y + column * 2, rows * count,
                                         stride_bytes_per_chunk=count * 2, stride_jump_bytes=n * 2)

    def write(self, addr, tensor):
        size = tensor.numel() * tensor.element_size()
        if self.ue.dma_write(self.ue.h2c_device, addr, tensor, size) != size:
            raise OSError("Incomplete H2C transfer")

    def project(self, path, inputs):
        programs, n, k, offset, size = self.entries[path]
        if inputs.ndim != 2 or inputs.shape[1] != k or inputs.dtype != np.uint16:
            raise ValueError(f"Invalid projection input for {path}")
        if offset is not None:
            self.spill.seek(offset)
            for start in range(0, size, 8 << 20):
                expected = min(8 << 20, size - start)
                chunk = bytearray(self.spill.read(expected))
                if len(chunk) != expected:
                    raise OSError(f"Incomplete staged weights for {path}")
                self.write(self.STAGING + start, torch.frombuffer(chunk, dtype=torch.uint8))
        out = torch.empty((len(inputs), n), dtype=torch.bfloat16)
        begin = 0
        while begin < len(inputs):
            remaining = len(inputs) - begin
            batch = max(rows for rows in programs if rows <= remaining)
            activations = torch.from_numpy(inputs[begin:begin + batch])
            self.write(self.X, activations)
            self.ue.write_reg32(self.int_reg, 0)
            program, geometry = programs[batch]
            if geometry is not None and geometry != self.live_geometry:
                for register, value in zip(self.geometry_regs, geometry):
                    self.ue.write_reg32(register, value)
                self.live_geometry = geometry
            self.ue.start_execute_from_dram(program)
            deadline = time.monotonic() + 30
            while (self.ue.read_reg32(self.int_reg) & 3) != 2 or self.ue.is_queue_busy():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{path} did not finish on {self.ue.user_device}")
            size_out = batch * n * 2
            if self.ue.dma_read(self.ue.c2h_device, self.Y, out[begin:begin + batch], size_out) != size_out:
                raise OSError("Incomplete C2H transfer")
            begin += batch
            self.launches += 1
        self.calls += len(inputs)
        return out.view(torch.uint16).numpy()


def _load(*args):
    global card
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        card = Card(*args)
    return card.info


def _project(path, inputs):
    return card.project(path, inputs)


def _counters():
    return card.calls, card.launches


class ThreeCards(contextlib.ExitStack):
    def __init__(self, devices, directory, modules):
        super().__init__()
        if len(devices) != 3 or len(set(devices)) != 3:
            raise ValueError("Select three distinct XDMA devices")
        self.devices = list(devices)
        ctx = multiprocessing.get_context("spawn")
        try:
            self.workers = [self.enter_context(ProcessPoolExecutor(1, mp_context=ctx)) for _ in devices]
            futures = [w.submit(_load, dev, rank, len(devices), directory, modules)
                       for rank, (w, dev) in enumerate(zip(self.workers, devices))]
            self.resident_bytes = 0
            for f in futures:
                dev, matrices, spilled, resident = f.result()
                self.resident_bytes += resident
                print(f"{dev}: {matrices} matrix shards, {spilled / 2**30:.2f} GiB staged from host", flush=True)
        except BaseException:
            self.close()
            raise

    def project(self, path, x):
        inputs = x.reshape(-1, x.shape[-1]).bfloat16().contiguous().view(torch.uint16).numpy()
        futures = [w.submit(_project, path, inputs) for w in self.workers]
        out = np.concatenate([f.result() for f in futures], axis=-1)
        return torch.from_numpy(out).view(torch.bfloat16).float().reshape(*x.shape[:-1], -1)

    def counters(self):
        return dict(zip(self.devices, [worker.submit(_counters).result() for worker in self.workers]))
