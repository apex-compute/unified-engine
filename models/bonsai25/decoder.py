"""Compile one tensor-parallel shard of the 27B decoder to a resident UE program.

All torch operations in this module prepare static weights or tables at load time.
Each attention and MLP shard writes a partial result. All ranks sum the same
BF16 contributions in the same order on device before the next operation.
"""
import math
import time

import torch
from safetensors import safe_open

from models.bonsai.backend import HardwareEngine, core as u
from models.bonsai.bundle import _patch_immediate
from models.bonsai.model import device_embedding, row_address
from .model import CONTEXT, HIDDEN, VOCAB, partition
from .packing import hadamard, pack_rows

PROGRAM = 0xfe000000
GROUP = 6  # Query heads sharing each key/value head.
ZERO_TILE = 256 * 1024  # BF16 elements, fits in one bank and covers the full mask.
ADD, SUB, MUL = u.UE_MODE.ELTWISE_ADD, u.UE_MODE.ELTWISE_SUB, u.UE_MODE.ELTWISE_MUL


class Stage:
    @classmethod
    def load(cls, device, rank, directory, cfg):
        torch.set_num_threads(1)
        u.set_dma_device(device)
        u.configure_clock_from_hardware()
        info = u.configured_hardware_info()
        if (u.UE_VECTOR_SIZE != 128 or info.vector_size != 128 or not info.queue_mode
                or info.dram_size_gb < 4 or info.sram_size_code != 0 or u.ue_dot_z_rows() < 4095):
            raise RuntimeError(f"{device} is incompatible with the INT2 decoder: {info}")
        engine = HardwareEngine(dram_base=0, dram_bytes=1 << 32, params_dram_base=0x10000,
                                program_dram_base=PROGRAM)
        if engine.is_queue_busy():
            raise RuntimeError(f"{device} is busy")
        engine.software_reset(run_dram_self_test=False)
        with safe_open(directory / "model.safetensors", framework="pt") as weights:
            return cls(engine, rank, weights, cfg)

    def __init__(self, engine, rank, weights, cfg):
        self.e = engine
        self.rank = rank
        self.context = CONTEXT
        self.layers = cfg["num_hidden_layers"]
        # text_config.rms_norm_eps (1e-6, checked by read_config), added as N * eps on the LALU RSQRT step.
        self.eps = cfg["rms_norm_eps"]
        self.heads = partition(6, rank)
        self.segments = []
        self.resident_bytes = 0
        self.buffers = {}
        self.zeros = self.buf("zeros", ZERO_TILE, zero=True)
        self.peer = self.buf("peer", HIDDEN)
        self.hidden = self.buf("hidden", HIDDEN)
        self.normed = self.buf("normed", HIDDEN)
        self.identity = self.constant(torch.eye(128))
        self.hadamard, self.hscale = map(self.constant, hadamard())
        self.q_gamma = self.constant(torch.full((128,), 1 / 128))
        self.k_gamma = self.constant(torch.full((128,), 1 / math.sqrt(128)))
        self.tables(cfg)
        self.weights = weights
        self.compile()
        del self.weights, self.last_signs

    def alloc(self, nbytes):
        addr = self.e.allocate_params_dram(nbytes, align_bytes=256)
        if addr + nbytes > PROGRAM:
            raise MemoryError(f"Stage {self.rank} exceeds 4 GiB of onboard DRAM")
        return addr

    def write(self, addr, data):
        size = data.nbytes if isinstance(data, torch.Tensor) else len(data)
        self.e.dma_write(self.e.h2c_device, addr, data, size)

    def constant(self, data):
        if data.dtype != torch.uint8:
            data = data.bfloat16()
        addr = self.alloc(data.nbytes)
        self.write(addr, data.contiguous())
        return addr

    def buf(self, name, elements, *, zero=False):
        key = (name, elements)
        if key not in self.buffers:
            addr = self.alloc(elements * 2)
            self.buffers[key] = addr
            if zero:
                self.write(addr, bytes(elements * 2))
        return self.buffers[key]

    def recurrent(self, elements):
        addr = self.alloc(elements * 2)
        # A new request clears both KV and recurrent state on device. Keep
        # the same zero tile in SRAM for all chunks, including a short tail.
        skip = self.e._emit_forward_skip_jz(self.reset, PROGRAM)
        tile = ZERO_TILE
        self.e.accelerator_memory_to_sram(self.zeros, 0, min(tile, elements))
        for offset in range(0, elements, tile):
            self.e.sram_to_accelerator_memory(0, addr + offset * 2, min(tile, elements - offset))
        skip()
        return addr

    def tables(self, cfg):
        inv_freq = cfg["rope_parameters"]["rope_theta"] ** (-torch.arange(0, 64, 2).float() / 64)
        angles = torch.outer(torch.arange(self.context).float(), inv_freq)
        self.rope = self.constant(torch.cat([angles.cos(), angles.cos(), -angles.sin(), angles.sin()], 1))
        # Only the last 128 columns of each causal mask row can be nonzero.
        mask = torch.full((128, 128), float("-inf")).triu(1)
        self.tails = self.constant(mask)
        self.masks = self.buf("causal mask", GROUP * self.context)
        # Q is pre-scaled, so the dynamic kernel only uses V.T and GROUP score rows.
        self.scratch = self.buf("attention scratch", self.context * (256 + GROUP))

    def causal_mask(self):
        """Build six tightly packed mask rows with the current aligned width."""
        e = self.e
        e.accelerator_memcpy(self.zeros, self.masks, GROUP * self.context * 2)
        tail, dest, stride = [e.alloc_isa_reg() for _ in range(3)]
        # pos % 128 == pos + 128 - aligned length.
        e.generate_instruction_add_imm(self.pos, 128, tail)
        e.generate_instruction_reg_sub(tail, tail, self.seq)
        row_address(e, tail, tail, self.tails, 256)
        e.generate_instruction_shr(stride, self.seq, 2)  # 4 BF16 elements per address word
        e.generate_instruction_add_set(dest, (self.masks - 256) >> 3)
        for _ in range(GROUP):
            e.generate_instruction_add_reg(dest, dest, stride)
            e.accelerator_memcpy(0, 0, 256, gr_src_addr=tail, gr_dst_addr=dest)
        for _ in range(3):
            e.release_isa_reg()

    def weight(self, name, *shape):
        t = self.weights.get_tensor("language_model." + name)
        if t.shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {tuple(t.shape)}")
        return t

    def parameter(self, data):
        self.resident_bytes += 2 * data.numel()
        return self.constant(data)

    def matrix(self, path, k, n, *, rows=None, columns=None, embedding=False):
        """Shard independent outputs by row, and reduction inputs by Hadamard block."""
        shape = self.weights.get_slice("language_model." + path + ".weight").get_shape()
        if tuple(shape) != (n, k // 16):
            raise ValueError(f"Incorrect matrix shape for {path}: {shape}")
        signs = self.weight(path + ".signs", k)
        if columns is not None:
            signs = signs[columns]
            k = len(signs)
        if k % 1024 or not (signs.abs() == 1).all():
            raise ValueError(f"Invalid Hadamard blocks for {path}")
        rows = rows or [slice(0, n)]
        n = sum(r.stop - r.start for r in rows)
        stride = 128 if embedding else k // 64
        data, scales = self.alloc(n * k // 4), self.alloc(n * stride)
        self.resident_bytes += n * (k // 4 + stride)
        offset = 0
        for r in rows:
            for start in range(r.start, r.stop, 4096):
                w, s = pack_rows(self.weights, path, slice(start, min(r.stop, start + 4096)), columns)
                if embedding:
                    s = torch.nn.functional.pad(s, (0, stride // 2 - s.size(1)))
                self.write(data + offset * (k // 4), w)
                self.write(scales + offset * stride, s)
                offset += len(w)
        return data, scales, signs, k, n

    def binary(self, mode, a, b, dest, length):
        self.e.eltwise_core_dram(1, length, a, b, dest, mode)

    def norm(self, src, dest, path, rows=1, width=HIDDEN):
        gamma = self.parameter(self.weight(path + ".weight", width))
        self.e.rms_norm_core_dram_epsilon(rows, width, src, dest, gamma, epsilon=self.eps)

    def transform(self, src, dest, width):
        self.e.quantized_matmat_core(M=width // 1024, K=1024, N=1024, A_DRAM_ADDR=src,
                                     B_DRAM_ADDR=self.hadamard, SCALE_DRAM_ADDR=self.hscale,
                                     OUTPUT_DRAM_ADDR=dest, data_type=u.TYPE.INT2)

    def embedding(self, token):
        data, scales, signs, _, _ = self.matrix("model.embed_tokens", HIDDEN, VOCAB, embedding=True)
        temp = self.buf("embedding", HIDDEN)
        device_embedding(self.e, token, self.tmp, HIDDEN, data, scales, HIDDEN // 4, 128, temp)
        self.transform(temp, self.hidden, HIDDEN)
        self.binary(MUL, self.hidden, self.parameter(signs), self.hidden, HIDDEN)

    def project(self, path, src, k, n, *, rows=None, columns=None, silu=False, head=False, reuse=False):
        data, scales, signs, k, n = self.matrix(path, k, n, rows=rows, columns=columns)
        signed, rotated = self.buf("signed", k), self.buf("rotated", k)
        dest = self.buf(path.rsplit(".", 1)[-1], n)
        # Adjacent Q/K/V and gate/up projections often share a sign vector.
        # Reuse the rotated input only within an explicitly shared input group.
        if not reuse or self.last_source != src or not torch.equal(self.last_signs, signs):
            self.binary(MUL, src, self.parameter(signs), signed, k)
            self.transform(signed, rotated, k)
        self.last_source, self.last_signs = src, signs
        self.e.quantized_matmat_core(M=1, K=k, N=n, A_DRAM_ADDR=rotated, B_DRAM_ADDR=data,
                                     SCALE_DRAM_ADDR=scales, OUTPUT_DRAM_ADDR=dest, data_type=u.TYPE.INT2,
                                     silu_enable=silu, write_back_disable=head)
        return dest

    def attention(self, path):
        e = self.e
        # Each board owns two entire KV groups and their twelve queries.
        first, end = self.heads.start // 256, self.heads.stop // 256
        kv0, kv1 = first // GROUP, end // GROUP
        width = (end - first) * 256
        both = self.project(path + "q_proj", self.normed, HIDDEN, 12288,
                            rows=[slice(first * 512, end * 512)])
        kv_rows = [slice(kv0 * 256, kv1 * 256)]
        k = self.project(path + "k_proj", self.normed, HIDDEN, 1024, rows=kv_rows, reuse=True)
        v = self.project(path + "v_proj", self.normed, HIDDEN, 1024, rows=kv_rows, reuse=True)
        q, gate, attn = (self.buf(name, width) for name in ("q", "gate", "attn"))
        for offset, dest in ((0, q), (512, gate)):
            e.accelerator_memory_to_sram(both + offset, 0, width, stride_bytes_per_chunk=512,
                                         stride_jump_bytes=1024)
            e.sram_to_accelerator_memory(0, dest, width)
        q_gamma = self.parameter(self.weight(path + "q_norm.weight", 256) / 16)
        e.rms_norm_core_dram_epsilon(end - first, 256, q, q, q_gamma, epsilon=self.eps)
        self.norm(k, k, path + "k_norm", kv1 - kv0, 256)
        for src, count in ((q, end - first), (k, kv1 - kv0)):
            for h in range(count):
                base = src + h * 512
                e.rope_hf_core_decode_d64(64, base, base, self.rope, self.pos, self.tmp)
        for h in range(kv0, kv1):
            key, value = (self.recurrent(self.context * 256) for _ in range(2))
            for cache, src in ((key, k), (value, v)):
                row_address(e, self.tmp, self.pos, cache, 512)
                e.accelerator_memcpy(src + (h - kv0) * 512, 0, 512, gr_dst_addr=self.tmp)
            offset = (h - kv0) * GROUP * 512
            e.unified_attention_core(
                batch=GROUP, aligned_seq_len=self.context, head_dim=256,
                Q_DRAM_ADDR=q + offset, K_DRAM_ADDR=key, V_DRAM_ADDR=value,
                BIAS_DRAM_ADDR=self.masks, OUTPUT_DRAM_ADDR=attn + offset,
                SCRATCH_DRAM_ADDR=self.scratch, IDENTITY_DRAM_ADDR=self.identity,
                gpr_batch_reg=self.batch, gpr_aligned_seq_len_reg=self.seq, q_pre_scaled=True,
                softmax_epsilon=1e-10)  # 1 / (eps + sum(exp)): a fully masked row gives 0, not NaN
        e.matmat_mul_core(width // 128, 128, 128, gate, self.identity, gate, sigmoid_enable=True)
        self.binary(MUL, attn, gate, attn, width)
        return self.project(path + "o_proj", attn, 6144, HIDDEN, columns=self.heads)

    def coefficients(self, path):
        """beta = sigmoid(b), alpha = exp(-exp(A_log) * softplus(a + dt_bias))."""
        e = self.e
        a, b, relu = (self.buf(name, 128, zero=True) for name in ("alpha", "beta", "relu"))
        first, end = self.heads.start // 128, self.heads.stop // 128
        for name, dest in (("a", a), ("b", b)):
            weights = self.weight(path + "in_proj_" + name + ".weight", 48, HIDDEN)[first:end]
            # One AXI-aligned 32-output strip covers 24 local heads.
            padded = self.parameter(torch.nn.functional.pad(weights, (0, 0, 0, 32 - len(weights))))
            e.matmat_mul_core(1, HIDDEN, 32, self.normed, padded, dest, sigmoid_enable=name == "b")
        padding = (0, 128 - (end - first))
        bias = self.parameter(torch.nn.functional.pad(self.weight(path + "dt_bias", 48)[first:end], padding))
        decay = self.parameter(torch.nn.functional.pad(-self.weight(path + "A_log", 48)[first:end].exp(), padding))
        self.binary(ADD, a, bias, a, 128)
        # Stable softplus = relu(x) + log(1 + exp(x - 2 * relu(x))).
        e.matmat_mul_core(1, 128, 128, a, self.identity, relu, clamp_enable=True)
        self.binary(SUB, a, relu, a, 128)
        self.binary(SUB, a, relu, a, 128)
        e.accelerator_memory_to_sram(a, 0, 128)
        e.exp_core(0, 256, 128)
        e.broadcast_add(1.0, 256, 0, 128)
        e.sram_to_accelerator_memory(0, a, 128)
        e.matmat_mul_core(1, 128, 128, a, self.identity, a, log_enable=True)
        self.binary(ADD, relu, a, a, 128)
        self.binary(MUL, a, decay, a, 128)
        e.accelerator_memory_to_sram(a, 0, 128)
        e.exp_core(0, 256, 128)
        e.sram_to_accelerator_memory(256, a, 128)
        return a, b

    def scale_lane(self, coeff, lane, src, dest, size):
        """Select one signed BF16 lane by dotting with identity[lane] in bank B."""
        e = self.e
        e.ue_arithmetic_op(
            broadcast_mode=0, max_clear_en=0, stride_z=1, lalu_a=e.float_to_bf16(-math.inf),
            lalu_b=e.float_to_bf16(math.inf), lalu_mode=u.LALU_MODE.CLAMP.value, scalar=0,
            uram_section=u.URAM_SECTION.URAM_A.value, uram_dst_addr=0, uram_wb_addr=0,
            uram_write_src=u.URAM_WRITE_SRC.URAM_WB_DISABLE.value, mode=u.UE_MODE.BF16_DOT_PRODUCT,
            data_type=0, uram_a_start_addr=coeff // 256, uram_b_start_addr=lane, uram_length=1,
            dma_start_addr=0, dma_length=128, output_size=1)
        e.start_queue_broadcast(u.UE_MODE.MUL_BROADCAST, u.BROADCAST_MODE.LALU_RESULT, src, dest, size)

    def recurrence(self, q, k, v, alpha, beta):
        # Keep the entire update in SRAM. A holds the original state and
        # vectors. B holds the identity, decayed state and predicted value.
        e = self.e
        first, end = self.heads.start // 128, self.heads.stop // 128
        size = 128 * 128
        state = self.recurrent((end - first) * size)
        out = self.buf("recurrence", (end - first) * 128)
        decayed, prediction = u.URAM_B_BASE + 2 * size, u.URAM_B_BASE + 4 * size
        a, b, query, key, value, delta, result = (2 * size + 256 * i for i in range(7))
        e.accelerator_memory_to_sram(self.identity, u.URAM_B_BASE, size)
        e.accelerator_memory_to_sram(alpha, a, 128)
        e.accelerator_memory_to_sram(beta, b, 128)
        for i, h in enumerate(range(first, end)):
            if i == 0 or h % 3 == 0:
                offset = (h // 3 - first // 3) * 256
                e.accelerator_memory_to_sram(k + offset, key, 128)
                e.accelerator_memory_to_sram(q + offset, query, 128)
            sh = state + i * size * 2
            e.accelerator_memory_to_sram(v + i * 256, value, 128)
            e.accelerator_memory_to_sram(sh, 0, size)
            self.scale_lane(a, i, 0, decayed, size)
            e.start_queue_for_bf16_matvec_operation(1, 0, key, decayed, prediction, 128, 128)
            e.eltwise_sub_core(value, prediction, delta, 128)
            self.scale_lane(b, i, delta, delta, 128)
            # outer(delta, key) needs one broadcast per row, without padded
            # transposes or dense 128x128 matrix multiplication.
            for row in range(128):
                self.scale_lane(delta, row, key, row * 256, 128)
            e.eltwise_add_core(0, decayed, decayed, size)
            e.start_queue_for_bf16_matvec_operation(1, 0, query, decayed, result, 128, 128)
            e.sram_to_accelerator_memory(decayed, sh, size)
            e.sram_to_accelerator_memory(result, out + i * 256, 128)
        return out

    def linear_attention(self, path):
        e = self.e
        first, end = self.heads.start // 128, self.heads.stop // 128
        q0, q1 = (first // 3) * 128, ((end + 2) // 3) * 128
        kw, vw = q1 - q0, (end - first) * 128
        width = 2 * kw + vw
        ranges = [slice(q0, q1), slice(2048 + q0, 2048 + q1),
                  slice(4096 + self.heads.start, 4096 + self.heads.stop)]
        current = self.project(path + "in_proj_qkv", self.normed, HIDDEN, 10240, rows=ranges)
        z = self.project(path + "in_proj_z", self.normed, HIDDEN, 6144, rows=[self.heads], silu=True, reuse=True)
        history = self.recurrent(3 * width)
        kernel = self.weight(path + "conv1d.weight", 10240, 4, 1)
        taps = self.parameter(torch.cat([kernel[r] for r in ranges]).squeeze(-1).T)
        conv, term = self.buf("conv", width), self.buf("term", width)
        rows = [history + i * width * 2 for i in range(3)] + [current]
        for i, src in enumerate(rows):
            self.binary(MUL, src, taps + i * width * 2, term if i else conv, width)
            if i:
                self.binary(ADD, conv, term, conv, width)
                e.accelerator_memcpy(src, rows[i - 1], width * 2)
        e.matmat_mul_core(width // 128, 128, 128, conv, self.identity, conv, silu_enable=True)
        q, k, v = conv, conv + kw * 2, conv + kw * 4
        # Convert RMS to L2 normalization and fold the extra 1/sqrt(d) into Q.
        for addr, gamma in ((q, self.q_gamma), (k, self.k_gamma)):
            e.rms_norm_core_dram_epsilon(kw // 128, 128, addr, addr, gamma, epsilon=1e-6 / 128)
        alpha, beta = self.coefficients(path)
        out = self.recurrence(q, k, v, alpha, beta)
        self.norm(out, out, path + "norm", vw // 128, 128)
        self.binary(MUL, out, z, out, vw)
        return self.project(path + "out_proj", out, 6144, HIDDEN, columns=self.heads)

    def combine(self, local):
        """Keep the local result in place and add both shards in rank order."""
        a, b = (local, self.peer) if self.rank == 0 else (self.peer, local)
        self.binary(ADD, a, b, self.peer, HIDDEN)
        self.binary(ADD, self.hidden, self.peer, self.hidden, HIDDEN)

    def compile(self):
        e = self.e
        e.start_capture()
        token, self.pos, self.reset, self.seq, self.tmp, self.batch = [e.alloc_isa_reg() for _ in range(6)]
        # Reserved GPRs survive HALT and the following program launch. Load
        # the four per-token values only at the first entry on each card.
        for reg in (token, self.pos, self.reset, self.seq):
            e.generate_instruction_add_set(reg, 0)
        e.generate_instruction_add_set(self.batch, GROUP)

        def start():
            return PROGRAM + e.capture_count * 32

        def halt():
            e.generate_instruction_halt()
            e.pad_capture_to_64b_boundary()

        if self.rank == 0:
            self.embed_program = PROGRAM
            self.embedding(token)
            halt()

        for index in range(self.layers):
            path = f"model.layers.{index}."
            addr = PROGRAM if index == 0 and self.rank == 1 else start()
            if index == 0:
                self.causal_mask()
            else:
                self.combine(self.segments[-1][1])
            self.norm(self.hidden, self.normed, path + "input_layernorm")
            if index % 4 == 3:
                attn = self.attention(path + "self_attn.")
            else:
                attn = self.linear_attention(path + "linear_attn.")
            halt()
            self.segments.append((addr, attn))

            addr = start()
            self.combine(attn)
            self.norm(self.hidden, self.normed, path + "post_attention_layernorm")
            neurons = partition(17, self.rank, index)
            gate = self.project(path + "mlp.gate_proj", self.normed, HIDDEN, 17408, rows=[neurons], silu=True)
            up = self.project(path + "mlp.up_proj", self.normed, HIDDEN, 17408, rows=[neurons], reuse=True)
            self.binary(MUL, gate, up, gate, neurons.stop - neurons.start)
            down = self.project(path + "mlp.down_proj", gate, 17408, HIDDEN, columns=neurons)
            halt()
            self.segments.append((addr, down))

        if self.rank == 1:
            self.head_program = start()
            self.combine(self.segments[-1][1])
            self.norm(self.hidden, self.normed, "model.norm")
            self.project("lm_head", self.normed, HIDDEN, VOCAB, head=True)
            halt()
        for _ in range(6):
            e.release_isa_reg()
        e.stop_capture()
        self.header = bytearray(b"".join(inst.get_bytes() for inst in e.capture_buffer[:4]))
        if PROGRAM + e.capture_count * 32 > 1 << 32:
            raise MemoryError("Decoder program exceeds the instruction reservation")
        e.write_captured_instructions_to_dram(PROGRAM)
        e.clear_capture_buffer()

    def execute(self, addr):
        # Short interdependent segments make the generic 1 ms polling delay costly.
        e = self.e
        e.write_reg32(u.UE_INT_REG, 1)
        e.start_execute_from_dram(addr)
        deadline = time.monotonic() + 10
        while (e.read_reg32(u.UE_INT_REG) & 3) != 2 or e.is_queue_busy():
            if time.monotonic() > deadline:
                raise TimeoutError(f"FPGA {self.rank} timed out at {addr:#x}")
            time.sleep(0.00005)

    def step(self, position, token, logits, exchange):
        if not 0 <= position < self.context or not 0 <= token < VOCAB:
            raise ValueError("Invalid FPGA cache position or token ID")
        _patch_immediate(self.header, 0, token)
        _patch_immediate(self.header, 32, position)
        _patch_immediate(self.header, 64, int(position == 0))
        _patch_immediate(self.header, 96, (position + 128) // 128 * 128)
        self.write(PROGRAM, self.header)
        launches = 0
        if self.rank == 0:
            self.execute(self.embed_program)
            launches += 1
        exchange.transfer(self.e, self.hidden, self.hidden, embedding=True)
        # No layer consumes the last attention output during prompt ingestion.
        for addr, output in (self.segments if logits else self.segments[:-2]):
            self.execute(addr)
            launches += 1
            exchange.transfer(self.e, output, self.peer)
        if not logits:
            self.execute(self.segments[-2][0])  # update final-layer KV cache
            return None, launches + 1
        if self.rank == 1:
            self.execute(self.head_program)
            token = self.e.read_reg32(u.UE_ARGMAX1_INDEX)
            if not 0 <= token < VOCAB:
                raise RuntimeError(f"Invalid hardware argmax {token}")
            return token, launches + 1
        return None, launches
