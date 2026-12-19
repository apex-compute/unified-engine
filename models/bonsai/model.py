"""Qwen3 decoder compiled to 128-lane Andromeda instructions.

Prompt ingestion uses the same causal single-token graph as generation. All
projections, norms, RoPE, attention, and MLP operations execute on the engine.
Embedding lookup stays on device; the resident decoder returns argmax or logits.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
import torch

try:
    from .backend import core, validate_memory_window
    from .reference import build_rope_tables
    from .weights import load_manifest
except ImportError:
    from backend import core, validate_memory_window
    from reference import build_rope_tables
    from weights import load_manifest


LANES = 128
ROW_BYTES = LANES * 2
DRAM_BYTES = 2 * 1024**3
PROGRAM_BYTES = 16 * 1024**2
CONSTANT_BYTES = 1024**2
# --engines N > 1: each worker engine runs its own resident program, kept in a
# private region directly below the primary's instruction reservation.
WORKER_PROGRAM_BYTES = 8 * 1024**2
# Per-engine register block stride; matches MultiEngineScheduler's default.
ENGINE_BASE_STRIDE = 0x00010000
ENGINE_LAYOUT = 'decode-columns-128/shared-weights/worker-programs-v1'


def align(value, boundary=ROW_BYTES):
    return (value + boundary - 1) // boundary * boundary


def column_split(N, num_engines, block=LANES):
    """[(first column, columns)] per engine: whole 128-column blocks, in engine order.

    An INT2 weight is row-major [N padded to 128, K] with one bf16 scale per
    128 lanes of each row, so a 128-column block is a contiguous row block of
    both the packed weight and its scale blob. Only the last block may be
    partial (the argmax head's unpadded vocabulary).
    """
    blocks = (N + block - 1) // block
    split = []
    for engine in range(num_engines):
        first, last = engine * blocks // num_engines, (engine + 1) * blocks // num_engines
        start = first * block
        split.append((start, max(0, min(last * block, N) - start)))
    return split


def memory_plan(manifest, context_length=512, dram_base=0x80000000, dram_bytes=DRAM_BYTES,
                num_engines=1):
    """Plan every live allocation before writing device memory."""
    if type(num_engines) is not int or num_engines < 1:
        raise ValueError(f'num_engines must be a positive integer, got {num_engines!r}')
    validate_memory_window(dram_base, dram_bytes)
    if dram_bytes <= PROGRAM_BYTES:
        raise MemoryError('DRAM window cannot hold the reserved instruction region')
    if core.UE_VECTOR_SIZE != LANES or manifest.get('vector_size') != LANES:
        raise ValueError("Bonsai requires ANDROMEDA_VECTOR_SIZE=128 and group-128 weights")
    c = manifest['config']
    h, f, d = (int(c[k]) for k in ('hidden_size', 'intermediate_size', 'head_dim'))
    q, kv, layers = (int(c[k]) for k in ('num_attention_heads', 'num_key_value_heads', 'num_hidden_layers'))
    if min(h, f, q, kv, layers) <= 0 or d != LANES or h % LANES or f % LANES or q % kv:
        raise ValueError("unsupported Qwen3 dimensions: require head_dim=128 and aligned projections")
    maximum = int(c.get('max_position_embeddings', 32768))
    if not 1 <= context_length <= maximum:
        raise ValueError(f"context_length must be 1..{maximum}")
    capacity = align(context_length, LANES)
    cursor = dram_base
    regions = {}

    def reserve(name, size):
        nonlocal cursor
        if size < 0:
            raise ValueError("negative allocation")
        cursor = align(cursor)
        regions[name] = {'address': cursor, 'bytes': align(size)}
        cursor += align(size)

    reserve('weights', int(manifest['weights_bytes']))
    reserve('constants', CONSTANT_BYTES)
    reserve('rope', context_length * d * 4)
    reserve('identity', LANES * LANES * 2)
    reserve('key_cache', layers * kv * capacity * d * 2)
    reserve('value_cache', layers * kv * capacity * d * 2)
    for name, elements in (
        ('hidden', h), ('normalized', h), ('query', q*d), ('query_norm', q*d),
        ('query_rope', q*d), ('key', kv*d), ('key_norm', kv*d), ('value', kv*d),
        ('attention', q*d), ('attention_output', h), ('gate', f), ('up', f),
        ('down', h), ('logits', align(int(c['vocab_size']), LANES)),
        ('attention_scratch', d*capacity + capacity*capacity + (q // kv)*d),
    ):
        reserve(name, elements * 2)
    program_base = dram_base + dram_bytes - PROGRAM_BYTES
    # Worker programs and their flag-clear slots sit directly below the primary
    # program. Weights, KV and activations are shared, so N engines cost only this.
    instructions = PROGRAM_BYTES
    if num_engines > 1:
        instructions += (num_engines - 1) * WORKER_PROGRAM_BYTES + ROW_BYTES * num_engines
    if cursor > dram_base + dram_bytes - instructions:
        raise MemoryError(f"model, KV, and scratch need {cursor-dram_base:,} bytes; "
                          f"only {dram_bytes-instructions:,} available before instructions"
                          + (f" for {num_engines} engines" if num_engines > 1 else ""))
    regions['program'] = {'address': program_base, 'bytes': PROGRAM_BYTES}
    plan = {'dram_base': dram_base, 'dram_bytes': dram_bytes,
            'context_length': context_length, 'cache_capacity': capacity,
            'data_bytes': cursor-dram_base, 'reserved_bytes': cursor-dram_base+PROGRAM_BYTES,
            'regions': regions}
    if num_engines > 1:
        top = program_base
        for engine in range(1, num_engines):
            top -= WORKER_PROGRAM_BYTES
            regions[f'worker_program_{engine}'] = {'address': top, 'bytes': WORKER_PROGRAM_BYTES}
        # One 256-byte FLAG_CLEAR+HALT slot per engine, written by the runtime.
        top -= ROW_BYTES * num_engines
        regions['flag_clear'] = {'address': top, 'bytes': ROW_BYTES * num_engines}
        plan['reserved_bytes'] = cursor - dram_base + instructions
        plan['instruction_base'] = top
    return plan


def row_address(e, dest, index, base, stride):
    if stride % 8 or stride // 8 > 65535:
        raise ValueError('device table stride must fit the word-address multiplier')
    e.generate_instruction_reg_mul_imm(dest, index, stride // 8)
    e.generate_instruction_add_imm(dest, base >> 3)


def device_embedding(e, token_reg, tmp_reg, width, data, scales, data_stride, scale_stride, output):
    """Dequantize just one row on the device; no host weight expansion."""
    pointer = e.alloc_inst_ptr()
    try:
        row_address(e, tmp_reg, token_reg, scales, scale_stride)
        e.generate_instruction_pbi_init(dma_length=width // LANES * 2, inst_pointer_idx=pointer)
        e.generate_instruction_pbi_inc(inst_pointer_idx=pointer,
                                       pbi_field_select=core.PBI_FIELD.DRAM_ADDR,
                                       general_reg_src=tmp_reg)
        e.ue_memcpy_from_dram(0, 0, core.MEMCPY_TYPE.BRAM.value, 0, 0, inst_pointer_idx=pointer)
        row_address(e, tmp_reg, token_reg, data, data_stride)
        # PBI operations consume the pointer row, then apply descriptor
        # deltas. Prime geometry here; the arithmetic descriptor is zero.
        e.generate_instruction_pbi_init(inst_pointer_idx=pointer, uram_row_stride_z=1,
                                       dma_length=width // 4, output_size=width // LANES,
                                       uram_length=width // LANES)
        e.generate_instruction_pbi_inc(inst_pointer_idx=pointer,
                                       pbi_field_select=core.PBI_FIELD.DRAM_ADDR,
                                       general_reg_src=tmp_reg)
        e.ue_arithmetic_op(
            broadcast_mode=0, max_clear_en=0, stride_z=0, lalu_a=0, lalu_b=0,
            lalu_mode=core.LALU_MODE.BYPASS.value, scalar=0,
            uram_section=core.URAM_SECTION.URAM_A.value, uram_dst_addr=0,
            uram_wb_addr=0, uram_write_src=core.URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            mode=core.UE_MODE.DEQUANTIZE, data_type=core.TYPE.INT2.value,
            uram_a_start_addr=0, uram_b_start_addr=0, uram_length=0,
            dma_start_addr=0, dma_length=0, output_size=0,
            inst_pointer_idx=pointer)
        e.sram_to_accelerator_memory(0, output, width)
    finally:
        e.release_inst_ptr(pointer)


class BonsaiModel:
    """Offline compiler for the single resident decoder used by both model sizes."""

    def __init__(self, model_dir, engine, *, context_length=512, verbose=False, workers=()):
        self.model_dir = Path(model_dir)
        self.manifest = load_manifest(self.model_dir)
        self.config = self.manifest['config']
        self.engine = engine
        # --engines N > 1: capture engines for engines 1..N-1. Empty = the
        # original single-engine compiler, instruction for instruction.
        self.workers = list(workers)
        self.num_engines = 1 + len(self.workers)
        self.sched = None
        self.plan = memory_plan(self.manifest, context_length, engine.dram_base, engine.dram_bytes,
                                num_engines=self.num_engines)
        self.verbose = verbose
        self.context_length = context_length
        self.capacity = self.plan['cache_capacity']
        self.raw = np.memmap(self.model_dir / 'params.bin', dtype=np.uint8, mode='r')
        if self.raw.size != int(self.manifest['weights_bytes']):
            raise ValueError("params.bin length does not match manifest")
        self.h = int(self.config['hidden_size'])
        self.d = int(self.config['head_dim'])
        self.q = int(self.config['num_attention_heads'])
        self.kv = int(self.config['num_key_value_heads'])
        self.layers = int(self.config['num_hidden_layers'])
        self.f = int(self.config['intermediate_size'])
        self.vocab = int(self.config['vocab_size'])
        try:
            self._validate_tensors()
        except Exception:
            self.close()
            raise
        constants = self.plan['regions']['constants']
        engine._params_dram_base = constants['address']
        engine.reset_params_dram_addr()
        engine._tensor_dram_base = self.address('hidden')
        engine._tensor_dram_addr = self.address('hidden')
        engine._program_dram_base = self.address('program')
        engine._next_program_dram_addr = self.address('program')
        for index, worker in enumerate(self.workers, start=1):
            # Worker programs are written at their region. Matmul shards need no
            # constants or scratch; params/tensor cursors start at the region's
            # end and compile_decoder refuses a worker that allocated anything.
            region = self.plan['regions'][f'worker_program_{index}']
            end = region['address'] + region['bytes']
            worker._program_dram_base = worker._next_program_dram_addr = region['address']
            worker._params_dram_base = worker._next_params_dram_addr = end
            worker._tensor_dram_base = worker._tensor_dram_addr = worker._tensor_dram_peak = end

        self.axi_width = core.UE_AXI_DATA_WIDTH_BITS
        beat = self.axi_width // 8
        self.embedding_data_stride = align(self.h // 4, beat)
        self.embedding_scale_stride = align(self.h // LANES * 2, beat)
        self.mask_stride = (self.q // self.kv) * self.capacity * 2
        self._reserve('causal_masks', self.context_length * self.mask_stride)
        if self.embedding_data_stride != self.h // 4:
            self._reserve('embedding_data', self.vocab * self.embedding_data_stride)
        if self.embedding_scale_stride != self.h // LANES * 2:
            self._reserve('embedding_scales', self.vocab * self.embedding_scale_stride)

    def address(self, name):
        return self.plan['regions'][name]['address']

    def _quiet(self):
        return contextlib.nullcontext() if self.verbose else contextlib.redirect_stdout(io.StringIO())

    def _validate_tensors(self):
        expected = {'token_embd.weight': (self.vocab, self.h),
                    'output.weight': (self.vocab, self.h), 'output_norm.weight': (self.h,)}
        for i in range(self.layers):
            shapes = {'attn_norm': (self.h,), 'ffn_norm': (self.h,),
                      'attn_q_norm': (self.d,), 'attn_k_norm': (self.d,),
                      'attn_q': (self.q*self.d, self.h), 'attn_k': (self.kv*self.d, self.h),
                      'attn_v': (self.kv*self.d, self.h), 'attn_output': (self.h, self.q*self.d),
                      'ffn_gate': (self.f, self.h), 'ffn_up': (self.f, self.h),
                      'ffn_down': (self.h, self.f)}
            expected.update({f'blk.{i}.{name}.weight': shape for name, shape in shapes.items()})
        for name, shape in expected.items():
            t = self.manifest['tensors'].get(name)
            if t is None or tuple(t['shape']) != shape:
                raise ValueError(f"missing or incorrect tensor {name}: expected {shape}")
            if t['dtype'] != ('int2' if len(shape) == 2 else 'bf16'):
                raise ValueError(f"unexpected dtype for {name}")
            rows = align(shape[0], LANES) if len(shape) == 2 else shape[0]
            count = rows * shape[1] if len(shape) == 2 else rows
            if t['data_bytes'] != (count // 4 if len(shape) == 2 else count * 2):
                raise ValueError(f"incorrect data length for {name}")
            fields = [('data_offset', 'data_bytes')]
            if len(shape) == 2:
                if t['scale_bytes'] != count // LANES * 2:
                    raise ValueError(f"incorrect scale length for {name}")
                fields.append(('scale_offset', 'scale_bytes'))
            for offset_key, size_key in fields:
                off, size = int(t[offset_key]), int(t[size_key])
                if off < 0 or off % ROW_BYTES or off+size > self.raw.size:
                    raise ValueError(f"unaligned or out-of-bounds tensor {name}")

    def tensor_address(self, name, scales=False):
        t = self.manifest['tensors'][name]
        return self.address('weights') + t['scale_offset' if scales else 'data_offset']

    def _write(self, address, value):
        size = value.numel()*value.element_size() if isinstance(value, torch.Tensor) else len(value)
        self.engine.dma_write(self.engine.h2c_device, address, value, size)

    def load(self):
        """Stage constants and lookup tables for the compiled bundle."""
        cos, sin = build_rope_tables(self.config, self.context_length)
        self._write(self.address('rope'), torch.cat((cos, sin), dim=-1).contiguous())
        self._write(self.address('identity'), torch.eye(LANES, dtype=torch.bfloat16))
        # Each entry starts with tightly packed [Q/KV, runtime-aligned length]
        # bias rows. Using capacity as the inner stride would mis-mask row two.
        masks = bytearray(self.context_length * self.mask_stride)
        for position in range(self.context_length):
            mask = torch.full((self.q // self.kv, align(position + 1, LANES)),
                              float('-inf'), dtype=torch.bfloat16)
            mask[:, :position + 1] = 0
            raw = core.tensor_le_bytes(mask)
            offset = position * self.mask_stride
            masks[offset:offset + len(raw)] = raw
        self._write(self.address('causal_masks'), masks)
        tensor = self.manifest['tensors']['token_embd.weight']
        for name, field, row_bytes, stride in (
            ('embedding_data', 'data_offset', self.h // 4, self.embedding_data_stride),
            ('embedding_scales', 'scale_offset', self.h // LANES * 2, self.embedding_scale_stride),
        ):
            if name in self.plan['regions']:
                table = np.zeros((self.vocab, stride), dtype=np.uint8)
                start = tensor[field]
                table[:, :row_bytes] = self.raw[start:start + self.vocab * row_bytes].reshape(self.vocab, row_bytes)
                self._write(self.address(name), table.tobytes())

    def close(self):
        if getattr(self, 'raw', None) is not None:
            self.raw._mmap.close()
            self.raw = None

    def _cache_address(self, name, layer, head):
        return self.address(name) + ((layer*self.kv+head)*self.capacity)*self.d*2

    def _linear(self, name, source, destination, *, silu=False):
        t = self.manifest['tensors'][name]
        self.engine.quantized_matmat_core(
            M=1, K=t['shape'][1], N=align(t['shape'][0], LANES),
            A_DRAM_ADDR=source, B_DRAM_ADDR=self.tensor_address(name),
            OUTPUT_DRAM_ADDR=destination, SCALE_DRAM_ADDR=self.tensor_address(name, True),
            data_type=core.TYPE.INT2, silu_enable=silu)

    def _linear_shard(self, engine, name, source, destination, first, columns, *,
                      silu=False, write_back_disable=False):
        """Output columns [first, first+columns) of one INT2 projection on ``engine``.

        Zero-copy: B, its scales and the output are the shared tensors shifted by
        the column offset (first is a multiple of 128, so every address stays
        256-byte aligned). The static kernel addresses its own strips the same way.
        """
        K = self.manifest['tensors'][name]['shape'][1]
        engine.quantized_matmat_core(
            M=1, K=K, N=columns, A_DRAM_ADDR=source,
            B_DRAM_ADDR=self.tensor_address(name) + core.ue_weight_bytes(first * K, core.TYPE.INT2),
            OUTPUT_DRAM_ADDR=destination + first * 2,
            SCALE_DRAM_ADDR=self.tensor_address(name, True) + first * K // LANES * 2,
            data_type=core.TYPE.INT2, silu_enable=silu, write_back_disable=write_back_disable)

    def _project(self, ops):
        """Independent projections that read one input. One engine: the original
        back-to-back calls. N engines: one rendezvous round, each engine taking
        its 128-column block of every projection."""
        if self.sched is None:
            for name, source, destination, silu in ops:
                self._linear(name, source, destination, silu=silu)
            return
        self._round([(name, source, destination, silu,
                      column_split(align(self.manifest['tensors'][name]['shape'][0], LANES),
                                   self.num_engines))
                     for name, source, destination, silu in ops])

    def _round(self, ops, *, worker_skip_reg=None):
        """One master/worker round. Every engine runs every round, with or
        without columns in it; workers skip the head round on the same header
        bit as the primary, never on their own."""
        sched = self.sched
        sched.release()
        for index, engine in enumerate(sched.engines):
            patch = None
            if index:
                if worker_skip_reg is not None:
                    patch = engine._emit_forward_skip_jz(
                        worker_skip_reg, self.address(f'worker_program_{index}'))
                sched.begin_worker_round(index)
            for name, source, destination, silu, split in ops:
                first, columns = split[index]
                if columns:
                    self._linear_shard(engine, name, source, destination, first, columns, silu=silu)
            if index:
                sched.end_worker_round(index)
                if patch is not None:
                    patch()
        sched.join()

    def _norm(self, source, dest, gamma, *, rows=1, width=None):
        self.engine.rms_norm_core_dram_epsilon(
            M=rows, N=width or self.h, A_DRAM_ADDR=source,
            OUTPUT_DRAM_ADDR=dest, GAMMA_DRAM_ADDR=self.tensor_address(gamma),
            epsilon=float(self.config['rms_norm_eps']))

    def _elementwise(self, a, b, out, size, mode):
        self.engine.eltwise_core_dram(M=1, N=size, dram_a=a, dram_b=b,
                                     dram_out=out, mode=mode)

    def _reserve(self, name, size):
        start = align(self.plan['dram_base'] + self.plan['data_bytes'])
        size = align(size)
        limit = self.plan.get('instruction_base', self.address('program'))
        if start + size > limit:
            raise MemoryError('decoder tables exceed available model memory'
                              + (f' for {self.num_engines} engines' if self.num_engines > 1 else ''))
        self.plan['regions'][name] = {'address': start, 'bytes': size}
        self.plan['data_bytes'] = start + size - self.plan['dram_base']
        self.plan['reserved_bytes'] = (self.plan['data_bytes']
                                       + self.plan['dram_base'] + self.plan['dram_bytes'] - limit)

    def _embedding_address(self, scales=False):
        name = 'embedding_scales' if scales else 'embedding_data'
        return (self.address(name) if name in self.plan['regions'] else
                self.tensor_address('token_embd.weight', scales))

    def device_embedding(self, token_reg, tmp_reg):
        device_embedding(self.engine, token_reg, tmp_reg, self.h,
                         self._embedding_address(), self._embedding_address(True),
                         self.embedding_data_stride, self.embedding_scale_stride, self.address('hidden'))

    def _dynamic_layer(self, layer, pos, tmp, batch, sequence, bias):
        e, addr, prefix = self.engine, self.address, f'blk.{layer}.'
        self._norm(addr('hidden'), addr('normalized'), prefix+'attn_norm.weight')
        self._project([(prefix+name+'.weight', addr('normalized'), addr(dest), False)
                       for name, dest in (('attn_q', 'query'), ('attn_k', 'key'), ('attn_v', 'value'))])
        self._norm(addr('query'), addr('query_norm'), prefix+'attn_q_norm.weight', rows=self.q, width=self.d)
        self._norm(addr('key'), addr('key_norm'), prefix+'attn_k_norm.weight', rows=self.kv, width=self.d)
        for head in range(self.q):
            e.rope_hf_core_decode_d64(self.d, addr('query_norm')+head*self.d*2,
                                      addr('query_rope')+head*self.d*2, addr('rope'), pos, tmp)
        for head in range(self.kv):
            e.rope_hf_core_decode_d64(self.d, addr('key_norm')+head*self.d*2,
                                      self._cache_address('key_cache', layer, head),
                                      addr('rope'), pos, tmp, output_pos_strided=True)
            row_address(e, tmp, pos, self._cache_address('value_cache', layer, head), self.d*2)
            e.accelerator_memcpy(addr('value')+head*self.d*2, 0, self.d*2, gr_dst_addr=tmp)
        ratio = self.q // self.kv
        for head in range(self.kv):
            e.unified_attention_core(
                batch=ratio, aligned_seq_len=self.capacity, head_dim=self.d,
                Q_DRAM_ADDR=addr('query_rope')+head*ratio*self.d*2,
                K_DRAM_ADDR=self._cache_address('key_cache', layer, head),
                V_DRAM_ADDR=self._cache_address('value_cache', layer, head),
                BIAS_DRAM_ADDR=addr('causal_masks'),
                OUTPUT_DRAM_ADDR=addr('attention')+head*ratio*self.d*2,
                SCRATCH_DRAM_ADDR=addr('attention_scratch'), IDENTITY_DRAM_ADDR=addr('identity'),
                gpr_batch_reg=batch, gpr_aligned_seq_len_reg=sequence, gpr_bias_addr=bias,
                softmax_epsilon=1e-6)  # guard: a fully masked row gives 0, not NaN
        self._project([(prefix+'attn_output.weight', addr('attention'), addr('attention_output'), False)])
        self._elementwise(addr('hidden'), addr('attention_output'), addr('hidden'), self.h, core.UE_MODE.ELTWISE_ADD)
        self._norm(addr('hidden'), addr('normalized'), prefix+'ffn_norm.weight')
        self._project([(prefix+'ffn_gate.weight', addr('normalized'), addr('gate'), True),
                       (prefix+'ffn_up.weight', addr('normalized'), addr('up'), False)])
        self._elementwise(addr('gate'), addr('up'), addr('gate'), self.f, core.UE_MODE.ELTWISE_MUL)
        self._project([(prefix+'ffn_down.weight', addr('gate'), addr('down'), False)])
        self._elementwise(addr('hidden'), addr('down'), addr('hidden'), self.h, core.UE_MODE.ELTWISE_ADD)

    def head_split(self, output_mode):
        """Per-engine output-head columns. Argmax excludes padded vocabulary rows."""
        width = self.vocab if output_mode == 'argmax' else align(self.vocab, LANES)
        return column_split(width, self.num_engines)

    def output_head(self, output_mode, worker_skip_reg=None):
        """Leave the final token in ARGMAX1, or write BF16 logits for sampling.

        N engines: each engine reduces its own vocabulary block into its own
        ARGMAX1 with writeback ON, so the host can compare the N candidates'
        logits (there is no max-value register).
        """
        if self.sched is not None:
            if output_mode not in ('argmax', 'logits'):
                raise ValueError('output_mode must be argmax or logits')
            self._round([('output.weight', self.address('normalized'), self.address('logits'),
                          False, self.head_split(output_mode))], worker_skip_reg=worker_skip_reg)
            return
        if output_mode == 'argmax':
            # The kernel clears the reduction once, then retains its context and
            # index across output strips. N excludes synthetic vocabulary rows.
            # No later arithmetic may overwrite this result before HALT.
            self.engine.quantized_matmat_core(
                M=1, K=self.h, N=self.vocab,
                A_DRAM_ADDR=self.address('normalized'),
                B_DRAM_ADDR=self.tensor_address('output.weight'),
                SCALE_DRAM_ADDR=self.tensor_address('output.weight', True),
                OUTPUT_DRAM_ADDR=self.address('logits'),
                data_type=core.TYPE.INT2, write_back_disable=True)
        elif output_mode == 'logits':
            self._linear('output.weight', self.address('normalized'), self.address('logits'))
        else:
            raise ValueError('output_mode must be argmax or logits')

    def compile_decoder(self, *, output_mode='argmax'):
        """Compile a single graph with a small patchable per-token header."""
        if output_mode not in ('argmax', 'logits'):
            raise ValueError('output_mode must be argmax or logits')
        e, patches = self.engine, {}
        base = self.address('program')
        worker_patches, worker_skip = [], None
        with self._quiet():
            e.start_capture()
            allocated = []
            try:
                batch, sequence, pos, token, include_logits, tmp, bias = [e.alloc_isa_reg() for _ in range(7)]
                allocated = list(range(7))
                for name, register, value in (('token_id', token, 0), ('position', pos, 0),
                                               ('include_logits', include_logits, 1)):
                    patches[name] = e.capture_count * 32
                    e.generate_instruction_add_set(register, value)
                if self.workers:
                    from multi_engine_shard import MultiEngineScheduler
                    # Caller-owned capture workers: the scheduler builds no engine
                    # and touches no device; it only emits the rendezvous rounds.
                    self.sched = MultiEngineScheduler(
                        e, num_engines=self.num_engines, workers=self.workers,
                        engine_base_stride=ENGINE_BASE_STRIDE, handshake='four_phase',
                        region_rendezvous='master_worker', allow_unaligned_rows=True,
                        allow_more_than_two_engines=True)
                    self.sched.begin_program()
                    # Each worker's own 128-byte header carries the same
                    # include_logits bit, so it skips the head round exactly
                    # when the primary does; a one-sided skip would hang.
                    skip_registers = set()
                    for worker in self.workers:
                        worker_patches.append({'include_logits': worker.capture_count * 32})
                        worker_skip = worker.alloc_isa_reg()
                        skip_registers.add(worker_skip)
                        worker.generate_instruction_add_set(worker_skip, 1)
                    if len(skip_registers) != 1:
                        raise AssertionError('worker header registers diverged')
                e.generate_instruction_add_set(batch, self.q // self.kv)
                self.device_embedding(token, tmp)
                e.generate_instruction_add_imm(pos, LANES, sequence)
                e.generate_instruction_shr(sequence, sequence, 7)
                e.generate_instruction_shl(sequence, sequence, 7)
                row_address(e, bias, pos, self.address('causal_masks'), self.mask_stride)
                for layer in range(self.layers):
                    self._dynamic_layer(layer, pos, tmp, batch, sequence, bias)
                skip_logits = e._emit_forward_skip_jz(include_logits, base)
                self._norm(self.address('hidden'), self.address('normalized'), 'output_norm.weight')
                self.output_head(output_mode, worker_skip_reg=worker_skip)
                skip_logits()
                e.generate_instruction_halt()
                worker_addresses = self.sched.finalize() if self.sched is not None else []
            except BaseException:
                if self.sched is not None:
                    self.sched.abort_program()
                raise
            finally:
                for _ in allocated:
                    e.release_isa_reg()
                e.stop_capture()
        raw = b''.join(instruction.get_bytes() for instruction in e.capture_buffer)
        if len(raw) > PROGRAM_BYTES:
            raise MemoryError('decoder program exceeds the instruction reservation')
        constants = self.plan['regions']['constants']
        if e.get_params_dram_addr() > constants['address'] + constants['bytes']:
            raise MemoryError('decoder kernel constants exceed reserved memory')
        compiled = {'program': raw, 'program_address': base, 'patches': patches, 'output_mode': output_mode,
                    'memory': self.plan, 'hardware': {'axi_width': self.axi_width, 'vector_size': LANES}}
        size_code = core.engine_config.active_sram_size_code()
        if size_code:
            compiled['hardware']['sram_size_code'] = size_code
        if self.workers:
            compiled['engines'] = self._worker_manifest(worker_addresses, worker_patches, output_mode)
        return compiled

    def _worker_manifest(self, addresses, patches, output_mode):
        """Check each finalized worker program and describe the N-engine layout."""
        workers = []
        for index, (worker, address, patch) in enumerate(zip(self.workers, addresses, patches), start=1):
            region = self.plan['regions'][f'worker_program_{index}']
            end = region['address'] + region['bytes']
            size = worker.get_program_dram_addr() - address
            if address != region['address'] or not 128 <= size <= region['bytes']:
                raise MemoryError(f'worker {index} program ({size:,} bytes) does not fit its '
                                  f'{region["bytes"]:,}-byte region')
            if worker.get_params_dram_addr() != end or worker._tensor_dram_addr != end:
                raise MemoryError(f'worker {index} allocated device memory; only matmul '
                                  'shards may run on a worker')
            if set(worker.setup_writes) != {address} or len(worker.setup_writes[address]) != size:
                raise ValueError(f'worker {index} wrote device memory other than its program')
            workers.append({'engine': index, 'program_address': address, 'bytes': size,
                            'patches': patch})
        return {'count': self.num_engines, 'layout': ENGINE_LAYOUT,
                'register_stride': ENGINE_BASE_STRIDE,
                'flag_clear_address': self.address('flag_clear'),
                'head_columns': [list(item) for item in self.head_split(output_mode)],
                'workers': workers}
