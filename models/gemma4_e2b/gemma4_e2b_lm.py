#!/usr/bin/env python3
"""Gemma4 E2B LM method group (prefill + decode: compile + run, plus LM setup).

Split out of gemma4_e2b_test.py. ``Gemma4LMMixin`` carries the LM prefill/
decode kernels and is mixed into ``Gemma4_UnifiedEngine`` there; it is never
instantiated on its own. The top-level orchestration (compile_gemma4/run_gemma4)
lives in gemma4_e2b_test.py and calls these through self. Shared plumbing
resolves through the concrete class, so this module imports nothing from
gemma4_e2b_test (keeps the 3-file split import-cycle free).
"""
import json
import os
import sys
import time

_SD = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(_SD)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(_SD)))

import torch
import multi_engine_shard as mes
import user_dma_core
from models.program_heartbeat import program_heartbeat
import nn_lib
from ue_sram import bank_bytes, bank_elements
from user_dma_core import (
    DMA_DEVICE_H2C, TYPE, UE_VECTOR_SIZE, ue_35bit_addr_shifter, INSTRUCTION_SIZE_BYTES, UE_MODE)
from nn_lib import (strassen_if4_slab_cells, strassen_levels, strassen_matmul_core_dram,
                    strassen_online_items, strassen_online_sum_count, strassen_online_sums_core,
                    strassen_online_tree, strassen_scratch_elements)
from transformers import AutoTokenizer

# PREFILL MLP ON STRASSEN (nn_lib section 10, online leaves; --no-strassen turns it off).
# At ST_MIN_ENGINES+ engines the prefill MLP runs as lanes with EVERY row on every engine:
# gate/up hidden -> mlp/ne and down mlp/ne -> hidden. A lane whose two widths are both at
# least ST_MIN_WIDTH (E4B 2560 x 1280, E2B's wide layers 1536 x 1536; E2B's narrow 768-wide
# lanes stay as they are) is stored ONCE as ST_LEVEL input-column slabs. A prefill program
# of ST_MIN_ROWS+ rows runs it on Strassen over the slabs' cells; decode and shorter
# programs run one matmul per slab, chained through the full-matrix bias. Level 1: the
# nearest measured shapes gain the same at level 2, which costs 4 slabs on the plain path
# and 2.2x the sum-buffer bytes. Every engine owns a different lane, so the weight sums
# cannot be shared, and no other split of the MLP shrinks them: any even deal leaves each
# engine 1/ne of all the sums. They are taken off the critical path instead: the workers
# make the next layer's sums of EVERY lane (engine 0's too), dealt over them, outside any
# round while engine 0 alone runs the per-layer injection (layer 0's during the per-layer
# input preparation). So each engine keeps one fp16 sum set per ST_SUM_TAGS entry,
# written by the workers; the scratch stays private per engine.
ST_LEVEL = 1
ST_SUM_TAGS = ("gate", "up", "down")
ST_MIN_ENGINES = 8
ST_MIN_ROWS = 128
ST_MIN_WIDTH = 1024
# Program space one Strassen call adds per engine (planning figure, from Alpamayo's ~0.23 MB).
ST_ISA_BYTES_PER_CALL = 256 * 2**10


def strassen_lane_level(hidden: int, mlp: int, ne: int) -> int:
    """Strassen level of one layer's MLP lanes at ne engines; 0 = today's plain layout."""
    if ne < ST_MIN_ENGINES or mlp % ne or min(hidden, mlp // ne) < ST_MIN_WIDTH:
        return 0
    return ST_LEVEL if strassen_levels(hidden, mlp // ne, ST_LEVEL) == ST_LEVEL else 0


def strassen_lane_shapes(hidden: int, mlps, ne: int) -> list[tuple[int, int]]:
    """(K, N) of every Strassen lane matmul: gate/up and down of each lane width in use."""
    return sorted({(K, N) for mlp in set(mlps) if strassen_lane_level(hidden, mlp, ne)
                   for K, N in ((hidden, mlp // ne), (mlp // ne, hidden))})


def strassen_lane_sizes(rows: int, hidden: int, mlps, ne: int) -> tuple[int, list[int]]:
    """Per engine, in 16-bit elements: (the sum buffers, [x0, p0, x1, p1, ...] scratch for
    `rows` rows). One sum set per ST_SUM_TAGS entry serves that matmul of every layer: the
    workers fill all three for a layer before the layer starts (_st_emit_sums)."""
    shapes = strassen_lane_shapes(hidden, mlps, ne)
    if not shapes:
        return 0, []
    L = ST_LEVEL
    sums = len(ST_SUM_TAGS) * strassen_online_sum_count(L) * max((N >> L) * (K >> L) for K, N in shapes)
    scratch = [max(strassen_scratch_elements(rows, K, N, L)[d][i] for K, N in shapes)
               for d in range(L) for i in (0, 1)]
    return sums, scratch


def strassen_lane_bytes(rows: int, hidden: int, mlps, ne: int) -> int:
    """Private bytes per engine of the sum buffers + scratch (+128 B alignment slack each)."""
    sums, scratch = strassen_lane_sizes(rows, hidden, mlps, ne)
    return 2 * (sums + sum(scratch)) + 128 * (1 + len(scratch)) if sums else 0


class Gemma4LMMixin:
    """LM prefill/decode methods for Gemma4_UnifiedEngine (see module docstring)."""

    def _ensure_lm_scheduler(self):
        """The ONE scheduler shared by LM prefill and LM decode.

        Deliberately not one per stage: a second scheduler builds fresh worker
        ``UnifiedEngine`` objects whose program allocators restart at the engine's
        ISA base, so decode's worker images would be written on top of prefill's,
        byte for byte. Sharing the object keeps a single program cursor per
        engine, so decode's images land AFTER prefill's and both stay resident --
        prefill runs once, decode then runs per token, with no reload between.
        """
        return self._ensure_stage_scheduler("lm")

    # Back-compat alias: prefill used to own the scheduler outright.
    _ensure_prefill_scheduler = _ensure_lm_scheduler

    def _layer_dram_off(self, layer_idx: int) -> int:
        """DRAM delta from layer 0's weight block to ``layer_idx``'s.

        Every weight address in this model is ``DRAM_ADDR_LAYER0_<region>`` plus
        this delta, so it is the ONE place that decides whether the 35 layer
        blocks have to be contiguous. While they are allocated as a single run
        this returns exactly ``layer_idx * LAYER_WEIGHT_SIZE``; once they are
        placed individually across window tails it returns whatever the table
        says, and no caller changes.

        The table is built by the weight loader, so every compile path must run
        after it -- they all read DRAM_ADDR_LAYER0_* anyway, which the same
        loader sets.
        """
        table = getattr(self, "_layer_dram_base", None)
        if table is None:
            raise RuntimeError(
                "layer weight addresses requested before the weights were "
                "loaded; _layer_dram_base is built in load_weights()")
        if not 0 <= layer_idx < len(table):
            raise IndexError(
                f"layer {layer_idx} outside the {len(table)}-layer weight table")
        return table[layer_idx] - table[0]

    # The MLP weights are sliced from params.bin straight into the private
    # windows, so they never enter the shared pool at all. tag -> (scale, data)
    # region keys; N is the row axis of the stored [N, K] image.
    # Every IF4 projection decode slices per engine. Under the tiled map they
    # are staged host-side from params.bin straight into the private windows
    # (_stage_private_n_shard), BOTH phases read those slices, and the shared
    # copies are never loaded.
    PROJ_REGION_KEYS = {
        "q": ("BLK0_ATTN_Q_WEIGHT_SCALE", "BLK0_ATTN_Q_WEIGHT_DATA"),
        "k": ("BLK0_ATTN_K_WEIGHT_SCALE", "BLK0_ATTN_K_WEIGHT_DATA"),
        "v": ("BLK0_ATTN_V_WEIGHT_SCALE", "BLK0_ATTN_V_WEIGHT_DATA"),
        "o": ("BLK0_ATTN_OUTPUT_WEIGHT_SCALE", "BLK0_ATTN_OUTPUT_WEIGHT_DATA"),
        "gate": ("BLK0_FFN_GATE_WEIGHT_SCALE", "BLK0_FFN_GATE_WEIGHT_DATA"),
        "up": ("BLK0_FFN_UP_WEIGHT_SCALE", "BLK0_FFN_UP_WEIGHT_DATA"),
        "down": ("BLK0_FFN_DOWN_WEIGHT_SCALE", "BLK0_FFN_DOWN_WEIGHT_DATA"),
    }
    PROJ_SHARED_REGION_KEYS = tuple(k for pair in PROJ_REGION_KEYS.values() for k in pair)
    LM_HEAD_REGION_KEYS = ("LM_HEAD_WEIGHT_SCALE", "LM_HEAD_WEIGHT_DATA")

    def _stage_private_n_shard(self, tag: str, layer_idx: int, N: int, K: int,
                               keys: tuple[str, str] | None = None):
        """Slice an IF4 [N, K] weight into per-engine ROW blocks, host-side.

        An N-shard is a contiguous row block of both the nibble image and the
        [N, K/64] scale blob, so this is a pure byte slice -- nothing is
        re-quantized. Going host-side (rather than shard_quantized_weight's
        card -> host -> card copy out of a loaded image) is what lets the shared
        copy never be loaded in the first place.

        Sliced over as many engines as N can feed in whole 64-row blocks
        (mes.max_shards), like shard_quantized_weight's max_engines: K/V on a
        sliding layer (N=256) take 4 engines and the rest emit nothing.
        ``keys`` = (scale, data) region keys of a non-layer weight (the LM
        head); the default is the layer projection named by ``tag``.
        """
        import numpy as np
        ne = min(int(self.multi_core), mes.max_shards(N))
        rows = N // ne
        if N % ne or rows % mes.COL_ALIGN:
            raise ValueError(
                f"{tag} L{layer_idx}: N={N} does not give {ne} row blocks of "
                f"whole {mes.COL_ALIGN}-element scale blocks")
        if keys is None:
            s_key, d_key = self.PROJ_REGION_KEYS[tag]
            bin_off = layer_idx * self.weight_defs["LAYER_WEIGHT_SIZE"]
        else:
            s_key, d_key = keys
            bin_off = 0
        data = np.frombuffer(self.weight_bin, dtype=np.uint8, count=N * (K // 2),
                             offset=self.weight_defs[d_key] + bin_off).reshape(N, K // 2)
        scales = np.frombuffer(self.weight_bin, dtype=np.uint8,
                               count=N * (K // 64) * 2,
                               offset=self.weight_defs[s_key] + bin_off).reshape(N, (K // 64) * 2)
        name = f"{tag}_proj_L{layer_idx}" if keys is None else tag
        st = keys is None and tag in ("gate", "up") and self._st_lane_level(layer_idx)
        shards = []
        for e in range(ne):
            sl = slice(e * rows, (e + 1) * rows)
            d_blob = np.ascontiguousarray(data[sl]).tobytes()
            s_blob = np.ascontiguousarray(scales[sl]).tobytes()
            if st:          # Strassen lane: the same bytes as input-column slabs (weight_addr = slab 0)
                d_addr, s_addr = self._st_store_slabs(e, name, (tag, layer_idx), d_blob, s_blob, rows, K)
                shards.append(mes.WeightShard(
                    engine_idx=e, col_offset=e * rows, cols=rows,
                    weight_addr=d_addr, scale_addr=s_addr,
                    layer_stride=0, scale_layer_stride=0))
                continue
            s_addr = self.mc_arena.alloc_weights(e, len(s_blob), f"{tag}_L{layer_idx}.scale")
            if self.dma_write(DMA_DEVICE_H2C, s_addr, s_blob, len(s_blob)) != len(s_blob):
                raise IOError(f"{tag} L{layer_idx} e{e}: short scale DMA")
            d_addr = self.mc_arena.alloc_weights(e, len(d_blob), f"{tag}_L{layer_idx}.data")
            if self.dma_write(DMA_DEVICE_H2C, d_addr, d_blob, len(d_blob)) != len(d_blob):
                raise IOError(f"{tag} L{layer_idx} e{e}: short data DMA")
            shards.append(mes.WeightShard(
                engine_idx=e, col_offset=e * rows, cols=rows,
                weight_addr=d_addr, scale_addr=s_addr,
                layer_stride=0, scale_layer_stride=0))
        return mes.ShardedWeight(name=name, K=K, N=N,
                                 layers=1, data_type=TYPE.IF4, shards=shards)

    def _ensure_prefill_mlp_lane_buffers(self) -> dict:
        """Per-engine buffers for the tensor-parallel prefill MLP lane.

        A column shard of a shared [M, N] buffer is STRIDED -- Nc elements every
        N -- and the dynamic path has no strided writeback, so the lane cannot
        be a slice of the existing full-width MLP buffers. Each engine gets its
        own DENSE [M, mlp/ne] instead, which is what the kernel writes natively.

        ``down`` is the exception: its partial is the FULL [M, vector_length],
        because a K-shard does not partition the output. Those are the buffers
        reduce_add sums.

        Sized at the widest layer (mlp_elements_wide) and the longest prompt, so
        one allocation serves every layer.
        """
        cached = getattr(self, "_prefill_mlp_lanes", None)
        if cached is not None:
            return cached
        ne = int(self.multi_core)
        rows = max(self.max_prefill_seq_len, 1)
        lane_max = max(self.mlp_elements, self.mlp_elements_wide) // ne
        lane_bytes = rows * lane_max * self.bytes_per_element
        part_bytes = rows * self.vector_length * self.bytes_per_element
        # Strassen writes its output quarters with strided writes of whole 128-byte lines.
        pad = 64 if self._st_on() else 0
        lanes = {
            name: [(self.mc_arena.alloc_tensor(e, nbytes + pad, f"prefill.mlp.{name}") + pad) & ~(2 * pad - 1)
                   if pad else self.mc_arena.alloc_tensor(e, nbytes, f"prefill.mlp.{name}")
                   for e in range(ne)]
            for name, nbytes in (("gate", lane_bytes), ("up", lane_bytes),
                                 ("mul", lane_bytes), ("down", part_bytes))
        }
        self._prefill_mlp_lanes = lanes
        self._loud(f"  [prefill] lane buffers: {ne} x "
                   f"{(3 * lane_bytes + part_bytes) / 2**20:.1f} MiB private")
        return lanes

    def _ensure_prefill_down_k_shards(self, sched, layer_size: int) -> dict:
        """Stage the K-sliced `down` weight each engine contracts over at prefill.

        WHY A SECOND LAYOUT OF ONE WEIGHT. Decode N-shards `down`: every engine
        reads the whole MLP intermediate and writes its own block of the output.
        Prefill cannot do that -- gate/up leave the intermediate SPLIT across the
        engines, one dense [M, mlp/8] lane each, so `down` contracts over exactly
        the axis that is split and each engine can only produce a PARTIAL sum
        over its lane. That is a K-shard, and `reduce_add` finishes it.

        A K-slice is a fixed byte window of EVERY row, where the N-slice is a
        contiguous row block, so the two cannot be derived from one another by
        address arithmetic -- both layouts have to exist. It is exact in both
        directions and nothing is re-quantized: the IF4 image is [N, K/64] bf16
        scales and [N, K/2] packed nibbles, and a lane of mlp/8 (768 or 1536) is
        a whole number of 64-element scale blocks and an even number of nibbles.

        Sliced HOST-SIDE straight from params.bin into the private windows, so
        this costs no card round trip and does not need the shared image resident.
        """
        cached = getattr(self, "_prefill_down_k_shards", None)
        if cached is not None:
            return cached
        t0 = time.perf_counter()
        shards: dict[int, list[tuple[int, int]]] = {}
        for layer_idx in range(layer_size):
            shards[layer_idx] = self._stage_private_k_shard(
                "down", layer_idx, self.vector_length,
                self._get_mlp_elements(layer_idx),
                "BLK0_FFN_DOWN_WEIGHT_SCALE", "BLK0_FFN_DOWN_WEIGHT_DATA")
        self._prefill_down_k_shards = shards
        self._loud(f"  [prefill] staged {layer_size} x {int(self.multi_core)} "
                   f"down K-lanes in {time.perf_counter() - t0:.1f}s")
        return shards

    def _stage_private_k_shard(self, tag: str, layer_idx: int, N: int, K: int,
                               scale_key: str, data_key: str):
        """Slice an IF4 [N, K] weight into per-engine K-lanes, host-side.

        The mirror of _stage_private_n_shard. A K-slice is a fixed byte window
        of EVERY row -- of the nibbles and of the [N, K/64] scale blob alike --
        where an N-slice is a contiguous row block, which is why neither can be
        derived from the other and both layouts have to be staged for a weight
        whose two phases split it differently.

        Returns [(data_addr, scale_addr)] indexed by engine.
        """
        import numpy as np
        ne = int(self.multi_core)
        lane = K // ne
        if K % ne or lane % mes.COL_ALIGN:
            raise ValueError(
                f"{tag} L{layer_idx}: K={K} does not give {ne} lanes of whole "
                f"{mes.COL_ALIGN}-element scale blocks")
        bin_off = layer_idx * self.weight_defs["LAYER_WEIGHT_SIZE"]
        data = np.frombuffer(
            self.weight_bin, dtype=np.uint8, count=N * (K // 2),
            offset=self.weight_defs[data_key] + bin_off).reshape(N, K // 2)
        scales = np.frombuffer(
            self.weight_bin, dtype=np.uint8, count=N * (K // 64) * 2,
            offset=self.weight_defs[scale_key] + bin_off).reshape(N, (K // 64) * 2)
        st = tag == "down" and self._st_lane_level(layer_idx)
        per_engine = []
        for e in range(ne):
            d_lo, d_hi = e * (lane // 2), (e + 1) * (lane // 2)
            s_lo, s_hi = e * (lane // 64) * 2, (e + 1) * (lane // 64) * 2
            d_blob = np.ascontiguousarray(data[:, d_lo:d_hi]).tobytes()
            s_blob = np.ascontiguousarray(scales[:, s_lo:s_hi]).tobytes()
            if st:          # Strassen lane: the same bytes as input-column slabs (slab 0 returned)
                per_engine.append(self._st_store_slabs(
                    e, f"{tag}_k_L{layer_idx}", (tag, layer_idx), d_blob, s_blob, N, lane))
                continue
            s_addr = self.mc_arena.alloc_weights(
                e, len(s_blob), f"{tag}_k_L{layer_idx}.scale")
            if self.dma_write(DMA_DEVICE_H2C, s_addr, s_blob, len(s_blob)) != len(s_blob):
                raise IOError(f"{tag}_k L{layer_idx} e{e}: short scale DMA")
            d_addr = self.mc_arena.alloc_weights(
                e, len(d_blob), f"{tag}_k_L{layer_idx}.data")
            if self.dma_write(DMA_DEVICE_H2C, d_addr, d_blob, len(d_blob)) != len(d_blob):
                raise IOError(f"{tag}_k L{layer_idx} e{e}: short data DMA")
            per_engine.append((d_addr, s_addr))
        return per_engine

    # ---------------------------------------------------------------- Strassen MLP lanes

    def _st_on(self) -> bool:
        """Strassen prefill MLP in use (the switch, ST_MIN_ENGINES+ engines, tiled map)."""
        # nn_lib's online weight sums keep three strassen_piece_elements() slots in
        # URAM_A, sized to the live bank depth (guard only).
        return bool(getattr(self, "strassen", False) and self._tiled_map
                    and int(self.multi_core) >= ST_MIN_ENGINES
                    and 3 * 2 * nn_lib.strassen_piece_elements() <= bank_bytes())

    def _st_lane_level(self, layer_idx: int) -> int:
        """Level of this layer's MLP lanes; 0 = plain layout (and today's code)."""
        if not self._st_on():
            return 0
        return strassen_lane_level(self.vector_length, self._get_mlp_elements(layer_idx),
                                   int(self.multi_core))

    def _st_store_slabs(self, e: int, name: str, key: tuple, d_blob: bytes, s_blob: bytes,
                        N: int, K: int) -> tuple[int, int]:
        """Store engine e's IF4 lane [N, K] ONCE as ST_LEVEL input-column slabs and record
        its Strassen cells (row ranges of the slabs). -> slab 0's (data, scale) address."""
        def store_pack(d, s, n, k, t=None):
            s_addr = self.mc_arena.alloc_weights(e, len(s), f"{name}.slab.scale")
            if self.dma_write(DMA_DEVICE_H2C, s_addr, s, len(s)) != len(s):
                raise IOError(f"{name} e{e}: short scale DMA")
            d_addr = self.mc_arena.alloc_weights(e, len(d), f"{name}.slab.data")
            if self.dma_write(DMA_DEVICE_H2C, d_addr, d, len(d)) != len(d):
                raise IOError(f"{name} e{e}: short data DMA")
            return d_addr, s_addr
        slabs, cells = strassen_if4_slab_cells(d_blob, s_blob, N, K, ST_LEVEL, store_pack)
        self.__dict__.setdefault("_st_slabs", {})[(name, e)] = slabs
        self.__dict__.setdefault("_st_nodes", {})[(*key, e)] = {
            "cells": cells, "slabs": slabs, "K": K, "N": N, "n": N >> ST_LEVEL, "k": K >> ST_LEVEL}
        return slabs[0]

    def _st_prepare(self) -> None:
        """Once: every engine's private fp16 sum buffers and zero-filled scratch, sized for
        the longest prefill program (in the private weight reserve, which the constructor
        grew by strassen_lane_bytes). Then the online tree of every lane staged so far."""
        nodes = getattr(self, "_st_nodes", None)
        if not nodes:
            return
        ne = int(self.multi_core)
        if getattr(self, "_st_bufs", None) is None:
            rows = max(self.max_prefill_seq_len, 1)
            rows -= rows % (1 << ST_LEVEL)
            mlps = [self._get_mlp_elements(i) for i in range(self.LAYER_SIZE)]
            sums_el, scratch_el = strassen_lane_sizes(rows, self.vector_length, mlps, ne)

            def room(e, elements, what):        # 128-byte aligned: the scratch takes strided line writes
                return (self.mc_arena.alloc_weights(e, elements * 2 + 64, what) + 64) & ~127
            bufs = []
            for e in range(ne):
                sums = room(e, sums_el, "strassen sums")
                scr = [room(e, n, f"strassen scratch {i}") for i, n in enumerate(scratch_el)]
                for addr, n in zip(scr, scratch_el):      # fresh private DRAM holds NaN patterns
                    zero = bytes(n * 2)
                    if self.dma_write(DMA_DEVICE_H2C, addr, zero, len(zero)) != len(zero):
                        raise IOError(f"strassen scratch e{e}: short zero-fill DMA")
                # The plain path over slabs borrows depth 0's buffers: x for a slab's input
                # columns, p for the running sum (both far larger than either needs).
                bufs.append({"rows": rows, "sums": sums, "sum_set": sums_el // len(ST_SUM_TAGS) * 2,
                             "x": scr[0], "part": scr[1],
                             "scratch": [(scr[2 * d], scr[2 * d + 1]) for d in range(ST_LEVEL)]})
            self._st_bufs = bufs
            print(f"[strassen] prefill MLP lanes, level {ST_LEVEL}: "
                  f"{2 * sums_el / 2**20:.1f} MiB sums + {2 * sum(scratch_el) / 2**20:.1f} MiB "
                  f"scratch per engine ({ne} engines, private weight arena, up to {rows} rows)")
        for (tag, _, e), nd in nodes.items():
            if "tree" not in nd:
                cell, buf = nd["n"] * nd["k"], self._st_bufs[e]
                base = buf["sums"] + ST_SUM_TAGS.index(tag) * buf["sum_set"]
                nd["sums"] = [base + i * cell * 2 for i in range(strassen_online_sum_count(ST_LEVEL))]
                nd["tree"] = strassen_online_tree(nd["cells"], nd["sums"], ST_LEVEL)

    def _st_strassen(self, ue, e: int, M: int, nd: dict, A: int, OUT: int, gelu: bool = False) -> int:
        """THE Strassen call; every one goes through here. OUT [M, N] = act(A [M, K] . W^T)
        over this lane's weight sums, which _st_emit_sums had the workers make before the
        layer's first round. -> executed FLOPs."""
        L, buf = ST_LEVEL, self._st_bufs[e]
        assert M % (1 << L) == 0 and M <= buf["rows"], \
            f"Strassen: {M} rows (scratch holds {buf['rows']}, need a multiple of {1 << L})"
        strassen_matmul_core_dram(ue, M, nd["K"], nd["N"], A, nd["tree"], OUT, buf["scratch"],
                                  activation={"gelu_enable": True} if gelu else None,
                                  identity_addr=self.IDENTITY_DRAM_ADDR if gelu else None)
        return 7 ** L * 2 * (M >> L) * (nd["K"] >> L) * (nd["N"] >> L)

    def _st_emit_sums(self, sched, layer_idx: int, M: int) -> None:
        """The weight sums of every Strassen lane of `layer_idx` (gate, up and down of every
        engine), dealt piece by piece over the WORKERS and emitted on their streams outside
        any round. Call it where engine 0 works alone, after the last round that reads the
        previous layer's sums: the next region opens with a full fence (the scheduler fences
        workers that moved data between rounds), so the sums are made before any engine
        reads them. No-op when Strassen is off or this program runs the lanes as slab chains
        (under ST_MIN_ROWS rows)."""
        if sched is None or M < ST_MIN_ROWS:
            return
        jobs = [nd for tag in ST_SUM_TAGS for e in range(int(self.multi_core))
                if (nd := self._st_lane_node(tag, layer_idx, e)) is not None]
        work = [(j, item) for j, nd in enumerate(jobs)
                for item in strassen_online_items(nd["n"], nd["k"], ST_LEVEL)]
        workers = sched.workers
        for w, ue in enumerate(workers):
            mine = work[w::len(workers)]
            for j, nd in enumerate(jobs):
                items = [item for jj, item in mine if jj == j]
                if items:
                    strassen_online_sums_core(ue, nd["cells"], nd["n"], nd["k"], nd["sums"], ST_LEVEL, items)

    def _st_gather_cols(self, ue, src: int, pitch: int, cols: int, rows: int, dst: int) -> None:
        """`cols` lanes of each of `rows` rows at row pitch `pitch` -> contiguous [rows, cols]."""
        bpe = self.bytes_per_element
        step = max(1, min(131072, bank_elements()) // cols)  # 131072 on full/half; the live bank on quarter
        for r0 in range(0, rows, step):
            take = min(step, rows - r0)
            stride = dict(stride_bytes_per_chunk=cols * bpe, stride_jump_bytes=pitch * bpe) if take > 1 else {}
            ue.accelerator_memory_to_sram(accelerator_dram_address=src + r0 * pitch * bpe,
                                          sram_address=0x00000, element_size=take * cols, **stride)
            ue.sram_to_accelerator_memory(sram_address=0x00000, accelerator_dram_address=dst + r0 * cols * bpe,
                                          element_size=take * cols)

    def _st_slab_matmul(self, ue, e: int, M: int, K: int, N: int, A: int, slabs: list, OUT: int,
                        gelu: bool = False, m_reg: int | None = None) -> int:
        """Plain matmul against a weight stored as input-column slabs: one product per slab,
        each taking the sum so far as a full-matrix bias (ping-pong between OUT and engine
        e's partial buffer, ending in OUT), the activation on the last. M == 1 (decode):
        the streaming kernel straight off the input vector. M > 1 (a prefill program under
        ST_MIN_ROWS rows): each slab's input columns are gathered contiguous first."""
        buf, bpe = self._st_bufs[e], self.bytes_per_element
        g = len(slabs)
        k = K // g
        flops = 0
        for j, (wd, ws) in enumerate(slabs):
            dst, prev = (OUT, buf["part"]) if (g - 1 - j) % 2 == 0 else (buf["part"], OUT)
            kw = dict(C_DRAM_ADDR=prev, bias_mode="full_matrix") if j else {}
            if gelu and j == g - 1:
                kw["gelu_enable"] = True
            if M == 1:
                flops += ue.quantized_matmat_core(
                    M=1, K=k, N=N, A_DRAM_ADDR=A + j * k * bpe, B_DRAM_ADDR=wd,
                    OUTPUT_DRAM_ADDR=dst, SCALE_DRAM_ADDR=ws, data_type=TYPE.IF4, **kw) or 0
            else:
                self._st_gather_cols(ue, A + j * k * bpe, K, k, M, buf["x"])
                ue.generate_instruction_add_set(m_reg, M)
                flops += ue.matmat_mul_core(
                    M=M, K=k, N=N, A_DRAM_ADDR=buf["x"], B_DRAM_ADDR=wd, OUTPUT_DRAM_ADDR=dst,
                    is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=ws,
                    gpr_M_reg=m_reg, **kw) or 0
        return flops

    def _st_lane_node(self, tag: str, layer_idx: int, e: int):
        """This engine's Strassen lane of (tag, layer), or None (plain layout)."""
        return getattr(self, "_st_nodes", {}).get((tag, layer_idx, e))

    def _st_lane_matmul(self, ue, e: int, M: int, nd: dict, A: int, OUT: int,
                        gelu: bool = False, m_reg: int | None = None) -> int:
        """A prefill lane matmul over slabs: Strassen when this program's rows meet the
        rule (rows are a compile-time constant per program), the slab chain otherwise."""
        if M >= ST_MIN_ROWS:
            return self._st_strassen(ue, e, M, nd, A, OUT, gelu)
        return self._st_slab_matmul(ue, e, M, nd["K"], nd["N"], A, nd["slabs"], OUT, gelu, m_reg)

    def _ensure_decode_qkv_shards(self, sched, layer_size: int) -> dict:
        """Copy each engine's column block of the Q/K/V weights into that engine's
        private arena. Returns ``{(op, layer_idx): ShardedWeight}``.

        SCOPE: Q, K, V, O and the MLP, every layer. EACH OP IS SHARDED OVER AS
        MANY ENGINES AS ITS WIDTH CAN FEED (``max_engines=max_shards(N)``), not
        over all of them or none. Q is wide and divides at any engine count
        (full 4096 = 64 blocks of 64, sliding 2048 = 32). K/V are N=head_dim:
        512 on the full layers is 8 blocks, 256 on the sliding ones is 4, so
        they cap at 8 and 4 engines respectively and the rest emit nothing for
        that op. Only a weight under two blocks is left full-width on the
        master -- there is nothing to split there at any engine count.

        THE COPY IS THE POINT. Engine i reads its block out of ITS OWN private
        window rather than out of the one shared weight image, so the engines'
        weight streams do not contend for the same memory. Decode is
        bandwidth-bound -- a whole weight block streamed per token -- so sharing
        one image would cap the speedup however evenly the columns divide. Cost is
        one copy of the sharded weights spread over the engines: tens of MB
        total, against a 224 MB (8-core legacy map) or 480 MB (12-core map)
        private weight arena each.

        ONE SHARD PER LAYER (``layers=1``), not one spanning all 35: gemma4
        alternates two attention shapes, so there is no single N. That suits an
        unrolled decoder anyway -- every address is a compile-time literal.

        Cached: an image may be compiled more than once per process, and
        shard_quantized_weight refuses to allocate the same name twice.
        """
        cached = getattr(self, "_decode_qkv_shards", None)
        if cached is not None:
            return cached
        t0 = time.perf_counter()
        shards, skipped = {}, []
        for layer_idx in range(layer_size):
            off = self._layer_dram_off(layer_idx)
            _, cur_q_size, cur_k_size = self._get_layer_attention_dims(layer_idx)
            cur_mlp = self._get_mlp_elements(layer_idx)
            kv_own = layer_idx not in self._kv_shared_map
            # (op, K, N, weight base, scale base). Q/K/V share K=vector_length
            # and differ in N; the O projection is the transpose of that shape --
            # it consumes the attention output, so its K is cur_q_size and its N
            # is vector_length.
            plan = [("q", self.vector_length, cur_q_size,
                     self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT,
                     self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE),
                    ("o", cur_q_size, self.vector_length,
                     self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT,
                     self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE),
                    # MLP. gate and up are the same shape and read the same
                    # input; down is their transpose -- it consumes the whole
                    # gate*up product, so its K is the MLP width.
                    ("gate", self.vector_length, cur_mlp,
                     self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT,
                     self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE),
                    ("up", self.vector_length, cur_mlp,
                     self.DRAM_ADDR_LAYER0_MLP_UP_QUANT,
                     self.DRAM_ADDR_LAYER0_MLP_UP_SCALE),
                    ("down", cur_mlp, self.vector_length,
                     self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT,
                     self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE)]
            if kv_own:
                # A layer that borrows another layer's KV cache projects no K/V
                # of its own, so there is nothing to shard for it.
                plan += [("k", self.vector_length, cur_k_size,
                          self.DRAM_ADDR_LAYER0_K_PROJ_QUANT,
                          self.DRAM_ADDR_LAYER0_K_PROJ_SCALE),
                         ("v", self.vector_length, cur_k_size,
                          self.DRAM_ADDR_LAYER0_V_PROJ_QUANT,
                          self.DRAM_ADDR_LAYER0_V_PROJ_SCALE)]
            for op, K, N, w_base, s_base in plan:
                # SHARD OVER AS MANY ENGINES AS THE WIDTH CAN FEED, not all or
                # nothing. The narrow projections are K/V: N=512 on the full
                # layers is 8 blocks of 64 and N=256 on the sliding ones is 4,
                # so past 8 (resp. 4) engines can_split() is false. Dropping
                # those to full width on the master costs the whole op --
                # an 8x or 4x regression on that projection -- where capping at
                # max_shards(N) keeps the engines the width DOES fill busy and
                # parks only the rest. The engines past the cap still run the
                # round and emit nothing for this op (ShardedWeight.shard_or_none).
                # MLP: sliced host-side from params.bin into the private
                # windows, so the shared copy is never loaded. Everything else
                # still copies out of the shared image it was loaded into.
                if op == "down" and self._tiled_map:
                    # down has ONE layout under the tiled map, the K-slices
                    # (_ensure_prefill_down_k_shards): prefill contracts each
                    # engine's own MLP lane, and decode does the same over its
                    # slice of the product, summing the partials on the master.
                    continue
                if op in self.PROJ_REGION_KEYS and self._tiled_map:
                    shards[(op, layer_idx)] = self._stage_private_n_shard(
                        op, layer_idx, N, K)
                    continue
                _cap = mes.max_shards(N)
                if _cap < 2:
                    # Under two 64-column blocks there is nothing to split at
                    # any engine count; leave it full-width on the master.
                    skipped.append((op, layer_idx))
                    continue
                shards[(op, layer_idx)] = sched.shard_quantized_weight(
                    name=f"{op}_proj_L{layer_idx}",
                    main_weight_addr=w_base + off, main_scale_addr=s_base + off,
                    K=K, N=N, layers=1, main_layer_stride=0,
                    data_type=TYPE.IF4, max_engines=_cap, verbose=False)
        # LM head: ONE op, outside the layer loop -- it runs once per token and is
        # layer-independent. N=262144 is 4096 blocks of 64, so it splits perfectly
        # at any engine count (32768 columns each at 8).
        self._decode_lm_shard = None
        _lm_cap = mes.max_shards(self.EMBEDDING_ELEMENTS)
        if _lm_cap >= 2 and self._tiled_map:
            # Staged from params.bin like the projections: the shared copy is
            # not loaded under the tiled map.
            self._decode_lm_shard = self._stage_private_n_shard(
                "lm_head", 0, self.EMBEDDING_ELEMENTS, self.vector_length,
                keys=self.LM_HEAD_REGION_KEYS)
        elif _lm_cap >= 2:
            self._decode_lm_shard = sched.shard_quantized_weight(
                name="lm_head",
                main_weight_addr=self.DRAM_ADDR_LM_HEAD_QUANT,
                main_scale_addr=self.DRAM_ADDR_LM_HEAD_SCALE,
                K=self.vector_length, N=self.EMBEDDING_ELEMENTS,
                layers=1, main_layer_stride=0, data_type=TYPE.IF4,
                max_engines=_lm_cap, verbose=False)
        self._decode_qkv_shards = shards
        # The 12-core arena always has twelve regions; report only the ones
        # this run actually activated.
        used = sched.private_usage()[:sched.num_engines]
        print(f"[Decode] sharded: {len(shards)} projection(s) over "
              f"{sched.num_engines} engines in {time.perf_counter() - t0:.1f}s"
              f"{f'; {len(skipped)} too narrow to split, left on the master' if skipped else ''}; "
              f"private weight arenas: "
              f"{', '.join(f'{u / 2**20:.1f}MB' for u in used)}", flush=True)
        return shards


    def set_prefill_seq(self, prompt: str | None = None) -> None:
        """Set self.prefill_seq from a text prompt (tokenize with chat template) or from config default."""
        if prompt is not None:
            conversation = [{"role": "user", "content": prompt}]
            prompt_with_template = self.tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            self.prefill_seq = tuple(self.tokenizer.encode(prompt_with_template, add_special_tokens=True))
            print(f"Prefill from prompt ({len(self.prefill_seq)} tokens): {prompt!r}")
        else:
            self.prefill_seq = tuple(self._cfg["default_prefill_tokens"])
            decoded = self.tokenizer.decode(list(self.prefill_seq), skip_special_tokens=True)
            print(f"Prefill from default ({len(self.prefill_seq)} tokens): {decoded!r}")

    def _structural_token_ids(self) -> set:
        """Token ids never repetition-penalized (punctuation/whitespace/special);
        exempting these 'glue' tokens stops penalized text collapsing. Cached."""
        cached = getattr(self, "_struct_ids_cache", None)
        if cached is not None:
            return cached
        import string
        allowed = set(string.punctuation) | set(string.whitespace) | set("—–’‘“”…·•‹›«»¡¿")
        ids = set(int(i) for i in (getattr(self.tokenizer, "all_special_ids", []) or []))
        for i in range(self.EMBEDDING_ELEMENTS):
            s = self.tokenizer.decode([i]).strip()
            if s == "" or all(ch in allowed for ch in s):
                ids.add(i)
        self._struct_ids_cache = ids
        return ids

    def _structural_ids_tensor(self) -> torch.Tensor:
        t = getattr(self, "_struct_ids_tensor_cache", None)
        if t is None:
            t = torch.tensor(sorted(self._structural_token_ids()), dtype=torch.long)
            self._struct_ids_tensor_cache = t
        return t

    def _write_penalty_bias(self, prev_tokens) -> None:
        """Build the per-vocab additive bias from the windowed token frequency and
        DMA it to PENALTY_BIAS_DRAM. bias[t] = clamp(-alpha*count[t], min=-cap);
        structural tokens stay 0."""
        vocab = self.EMBEDDING_ELEMENTS
        alpha = float(getattr(self, "pen_alpha", 1.0))
        cap = float(getattr(self, "pen_cap", 20.0))
        W = int(getattr(self, "rep_window", 256))
        window = prev_tokens[-W:]
        count = torch.zeros(vocab, dtype=torch.float32)
        if window:
            win = torch.tensor(window, dtype=torch.long)
            count.index_add_(0, win, torch.ones(win.numel(), dtype=torch.float32))
            count[self._structural_ids_tensor()] = 0.0
        bias = (-alpha * count).clamp(min=-cap).to(torch.bfloat16).view(1, vocab)
        # --- anti-loop hard ban (overrides the structural exemption above) ---
        # The structural exemption keeps glue tokens ("|", newline, space) out of
        # the soft frequency penalty so penalized text doesn't turn to word-salad
        # -- but that is exactly why the penalty alone can't break a degenerate
        # collapse whose tokens ARE structural (e.g. a "|"<->"\n" 2-cycle, which
        # naive consecutive-run detection would miss). Instead: over the last
        # `recent_w` generated tokens, hard-ban any token that fills >= `loop_thr`
        # of them (single-token run = all; 2-cycle = ~half each). No coherent text
        # fills a third of a short window with one token, so it never fires on
        # real output. (E2B VLM is empirically immune to the E4B image cycle, but
        # the penalty path is shared; harmless here, present for symmetry.)
        # Tunable: GEMMA4_PEN_LOOP_RECENT (window, 0=off), GEMMA4_PEN_LOOP_THR.
        recent_w = int(getattr(self, "pen_loop_recent", 24))
        loop_thr = int(getattr(self, "pen_loop_thr", 8))
        if recent_w > 0 and len(prev_tokens) >= recent_w:
            from collections import Counter
            _cnt = Counter(int(t) for t in prev_tokens[-recent_w:])
            _ban = [tok for tok, c in _cnt.items() if c >= loop_thr]
            if _ban:
                bias[0, torch.tensor(_ban, dtype=torch.long)] = -1e9  # finite, bf16-safe
        self.dma_to_accelerator_memory(self.PENALTY_BIAS_DRAM, bias)

    def get_embedding_for_tokens(self, token_ids: list[int] | tuple) -> torch.Tensor:
        """Return (len(token_ids), vector_length) bfloat16 tensor from self.embedding_weight (HF, scale applied)."""
        tid_t = torch.tensor(token_ids, dtype=torch.long)
        out = torch.zeros(len(token_ids), self.vector_length, dtype=torch.bfloat16)
        valid = tid_t < self.embedding_weight.shape[0]
        out[valid] = self.embedding_weight[tid_t[valid]]
        return out

    def _load_rope_host(self, rope_theta: float | None = None, rope_local_base: float | None = None) -> None:
        """Generate RoPE (cos, cos, -sin, sin) on host and write to DRAM. Uses config for sizes and num_positions.
        LOCAL: head_dim=256, full rotation. GLOBAL: head_dim=512, partial rotation (first 128 dims)."""
        rope_cfg = self._cfg["special"]["rope"]
        theta = rope_theta if rope_theta is not None else rope_cfg["theta"]
        local_base = rope_local_base if rope_local_base is not None else rope_cfg["local_base"]
        num_rope_positions = rope_cfg["num_positions"]
        partial_rotary_factor = rope_cfg["partial_rotary_factor_global"]
        if num_rope_positions < self.MAX_CONTEXT_SIZE:
            raise ValueError(
                f"special.rope.num_positions ({num_rope_positions}) < max_context_size "
                f"({self.MAX_CONTEXT_SIZE}): decode would read RoPE rows past the table")

        # LOCAL RoPE: head_dim_sliding=256, full rotation, D=128
        D_local = self.head_dim_sliding // 2  # 128
        inv_freq_local = 1.0 / (local_base ** (torch.arange(D_local, dtype=torch.float32) / D_local))
        pos = torch.arange(num_rope_positions, dtype=torch.float32)
        freqs_local = torch.outer(pos, inv_freq_local)
        cos_local = freqs_local.cos().to(torch.bfloat16)
        sin_local = freqs_local.sin().to(torch.bfloat16)
        rope_local = torch.cat([cos_local, cos_local, -sin_local, sin_local], dim=1)
        sz = self.weight_defs["ROPE_LOCAL_SIZE"]
        raw = user_dma_core.tensor_le_bytes(rope_local)
        if len(raw) > sz:
            raise ValueError(f"ROPE_LOCAL table is {len(raw)} bytes but its region is {sz}; "
                             f"grow non_layer_regions.ROPE_LOCAL.size with num_positions")
        raw = (raw + b"\x00" * sz)[:sz]
        addr = self.allocate_params_dram(sz)
        self.dma_write(DMA_DEVICE_H2C, addr, raw, sz)
        self.DRAM_ADDR_ROPE_LOCAL = addr

        # GLOBAL RoPE: head_dim=512, partial_rotary_factor=0.25, rotary_dims=128, D=64
        rotary_dims = int(self.head_dim * partial_rotary_factor)  # 128
        D_global = rotary_dims // 2  # 64
        inv_freq_global = 1.0 / (theta ** (torch.arange(D_global, dtype=torch.float32) / D_global))
        freqs_global = torch.outer(pos, inv_freq_global)
        cos_global = freqs_global.cos().to(torch.bfloat16)
        sin_global = freqs_global.sin().to(torch.bfloat16)
        rope_global = torch.cat([cos_global, cos_global, -sin_global, sin_global], dim=1)
        sz = self.weight_defs["ROPE_GLOBAL_SIZE"]
        raw = user_dma_core.tensor_le_bytes(rope_global)
        if len(raw) > sz:
            raise ValueError(f"ROPE_GLOBAL table is {len(raw)} bytes but its region is {sz}; "
                             f"grow non_layer_regions.ROPE_GLOBAL.size with num_positions")
        raw = (raw + b"\x00" * sz)[:sz]
        addr = self.allocate_params_dram(sz)
        self.dma_write(DMA_DEVICE_H2C, addr, raw, sz)
        self.DRAM_ADDR_ROPE_GLOBAL = addr

    def _load_host_weights_from_combined_bin(self, host_section: dict, base_offset: int) -> None:
        """mmap the combined weights bin and create read-only torch tensor
        views over the host section. Zero-copy: nothing materializes in
        RSS until a row is indexed.

        `host_section["manifest"]` gives tensor offsets RELATIVE to the
        host section start; we add `base_offset` (the host section's
        absolute file offset) when creating the view.
        """
        sub = host_section["manifest"]

        def _view(section_name: str) -> torch.Tensor:
            s = sub[section_name]
            shape = tuple(s["shape"])
            n_elems = 1
            for d in shape:
                n_elems *= d
            off = base_offset + s["offset"]
            if not user_dma_core.HOST_IS_LITTLE_ENDIAN:
                # The bin is little-endian; big-endian hosts need a swapped copy.
                return user_dma_core.tensor_from_le_bytes(
                    self.weight_bin[off:off + n_elems * 2], torch.bfloat16).reshape(shape)
            return torch.frombuffer(
                self.weight_bin,
                dtype=torch.bfloat16,
                count=n_elems,
                offset=off,
            ).reshape(shape)

        self.embed_tokens_per_layer_weight = _view("embed_tokens_per_layer")
        self._layer_scalars = list(sub["layer_scalars"])
        self._kv_shared_map = {int(k): int(v) for k, v in sub.get("kv_shared_map", {}).items()}
        print(f"[weight_init] host section mmap'd at file offset 0x{base_offset:X}: "
              f"embed_tokens_per_layer={tuple(self.embed_tokens_per_layer_weight.shape)} bf16 "
              f"({sub['embed_tokens_per_layer']['size']/1024**3:.2f} GiB, page-cached on demand)")

    def weight_init(self) -> None:
        """Ensure weight bin exists (generate from HF if missing), then mmap it
        and initialize FPGA DRAM: embedding, layers from bin, RoPE, OUTPUT_NORM/LM_HEAD.

        Host-side tensors needed for per-layer-input computation
        (per_layer_embed_tokens, per_layer_model_proj, per_layer_proj_norm,
        layer_scalars, kv_shared_map) come from `host_weights.bin` if it
        exists, mmap'd so RSS stays minimal. Otherwise we fall back to
        loading the HF model — which costs 6-12 GB host RAM and is OOM on
        a 16 GB Raspberry Pi. The first run on a beefier machine should
        generate the side-cache so subsequent runs anywhere can skip the
        HF model entirely.

        ==================================================================
        FULL DRAM ADDRESS MAP (2 GB model window; 3 arenas, each its own bump
        allocator: allocate_params_dram / allocate_tensor_dram / program DRAM).
        Fixed bases are set in Gemma4_UnifiedEngine.__init__; `~` marks a
        run-time high-water (values shown are the 2-core VLM example).

        This diagram describes the single-engine layout. Non-tiled multicore
        uses model_multicore_layout to reserve the shared span and select private
        windows by controller. The full tiled map below instead distributes
        compact shared blocks across its pools; see the printed runtime map.

          0x80000000 ┌ PARAMS  (weights, allocate_params_dram) ~1552 MiB ┐
                     │  LM weights ...................... ~1540.4 MB      │
                     │   35 layers x LAYER_WEIGHT_SIZE (IF4 q/k/v/o +     │
                     │     gate/up/down data+scale, all RMS gammas,       │
                     │     per-layer-input gate/proj, layer_scalar)       │
                     │   + non-layer: ROPE_LOCAL/ROPE_GLOBAL (the *LM*    │
                     │     rope tables, fixed here), OUTPUT_NORM,          │
                     │     PER_LAYER_MODEL_PROJ, PER_LAYER_PROJ_NORM,      │
                     │     LM_HEAD (IF4, tied to embed)                    │
              ~end   │  _vis_identity_dram (8 KiB, __init__)  128x128 eye │
                     │     kept in PARAMS so vision scratch can't clobber │
          0xE1000000 ├ TENSOR  (activations+scratch, allocate_tensor_dram)┤ 480 MiB
                     │  time-shared LM <-> vision; see tensor_init() for  │
                     │  the detailed sub-layout. LM persistent tensors,   │
                     │  then LM/vision scratch, then (top) vision weights.│
          0xFF000000 ├ PROGRAM / ISA (compiled programs.bin sections) ────┤ 16 MiB
                     │  Vision core0 (master) ISA .......... 0xFF000000  │ 4 MiB
                     │     VISION_ISA_BASE; encoder ~2.3 MB              │
                     │  Vision core1 (worker) ISA .......... 0xFF400000  │ 2.125 MiB
                     │     VISION_WORKER_ISA_BASE (2-core head-sharded) │
                     │  LM ISA ............................. 0xFF620000  │ 9.875 MiB
                     │     LM_ISA_BASE: preamble + prefill(@+0x20)      │
                     │     + decoder; uses ~4.9 of 9.875 MiB           │
         0x100000000 └───────────────────────────────────────────────────┘

        MULTI-CORE PROGRAM DRAM (MultiEngineScheduler via _ensure_stage_scheduler):
          Worker ISA and tensors use each controller-aware PrivateArena window.
          Full tiled configurations retain their per-engine 1 GiB tiles and
          shared pools. Smaller supported configurations use board-selected
          windows outside the contiguous shared model span. Vision and LM
          schedulers share ONE arena, so each stage advances the same cursors.
        Single-core (--multi-core 1) uses only core0/master; no worker ISA, no
        private arena, and keeps the original upper-2 GB addresses unchanged on
        every bitstream.
        ==================================================================
        """
        import mmap as _mmap

        full_path = os.path.join(self.script_dir, self._weights_bin_rel)
        if os.path.exists(full_path):
            print(f"Weight bin exists, skip generation: {full_path}")
        else:
            print(f"Weight bin not found, generating: {full_path}")
            self._weight_bin_generate(output_path=full_path)

        # mmap the weight bin — read-only, OS pages in only what's touched.
        # Replaces a 2.4 GB f.read() that pinned the whole bin in RSS.
        self._weight_bin_fp = open(full_path, "rb")
        self.weight_bin = _mmap.mmap(self._weight_bin_fp.fileno(), 0,
                                     prot=_mmap.PROT_READ)

        # Master manifest: one JSON per combined weight bin. Holds the
        # offsets/sizes of the three sections (lm, vision, host) plus each
        # section's sub-manifest. If missing, the bin was generated with
        # the old multi-file layout and we need to regenerate.
        master_meta_path = full_path.rsplit(".", 1)[0] + ".json"
        if not os.path.exists(master_meta_path):
            raise RuntimeError(
                f"weights master manifest missing: {master_meta_path}\n"
                f"This bin was produced by the old multi-file layout. "
                f"Delete {full_path} (and any stale host_weights.bin / "
                f"vision_weights.bin) and re-run gemma4_e2b_test.py to "
                f"regenerate the combined bin.")
        with open(master_meta_path, "r") as f:
            self._weights_master = json.load(f)

        # Embedding: a zero-copy mmap view directly into the weight bin.
        # No 770 MB host allocation; only the touched rows (one per decode
        # token, ~3 KB) cost RSS. Read-only is fine because we only do
        # `embedding_weight[token_ids]` lookups.
        emb_cfg = self._cfg["special"]["embedding"]
        token_embd_offset = self._parse_offset(emb_cfg["token_embd_offset"])
        vocab_size  = self.EMBEDDING_ELEMENTS         # 262144
        emb_dim     = self.vector_length              # 1536
        self.embedding_weight = torch.frombuffer(
            self.weight_bin,
            dtype=torch.bfloat16,
            count=vocab_size * emb_dim,
            offset=token_embd_offset,
        ).reshape(vocab_size, emb_dim)
        if not user_dma_core.HOST_IS_LITTLE_ENDIAN:
            # The bin is little-endian; big-endian hosts need a swapped copy.
            self.embedding_weight = user_dma_core.tensor_from_le_bytes(
                self.weight_bin[token_embd_offset:token_embd_offset + vocab_size * emb_dim * 2],
                torch.bfloat16).reshape(vocab_size, emb_dim)

        host_section = self._weights_master["host_section"]
        self._load_host_weights_from_combined_bin(host_section, host_section["offset"])

        # Tokenizer: from the bundled subset; full HF model not needed.
        tok_subset = os.path.join(self.script_dir,
                                  os.path.dirname(self._cfg["paths"]["weights_bin"]), "tokenizer")
        if os.path.exists(os.path.join(tok_subset, "tokenizer.json")):
            tok_dir = tok_subset
        else:
            tok_dir = os.path.join(self.script_dir, self._cfg["paths"]["hf_model_dir"])
        self.tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)

        LAYER_WEIGHT_SIZE = self.weight_defs["LAYER_WEIGHT_SIZE"]
        base_layer0 = self.weight_defs["BLK0_ATTN_NORM_WEIGHT"]
        blk0_regions = [
            (s["key"], f"{s['key']}_SIZE", s["attr"])
            for s in self._cfg["layers"]["structure"]
        ]
        non_layer = [
            (s["key"], f"{s['key']}_SIZE", s["attr"])
            for s in self._cfg["layers"]["non_layer"]
            if s["key"] not in ("ROPE_LOCAL", "ROPE_GLOBAL")  # loaded via _load_rope_host()
        ]

        last_structure_key = self._cfg["layers"]["structure"][-1]["key"]
        layer0_end = (self.weight_defs[last_structure_key] - base_layer0
                      + self.weight_defs[f"{last_structure_key}_SIZE"])
        assert layer0_end <= LAYER_WEIGHT_SIZE, (
            f"Layer 0 size overflow: computed {layer0_end} > LAYER_WEIGHT_SIZE {LAYER_WEIGHT_SIZE}"
        )

        # NO PROJECTION IS LOADED SHARED UNDER THE TILED MAP. Q/K/V/O and the
        # MLP (and the LM head, below) are sliced host-side from params.bin
        # straight into the private windows (_stage_private_n_shard), and
        # prefill and decode both read those slices, so a shared copy would be
        # written once and never read.
        _skip_shared_regions = (set(self.PROJ_SHARED_REGION_KEYS)
                                if self._tiled_map else set())

        # COMPACT THE LAYER BLOCK AROUND THE HOLE. The MLP sits in the MIDDLE of
        # the layer (7.18 - 35.87 MiB of 37.38), with the norms and per-layer
        # projections after it, so skipping the write alone would reclaim
        # nothing -- the hole stays allocated. Re-laying the kept regions
        # end-to-end shrinks the block to 8.69 MiB and gives back 28.69 MiB per
        # layer, 1004 MiB over 35 layers.
        #
        # Every call site survives this untouched because a weight address is
        # DRAM_ADDR_LAYER0_<region> + _layer_dram_off(layer): the per-region
        # base already carries its own offset within the block, so compacting
        # those offsets is invisible above this function. The BIN offsets are
        # unchanged -- params.bin's layout is not being rewritten, only where
        # the kept regions land in DRAM.
        _layer_offsets, _cursor = {}, 0
        for off_key, sz_key, _attr in blk0_regions:
            if off_key in _skip_shared_regions:
                continue
            _layer_offsets[off_key] = _cursor
            _cursor += (self.weight_defs[sz_key] + 127) & ~127
        LAYER_BLOCK_BYTES = max(_cursor, 128)

        print("\n--- Loading weights to DRAM ---")
        if _skip_shared_regions:
            print(f"    layer block compacted {LAYER_WEIGHT_SIZE / 2**20:.2f} -> "
                  f"{LAYER_BLOCK_BYTES / 2**20:.2f} MiB (projections staged privately); "
                  f"{(LAYER_WEIGHT_SIZE - LAYER_BLOCK_BYTES) * self.LAYER_SIZE / 2**20:.0f} "
                  f"MiB of shared pool reclaimed")
        layers_total = self.LAYER_SIZE * LAYER_BLOCK_BYTES
        if getattr(self, "_tiled_map", False):
            # ONE BLOCK PER LAYER. The tiled map's largest contiguous run is a
            # window tail, and 1308 MiB does not fit one; 37.38 MiB does, with
            # room to spare in any tail. Each block stays internally contiguous,
            # so only the per-layer base moves -- which is exactly what
            # _layer_dram_off() was made to express.
            self._layer_dram_base = [
                self.allocate_params_dram(LAYER_BLOCK_BYTES, label=f"lm.layer{i}")
                for i in range(self.LAYER_SIZE)]
            layers_base_dram = self._layer_dram_base[0]
        else:
            layers_base_dram = self.allocate_params_dram(layers_total)
        # WHERE EACH LAYER'S WEIGHT BLOCK LIVES, as a table rather than a stride.
        # Every DRAM address in this model is DRAM_ADDR_LAYER0_<region> plus a
        # per-layer delta, and that delta used to be layer_idx *
        # LAYER_WEIGHT_SIZE -- which silently requires all 35 blocks to be ONE
        # contiguous 1308 MiB run. No window in a tiled 8 x 1 GiB map can host
        # that, so the stride becomes a lookup and the blocks become placeable
        # individually. Today they are still allocated as one run, so every
        # address below is byte-identical to the stride it replaces; only the
        # assumption is gone.
        if not getattr(self, "_tiled_map", False):
            self._layer_dram_base = [layers_base_dram + i * LAYER_BLOCK_BYTES
                                     for i in range(self.LAYER_SIZE)]
        load_t0 = time.perf_counter()
        for layer_idx in range(self.LAYER_SIZE):
            if layer_idx > 0 and layer_idx % 10 == 0:
                print(f"    layer {layer_idx}/{self.LAYER_SIZE} loaded ({time.perf_counter()-load_t0:.1f}s)")
            for off_key, sz_key, attr in blk0_regions:
                if off_key in _skip_shared_regions:
                    continue
                off = self.weight_defs[off_key]
                sz = self.weight_defs[sz_key]
                bin_off = off + layer_idx * LAYER_WEIGHT_SIZE
                raw = self.weight_bin[bin_off : bin_off + sz]
                offset_in_layer = _layer_offsets[off_key]
                dram_addr = self._layer_dram_base[layer_idx] + offset_in_layer
                self.dma_write(DMA_DEVICE_H2C, dram_addr, raw, sz)
            if layer_idx == 0:
                for off_key, sz_key, attr in blk0_regions:
                    if off_key in _skip_shared_regions:
                        # POISON, not an address. Nothing under the tiled map
                        # should reach for a shared MLP weight -- prefill and
                        # decode both read the private shards -- and a stray
                        # `addr + layer_off` on None is a TypeError at compile
                        # time rather than a silent read of unwritten DRAM.
                        setattr(self, attr, None)
                        continue
                    setattr(self, attr,
                            layers_base_dram + _layer_offsets[off_key])
        print(f"  Loaded {self.LAYER_SIZE} layers ({layers_total/(1024*1024):.1f} MB)")

        for off_key, sz_key, attr in non_layer:
            if self._tiled_map and off_key in self.LM_HEAD_REGION_KEYS:
                setattr(self, attr, None)      # staged privately; see above
                continue
            off = self.weight_defs[off_key]
            sz = self.weight_defs[sz_key]
            raw = self.weight_bin[off : off + sz]
            addr = self.allocate_params_dram(sz)
            self.dma_write(DMA_DEVICE_H2C, addr, raw, sz)
            setattr(self, attr, addr)

        self._load_rope_host()
        print(f"  Total weight DRAM: {self.get_params_dram_usage()/(1024*1024):.1f} MB")
        print("Tokenizer loaded.")

    def tensor_init(self) -> None:
        """Initialize hardware DRAM for Gemma4 E2B model.

        Unique KV slots are packed using their owning layer's actual head
        dimension. Sliding-attention rows therefore use 256 elements and
        global-attention rows use 512 elements, matching unified attention's
        contiguous K/V layout directly.

        ==================================================================
        TENSOR REGION MAP  (0xE1000000 .. 0xFF000000, 480 MiB).
        Time-shared: LM uses it at run time; the vision stage borrows it while
        LM is idle (vision runs first, emits soft tokens, finishes before LM
        prefill). `~` = run-time high-water (2-core VLM example).

          0xE1000000 ┌ LM PERSISTENT (never clobbered by vision) ~120 MiB ┐
                     │  LAYER0_V_DRAM / LAYER0_K_ROPE_DRAM  (KV cache)      │
                     │  ZERO_DRAM_ADDR, IDENTITY_DRAM_ADDR (128x128 eye)   │
                     │  FLASH_BIAS_FULL / FLASH_BIAS_SLIDING               │
                     │  PENALTY_BIAS, PER_LAYER_EMBED, PER_LAYER_INPUTS    │
         ~0xE8682000 ├ _scratch_dram_base  (vision resets its cursor here) ┤
                     │  Below = persistent, above = disposable scratch.    │
                     │                                                     │
                     │  LM view (allocate_tensor_dram, grows up):          │
                     │    FLASH_Q/K/V, INPUT, Q/K(+NORM), FLASH_OUTPUT,    │
                     │    FLASH_SCRATCH (V.T+scores+scaled_q), MLP_GATE/   │
                     │    UP/MULT/DOWN, LOGITS, per-layer-inject scratch   │
                     │    (high-water < 0xFF000000; asserted)              │
                     │                                                     │
                     │  Vision view (vision_tensor_init, same base):       │
                     │    IO_A/B, NORM_OUT, Q/K/V_DRAM, Q/K_NORM, ATTN,   │
                     │    MLP_*, FLASH_BIAS, Q/K/V/OUT_HM (head-major),    │
                     │    VIS_ROPE_P_SWAP/COS_TILED/SIN_TILED/ROT (the     │
                     │      *vision* rope tables — per-run, NOT params),   │
                     │    pooler (EMBED/POOL/HIDDEN_T), + per-engine attn  │
                     │      scratch VIS_FLASH_SCRATCH_PER_ENGINE[i]        │
         ~0xF61EE000 │    ~ vision scratch high-water                      │
                     │      ........... free gap ...........               │
         ~0xFA881180 ├ VISION WEIGHTS (vision_weight_init, top-placed) ~78MiB
                     │    16 layers x (norms + q/k/v/o/gate/up/down IF4)   │
                     │    + patch_proj, embed_proj, gammas.  Placed flush  │
                     │    against the arena top so scratch can't reach it. │
          0xFF000000 └ VISION_ISA_BASE (program region begins) ───────────┘

        MULTI-CORE: the map above does not move -- not one model address changes
        with the engine count.
        Core 0's tensor-arena usage is IDENTICAL to single-core, because
        every per-engine buffer moved out: workers' attention scratch now comes
        from each engine's private tensor window in the low 2 GB (see
        self.mc_arena), not aliased onto "dead" tensor regions. So the scratch high-water
        no longer grows with engine count, and the arena TOP is VISION_ISA_BASE
        at every engine count. Vision weights stay top-placed against it.
        ==================================================================
        """
        # KV state follows the full decode context. Token-major workspaces only
        # need the largest prefill request; decode reuses them for one token.
        activation_seq_len = max(self.max_prefill_seq_len, 1)
        activation_q_seq_len = activation_seq_len * self.num_q_heads
        # Attention buffers are sized per role rather than as one square of the
        # larger of prefill*group_size and MAX_CONTEXT_SIZE, which at an 8192
        # context would need 2 x 128 MiB of bias planes plus a 128 MiB score
        # plane -- more than the whole 480 MiB tensor arena.
        self._attn_sizes = self._attention_buffer_sizes()
        attention_rows_aligned = self._attn_sizes["rows"]

        # Build compact KV slot map: only layers that own KV state get a slot.
        # KV-shared layers point at their reference layer's slot, so L15-34 do not
        # consume cache space (saves ~40 MB at MAX_CONTEXT_SIZE=1024).
        non_shared_layers = [l for l in range(self.LAYER_SIZE) if l not in self._kv_shared_map]
        self._kv_slot_for_layer = {}
        self._kv_offset_for_layer = {}
        self._kv_row_bytes_for_layer = {}
        _kv_offset = 0
        for slot, l in enumerate(non_shared_layers):
            self._kv_slot_for_layer[l] = slot
            _head_dim, _, _ = self._get_layer_attention_dims(l)
            _row_bytes = _head_dim * self.bytes_per_element
            self._kv_offset_for_layer[l] = _kv_offset
            self._kv_row_bytes_for_layer[l] = _row_bytes
            # One [MAX_CONTEXT_SIZE, head_dim] block per KV head, head-major,
            # so attention reads one head's rows contiguously
            # (_kv_head_stride: block-to-block distance).
            _kv_offset += self.num_kv_heads * self.MAX_CONTEXT_SIZE * _row_bytes
        for shared_l, ref_l in self._kv_shared_map.items():
            self._kv_slot_for_layer[shared_l] = self._kv_slot_for_layer[ref_l]
            self._kv_offset_for_layer[shared_l] = self._kv_offset_for_layer[ref_l]
            self._kv_row_bytes_for_layer[shared_l] = self._kv_row_bytes_for_layer[ref_l]
            _shared_dim, _, _ = self._get_layer_attention_dims(shared_l)
            if _shared_dim * self.bytes_per_element != self._kv_row_bytes_for_layer[ref_l]:
                raise ValueError(
                    f"KV-shared layer {shared_l} head_dim={_shared_dim} does not match "
                    f"reference layer {ref_l} row size")
        self._num_kv_slots = len(non_shared_layers)
        self._kv_cache_bytes = _kv_offset
        self._kv_head_stride_for_layer = {
            l: self.MAX_CONTEXT_SIZE * self._kv_row_bytes_for_layer[l]
            for l in self._kv_row_bytes_for_layer}
        _uniform_bytes = self._num_kv_slots * self.MAX_CONTEXT_SIZE * self.k_size
        _compact_saved = 2 * (_uniform_bytes - self._kv_cache_bytes)
        print(
            f"KV cache: {self._num_kv_slots} unique compact slots "
            f"({self._kv_cache_bytes * 2 / (1024*1024):.1f} MB K+V, "
            f"saved {_compact_saved / (1024*1024):.1f} MB vs padded slots)")
        # ================= PERSISTENT tensors =================
        # Allocated once at the bottom of the tensor region and NEVER overwritten
        # by the vision stage (which now resets only to self._scratch_dram_base).
        # These must stay intact across vision -> prefill -> decode: KV cache,
        # constants, attention bias, and per-layer injection inputs.
        pli_elements = activation_seq_len * self.LAYER_SIZE * self.per_layer_input_dim
        # KV cache (reused throughout prefill + decode). Under the tiled map it
        # comes from the windows' shared pool, not the 480 MiB tensor arena: at
        # an 8192 context E4B's cache is 2 x 224 MiB, which would leave the
        # arena no room, while every window tail has hundreds of MiB free.
        if getattr(self, "_tiled_map", False):
            self.LAYER0_V_DRAM = self.mc_arena.alloc_shared(self._kv_cache_bytes, "kv cache V")
            self.LAYER0_K_ROPE_DRAM = self.mc_arena.alloc_shared(self._kv_cache_bytes, "kv cache K")
        else:
            self.LAYER0_V_DRAM = self.allocate_tensor_dram(self._kv_cache_bytes)
            self.LAYER0_K_ROPE_DRAM = self.allocate_tensor_dram(self._kv_cache_bytes)
        zero_pad = torch.zeros(self._kv_cache_bytes // self.bytes_per_element, dtype=torch.bfloat16)
        self.dma_to_accelerator_memory(self.LAYER0_V_DRAM, zero_pad)
        self.dma_to_accelerator_memory(self.LAYER0_K_ROPE_DRAM, zero_pad)
        # Constant zero tensor + identity matrix (read by many ops).
        zero_add = torch.zeros(activation_seq_len * self.head_dim * self.bytes_per_element, dtype=torch.bfloat16)
        self.ZERO_DRAM_ADDR = self.allocate_tensor_dram(activation_seq_len * self.head_dim * self.bytes_per_element)
        self.dma_to_accelerator_memory(self.ZERO_DRAM_ADDR, zero_add)
        self.IDENTITY_DRAM_ADDR = self.allocate_tensor_dram(UE_VECTOR_SIZE * UE_VECTOR_SIZE * self.bytes_per_element)
        self.dma_to_accelerator_memory(self.IDENTITY_DRAM_ADDR, torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16))
        # Two full-matrix bias buffers, reused across every decode token:
        # full-attention layers attend to the whole causal window, sliding
        # layers to `sliding_window`. compile_* pick the right address per layer;
        # run_prefill / run_decoder upload both.
        self.LAYER0_FLASH_BIAS_FULL_DRAM = self.allocate_tensor_dram(self._attn_sizes["bias"] * self.bytes_per_element)
        self.LAYER0_FLASH_BIAS_SLIDING_DRAM = self.allocate_tensor_dram(self._attn_sizes["bias"] * self.bytes_per_element)
        # Backwards-compat alias (older callers use the singular name).
        self.LAYER0_FLASH_BIAS_DRAM = self.LAYER0_FLASH_BIAS_FULL_DRAM
        # Reserved streaming LM-head penalty bias.
        self.PENALTY_BIAS_DRAM = self.allocate_tensor_dram(1 * self.EMBEDDING_ELEMENTS * self.bytes_per_element)
        # Per-layer injection: host uploads token-indexed embed rows; FPGA fills
        # PER_LAYER_INPUTS_DRAM ([token, layer, dim]) in prefill, read by the
        # injection blocks every decode token.
        self.PER_LAYER_EMBED_DRAM = self.allocate_tensor_dram(pli_elements * self.bytes_per_element)
        self.PER_LAYER_INPUTS_DRAM = self.allocate_tensor_dram(pli_elements * self.bytes_per_element)

        # Persistent region ends here; everything below is reusable scratch that
        # the vision stage (and each LM op) may freely overwrite.
        self._scratch_dram_base = self.get_tensor_dram_addr()
        _persistent_bytes = self._scratch_dram_base - self._tensor_dram_base

        # ================= SCRATCH tensors =================
        # Transient per-op / per-stage buffers. Sized for the larger of prefill
        # (seq_len*group_size rows) and decode (group_size rows).
        self.LAYER0_FLASH_Q_DRAM = self.allocate_tensor_dram(attention_rows_aligned * self.head_dim * self.bytes_per_element)
        self.LAYER0_FLASH_K_DRAM = self.allocate_tensor_dram(attention_rows_aligned * self.head_dim * self.bytes_per_element)
        # V rows hold every KV head: [seq, num_kv_heads * head_dim].
        self.LAYER0_FLASH_V_DRAM = self.allocate_tensor_dram(activation_seq_len * self.k_size)
        attention_zero_pad = torch.zeros(
            attention_rows_aligned * self.head_dim,
            dtype=torch.bfloat16)
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_Q_DRAM, attention_zero_pad)
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_K_DRAM, attention_zero_pad)
        self.dma_to_accelerator_memory(
            self.LAYER0_FLASH_V_DRAM,
            torch.zeros(activation_seq_len * self.k_size // self.bytes_per_element,
                        dtype=torch.bfloat16))
        # Layer intermediate tensors:
        self.LAYER0_INPUT_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.LAYER0_PRE_NORM_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.LAYER0_Q_DRAM = self.allocate_tensor_dram(activation_q_seq_len * self.head_dim * self.bytes_per_element)
        self.LAYER0_K_DRAM = self.allocate_tensor_dram(activation_seq_len * self.k_size)
        self.LAYER0_K_NORM_DRAM = self.allocate_tensor_dram(activation_seq_len * self.k_size)
        self.LAYER0_Q_NORM_DRAM = self.allocate_tensor_dram(activation_q_seq_len * self.head_dim * self.bytes_per_element)
        self.LAYER0_FLASH_OUTPUT_DRAM = self.allocate_tensor_dram(attention_rows_aligned * self.head_dim * self.bytes_per_element)
        # Core 0's attention scratch; see _attention_buffer_sizes for the layout.
        self.LAYER0_FLASH_SCRATCH_DRAM = self.allocate_tensor_dram(
            self._attn_sizes["scratch"] * self.bytes_per_element)
        self.LAYER0_ATTN_PROJ_OUTPUT_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.LAYER0_POST_ATTN_NORM_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.LAYER0_POST_ATTN_RESIDUAL_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.LAYER0_PRE_MLP_NORM_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        mlp_max = max(self.mlp_elements, self.mlp_elements_wide)
        self.LAYER0_MLP_GATE_DRAM = self.allocate_tensor_dram(activation_seq_len * mlp_max * 2)
        self.LAYER0_MLP_UP_DRAM = self.allocate_tensor_dram(activation_seq_len * mlp_max * 2)
        self.LAYER0_MLP_MULT_DRAM = self.allocate_tensor_dram(activation_seq_len * mlp_max * 2)
        self.LAYER0_MLP_DOWN_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.LAYER0_POST_MLP_NORM_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.LAYER0_OUTPUT_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * 2)
        self.OUTPUT_NORM_DRAM = self.allocate_tensor_dram(1 * self.vector_length * self.bytes_per_element)
        self.LOGITS_DRAM = self.allocate_tensor_dram(1 * self.EMBEDDING_ELEMENTS * self.bytes_per_element)
        # Per-layer injection intermediates (scratch).
        self.PER_LAYER_MODEL_PROJ_OUTPUT_DRAM = self.allocate_tensor_dram(pli_elements * self.bytes_per_element)
        self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM = self.allocate_tensor_dram(activation_seq_len * self.per_layer_input_dim * self.bytes_per_element)
        self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM = self.allocate_tensor_dram(activation_seq_len * self.vector_length * self.bytes_per_element)

        # The tensor arena's ceiling: the vision ISA under the model map, the
        # end of the carved extent under the tiled map (where the vision ISA is
        # in a window and says nothing about this arena).
        _tensor_ceiling = (self.TENSOR_LIMIT if getattr(self, "_tiled_map", False)
                           else self.VISION_ISA_BASE)
        if self.get_tensor_dram_addr() > _tensor_ceiling:
            raise RuntimeError(
                f"LM tensor region overflow: end=0x{self.get_tensor_dram_addr():X} > "
                f"0x{_tensor_ceiling:X}")
        print(f"    Tensor DRAM: persistent {_persistent_bytes/(1024*1024):.1f} MB @ "
              f"0x{self._tensor_dram_base:X}, scratch base 0x{self._scratch_dram_base:X}, "
              f"total high-water {self.get_tensor_dram_usage()/(1024*1024):.1f} MB")

    def _attention_buffer_sizes(self) -> dict:
        """Element counts of the shared attention buffers, per role.

        ``rows``: rows of head_dim in FLASH_Q / FLASH_K / FLASH_OUTPUT. Prefill
        keeps every group head's Q there, token-major and then head-major
        (seq * group_size rows); decode needs group_size rows.

        ``bias``: each of the two bias planes. The core reads the bias at the
        LIVE row stride: prefill uploads [P, P] (P = align64(prefill length)),
        a later prefill chunk [P, S] and decode [group_size, S]
        (S = align64(context)).

        ``scratch``: core 0's unified_attention_core scratch, V^T [HD, A] +
        scores [A, A] + scaled_q [batch, HD] at the static aligned length A the
        core is emitted with. Prefill emits it per head with A = P; a later
        chunk with A = S and no scaled_q, so V^T [HD, S] + scores [P, S].
        Single-core decode emits it with A = S, so it needs the square score
        plane; multi-core decode inlines the core and uses V^T [HD, S] + scores
        [group_size, S] only.

        ``engine_scratch``: what each prefill engine needs of that (the worker
        engines' private copies).
        """
        hd = self.head_dim
        p_al = ((max(self.max_prefill_seq_len, 1) + 63) // 64) * 64
        s_al = ((self.MAX_CONTEXT_SIZE + 63) // 64) * 64
        rows = ((min(self.max_prefill_seq_len, self.MAX_CONTEXT_SIZE)
                 * self.num_q_heads + 63) // 64) * 64
        chunked = self.MAX_CONTEXT_SIZE > self.max_prefill_seq_len
        bias = max(p_al * p_al, self.group_size * s_al,
                   p_al * s_al if chunked else 0)
        prefill_scratch = max(hd * p_al + p_al * p_al + p_al * hd,
                              hd * s_al + p_al * s_al if chunked else 0)
        if self.multi_core > 1:
            decode_scratch = hd * s_al + self.group_size * s_al
        else:
            decode_scratch = hd * s_al + s_al * s_al + self.group_size * hd
        return {"rows": max(rows, self.num_q_heads), "bias": bias,
                "scratch": max(prefill_scratch, decode_scratch),
                "engine_scratch": prefill_scratch}

    # Per-layer dim resolution for Gemma4's heterogeneous stack. Two independent
    # axes → 4 layer buckets. Values below are for the current config (35 layers,
    # full_attention_layers={4,9,14,19,24,29,34}, double_wide_mlp_first_layer=15,
    # group_size=8, partial_rotary_factor_global=0.25):
    #
    #   attention type (every 5th layer is full/global, rest sliding-window):
    #     full    : head_dim=512, q_size=4096, k_size=512, rope_N=128 (partial)
    #     sliding : head_dim=256, q_size=2048, k_size=256, rope_N=256 (full)
    #   MLP width (doubles from layer 15 onward, the KV-shared layers):
    #     layer <15 : mlp=6144        layer >=15 : mlp=12288
    #
    #   layers 0-3,5-8,10-13         -> (256,2048,256) rope 256 mlp 6144
    #   layers 4,9,14                -> (512,4096,512) rope 128 mlp 6144
    #   layers 15-18,20-23,25-28,30-33 -> (256,2048,256) rope 256 mlp 12288
    #   layers 19,24,29,34           -> (512,4096,512) rope 128 mlp 12288
    def _get_layer_attention_dims(self, layer_idx: int) -> tuple[int, int, int]:
        """Return (cur_head_dim, cur_q_size, cur_k_size) for a given layer index.

        cur_q_size / cur_k_size are the ELEMENTS of one token's Q / K row over
        all heads: num_q_heads x head_dim and num_kv_heads x head_dim."""
        if layer_idx in self._full_attention_layers:
            cur_head_dim = self.head_dim  # 512
        else:
            cur_head_dim = self.head_dim_sliding  # 256
        cur_q_size = cur_head_dim * self.num_q_heads   # E2B: 4096 / 2048
        cur_k_size = cur_head_dim * self.num_kv_heads  # E2B: 512 / 256
        return cur_head_dim, cur_q_size, cur_k_size

    def _get_rope_dims(self, layer_idx: int) -> int:
        """Return the number of dims to apply RoPE on for a given layer.
        Sliding layers: full rotation on head_dim_sliding=256, so N=256.
        Full attention layers: partial rotation, only first 128 dims of head_dim=512, so N=128."""
        if layer_idx in self._full_attention_layers:
            partial_rotary_factor = self._cfg["special"]["rope"]["partial_rotary_factor_global"]
            return int(self.head_dim * partial_rotary_factor)  # 128
        else:
            return self.head_dim_sliding  # 256

    def _get_mlp_elements(self, layer_idx: int) -> int:
        """Return MLP intermediate size for a given layer (wide for KV-shared layers)."""
        if layer_idx >= self._double_wide_mlp_first:
            return self.mlp_elements_wide
        return self.mlp_elements

    def _emit_gqa_duplicate_pbi(self, src_dram_base: int, dst_dram_base: int,
                                cur_head_dim: int, template_seq_len: int,
                                gpr_seq_len: int, sram_addr: int = 0x10000,
                                src_row_bytes: int = None) -> None:
        """§4.4 PBI hardware loop replacing the static per-token GQA replication.
        Per token (outer loop, runtime trip count = gpr_seq_len) read its one
        cur_head_dim row from the KV cache (src stride src_row_bytes, default one
        head; test.py passes k_size) into a fixed SRAM slot, then scatter
        group_size contiguous copies into the flat FLASH buffer via a pbi
        write-pointer that auto-advances one head per call. SRAM-safe (one row
        resident). Output layout: FLASH row (i*group_size + g)."""
        bpe = self.bytes_per_element
        row_bytes = cur_head_dim * bpe          # dst scatter stride (= one head)
        src_stride = src_row_bytes if src_row_bytes is not None else row_bytes
        _, sram_words = self.sram_address_to_uram_address(sram_addr)
        ptr = self.alloc_inst_ptr()
        self.generate_instruction_pbi_init(
            dram_shared_addr=dst_dram_base, dma_length=row_bytes,
            output_size=0, uram_length=0,
            uram_a_start_addr=sram_words, uram_b_start_addr=sram_words,
            uram_wb_addr=0, uram_dst_addr=0, fmax_context_addr=0,
            inst_pointer_idx=ptr)
        t_reg = self.alloc_isa_reg()
        self.generate_instruction_add_set(t_reg, 0)
        self.loop_start(loop_cnt=template_seq_len, gpr_loop_cnt=gpr_seq_len)
        self.generate_instruction_reg_mul_imm(
            self.TMP_REG, t_reg, ue_35bit_addr_shifter(src_stride))
        self.generate_instruction_add_imm(
            self.TMP_REG, ue_35bit_addr_shifter(src_dram_base), self.TMP_REG)
        self.accelerator_memory_to_sram(
            accelerator_dram_address=0, sram_address=sram_addr,
            element_size=cur_head_dim, general_reg_src=self.TMP_REG)
        self.loop_start(self.group_size)
        self.sram_to_accelerator_memory(
            sram_address=0, accelerator_dram_address=row_bytes,
            element_size=cur_head_dim, inst_pointer_idx=ptr,
            memcpy_length_bytes=0)
        self.loop_end()
        self.generate_instruction_add_inc(t_reg)
        self.loop_end()
        self.release_isa_reg()       # t_reg
        self.release_inst_ptr(ptr)

    def _emit_strided_copy_pbi(self, src_base: int, dst_base: int, copy_elems: int,
                               src_row_bytes: int, dst_row_bytes: int,
                               n_template: int, gpr_loop: int,
                               sram_addr: int = 0x10000, ue=None,
                               dst_off_reg: int | None = None) -> None:
        """§4.4 PBI hardware loop: for n_template rows (runtime trip count =
        gpr_loop) copy copy_elems bf16 from src to dst, advancing the source DRAM
        addr by src_row_bytes and the dest by dst_row_bytes each iteration (both
        register-computed → arbitrary strides). Used for the partial-rotary
        gather/scatter and the non-rotated-dim pass-through.

        ``ue``: the engine to emit on (default the master). A worker engine has
        no model-level TMP_REG, so it gets one of its own for the loop."""
        ue = self if ue is None else ue
        own_tmp = ue is not self
        tmp = ue.alloc_isa_reg() if own_tmp else self.TMP_REG
        i_reg = ue.alloc_isa_reg()
        ue.generate_instruction_add_set(i_reg, 0)
        ue.loop_start(loop_cnt=n_template, gpr_loop_cnt=gpr_loop)
        ue.generate_instruction_reg_mul_imm(
            tmp, i_reg, ue_35bit_addr_shifter(src_row_bytes))
        ue.generate_instruction_add_imm(
            tmp, ue_35bit_addr_shifter(src_base), tmp)
        ue.accelerator_memory_to_sram(
            accelerator_dram_address=0, sram_address=sram_addr,
            element_size=copy_elems, general_reg_src=tmp)
        ue.generate_instruction_reg_mul_imm(
            tmp, i_reg, ue_35bit_addr_shifter(dst_row_bytes))
        ue.generate_instruction_add_imm(
            tmp, ue_35bit_addr_shifter(dst_base), tmp)
        if dst_off_reg is not None:     # runtime destination offset (words), e.g. a cache row
            ue.generate_instruction_add_reg(tmp, tmp, dst_off_reg)
        ue.sram_to_accelerator_memory(
            sram_address=sram_addr, accelerator_dram_address=0,
            element_size=copy_elems, general_reg_src=tmp)
        ue.generate_instruction_add_inc(i_reg)
        ue.loop_end()
        ue.release_isa_reg()       # i_reg
        if own_tmp:
            ue.release_isa_reg()   # tmp

    def _stage_prefill_private_state(self, prefill_scheduler, layer_size: int):
        """Stage every per-engine buffer the LM programs bake addresses of.

        The private weight slices (both phases), the K-sliced down, the MLP
        lanes and the per-engine prefill attention scratch. All of it is
        allocated deterministically and cached, so a run that REUSES a stored
        program image (--bin-reuse) must still call this -- in the same order
        as a compile -- to put the weights where that image expects them.
        Returns (mlp_shards, down_k_shards, mlp_lanes), Nones single-engine.
        """
        mlp_shards = down_k_shards = mlp_lanes = None
        if prefill_scheduler is not None and self._tiled_map:
            mlp_shards = self._ensure_decode_qkv_shards(prefill_scheduler, layer_size)
            down_k_shards = self._ensure_prefill_down_k_shards(
                prefill_scheduler, layer_size)
            mlp_lanes = self._ensure_prefill_mlp_lane_buffers()
            self._st_prepare()      # Strassen lanes: sum buffers, scratch, trees (no-op when off)

        # Multi-core attention shards the group heads across engines; each engine
        # needs PRIVATE flash scratch. Carve one slot per engine out of the big
        # LAYER0_FLASH_SCRATCH_DRAM arena (sized for per_head_rows=max, head_dim
        # max). register_per_engine_addrs is idempotent across recompiles.
        if prefill_scheduler is not None:
            # unified_attention_core needs THREE scratch buffers (V^T + score +
            # scaled_q), NOT the two the flash kernel's attn_scratch_bytes sizes.
            # Match the core's own layout (see _attention_buffer_sizes, which
            # also covers a chunk's [P, S] score plane). Undersizing overlaps
            # adjacent engines' scaled_q onto the next engine's V^T and corrupts
            # the worker heads.
            _attn_scr_stride = (self._attention_buffer_sizes()["engine_scratch"]
                                * self.bytes_per_element)
            _n_eng = prefill_scheduler.num_engines
            # Workers take their scratch from their PRIVATE TENSOR window in
            # self.mc_arena (low 2 GB); core 0 keeps its LAYER0_FLASH_SCRATCH_DRAM
            # buffer in the tensor arena. Previously every engine strided into
            # that one buffer, so N engines walked straight through the tensors
            # that follow it -- guarded only by an assert. The arena's cursor is
            # shared with the vision scratch allocated earlier in the run, so
            # the two stages cannot be handed the same address.
            # Allocated once: chunked prefill compiles once per chunk, and a
            # fresh allocation per compile would walk the private cursor
            # through the window.
            _scr_addrs = getattr(self, "_prefill_attn_scr_addrs", None)
            if _scr_addrs is None or len(_scr_addrs) != _n_eng:
                _scr_addrs = [self.LAYER0_FLASH_SCRATCH_DRAM] + [
                    self.mc_arena.alloc_tensor(e, _attn_scr_stride, "prefill attn scratch")
                    for e in range(1, _n_eng)]
                self._prefill_attn_scr_addrs = _scr_addrs
            print(f"[prefill attn scratch] core0=0x{self.LAYER0_FLASH_SCRATCH_DRAM:X} "
                  f"(tensor arena) workers="
                  f"{', '.join(f'0x{a:X}' for a in _scr_addrs[1:])} "
                  f"used=0x{_attn_scr_stride:X} engines={_n_eng}")
            # Core 0's own buffer must still hold one engine's worth.
            assert (self.LAYER0_FLASH_SCRATCH_DRAM + _attn_scr_stride
                    <= self.LAYER0_ATTN_PROJ_OUTPUT_DRAM), (
                f"prefill core0 attn scratch overruns FLASH_SCRATCH: "
                f"0x{_attn_scr_stride:X} from 0x{self.LAYER0_FLASH_SCRATCH_DRAM:X} > "
                f"next tensor 0x{self.LAYER0_ATTN_PROJ_OUTPUT_DRAM:X}")
            prefill_scheduler.register_per_engine_addrs(
                "prefill_attn_scratch", _scr_addrs)

        return mlp_shards, down_k_shards, mlp_lanes

    def compile_prefill(self, seq_len: int, layer_size: int | None = None, profile: bool = False,
                        pos_offset: int = 0) -> tuple[None, int]:
        """Emit one runtime-length prefill program into the capture buffer.

        ``seq_len`` is the current prompt length used for dynamic-core defaults
        and FLOP accounting. Runtime GPRs still supply the live row counts, so
        the captured program serves every prompt up to ``prefill_max_seq_len``.
        Only the non-dynamic per-layer preparation projection is emitted at the
        configured maximum length.

        ``profile``: mirror compile_decoder — emit a HALT at each per-layer phase
        boundary and record the resume address (the next instruction), so
        run_gemma4_profile can time each phase's HW latency. Checkpoints are
        placed only at UNCONDITIONAL points (never inside a loop_start/loop_end
        or a per-layer kv-shared branch), so every layer contributes one sample
        per phase. Stored in self._prefill_checkpoints (empty when not profiling).
        A profile-compiled prefill can only be run segment-by-segment (each HALT
        stops the FPGA), never in one shot.

        ``pos_offset``: chunked prefill. The program processes prompt positions
        [pos_offset, pos_offset + seq_len): RoPE rows and the K/V cache writes
        start at row pos_offset, and attention reads the whole cache prefix
        [0, pos_offset + seq_len) that earlier chunks wrote.

        RUNTIME POSITION: when compile_gemma4 provides _prefill_pos_regs (one
        register per engine) the position is not baked: every RoPE row and K/V
        cache write is computed from that register, and the live attention
        length comes from gpr_aligned_seq_len / _prefill_aligned_regs, all
        primed per run (run_prefill). One program then serves every position
        -- every chunk and every turn of a conversation -- for its row count
        (``seq_len``, rows past the real prompt are padding).
        """
        layer_size = self.LAYER_SIZE if layer_size is None else int(layer_size)
        seq_len = int(seq_len)
        pos_offset = int(pos_offset)
        if pos_offset < 0 or pos_offset + seq_len > self.MAX_CONTEXT_SIZE:
            raise ValueError(
                f"prefill chunk [{pos_offset}, {pos_offset + seq_len}) is outside "
                f"max_context_size {self.MAX_CONTEXT_SIZE}")
        template_seq_len = int(self._cfg["model"].get(
            "prefill_max_seq_len", self.max_prefill_seq_len))
        pos_regs = getattr(self, "_prefill_pos_regs", None)       # [engine 0, worker 1, ...]
        aligned_regs = getattr(self, "_prefill_aligned_regs", None)
        rt_pos = pos_regs is not None
        P_lit = 0 if rt_pos else pos_offset       # what is still baked into addresses
        sh = ue_35bit_addr_shifter

        def _pos_times(ue, pos_reg, row_bytes: int, base: int = 0) -> int:
            """A fresh register = base + P * row_bytes (words); the caller releases it."""
            r = ue.alloc_isa_reg()
            if pos_reg is None:
                ue.generate_instruction_add_set(r, sh(base + P_lit * row_bytes))
            else:
                ue.generate_instruction_reg_mul_imm(r, pos_reg, sh(row_bytes))
                if base:
                    ue.generate_instruction_add_imm(r, sh(base), r)
            return r
        self.seq_len = seq_len
        q_seq_len = seq_len * self.num_q_heads
        aligned_seq_len = ((q_seq_len + 63) // 64) * 64
        self._set_silent(True)
        total_flops = 0
        self._loud(f"  Emitting dynamic prefill: {layer_size} layers, accounting_seq={seq_len}, attention=unified-inline"
                        + (" (+profile checkpoints)" if profile else ""))
        checkpoints: list[list] = []
        last_checkpoint_flops = 0
        def _checkpoint(name: str) -> None:
            nonlocal last_checkpoint_flops
            if not profile:
                return
            self.generate_instruction_halt()
            resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
            phase_flops = int(total_flops - last_checkpoint_flops)
            checkpoints.append([name, f"0x{resume:X}", phase_flops])
            last_checkpoint_flops = int(total_flops)
        def _projection_core(**kwargs) -> int:
            """Dynamic quantized projection selected for the whole prefill stage."""
            kwargs.setdefault("gpr_M_reg", self.gpr_seq_len)
            if self.prefill_kernel == "matmatmul":
                kwargs.setdefault("is_B_quantized", True)
                return self.matmat_mul_core(**kwargs)
            kwargs.pop("is_B_quantized", None)
            return self.quantized_matmat_core(**kwargs)
        prefill_scheduler = getattr(self, "_active_prefill_scheduler", None)
        shard_m_regs = getattr(self, "_prefill_shard_m_regs", None)

        # ONE WEIGHT SETUP FOR BOTH PHASES. Under the tiled map every prefill
        # projection (Q/K/V, O, gate/up, down) reads the private N-slices decode
        # stages -- each engine computes all rows of its own column block --
        # so no weight has a second layout. _ensure_decode_qkv_shards is cached:
        # calling it here moves the staging earlier and compile_decoder reuses it.
        mlp_shards, down_k_shards, mlp_lanes = self._stage_prefill_private_state(
            prefill_scheduler, layer_size)

        def _shard_projection_core(ctx, **kwargs) -> int:
            """Emit one fixed row shard through the two-pass matmatmul core."""
            m_reg = shard_m_regs[ctx.engine_idx]
            ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
            kwargs["gpr_M_reg"] = m_reg
            kwargs.setdefault("is_B_quantized", True)
            return ctx.ue.matmat_mul_core(**kwargs)

        def _col_projection(ctx, sw, a_addr: int, out_addr: int, n_full: int,
                            gelu: bool = False, dense: bool = False) -> int:
            """Emit engine ctx's column block of one projection over ALL rows.

            The weight is the engine's PRIVATE decode slice (sw), so prefill
            reads the same bytes decode does: no second copy, and each engine
            streams only 1/N of the weight. The block lands in the full-width
            output at its column offset, rows n_full elements apart. Engines
            past the slice's cap (narrow K/V) emit nothing and only run the
            round. ``dense``: write the block as its own [rows, cols] matrix at
            out_addr instead (no row stride, so the fast tiled writeback).
            """
            sh = sw.shard_or_none(ctx.engine_idx)
            if sh is None:
                return 0
            ue = ctx.ue
            m_reg = shard_m_regs[ctx.engine_idx]
            ue.generate_instruction_add_set(m_reg, seq_len)
            if dense:
                return ue.matmat_mul_core(
                    M=seq_len, K=sw.K, N=sh.cols, A_DRAM_ADDR=a_addr,
                    B_DRAM_ADDR=sh.weight_addr, OUTPUT_DRAM_ADDR=out_addr,
                    is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=sh.scale_addr,
                    gelu_enable=gelu, gpr_M_reg=m_reg) or 0
            stride_reg = ue.alloc_isa_reg()
            ue.generate_instruction_add_set(stride_reg, n_full)
            flops = ue.matmat_mul_core(
                M=seq_len, K=sw.K, N=sh.cols, A_DRAM_ADDR=a_addr,
                B_DRAM_ADDR=sh.weight_addr,
                OUTPUT_DRAM_ADDR=out_addr + sh.col_offset * self.bytes_per_element,
                is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=sh.scale_addr,
                gelu_enable=gelu, gpr_M_reg=m_reg, gpr_out_row_stride_reg=stride_reg) or 0
            ue.release_isa_reg()
            return flops
        prefill_t0 = time.perf_counter()
        # Strassen: the workers make layer 0's weight sums while engine 0 prepares below.
        self._st_emit_sums(prefill_scheduler, 0, seq_len)

        # Per-layer input preparation (prefill): project each token to all 35 layer slices, then normalize, add its per-layer embedding, and scale. The projection uses template M; the row-wise stages use live seq_len.
        per_layer_dim = self.per_layer_input_dim
        per_layer_rows = seq_len * self.LAYER_SIZE
        # TODO: Fix the non-quantized BF16 dynamic matmul path, then use
        # matmat_mul_core with gpr_M_reg=self.gpr_seq_len here.
        total_flops += self.matmat_mul_core_legacy(
            M=template_seq_len, K=self.vector_length,
            N=self.LAYER_SIZE * per_layer_dim,
            A_DRAM_ADDR=self.LAYER0_INPUT_DRAM,
            B_DRAM_ADDR=self.DRAM_ADDR_PER_LAYER_MODEL_PROJ,
            OUTPUT_DRAM_ADDR=self.PER_LAYER_MODEL_PROJ_OUTPUT_DRAM)
        per_layer_rows_reg = self.alloc_isa_reg()
        self.generate_instruction_reg_mul_imm(per_layer_rows_reg, self.gpr_seq_len, self.LAYER_SIZE)
        total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps,
            M=per_layer_rows, N=per_layer_dim,
            A_DRAM_ADDR=self.PER_LAYER_MODEL_PROJ_OUTPUT_DRAM,
            OUTPUT_DRAM_ADDR=self.PER_LAYER_INPUTS_DRAM,
            GAMMA_DRAM_ADDR=self.DRAM_ADDR_PER_LAYER_PROJ_NORM,
            gpr_M_reg=per_layer_rows_reg)
        total_flops += self.eltwise_core_dram(
            M=per_layer_rows, N=per_layer_dim,
            dram_a=self.PER_LAYER_INPUTS_DRAM,
            dram_b=self.PER_LAYER_EMBED_DRAM,
            dram_out=self.PER_LAYER_INPUTS_DRAM,
            mode=UE_MODE.ELTWISE_ADD,
            gpr_M_reg=per_layer_rows_reg)
        total_flops += self.eltwise_core_dram(
            M=per_layer_rows, N=per_layer_dim,
            dram_a=self.PER_LAYER_INPUTS_DRAM,
            dram_b=None,
            dram_out=self.PER_LAYER_INPUTS_DRAM,
            mode=UE_MODE.MUL_BROADCAST,
            scalar=self._per_layer_input_scale,
            gpr_M_reg=per_layer_rows_reg)
        self.release_isa_reg()
        _checkpoint("per_layer_prepare")

        for layer_idx in range(layer_size):
            if layer_idx > 0 and layer_idx % 10 == 0:
                self._loud(f"    prefill layer {layer_idx}/{layer_size} ({time.perf_counter()-prefill_t0:.1f}s)")
            layer_off = self._layer_dram_off(layer_idx)
            cur_head_dim, cur_q_size, cur_k_size = self._get_layer_attention_dims(layer_idx)
            cur_mlp = self._get_mlp_elements(layer_idx)
            rope_n = self._get_rope_dims(layer_idx)

            # Layer-input source (mirrors compile_decoder): layer 0 reads the
            # uploaded LAYER0_INPUT; layer i>0 reads the previous layer's
            # LAYER0_OUTPUT directly — no seq_len-sized copy. LAYER0_OUTPUT is
            # overwritten only at this layer's final MLP+injection residual,
            # AFTER it is consumed here and as the attention-residual source.
            layer_input_addr = self.LAYER0_INPUT_DRAM if layer_idx == 0 else self.LAYER0_OUTPUT_DRAM
            non_shared = layer_idx not in self._kv_shared_map
            q_fused = False   # set by the tiled projection path (one Q head per engine)
            if prefill_scheduler is None:
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=layer_input_addr,
                                    OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                                                    gpr_M_reg=self.gpr_seq_len)
                total_flops += _projection_core(M=seq_len, K=self.vector_length, N=cur_q_size,
                    A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_Q_DRAM, is_B_quantized=True, data_type=TYPE.IF4,
                    SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE + layer_off, gpr_M_reg=self.gpr_seq_len)
                if non_shared:
                    total_flops += _projection_core(M=seq_len, K=self.vector_length, N=cur_k_size,
                        A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_QUANT + layer_off,
                        OUTPUT_DRAM_ADDR=self.LAYER0_K_DRAM, is_B_quantized=True, data_type=TYPE.IF4,
                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_SCALE + layer_off, gpr_M_reg=self.gpr_seq_len)
                    total_flops += _projection_core(M=seq_len, K=self.vector_length, N=cur_k_size,
                        A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_QUANT + layer_off,
                        OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_V_DRAM, is_B_quantized=True, data_type=TYPE.IF4,
                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_SCALE + layer_off, gpr_M_reg=self.gpr_seq_len)
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len * self.num_q_heads, N=cur_head_dim, A_DRAM_ADDR=self.LAYER0_Q_DRAM,
                                OUTPUT_DRAM_ADDR=self.LAYER0_Q_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off,
                                                gpr_M_reg=self.gpr_q_seq_len)
            elif self._tiled_map:
                # COLUMNS over decode's private slices. The pre-norm and the Q
                # norm are row-independent, so they stay row-sharded around it.
                shard_flops = [0]
                h_pitch = self.vector_length * self.bytes_per_element
                def _emit_pre_norm(ctx):
                    m_reg = shard_m_regs[ctx.engine_idx]
                    ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                    shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(layer_input_addr, h_pitch), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_NORM_DRAM, h_pitch), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                prefill_scheduler.sharded_region(seq_len, _emit_pre_norm)
                # ONE Q HEAD PER ENGINE. With as many engines as query heads,
                # an engine's Q slice is exactly one head, so it writes that
                # head DENSE into its head-major attention slot and normalizes
                # and RoPEs it in place of the master: no strided Q, no master
                # Q RoPE over all heads, and no token-to-head-major permute.
                _q_sw = mlp_shards[("q", layer_idx)]
                q_fused = (int(self.multi_core) == self.num_q_heads
                           and all(_q_sw.shard_or_none(e) is not None
                                   and _q_sw.shard_or_none(e).cols == cur_head_dim
                                   for e in range(self.num_q_heads)))
                bpe_q = self.bytes_per_element
                q_slot_bytes = (((self.max_prefill_seq_len + 63) // 64) * 64
                                * cur_head_dim * bpe_q)
                q_rope_table = (self.DRAM_ADDR_ROPE_GLOBAL if layer_idx in self._rope_global_layers
                                else self.DRAM_ADDR_ROPE_LOCAL)
                q_rope_base = q_rope_table + P_lit * 2 * rope_n * bpe_q
                q_rope_sin = q_rope_base + rope_n * bpe_q
                def _emit_q_head(ctx):
                    # unsafe_ue: RoPE and the strided copies are refused inside a
                    # sharded region by default, but here every engine touches
                    # only its own head's slot and scratch -- nothing another
                    # engine reads or writes in this region.
                    e, ue = ctx.engine_idx, ctx.unsafe_ue
                    m_reg = shard_m_regs[e]
                    slot = self.LAYER0_FLASH_K_DRAM + e * q_slot_bytes
                    # Per-head scratch in the MLP buffers, dead until the MLP.
                    raw = self.LAYER0_MLP_GATE_DRAM + e * q_slot_bytes
                    normed = self.LAYER0_MLP_UP_DRAM + e * q_slot_bytes
                    rot = self.LAYER0_MLP_MULT_DRAM + e * q_slot_bytes
                    shard_flops[0] += _col_projection(
                        ctx, _q_sw, self.LAYER0_PRE_NORM_DRAM, raw, cur_head_dim, dense=True)
                    ue.generate_instruction_add_set(m_reg, seq_len)
                    shard_flops[0] += ue.rms_norm_core_dram(epsilon=self.rms_norm_eps,
                        M=seq_len, N=cur_head_dim, A_DRAM_ADDR=raw, OUTPUT_DRAM_ADDR=normed,
                        GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off,
                        gpr_M_reg=m_reg)
                    head_b, rope_b = cur_head_dim * bpe_q, rope_n * bpe_q
                    # This engine's table row for position P (its own copy of P).
                    q_cos = _pos_times(ue, pos_regs[e] if rt_pos else None,
                                       2 * rope_n * bpe_q, q_rope_table)
                    ue.generate_instruction_add_set(m_reg, seq_len)
                    if rope_n == cur_head_dim:
                        shard_flops[0] += ue.rope_hf_core_dram(
                            M=seq_len, N=rope_n, input_dram_addr=normed, output_dram_addr=slot,
                            cos_dram_addr=q_rope_base, sin_dram_addr=q_rope_sin, gpr_M_reg=m_reg,
                            gpr_cos_addr=q_cos)
                    else:
                        # Partial rotary: rotate the first rope_n dims, pass the rest.
                        self._emit_strided_copy_pbi(normed, raw, rope_n, head_b, rope_b,
                                                    seq_len, m_reg, ue=ue)
                        ue.generate_instruction_add_set(m_reg, seq_len)
                        shard_flops[0] += ue.rope_hf_core_dram(
                            M=seq_len, N=rope_n, input_dram_addr=raw, output_dram_addr=rot,
                            cos_dram_addr=q_rope_base, sin_dram_addr=q_rope_sin, gpr_M_reg=m_reg,
                            gpr_cos_addr=q_cos)
                        ue.generate_instruction_add_set(m_reg, seq_len)
                        self._emit_strided_copy_pbi(rot, slot, rope_n, rope_b, head_b,
                                                    seq_len, m_reg, ue=ue)
                        ue.generate_instruction_add_set(m_reg, seq_len)
                        self._emit_strided_copy_pbi(normed + rope_b, slot + rope_b,
                                                    cur_head_dim - rope_n, head_b, head_b,
                                                    seq_len, m_reg, ue=ue)
                    ue.release_isa_reg()   # q_cos
                qkv_ops = [] if q_fused else [("q", self.LAYER0_Q_DRAM, cur_q_size)]
                if non_shared:
                    qkv_ops += [("k", self.LAYER0_K_DRAM, cur_k_size),
                                ("v", self.LAYER0_FLASH_V_DRAM, cur_k_size)]
                def _emit_qkv(ctx):
                    if q_fused:
                        _emit_q_head(ctx)
                    for op, out_addr, n_full in qkv_ops:
                        shard_flops[0] += _col_projection(
                            ctx, mlp_shards[(op, layer_idx)], self.LAYER0_PRE_NORM_DRAM,
                            out_addr, n_full)
                prefill_scheduler.col_sharded_region(cur_q_size, _emit_qkv)
                def _emit_q_norm(ctx):
                    m_reg = shard_m_regs[ctx.engine_idx]
                    q_rows = ctx.rows * self.num_q_heads
                    ctx.ue.generate_instruction_add_set(m_reg, q_rows)
                    shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=q_rows, N=cur_head_dim, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_Q_DRAM, cur_q_size * self.bytes_per_element), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_Q_NORM_DRAM, cur_q_size * self.bytes_per_element), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                if not q_fused:
                    prefill_scheduler.sharded_region(seq_len, _emit_q_norm)
                total_flops += shard_flops[0]
            else:
                shard_flops = [0]
                def _emit_prefill_projection_shard(ctx):
                    m_reg = shard_m_regs[ctx.engine_idx]
                    ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                    shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(layer_input_addr, self.vector_length * self.bytes_per_element), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_NORM_DRAM, self.vector_length * self.bytes_per_element), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                    shard_flops[0] += _shard_projection_core(ctx, M=ctx.rows, K=self.vector_length, N=cur_q_size, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_NORM_DRAM, self.vector_length * self.bytes_per_element), B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT + layer_off, OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_Q_DRAM, cur_q_size * self.bytes_per_element), is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE + layer_off)
                    if non_shared:
                        shard_flops[0] += _shard_projection_core(ctx, M=ctx.rows, K=self.vector_length, N=cur_k_size, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_NORM_DRAM, self.vector_length * self.bytes_per_element), B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_QUANT + layer_off, OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_K_DRAM, cur_k_size * self.bytes_per_element), is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_SCALE + layer_off)
                        shard_flops[0] += _shard_projection_core(ctx, M=ctx.rows, K=self.vector_length, N=cur_k_size, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_NORM_DRAM, self.vector_length * self.bytes_per_element), B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_QUANT + layer_off, OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_FLASH_V_DRAM, cur_k_size * self.bytes_per_element), is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_SCALE + layer_off)
                    q_rows = ctx.rows * self.num_q_heads
                    ctx.ue.generate_instruction_add_set(m_reg, q_rows)
                    shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=q_rows, N=cur_head_dim, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_Q_DRAM, cur_q_size * self.bytes_per_element), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_Q_NORM_DRAM, cur_q_size * self.bytes_per_element), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                prefill_scheduler.sharded_region(seq_len, _emit_prefill_projection_shard)
                total_flops += shard_flops[0]

            if non_shared:
                # V norm + scatter to KV cache at k_size stride — §4.4 PBI loop
                # (was a per-token Python unroll). rms_norm_core works on a fixed
                # SRAM slot; the per-token read (FLASH_V, cur_k_size stride) and
                # write (KV cache, k_size stride) addrs are register-computed, so
                # the body is emitted once and hardware-looped over gpr_seq_len.
                kv_row_bytes = self._kv_row_bytes_for_layer[layer_idx]
                v_cache_base = (self.LAYER0_V_DRAM + self._kv_offset_for_layer[layer_idx]
                                + P_lit * kv_row_bytes)   # this chunk's first row
                # Runtime position: + P rows, in words (released after the loop).
                v_pos = _pos_times(self, pos_regs[0], kv_row_bytes) if rt_pos else None
                _vi = self.alloc_isa_reg()
                self.generate_instruction_add_set(_vi, 0)
                self.loop_start(loop_cnt=seq_len, gpr_loop_cnt=self.gpr_seq_len)
                # One norm per KV head (V is normalized per head) into that
                # head's cache block.
                for _kvh in range(self.num_kv_heads):
                    self.generate_instruction_reg_mul_imm(self.TMP_REG, _vi, ue_35bit_addr_shifter(cur_k_size * self.bytes_per_element))
                    self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(self.LAYER0_FLASH_V_DRAM + _kvh * cur_head_dim * self.bytes_per_element), self.TMP_REG)
                    self.accelerator_memory_to_sram(accelerator_dram_address=0, sram_address=0x10000, element_size=cur_head_dim, general_reg_src=self.TMP_REG)
                    self.rms_norm_core(0x10000, 0x10000, cur_head_dim, epsilon=self.rms_norm_eps)  # no gamma
                    self.generate_instruction_reg_mul_imm(self.TMP_REG, _vi, ue_35bit_addr_shifter(kv_row_bytes))
                    self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(v_cache_base + _kvh * self._kv_head_stride_for_layer[layer_idx]), self.TMP_REG)
                    if v_pos is not None:
                        self.generate_instruction_add_reg(self.TMP_REG, self.TMP_REG, v_pos)
                    self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=0, element_size=cur_head_dim, general_reg_src=self.TMP_REG)
                self.generate_instruction_add_inc(_vi)
                self.loop_end()
                self.release_isa_reg()  # _vi
                if v_pos is not None:
                    self.release_isa_reg()  # v_pos

            _checkpoint(f"L{layer_idx}_qkv_vproj")

            ROPE_WEIGHT_ADDR = self.DRAM_ADDR_ROPE_GLOBAL if layer_idx in self._rope_global_layers else self.DRAM_ADDR_ROPE_LOCAL

            # §4.4 PBI-loop RoPE + GQA replication (replaces the per-token /
            # per-token×group Python unrolls — the dominant prefill-bin bloat).
            # cos/sin layout (per-token contiguous, sin half follows cos, stride
            # 2*rope_n*bpe) already matches rope_*_pbi. K rope result is built
            # directly in the compact KV cache; Q goes straight to
            # cur_head_dim-contiguous FLASH_Q. Sliding layers are full-rotary
            # (one rope call);
            # global layers are partial-rotary (gather→rope→scatter→copy).
            bpe = self.bytes_per_element
            head_bytes = cur_head_dim * bpe
            rope_bytes = rope_n * bpe
            # One table row (cos | sin halves) per position: start at the chunk's.
            rope_table = ROPE_WEIGHT_ADDR
            ROPE_WEIGHT_ADDR += P_lit * 2 * rope_n * bpe
            sin_addr = ROPE_WEIGHT_ADDR + rope_n * bpe
            # Runtime position (released at the end of the RoPE step): the table
            # row of P, and P cache rows in words for the K writes.
            l_cos = _pos_times(self, pos_regs[0], 2 * rope_n * bpe, rope_table) if rt_pos else None
            l_kv = (_pos_times(self, pos_regs[0], self._kv_row_bytes_for_layer[layer_idx])
                    if rt_pos and non_shared else None)
            q_rows = seq_len * self.num_q_heads
            kv_slot_off = self._kv_offset_for_layer[layer_idx]
            k_cache_base = self.LAYER0_K_ROPE_DRAM + kv_slot_off
            v_cache_base = self.LAYER0_V_DRAM + kv_slot_off
            # RoPE'd K lands at this chunk's rows; attention reads from row 0.
            k_cache_write = k_cache_base + P_lit * self._kv_row_bytes_for_layer[layer_idx]
            tmp_in = self.LAYER0_MLP_GATE_DRAM    # gather/rope scratch (dead during attn,
            tmp_out = self.LAYER0_MLP_UP_DRAM     #  overwritten by the real MLP later)
            if non_shared and self.num_kv_heads > 1:
                # SEVERAL KV HEADS: K is token-major [seq, num_kv*head_dim].
                # Norm per head (rows = seq*num_kv), RoPE all heads token-major
                # (same table row per token), then scatter each head into its
                # own cache block at this chunk's rows.
                nkv = self.num_kv_heads
                kv_rows = self.alloc_isa_reg()
                self.generate_instruction_reg_mul_imm(kv_rows, self.gpr_seq_len, nkv)
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len * nkv, N=cur_head_dim, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                                OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off,
                                gpr_M_reg=kv_rows)
                k_head_stride = self._kv_head_stride_for_layer[layer_idx]
                if rope_n == cur_head_dim:
                    total_flops += self.rope_hf_core_dram_gqa(M=seq_len, group_size=nkv, N=rope_n,
                        input_dram_addr=self.LAYER0_K_NORM_DRAM, output_dram_addr=tmp_out,
                        cos_dram_addr=ROPE_WEIGHT_ADDR, sin_dram_addr=sin_addr, gpr_M_reg=self.gpr_seq_len, gpr_cos_addr=l_cos)
                    for kvh in range(nkv):
                        self._emit_strided_copy_pbi(tmp_out + kvh * head_bytes, k_cache_write + kvh * k_head_stride,
                                                    cur_head_dim, nkv * head_bytes, head_bytes, seq_len, self.gpr_seq_len, dst_off_reg=l_kv)
                else:
                    non_rot = cur_head_dim - rope_n
                    self._emit_strided_copy_pbi(self.LAYER0_K_NORM_DRAM, tmp_in, rope_n, head_bytes, rope_bytes,
                                                seq_len * nkv, kv_rows)
                    total_flops += self.rope_hf_core_dram_gqa(M=seq_len, group_size=nkv, N=rope_n,
                        input_dram_addr=tmp_in, output_dram_addr=tmp_out,
                        cos_dram_addr=ROPE_WEIGHT_ADDR, sin_dram_addr=sin_addr, gpr_M_reg=self.gpr_seq_len, gpr_cos_addr=l_cos)
                    for kvh in range(nkv):
                        self._emit_strided_copy_pbi(tmp_out + kvh * rope_bytes, k_cache_write + kvh * k_head_stride,
                                                    rope_n, nkv * rope_bytes, head_bytes, seq_len, self.gpr_seq_len, dst_off_reg=l_kv)
                        self._emit_strided_copy_pbi(self.LAYER0_K_NORM_DRAM + kvh * head_bytes + rope_bytes,
                                                    k_cache_write + kvh * k_head_stride + rope_bytes,
                                                    non_rot, nkv * head_bytes, head_bytes, seq_len, self.gpr_seq_len, dst_off_reg=l_kv)
                self.release_isa_reg()   # kv_rows
            elif non_shared:
                # K norm (non-shared layers own their KV slot).
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=cur_head_dim, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                                OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off,
                                gpr_M_reg=self.gpr_seq_len)
            k_single = non_shared and self.num_kv_heads == 1
            if rope_n == cur_head_dim:
                # Full rotary: single PBI rope call (input/output contiguous).
                if k_single:
                    k_out = None
                    if l_kv is not None:
                        k_out = self.alloc_isa_reg()
                        self.generate_instruction_add_imm(l_kv, sh(k_cache_write), k_out)
                    total_flops += self.rope_hf_core_dram(M=seq_len, N=rope_n,
                        input_dram_addr=self.LAYER0_K_NORM_DRAM, output_dram_addr=k_cache_write,
                        cos_dram_addr=ROPE_WEIGHT_ADDR, sin_dram_addr=sin_addr, gpr_M_reg=self.gpr_seq_len, gpr_cos_addr=l_cos,
                        gpr_out_addr=k_out)
                    if k_out is not None:
                        self.release_isa_reg()   # k_out
                if not q_fused:
                    total_flops += self.rope_hf_core_dram_gqa(M=seq_len, group_size=self.num_q_heads, N=rope_n,
                        input_dram_addr=self.LAYER0_Q_NORM_DRAM, output_dram_addr=self.LAYER0_FLASH_Q_DRAM,
                        cos_dram_addr=ROPE_WEIGHT_ADDR, sin_dram_addr=sin_addr, gpr_M_reg=self.gpr_seq_len, gpr_cos_addr=l_cos)
            else:
                # Partial rotary: rotate first rope_n dims, copy the rest through.
                non_rot = cur_head_dim - rope_n
                if k_single:
                    self._emit_strided_copy_pbi(self.LAYER0_K_NORM_DRAM, tmp_in, rope_n, head_bytes, rope_bytes, seq_len, self.gpr_seq_len)
                    total_flops += self.rope_hf_core_dram(M=seq_len, N=rope_n, input_dram_addr=tmp_in, output_dram_addr=tmp_out, cos_dram_addr=ROPE_WEIGHT_ADDR, sin_dram_addr=sin_addr, gpr_M_reg=self.gpr_seq_len, gpr_cos_addr=l_cos)
                    self._emit_strided_copy_pbi(tmp_out, k_cache_write, rope_n, rope_bytes, head_bytes, seq_len, self.gpr_seq_len, dst_off_reg=l_kv)
                    self._emit_strided_copy_pbi(self.LAYER0_K_NORM_DRAM + rope_bytes, k_cache_write + rope_bytes, non_rot, head_bytes, head_bytes, seq_len, self.gpr_seq_len, dst_off_reg=l_kv)
                if not q_fused:
                    self._emit_strided_copy_pbi(self.LAYER0_Q_NORM_DRAM, tmp_in, rope_n, head_bytes, rope_bytes, q_rows, self.gpr_q_seq_len)
                    total_flops += self.rope_hf_core_dram_gqa(M=seq_len, group_size=self.num_q_heads, N=rope_n, input_dram_addr=tmp_in, output_dram_addr=tmp_out, cos_dram_addr=ROPE_WEIGHT_ADDR, sin_dram_addr=sin_addr, gpr_M_reg=self.gpr_seq_len, gpr_cos_addr=l_cos)
                    self._emit_strided_copy_pbi(tmp_out, self.LAYER0_FLASH_Q_DRAM, rope_n, rope_bytes, head_bytes, q_rows, self.gpr_q_seq_len)
                    self._emit_strided_copy_pbi(self.LAYER0_Q_NORM_DRAM + rope_bytes, self.LAYER0_FLASH_Q_DRAM + rope_bytes, non_rot, head_bytes, head_bytes, q_rows, self.gpr_q_seq_len)
            if l_kv is not None:
                self.release_isa_reg()   # l_kv
            if l_cos is not None:
                self.release_isa_reg()   # l_cos
            _checkpoint(f"L{layer_idx}_rope")

            # ---- GQA = an outer loop over the group's query heads ----
            # Standard GQA: the group_size query heads all attend the SAME K/V
            # head (num_kv=1), so K/V are read straight from the compact per-layer
            # cache — no duplication. unified_attention_core reads Q and writes OUT
            # as contiguous [batch, head_dim], but the projection/RoPE produce Q
            # token-major (row = token*group + head), so head g's rows are strided.
            # Permute Q to head-major [group, per_head_rows, head_dim] (each head's
            # rows contiguous), run one SDPA per head reusing the shared K/V, then
            # permute the head-major output back to token-major [seq, group*head_dim]
            # for the O projection. Both permutes are runtime-length (gpr_seq_len)
            # strided copies (bf16_permute_dram_core bakes its row count, so it
            # cannot be used on the dynamic-length prefill program).
            #
            # per_head_rows is the compile-time MAX aligned KV length; it (a) sizes
            # the head-major per-head slot and (b) is the static aligned_seq_len the
            # core uses to reserve its SCRATCH sub-buffers (the live length comes
            # from gpr_aligned_seq_len = align64(seq_len) at runtime).
            #
            # FLASH_K (freed by dropping the GQA duplication) holds head-major Q;
            # each head's attention output is written back into the SAME per-head
            # slot — safe because the core copies Q into its scaled-Q scratch before
            # writing OUT — then permuted into FLASH_OUTPUT. FLASH_V still holds the
            # V-projection output, so it is not reused here.
            per_head_rows = ((self.max_prefill_seq_len + 63) // 64) * 64
            qhm_head_bytes = per_head_rows * cur_head_dim * self.bytes_per_element
            # The core receives maximum-capacity static dimensions so its
            # internal scratch partition is safe for any reusable prompt. Live
            # execution dimensions still come exclusively from the GPRs.
            # Live KV length: the cache prefix earlier chunks wrote plus this one.
            attn_aligned_live = ((P_lit + seq_len + 63) // 64) * 64
            # A chunk past the first attends more KV rows than it has queries, so
            # the core's static aligned length becomes the live KV length (the
            # scratch is sized for MAX_CONTEXT_SIZE, see _attention_buffer_sizes).
            # Gemma's scale is 1.0, so the Q pre-scale is skipped there: its
            # scaled_q buffer would sit past a square [aligned, aligned] score
            # plane that a chunk does not otherwise need.
            # (never below the static batch: a continued conversation's first chunk
            # can start at a small P with a KV prefix shorter than max_prefill_seq_len)
            core_aligned = per_head_rows if pos_offset == 0 else max(per_head_rows, attn_aligned_live)
            core_q_pre_scaled = pos_offset > 0
            if rt_pos:
                # The live KV length is P + rows for a runtime P: reserve the whole
                # context (the scratch is sized for it, _attention_buffer_sizes).
                core_aligned = ((self.MAX_CONTEXT_SIZE + 63) // 64) * 64
                core_q_pre_scaled = True
            for g in range(0 if q_fused else self.num_q_heads):   # fused: already head-major
                self._emit_strided_copy_pbi(
                    self.LAYER0_FLASH_Q_DRAM + g * head_bytes,       # token-major head g
                    self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes,   # head-major head g
                    cur_head_dim,
                    self.num_q_heads * head_bytes,                    # token-major row stride
                    head_bytes,                                      # head-major contiguous
                    seq_len, self.gpr_seq_len)
            _checkpoint(f"L{layer_idx}_q_permute")

            # Gemma4 uses scaling=1.0 (no 1/sqrt(d) in attention scores) → q_scale=1.0.
            # Per-layer bias: full-attention layers see the whole causal window,
            # sliding layers only `sliding_window` tokens (run_prefill builds both).
            # Bias is ONE [aligned_kv, aligned_kv] plane shared by every head; the
            # dynamic batch/aligned GPRs limit live rows/cols to seq_len /
            # align64(seq_len).
            bias_addr_layer = (self.LAYER0_FLASH_BIAS_FULL_DRAM
                               if layer_idx in self._full_attention_layers
                               else self.LAYER0_FLASH_BIAS_SLIDING_DRAM)

            def _emit_prefill_head(ue, h, scratch_addr, batch_reg, aligned_reg):
                head_slot = self.LAYER0_FLASH_K_DRAM + h * qhm_head_bytes
                # GQA: query head h reads KV head h // group_size's cache block.
                kv_off = (h // self.group_size) * self._kv_head_stride_for_layer[layer_idx]
                # Static core dimensions reserve max-capacity scratch. Ignore
                # the core's exaggerated return value and account the real live
                # prompt dimensions outside the core.
                ue.unified_attention_core(softmax_epsilon=self.softmax_epsilon,
                    batch=self.max_prefill_seq_len,
                    aligned_seq_len=core_aligned,
                    head_dim=cur_head_dim,
                    Q_DRAM_ADDR=head_slot, K_DRAM_ADDR=k_cache_base + kv_off,
                    V_DRAM_ADDR=v_cache_base + kv_off, BIAS_DRAM_ADDR=bias_addr_layer,
                    OUTPUT_DRAM_ADDR=head_slot, SCRATCH_DRAM_ADDR=scratch_addr,
                    IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                    gpr_batch_reg=batch_reg, gpr_aligned_seq_len_reg=aligned_reg,
                    q_scale=1.0, q_pre_scaled=core_q_pre_scaled)
                return self._dynamic_attention_flops(
                    seq_len, attn_aligned_live, cur_head_dim,
                    q_pre_scaled=core_q_pre_scaled)

            if prefill_scheduler is None:
                # Single core: loop all group heads on the master, reusing the
                # runtime seq/aligned GPRs and the shared scratch.
                for g in range(self.num_q_heads):
                    total_flops += _emit_prefill_head(
                        self, g, self.LAYER0_FLASH_SCRATCH_DRAM,
                        self.gpr_seq_len, self.gpr_aligned_seq_len)
            else:
                # Multi core: shard the group heads across engines; each engine
                # LOOPS its own heads (batch=seq per head — prefill can't stack
                # heads into one batch, that would break batch<=aligned and the
                # [aligned,aligned] score scratch). seq/aligned are compile-time
                # constants (prefill compiles per prompt), so each engine
                # add_sets its own batch/aligned regs — no worker dispatch
                # priming needed. Private per-engine scratch via
                # 'prefill_attn_scratch'. Master permutes Q in / OUT out around
                # the region (workers park at the entry/exit barriers).
                _attn_flops = [0]
                def _emit_prefill_attn_shard(ctx):
                    if not ctx.heads:
                        return            # capped out by max_engines; barrier only
                    b_reg = ctx.ue.alloc_isa_reg()
                    ctx.ue.generate_instruction_add_set(b_reg, seq_len)
                    if rt_pos:      # primed per run: engine 0's dispatch, the workers' launch
                        a_reg = (self.gpr_aligned_seq_len if ctx.engine_idx == 0
                                 else aligned_regs[ctx.engine_idx])
                    else:
                        a_reg = ctx.ue.alloc_isa_reg()
                        ctx.ue.generate_instruction_add_set(a_reg, attn_aligned_live)
                    scr = ctx.scratch("prefill_attn_scratch")
                    for h in range(ctx.head_off, ctx.head_off + ctx.heads):
                        _attn_flops[0] += _emit_prefill_head(ctx.ue, h, scr, b_reg, a_reg)
                    if not rt_pos:
                        ctx.ue.release_isa_reg()
                    ctx.ue.release_isa_reg()
                # max_engines: Gemma4 E2B has eight LM query/KV groups, so on a
                # 9-12 engine board there are fewer heads than engines. The cap
                # runs attention on the first group_size engines and parks the
                # rest at the region's rendezvous -- which is what the barrier
                # sequence does anyway, so the program shape is unchanged. The
                # alternative, falling back to attention on the primary alone,
                # costs 8x on this phase and more than eats the gain the
                # projection and MLP regions get from the extra engines.
                prefill_scheduler.head_sharded_region(
                    self.num_q_heads, per_head_rows, cur_head_dim,
                    _emit_prefill_attn_shard, gqa_ratio=1,
                    max_engines=self.num_q_heads)
                total_flops += _attn_flops[0]
            # Permute the head-major attention output back to token-major for O-proj.
            for g in range(self.num_q_heads):
                self._emit_strided_copy_pbi(
                    self.LAYER0_FLASH_K_DRAM + g * qhm_head_bytes,   # head-major head g
                    self.LAYER0_FLASH_OUTPUT_DRAM + g * head_bytes,  # token-major head g
                    cur_head_dim,
                    head_bytes,                                      # head-major contiguous
                    self.num_q_heads * head_bytes,                    # token-major row stride
                    seq_len, self.gpr_seq_len)
            _checkpoint(f"L{layer_idx}_attention")
            if prefill_scheduler is None:
                total_flops += _projection_core(M=seq_len, K=cur_q_size, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT + layer_off, OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE + layer_off, gpr_M_reg=self.gpr_seq_len)
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_POST_ATTN_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA + layer_off, gpr_M_reg=self.gpr_seq_len)
                self.eltwise_core_dram(M=seq_len, N=self.vector_length, dram_a=layer_input_addr, dram_b=self.LAYER0_POST_ATTN_NORM_DRAM, dram_out=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=self.gpr_seq_len)
                # No o_proj checkpoint: fold O projection into the "mlp" phase so the
                # single-core profile matches the multi-core O+MLP sharded region.
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off, gpr_M_reg=self.gpr_seq_len)
                total_flops += _projection_core(M=seq_len, K=self.vector_length, N=cur_mlp, A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT + layer_off, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM, is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE + layer_off, gelu_enable=True, gpr_M_reg=self.gpr_seq_len)
                total_flops += _projection_core(M=seq_len, K=self.vector_length, N=cur_mlp, A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_QUANT + layer_off, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM, is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_SCALE + layer_off, gpr_M_reg=self.gpr_seq_len)
                self.eltwise_core_dram(M=seq_len, N=cur_mlp, dram_a=self.LAYER0_MLP_GATE_DRAM, dram_b=self.LAYER0_MLP_UP_DRAM, dram_out=self.LAYER0_MLP_MULT_DRAM, mode=UE_MODE.ELTWISE_MUL, gpr_M_reg=self.gpr_seq_len)
                total_flops += _projection_core(M=seq_len, K=cur_mlp, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM, B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT + layer_off, OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM, is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE + layer_off, gpr_M_reg=self.gpr_seq_len)
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=seq_len, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM, OUTPUT_DRAM_ADDR=self.LAYER0_POST_MLP_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA + layer_off, gpr_M_reg=self.gpr_seq_len)
                self.eltwise_core_dram(M=seq_len, N=self.vector_length, dram_a=self.LAYER0_POST_ATTN_RESIDUAL_DRAM, dram_b=self.LAYER0_POST_MLP_NORM_DRAM, dram_out=self.LAYER0_OUTPUT_DRAM, mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=self.gpr_seq_len)
            else:
                # COLUMN-PARALLEL O AND MLP, TILED MAP ONLY: the private
                # N-slices exist only there. Other engine counts keep the
                # M-shard over the shared weights.
                if self._tiled_map:
                    shard_flops = [0]
                    h_pitch = self.vector_length * self.bytes_per_element
                    mlp_pitch = cur_mlp * self.bytes_per_element

                    # COLUMNS: o_proj over decode's private slices. Every engine
                    # reads the whole attention output and writes its block of
                    # the 1536 output columns, so nothing is summed (a K-split
                    # o_proj -- partials over each engine's heads -- was built
                    # once and measured wrong on hardware; this is not that).
                    o_sw = mlp_shards[("o", layer_idx)]
                    def _emit_o_proj(ctx):
                        shard_flops[0] += _col_projection(
                            ctx, o_sw, self.LAYER0_FLASH_OUTPUT_DRAM,
                            self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, self.vector_length)
                    prefill_scheduler.col_sharded_region(self.vector_length, _emit_o_proj)

                    # ROWS. The norms and the residual are row-independent; this
                    # region JOINS because the MLP below reads the whole PRE_MLP_NORM.
                    def _emit_pre_mlp(ctx):
                        m_reg = shard_m_regs[ctx.engine_idx]
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, h_pitch), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_POST_ATTN_NORM_DRAM, h_pitch), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        ctx.ue.eltwise_core_dram(M=ctx.rows, N=self.vector_length, dram_a=ctx.rows_addr(layer_input_addr, h_pitch), dram_b=ctx.rows_addr(self.LAYER0_POST_ATTN_NORM_DRAM, h_pitch), dram_out=ctx.rows_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, h_pitch), mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=m_reg)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, h_pitch), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_MLP_NORM_DRAM, h_pitch), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                    prefill_scheduler.sharded_region(seq_len, _emit_pre_mlp)

                    # COLUMNS. gate/up read their PRIVATE N-shard -- the same bytes
                    # decode uses, which is the whole point of one weight setup --
                    # and every engine runs the FULL M against its own column block.
                    # gelu and the gate*up product are elementwise on those columns,
                    # so the lane never leaves the engine and the region does not
                    # join.
                    gate_sw = mlp_shards[("gate", layer_idx)]
                    up_sw = mlp_shards[("up", layer_idx)]
                    def _emit_mlp_lane(ctx):
                        e = ctx.engine_idx
                        g, u = gate_sw.shard_or_none(e), up_sw.shard_or_none(e)
                        if g is None or u is None:
                            # Not survivable here, unlike decode: the K-shard
                            # below contracts over EVERY engine's lane, so an
                            # engine that emitted no lane leaves the partial it
                            # still contributes reading stale scratch.
                            raise AssertionError(
                                f"gate/up L{layer_idx} has no shard for engine "
                                f"{e}; the tensor-parallel MLP needs all "
                                f"{self.multi_core} lanes")
                        if (g.col_offset, g.cols) != (ctx.col_offset, ctx.cols):
                            raise AssertionError(
                                f"gate L{layer_idx} e{e} shard "
                                f"({g.col_offset}, {g.cols}) disagrees with the "
                                f"region split ({ctx.col_offset}, {ctx.cols}); the "
                                f"down K-lane is derived from the shard, so they "
                                f"must be the same split")
                        m_reg = shard_m_regs[e]
                        g_st = self._st_lane_node("gate", layer_idx, e)
                        u_st = self._st_lane_node("up", layer_idx, e)
                        if g_st is not None and u_st is not None:
                            # Stored as slabs (Strassen switch on): Strassen at
                            # ST_MIN_ROWS+ rows, the slab chain below that.
                            # unsafe_ue: the gathers are refused inside a sharded region
                            # by default, but every engine only writes its own lane and
                            # scratch buffers here (the workers made the sums earlier).
                            shard_flops[0] += self._st_lane_matmul(ctx.unsafe_ue, e, seq_len, g_st, self.LAYER0_PRE_MLP_NORM_DRAM, mlp_lanes["gate"][e], gelu=True, m_reg=m_reg)
                            shard_flops[0] += self._st_lane_matmul(ctx.unsafe_ue, e, seq_len, u_st, self.LAYER0_PRE_MLP_NORM_DRAM, mlp_lanes["up"][e], m_reg=m_reg)
                        else:
                            ctx.ue.generate_instruction_add_set(m_reg, seq_len)
                            shard_flops[0] += ctx.ue.matmat_mul_core(M=seq_len, K=self.vector_length, N=g.cols, A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, B_DRAM_ADDR=g.weight_addr, OUTPUT_DRAM_ADDR=mlp_lanes["gate"][e], is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=g.scale_addr, gelu_enable=True, gpr_M_reg=m_reg)
                            shard_flops[0] += ctx.ue.matmat_mul_core(M=seq_len, K=self.vector_length, N=u.cols, A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM, B_DRAM_ADDR=u.weight_addr, OUTPUT_DRAM_ADDR=mlp_lanes["up"][e], is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=u.scale_addr, gpr_M_reg=m_reg)
                        ctx.ue.generate_instruction_add_set(m_reg, seq_len)
                        ctx.ue.eltwise_core_dram(M=seq_len, N=g.cols, dram_a=mlp_lanes["gate"][e], dram_b=mlp_lanes["up"][e], dram_out=mlp_lanes["mul"][e], mode=UE_MODE.ELTWISE_MUL, gpr_M_reg=m_reg)
                    prefill_scheduler.col_sharded_region(cur_mlp, _emit_mlp_lane, join=False)

                    # K. down contracts over the axis the lane just split, so every
                    # engine produces a PARTIAL full-width [M, vector_length] over
                    # its own lane, and reduce_add sums them. This is the one place
                    # in gemma4 where engine results are combined arithmetically
                    # rather than concatenated by address.
                    down_k = down_k_shards[layer_idx]
                    def _emit_down_partial(ctx):
                        e = ctx.engine_idx
                        d_addr, s_addr = down_k[e]
                        # The staged K-lane is a fixed cur_mlp/ne byte window of
                        # every row. If the region's split disagrees, each
                        # engine contracts the wrong slice of its lane and the
                        # result is finite garbage, not a fault.
                        if ctx.k_cols != cur_mlp // int(self.multi_core):
                            raise AssertionError(
                                f"down L{layer_idx} e{e}: region K slice "
                                f"{ctx.k_cols} disagrees with the staged lane "
                                f"{cur_mlp // int(self.multi_core)}")
                        m_reg = shard_m_regs[e]
                        d_st = self._st_lane_node("down", layer_idx, e)
                        if d_st is not None:
                            shard_flops[0] += self._st_lane_matmul(ctx.unsafe_ue, e, seq_len, d_st, mlp_lanes["mul"][e], mlp_lanes["down"][e], m_reg=m_reg)  # own lane buffers only
                            return
                        ctx.ue.generate_instruction_add_set(m_reg, seq_len)
                        shard_flops[0] += ctx.ue.matmat_mul_core(M=seq_len, K=ctx.k_cols, N=self.vector_length, A_DRAM_ADDR=mlp_lanes["mul"][e], B_DRAM_ADDR=d_addr, OUTPUT_DRAM_ADDR=mlp_lanes["down"][e], is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=s_addr, gpr_M_reg=m_reg)
                    # join=True, against k_sharded_region's default: that
                    # default assumes reduce_add's own barrier closes the
                    # region, which holds for an all-to-all rendezvous but not
                    # for master_worker -- there the round is still open and
                    # barrier() refuses. Close it here and let reduce_add
                    # barrier normally.
                    prefill_scheduler.k_sharded_region(
                        cur_mlp, _emit_down_partial, join=True)
                    prefill_scheduler.reduce_add(
                        [mlp_lanes["down"][e] for e in range(int(self.multi_core))],
                        self.LAYER0_MLP_DOWN_DRAM, seq_len, self.vector_length)

                    # ROWS again for the tail: both are row-independent.
                    def _emit_post_mlp(ctx):
                        m_reg = shard_m_regs[ctx.engine_idx]
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_MLP_DOWN_DRAM, h_pitch), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_POST_MLP_NORM_DRAM, h_pitch), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        ctx.ue.eltwise_core_dram(M=ctx.rows, N=self.vector_length, dram_a=ctx.rows_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, h_pitch), dram_b=ctx.rows_addr(self.LAYER0_POST_MLP_NORM_DRAM, h_pitch), dram_out=ctx.rows_addr(self.LAYER0_OUTPUT_DRAM, h_pitch), mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=m_reg)
                    prefill_scheduler.sharded_region(seq_len, _emit_post_mlp)
                    total_flops += shard_flops[0]
                else:
                    shard_flops = [0]
                    def _emit_prefill_post_attention_shard(ctx):
                        m_reg = shard_m_regs[ctx.engine_idx]
                        h_pitch = self.vector_length * self.bytes_per_element
                        q_pitch = cur_q_size * self.bytes_per_element
                        mlp_pitch = cur_mlp * self.bytes_per_element
                        shard_flops[0] += _shard_projection_core(ctx, M=ctx.rows, K=cur_q_size, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_FLASH_OUTPUT_DRAM, q_pitch), B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT + layer_off, OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, h_pitch), is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE + layer_off)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, h_pitch), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_POST_ATTN_NORM_DRAM, h_pitch), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        ctx.ue.eltwise_core_dram(M=ctx.rows, N=self.vector_length, dram_a=ctx.rows_addr(layer_input_addr, h_pitch), dram_b=ctx.rows_addr(self.LAYER0_POST_ATTN_NORM_DRAM, h_pitch), dram_out=ctx.rows_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, h_pitch), mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=m_reg)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, h_pitch), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_MLP_NORM_DRAM, h_pitch), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                        shard_flops[0] += _shard_projection_core(ctx, M=ctx.rows, K=self.vector_length, N=cur_mlp, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_MLP_NORM_DRAM, h_pitch), B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT + layer_off, OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_MLP_GATE_DRAM, mlp_pitch), is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE + layer_off, gelu_enable=True)
                        shard_flops[0] += _shard_projection_core(ctx, M=ctx.rows, K=self.vector_length, N=cur_mlp, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_PRE_MLP_NORM_DRAM, h_pitch), B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_QUANT + layer_off, OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_MLP_UP_DRAM, mlp_pitch), is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_SCALE + layer_off)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        ctx.ue.eltwise_core_dram(M=ctx.rows, N=cur_mlp, dram_a=ctx.rows_addr(self.LAYER0_MLP_GATE_DRAM, mlp_pitch), dram_b=ctx.rows_addr(self.LAYER0_MLP_UP_DRAM, mlp_pitch), dram_out=ctx.rows_addr(self.LAYER0_MLP_MULT_DRAM, mlp_pitch), mode=UE_MODE.ELTWISE_MUL, gpr_M_reg=m_reg)
                        shard_flops[0] += _shard_projection_core(ctx, M=ctx.rows, K=cur_mlp, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_MLP_MULT_DRAM, mlp_pitch), B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT + layer_off, OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_MLP_DOWN_DRAM, h_pitch), is_B_quantized=True, data_type=TYPE.IF4, SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE + layer_off)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        shard_flops[0] += ctx.ue.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=ctx.rows, N=self.vector_length, A_DRAM_ADDR=ctx.rows_addr(self.LAYER0_MLP_DOWN_DRAM, h_pitch), OUTPUT_DRAM_ADDR=ctx.rows_addr(self.LAYER0_POST_MLP_NORM_DRAM, h_pitch), GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA + layer_off, gpr_M_reg=m_reg)
                        ctx.ue.generate_instruction_add_set(m_reg, ctx.rows)
                        ctx.ue.eltwise_core_dram(M=ctx.rows, N=self.vector_length, dram_a=ctx.rows_addr(self.LAYER0_POST_ATTN_RESIDUAL_DRAM, h_pitch), dram_b=ctx.rows_addr(self.LAYER0_POST_MLP_NORM_DRAM, h_pitch), dram_out=ctx.rows_addr(self.LAYER0_OUTPUT_DRAM, h_pitch), mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=m_reg)
                    prefill_scheduler.sharded_region(seq_len, _emit_prefill_post_attention_shard)
                    total_flops += shard_flops[0]
            _checkpoint(f"L{layer_idx}_mlp")
            # Strassen: the workers make the next layer's weight sums while engine 0
            # injects below (down, this layer's last sum reader, is behind a fence).
            if layer_idx + 1 < layer_size:
                self._st_emit_sums(prefill_scheduler, layer_idx + 1, seq_len)

            # Per-layer input injection (NEW for Gemma4 E2B) — seq_len-agnostic
            # (gpr_seq_len-driven) prefill variant; decode uses the seq_len=1 one.
            # Per-layer input injection. The prepared input is token-major, so
            # selecting one layer requires a strided row loop. RMSNorm,
            # residual addition and scaling use the standard DRAM cores.
            dim, N = self.per_layer_input_dim, self.vector_length
            total_flops += self.matmat_mul_core(
                M=seq_len, K=N, N=dim,
                A_DRAM_ADDR=self.LAYER0_OUTPUT_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PER_LAYER_GATE + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM,
                gelu_enable=True, gpr_M_reg=self.gpr_seq_len)
            gate_dram = self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM
            sram_a, sram_b = 0x10000, 0x80000
            pli_reg = self.alloc_isa_reg()
            self.generate_instruction_add_set(pli_reg, ue_35bit_addr_shifter(self.PER_LAYER_INPUTS_DRAM + layer_idx * dim * self.bytes_per_element))
            row_reg = self.alloc_isa_reg()
            self.generate_instruction_add_set(row_reg, 0)
            self.loop_start(loop_cnt=seq_len, gpr_loop_cnt=self.gpr_seq_len)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, row_reg, ue_35bit_addr_shifter(dim * self.bytes_per_element))
            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(gate_dram), self.TMP_REG)
            self.accelerator_memory_to_sram(0, sram_a, dim, general_reg_src=self.TMP_REG)
            self.accelerator_memory_to_sram(0, sram_b, dim, general_reg_src=pli_reg)
            self.eltwise_mul_core(sram_a, sram_b, sram_a, dim)
            self.generate_instruction_reg_mul_imm(self.TMP_REG, row_reg, ue_35bit_addr_shifter(dim * self.bytes_per_element))
            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(gate_dram), self.TMP_REG)
            self.sram_to_accelerator_memory(sram_a, 0, dim, general_reg_src=self.TMP_REG)
            self.generate_instruction_add_imm(pli_reg, ue_35bit_addr_shifter(self.LAYER_SIZE * dim * self.bytes_per_element), pli_reg)
            self.generate_instruction_add_inc(row_reg)
            self.loop_end()
            self.release_isa_reg()
            self.release_isa_reg()
            total_flops += seq_len * dim

            total_flops += self.matmat_mul_core(
                M=seq_len, K=dim, N=N,
                A_DRAM_ADDR=self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM,
                B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PER_LAYER_PROJ + layer_off,
                OUTPUT_DRAM_ADDR=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                gpr_M_reg=self.gpr_seq_len)
            total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps,
                M=seq_len, N=N,
                A_DRAM_ADDR=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                OUTPUT_DRAM_ADDR=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_PER_LAYER_NORM_GAMMA + layer_off,
                gpr_M_reg=self.gpr_seq_len)
            total_flops += self.eltwise_core_dram(
                M=seq_len, N=N,
                dram_a=self.LAYER0_OUTPUT_DRAM,
                dram_b=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                dram_out=self.LAYER0_OUTPUT_DRAM,
                mode=UE_MODE.ELTWISE_ADD,
                gpr_M_reg=self.gpr_seq_len)
            total_flops += self.eltwise_core_dram(
                M=seq_len, N=N,
                dram_a=self.LAYER0_OUTPUT_DRAM,
                dram_b=None,
                dram_out=self.LAYER0_OUTPUT_DRAM,
                mode=UE_MODE.MUL_BROADCAST,
                scalar=self._layer_scalars[layer_idx],
                gpr_M_reg=self.gpr_seq_len)
            _checkpoint(f"L{layer_idx}_inject")

        self.generate_instruction_halt()
        self._prefill_checkpoints = checkpoints
        self._set_silent(False)
        return None, total_flops

    def _lookup_per_layer_embeddings(self, token_ids, mm_types=None) -> torch.Tensor:
        """Return lightweight token-indexed rows as [token, layer, dim].

        ``mm_types``: the multimodal types of exactly these tokens (a prefill
        chunk passes its slice); default is the prompt's, from position 0."""
        tid_t = torch.tensor(token_ids, dtype=torch.long)
        if mm_types is None and getattr(self, '_mm_types', None) is not None:
            mm_types = self._mm_types[:len(token_ids)]
        if mm_types is not None:
            mm_mask = torch.tensor(mm_types)
            tid_t = tid_t.clone()
            tid_t[(mm_mask == 1) | (mm_mask == 3)] = 0
        return self.embed_tokens_per_layer_weight[tid_t].reshape(
            len(token_ids), self.LAYER_SIZE, self.per_layer_input_dim).contiguous()

    def run_prefill(self, prefill_program_addr: int, prefill_seq=None, flops: int = None,
                    profile_checkpoints: list | None = None,
                    pos_offset: int = 0, chunk_len: int | None = None):
        """
        Run prefill for the actual prompt — single entry, no bucket/padding.

        The prefill program at ``prefill_program_addr`` is shared by all prompt
        lengths up to ``max_prefill_seq_len``. This method restores clean FPGA state, uploads the
        prompt's embeddings / per-layer inputs / attention bias, primes the
        dynamic gpr registers, and launches the program.

        Args:
            prefill_program_addr: DRAM address of the compiled prefill program.
            prefill_seq: Full prompt token tuple (incl. the final token, which
                is NOT processed by prefill); if None, uses self.prefill_seq.
            flops: FLOP count for the HW rate counter.
            profile_checkpoints: when given (from a profile-compiled image), run
                the prefill segment-by-segment through its HALT checkpoints and
                return the per-segment [(name, ms)] HW latencies INSTEAD of a
                one-shot execute. The KV cache is still fully populated. Used by
                run_gemma4_profile.
            pos_offset, chunk_len: run one chunk of a chunked prefill, prompt
                positions [pos_offset, pos_offset + chunk_len), with a program
                compiled for that chunk (compile_prefill's pos_offset). Only the
                first chunk resets the KV cache; later ones append to it.

        Returns:
            (latency, flop_rate) from the accelerator, or — when
            ``profile_checkpoints`` is given — the per-segment latency list.
        """
        if prefill_seq is None:
            prefill_seq = self.prefill_seq
        if prefill_seq is None:
            prefill_seq = tuple(self._cfg["default_prefill_tokens"])
        if len(prefill_seq) < 2:
            raise ValueError("Prefill sequence must have at least 2 tokens.")
        # Prefill processes all but the last token.
        prefill_seq = tuple(prefill_seq[:-1])
        prompt_len = len(prefill_seq)
        pos_offset = int(pos_offset)
        if chunk_len is None:
            chunk_len = prompt_len - pos_offset
        if not (0 <= pos_offset and 0 < chunk_len and pos_offset + chunk_len <= prompt_len):
            raise ValueError(f"prefill chunk [{pos_offset}, {pos_offset + chunk_len}) "
                             f"is outside the {prompt_len}-token prompt")
        final_chunk = pos_offset + chunk_len == prompt_len
        mm_all = getattr(self, '_mm_types', None)
        mm_chunk = (list(mm_all[:prompt_len])[pos_offset:pos_offset + chunk_len]
                    if mm_all is not None else None)
        mm_before = (list(mm_all[:pos_offset]) if mm_all is not None else [])
        prefill_seq = prefill_seq[pos_offset:pos_offset + chunk_len]
        seq_len = len(prefill_seq)
        # The program's own row count and position registers (runtime-position
        # images): it runs `n_run` rows, the real ones then padding, at the
        # position primed below. Older images bake the position and the rows.
        _lm_meta = self._get_program_section("lm", profile_checkpoints is not None)[0] or {}
        pos_regs = _lm_meta.get("prefill_pos_regs")
        aligned_regs = _lm_meta.get("prefill_aligned_regs")
        n_run = int(_lm_meta.get("prefill_flops_seq_len", seq_len)) if pos_regs else seq_len
        if n_run < seq_len or pos_offset + n_run > self.MAX_CONTEXT_SIZE:
            raise RuntimeError(f"the prefill image runs {n_run} rows; this chunk needs {seq_len} "
                               f"at position {pos_offset}; recompile the program image")
        assert seq_len <= self.max_prefill_seq_len, (
            f"Prefill length {seq_len} exceeds max_prefill_seq_len {self.max_prefill_seq_len}. "
            f"Bump 'max_prefill_seq_len' in gemma4_e2b_config.json (and raise _tensor_estimate "
            f"in __init__ accordingly) to support longer prompts."
        )
        # Runtime GPRs select the real row counts; run_decoder resumes from this
        # prompt position after prefill.
        self.seq_len = pos_offset + seq_len
        q_seq_len = n_run * self.num_q_heads
        aligned_seq_len = ((q_seq_len + 63) // 64) * 64
        # Per-head aligned KV length: with GQA run as an outer loop over query
        # heads reusing one K/V, attention is per-token (not per q-position), so
        # the live aligned length is align64(seq_len), primed into
        # gpr_aligned_seq_len below (replaces the old align64(q_seq_len)).
        # A later chunk attends the whole cache prefix, so its aligned KV length
        # counts the earlier chunks' rows too.
        attn_aligned = ((pos_offset + n_run + 63) // 64) * 64
        prefill_scheduler = self._ensure_prefill_scheduler()
        worker_program_addrs = []
        if prefill_scheduler is not None:
            for engine_idx, worker in enumerate(prefill_scheduler.workers, start=1):
                worker_meta, worker_bytes = self._get_program_section(
                    f"prefill_worker{engine_idx}", profile_checkpoints is not None)
                if worker_meta is None:
                    raise FileNotFoundError(
                        f"prefill_worker{engine_idx} section not found in combined programs bin")
                if worker_meta.get("prefill_seq_len") != n_run:
                    raise RuntimeError(
                        f"fixed prefill worker {engine_idx} was compiled for "
                        f"M={worker_meta.get('prefill_seq_len')}, but this prompt "
                        f"requires M={n_run}; recompile the program image")
                worker_addr = int(worker_meta["dram_base"], 16)
                worker._next_program_dram_addr = worker_addr
                worker.dma_write(DMA_DEVICE_H2C, worker_addr, worker_bytes, len(worker_bytes))
                worker.allocate_program_dram(len(worker_bytes))
                worker_program_addrs.append(worker_addr)
            prefill_scheduler.preclear_flags()

        # Restore clean FPGA state before this prefill (formerly in
        # run_prefill_bucketed): zero the entire K/V cache so decode's
        # bias-masked reads past seq_len see clean zeros, zero the attention
        # Q/K/V gather buffers, and re-upload the IDENTITY matrix (read by the
        # attention I @ V^T step). Idempotent for LM-only runs.
        # EVERY buffer unified_attention_core reads is initialised here, over its
        # WHOLE allocation, not just the part this prefill fills. The kernel
        # always runs the 64-aligned length, so the rows/columns past the live
        # sequence are multiplied on every call and only discarded afterwards by
        # the -inf bias -- which needs them FINITE. Uninitialised padding is
        # whatever the last run left (NaN under an 0xFF DRAM poison), and
        # -inf + NaN is NaN, so one stale pad element takes out a whole softmax
        # row. Each size below mirrors its allocate_tensor_dram() in tensor_init,
        # in ELEMENTS (dma_to_accelerator_memory writes numel()*2 bytes).
        # Only the first chunk resets: a later chunk of a chunked prefill
        # appends to the K/V cache the earlier ones wrote. A continued
        # conversation (_prefill_start = P > 0: the cache already holds
        # positions [0, P) from earlier turns) starts its first chunk at P and
        # keeps the cache; it re-initialises only the attention scratch, which
        # an encoder run in between may have reused.
        if pos_offset == int(getattr(self, "_prefill_start", 0) or 0):
            from user_dma_core import UE_VECTOR_SIZE as _UE_VS
            num_slots = getattr(self, "_num_kv_slots", self.LAYER_SIZE)
            if pos_offset == 0:
                kv_cache_bytes = getattr(
                    self, "_kv_cache_bytes",
                    num_slots * self.MAX_CONTEXT_SIZE * self.head_dim * self.bytes_per_element)
                kv_zero_pad = torch.zeros(
                    kv_cache_bytes // self.bytes_per_element, dtype=torch.bfloat16)
                self.dma_to_accelerator_memory(self.LAYER0_V_DRAM, kv_zero_pad)
                self.dma_to_accelerator_memory(self.LAYER0_K_ROPE_DRAM, kv_zero_pad)
            # The same per-role sizes tensor_init allocated (_attention_buffer_sizes).
            _sizes = self._attention_buffer_sizes()
            _attn_rows = _sizes["rows"]
            # Q / K / OUTPUT: [rows, head_dim].  V: [activation_seq_len, head_dim].
            _flash_zero = torch.zeros(_attn_rows * self.head_dim, dtype=torch.bfloat16)
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_Q_DRAM, _flash_zero)
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_K_DRAM, _flash_zero)
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_OUTPUT_DRAM, _flash_zero)
            self.dma_to_accelerator_memory(
                self.LAYER0_FLASH_V_DRAM,
                torch.zeros(max(self.max_prefill_seq_len, 1) * self.k_size // self.bytes_per_element,
                            dtype=torch.bfloat16))
            # Attention scratch: V.T + scores + scaled_q. The scores plane is the
            # one that must be finite everywhere -- softmax reads the full aligned row.
            self.dma_to_accelerator_memory(
                self.LAYER0_FLASH_SCRATCH_DRAM,
                torch.zeros(_sizes["scratch"], dtype=torch.bfloat16))
            # Both bias planes, whole. run_prefill overwrites the live square below
            # and run_decoder rewrites its rows per token, but the region past the
            # live length is only ever written here -- and it is exactly the region
            # the kernel reads as padding.
            _bias_zero = torch.full((_sizes["bias"],), float("-inf"),
                                    dtype=torch.bfloat16)
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_FULL_DRAM, _bias_zero)
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_SLIDING_DRAM, _bias_zero)
            self.dma_to_accelerator_memory(self.IDENTITY_DRAM_ADDR,
                                           torch.eye(_UE_VS, dtype=torch.bfloat16))
            print(f"[Prefill] flash-attention state initialised "
                  f"({num_slots} KV slots, Q/K/V/OUTPUT + scratch + both bias planes "
                  f"zeroed ({_attn_rows} Q rows, {_sizes['bias']} bias elements), "
                  f"IDENTITY re-uploaded)")

        # Time host-side prep (embedding lookup, per-layer inputs, bias build,
        # DMAs) — reported only in the segmented-profile path's status line.
        _host_prepare_w0 = time.perf_counter()

        print(f"[Prefill] [host] looking up token embeddings for {seq_len} tokens...", flush=True)
        embedding_tensor = self.get_embedding_for_tokens(prefill_seq)

        # Multimodal merge: replace image/audio placeholder embeddings with
        # encoder-produced soft-token features. Uses mm_token_type_ids where
        # 1=image, 3=audio (HF convention, see transformers/processing_utils.py
        # create_mm_token_type_ids).
        # A chunk takes the features after those the earlier chunks consumed.
        if mm_chunk is not None:
            mm_types = torch.tensor(mm_chunk)
            if hasattr(self, '_image_features') and self._image_features is not None:
                image_mask = (mm_types == 1)
                _i0 = mm_before.count(1)
                embedding_tensor[image_mask] = self._image_features[_i0:_i0 + image_mask.sum()].to(embedding_tensor.dtype)
                print(f"[Prefill] merged {image_mask.sum().item()} image features into embeddings")
            if hasattr(self, '_audio_features') and self._audio_features is not None:
                audio_mask = (mm_types == 3)
                _a0 = mm_before.count(3)
                embedding_tensor[audio_mask] = self._audio_features[_a0:_a0 + audio_mask.sum()].to(embedding_tensor.dtype)
                print(f"[Prefill] merged {audio_mask.sum().item()} audio features into embeddings")

        pad = n_run - seq_len
        if pad:
            # Padding rows (pad token): they run, write K/V past the prompt (decode
            # and later prefills overwrite those rows before anything attends them)
            # and are masked out of every real row's attention.
            embedding_tensor = torch.cat(
                [embedding_tensor, self.get_embedding_for_tokens((0,) * pad).to(embedding_tensor.dtype)], 0)
        print("[Prefill] uploading embeddings to FPGA DRAM...", flush=True)
        self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)

        # Host performs only the runtime token-indexed lookup. Projection,
        # normalization, add and scaling run on FPGA.
        print("[Prefill] [host] looking up per-layer embedding rows...", flush=True)
        per_layer_embed = self._lookup_per_layer_embeddings(
            tuple(prefill_seq) + (0,) * pad,
            mm_types=(list(mm_chunk) + [0] * pad) if mm_chunk is not None else None)
        print("[Prefill] uploading per-layer embedding rows to FPGA DRAM...", flush=True)
        self.dma_to_accelerator_memory(
            self.PER_LAYER_EMBED_DRAM,
            per_layer_embed)

        # Clear multimodal state after the prefill per-layer lookup. Decode uses
        # _lookup_per_layer_embeddings with one token; retaining _mm_types would
        # incorrectly treat that token as multimodal and replace its ID with 0,
        # producing garbage per-layer injection and all-pad output. Mirror the
        # compare script's pattern: clear right after use (after the last chunk).
        if final_chunk:
            self._mm_types = None
            self._image_features = None
            self._audio_features = None

        # Build BOTH prefill bias matrices: full (causal) for full-attention
        # layers, and sliding (causal AND within `sliding_window` tokens) for
        # sliding-attention layers. compile_prefill picks per-layer.
        #
        # GQA now runs as an outer loop over query heads reusing one K/V, so a
        # head attends the shared K/V over TOKEN positions: the bias is a single
        # [attn_aligned, attn_aligned] causal plane in TOKEN space, reused by
        # every head. No group_size expansion and no same-head term (the old
        # q_seq×q_seq "same head AND token-causal" mask is gone). Columns past
        # seq_len are the alignment padding and stay masked to -inf, which is
        # what zeroes the stale K/V padding rows after softmax.
        # A later chunk's plane is [chunk rows, attn_aligned]: query row i is
        # prompt position pos_offset + i and attends KV rows up to it.
        _rows = attn_aligned if pos_offset == 0 else n_run
        _i = torch.arange(_rows).unsqueeze(1) + pos_offset
        _j = torch.arange(attn_aligned).unsqueeze(0)
        _tok_causal = (_j <= _i) if not self.causal_mask_upper else (_j >= _i)
        full_bias = torch.full((_rows, attn_aligned), float("-inf"), dtype=torch.bfloat16)
        full_bias.masked_fill_(_tok_causal, 0.0)
        full_bias[:, pos_offset + seq_len:] = float("-inf")
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_FULL_DRAM, full_bias)

        # Sliding bias is identical to full when seq_len ≤ sliding_window;
        # otherwise it additionally masks tokens older than the window.
        if pos_offset + seq_len <= self.sliding_window:
            sliding_bias = full_bias
        else:
            in_window = (_i - _j) < self.sliding_window
            sliding_bias = torch.full((_rows, attn_aligned), float("-inf"), dtype=torch.bfloat16)
            sliding_bias.masked_fill_(_tok_causal & in_window, 0.0)
            sliding_bias[:, pos_offset + seq_len:] = float("-inf")
        self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_SLIDING_DRAM, sliding_bias)

        host_prepare_s = time.perf_counter() - _host_prepare_w0

        # Runtime position: engine 0's register through the dispatch preamble,
        # each worker's position and live attention length through its launch.
        _pos_gprs = [(int(pos_regs[0]), pos_offset)] if pos_regs else []

        def _launch_workers():
            # start_workers parks a register preamble right after a worker's image
            # and remembers the slot by image address. Every prefill image of
            # every row count starts at the same address, so a slot reserved
            # after a smaller image would sit inside a larger one: forget them,
            # so it lands after the image loaded now (its cursor, set above).
            slots = getattr(prefill_scheduler, "_runtime_worker_preambles", None)
            if slots:
                ours = {int(a) for a in worker_program_addrs}
                for k in [k for k in slots if k[1] in ours]:
                    del slots[k]
            sets = None
            if pos_regs:
                sets = [[(int(pos_regs[i]), pos_offset), (int(aligned_regs[i]), attn_aligned)]
                        for i in range(1, len(pos_regs))]
            prefill_scheduler.start_workers(worker_program_addrs, gpr_sets_by_worker=sets)

        # Profiling path: run the prefill through its per-phase HALT checkpoints
        # and return per-segment HW latencies. Populates the KV cache exactly
        # like a straight run (segments tile the whole program). The dynamic-PBI
        # preamble primes the same three GPRs as the one-shot dispatch below.
        if profile_checkpoints is not None:
            print(f"[Prefill] [profile] running {len(profile_checkpoints)} segments"
                  f"{' (2-engine)' if prefill_scheduler is not None else ''} "
                  f"(host prep {host_prepare_s:.2f}s)...", flush=True)
            # Two-engine: the master checkpoints bound the sharded regions, so each
            # region's segment measures its fork-to-join wall-time; the worker runs
            # its continuous shard stream and parks at region entry flags between.
            return self._profile_execute(
                [(self.gpr_seq_len,         n_run),
                 (self.gpr_q_seq_len,       q_seq_len),
                 (self.gpr_aligned_seq_len, attn_aligned)] + _pos_gprs,
                prefill_program_addr, profile_checkpoints, tail_name="tail_halt",
                worker_scheduler=prefill_scheduler,
                worker_addrs=worker_program_addrs,
                worker_launch=(_launch_workers if prefill_scheduler is not None else None))

        print(f"[Prefill] [exec] launching prefill program on FPGA ({seq_len} tokens, {self.LAYER_SIZE} layers)...", flush=True)
        # Heartbeat thread: program_execute blocks until the FPGA halts, with no
        # intermediate visibility. Print elapsed seconds every 10s so the user
        # sees liveness during the ~30-60s prefill execution.
        import threading
        _pf_t0 = time.perf_counter()
        _pf_stop = threading.Event()
        def _pf_hb():
            while not _pf_stop.wait(10):
                print(f"[Prefill] [exec]   ... still running on FPGA ({time.perf_counter()-_pf_t0:.0f}s elapsed)", flush=True)
        _pf_th = threading.Thread(target=_pf_hb, daemon=True)
        _pf_th.start()
        # --heartbeat: sample every engine of this prefill run, launch to HALT.
        _hb_engines = [self] + (list(prefill_scheduler.workers)
                                if prefill_scheduler is not None else [])
        _hb_label = (f"prefill positions [{pos_offset}, {pos_offset + seq_len}) "
                     f"of {prompt_len}, {len(_hb_engines)} engine(s)")
        try:
            with program_heartbeat(self, _hb_label, _hb_engines):
                # Dynamic-PBI dispatch: a single preamble primes seq_len / Q rows /
                # aligned attention length, then jumps into the cached prefill
                # program (gemma3 pattern). Building this at the fixed _preamble_addr
                # (past every program) is what keeps the gpr priming from clobbering
                # the prefill body.
                if prefill_scheduler is not None:
                    _launch_workers()
                latency, flop_rate_program = self._dispatch_program(
                    [(self.gpr_seq_len,         n_run),
                     (self.gpr_q_seq_len,       q_seq_len),
                     (self.gpr_aligned_seq_len, attn_aligned)] + _pos_gprs,
                    prefill_program_addr, timeout=300.0, flops=flops)
                for worker in prefill_scheduler.workers if prefill_scheduler is not None else []:
                    worker.wait_queue(300.0)
        finally:
            _pf_stop.set()
            _pf_th.join(timeout=1.0)
        return latency, flop_rate_program

    def start_decode_workers(self, scheduler, prog_addrs, aligned_seq_len: int) -> None:
        """Launch the decode workers for one token. THE only way to start them.

        Workers park on the master's first release, so they must already be running
        before it gets there. They also need this token's V^T slice primed into their
        runtime registers -- a worker entering with a stale row count transposes the
        wrong rows, or hangs on a garbage one.

        Run and profile both go through here so they cannot drift: the profile is then
        simply core 0's HW counter over a program identical to the run's, and core 0
        already absorbs the workers' time because it blocks at the join.
        """
        scheduler.start_workers(
            prog_addrs,
            gpr_sets_by_worker=self._decode_attn_worker_gpr_sets(
                scheduler, aligned_seq_len))

    def _decode_attn_worker_gpr_sets(self, scheduler, aligned_seq_len: int):
        """Per-token (register, value) pairs for the M-sharded V transpose.

        Splits the LIVE aligned KV length across the workers by input rows. The remainder
        goes to the leading workers, so slices stay contiguous and together cover exactly
        [0, aligned_seq_len) -- every V row is transposed exactly once, and no worker
        writes a column another worker owns.

        The row stride handed to every worker is the FULL aligned length, because each is
        writing a column slice of one shared [head_dim, aligned_seq_len] V^T. Without that
        each slice would compact at its own width and land in the wrong columns.
        """
        regs = getattr(self, "_decode_attn_worker_regs", [])
        if len(regs) != len(scheduler.workers):
            raise RuntimeError(
                f"decode attention worker registers ({len(regs)}) do not match the "
                f"{len(scheduler.workers)} worker engine(s); recompile the program image")
        n = len(regs)
        bpe = self.bytes_per_element
        # Split in whole 64-ROW blocks. A V^T column offset is m_off*2 bytes and DRAM
        # addresses are 8-byte words, so m_off must be a multiple of 4; 64 also keeps each
        # slice on the transpose's own 64-column block boundary. aligned_seq_len is always
        # a multiple of 64, so the blocks divide exactly.
        blocks = aligned_seq_len // 64
        if blocks >= n:
            base, rem = divmod(blocks, n)
            counts = [64 * (base + (1 if i < rem else 0)) for i in range(n)]
        else:
            # Fewer blocks than workers: give the first `blocks` one each and leave the
            # rest EMPTY. They branch over the transpose (see the jz above) rather than
            # being handed 0 rows, which hangs the core.
            counts = [64 if i < blocks else 0 for i in range(n)]
        offsets = [sum(counts[:i]) for i in range(n)]
        assert sum(counts) == aligned_seq_len, (
            f"V^T shards {counts} do not cover aligned_seq_len={aligned_seq_len}")
        sets = []
        for reg, m_off, m_cnt in zip(regs, offsets, counts):
            sets.append([
                (reg["row_off"], m_off),
                (reg["out_off"], ue_35bit_addr_shifter(m_off * bpe)),
                (reg["rows"], m_cnt),
                (reg["stride"], aligned_seq_len * bpe),
                (reg["aligned"], aligned_seq_len),
            ])
        return sets

    @staticmethod
    def _dynamic_attention_flops(batch: int, aligned_seq_len: int,
                                 head_dim: int, *, q_pre_scaled: bool = False) -> int:
        """Q scale + QK (bias + softmax) + PV at the live runtime shape.

        ``q_pre_scaled`` drops the Q-scale term: the inlined multi-core chain does not
        emit it, because gemma's attention scale is exactly 1.0 and the multiply is a
        no-op."""
        return ((0 if q_pre_scaled else batch * head_dim)
                + batch * aligned_seq_len * (4 * head_dim + 6))

    def _decoder_flops_for_aligned_seq_len(self, aligned_seq_len: int) -> int:
        """Total decoder FLOPs for one token at a live aligned context length."""
        base = getattr(self, "_decoder_non_attention_flops", None)
        if base is None:
            raise RuntimeError("decoder non-attention FLOPs metadata is unavailable")
        attention = sum(
            self._dynamic_attention_flops(
                self.num_q_heads, aligned_seq_len,
                self._get_layer_attention_dims(layer_idx)[0],
                q_pre_scaled=self.multi_core > 1)
            for layer_idx in range(self.LAYER_SIZE))
        return int(base + attention)

    def compile_decoder(self, layer_size: int | None = None, profile: bool = False,
                        accounting_seq_len: int | None = None) -> tuple[None, list[int], list[int]]:
        """Compile a single decoder program with dynamic PBI.

        DYNAMIC PBI (see notes_gemma4_e2b.md): one captured
        program handles all decode positions. Per-token KV/RoPE addresses
        are computed at execute time via reg_mul_imm(gpr_seq_len, stride) +
        add_imm(base) → TMP_REG. Decoder attention calls unified_attention_core
        inline with batch=group_size and dynamic aligned KV length. End of
        program issues add_inc(gpr_seq_len) so subsequent decode steps advance
        automatically.

        Returns (None, [program_size_bytes], [total_flops]) — backward-compat
        single-element lists; caller uses [0] index.
        """
        layer_size = self.LAYER_SIZE if layer_size is None else int(layer_size)
        if accounting_seq_len is None:
            accounting_seq_len = self.MAX_CONTEXT_SIZE
        accounting_seq_len = int(accounting_seq_len)
        if (accounting_seq_len < self.group_size
                or accounting_seq_len > self.MAX_CONTEXT_SIZE
                or accounting_seq_len % 64):
            raise ValueError(
                "decoder accounting_seq_len must be 64-aligned and within "
                f"[{self.group_size}, {self.MAX_CONTEXT_SIZE}], got "
                f"{accounting_seq_len}")

        self._set_silent(True)
        self._loud(f"  Emitting dynamic-PBI decoder: 1 segment x {layer_size} layers, attention=unified-inline")
        seg_t0 = time.perf_counter()
        count_at_start = self.capture_count
        total_flops = 0
        decoder_attention_flops = 0

        # Optional per-phase profiling (see run_gemma4_profile / --profile).
        # _checkpoint emits a HALT at a phase boundary and records the resume
        # address (the next instruction). At runtime the profiler runs each
        # segment to its HALT, reads the HW latency counter, then resumes. Only
        # placed at UNCONDITIONAL points so every layer contributes one sample
        # per phase (never inside a loop_start/loop_end or a per-layer branch).
        checkpoints: list[list] = []
        last_checkpoint_flops = 0
        def _checkpoint(name: str) -> None:
            nonlocal last_checkpoint_flops
            if not profile:
                return
            self.generate_instruction_halt()
            resume = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
            phase_flops = int(total_flops - last_checkpoint_flops)
            checkpoints.append([name, f"0x{resume:X}", phase_flops])
            last_checkpoint_flops = int(total_flops)
        def _projection_core(**kwargs) -> int:
            """Uniform kernel selection for configurable decode IF4 projections."""
            if self.decode_kernel == "matmatmul":
                kwargs.setdefault("is_B_quantized", True)
                kwargs.setdefault("gpr_M_reg", gpr_one)
                return self.matmat_mul_core(**kwargs)
            # TODO: Resolve the decoder quantized_matmat_core dynamic-path
            # numerical bug, then stop removing the dimension GPRs here. All
            # configurable IF4 projection callsites (Q/K/V, O, MLP gate/up/down,
            # and LM head) are temporarily forced through the legacy path.
            kwargs.pop("gpr_M_reg", None)
            kwargs.pop("gpr_K_reg", None)
            kwargs.pop("gpr_N_reg", None)
            kwargs.pop("is_B_quantized", None)
            return self.quantized_matmat_core(**kwargs)

        # ---------------- decode multi-core: N-sharded Q projection ----------
        # Decode is M=1, so there is no row axis to split; N (the output columns)
        # is the only dimension with width. A column shard of an (N x K) row-major
        # weight is a contiguous ROW BLOCK of it, and at M=1 the matching slice of
        # the output is contiguous too, so each engine writes a disjoint piece of
        # the same Q vector with no gather.
        _dec_sched = getattr(self, "_active_decode_scheduler", None)
        if _dec_sched is not None and self.decode_kernel != "streaming":
            raise NotImplementedError(
                f"multi-core decode sharding requires --decode-kernel streaming, "
                f"got {self.decode_kernel!r}: the shard emits quantized_matmat_core "
                f"directly on each engine")
        _shards = (self._ensure_decode_qkv_shards(_dec_sched, layer_size)
                   if _dec_sched is not None else {})
        # Strassen lanes (switch on): decode reads the same slabs, one product per slab.
        self._st_prepare()
        _st_slabs = getattr(self, "_st_slabs", {})
        # M-SHARDED V TRANSPOSE. V^T is 75% of decode attention and scales linearly in the
        # KV length, so it is split by INPUT ROWS across the workers while engine 0 runs
        # Q@K^T concurrently (the two are independent; they meet only at P@V^T).
        #
        # Each worker transposes V[m_off : m_off+m_cnt, :] and writes the matching COLUMN
        # slice of the shared V^T, so it needs four values that only exist at run time
        # (the KV length grows every token): its input word address, its output word
        # address, its row count, and the V^T row stride -- which is the FULL aligned
        # length, not this worker's slice, or the slices would each compact into the wrong
        # columns. They are primed once per token through start_workers' preamble and
        # reused across all layers; the per-layer K/V base is added on top as a literal.
        _attn_regs = []
        if _dec_sched is not None:
            for _w in _dec_sched.workers:
                _attn_regs.append({
                    "row_off": _w.alloc_isa_reg(),   # m_off, in ROWS
                    "out_off": _w.alloc_isa_reg(),   # m_off * 2 bytes, in words
                    "rows": _w.alloc_isa_reg(),      # m_cnt (this worker's slice)
                    "stride": _w.alloc_isa_reg(),    # aligned_seq_len * 2 BYTES
                    # P@V^T's runtime K, and the multiplier for its B row-block offset:
                    # V^T rows are aligned_seq_len apart, NOT MAX_CONTEXT_SIZE apart, so a
                    # column shard's B base must be derived from the LIVE length. Baking it
                    # off the compile-time context size is what makes engines 1..N-1 read
                    # uninitialised scratch.
                    "aligned": _w.alloc_isa_reg(),   # aligned_seq_len, in ELEMENTS
                })
        self._decode_attn_worker_regs = _attn_regs

        def _emit_shard(ue, sw, e: int, out_base: int, a_addr: int,
                        gelu: bool = False) -> int:
            """Emit engine ``e``'s column block of one projection.

            B and the scales come from THIS engine's private arena; ``a_addr`` is
            the shared input every engine reads in full (PRE_NORM for Q/K/V,
            FLASH_OUTPUT for O), and only the output slice is per-engine.
            """
            sh = sw.shard_or_none(e)
            if sh is None:
                return 0          # past this weight's max_engines cap: round only
            out_off = sh.col_offset * self.bytes_per_element
            # A shard is a whole multiple of UE_VECTOR_SIZE (64), so at bf16 the
            # output offset is a whole 128-byte SRAM row. Asserted rather than
            # assumed: a misaligned writeback base is finite-but-wrong data, not
            # a fault.
            assert out_off % 128 == 0, (
                f"shard output offset {out_off} is not a whole 128 B SRAM row")
            slabs = _st_slabs.get((sw.name, e))
            if slabs is not None:       # a Strassen lane, stored as input-column slabs
                return self._st_slab_matmul(ue, e, 1, sw.K, sh.cols, a_addr, slabs,
                                            out_base + out_off, gelu=gelu)
            return ue.quantized_matmat_core(
                M=1, K=sw.K, N=sh.cols,
                A_DRAM_ADDR=a_addr,
                B_DRAM_ADDR=sh.weight_addr,
                OUTPUT_DRAM_ADDR=out_base + out_off,
                SCALE_DRAM_ADDR=sh.scale_addr,
                # gelu is elementwise on the output columns, so a column shard
                # applies it to exactly its own block -- no cross-engine term.
                gelu_enable=gelu,
                data_type=TYPE.IF4) or 0

        def _emit_worker_round(ops) -> None:
            """Workers' side of one layer's round, then close it.

            ``ops`` is [(ShardedWeight, out_base, a_addr, gelu)] for whatever
            shards in this round. Called exactly once per round the master opened, and only
            after the master has emitted its own blocks, so each engine's stream
            reads: wait, work, signal, wait-for-close, re-arm.
            """
            for e in _dec_sched.worker_indices():
                _dec_sched.begin_worker_round(e)
                for sw, out_base, a_addr, gelu in ops:
                    _emit_shard(_dec_sched.engines[e], sw, e, out_base, a_addr, gelu)
                _dec_sched.end_worker_round(e)
            _dec_sched.join()

        # gpr_one holds the constant 1 — used as gpr_M_reg for all M=1 ops.
        gpr_one = self.alloc_isa_reg()
        self.generate_instruction_add_set(gpr_one, 1)
        gpr_group_size = self.alloc_isa_reg()
        self.generate_instruction_add_set(gpr_group_size, self.group_size)

        # Per-layer input preparation (decode): project this token to all 35 layer slices, then normalize, add its per-layer embedding, and scale.
        per_layer_dim = self.per_layer_input_dim
        # TODO: Fix the non-quantized BF16 dynamic matmul path, then use
        # matmat_mul_core with gpr_M_reg=gpr_one here.
        total_flops += self.matmat_mul_core_legacy(
            M=1, K=self.vector_length,
            N=self.LAYER_SIZE * per_layer_dim,
            A_DRAM_ADDR=self.LAYER0_INPUT_DRAM,
            B_DRAM_ADDR=self.DRAM_ADDR_PER_LAYER_MODEL_PROJ,
            OUTPUT_DRAM_ADDR=self.PER_LAYER_MODEL_PROJ_OUTPUT_DRAM)
        per_layer_rows_reg = self.alloc_isa_reg()
        self.generate_instruction_reg_mul_imm(
            per_layer_rows_reg, gpr_one, self.LAYER_SIZE)
        total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps,
            M=self.LAYER_SIZE, N=per_layer_dim,
            A_DRAM_ADDR=self.PER_LAYER_MODEL_PROJ_OUTPUT_DRAM,
            OUTPUT_DRAM_ADDR=self.PER_LAYER_INPUTS_DRAM,
            GAMMA_DRAM_ADDR=self.DRAM_ADDR_PER_LAYER_PROJ_NORM,
            gpr_M_reg=per_layer_rows_reg)
        total_flops += self.eltwise_core_dram(
            M=self.LAYER_SIZE, N=per_layer_dim,
            dram_a=self.PER_LAYER_INPUTS_DRAM,
            dram_b=self.PER_LAYER_EMBED_DRAM,
            dram_out=self.PER_LAYER_INPUTS_DRAM,
            mode=UE_MODE.ELTWISE_ADD,
            gpr_M_reg=per_layer_rows_reg)
        total_flops += self.eltwise_core_dram(
            M=self.LAYER_SIZE, N=per_layer_dim,
            dram_a=self.PER_LAYER_INPUTS_DRAM,
            dram_b=None,
            dram_out=self.PER_LAYER_INPUTS_DRAM,
            mode=UE_MODE.MUL_BROADCAST,
            scalar=self._per_layer_input_scale,
            gpr_M_reg=per_layer_rows_reg)
        self.release_isa_reg()
        _checkpoint("per_layer_prepare")

        # Iterate once (no bucket loop)
        for _bi_unused in [0]:
            # Live-length FLOP accounting only. The core receives global maximum
            # capacity below so its internal scratch partition remains reusable.
            seq_len = accounting_seq_len
            for layer_idx in range(layer_size):
                layer_off = self._layer_dram_off(layer_idx)
                cur_head_dim, cur_q_size, cur_k_size = self._get_layer_attention_dims(layer_idx)
                cur_mlp = self._get_mlp_elements(layer_idx)
                rope_n = self._get_rope_dims(layer_idx)

                # Layer-input source:
                #   layer 0: LAYER0_INPUT_DRAM (uploaded by run_decoder each step)
                #   layer i>0: LAYER0_OUTPUT_DRAM (written by the previous layer's
                #     per_layer_injection). No copy needed — LAYER0_OUTPUT_DRAM is
                #     only overwritten at the end of the current layer (in the
                #     MLP residual add at line ~2955), which happens AFTER we
                #     consume it as the attention-residual source. So reading it
                #     here and for the attention residual below is safe.
                layer_input_addr = self.LAYER0_INPUT_DRAM if layer_idx == 0 else self.LAYER0_OUTPUT_DRAM
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=layer_input_addr,
                              OUTPUT_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PRE_NORM_GAMMA + layer_off,
                              gpr_M_reg=gpr_one)
                # Q/K/V projections: use per-layer dims.
                # All three read PRE_NORM and write disjoint buffers, so whichever
                # of them shard ride in ONE rendezvous for the layer -- no engine
                # reads a column another engine is producing. An op that cannot
                # split runs full-width on the master inside that same round.
                _kv_own = layer_idx not in self._kv_shared_map
                _q_sw = _shards.get(("q", layer_idx))
                _k_sw = _shards.get(("k", layer_idx)) if _kv_own else None
                _v_sw = _shards.get(("v", layer_idx)) if _kv_own else None
                _round_ops = [(sw, out, self.LAYER0_PRE_NORM_DRAM, False) for sw, out in
                              ((_q_sw, self.LAYER0_Q_DRAM),
                               (_k_sw, self.LAYER0_K_DRAM),
                               (_v_sw, self.LAYER0_FLASH_V_DRAM)) if sw is not None]
                if _round_ops:
                    _dec_sched.release()
                if _q_sw is None:
                    total_flops += _projection_core(M=1, K=self.vector_length, N=cur_q_size,
                                                        A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                                                        B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_QUANT + layer_off,
                                                        OUTPUT_DRAM_ADDR=self.LAYER0_Q_DRAM,
                                                        data_type=TYPE.IF4,
                                                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_PROJ_SCALE + layer_off,
                                                        )
                else:
                    total_flops += _emit_shard(self, _q_sw, 0, self.LAYER0_Q_DRAM,
                                               self.LAYER0_PRE_NORM_DRAM)
                    total_flops += _dec_sched.worker_flops(_q_sw)
                if layer_idx in self._kv_shared_map:
                    ref_layer = self._kv_shared_map[layer_idx]
                    kv_layer_for_attn = ref_layer  # read from reference layer's KV cache
                    if _round_ops:            # Q-only round: close it here
                        _emit_worker_round(_round_ops)
                else:
                    kv_layer_for_attn = layer_idx  # read from own KV cache
                    # K projection
                    if _k_sw is None:
                        total_flops += _projection_core(M=1, K=self.vector_length, N=cur_k_size,
                            A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                            B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_QUANT + layer_off,
                            OUTPUT_DRAM_ADDR=self.LAYER0_K_DRAM,
                            data_type=TYPE.IF4,
                            SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_PROJ_SCALE + layer_off,
                            )
                    else:
                        total_flops += _emit_shard(self, _k_sw, 0, self.LAYER0_K_DRAM,
                                               self.LAYER0_PRE_NORM_DRAM)
                        total_flops += _dec_sched.worker_flops(_k_sw)
                    # V projection
                    if _v_sw is None:
                        total_flops += _projection_core(M=1, K=self.vector_length, N=cur_k_size,
                            A_DRAM_ADDR=self.LAYER0_PRE_NORM_DRAM,
                            B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_QUANT + layer_off,
                            OUTPUT_DRAM_ADDR=self.LAYER0_FLASH_V_DRAM,
                            data_type=TYPE.IF4,
                            SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_V_PROJ_SCALE + layer_off,
                            )
                    else:
                        total_flops += _emit_shard(self, _v_sw, 0, self.LAYER0_FLASH_V_DRAM,
                                               self.LAYER0_PRE_NORM_DRAM)
                        total_flops += _dec_sched.worker_flops(_v_sw)
                    # Close the round BEFORE the V staging below: that reads the
                    # whole V vector, including the columns the workers wrote.
                    if _round_ops:
                        _emit_worker_round(_round_ops)
                    # V norm (Gemma4: normalize V without learnable scale), one
                    # per KV head, scattered to that head's cache block at
                    # decode_pos via reg_mul_imm + add_imm. Compact cache row
                    # stride equals this layer's head dimension.
                    _kv_row_bytes = self._kv_row_bytes_for_layer[layer_idx]
                    _v_slot_base = self.LAYER0_V_DRAM + self._kv_offset_for_layer[layer_idx]
                    for _kvh in range(self.num_kv_heads):
                        self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_FLASH_V_DRAM + _kvh * cur_head_dim * self.bytes_per_element, sram_address=0x10000, element_size=cur_head_dim)
                        self.rms_norm_core(0x10000, 0x10000, cur_head_dim, epsilon=self.rms_norm_eps)  # no gamma
                        self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(_kv_row_bytes))
                        self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(_v_slot_base + _kvh * self._kv_head_stride_for_layer[layer_idx]), self.TMP_REG)
                        self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=0, element_size=cur_head_dim, general_reg_src=self.TMP_REG)
                    # RMS norm on K, one row per KV head.
                    if self.num_kv_heads == 1:
                        total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=cur_head_dim, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                                      OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off,
                                      gpr_M_reg=gpr_one)
                    else:
                        total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=self.num_kv_heads, N=cur_head_dim, A_DRAM_ADDR=self.LAYER0_K_DRAM,
                                      OUTPUT_DRAM_ADDR=self.LAYER0_K_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_K_NORM_GAMMA + layer_off)

                _checkpoint(f"L{layer_idx}_qkv_vproj")

                # Q norm: M = num_q_heads (compile-time constant). Use legacy
                # static-M path (no gpr_M_reg) since the head count doesn't vary.
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=self.num_q_heads, N=cur_head_dim, A_DRAM_ADDR=self.LAYER0_Q_DRAM,
                              OUTPUT_DRAM_ADDR=self.LAYER0_Q_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_Q_NORM_GAMMA + layer_off)

                ROPE_WEIGHT_ADDR = self.DRAM_ADDR_ROPE_GLOBAL if layer_idx in self._rope_global_layers else self.DRAM_ADDR_ROPE_LOCAL
                rope_row = 2 * rope_n * self.bytes_per_element  # full cos+sin pair stride per token (rope_n*2 values * 2 bytes)

                kv_slot_off_local = self._kv_offset_for_layer[layer_idx]
                k_rope_base = self.LAYER0_K_ROPE_DRAM + kv_slot_off_local

                if layer_idx not in self._kv_shared_map:
                    # K-RoPE at decode_pos: cos/sin = ROPE_WEIGHT_ADDR + gpr_seq_len * rope_row.
                    # IMPORTANT: write RoPE output to LAYER0_K_DRAM (scratch buffer), NOT to
                    # k_rope_base (= cache position 0). Writing to position 0 would corrupt
                    # the first prefill token's K every decode step. One per KV head, into
                    # that head's cache block.
                    for _kvh in range(self.num_kv_heads):
                        _kh_off = _kvh * cur_head_dim * self.bytes_per_element
                        self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(rope_row))
                        self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(ROPE_WEIGHT_ADDR), self.TMP_REG)
                        total_flops += self.rope_hf_core_decode(
                            N=rope_n,
                            input_dram_addr=self.LAYER0_K_NORM_DRAM + _kh_off,
                            output_dram_addr=self.LAYER0_K_DRAM + _kh_off,   # scratch, not cache
                            gr_weight_dram=self.TMP_REG)
                        # Copy rotated dims from scratch into K cache at decode_pos.
                        self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(self._kv_row_bytes_for_layer[layer_idx]))
                        self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(k_rope_base + _kvh * self._kv_head_stride_for_layer[layer_idx]), self.TMP_REG)
                        self.accelerator_memcpy(self.LAYER0_K_DRAM + _kh_off, 0, rope_n * self.bytes_per_element, gr_dst_addr=self.TMP_REG)

                # Q-RoPE: same cos/sin address for all query heads (same decode_pos)
                self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(rope_row))
                self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(ROPE_WEIGHT_ADDR), self.TMP_REG)
                for g in range(self.num_q_heads):
                    total_flops += self.rope_hf_core_decode(
                        N=rope_n,
                        input_dram_addr=self.LAYER0_Q_NORM_DRAM + g * cur_head_dim * self.bytes_per_element,
                        output_dram_addr=self.LAYER0_FLASH_Q_DRAM + g * cur_head_dim * self.bytes_per_element,
                        gr_weight_dram=self.TMP_REG)

                # Partial-rotary non-rotated dims (full-attention layers only).
                if layer_idx in self._full_attention_layers and rope_n < cur_head_dim:
                    remaining = cur_head_dim - rope_n
                    # Q non-rotated dims: static addresses (per query head).
                    for g in range(self.num_q_heads):
                        src = self.LAYER0_Q_NORM_DRAM + g * cur_head_dim * self.bytes_per_element + rope_n * self.bytes_per_element
                        dst = self.LAYER0_FLASH_Q_DRAM + g * cur_head_dim * self.bytes_per_element + rope_n * self.bytes_per_element
                        self.accelerator_memory_to_sram(src, 0x10000, remaining)
                        self.sram_to_accelerator_memory(0x10000, dst, remaining)
                    if layer_idx not in self._kv_shared_map:
                        # K non-rotated dims at decode_pos: cache_addr = k_rope_base + gpr_seq_len * k_size + rope_n_bytes
                        for _kvh in range(self.num_kv_heads):
                            src = self.LAYER0_K_NORM_DRAM + _kvh * cur_head_dim * self.bytes_per_element + rope_n * self.bytes_per_element
                            k_cache_nrot_base = (k_rope_base + _kvh * self._kv_head_stride_for_layer[layer_idx]
                                                 + rope_n * self.bytes_per_element)
                            self.accelerator_memory_to_sram(src, 0x10000, remaining)
                            self.generate_instruction_reg_mul_imm(self.TMP_REG, self.gpr_seq_len, ue_35bit_addr_shifter(self._kv_row_bytes_for_layer[layer_idx]))
                            self.generate_instruction_add_imm(self.TMP_REG, ue_35bit_addr_shifter(k_cache_nrot_base), self.TMP_REG)
                            self.sram_to_accelerator_memory(0x10000, 0, remaining, general_reg_src=self.TMP_REG)

                # Gemma4 uses scaling=1.0; q_scale=1.0 on the attention call means no
                # Q pre-scale is needed here.

                _checkpoint(f"L{layer_idx}_rope")

                # K/V cache reads — KV-shared layers point at the source layer's cache.
                kv_slot_off_read = self._kv_offset_for_layer[kv_layer_for_attn]
                kv_k_base = self.LAYER0_K_ROPE_DRAM + kv_slot_off_read
                kv_v_base = self.LAYER0_V_DRAM + kv_slot_off_read

                # Compact per-slot rows already satisfy unified attention's
                # [aligned_seq_len, head_dim] contract. Read the cache directly;
                # zero-initialized future rows cover alignment padding.
                # unified_attention_core uses bias_mode="full_matrix"; run_decoder
                # uploads group_size identical bias rows for this call.
                bias_addr_layer = (self.LAYER0_FLASH_BIAS_FULL_DRAM
                                   if layer_idx in self._full_attention_layers
                                   else self.LAYER0_FLASH_BIAS_SLIDING_DRAM)
                # GQA for decode (num_kv=1): all group_size query heads attend
                # the SAME K/V, so they stack as the batch rows of ONE call —
                # Q is [group_size, cur_head_dim] (decode RoPE laid the heads out
                # contiguously), and the [group_size, cur_head_dim] output is
                # exactly the row the O projection consumes. batch=group_size
                # shares one Vᵀ transpose across all heads (a per-head batch=1
                # loop would recompute that identical transpose group_size times).
                # Multi-core will shard these group rows across engines
                # (batch=shard_size per engine); this is the single-core (shard=
                # group_size) case.
                # One attention call per KV head: its group_size query heads are
                # contiguous rows of FLASH_Q (and of FLASH_OUTPUT), and its K/V
                # are its own cache block. A single KV head is one iteration.
                for _kvh in range(self.num_kv_heads):
                    _q_off = _kvh * self.group_size * cur_head_dim * self.bytes_per_element
                    _kv_off = _kvh * self._kv_head_stride_for_layer[kv_layer_for_attn]
                    _q_addr = self.LAYER0_FLASH_Q_DRAM + _q_off
                    _out_addr = self.LAYER0_FLASH_OUTPUT_DRAM + _q_off
                    _k_base = kv_k_base + _kv_off
                    _v_base = kv_v_base + _kv_off
                    if _dec_sched is None:
                        self.unified_attention_core(softmax_epsilon=self.softmax_epsilon,
                            batch=self.group_size,
                            aligned_seq_len=self.MAX_CONTEXT_SIZE,
                            head_dim=cur_head_dim,
                            Q_DRAM_ADDR=_q_addr,
                            K_DRAM_ADDR=_k_base,
                            V_DRAM_ADDR=_v_base,
                            BIAS_DRAM_ADDR=bias_addr_layer,
                            OUTPUT_DRAM_ADDR=_out_addr,
                            SCRATCH_DRAM_ADDR=self.LAYER0_FLASH_SCRATCH_DRAM,
                            IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                            gpr_batch_reg=gpr_group_size,
                            gpr_aligned_seq_len_reg=self.gpr_aligned_seq_len,
                            q_scale=1.0,
                        )
                    else:
                        # Inlined unified_attention_core, same scratch carve it uses
                        # internally: V^T first, then the score/probability matrix.
                        _v_t_addr = self.LAYER0_FLASH_SCRATCH_DRAM
                        _score_addr = (_v_t_addr + cur_head_dim * self.MAX_CONTEXT_SIZE
                                       * self.bytes_per_element)
                        _hd_reg = self.alloc_isa_reg()
                        self.generate_instruction_add_set(_hd_reg, cur_head_dim)

                        _dec_sched.release()
                        # Engine 0: Q@K^T + bias + softmax. matmat B is [N,K], so B=K gives
                        # Q@K^T. The BIAS is NOT sharded -- only engine 0 touches it.
                        # Gemma's attention scale is exactly 1.0, so the Q pre-scale that
                        # unified_attention_core would emit is a multiply by one; dropped.
                        self.matmat_mul_core(
                            M=self.group_size, K=cur_head_dim, N=self.MAX_CONTEXT_SIZE,
                            A_DRAM_ADDR=_q_addr,
                            B_DRAM_ADDR=_k_base,
                            OUTPUT_DRAM_ADDR=_score_addr,
                            softmax_enable=True, softmax_epsilon=self.softmax_epsilon,
                            C_DRAM_ADDR=bias_addr_layer, bias_mode="full_matrix",
                            gpr_M_reg=gpr_group_size, gpr_K_reg=_hd_reg,
                            gpr_N_reg=self.gpr_aligned_seq_len)

                        # Workers: each transposes its row slice of V into the matching
                        # column slice of the shared V^T. The IDENTITY matrix is read-only
                        # and shared -- DRAM is flat, the per-engine BASE_ADDR only selects
                        # control registers, so every engine reads the one copy.
                        for _wi in _dec_sched.worker_indices():
                            _dec_sched.begin_worker_round(_wi)
                            _w = _dec_sched.engines[_wi]
                            _rg = _attn_regs[_wi - 1]
                            # SKIP when this worker has no rows this token. A short KV has
                            # fewer 64-row blocks than there are workers, and the trailing
                            # ones then get nothing -- but M=0 HANGS the transpose (its row
                            # loop never terminates), so they must branch over it rather than
                            # run it empty. They still execute the round's handshake, which is
                            # what keeps the group in step.
                            _jz_at = _w.capture_count
                            _w.generate_instruction_jump_abs_jz(0, _rg["rows"])  # patched below
                            _in = _w.alloc_isa_reg()
                            _out = _w.alloc_isa_reg()
                            # Input offset is m_off ROWS in, and a V row is cur_head_dim wide
                            # -- 512 on full-attention layers, 256 on sliding ones -- so it
                            # cannot be a per-token constant and is scaled here, per layer.
                            _w.generate_instruction_reg_mul_imm(
                                _in, _rg["row_off"],
                                ue_35bit_addr_shifter(cur_head_dim * self.bytes_per_element))
                            _w.generate_instruction_add_imm(
                                src_reg_idx=_in,
                                immediate_value=ue_35bit_addr_shifter(_v_base),
                                dst_reg_idx=_in)
                            _w.generate_instruction_add_imm(
                                src_reg_idx=_rg["out_off"],
                                immediate_value=ue_35bit_addr_shifter(_v_t_addr),
                                dst_reg_idx=_out)
                            _w.bf16_transpose_core(
                                M=self.MAX_CONTEXT_SIZE, N=cur_head_dim,
                                INPUT_DRAM_ADDR=_v_base, OUTPUT_DRAM_ADDR=_v_t_addr,
                                IDENTITY_DRAM_ADDR=self.IDENTITY_DRAM_ADDR,
                                gpr_M_reg=_rg["rows"],
                                gpr_input_addr=_in, gpr_out_addr=_out,
                                gpr_out_row_stride_reg=_rg["stride"])
                            _w.release_isa_reg()   # _out
                            _w.release_isa_reg()   # _in
                            # Land the skip on the instruction after the transpose. The
                            # program base is already final here -- finalize() writes the
                            # capture at exactly this get_program_dram_addr().
                            _w._patch_jump_immediate(_jz_at, ue_35bit_addr_shifter(
                                _w.get_program_dram_addr()
                                + _w.capture_count * INSTRUCTION_SIZE_BYTES))
                            _dec_sched.end_worker_round(_wi)
                        _dec_sched.join()

                        # Scores and V^T are both complete; P@V^T closes the chain, split
                        # over its N (= cur_head_dim). B is V^T stored [cur_head_dim, aligned],
                        # so an output column block is a contiguous ROW BLOCK of it. The OUTPUT
                        # block is strided though -- M = group_size > 1 -- so each engine writes
                        # IN PLACE at row stride cur_head_dim rather than into a private dense
                        # buffer, which keeps the result interleaved with no gather.
                        #
                        # ITS OWN ROUND: it reads both the scores and the FINISHED V^T, so it
                        # cannot ride in the transpose's round.
                        #
                        # cur_head_dim is 512 on full-attention layers and 256 on sliding ones,
                        # so the block count -- and with it how many engines take part -- is
                        # PER LAYER: 8 and 4 at multi_core=8. Engines past that emit nothing and
                        # just run the handshake.
                        _pv_op = mes.ColumnMatmatOp(
                            a_addr=_score_addr, b_addr=_v_t_addr,
                            out_addr=_out_addr,
                            M=self.group_size, N=cur_head_dim,
                            K_max=self.MAX_CONTEXT_SIZE,
                            max_engines=_dec_sched.num_engines,
                            bytes_per_element=self.bytes_per_element)
                        _pv_off0, _pv_cols0 = _dec_sched.column_matmat_shard(_pv_op, 0)
                        assert _pv_off0 == 0, "engine 0 must own the first P@V^T column block"
                        _dec_sched.release()
                        _pv_n_reg = self.alloc_isa_reg()
                        self.generate_instruction_add_set(_pv_n_reg, _pv_cols0)
                        self.matmat_mul_core(
                            M=self.group_size, K=self.MAX_CONTEXT_SIZE, N=_pv_cols0,
                            A_DRAM_ADDR=_score_addr, B_DRAM_ADDR=_v_t_addr,
                            OUTPUT_DRAM_ADDR=_out_addr,
                            gpr_M_reg=gpr_group_size,
                            gpr_K_reg=self.gpr_aligned_seq_len, gpr_N_reg=_pv_n_reg,
                            gpr_out_row_stride_reg=_hd_reg)
                        self.release_isa_reg()   # _pv_n_reg
                        for _wi in _dec_sched.worker_indices():
                            _dec_sched.begin_worker_round(_wi)
                            _n_off, _cols = _dec_sched.column_matmat_shard(_pv_op, _wi)
                            if _cols:
                                _w = _dec_sched.engines[_wi]
                                _rg = _attn_regs[_wi - 1]
                                _pm = _w.alloc_isa_reg()
                                _pn = _w.alloc_isa_reg()
                                _ps = _w.alloc_isa_reg()
                                _pb = _w.alloc_isa_reg()
                                _w.generate_instruction_add_set(_pm, self.group_size)
                                _w.generate_instruction_add_set(_pn, _cols)
                                _w.generate_instruction_add_set(_ps, cur_head_dim)
                                # B row block = v_t + n_off * aligned * bpe. The multiply is
                                # folded into the immediate as a WORD count, the same trick the
                                # batch-split bias offset uses: n_off*bpe is a multiple of 8
                                # because n_off is a multiple of 64.
                                _w.generate_instruction_reg_mul_imm(
                                    _pb, _rg["aligned"],
                                    ue_35bit_addr_shifter(_n_off * self.bytes_per_element))
                                _w.generate_instruction_add_imm(
                                    src_reg_idx=_pb,
                                    immediate_value=ue_35bit_addr_shifter(_v_t_addr),
                                    dst_reg_idx=_pb)
                                _w.matmat_mul_core(
                                    M=self.group_size, K=self.MAX_CONTEXT_SIZE, N=_cols,
                                    A_DRAM_ADDR=_score_addr, B_DRAM_ADDR=_v_t_addr,
                                    OUTPUT_DRAM_ADDR=(_out_addr
                                                      + _n_off * self.bytes_per_element),
                                    gpr_M_reg=_pm, gpr_K_reg=_rg["aligned"], gpr_N_reg=_pn,
                                    gpr_b_addr=_pb, gpr_out_row_stride_reg=_ps)
                                _w.release_isa_reg()   # _pb
                                _w.release_isa_reg()   # _ps
                                _w.release_isa_reg()   # _pn
                                _w.release_isa_reg()   # _pm
                            _dec_sched.end_worker_round(_wi)
                        _dec_sched.join()
                        self.release_isa_reg()   # _hd_reg
                live_attention_flops = self._dynamic_attention_flops(
                    self.num_q_heads, seq_len, cur_head_dim,
                    q_pre_scaled=_dec_sched is not None)
                total_flops += live_attention_flops
                decoder_attention_flops += live_attention_flops
                _checkpoint(f"L{layer_idx}_attention")

                # O projection: INT4, K=cur_q_size (actual per-layer attention output dim).
                # ITS OWN ROUND, not the Q/K/V one: its K spans the whole of
                # FLASH_OUTPUT, whose column blocks P@V^T spread across the engines, so
                # the input only exists once that round has joined. N=1536 is 24 blocks
                # of 64 -- 192 columns per engine at 8, an even split.
                _o_sw = _shards.get(("o", layer_idx))
                if _o_sw is None:
                    total_flops += _projection_core(M=1, K=cur_q_size, N=self.vector_length,
                        A_DRAM_ADDR=self.LAYER0_FLASH_OUTPUT_DRAM,
                        B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_QUANT + layer_off,
                        OUTPUT_DRAM_ADDR=self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                        data_type=TYPE.IF4,
                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_ATTN_PROJ_SCALE + layer_off,
                        )
                else:
                    _dec_sched.release()
                    total_flops += _emit_shard(self, _o_sw, 0,
                                               self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                                               self.LAYER0_FLASH_OUTPUT_DRAM)
                    total_flops += _dec_sched.worker_flops(_o_sw)
                    _emit_worker_round([(_o_sw, self.LAYER0_ATTN_PROJ_OUTPUT_DRAM,
                                         self.LAYER0_FLASH_OUTPUT_DRAM, False)])
                # Decode-only fused attention residual and FFN pre-normalization.
                _vec_a = 0x10000
                _vec_b = 0x90000
                self.accelerator_memory_to_sram(
                    self.LAYER0_ATTN_PROJ_OUTPUT_DRAM, _vec_a, self.vector_length)
                self.accelerator_memory_to_sram(
                    self.DRAM_ADDR_LAYER0_POST_NORM_GAMMA + layer_off,
                    _vec_b, self.vector_length)
                self.rms_norm_core(_vec_a, _vec_a, self.vector_length, _vec_b, epsilon=self.rms_norm_eps)
                total_flops += 4 * self.vector_length

                # Attention residual: use layer_input_addr (LAYER0_OUTPUT_DRAM
                # for layers > 0, LAYER0_INPUT_DRAM for layer 0) — same source
                # as the pre-norm above. This avoids the LAYER0_OUTPUT → LAYER0_INPUT
                # copy that used to run at the top of every layer.
                self.accelerator_memory_to_sram(
                    layer_input_addr, _vec_b, self.vector_length)
                self.eltwise_add_core(_vec_a, _vec_b, _vec_a, self.vector_length)
                self.sram_to_accelerator_memory(
                    _vec_a, self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                    self.vector_length)
                self.accelerator_memory_to_sram(
                    self.DRAM_ADDR_LAYER0_FFN_NORM_GAMMA + layer_off,
                    _vec_b, self.vector_length)
                self.rms_norm_core(_vec_a, _vec_a, self.vector_length, _vec_b, epsilon=self.rms_norm_eps)
                total_flops += 4 * self.vector_length
                self.sram_to_accelerator_memory(
                    _vec_a, self.LAYER0_PRE_MLP_NORM_DRAM,
                    self.vector_length)

                _checkpoint(f"L{layer_idx}_o_proj")

                # MLP gate + up: ONE round. Both read PRE_MLP_NORM and write
                # their own output, so an engine stays in its own lane across the
                # pair and no barrier is needed between them.
                _gate_sw = _shards.get(("gate", layer_idx))
                _up_sw = _shards.get(("up", layer_idx))
                _mlp_ops = [(sw, out, self.LAYER0_PRE_MLP_NORM_DRAM, gelu)
                            for sw, out, gelu in
                            ((_gate_sw, self.LAYER0_MLP_GATE_DRAM, True),
                             (_up_sw, self.LAYER0_MLP_UP_DRAM, False))
                            if sw is not None]
                if _mlp_ops:
                    _dec_sched.release()
                if _gate_sw is None:
                    total_flops += _projection_core(M=1, K=self.vector_length, N=cur_mlp,
                        A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                        B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_QUANT + layer_off,
                        OUTPUT_DRAM_ADDR=self.LAYER0_MLP_GATE_DRAM,
                        data_type=TYPE.IF4,
                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_GATE_SCALE + layer_off,
                        gelu_enable=True,
                        )
                else:
                    total_flops += _emit_shard(self, _gate_sw, 0, self.LAYER0_MLP_GATE_DRAM,
                                               self.LAYER0_PRE_MLP_NORM_DRAM, gelu=True)
                    total_flops += _dec_sched.worker_flops(_gate_sw)
                if _up_sw is None:
                    total_flops += _projection_core(M=1, K=self.vector_length, N=cur_mlp,
                        A_DRAM_ADDR=self.LAYER0_PRE_MLP_NORM_DRAM,
                        B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_QUANT + layer_off,
                        OUTPUT_DRAM_ADDR=self.LAYER0_MLP_UP_DRAM,
                        data_type=TYPE.IF4,
                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_UP_SCALE + layer_off,
                        )
                else:
                    total_flops += _emit_shard(self, _up_sw, 0, self.LAYER0_MLP_UP_DRAM,
                                               self.LAYER0_PRE_MLP_NORM_DRAM)
                    total_flops += _dec_sched.worker_flops(_up_sw)
                # Close BEFORE the multiply: it reads both vectors whole.
                if _mlp_ops:
                    _emit_worker_round(_mlp_ops)

                self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_GATE_DRAM, sram_address=0x10000, element_size=cur_mlp)
                self.accelerator_memory_to_sram(accelerator_dram_address=self.LAYER0_MLP_UP_DRAM, sram_address=0x90000, element_size=cur_mlp)
                self.eltwise_mul_core(vector_A_sram_start_addr=0x10000, vector_B_sram_start_addr=0x90000, vector_C_sram_wb_addr=0x10000, element_size=cur_mlp)
                self.sram_to_accelerator_memory(sram_address=0x10000, accelerator_dram_address=self.LAYER0_MLP_MULT_DRAM, element_size=cur_mlp)

                # MLP down: ITS OWN round. Its K spans the whole gate*up product,
                # which only exists after the master's multiply above, so it cannot
                # ride in the gate/up round.
                _down_sw = _shards.get(("down", layer_idx))
                _down_k = (self._ensure_prefill_down_k_shards(_dec_sched, layer_size)
                           if _dec_sched is not None and self._tiled_map else None)
                _down_partials = None
                if _down_k is not None:
                    # K-SPLIT: engine e contracts its lane of the product (one
                    # row, so a contiguous slice of MLP_MULT) with its K-slice of
                    # down into a private [1, vector_length] partial; the master
                    # sums the partials straight into the post-MLP norm below.
                    _lane = cur_mlp // _dec_sched.num_engines
                    _down_partials = self._ensure_prefill_mlp_lane_buffers()["down"]
                    _dec_sched.release()
                    for _e in range(_dec_sched.num_engines):
                        if _e:
                            _dec_sched.begin_worker_round(_e)
                        _ue = _dec_sched.engines[_e]
                        _d_addr, _s_addr = _down_k[layer_idx][_e]
                        _d_slabs = _st_slabs.get((f"down_k_L{layer_idx}", _e))
                        if _d_slabs is not None:    # a Strassen lane, stored as input-column slabs
                            self._st_slab_matmul(
                                _ue, _e, 1, _lane, self.vector_length,
                                self.LAYER0_MLP_MULT_DRAM + _e * _lane * self.bytes_per_element,
                                _d_slabs, _down_partials[_e])
                        else:
                            _ue.quantized_matmat_core(
                                M=1, K=_lane, N=self.vector_length,
                                A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM + _e * _lane * self.bytes_per_element,
                                B_DRAM_ADDR=_d_addr, OUTPUT_DRAM_ADDR=_down_partials[_e],
                                SCALE_DRAM_ADDR=_s_addr, data_type=TYPE.IF4)
                        if _e:
                            _dec_sched.end_worker_round(_e)
                    _dec_sched.join()
                    total_flops += 2 * cur_mlp * self.vector_length
                elif _down_sw is None:
                    total_flops += _projection_core(M=1, K=cur_mlp, N=self.vector_length,
                        A_DRAM_ADDR=self.LAYER0_MLP_MULT_DRAM,
                        B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_QUANT + layer_off,
                        OUTPUT_DRAM_ADDR=self.LAYER0_MLP_DOWN_DRAM,
                        is_B_quantized=True,
                        data_type=TYPE.IF4,
                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LAYER0_MLP_DOWN_SCALE + layer_off,
                        gpr_M_reg=gpr_one,
                        )
                else:
                    _dec_sched.release()
                    total_flops += _emit_shard(self, _down_sw, 0, self.LAYER0_MLP_DOWN_DRAM,
                                               self.LAYER0_MLP_MULT_DRAM)
                    total_flops += _dec_sched.worker_flops(_down_sw)
                    _emit_worker_round([(_down_sw, self.LAYER0_MLP_DOWN_DRAM,
                                         self.LAYER0_MLP_MULT_DRAM, False)])
                # Decode-only fused MLP post-normalization + residual. Keep the
                # normalized MLP-down vector in SRAM through the residual add,
                # removing the post-MLP-norm DRAM write/read pair.
                if _down_partials is not None:
                    # Sum the K-split partials into _vec_a (engine order, as
                    # prefill's reduce_add does).
                    self.accelerator_memory_to_sram(
                        _down_partials[0], _vec_a, self.vector_length)
                    for _part in _down_partials[1:]:
                        self.accelerator_memory_to_sram(_part, _vec_b, self.vector_length)
                        self.eltwise_add_core(_vec_a, _vec_b, _vec_a, self.vector_length)
                    total_flops += (len(_down_partials) - 1) * self.vector_length
                else:
                    self.accelerator_memory_to_sram(
                        self.LAYER0_MLP_DOWN_DRAM, _vec_a, self.vector_length)
                self.accelerator_memory_to_sram(
                    self.DRAM_ADDR_LAYER0_POST_FFW_NORM_GAMMA + layer_off,
                    _vec_b, self.vector_length)
                self.rms_norm_core(_vec_a, _vec_a, self.vector_length, _vec_b, epsilon=self.rms_norm_eps)
                total_flops += 4 * self.vector_length
                self.accelerator_memory_to_sram(
                    self.LAYER0_POST_ATTN_RESIDUAL_DRAM,
                    _vec_b, self.vector_length)
                self.eltwise_add_core(_vec_a, _vec_b, _vec_a, self.vector_length)
                self.sram_to_accelerator_memory(
                    _vec_a, self.LAYER0_OUTPUT_DRAM, self.vector_length)

                _checkpoint(f"L{layer_idx}_mlp")

                # Per-layer input injection (NEW for Gemma4 E2B) - decoder uses seq_len=1
                total_flops += self.matmat_mul_core(
                    M=1, K=self.vector_length, N=self.per_layer_input_dim,
                    A_DRAM_ADDR=self.LAYER0_OUTPUT_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PER_LAYER_GATE + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM,
                    gelu_enable=True, gpr_M_reg=gpr_one)
                per_layer_input_addr = (
                    self.PER_LAYER_INPUTS_DRAM
                    + layer_idx * self.per_layer_input_dim * self.bytes_per_element)
                total_flops += self.eltwise_core_dram(
                    M=1, N=self.per_layer_input_dim,
                    dram_a=self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM,
                    dram_b=per_layer_input_addr,
                    dram_out=self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM,
                    mode=UE_MODE.ELTWISE_MUL, gpr_M_reg=gpr_one)
                total_flops += self.matmat_mul_core(
                    M=1, K=self.per_layer_input_dim, N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_PER_LAYER_GATE_OUTPUT_DRAM,
                    B_DRAM_ADDR=self.DRAM_ADDR_LAYER0_PER_LAYER_PROJ + layer_off,
                    OUTPUT_DRAM_ADDR=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                    gpr_M_reg=gpr_one)
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps,
                    M=1, N=self.vector_length,
                    A_DRAM_ADDR=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                    OUTPUT_DRAM_ADDR=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                    GAMMA_DRAM_ADDR=self.DRAM_ADDR_LAYER0_POST_PER_LAYER_NORM_GAMMA + layer_off,
                    gpr_M_reg=gpr_one)
                total_flops += self.eltwise_core_dram(
                    M=1, N=self.vector_length,
                    dram_a=self.LAYER0_OUTPUT_DRAM,
                    dram_b=self.LAYER0_PER_LAYER_PROJ_OUTPUT_DRAM,
                    dram_out=self.LAYER0_OUTPUT_DRAM,
                    mode=UE_MODE.ELTWISE_ADD, gpr_M_reg=gpr_one)
                total_flops += self.eltwise_core_dram(
                    M=1, N=self.vector_length,
                    dram_a=self.LAYER0_OUTPUT_DRAM,
                    dram_b=None,
                    dram_out=self.LAYER0_OUTPUT_DRAM,
                    mode=UE_MODE.MUL_BROADCAST,
                    scalar=self._layer_scalars[layer_idx],
                    gpr_M_reg=gpr_one)

                _checkpoint(f"L{layer_idx}_inject")

            if layer_size == self.LAYER_SIZE:
                total_flops += self.rms_norm_core_dram(epsilon=self.rms_norm_eps, M=1, N=self.vector_length, A_DRAM_ADDR=self.LAYER0_OUTPUT_DRAM,
                    OUTPUT_DRAM_ADDR=self.OUTPUT_NORM_DRAM, GAMMA_DRAM_ADDR=self.DRAM_ADDR_OUTPUT_NORM_GAMMA,
                    gpr_M_reg=gpr_one)
                # LM head: its own round, after the final norm has produced the
                # input. Writeback stays ENABLED -- global_argmax() reads the
                # candidate logits back, because each engine's argmax register
                # reports an index into its OWN column block with no value to
                # compare across engines.
                _lm_sw = getattr(self, "_decode_lm_shard", None) if _dec_sched else None
                if _lm_sw is None:
                    total_flops += _projection_core(M=1, K=self.vector_length, N=self.EMBEDDING_ELEMENTS,
                        A_DRAM_ADDR=self.OUTPUT_NORM_DRAM,
                        B_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_QUANT,
                        OUTPUT_DRAM_ADDR=self.LOGITS_DRAM,
                        is_B_quantized=True,
                        data_type=TYPE.IF4,
                        SCALE_DRAM_ADDR=self.DRAM_ADDR_LM_HEAD_SCALE,
                        )
                else:
                    _dec_sched.release()
                    total_flops += _emit_shard(self, _lm_sw, 0, self.LOGITS_DRAM,
                                               self.OUTPUT_NORM_DRAM)
                    total_flops += _dec_sched.worker_flops(_lm_sw)
                    _emit_worker_round([(_lm_sw, self.LOGITS_DRAM,
                                         self.OUTPUT_NORM_DRAM, False)])
                _checkpoint("lm_head")

            # Advance decode_pos for next token. The host's preamble only
            # sets gpr_seq_len once at the very first decode step; each
            # subsequent step the program self-increments.
            self.generate_instruction_add_inc(self.gpr_seq_len)
            self.generate_instruction_halt()
            self.release_isa_reg()  # gpr_group_size
            self.release_isa_reg()  # gpr_one
            instr_count = self.capture_count - count_at_start
            self._loud(f"    decoder segment ({instr_count} instr) done in {time.perf_counter()-seg_t0:.1f}s")
        program_sizes = [instr_count * 32]
        total_flops_list = [total_flops]
        self._decoder_non_attention_flops = int(
            total_flops - decoder_attention_flops)
        self._decoder_checkpoints = checkpoints
        self._set_silent(False)
        return None, program_sizes, total_flops_list

    def _align_dispatch_entry(self) -> int:
        """Pad capture before recording an externally dispatched entry."""
        address = self.get_program_dram_addr() + self.capture_count * INSTRUCTION_SIZE_BYTES
        if address % (2 * INSTRUCTION_SIZE_BYTES):
            self.generate_instruction_nop()
            address += INSTRUCTION_SIZE_BYTES
        return address

    def _dispatch_program(self, gpr_sets: list[tuple[int, int]],
                          target_addr: int | None,
                          timeout: float = 50.0, flops: float | None = None):
        """Build and execute a one-shot dispatch preamble at the fixed scratch
        slot ``self._preamble_addr`` (which sits past every cached program).

        The preamble sets each (reg, value) in ``gpr_sets`` via add_set, then:
          - if ``target_addr`` is given, jump_abs into that cached program
            (which ends in its own HALT); or
          - if ``target_addr`` is None, HALT immediately (used to prime a gpr
            with no program to run).

        This is the gemma3 dispatch idiom: the preamble is always rewritten to
        the SAME address and never advances the program cursor, so it can never
        clobber the prefill or decoder programs. Returns program_execute's
        (latency, flop_rate).
        """
        if target_addr is not None and target_addr % (2 * INSTRUCTION_SIZE_BYTES):
            raise ValueError(f"Gemma E2B dispatch entry 0x{target_addr:X} must be 64-byte aligned; recompile the program image")
        self.clear_inst_id()
        self.start_capture()
        for reg, val in gpr_sets:
            self.generate_instruction_add_set(reg, val)
        if target_addr is not None:
            self.generate_instruction_jump_abs(ue_35bit_addr_shifter(target_addr))
        else:
            self.generate_instruction_halt()
        self.stop_capture()
        self.write_captured_instructions_to_dram(self._preamble_addr)
        self.clear_capture_buffer()
        return self.program_execute(self._preamble_addr, timeout=timeout, flops=flops)

    def run_decoder(self, decoder_program_sizes: list[int], decoder_base_addr: int, token_id: int, flops_per_token: list[int] | None = None,
                    max_new_tokens: int | None = None) -> dict:
        """Run decode loop with dynamic PBI.

        Single decoder program — same address every token. gpr_seq_len is
        primed ONCE before the first decode step to the current decode_pos
        (= prompt length); the captured program's trailing add_inc(gpr_seq_len)
        advances it automatically for subsequent tokens. gpr_aligned_seq_len
        is re-set each step because K context length grows by 1 token and may
        cross a UE_VECTOR_SIZE boundary.
        """
        if token_id is None:
            print("No last token available for decode.")
            return {}

        max_seq_len = self.MAX_CONTEXT_SIZE
        limit = max_new_tokens if max_new_tokens is not None else getattr(self, "max_new_tokens", None)
        if limit is not None:
            if not isinstance(limit, int) or limit < 1:
                raise ValueError("max_new_tokens must be a positive integer")
            max_seq_len = min(max_seq_len, self.seq_len + limit)
        total_latency, total_flop_rate = 0, 0
        total_flops_issued = 0   # sum of the per-token FLOP counts passed to the HW (accounting)
        # Single program (dynamic PBI). Ignore decoder_program_sizes length.
        prog_addr = decoder_base_addr
        flops_per_token_scalar = flops_per_token[0] if flops_per_token else None

        # Pure greedy decode. GEMMA4_PENALTY=1 is rejected in __init__ until
        # dynamic streaming quantized_matmat_core supports broadcast bias.

        # Prime gpr_seq_len to the current decode_pos (= prompt length, since
        # self.seq_len reflects the prompt at this point). Subsequent steps
        # rely on the program's add_inc to advance it. A HALT-terminated
        # preamble (no program to run) just latches the register on the HW.
        self._dispatch_program([(self.gpr_seq_len, self.seq_len)], None, timeout=10.0)

        # Multi-core decode: upload each worker's decode image and clear stale
        # flags once. A worker's program covers one whole decode step and ends in
        # HALT, so it is relaunched every step below, like the master's.
        _dec_sched = self._ensure_lm_scheduler()
        _dec_worker_addrs = []
        if _dec_sched is not None:
            for engine_idx, worker in enumerate(_dec_sched.workers, start=1):
                w_meta, w_bytes = self._get_program_section(
                    f"decode_worker{engine_idx}", False)
                if w_meta is None:
                    raise FileNotFoundError(
                        f"decode_worker{engine_idx} section not found in the combined "
                        f"programs bin; recompile the program image")
                w_addr = int(w_meta["dram_base"], 16)
                worker._next_program_dram_addr = w_addr
                worker.dma_write(DMA_DEVICE_H2C, w_addr, w_bytes, len(w_bytes))
                # ADVANCE PAST THE IMAGE. preclear_flags() below writes its tiny
                # clear+halt program at each engine's CURRENT program cursor; left
                # pointing at this image, the preclear lands on top of it. The
                # worker would then run flag_clear+halt, exit immediately, and the
                # master would wait forever at its first CHECK_SET.
                worker.allocate_program_dram(len(w_bytes))
                _dec_worker_addrs.append(w_addr)
            # A run killed mid-rendezvous leaves flags raised; the first release
            # would then sail through and read a half-written Q vector.
            _dec_sched.preclear_flags()
            print(f"[Decode] {_dec_sched.num_engines} engines, worker images at "
                  f"{', '.join(f'0x{a:X}' for a in _dec_worker_addrs)}", flush=True)
        print("\n------------------------------ DECODE START ------------------------------\n", flush=True)

        # Live decode status bar (mirrors llama3.2_1b / gemma4_e4b): pin the bottom
        # terminal row via an ANSI scroll region; generated tokens stream above it
        # while a tokens/s counter refreshes in place. All output is on stdout
        # (tokens scroll inside rows 1..rows-1; the status writes row `rows` with
        # cursor save/restore), so nothing clobbers the streamed text. TTY-only
        # (skipped when piped/redirected).
        import shutil
        _dec_start_seq = self.seq_len
        _dec_timer = time.perf_counter()
        _first_tok_hw_us = None  # FPGA latency of the 1st decoded token → peak tok/s
        _decoded_n = 0         # number of decode steps (for average tok/s)
        _decoded_ids = []      # generated token ids (for the run-summary decoded text)
        _use_status = sys.stdout.isatty()
        def _status_setup():
            rows = shutil.get_terminal_size().lines
            sys.stdout.write(f"\033[1;{rows - 1}r")   # scroll region = rows 1..rows-1
            sys.stdout.write(f"\033[{rows - 1};1H")   # park cursor at bottom of region
            sys.stdout.flush()
        def _status_update():
            rows = shutil.get_terminal_size().lines
            n = self.seq_len - _dec_start_seq
            elapsed = time.perf_counter() - _dec_timer
            rate = n / elapsed if elapsed > 0 else 0.0
            sys.stdout.write("\0337")                  # save cursor
            sys.stdout.write(f"\033[{rows};1H\033[2K") # bottom row, clear it
            sys.stdout.write(f" decoding… {n} tokens  (pos {self.seq_len}/{self.MAX_CONTEXT_SIZE})  "
                             f"{elapsed:.1f}s  {rate:.1f} tok/s")
            sys.stdout.write("\0338")                  # restore cursor
            sys.stdout.flush()
        def _status_teardown():
            rows = shutil.get_terminal_size().lines
            sys.stdout.write("\033[r")                 # reset scroll region
            sys.stdout.write(f"\033[{rows};1H\033[2K") # clear the status row
            sys.stdout.flush()
        if _use_status:
            _status_setup()

        while self.seq_len < max_seq_len:
            self._set_silent(True)
            _tok_t0 = time.perf_counter()               # per-token wall-clock start
            self.seq_len += 1
            decode_pos = self.seq_len - 1               # 0-based pos of token now being computed
            aligned_seq_len = ((self.seq_len + 63) // 64) * 64
            try:
                live_flops_per_token = self._decoder_flops_for_aligned_seq_len(
                    aligned_seq_len)
            except RuntimeError:
                # Backward compatibility for older program metadata.
                live_flops_per_token = flops_per_token_scalar

            embedding_tensor = self.get_embedding_for_tokens([token_id])
            self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, embedding_tensor)
            per_layer_embed = self._lookup_per_layer_embeddings([token_id])
            self.dma_to_accelerator_memory(
                self.PER_LAYER_EMBED_DRAM,
                per_layer_embed)

            # Build BOTH decode bias matrices. unified_attention_core uses
            # bias_mode="full_matrix", and decoder batch is group_size Q heads.
            full_bias_row = torch.full((self.group_size, aligned_seq_len), -1e36, dtype=torch.bfloat16)
            full_bias_row[:, :self.seq_len] = 0.0
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_FULL_DRAM, full_bias_row)
            if self.seq_len <= self.sliding_window:
                sliding_bias_row = full_bias_row
            else:
                sliding_bias_row = torch.full((self.group_size, aligned_seq_len), -1e36, dtype=torch.bfloat16)
                window_start = self.seq_len - self.sliding_window
                sliding_bias_row[:, window_start:self.seq_len] = 0.0
            self.dma_to_accelerator_memory(self.LAYER0_FLASH_BIAS_SLIDING_DRAM, sliding_bias_row)

            if _dec_sched is not None:
                # Workers first: each parks on the master's first release, so they
                # must already be running before the master reaches it.
                self.start_decode_workers(_dec_sched, _dec_worker_addrs,
                                          aligned_seq_len)
            # Dynamic-PBI dispatch: re-set the attention length (K context grows
            # each step, may cross a 64-align boundary), then jump into the
            # cached decoder program. gpr_seq_len was primed once above and is
            # advanced by the decoder's trailing add_inc.
            latency, flop_rate_program = self._dispatch_program(
                [(self.gpr_aligned_seq_len, aligned_seq_len)],
                prog_addr, timeout=300.0, flops=live_flops_per_token)
            if _dec_sched is not None:
                # DRAIN BEFORE THE NEXT TOKEN. _dispatch_program waits only for the
                # MASTER to halt; a worker is at most a HALT behind, but nothing has
                # waited for that HALT to retire. start_workers() on the next token
                # would then be issued to a still-busy engine, which does not raise
                # -- it desyncs the group. Prefill drains its workers the same way.
                for _w in _dec_sched.workers:
                    _w.wait_queue(300.0)
            total_latency += latency
            total_flop_rate += flop_rate_program
            if total_flops_issued is not None and isinstance(live_flops_per_token, (int, float)):
                total_flops_issued += live_flops_per_token
            else:
                total_flops_issued = None      # a step had no count: report no total
            # HW argmax of the streaming LM-head logits. When the head is
            # sharded, each engine's register holds an index into ITS OWN column
            # block and the hardware exposes no max VALUE, so the global winner is
            # found by reading back the N candidate logits and comparing them --
            # N tiny reads per token, not the 512 KB a full-logits readback costs.
            _lm_sw = getattr(self, "_decode_lm_shard", None)
            token_id = (_dec_sched.global_argmax(_lm_sw, self.LOGITS_DRAM)
                        if _dec_sched is not None and _lm_sw is not None
                        else self.get_arg_max_index())
            token_char = self.tokenizer.decode([token_id])
            self._set_silent(False)

            _tok_dt = time.perf_counter() - _tok_t0
            if _first_tok_hw_us is None:
                # PEAK IS AN FPGA NUMBER. `latency` is this token's hardware
                # execution counter in microseconds (report_latency_in_us via
                # program_execute), so it excludes every host-side cost in this
                # loop -- the embedding lookups, the two bias uploads, the worker
                # preambles and drains, the argmax readback and the tokenizer.
                # Those belong in the AVERAGE, which is wall-clock by design;
                # putting them in the peak would report host overhead as though
                # it were accelerator speed, and would make the number move with
                # unrelated host work.
                _first_tok_hw_us = latency
            _decoded_n += 1

            if token_id in [1, self._end_of_turn_token_id]:
                if _use_status:
                    _status_teardown()
                print(f"\nStop token {token_id} reached.")
                break
            _decoded_ids.append(token_id)
            print(token_char, end="", flush=True)
            if _use_status:
                _status_update()
            # Optional per-token hook (the web server streams through it):
            # on_token(token_id, text) -> True stops generation here.
            _on_token = getattr(self, "on_token", None)
            if _on_token is not None and _on_token(token_id, token_char):
                if _use_status:
                    _status_teardown()
                break
        else:
            if _use_status:
                _status_teardown()
        # Decode-speed report (matches the Qwen comparison table format).
        _elapsed = time.perf_counter() - _dec_timer
        # peak  = 1st token, FPGA hardware counter  (comparable with --profile's
        #         "Decode HW throughput", which sums the same counter per segment)
        # average = every token, host wall clock    (what a user actually waits)
        _peak = (1e6 / _first_tok_hw_us) if _first_tok_hw_us else 0.0
        _avg = (_decoded_n / _elapsed) if _elapsed > 0 else 0.0
        print(f"\nDecode speed: peak (1st token, HW) {_peak:.2f} tok/s, "
              f"average (wall clock) {_avg:.2f} tok/s  "
              f"({_decoded_n} tokens in {_elapsed:.2f}s)")
        # Stash decode metrics for the run-summary writer (write_run_summary).
        self._decode_peak_toks = _peak
        self._decode_avg_toks = _avg
        self._decode_e2e_s = _elapsed
        self._decode_generated_n = _decoded_n
        self._decode_total_flop_rate = total_flop_rate
        self._decode_total_flops = total_flops_issued
        self._decode_hw_latency_us = total_latency
        self._decoded_token_ids = list(_decoded_ids)
        # The last sampled token was never fed back, so its K/V is not in the
        # cache: a continued conversation feeds it first (self.seq_len is the
        # number of cached positions).
        self._decode_last_token_id = int(token_id)
        try:
            self._decoded_text = self.tokenizer.decode(_decoded_ids, skip_special_tokens=False)
        except Exception:
            self._decoded_text = None
        return self.seq_len, total_latency, total_flop_rate
