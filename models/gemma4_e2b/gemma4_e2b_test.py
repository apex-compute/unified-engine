#!/usr/bin/env python3
"""
Gemma4 E2B LM inference on the Apex accelerator: prefill + decode.

Pure LM path, refactored out of gemma4_e2b_test.py into a clean, single-purpose
module. The vision and audio encoders are intentionally NOT here yet -- they
will be layered back on top of this base once each is cleaned up. For the
current combined LM + vision + audio implementation see gemma4_e2b_test.py.

  - Config from gemma4_e2b_config.json; weights from a single combined bin
    (gemma4_e2b_bin/params.bin), generated from the HF model if missing.
  - compile_gemma4() captures the prefill (at the real prompt seq_len) and the
    decoder into one combined image on disk (gemma4_e2b_bin/programs.bin);
    run_gemma4() loads it into program DRAM and dispatches prefill, then the
    decode loop, through a shared preamble (gemma3-style compile → run split).

Usage:
  python gemma4_e2b_test.py
  python gemma4_e2b_test.py --prompt "your prompt"
  python gemma4_e2b_test.py --dev xdma0 [--cycle 5.042]

Fixed layout: this script, gemma4_e2b_config.json, and gemma4_e2b_bin/ live in
the same folder; user_dma_core.py is two folders up (repo root), added to
sys.path.
"""

import gc
import hashlib
import json
import os
import sys

# Disable the HF Hub Xet backend during weight-bin generation (avoids its extra
# memory/process overhead; see gemma4 params.bin memory-optimization work).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# This file's folder: gemma4_e2b_bin/ and *.json live here. user_dma_core is
# two levels up (repo root).
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# The model variant this process runs. gemma4_e4b/gemma4_e4b_test.py runs the
# same code as E4B by calling set_model_variant() before main(): the config is
# <dir>/<name>_config.json, artifacts live under <name>_bin/, and summaries are
# named <name>_test_*.md.
MODEL_NAME = "gemma4_e2b"
MODEL_TITLE = "Gemma4 E2B"


def set_model_variant(name: str, script_dir: str, title: str) -> None:
    """Point this module at another Gemma 4 variant's directory (see MODEL_NAME)."""
    global SCRIPT_DIR, MODEL_NAME, MODEL_TITLE
    SCRIPT_DIR, MODEL_NAME, MODEL_TITLE = script_dir, name, title
sys.path.insert(0, os.path.dirname(os.path.dirname(SCRIPT_DIR)))

import torch
from transformers import AutoModelForImageTextToText
from huggingface_hub import snapshot_download
import time
import user_dma_core
from user_dma_core import DMA_DEVICE_H2C, UE_VECTOR_SIZE, set_dma_device
from user_dma_core import UnifiedEngine
from user_dma_core import ue_35bit_addr_shifter
from user_dma_core import INSTRUCTION_SIZE_BYTES
from ue_sram import bank_rows, hw_rows
from multi_engine_shard import (MULTICORE_WINDOW_BYTES, PRIVATE_ALIGN,
                                MultiEngineScheduler, PrivateArena,
                                dram_interleaved, model_multicore_layout,
                                require_multicore_dram, tiled_window_bases)
import gemma4_e2b_model_flops as _model_flops
from models.profile_report import (annotate_execution, measurement,
                                   write_profile_markdown)

# Non-tiled multicore runs reserve a contiguous 2 GiB model map and ask the
# board allocator for controller-aware private windows. Eight-engine Alveo
# and two-engine Kintex runs use a tiled map, with shared storage carved
# from its private-window tails.
# Single-core keeps the historical Gemma4 layout (model in the upper 2 GB, no
# private windows at all).
MULTI_CORE_MAX_ENGINES = 12
# One source of truth for the window size: the library owns the policy
# (multi_engine_shard.MULTICORE_WINDOW_BYTES); this is the local name.
MULTI_CORE_ENGINE_WINDOW_BYTES = MULTICORE_WINDOW_BYTES
MULTI_CORE_MODEL_BASE = 0x180000000
MULTI_CORE_DRAM_LIMIT = 0x200000000
MULTI_CORE_MODEL_REBASE = MULTI_CORE_MODEL_BASE - user_dma_core.DRAM_START_ADDR

# ==========================================================================
# THE TILED MAP: EIGHT 1 GiB WINDOWS THAT COVER THE WHOLE DEVICE
# ==========================================================================
# At --multi-core 8 on an Alveo the map above wastes the board. Its windows are
# 512 MiB and stop at 4 GiB, the model sits at [6, 8) GiB, and [4, 6) GiB
# belongs to nobody -- 2 GiB idle. Worse, the window is where decode's private
# weight shards live, so the size that is capped is the one that matters.
#
# The tiled map gives every core one 1 GiB window -- one whole HBM switch
# region, so the eight of them neither crowd nor leave anything behind
# (multi_engine_shard.tiled_window_bases owns the per-board answer). The windows
# then COVER the device, which means there is no separate model map left: the
# shared weights and the tensor arena are carved from the empty tails of the
# windows, and PrivateArena arbitrates the private cursor (bumping up) against
# the shared one (bumping down) so neither can land on the other.
#
# WHAT EACH CORE'S 1 GiB HOLDS
#   weights   944 MiB   private decode shards bump UP from the base;
#                       the shared pool bumps DOWN from the top
#   ISA        16 MiB   master (core 0: vision + LM) or worker
#   tensor     64 MiB   per-engine scratch: vision attn 13.12 + prefill MLP
#                       lanes 6 + prefill attention 16 (see TILED_TENSOR_BYTES)
#
# WHAT IS SHARED, AND WHY IT FITS. Private decode shards are ~193 MiB/core (the
# whole 1544 MiB weight set, N-sharded eight ways), leaving ~799 MiB of tail per
# core -- 6.2 GiB of pool against 1544 MiB of shared weights plus one 480 MiB
# tensor arena. The binding constraint is not the total but CONTIGUITY, since a
# shared object lives inside ONE window: the largest are the 480 MiB tensor
# extent and the 192 MiB lm_head blob, both well inside a single tail.
#
# THE TENSOR ARENA STAYS ONE CONTIGUOUS EXTENT. Vision top-places its 77.5 MiB
# of weights at the arena top and grows scratch up from the bottom towards them
# (gemma4_e2b_vision.py:114), and audio needs 156.4 MiB the same way. That is a
# contiguous-arena design, so it gets a contiguous extent carved at init rather
# than per-buffer placement, and every existing tensor address survives.
# HOW MANY ENGINES THE TILED MAP SERVES IS THE LIBRARY'S ANSWER, NOT A
# CONSTANT HERE. multi_engine_shard.tiled_window_bases() knows how many 1 GiB
# controller regions the board has -- eight on the 8 GiB U55C image, sixteen on
# the 16 GiB one, which is a region for every engine -- and refuses the counts
# it cannot serve. This is only the floor below which the map buys nothing.
TILED_MAP_MIN_ENGINES = 8
TILED_WINDOW_BYTES = 0x4000_0000           # 1 GiB per core, one memory controller
TILED_ISA_BYTES = 16 * 2**20               # per-core ISA slice, inside the window
# Kintex 2-core: each worker carries half a stage, and the audio encoder's
# engine-1 program is 16.1 MiB -- over the 16 MiB slice (ISA overflow). 32 MiB
# costs 32 MiB of the 4 GiB shared region.
KINTEX_ISA_BYTES = 32 * 2**20
# Quarter-depth activation SRAM: the kernels tile smaller, so the same programs
# take more instructions. E4B's master LM image is 9.6 MB on a full bank and
# 28.4 MB on a quarter one, past the 28 MiB the 32 MiB slice leaves after the
# vision image (half depth still fits 32 MiB).
KINTEX_ISA_BYTES_REDUCED_SRAM = 48 * 2**20
# 64 MiB: vision attention scratch is 13.12 MiB, the tensor-parallel prefill
# MLP adds four per-engine lane buffers (gate, up, product, down partial) at
# 1.5 MiB each, and prefill attention needs V^T [512, S] + scores [512, S] =
# 16 MiB at an 8192 context, because a later chunk of a chunked prefill attends
# the whole cache prefix (1.50 MiB when everything fitted one 512-row pass).
# The space comes out of a 992 MiB weight arena that has 549 MiB of contiguous
# tail free, so this is the cheapest space on the board.
TILED_TENSOR_BYTES = 64 * 2**20            # per-core private scratch, inside the window
# Core 0 carries BOTH master programs, resident at disjoint addresses: the
# vision encoder and the LM (prefill + decoder) images. Measured 1.6 MiB and
# 4.7 MiB; the split below is the old model map's, kept so the two cannot grow
# into each other unnoticed.
TILED_VISION_ISA_BYTES = 4 * 2**20
# The shared tensor arena, carved contiguous. 480 MiB is exactly what the model
# map gave it (0xE1000000..0xFF000000), so nothing downstream changes size.
TILED_TENSOR_EXTENT_BYTES = 480 * 2**20
# What the private decode shards need per core, declared BEFORE any shared byte
# is lent -- otherwise the pool lends away space a not-yet-made private
# allocation still needs, and the failure lands on an unrelated engine much
# later. 1544 MiB of weights over 8 engines is 193 MiB; 256 is ~1.3x that.
TILED_PRIVATE_RESERVE_BYTES = 256 * 2**20
# THE PACKED MAP replaces the tiles above on interleaved DRAM (the U50 and the
# kintex7, see multi_engine_shard.dram_interleaved): every window shrinks to
# its private reserve + ISA + tensor slice, the windows sit back to back from 0,
# and the shared pool is ONE contiguous region from their end to the end of the
# device instead of N window tails. Same bytes for the shared pool, but no
# shared object is limited by the largest single tail any more.
# Cost on the U50: its map spreads eight engines reading the same offset over
# all eight 1 GiB switch regions only when they are 1 GiB apart. Packed windows
# reach 5-6 regions on average, and 8-core decode measured ~1% slower than on
# the 1 GiB tiles (E4B 12.46 -> 12.32 tok/s); prefill is unchanged. A 512 MiB
# stride is worse (4 regions, 12.22 tok/s).
# The tiles stay for boards that place windows by memory controller (U55C,
# kintex7_systolic).
# Kintex's two controllers each own 2 GiB. Reuse the compact shared-pool
# loader so MLP weights are only stored in their private shard layouts.
KINTEX_TILE_BYTES = 2 << 30
KINTEX_PRIVATE_RESERVE_BYTES = 1 << 30
KINTEX_PRIVATE_TENSOR_BYTES = 64 << 20

# --- BROAD PRINT SUPPRESSION FOR LIBRARIES ---
import builtins

_original_print = builtins.print
_SILENT_MODE = False


def quiet_print(*args, **kwargs):
    """Suppress prints when _SILENT_MODE is True; otherwise print normally."""
    if _SILENT_MODE:
        return
    _original_print(*args, **kwargs)

builtins.print = quiet_print
# ---------------------------------------------


# Shipped sample image for VLM mode (same as gemma4_e2b_test.py's DEFAULT_IMAGE):
# repo test_samples/yosemite.jpg, two folders up from this script.
DEFAULT_IMAGE = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "test_samples", "yosemite.jpg"))
DEFAULT_AUDIO = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "..", "test_samples", "apex.wav"))

# Static context capacity in tokens: a 64-aligned value in
# [MIN_CONTEXT_SIZE, MAX_CONTEXT_SIZE], used when building a program image.
# Tensor allocation, the RoPE tables and the decoder bounds follow it; the JSON
# value (model.max_context_size) is checked against this choice.
MIN_CONTEXT_SIZE = 1024
MAX_CONTEXT_SIZE = int(os.environ.get("UE_MAX_CONTEXT_SIZE", "8192"), 0)

# THE WIDE SINGLE-ENGINE MAP. The single-engine model map keeps weights in
# [0x80000000, 0xE1000000) -- 1552 MiB -- and every tensor, the KV cache
# included, in the 480 MiB above them. E2B fits; E4B (2742 MB of weights, a
# 448 MB cache at 8192 tokens) does not. One engine leaves the low 2 GB empty,
# so a model whose weights exceed the region gets this map instead, chosen by
# the engine from the config: weights from 0x20000000, the LM image in the
# worker ISA slot no engine uses, the audio weights and image below the
# weights, and a context its cache fits. Each address still follows its
# UE_* environment override when one is set.
SINGLE_ENGINE_PARAMS_BYTES = 0xE1000000 - 0x80000000
WIDE_SINGLE_ENGINE = {
    "params_base": 0x20000000,
    "lm_isa_base": 0xFF400000,
    "audio_weight_base": 0x0C000000,
    "audio_isa_base": 0x18000000,
    "max_context_size": 2048,
}


def _parse_offset(val) -> int:
    """Parse offset/size from JSON: int or hex string like '0x24000000'."""
    if isinstance(val, str):
        return int(val, 0)
    return int(val)

# ==========================================================================
# PREFILL-LENGTH FITTING
# ==========================================================================
# --target-prefill-tokens GROWS THE TEXT PROMPT until the assembled prefill
# reaches a token count, because the media (if any) contribute a fixed token
# count and only the text is free. Fixed workload shapes are the caller's
# business (benchmark.py); this script only knows how to hit a number. The
# filler is real instruction text, the same as qwen2.5_omni_7b's, because a
# prompt of repeated nonsense changes what attention does with it.
DEFAULT_PROMPT_BASE = "Respond to the request in detail."
# The prompt of an image + audio run with no --prompt. The transcript is asked
# for first: asked to describe the picture first, E4B (the source model too)
# then answers that no audio was provided.
DEFAULT_IMAGE_AUDIO_PROMPT = ("Transcribe the speech in the audio exactly. "
                              "Then describe the picture in two or three sentences.")
_FIT_FILLER_SENTENCES = (
    "Address every part of the request before you stop, and do not end the "
    "answer while any part of it remains uncovered.",
    "Make the structure of the answer explicit, so the boundary between its "
    "parts is easy to locate at a glance.",
    "Keep each observation to a single sentence, so the shape of the response "
    "stays easy to follow from start to finish.",
    "Prefer concrete detail over general impression, and name what is actually "
    "present rather than what would usually be present.",
    "Stay grounded in the material you were given rather than in background "
    "knowledge about material of this kind.",
    "Use plain language throughout, and choose a concrete noun wherever an "
    "evaluative adjective would otherwise go.",
    "Do not repeat a point you have already made, and do not pad the answer "
    "once its subject has been covered.",
    "Say so briefly if something is genuinely unclear, instead of guessing at "
    "content that is not actually there.",
    "Work through the material methodically rather than compressing it into a "
    "single summarising line.",
    "Finish only once every part of the request has been addressed, and not "
    "before that point.",
)


def _shared_report(input_desc, engines, stages, prefill_tokens=None, decoded_tokens=None,
                   decode_first_tok_s=None, decode_avg_tok_s=None, peak_gflops=None) -> dict:
    """Shared TEST_RESULT keys that model_auto_test.py reads (_REPORT_REQUIRED / _REPORT_DECODER).

    ``stages`` is ``[(name, hw_seconds, gflop), ...]`` in run order.  ``hw_seconds`` is the
    device latency counter and ``gflop`` the compile-time theoretical FLOP count of what ran,
    in units of 1e9.  A value that was not measured is passed as None and stays null in the
    result -- nothing is estimated here.  ``peak_gflops`` defaults to the per-engine peak times
    ``engines``.  One engine does 128 FLOPs per clock cycle, i.e. 128 / clock_period_ns GFLOPS
    (= freq_MHz * 0.128, the expression gemma4 / qwen2.5 use).  user_dma_core.UE_PEAK_GFLOPS
    is 0.128 / clock_period_ns, which is that same peak in TFLOPS, so it is not used directly.
    """
    import user_dma_core as _udc
    if peak_gflops is None:
        clock_ns = getattr(_udc, "CLOCK_CYCLE_TIME_NS", None)
        peak_gflops = 128.0 / clock_ns * engines if (clock_ns and engines) else None

    def _num(value, digits=4):
        return round(float(value), digits) if value is not None else None

    def _pct(rate):
        return _num(100.0 * rate / peak_gflops, 2) if (rate is not None and peak_gflops) else None

    rows = []
    for name, hw_s, gflop in stages:
        rate = gflop / hw_s if (gflop is not None and hw_s) else None
        rows.append({"name": name, "hw_s": _num(hw_s, 6), "gflop": _num(gflop),
                     "gflops": _num(rate), "pct_peak": _pct(rate)})
    hw_all = [hw_s for _, hw_s, _ in stages]
    gflop_all = [gflop for _, _, gflop in stages]
    total_hw_s = sum(hw_all) if (hw_all and all(v is not None for v in hw_all)) else None
    total_gflop = sum(gflop_all) if (gflop_all and all(v is not None for v in gflop_all)) else None
    avg_gflops = total_gflop / total_hw_s if (total_gflop is not None and total_hw_s) else None
    return {
        "input": input_desc,
        "engines": engines,
        "peak_gflops": _num(peak_gflops),
        "stages": rows,
        "total_hw_s": _num(total_hw_s, 6),
        "total_gflop": _num(total_gflop),
        "avg_gflops": _num(avg_gflops),
        "avg_pct_peak": _pct(avg_gflops),
        "prefill_tokens": prefill_tokens,
        "decoded_tokens": decoded_tokens,
        "decode_first_tok_s": _num(decode_first_tok_s, 3),
        "decode_avg_tok_s": _num(decode_avg_tok_s, 3),
    }


def _filler_words(count: int) -> str:
    """``count`` words, cycling the filler sentences in order."""
    words: list[str] = []
    i = 0
    while len(words) < count:
        words.extend(_FIT_FILLER_SENTENCES[i % len(_FIT_FILLER_SENTENCES)].split())
        i += 1
    return " ".join(words[:count])


def fit_prompt_to_prefill(tokenizer, render_len, target: int, base: str) -> str:
    """Build a prompt whose rendered prompt length is ``target`` tokens.

    ``render_len(prompt)`` returns the length of the FULL assembled sequence --
    chat scaffolding plus expanded media placeholders plus the prompt. The
    media contribution is fixed, so the length is monotone in the filler word
    count: binary-search the words on the prompt alone, then correct against a
    real render, walking down so the target is never exceeded.
    """
    base_total = render_len(base)
    if base_total >= target:
        return base
    fixed = base_total - len(tokenizer(base).input_ids)   # media + scaffolding
    want = target - fixed                                  # prompt tokens needed

    def prompt_for(words: int) -> str:
        return f"{base} {_filler_words(words)}"

    lo, hi = 0, 16
    while len(tokenizer(prompt_for(hi)).input_ids) < want:
        hi *= 2
        if hi > 65536:
            raise RuntimeError(f"cannot reach {target} prompt tokens")
    while lo < hi:                                         # smallest words >= want
        mid = (lo + hi) // 2
        if len(tokenizer(prompt_for(mid)).input_ids) < want:
            lo = mid + 1
        else:
            hi = mid
    words = lo
    for _ in range(64):
        total = render_len(prompt_for(words))
        if total == target or (total < target and words == 0):
            break
        if total > target:
            words -= 1
        else:
            words += 1
            if render_len(prompt_for(words)) > target:
                words -= 1
                break
    return prompt_for(max(words, 0))


def weight_bin_generate(output_path: str | None = None, config_path: str | None = None) -> str:
    """Generate params.bin from Hugging Face model per gemma4_e2b_config.json layout.
    Returns the path to the written file."""
    # Quantization setup (LM matmuls use IF4). The canonical INT4/FP4/IF4 codec
    # lives in quant_lib.quantize; it's pure-CPU and stateless, so many tensors
    # quantize concurrently via a thread pool (torch ops release the GIL; a
    # thread pool avoids the multi-GB pickle cost of a process pool).
    from quant_lib import quantize as _qs_quantize
    from concurrent.futures import ThreadPoolExecutor as _QuantPool
    _QUANT_WORKERS = max(1, int(os.environ.get("GEMMA4_QUANT_WORKERS", "2")))
    LM_QUANT_PRECISION = "if4"

    def _parallel_quantize(precision, tensors, block_size=64):
        """Quantize a list of [N, K] bf16 tensors in parallel; returns a parallel
        list of (data_bytes, scale_bytes). Order is preserved."""
        if len(tensors) == 0:
            return []
        if len(tensors) == 1:
            return [_qs_quantize(precision, tensors[0], block_size=block_size)]
        with _QuantPool(max_workers=_QUANT_WORKERS) as ex:
            return list(ex.map(
                lambda t: _qs_quantize(precision, t, block_size=block_size),
                tensors,
            ))

    def _check_transformers_supports(config_path: str, hf_repo: str) -> None:
        """Fail fast, and legibly, when the installed transformers cannot load this
        checkpoint's architecture.

        AutoConfig's own failure for an unknown architecture is a KeyError on
        CONFIG_MAPPING re-raised as a ValueError, buried under two stack traces and
        reported only AFTER the multi-GB snapshot_download has run. This turns it
        into one line naming the model_type, the installed version, and the fix.

        Real case: models/pi05's requirements pinned `transformers<5`, which silently
        downgraded a shared env to 4.x. google/gemma-4-E2B-it declares model_type
        "gemma4", which only exists in 5.x, so CI died with `KeyError: 'gemma4'` in a
        model nobody had touched. Read-only and cheap -- it just parses config.json.
        """
        try:
            with open(config_path) as fh:
                model_type = json.load(fh).get("model_type")
        except (OSError, ValueError):
            return                      # let from_pretrained produce the real error
        if not model_type:
            return
        try:
            import transformers
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
        except ImportError:
            return
        if model_type in CONFIG_MAPPING_NAMES:
            return
        raise RuntimeError(
            f"transformers {transformers.__version__} cannot load {hf_repo}: its "
            f"config declares model_type {model_type!r}, which is not in this "
            f"version's CONFIG_MAPPING.\n"
            f"    Fix: pip install -U 'transformers>=5.5.0'  (see requirements.txt)\n"
            f"    Do NOT cap transformers below 5 -- gemma4 support only exists in 5.x."
        )

    def _ensure_hf_model(script_dir: str, cfg: dict):
        """Ensure HF model is downloaded and loaded. Returns (model, model_dir). Single place for download + load."""
        model_dir = os.path.join(script_dir, cfg["paths"]["hf_model_dir"])
        hf_repo = cfg["paths"]["hf_model_repo"]
        config_path = os.path.join(model_dir, "config.json")
        # Re-download if config exists but the actual weight files don't (handles a
        # partial/interrupted snapshot_download).
        has_checkpoint = False
        if os.path.isdir(model_dir):
            for _root, _dirs, _files in os.walk(model_dir):
                if any(name.endswith(".safetensors")
                       or name in ("pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")
                       for name in _files):
                    has_checkpoint = True
                    break
        if not os.path.exists(config_path) or not has_checkpoint:
            _original_print(f"Downloading HF model {hf_repo} to {os.path.abspath(model_dir)} ...")
            snapshot_download(repo_id=hf_repo, local_dir=model_dir)
            _original_print("Download complete.")
        _check_transformers_supports(config_path, hf_repo)
        model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map=None, trust_remote_code=True
        )
        return model, model_dir

    def _write_host_section(f, text_model, cfg) -> tuple[int, dict]:
        """Stream host-side tensors into the open combined params bin.

        Same manifest layout as the old _build_host_section_bytes(), but the huge
        `embed_tokens_per_layer` table (~4.5 GB bf16) is written in chunks instead
        of materializing a multi-GiB Python bytes object. Laid down first so the
        run-time loader can mmap exactly its offset and pull rows on demand.
        """
        file_info = cfg["file_info"]
        num_layers = file_info["num_layers"]
        per_layer_input_dim = file_info["per_layer_input_dim"]
        section_start = f.tell()

        # 1. per_layer_embed_tokens, pre-scaled by sqrt(per_layer_input_dim).
        # Chunked scale-and-cast, written straight to disk (never materialize the
        # full fp32/bf16 tensor — would be ~9.4 GB).
        src = text_model.embed_tokens_per_layer.weight.detach().cpu()
        per_layer_embed_scale = per_layer_input_dim ** 0.5
        embed_off = 0
        embed_shape = list(src.shape)
        embed_size = src.numel() * torch.tensor([], dtype=torch.bfloat16).element_size()
        chunk = 1024
        for i in range(0, src.shape[0], chunk):
            scaled = (src[i:i+chunk].float() * per_layer_embed_scale).to(torch.bfloat16).contiguous()
            f.write(user_dma_core.tensor_le_bytes(scaled))
        del src

        # 2. per_layer_model_proj_weight  [8960, 1536]
        proj_off = embed_off + embed_size
        proj_bf16 = text_model.per_layer_model_projection.weight.detach().cpu().to(torch.bfloat16).contiguous()
        proj_b = user_dma_core.tensor_le_bytes(proj_bf16)
        f.write(proj_b)
        proj_size = len(proj_b)
        proj_shape = list(proj_bf16.shape)
        del proj_b, proj_bf16

        # 3. per_layer_proj_norm_weight   [256]  (raw, no gamma_offset — host-side norm wants raw w)
        norm_off = proj_off + proj_size
        norm_bf16 = text_model.per_layer_projection_norm.weight.detach().cpu().to(torch.bfloat16).contiguous()
        norm_b = user_dma_core.tensor_le_bytes(norm_bf16)
        f.write(norm_b)
        norm_size = len(norm_b)
        norm_shape = list(norm_bf16.shape)
        del norm_b, norm_bf16
        total = f.tell() - section_start

        # 4. Scalars + KV-shared map.
        # transformers' Gemma4TextAttention has no `kv_shared_layer_index` attribute
        # (only `layer_type` and `is_kv_shared_layer`) — at runtime a shared layer
        # reads `shared_kv_states[self.layer_type]`, populated by whichever earlier
        # (non-shared) layer is the LAST occurrence of that layer_type. Reproduce
        # that mapping here: for each shared layer, the reference is the last
        # non-shared layer with the same layer_type.
        layer_scalars = []
        kv_shared_map: dict[int, int] = {}
        last_layer_by_type: dict[str, int] = {}
        for layer_idx in range(num_layers):
            layer = text_model.layers[layer_idx]
            layer_scalars.append(float(layer.layer_scalar.item()))
            attn = layer.self_attn
            if attn.is_kv_shared_layer:
                kv_shared_map[layer_idx] = last_layer_by_type[attn.layer_type]
            else:
                last_layer_by_type[attn.layer_type] = layer_idx

        manifest = {
            "embed_tokens_per_layer": {"offset": embed_off, "size": embed_size, "shape": embed_shape},
            "per_layer_model_proj":   {"offset": proj_off,  "size": proj_size,  "shape": proj_shape},
            "per_layer_proj_norm":    {"offset": norm_off,  "size": norm_size,  "shape": norm_shape},
            "layer_scalars": layer_scalars,
            # JSON keys must be strings — convert int → str.
            "kv_shared_map": {str(k): v for k, v in kv_shared_map.items()},
        }
        print(f"  Host section: {total/1024**3:.2f} GiB, 3 tensors + scalars + kv_shared_map")
        return total, manifest

    def _build_vision_section_bytes(hf_model) -> tuple[bytes, dict]:
        """Pre-quantize the Gemma4 vision-tower weights once and return
        (section_bytes, section_manifest). Ported from gemma4_e2b_test.py.

        The manifest holds tensor offsets RELATIVE to the vision section start
        (vision_weight_init adds the section's absolute file offset) plus the
        scalars the loader needs (VIS_* dims, VIS_ROPE_PERM, clip ranges). Q/K/V
        output rows and O input columns are permuted by VIS_ROPE_PERM (the
        interleaved→head-major 2D-RoPE layout the FPGA attention expects); the
        Q/K norms get the same permutation. Projection matmuls are IF4; norms and
        the position-embedding table stay BF16.
        """
        vt = hf_model.model.vision_tower
        ev = hf_model.model.embed_vision
        H, MLP, HD, NH = 768, 3072, 64, 12
        L_count = 16

        VIS_ROPE_PERM = torch.cat([
            torch.arange(0, 16), torch.arange(32, 48),
            torch.arange(16, 32), torch.arange(48, 64),
        ])

        def _perm_qkv(w: torch.Tensor) -> torch.Tensor:
            return w.reshape(NH, HD, -1)[:, VIS_ROPE_PERM, :].reshape(NH * HD, -1).contiguous()
        def _perm_o(w: torch.Tensor) -> torch.Tensor:
            return w.reshape(-1, NH, HD)[:, :, VIS_ROPE_PERM].reshape(-1, NH * HD).contiguous()

        sections: list[tuple[str, bytes, list[int], str]] = []

        def _add_bf16(key: str, w: torch.Tensor) -> None:
            wc = w.contiguous()
            sections.append((key, user_dma_core.tensor_le_bytes(wc), list(wc.shape), "bf16"))

        # Per-layer weights.
        for li in range(L_count):
            L = vt.encoder.layers[li]
            pre = f"layer{li}"
            for n in ["input_layernorm", "post_attention_layernorm",
                      "pre_feedforward_layernorm", "post_feedforward_layernorm"]:
                _add_bf16(f"{pre}.{n}", getattr(L, n).weight.detach().cpu().to(torch.bfloat16))
            for n in ["q_norm", "k_norm"]:
                w = getattr(L.self_attn, n).weight.detach().cpu().to(torch.bfloat16)
                _add_bf16(f"{pre}.{n}", w[VIS_ROPE_PERM])
            q4_names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            q4_tensors: list[torch.Tensor] = []
            for proj in ["q_proj", "k_proj", "v_proj"]:
                w = getattr(L.self_attn, proj).linear.weight.detach().cpu().to(torch.bfloat16)
                q4_tensors.append(_perm_qkv(w))
            q4_tensors.append(_perm_o(L.self_attn.o_proj.linear.weight.detach().cpu().to(torch.bfloat16)))
            for mlp in ["gate_proj", "up_proj", "down_proj"]:
                q4_tensors.append(getattr(L.mlp, mlp).linear.weight.detach().cpu().to(torch.bfloat16))
            qs = _parallel_quantize(VISION_QUANT_PRECISION, [t.contiguous() for t in q4_tensors])
            for name, w, (data_b, scale_b) in zip(q4_names, q4_tensors, qs):
                sections.append((f"{pre}.{name}.scale", scale_b, list(w.shape), f"{VISION_QUANT_PRECISION}_scale"))
                sections.append((f"{pre}.{name}.data",  data_b,  list(w.shape), f"{VISION_QUANT_PRECISION}_data"))

        # Non-layer weights.
        pe = vt.patch_embedder
        _add_bf16("pos_embedding_table",
                  pe.position_embedding_table.detach().cpu().to(torch.bfloat16))
        _add_bf16("embed_norm_gamma", torch.ones(H, dtype=torch.bfloat16))
        _add_bf16("v_norm_ones_gamma", torch.ones(HD, dtype=torch.bfloat16))

        w_patch = pe.input_proj.weight.detach().cpu().to(torch.bfloat16).contiguous()
        w_embed = ev.embedding_projection.weight.detach().cpu().to(torch.bfloat16).contiguous()
        pq = _parallel_quantize(VISION_QUANT_PRECISION, [w_patch, w_embed])
        for name, w, (d, s) in zip(["patch_proj", "embed_proj"], [w_patch, w_embed], pq):
            sections.append((f"{name}.scale", s, list(w.shape), f"{VISION_QUANT_PRECISION}_scale"))
            sections.append((f"{name}.data",  d, list(w.shape), f"{VISION_QUANT_PRECISION}_data"))

        # Clip ranges from the Gemma4ClippableLinear wrappers (JSON can't hold inf).
        def _finite(x):
            if x == float("inf"):  return "inf"
            if x == -float("inf"): return "-inf"
            return float(x)
        clip_ranges = []
        for li in range(L_count):
            L = vt.encoder.layers[li]
            cr: dict = {}
            for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"]:
                proj = (getattr(L.self_attn, proj_name) if proj_name in
                        ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(L.mlp, proj_name))
                if proj.use_clipped_linears:
                    cr[proj_name] = {
                        "input":  [_finite(proj.input_min.item()),  _finite(proj.input_max.item())],
                        "output": [_finite(proj.output_min.item()), _finite(proj.output_max.item())],
                    }
                else:
                    cr[proj_name] = {"input": ["-inf", "inf"], "output": ["-inf", "inf"]}
            clip_ranges.append(cr)

        out = bytearray()
        section_meta: dict = {}
        cur = 0
        for key, b, shape, dtype in sections:
            section_meta[key] = {"offset": cur, "size": len(b), "shape": shape, "dtype": dtype}
            out.extend(b)
            cur += len(b)
        manifest = {
            "vision_quant_precision": VISION_QUANT_PRECISION,
            "num_layers": L_count,
            "VIS_H": H, "VIS_MLP": MLP, "VIS_HEAD_DIM": HD, "VIS_HEADS": NH,
            "VIS_POOL_K": int(vt.config.pooling_kernel_size),
            "VIS_TEXT_H": int(ev.embedding_projection.weight.shape[0]),
            "VIS_ROPE_PERM": VIS_ROPE_PERM.tolist(),
            "sections": section_meta,
            "clip_ranges": clip_ranges,
        }
        print(f"  Vision section: {cur/1024**2:.1f} MiB, {len(section_meta)} tensors")
        return bytes(out), manifest

    def tokenizer_subset_extract(bin_dir: str, cfg: dict) -> str:
        """Copy the minimal tokenizer / processor files needed by
        gemma4_e2b_run_from_bin.py into `<bin_dir>/tokenizer/`. The full HF
        model directory (with the multi-GB .safetensors checkpoint) is not
        required at run time once this subset is in place.

        Returns the destination directory path.
        """
        import shutil
        hf_dir = os.path.join(SCRIPT_DIR, cfg["paths"]["hf_model_dir"])
        dst    = os.path.join(bin_dir, "tokenizer")
        os.makedirs(dst, exist_ok=True)
        # Required for AutoTokenizer (text) and AutoProcessor (image / audio).
        # Everything else (model.safetensors, config.json, .gitattributes, etc.)
        # is intentionally skipped.
        wanted = [
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "processor_config.json",
        ]
        copied = []
        for name in wanted:
            src = os.path.join(hf_dir, name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dst, name))
                copied.append(name)
        print(f"Bundled tokenizer subset to {dst} ({len(copied)} files: {', '.join(copied)})")
        return dst

    cfg = Gemma4_UnifiedEngine.load_config(config_path=config_path, script_dir=SCRIPT_DIR)
    weight_defs = cfg["_weight_defs"]
    paths = cfg["paths"]
    paths_full = os.path.join(SCRIPT_DIR, paths["weights_bin"])
    out_path = output_path or paths_full

    model, model_dir = _ensure_hf_model(SCRIPT_DIR, cfg)
    text_model = model.model.language_model
    gamma_offset = cfg["special"]["rms_norm"]["gamma_offset"]
    emb_cfg = cfg["special"]["embedding"]
    token_embd_offset = _parse_offset(emb_cfg["token_embd_offset"])
    token_embd_size = _parse_offset(emb_cfg["token_embd_size"])
    LAYER_WEIGHT_SIZE = weight_defs["LAYER_WEIGHT_SIZE"]
    base_layer0 = weight_defs["BLK0_ATTN_NORM_WEIGHT"]
    num_layers = cfg["file_info"]["num_layers"]
    head_dim = cfg["file_info"]["head_dim"]  # 512 (max / full attention)
    head_dim_sliding = cfg["file_info"]["head_dim_sliding"]  # 256
    hidden_size = cfg["file_info"]["hidden_size"]
    num_kv_heads = int(cfg["file_info"].get("num_key_value_heads", 1))
    num_q_heads = int(cfg["file_info"].get("num_attention_heads",
                                           cfg["file_info"]["group_size"] * num_kv_heads))
    full_attention_layers = set(cfg["model"]["full_attention_layers"])
    mlp_elements_wide = cfg["file_info"].get("mlp_elements_wide", cfg["file_info"]["mlp_elements"])
    blk0_structure = cfg["layers"]["structure"]

    # Compute total file size: max(offset + size) over all regions (layer regions use last layer)
    max_end = 0
    for key, r in cfg.get("regions", {}).items():
        off = weight_defs[key]
        max_end = max(max_end, off + (num_layers - 1) * LAYER_WEIGHT_SIZE + r["size"])
    for key, r in cfg.get("non_layer_regions", {}).items():
        off = weight_defs[key]
        max_end = max(max_end, off + r["size"])
    max_end = max(max_end, token_embd_offset + token_embd_size)
    buf = bytearray(max_end)

    def write_at(offset: int, data: bytes) -> None:
        nonlocal buf
        buf[offset : offset + len(data)] = data[: len(buf) - offset]

    # Embedding: scale by sqrt(hidden_size)
    embed = text_model.embed_tokens.weight.detach().cpu().to(torch.bfloat16)
    embedding_scale = hidden_size ** 0.5
    emb_scaled = (embed.float() * embedding_scale).to(torch.bfloat16)
    raw_emb = user_dma_core.tensor_le_bytes(emb_scaled)
    write_at(token_embd_offset, raw_emb)

    # Layers
    for layer_idx in range(num_layers):
        layer = text_model.layers[layer_idx]
        attn = layer.self_attn
        is_full = layer_idx in full_attention_layers
        cur_head_dim = head_dim if is_full else head_dim_sliding
        cur_q_size = cur_head_dim * num_q_heads
        cur_k_size = cur_head_dim * num_kv_heads

        gamma_in = (layer.input_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)

        # Q/K/V weights: actual sizes differ per layer, zero-pad to max (full attention) sizes.
        # KV-shared layers (attn.is_kv_shared_layer) have no k_proj/v_proj/k_norm at all —
        # they read another layer's KV cache at runtime (see _write_host_section's
        # kv_shared_map). Write zero/neutral placeholders into their (unused) K/V weight
        # region so the fixed per-layer layout and quantization pipeline stay uniform;
        # compile_prefill/compile_decoder never read these for shared layers.
        is_kv_shared = attn.is_kv_shared_layer
        q_w_actual = attn.q_proj.weight.detach().cpu().to(torch.bfloat16)  # [cur_q_size, hidden_size]
        if is_kv_shared:
            k_w_actual = torch.zeros(cur_k_size, hidden_size, dtype=torch.bfloat16)
            v_w_actual = torch.zeros(cur_k_size, hidden_size, dtype=torch.bfloat16)
        else:
            k_w_actual = attn.k_proj.weight.detach().cpu().to(torch.bfloat16)  # [cur_k_size, hidden_size]
            v_w_actual = attn.v_proj.weight.detach().cpu().to(torch.bfloat16)  # [cur_k_size, hidden_size]
        o_w_actual = attn.o_proj.weight.detach().cpu().to(torch.bfloat16)  # [hidden_size, cur_q_size]

        # Pad Q/K/V rows to max sizes (N dimension padding — contiguous rows, safe for sub-N matmul).
        # O weight: do NOT pad K dimension — quantize with actual K so scale/data blocks align correctly.
        max_q_size = head_dim * num_q_heads   # E2B 4096
        max_k_size = head_dim * num_kv_heads  # E2B 512
        q_w = torch.zeros(max_q_size, hidden_size, dtype=torch.bfloat16)
        q_w[:cur_q_size, :] = q_w_actual
        k_w = torch.zeros(max_k_size, hidden_size, dtype=torch.bfloat16)
        k_w[:cur_k_size, :] = k_w_actual
        v_w = torch.zeros(max_k_size, hidden_size, dtype=torch.bfloat16)
        v_w[:cur_k_size, :] = v_w_actual
        # O weight: use actual dimensions (no column padding) to keep INT4 scale blocks aligned
        o_w = o_w_actual  # [hidden_size, cur_q_size]

        # Q/K norm: pad to max head_dim. KV-shared layers have no k_norm either.
        gamma_q_actual = (attn.q_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        gamma_q = torch.ones(head_dim, dtype=torch.bfloat16)  # default 1.0 (gamma_offset already applied)
        gamma_q[:cur_head_dim] = gamma_q_actual[:cur_head_dim]
        gamma_k = torch.ones(head_dim, dtype=torch.bfloat16)
        if not is_kv_shared:
            gamma_k_actual = (attn.k_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
            gamma_k[:cur_head_dim] = gamma_k_actual

        gamma_post = (layer.post_attention_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        gamma_ffn = (layer.pre_feedforward_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
        gate_w_actual = layer.mlp.gate_proj.weight.detach().cpu().to(torch.bfloat16)
        up_w_actual = layer.mlp.up_proj.weight.detach().cpu().to(torch.bfloat16)
        down_w = layer.mlp.down_proj.weight.detach().cpu().to(torch.bfloat16)
        # Pad gate/up rows to max MLP width (N dimension padding, safe for sub-N matmul)
        cur_mlp = gate_w_actual.shape[0]
        gate_w = torch.zeros(mlp_elements_wide, hidden_size, dtype=torch.bfloat16)
        gate_w[:cur_mlp, :] = gate_w_actual
        up_w = torch.zeros(mlp_elements_wide, hidden_size, dtype=torch.bfloat16)
        up_w[:cur_mlp, :] = up_w_actual
        # Down weight: use actual K (no padding) — quantize as-is so scale/data blocks align
        gamma_post_ffn = (layer.post_feedforward_layernorm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)

        # Per-layer weights (BF16, no quantization)
        per_layer_input_gate_w = layer.per_layer_input_gate.weight.detach().cpu().to(torch.bfloat16)  # [256, 1536]
        per_layer_projection_w = layer.per_layer_projection.weight.detach().cpu().to(torch.bfloat16)  # [1536, 256]
        gamma_post_per_layer_input_norm = (layer.post_per_layer_input_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)  # [1536]
        layer_scalar_val = layer.layer_scalar.detach().cpu().to(torch.bfloat16)  # scalar
        # Pad layer_scalar to 64 bytes (32 bf16 elements)
        layer_scalar_tensor = torch.zeros(32, dtype=torch.bfloat16)
        layer_scalar_tensor[0] = layer_scalar_val

        # O weight: quantize with actual K (unpadded) so INT4 scale/data stride matches K
        region_writes = [
            (gamma_in, "bf16"),
            (q_w, "int4"),
            (k_w, "int4"),
            (v_w, "int4"),
            (gamma_q, "bf16"),
            (gamma_k, "bf16"),
            (o_w, "int4"),  # [hidden_size, cur_q_size] — actual dimensions
            (gamma_post, "bf16"),
            (gamma_ffn, "bf16"),
            (up_w, "int4"),
            (gate_w, "int4"),
            (down_w, "int4"),
            (gamma_post_ffn, "bf16"),
            (per_layer_input_gate_w, "bf16"),
            (per_layer_projection_w, "bf16"),
            (gamma_post_per_layer_input_norm, "bf16"),
            (layer_scalar_tensor, "bf16"),
        ]
        # Two passes: collect every IF4-quant job for this layer + write BF16
        # regions inline (cheap), then parallel-quantize the IF4 batch and
        # serially copy the results into the buffer.
        quant_jobs: list[tuple[torch.Tensor, int, int, int, int]] = []
        # (tensor, scale_off, scale_sz, data_off, data_sz)
        j = 0
        i = 0
        while i < len(blk0_structure):
            off_key = blk0_structure[i]["key"]
            sz_key = f"{off_key}_SIZE"
            off = weight_defs[off_key]
            sz = weight_defs[sz_key]
            file_off = off + layer_idx * LAYER_WEIGHT_SIZE
            tensor, kind = region_writes[j]
            if kind == "int4":
                next_key = blk0_structure[i + 1]["key"]
                data_sz = weight_defs[f"{next_key}_SIZE"]
                data_off = weight_defs[next_key] + layer_idx * LAYER_WEIGHT_SIZE
                quant_jobs.append((tensor, file_off, sz, data_off, data_sz))
                i += 2
            else:
                t = tensor.detach().cpu().to(torch.bfloat16).contiguous()
                raw = (user_dma_core.tensor_le_bytes(t) + b"\x00" * sz)[:sz]
                write_at(file_off, raw)
                i += 1
            j += 1
        # Parallel quant of this layer's IF4 tensors via the canonical wrapper.
        quant_results = _parallel_quantize(LM_QUANT_PRECISION,
                                           [t for t, *_ in quant_jobs])
        for (data_bytes, scale_bytes), (_t, scale_off, sz, data_off, data_sz) in zip(
                quant_results, quant_jobs):
            scale_padded = (scale_bytes + b"\x00" * sz)[:sz]
            data_padded = (data_bytes + b"\x00" * data_sz)[:data_sz]
            write_at(scale_off, scale_padded)
            write_at(data_off, data_padded)
        # Free this layer's large tensors + quant byte-strings before the next one
        # (keeps peak RSS bounded during bin generation).
        del quant_results, quant_jobs, region_writes
        del q_w, k_w, v_w, gate_w, up_w
        del data_bytes, scale_bytes, scale_padded, data_padded, _t
        gc.collect()

    # ROPE: two tables with different dimensions
    rope_cfg = cfg["special"]["rope"]
    theta = rope_cfg["theta"]
    local_base = rope_cfg["local_base"]
    num_positions = rope_cfg["num_positions"]
    partial_rotary_factor = rope_cfg["partial_rotary_factor_global"]

    # LOCAL RoPE: head_dim=256, full rotation, D=128
    D_local = head_dim_sliding // 2  # 128
    inv_freq_local = 1.0 / (local_base ** (torch.arange(D_local, dtype=torch.float32) / D_local))
    pos = torch.arange(num_positions, dtype=torch.float32)
    freqs_local = torch.outer(pos, inv_freq_local)
    cos_local = freqs_local.cos().to(torch.bfloat16)
    sin_local = freqs_local.sin().to(torch.bfloat16)
    rope_local = torch.cat([cos_local, cos_local, -sin_local, sin_local], dim=1)
    sz = weight_defs["ROPE_LOCAL_SIZE"]
    raw = (user_dma_core.tensor_le_bytes(rope_local) + b"\x00" * sz)[:sz]
    write_at(weight_defs["ROPE_LOCAL"], raw)

    # GLOBAL RoPE: head_dim=512, partial_rotary_factor=0.25, rotary_dims=128, D=64
    rotary_dims = int(head_dim * partial_rotary_factor)  # 128
    D_global = rotary_dims // 2  # 64
    inv_freq_global = 1.0 / (theta ** (torch.arange(D_global, dtype=torch.float32) / D_global))
    freqs_global = torch.outer(pos, inv_freq_global)
    cos_global = freqs_global.cos().to(torch.bfloat16)
    sin_global = freqs_global.sin().to(torch.bfloat16)
    rope_global = torch.cat([cos_global, cos_global, -sin_global, sin_global], dim=1)
    sz = weight_defs["ROPE_GLOBAL_SIZE"]
    raw = (user_dma_core.tensor_le_bytes(rope_global) + b"\x00" * sz)[:sz]
    write_at(weight_defs["ROPE_GLOBAL"], raw)

    # OUTPUT_NORM
    out_norm = text_model.norm.weight.detach().cpu().to(torch.bfloat16)
    sz = weight_defs["OUTPUT_NORM_WEIGHT_SIZE"]
    raw = (user_dma_core.tensor_le_bytes(out_norm) + b"\x00" * sz)[:sz]
    write_at(weight_defs["OUTPUT_NORM_WEIGHT"], raw)

    # PER_LAYER_MODEL_PROJ_WEIGHT: [1536, 8960] from model.model.language_model.per_layer_model_projection
    per_layer_model_proj_w = text_model.per_layer_model_projection.weight.detach().cpu().to(torch.bfloat16)
    sz = weight_defs["PER_LAYER_MODEL_PROJ_WEIGHT_SIZE"]
    raw = (user_dma_core.tensor_le_bytes(per_layer_model_proj_w) + b"\x00" * sz)[:sz]
    write_at(weight_defs["PER_LAYER_MODEL_PROJ_WEIGHT"], raw)

    # PER_LAYER_PROJ_NORM_WEIGHT: [256] from model.model.language_model.per_layer_projection_norm
    per_layer_proj_norm_w = (text_model.per_layer_projection_norm.weight.detach().cpu().to(torch.bfloat16).float() + gamma_offset).to(torch.bfloat16)
    sz = weight_defs["PER_LAYER_PROJ_NORM_WEIGHT_SIZE"]
    raw = (user_dma_core.tensor_le_bytes(per_layer_proj_norm_w) + b"\x00" * sz)[:sz]
    write_at(weight_defs["PER_LAYER_PROJ_NORM_WEIGHT"], raw)

    # LM_HEAD is tied with embed_tokens. Quantization is read-only, so avoid a
    # full clone of this large matrix.
    lm_head_w = model.lm_head.weight.detach().cpu().to(torch.bfloat16)
    scale_sz = weight_defs["LM_HEAD_WEIGHT_SCALE_SIZE"]
    data_sz = weight_defs["LM_HEAD_WEIGHT_DATA_SIZE"]
    data_bytes, scale_bytes = _qs_quantize(LM_QUANT_PRECISION, lm_head_w)
    scale_padded = (scale_bytes + b"\x00" * scale_sz)[:scale_sz]
    data_padded = (data_bytes + b"\x00" * data_sz)[:data_sz]
    write_at(weight_defs["LM_HEAD_WEIGHT_SCALE"], scale_padded)
    write_at(weight_defs["LM_HEAD_WEIGHT_DATA"], data_padded)
    del lm_head_w, data_bytes, scale_bytes, scale_padded, data_padded
    gc.collect()

    # Build the vision + host sections in memory (no separate files) and
    # concatenate into ONE weights bin: [LM | vision | audio | host].
    # manifest JSON holds each section's offset + its per-tensor sub-manifest.
    vision_bytes, vision_manifest = _build_vision_section_bytes(model)
    audio_bytes, audio_manifest = build_audio_weight_section(
        model, _parallel_quantize)

    lm_size     = len(buf)
    vision_size = len(vision_bytes)
    audio_size  = len(audio_bytes)
    vision_off  = lm_size
    audio_off   = vision_off + vision_size
    host_off    = audio_off + audio_size

    # Write to a temp file, freeing each in-memory section as it lands and
    # streaming the multi-GiB host section straight to disk, then atomically
    # rename. Keeps peak RSS bounded during generation.
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_out_path = out_path + ".tmp"
    with open(tmp_out_path, "wb") as f:
        f.write(buf)
        del buf
        gc.collect()
        f.write(vision_bytes)
        del vision_bytes
        gc.collect()
        f.write(audio_bytes)
        del audio_bytes
        gc.collect()
        host_size, host_manifest = _write_host_section(f, text_model, cfg)
    os.replace(tmp_out_path, out_path)
    total = lm_size + vision_size + audio_size + host_size
    print(f"Generated weights bin: {out_path} ({total/1024**3:.2f} GiB total; "
          f"LM {lm_size/1024**3:.2f} GiB + vision {vision_size/1024**2:.1f} MiB + "
          f"audio {audio_size/1024**2:.1f} MiB + "
          f"host {host_size/1024**3:.2f} GiB)")

    master_meta_path = out_path.rsplit(".", 1)[0] + ".json"
    master = {
        "compile_version": "v1",
        "total_size": total,
        "lm_section":     {"offset": 0,          "size": lm_size},
        "vision_section": {"offset": vision_off, "size": vision_size, "manifest": vision_manifest},
        "audio_section":  {"offset": audio_off,  "size": audio_size, "manifest": audio_manifest},
        "host_section":   {"offset": host_off,   "size": host_size,   "manifest": host_manifest},
    }
    with open(master_meta_path, "w") as f:
        json.dump(master, f, indent=2)
    print(f"Generated weights manifest: {master_meta_path}")

    # Remove any stale standalone side-cache files from the previous layout
    # so users don't confuse them with the new combined bin.
    for stale in ("host_weights.bin", "host_weights.json",
                   "vision_weights.bin", "vision_weights.json"):
        sp = os.path.join(os.path.dirname(out_path), stale)
        if os.path.exists(sp):
            os.remove(sp)
            print(f"  removed legacy side-cache: {sp}")

    # Bundle just the tokenizer / processor files into gemma4_e2b_bin/tokenizer/
    # so a deploy host can run inference without the full HF model directory
    # (model.safetensors is ~10 GB and not needed at run time). This lets
    # gemma4_e2b_run_from_bin.py work on a stripped deploy.
    tokenizer_subset_extract(os.path.dirname(out_path), cfg)
    return out_path


def _ensure_hf_model(script_dir: str, cfg: dict):
    """Module-level HF VLM loader for the runtime vision path (processor +
    2D-RoPE tables + vision-tower config). Downloads on first use. Returns
    (model, model_dir)."""
    model_dir = os.path.join(script_dir, cfg["paths"]["hf_model_dir"])
    hf_repo = cfg["paths"]["hf_model_repo"]
    config_path = os.path.join(model_dir, "config.json")
    # Re-download if config exists but the actual weight files don't (handles a
    # partial/interrupted snapshot_download).
    has_checkpoint = False
    if os.path.isdir(model_dir):
        for _root, _dirs, _files in os.walk(model_dir):
            if any(name.endswith(".safetensors")
                   or name in ("pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")
                   for name in _files):
                has_checkpoint = True
                break
    if not os.path.exists(config_path) or not has_checkpoint:
        _original_print(f"Downloading HF model {hf_repo} to {os.path.abspath(model_dir)} ...")
        snapshot_download(repo_id=hf_repo, local_dir=model_dir)
        _original_print("Download complete.")
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map=None, trust_remote_code=True)
    return model, model_dir


# Vision + LM method groups live in sibling files and are mixed into the
# concrete engine below (see their module docstrings). They import nothing
# from this module, so the 3-file split has no import cycle.
from gemma4_e2b_vision import (Gemma4VisionMixin, VISION_QUANT_PRECISION,
                               VISION_CANONICAL_SIZE)
from gemma4_e2b_lm import (Gemma4LMMixin, ST_ISA_BYTES_PER_CALL, strassen_lane_bytes,
                           strassen_lane_level)
from gemma4_e2b_audio import (Gemma4AudioMixin, build_audio_weight_section)


class Gemma4_UnifiedEngine(Gemma4LMMixin, Gemma4VisionMixin,
                           Gemma4AudioMixin, UnifiedEngine):
    """UnifiedEngine specialized to Gemma4 E2B (LM path): loads config + weight
    bin, compiles prefill/decoder into one bin, runs prefill + decode. Numeric
    checks live in gemma4_e2b_numeric.py."""

    def _kv_cache_bytes_estimate(self) -> int:
        """Bytes of one of the K / V caches at MAX_CONTEXT_SIZE (tensor_init's
        layout), for layers that own KV state. The KV-shared layers come from
        the weight manifest when it is on disk; otherwise every layer counts."""
        shared = set()
        manifest = os.path.join(self.script_dir,
                                os.path.dirname(self._cfg["paths"]["weights_bin"]), "params.json")
        try:
            with open(manifest) as f:
                shared = set(int(k) for k in json.load(f)["host_section"]["manifest"]
                             .get("kv_shared_map", {}))
        except (OSError, KeyError, ValueError):
            pass
        total = 0
        for layer in range(self.LAYER_SIZE):
            if layer in shared:
                continue
            hd = (self.head_dim if layer in self._full_attention_layers
                  else self.head_dim_sliding)
            total += self.num_kv_heads * self.MAX_CONTEXT_SIZE * hd * self.bytes_per_element
        return total

    def _plan_kintex_capacity(self):
        """Check the full private and shared allocation before loading weights.

        Count K/V on every layer as a conservative upper bound; the real loader
        can omit borrowed K/V layers after reading the host manifest. Every
        projection and the LM head have ONE private layout read by both prefill
        and decode -- N-slices, except down's K-slices (same size) -- and none
        is loaded shared.
        """
        import copy
        arena = copy.deepcopy(self.mc_arena)
        private_bytes = 0
        for layer in range(self.LAYER_SIZE):
            _, q, kv = self._get_layer_attention_dims(layer)
            mlp = self._get_mlp_elements(layer)
            shapes = [(self.vector_length, q), (q, self.vector_length),
                      (self.vector_length, kv), (self.vector_length, kv),
                      (self.vector_length, mlp), (self.vector_length, mlp),
                      (mlp, self.vector_length)]
            for K, N in shapes:
                columns = N // self.multi_core
                # All supported E2B two-engine widths are full 64-column blocks.
                if N % self.multi_core or columns % UE_VECTOR_SIZE:
                    raise ValueError("Kintex E2B projections require whole 64-column shards")
                private_bytes += ((columns * K // 2 + 63) & ~63)
                private_bytes += ((columns * K // UE_VECTOR_SIZE * 2 + 63) & ~63)
        columns = self.EMBEDDING_ELEMENTS // self.multi_core
        private_bytes += columns * self.vector_length // 2
        private_bytes += columns * self.vector_length // UE_VECTOR_SIZE * 2
        if private_bytes > self._tile_private_reserve_bytes:
            raise MemoryError(
                f"Kintex E2B private projections need {private_bytes / 2**20:.2f} MiB/core; "
                f"reserved {self._tile_private_reserve_bytes / 2**20:.0f} MiB")
        for engine in range(self.multi_core):
            arena.alloc_weights(engine, private_bytes, "LM private projections (upper bound)")

        # Mirror the actual shared loader's allocation granularity. Contiguity
        # matters: each compact layer and non-layer region must fit one tail.
        layer_bytes = sum((self.weight_defs[item["key"] + "_SIZE"] + 127) & ~127
                          for item in self._cfg["layers"]["structure"]
                          if item["key"] not in self.PROJ_SHARED_REGION_KEYS)
        for layer in range(self.LAYER_SIZE):
            arena.alloc_shared(layer_bytes, f"lm.layer{layer}")
        non_layer = [item["key"] for item in self._cfg["layers"]["non_layer"]
                     if item["key"] not in ("ROPE_LOCAL", "ROPE_GLOBAL")
                     and item["key"] not in self.LM_HEAD_REGION_KEYS]
        for key in [*non_layer, "ROPE_LOCAL", "ROPE_GLOBAL"]:
            arena.alloc_shared(self.weight_defs[key + "_SIZE"], key)
        arena.alloc_shared(UE_VECTOR_SIZE * UE_VECTOR_SIZE * self.bytes_per_element,
                           "vision identity")
        # The KV cache and the audio program also come from the shared pool
        # under a tiled map (tensor_init, compile_audio_fpga).
        kv_bytes = self._kv_cache_bytes_estimate()
        arena.alloc_shared(kv_bytes, "kv cache V")
        arena.alloc_shared(kv_bytes, "kv cache K")
        from gemma4_e2b_audio import AUDIO_ISA_BYTES
        arena.alloc_shared(AUDIO_ISA_BYTES, "audio ISA")

        rows = max(self.max_prefill_seq_len, 1)
        mlp_lane = max(self.mlp_elements, self.mlp_elements_wide) // self.multi_core
        lane_bytes = rows * mlp_lane * self.bytes_per_element
        partial_bytes = rows * self.vector_length * self.bytes_per_element
        attention_bytes = (self._attention_buffer_sizes()["engine_scratch"]
                           * self.bytes_per_element)
        for engine in range(self.multi_core):
            for name, size in (("gate", lane_bytes), ("up", lane_bytes),
                               ("product", lane_bytes), ("down partial", partial_bytes)):
                arena.alloc_tensor(engine, size, f"prefill {name}")
            if engine:
                arena.alloc_tensor(engine, attention_bytes, "prefill attention")
                # Vision's canonical 2520-patch attention scratch is <16 MiB.
                arena.alloc_tensor(engine, 16 << 20, "vision attention upper bound")
        return {"private_weights_upper_bound": private_bytes,
                "shared_weight_bytes": sum(item["size"] for item in arena._shared_allocs
                                            if item["what"] not in (
                                                "TENSOR.window", "kv cache V",
                                                "kv cache K", "audio ISA")),
                "kv_cache_bytes": 2 * kv_bytes,
                "shared_free_bytes": arena.shared_free(),
                "tensor_bytes_per_engine": self._tile_tensor_bytes}

    # -- params allocation against the shared pool ---------------------------
    #
    # Under the model map the base class walks ONE cursor through a contiguous
    # params window. The tiled map has no such window -- the windows cover the
    # device -- so these redirect the same API at PrivateArena's shared pool:
    # each section is placed individually in whichever window tail has room, and
    # the "cursor" becomes a byte counter so that every caller's
    # `end - PARAMS_BASE` accounting still reports what it always reported.

    def allocate_params_dram(self, size_bytes: int, label: str | None = None,
                             align_bytes: int = 64) -> int:
        if not self._tiled_map:
            return super().allocate_params_dram(size_bytes, label, align_bytes)
        # 128 B, not the caller's 64: a shared section can land anywhere in a
        # window, and the SRAM row is the alignment every DMA base owes.
        addr = self.mc_arena.alloc_shared(
            size_bytes, label or "params", align=max(align_bytes, 128))
        self._params_staged += size_bytes
        if label is not None:
            self._dram_addresses[label] = addr
        return addr

    def get_params_dram_addr(self) -> int:
        if not self._tiled_map:
            return super().get_params_dram_addr()
        return self._params_staged

    def get_params_dram_usage(self) -> int:
        if not self._tiled_map:
            return super().get_params_dram_usage()
        return self._params_staged

    def reset_params_dram_addr(self) -> None:
        if not self._tiled_map:
            return super().reset_params_dram_addr()
        raise NotImplementedError(
            "the tiled map has no params cursor to rewind; a phase that wants "
            "its weights back must release to a PrivateArena shared_mark()")

    # AUDIO'S 192 MB WEIGHT REGION was a hardcoded 0x6c000000-0x78000000. That
    # address is only safe under the SINGLE-CORE map, where the low 2 GB is
    # empty: under the 512 MB multi-core map it lands inside engine 3's private
    # window, and under the tiled map inside engine 1's. Audio is not exercised
    # by the image/text paths, so the collision has been latent -- it is a real
    # bug either way, and the tiled map is not going to add a second one.
    AUDIO_WEIGHT_LEGACY_BASE = 0x6C000000         # the instance's _audio_weight_base, unless the wide map moves it
    AUDIO_WEIGHT_REGION_BYTES = 0x0C000000        # 192 MB

    def _audio_weight_region(self) -> tuple[int, int]:
        """(base, end) of the audio weight region for the active map."""
        if not self._tiled_map:
            base = getattr(self, "_audio_weight_base", self.AUDIO_WEIGHT_LEGACY_BASE)
            return (base, base + self.AUDIO_WEIGHT_REGION_BYTES)
        cached = getattr(self, "_audio_weight_extent", None)
        if cached is None:
            base = self.mc_arena.alloc_shared(
                self.AUDIO_WEIGHT_REGION_BYTES, "AUDIO_WEIGHTS.window")
            cached = (base, base + self.AUDIO_WEIGHT_REGION_BYTES)
            self._audio_weight_extent = cached
        return cached

    def _ensure_stage_scheduler(self, stage: str):
        """Return the shared scheduler for one stage, over the model-wide arena.

        Every worker, at every engine count, executes from its own window in
        ``self.mc_arena`` (upper 2 GB) — the old hand-rolled worker-ISA base and
        stride are gone, and so is the 2-core special case that parked a worker
        inside the lower-2 GB model map.

        THE ARENA IS PASSED IN, NOT BUILT PER STAGE. Vision and prefill get
        separate schedulers but must not get separate allocators: two allocators
        over one address range hand out the same addresses twice, and stage 2's
        worker programs land on stage 1's. Sharing the object keeps one cursor
        per engine for the whole run.
        """
        if self.multi_core == 1:
            return None
        scheduler = self._multi_core_schedulers.get(stage)
        if scheduler is None:
            scheduler = MultiEngineScheduler(
                self, num_engines=self.multi_core,
                engine_base_stride=0x00010000,
                arena=self.mc_arena,
                # ASYMMETRIC RENDEZVOUS for the sharded regions (vision encoder
                # and LM prefill). One four-phase round wraps each region instead
                # of an all-to-all barrier at entry and again at exit: O(N) checks
                # on the master and one per worker rather than O(N^2), half the
                # rendezvous, and no NOP timing margin -- every flag edge is
                # acknowledged, so it does not degrade as engines are added. Same
                # region API, same bodies; only the synchronisation changes.
                region_rendezvous="master_worker",
                allow_unaligned_rows=True,
                allow_more_than_two_engines=self.multi_core > 2)
            self._multi_core_schedulers[stage] = scheduler
        return scheduler

    @classmethod
    def _private_weight_bytes(cls, script_dir, multi_core: int, strassen: bool = False) -> int:
        """Per-engine bytes of the private IF4 projection slices, from the config.

        Every projection at its layer's real shape -- Q/O over all query heads,
        K/V over the KV heads (counted on every layer, though KV-shared layers
        stage none), gate/up/down at the layer's MLP width -- plus the LM head,
        split evenly over the engines, +5%, rounded up to 32 MiB. An upper
        bound, which is what a reserve declared before any weight is loaded
        needs, without the widest-layer padding of the file regions.
        """
        cfg = cls.load_config(script_dir=script_dir or SCRIPT_DIR)
        fi, model = cfg["file_info"], cfg["model"]
        hidden = int(fi["hidden_size"])
        num_kv = int(fi.get("num_key_value_heads", 1))
        num_q = int(fi.get("num_attention_heads", int(fi["group_size"]) * num_kv))
        full = set(int(i) for i in model["full_attention_layers"])
        wide_from = int(model.get("double_wide_mlp_first_layer", fi["num_layers"]))

        def if4(n, k):   # packed nibbles + one bf16 scale per 64-element block
            return n * k // 2 + n * (k // 64) * 2

        total = if4(int(fi["embedding_vocab"]), hidden)          # LM head
        for layer in range(int(fi["num_layers"])):
            hd = int(fi["head_dim"]) if layer in full else int(fi["head_dim_sliding"])
            mlp = int(fi["mlp_elements_wide"] if layer >= wide_from else fi["mlp_elements"])
            total += (2 * if4(hd * num_q, hidden)                # q, o
                      + 2 * if4(hd * num_kv, hidden)             # k, v
                      + 3 * if4(mlp, hidden))                    # gate, up, down
        per_engine = int(total / max(int(multi_core), 1) * 1.05)
        if strassen:        # the Strassen lanes' sum buffers + scratch (gemma4_e2b_lm._st_prepare)
            per_engine += cls._strassen_extra_bytes(script_dir, multi_core)[0]
        return (per_engine + (32 << 20) - 1) & ~((32 << 20) - 1)

    @classmethod
    def _strassen_extra_bytes(cls, script_dir, multi_core: int) -> tuple[int, int]:
        """(private weight bytes, ISA bytes) per engine that the Strassen prefill MLP adds:
        the sum buffers (one set each for gate, up and down) + scratch for the longest
        prefill program, and program
        space for 3 Strassen calls per Strassen layer (ST_ISA_BYTES_PER_CALL each,
        rounded up to whole PRIVATE_ALIGN). Zero below ST_MIN_ENGINES engines."""
        cfg = cls.load_config(script_dir=script_dir or SCRIPT_DIR)
        fi, model = cfg["file_info"], cfg["model"]
        hidden = int(fi["hidden_size"])
        wide_from = int(model.get("double_wide_mlp_first_layer", fi["num_layers"]))
        mlps = [int(fi["mlp_elements_wide"] if layer >= wide_from else fi["mlp_elements"])
                for layer in range(int(fi["num_layers"]))]
        rows = int(model.get("max_prefill_seq_len", model["max_context_size"]))
        rows -= rows % 2
        calls = 3 * sum(1 for mlp in mlps if strassen_lane_level(hidden, mlp, int(multi_core)))
        isa = -(-calls * ST_ISA_BYTES_PER_CALL // PRIVATE_ALIGN) * PRIVATE_ALIGN
        return strassen_lane_bytes(rows, hidden, mlps, int(multi_core)), isa

    def __init__(self, script_dir: str | None = None,
                 vision_kernel: str = "matmatmul", prefill_kernel: str = "streaming",
                 decode_kernel: str = "streaming", multi_core: int = 1,
                 bin_reuse: bool = False, strassen: bool = True):
        for stage, kernel in (("vision", vision_kernel), ("prefill", prefill_kernel),
                              ("decode", decode_kernel)):
            if kernel not in ("streaming", "matmatmul"):
                raise ValueError(f"unsupported {stage} kernel: {kernel}")
        if vision_kernel == "streaming":
            raise NotImplementedError(
                "--vision-kernel streaming is not supported: the vision patch-embed "
                "projection passes clamp_min/clamp_max, but quantized_matmat_core "
                "(the streaming path) lacks clamp support. Use --vision-kernel "
                "matmatmul (the default) until clamp is added to quantized_matmat_core.")
        if os.environ.get("GEMMA4_PENALTY", "0") == "1":
            raise RuntimeError(
                "GEMMA4_PENALTY=1 is temporarily unsupported: the dynamic streaming "
                "quantized_matmat_core must gain broadcast-bias support before the "
                "on-FPGA penalty can be re-enabled.")
        if not 1 <= multi_core <= MULTI_CORE_MAX_ENGINES:
            raise ValueError(
                f"multi_core must be between 1 and {MULTI_CORE_MAX_ENGINES}, "
                f"got {multi_core}")
        if multi_core > 1 and vision_kernel != "matmatmul":
            raise ValueError("multi-engine vision projection sharding requires --vision-kernel matmatmul")
        if multi_core > 1:
            prefill_kernel = "matmatmul"
        self.vision_kernel = vision_kernel
        self.prefill_kernel = prefill_kernel
        self.decode_kernel = decode_kernel
        self.multi_core = multi_core
        # One engine, weights past the single-engine region: the wide map (above).
        self._wide_single_engine = (
            multi_core == 1
            and self._private_weight_bytes(script_dir, 1) > SINGLE_ENGINE_PARAMS_BYTES)
        _wide = WIDE_SINGLE_ENGINE if self._wide_single_engine else {}

        def _address(variable: str, key: str, default: int) -> int:
            stated = os.environ.get(variable)
            return int(stated, 0) if stated else _wide.get(key, default)
        self._params_base_addr = _address("UE_PARAMS_BASE", "params_base", 0x80000000)
        self._lm_isa_base_addr = _address("UE_LM_ISA_BASE", "lm_isa_base", 0xFF620000)
        self._audio_weight_base = _address("UE_AUDIO_WEIGHT_BASE", "audio_weight_base", 0x6C000000)
        self._audio_isa_base_addr = _address("UE_AUDIO_ISA_BASE", "audio_isa_base", 0x78000000)
        self._context_size = (MAX_CONTEXT_SIZE if os.environ.get("UE_MAX_CONTEXT_SIZE")
                              else min(MAX_CONTEXT_SIZE, _wide.get("max_context_size", MAX_CONTEXT_SIZE)))
        if self._wide_single_engine:
            print(f"[map] wide single-engine map ({MODEL_TITLE}: weights exceed the "
                  f"{SINGLE_ENGINE_PARAMS_BYTES >> 20} MiB region): params @ 0x{self._params_base_addr:X}, "
                  f"LM ISA @ 0x{self._lm_isa_base_addr:X}, audio weights @ 0x{self._audio_weight_base:X}, "
                  f"audio ISA @ 0x{self._audio_isa_base_addr:X}, context {self._context_size}")
        # Program-image reuse: OFF by default (recompile programs.bin fresh every
        # run). --bin-reuse opts into reusing a matching cached section instead.
        # run_from_bin (set by main() for --run-from-bin) makes a cache miss fatal.
        self.bin_reuse = bin_reuse
        self.run_from_bin = False
        # Prefill MLP lanes on Strassen (gemma4_e2b_lm, ST_*): only at ST_MIN_ENGINES+
        # engines on the tiled map. --no-strassen: exactly the plain code and layout.
        self.strassen = bool(strassen)
        self._multi_core_schedulers = {}
        self._prefill_shard_m_regs = None
        engine_base = user_dma_core.UE_0_BASE_ADDR
        # Preserve Alveo's shared-pool map. Kintex needs the same compact
        # loader across its two 2 GiB DDR channels to fit the shared model
        # and all private projections in 4 GiB.
        self._use_multicore_dram_layout = multi_core > 1
        if self._use_multicore_dram_layout and (
                user_dma_core.ANDROMEDA_CORE_COUNT is None
                or user_dma_core.AVAILABLE_DRAM_SIZE_GB is None):
            user_dma_core.configure_clock_from_hardware()
        self._kintex_tiled_map = (multi_core == 2
                                  and user_dma_core.ANDROMEDA_CORE_COUNT == 2
                                  and user_dma_core.AVAILABLE_DRAM_SIZE_GB == 4)
        if self._use_multicore_dram_layout and not self._kintex_tiled_map:
            require_multicore_dram(multi_core, MODEL_TITLE)
        self._tile_window_bytes = (KINTEX_TILE_BYTES if self._kintex_tiled_map
                                   else TILED_WINDOW_BYTES)
        self._tile_tensor_bytes = (KINTEX_PRIVATE_TENSOR_BYTES if self._kintex_tiled_map
                                   else TILED_TENSOR_BYTES)
        # Below TILED_MAP_MIN_ENGINES the packed map uses the slice sizes proven at
        # 2 engines on kintex7: each worker carries a larger share of the program.
        self._tile_isa_bytes = (KINTEX_ISA_BYTES if (self._kintex_tiled_map
                                                     or multi_core < TILED_MAP_MIN_ENGINES)
                                else TILED_ISA_BYTES)
        if self._tile_isa_bytes == KINTEX_ISA_BYTES and bank_rows() * 4 <= hw_rows():
            self._tile_isa_bytes = KINTEX_ISA_BYTES_REDUCED_SRAM
        if self.strassen:   # every Strassen call adds program on every engine
            self._tile_isa_bytes += self._strassen_extra_bytes(script_dir, multi_core)[1]
        # The floor per map, raised to what this model's slices need (E4B).
        self._tile_private_reserve_bytes = max(
            KINTEX_PRIVATE_RESERVE_BYTES if self._kintex_tiled_map
            else TILED_PRIVATE_RESERVE_BYTES,
            self._private_weight_bytes(script_dir, multi_core, self.strassen))
        # THE TILED MAP IS SELECTED BY ENGINE COUNT AND BOARD. Kintex uses
        # its two 2 GiB controller windows. At 8 engines on a characterised
        # Alveo board, the windows become 1 GiB and
        # cover the device; anything else keeps the 512 MiB map unchanged. A
        # board with no tiling map is NOT silently downgraded -- it says so,
        # because the difference is 2 GiB of arena and the decode shard budget.
        self._tiled_map = False
        self._tile_bases = None
        self._shared_region = None
        self._params_staged = 0        # bytes placed into the pool (tiled map only)
        # THE PACKED MAP (interleaved DRAM: the U50 and the kintex7). Every
        # address already spreads over all memory controllers, so a window no
        # longer has to be a whole controller or switch region. Each core's
        # window holds only what is private -- the shard reserve, its ISA and
        # tensor slices -- the windows sit back to back from 0, and everything
        # shared (weights, the tensor extent, KV cache) goes to ONE contiguous
        # region above them that runs to the end of the device.
        # Every multi-engine count, not only kintex7 x2 and >= 8 engines: the
        # 512 MiB model map below cannot hold 2..7 engines on the U50 -- at 2 the
        # prefill attention scratch overflows its 16 MiB tensor slice (E2B), the
        # LM tensor region overflows the 2 GB map (E4B), and the decode shards need
        # ~608 MiB per engine against a 496 MiB arena.
        _packed = dram_interleaved() and self._use_multicore_dram_layout
        if _packed:
            _window = (self._tile_private_reserve_bytes + self._tile_isa_bytes
                       + self._tile_tensor_bytes)
            self._tile_window_bytes = -(-_window // PRIVATE_ALIGN) * PRIVATE_ALIGN
            self._tile_bases = [i * self._tile_window_bytes for i in range(multi_core)]
            _packed_end = multi_core * self._tile_window_bytes
            _dram_bytes = user_dma_core.AVAILABLE_DRAM_SIZE_GB << 30
            if _packed_end >= _dram_bytes:
                raise MemoryError(
                    f"{MODEL_TITLE}: {multi_core} private windows of "
                    f"{self._tile_window_bytes / 2**20:.0f} MiB leave no shared region "
                    f"in {_dram_bytes / 2**30:.0f} GiB")
            self._shared_region = (_packed_end, _dram_bytes - _packed_end)
            self._tiled_map = True
        elif self._kintex_tiled_map:
            self._tile_bases = [0, KINTEX_TILE_BYTES]
            self._tiled_map = True
        elif multi_core >= TILED_MAP_MIN_ENGINES:
            try:
                self._tile_bases = tiled_window_bases(
                    multi_core, TILED_WINDOW_BYTES, MODEL_TITLE)
                self._tiled_map = True
            except (ValueError, RuntimeError) as exc:
                print(f"  [map] tiled 1 GiB map unavailable, using the 512 MiB "
                      f"windows: {exc}")
        self._board_windows = None
        _model_base = user_dma_core.DRAM_START_ADDR
        if self._use_multicore_dram_layout and not self._tiled_map:
            self._board_windows, _model_base = model_multicore_layout(multi_core)
        elif self._tiled_map:
            _model_base = MULTI_CORE_MODEL_BASE  # overwritten by the shared pool below
        _rebase = _model_base - user_dma_core.DRAM_START_ADDR
        # Every DRAM address in a compiled program image is a literal baked
        # against the map below, so a cached section is only reusable by a run
        # with the SAME layout. The program bin/meta path -- run and profile,
        # compiler and loader -- must agree on this tag.
        self.dram_layout = (f"pack{multi_core}" if self._shared_region is not None
                            else f"tile{multi_core}" if self._tiled_map
                            else f"mcmap{multi_core}" if self._use_multicore_dram_layout
                            else "legacy")
        # Gemma4 DRAM layout. ONE model map, used at EVERY engine count: the
        # original 2 GB window, unchanged from the single-core path apart from
        # the whole-map rebase above. Adding engines does not move a single
        # model address RELATIVE to the map base.
        #
        # MODEL MAP, upper 2 GB (all engine counts):
        #   PARAMS  weights   : 0x80000000 – 0xE1000000  (1552 MiB)
        #   TENSOR  acts/scr  : 0xE1000000 – 0xFF000000  (480 MiB, LM<->vision)
        #   ISA vision core0  : 0xFF000000 – 0xFF400000  (4 MiB, master)
        #   ISA reserved      : 0xFF400000 – 0xFF620000  (2.125 MiB)
        #   ISA LM            : 0xFF620000 – 0x100000000 (9.875 MiB, master)
        # On a 12-core bitstream every address above is + 4 GB, i.e. the same map
        # at 0x180000000 – 0x200000000. Vision and LM programs remain resident at
        # disjoint addresses. Only MASTER programs live here -- workers moved out
        # (below).
        #
        # MULTI-CORE PRIVATE SPACE — empty at 1 core. It is NOT hand-partitioned:
        # it goes to multi_engine_shard.PrivateArena, which splits it into one
        # window per engine, each laid out [ weights | ISA | tensor ] with the two
        # fixed slices at the TOP:
        #   Legacy map (< 12-core HW), the whole lower 2 GB:
        #     8 engines  -> 256 MiB/window: 224 MiB weights + 16 ISA + 16 tensor
        #   12-core HW map, a fixed [0, 6 GB) arena of TWELVE 512 MiB windows,
        #   allocated whatever the run's engine count is (a --multi-core 6 run
        #   uses regions 0..5 and leaves 6..11 unused; it does not resize the six
        #   active windows to 1 GB or move the primary model map):
        #     any count -> 512 MiB/window: 480 MiB weights + 16 ISA + 16 tensor
        # The ISA slice holds that engine's worker program (~1.7 MB today); the
        # tensor slice holds everything an engine must not share -- vision attn
        # scratch (13.12 MiB) and prefill attn scratch (1.50 MiB) both come out
        # of it. The weight arena is unused so far and is what decoder weight
        # sharding will draw on.
        #
        # WHY BELOW THE MODEL MAP AND NOT ABOVE IT. The model map begins at its
        # params base and every model address is allocated upwards from there,
        # so nothing the model owns can ever reach below it. A private window
        # carved from the space underneath therefore cannot alias model memory
        # however the model's cursors move -- which is the whole point, and is
        # the same arrangement gemma3 uses. The 12-core map keeps that invariant
        # with more room on both sides: 6 GB of arena, 2 GB of model.
        #
        # ONE arena object serves the whole run (self.mc_arena): the model
        # allocates scratch from it during tensor init, and every stage's
        # MultiEngineScheduler is handed the SAME object, so there is exactly one
        # cursor per engine rather than one per scheduler.
        # Window 0 belongs to core 0, which keeps its own tensor-arena buffers;
        # its window stays reserved so engine index == window index everywhere.
        self.DRAM_END = 0x100000000 + _rebase
        _params_base  = self._params_base_addr + _rebase
        _tensor_base  = 0xE1000000 + _rebase
        self.VISION_ISA_BASE             = 0xFF000000 + _rebase
        self.VISION_WORKER_ISA_BASE      = 0xFF400000 + _rebase
        self.LM_ISA_BASE                 = self._lm_isa_base_addr + _rebase
        # Per-engine private windows, laid out by the library. Uniform at EVERY
        # engine count -- vision and prefill are sequential and share one arena,
        # so engine i always owns the same window in both, and the window is a
        # fixed 512 MB whatever the engine count (the arena grows instead).
        if self._tiled_map:
            # Windows COVER the device, so there is no model map above them: the
            # ISA moves inside the windows and everything shared is carved from
            # their tails. See "THE TILED MAP" above.
            # THE BASES ARE THE BOARD'S, NOT base-plus-stride. On the 16 GiB
            # image a core's window is a (stack, MC) region and the assignment
            # is a permutation -- core 1 at 9 GiB, core 9 at 1 GiB -- so the
            # arena is built FROM tiled_window_bases() rather than tiling 0 and
            # checking the result against it.
            self.mc_arena = PrivateArena(
                multi_core,
                windows=[(base, self._tile_window_bytes) for base in self._tile_bases],
                isa_bytes=self._tile_isa_bytes, tensor_bytes=self._tile_tensor_bytes,
                shared_region=self._shared_region, verbose=True)
            _actual = [self.mc_arena.window_base(i) for i in range(multi_core)]
            if _actual != self._tile_bases:
                raise AssertionError(
                    "private windows do not match this board's map: "
                    f"{[hex(a) for a in _actual]} against "
                    f"{[hex(b) for b in self._tile_bases]}")
            # The top of the map: the end of the shared region in the packed
            # map; otherwise the top of the highest window (the windows no
            # longer start at 0 and run up, so this is a bound, not a size).
            self.DRAM_END = (sum(self._shared_region) if self._shared_region is not None
                             else max(self._tile_bases) + self._tile_window_bytes)
            # Private space is claimed before a single shared byte is lent.
            self.mc_arena.reserve_private(self._tile_private_reserve_bytes)
            # Core 0 holds both master images at disjoint addresses, exactly as
            # the model map did; workers use their own windows' slices.
            self.VISION_ISA_BASE = self.mc_arena.isa_base(0)
            self.LM_ISA_BASE = self.VISION_ISA_BASE + TILED_VISION_ISA_BYTES
            self.MASTER_ISA_LIMIT = self.mc_arena.isa_limit(0)
            if self.LM_ISA_BASE >= self.MASTER_ISA_LIMIT:
                raise AssertionError(
                    f"master ISA slice ({self._tile_isa_bytes // 2**20} MiB) cannot "
                    f"hold the vision image plus the LM image")
            self.VISION_WORKER_ISA_BASE = self.LM_ISA_BASE
            # ONE CONTIGUOUS TENSOR ARENA, carved first, while the largest run is
            # still free. Vision top-places its weights against the top and grows
            # scratch up from the base, so this cannot be scattered.
            _tensor_base = self.mc_arena.alloc_shared(
                TILED_TENSOR_EXTENT_BYTES, "TENSOR.window")
            self.TENSOR_LIMIT = _tensor_base + TILED_TENSOR_EXTENT_BYTES
            # PARAMS IS AN ACCOUNTING ORIGIN, NOT A WINDOW: weight sections are
            # placed one at a time by allocate_params_dram into whichever window
            # tail has room.
            _params_base = 0
        elif self._use_multicore_dram_layout:
            self.mc_arena = PrivateArena(
                multi_core, windows=self._board_windows, verbose=True)
        else:
            self.mc_arena = None
        # Top of the vision tensor arena (vision weights are top-placed against
        # it; scratch stays below). In the multi-core layout every worker ISA
        # lives in the dedicated ISA region, so the tensor arena simply runs up
        # to VISION_ISA_BASE for any engine count.
        # Top of the vision tensor arena. Under the model map that is where the
        # vision ISA starts; under the tiled map the ISA is elsewhere entirely
        # and the arena is a standalone extent, so it is the extent's end.
        self.VISION_ARENA_TOP = (self.TENSOR_LIMIT if self._tiled_map
                                 else self.VISION_ISA_BASE)
        _program_base = self.LM_ISA_BASE
        if self.mc_arena is not None:
            # Literal addresses are baked into every stage. The old tile8 tag
            # collided between the U50 and U55C even though their bases differ.
            placement = [_params_base, _tensor_base, self.DRAM_END,
                         self.VISION_ISA_BASE, self.LM_ISA_BASE,
                         [(r.base, r.weight_limit, r.isa_base, r.tensor_base)
                          for r in self.mc_arena.regions]]
            if self._shared_region is not None:
                placement.append(list(self._shared_region))
            signature = hashlib.sha256(json.dumps(placement).encode()).hexdigest()[:12]
            self.dram_layout += f"_{signature}"
        super().__init__(BASE_ADDR=engine_base,
                          params_dram_base=_params_base,
                          program_dram_base=_program_base,
                          tensor_dram_base=_tensor_base)
        self.script_dir = script_dir or SCRIPT_DIR
        self._cfg = self.load_config(script_dir=self.script_dir)
        self.weight_defs = self._cfg["_weight_defs"]

        fi = self._cfg["file_info"]
        model = self._cfg["model"]
        paths = self._cfg["paths"]
        # HF config.json text_config / vision_config rms_norm_eps (1e-6), added as N * eps on the
        # LALU RSQRT step (audio reads audio_config.rms_norm_eps into AUD_RMS_EPS); softmax adds a
        # small guard epsilon to sum(exp) (1 / (eps + sum)), so a fully masked row gives 0, not NaN.
        self.rms_norm_eps = float(model.get("rms_norm_eps", 1e-6))
        self.vision_rms_norm_eps = float(model.get("vision_rms_norm_eps", 1e-6))
        self.softmax_epsilon = 1e-10

        self.vector_length = fi["hidden_size"]
        self.head_dim = fi["head_dim"]  # 512 (max, for uniform sizing)
        self.head_dim_sliding = fi["head_dim_sliding"]  # 256
        self.per_layer_input_dim = fi["per_layer_input_dim"]  # 256
        self.bytes_per_element = fi["bytes_per_element"]
        self.group_size = fi["group_size"]
        self.mlp_elements = fi["mlp_elements"]
        self.mlp_elements_wide = fi.get("mlp_elements_wide", fi["mlp_elements"])
        # Attention heads. group_size is query heads PER KV head (GQA ratio):
        # E2B has 8 query heads over 1 KV head, E4B 8 over 2 (group_size 4).
        self.num_kv_heads = int(fi.get("num_key_value_heads", 1))
        self.num_q_heads = int(fi.get("num_attention_heads",
                                      self.group_size * self.num_kv_heads))
        if self.num_q_heads != self.group_size * self.num_kv_heads:
            raise ValueError(
                f"num_attention_heads {self.num_q_heads} != group_size "
                f"{self.group_size} x num_key_value_heads {self.num_kv_heads}")
        # q_size / k_size: bytes of one token's Q / K row (all heads).
        self.q_size = self.head_dim * self.num_q_heads * self.bytes_per_element
        self.k_size = self.head_dim * self.num_kv_heads * self.bytes_per_element
        self.MAX_CONTEXT_SIZE = self._context_size
        # Keep fallback config lookups (for example sliding_window) consistent
        # when the source macro is changed without editing the JSON file.
        model["max_context_size"] = self.MAX_CONTEXT_SIZE
        if (self.MAX_CONTEXT_SIZE < MIN_CONTEXT_SIZE
                or self.MAX_CONTEXT_SIZE > MAX_CONTEXT_SIZE
                or self.MAX_CONTEXT_SIZE % 64):
            raise ValueError(
                f"max_context_size must be a 64-aligned value in "
                f"[{MIN_CONTEXT_SIZE}, {MAX_CONTEXT_SIZE}], got "
                f"{self.MAX_CONTEXT_SIZE}")
        self.LAYER_SIZE = fi["num_layers"]
        self.EMBEDDING_ELEMENTS = fi["embedding_vocab"]
        self._isa_reg_counter = 1
        fixed = self._cfg.get("fixed_isa_regs", {})
        # Dynamic-PBI register binding (gemma3-style). Config keys:
        #   TMP_REG (scratch for reg_mul_imm + add_imm address math)
        #   GPR_SEQ_LEN_REG     — runtime seq_len / decode_pos
        #   GPR_Q_SEQ_LEN_REG   — seq_len × group_size (Q-side row count)
        #   GPR_BUCKET_IDX_REG  — retired bucket selector, now a general scratch reg
        #       (reused by vision RoPE loops). Bound to self.gpr_scratch below. The
        #       JSON key keeps its legacy name for gemma4_e2b_run_from_bin.py, which
        #       still reads it; rename the key when that file is migrated.
        #   GPR_ALIGNED_SEQ_LEN_REG — feeds unified_attention_core's dynamic aligned_seq_len
        self.TMP_REG       = fixed["TMP_REG"]
        self.gpr_seq_len    = fixed["GPR_SEQ_LEN_REG"]
        self.gpr_q_seq_len  = fixed["GPR_Q_SEQ_LEN_REG"]
        self.gpr_scratch    = fixed["GPR_BUCKET_IDX_REG"]  # retired bucket reg → scratch
        self.gpr_aligned_seq_len = fixed["GPR_ALIGNED_SEQ_LEN_REG"]
        # Dynamic GPR allocation starts past the five reserved regs. The ISA
        # register file holds 63 GPRs total (see user_dma_core.py's
        # matmat_mul_dynamic_core), so this leaves ample headroom.
        self._isa_reg_counter = 6
        self._isa_reg_base = 6  # one-shot mode resets the allocator to this base per sub-op
        self.causal_mask_upper = False
        self._rope_global_layers = set(model["rope_global_layers"])
        self._full_attention_layers = set(model["full_attention_layers"])
        self._double_wide_mlp_first = model.get("double_wide_mlp_first_layer", fi["num_layers"])
        self._end_of_turn_token_id = model["end_of_turn_token_id"]
        # Sliding-attention window. Sliding layers (i.e. layers NOT in
        # full_attention_layers) are limited to attending the last
        # `sliding_window` tokens. Default to MAX_CONTEXT_SIZE so older configs
        # without this key keep their old behaviour (no real windowing).
        self.sliding_window = model.get("sliding_window", model["max_context_size"])
        # max_prefill_seq_len caps the LM prefill attention shapes independently
        # of max_context_size. Decode may still need MAX_CONTEXT_SIZE KV rows, so
        # tensor_init sizes shared attention buffers for the larger aligned shape.
        self.max_prefill_seq_len = model.get("max_prefill_seq_len", model["max_context_size"])
        if self.max_prefill_seq_len > self.MAX_CONTEXT_SIZE:
            raise ValueError(
                f"max_prefill_seq_len ({self.max_prefill_seq_len}) cannot exceed "
                f"max_context_size ({self.MAX_CONTEXT_SIZE})")
        # KV sharing map: built from HF model during weight_init
        self._kv_shared_map = {}  # layer_idx -> reference_layer_idx (populated in weight_init)
        self._gamma_bin_offset = self._cfg["special"]["rms_norm"]["gamma_offset"]
        self._per_layer_model_proj_scale = model["per_layer_model_proj_scale"]
        self._per_layer_input_scale = model["per_layer_input_scale"]
        self.prefill_seq = None

        self._weights_bin_rel = paths["weights_bin"]
        self._kintex_capacity_plan = (self._plan_kintex_capacity()
                                      if self._kintex_tiled_map else None)
        self.weight_init()
        self.tensor_init()

        # Vision-attention IDENTITY: unified_attention_core needs a
        # UE_VECTOR_SIZE² bf16 identity for its V-transpose. The LM one
        # (IDENTITY_DRAM_ADDR) lives in the tensor region that vision scratch
        # overwrites, so keep a copy in the PARAMS region (untouched by vision
        # scratch @ tensor DRAM and vision ISA @ 0xa0000000).
        self._vis_identity_dram = self.allocate_params_dram(
            UE_VECTOR_SIZE * UE_VECTOR_SIZE * self.bytes_per_element)
        self.dma_to_accelerator_memory(
            self._vis_identity_dram, torch.eye(UE_VECTOR_SIZE, dtype=torch.bfloat16))
        # Snapshot the LM weight-DRAM high-water mark now, before any vision run
        # advances the params cursor (its cursor isn't restored). Used by
        # write_run_summary as the "total weight DRAM" figure (~1540.4 MB).
        self._lm_weight_dram_bytes = self.get_params_dram_usage()
        # THESE TWO BOUNDS ARE THE CONTIGUOUS MODEL MAP'S. They compare one
        # rising cursor against the base of the region above it, which is only
        # meaningful while params and tensors are adjacent ranges. Under the
        # tiled map params is an accounting origin (sections are scattered
        # across window tails, and PrivateArena raises on its own when a tail
        # cannot host one), and the tensor arena is a carved extent whose real
        # bound is its end -- not the vision ISA, which now lives in a window.
        if self._tiled_map:
            if self.get_tensor_dram_addr() > self.TENSOR_LIMIT:
                raise MemoryError(
                    f"Gemma4 tensors overflow the carved arena: "
                    f"end=0x{self.get_tensor_dram_addr():X}, "
                    f"extent_end=0x{self.TENSOR_LIMIT:X} "
                    f"({TILED_TENSOR_EXTENT_BYTES // 2**20} MiB)")
        else:
            if self.get_params_dram_addr() > self._tensor_dram_base:
                raise MemoryError(
                    f"Gemma4 weights overflow the 2-GB layout: "
                    f"end=0x{self.get_params_dram_addr():X}, "
                    f"tensor_start=0x{self._tensor_dram_base:X}")
            if self.get_tensor_dram_addr() > self.VISION_ISA_BASE:
                raise MemoryError(
                    f"Gemma4 tensors overflow the 2-GB layout: "
                    f"end=0x{self.get_tensor_dram_addr():X}, "
                    f"vision_program_start=0x{self.VISION_ISA_BASE:X}")

    @staticmethod
    def load_config(config_path: str | None = None, script_dir: str | None = None) -> dict:
        """Load gemma4_e2b_config.json and build weight_defs (offset/size dict) from regions."""
        if config_path is None:
            script_dir = script_dir or SCRIPT_DIR
            config_path = os.path.join(script_dir, f"{MODEL_NAME}_config.json")
        with open(config_path, "r") as f:
            cfg = json.load(f)
        weight_defs = {"LAYER_WEIGHT_SIZE": cfg["file_info"]["layer_size"]}
        for key, r in cfg.get("regions", {}).items():
            weight_defs[key] = _parse_offset(r["offset"])
            weight_defs[f"{key}_SIZE"] = r["size"]
        for key, r in cfg.get("non_layer_regions", {}).items():
            weight_defs[key] = _parse_offset(r["offset"])
            weight_defs[f"{key}_SIZE"] = r["size"]
        cfg["_weight_defs"] = weight_defs
        return cfg

    # --- shared plumbing (used by the vision/LM method groups) ---------------
    # These stay on the control class so the vision (gemma4_e2b_lm.py) and LM
    # (gemma4_e2b_vision.py) method groups reach them through `self` (MRO) and
    # never import from this module -- which keeps the split import-cycle free.
    def _set_silent(self, on: bool) -> bool:
        """Toggle library-print suppression (see module-level quiet_print) and
        return the previous state so callers can restore it. Encapsulates the
        module global so method groups in the sibling files never need a
        `global _SILENT_MODE` of their own."""
        global _SILENT_MODE
        prev = _SILENT_MODE
        _SILENT_MODE = on
        return prev

    def _loud(self, *args, **kwargs) -> None:
        """Progress print that bypasses suppression (the saved original print)."""
        _original_print(*args, **kwargs)

    def _ensure_model_loaded(self):
        """Load (downloading if missing) the HF model once and cache it on self.
        Centralizes the download in this control file so the vision/LM groups
        just read self.hf_model / self.hf_model_dir."""
        if getattr(self, "hf_model", None) is None:
            self.hf_model, self.hf_model_dir = _ensure_hf_model(self.script_dir, self._cfg)
            self.hf_model.eval()
        return self.hf_model, self.hf_model_dir

    def set_prefill_seq_vlm(self, image_path: str, prompt: str | None = None,
                            profile: bool = False, vision_host: bool = False) -> None:
        """VLM entry: run the vision encoder on FPGA or host, then stash the prompt token
        ids + image soft-token features so run_prefill's merge hooks splice them
        into the prompt embeddings (mm_token_type_ids == 1 → image positions).
        ``profile`` forwards to the encoder's per-phase FPGA-latency breakdown."""
        if prompt is None:
            prompt = "Describe this image in detail."
        self._report_prompt = prompt        # the prompt that ran (TEST_RESULT "input")
        if vision_host:
            image_features, token_ids, mm_types = self._run_vision_encoder_host(
                image_path, prompt)
        else:
            image_features, token_ids, mm_types = self._run_vision_encoder_fpga(
                image_path, prompt, profile=profile)
        self.prefill_seq = tuple(token_ids)
        self._image_features = image_features   # [N_soft, VIS_TEXT_H]
        self._mm_types = mm_types
        _n_img = int((torch.tensor(mm_types) == 1).sum().item())
        print(f"VLM prefill: {len(token_ids)} tokens ({_n_img} image, {len(token_ids) - _n_img} text)")

    def set_prefill_seq_audio(self, audio_path: str,
                              prompt: str | None = None) -> None:
        """Run the FPGA audio encoder and stage its soft tokens for LM prefill."""
        self._report_prompt = prompt or "Describe what you hear."   # TEST_RESULT "input"
        features, token_ids, mm_types = self._run_audio_encoder_fpga(
            audio_path, prompt or "Describe what you hear.")
        self.prefill_seq = tuple(token_ids)
        self._audio_features = features
        self._mm_types = mm_types
        print(f"Audio prefill: {len(token_ids)} tokens, "
              f"{sum(kind == 3 for kind in mm_types)} audio tokens")

    def set_prefill_seq_media(self, image_path: str | None = None, frames: int = 1,
                              audio_path: str | None = None,
                              audio_seconds: float | None = None,
                              prompt: str | None = None,
                              target_prefill_tokens: int | None = None,
                              prompt_base: str | None = None) -> None:
        """One user turn of [audio] + ``frames`` x [image] + text, encoders on FPGA.

        Each frame is its own image block and its own real vision-encoder run,
        in prompt order; the audio clip (trimmed or repeated to
        ``audio_seconds``) runs through the FPGA audio encoder. With
        ``target_prefill_tokens`` the text is grown with instruction filler
        until the whole prompt is that many tokens (fit_prompt_to_prefill).
        """
        from PIL import Image
        from transformers import AutoProcessor

        frames = max(int(frames or 1), 1) if image_path else 0
        self._ensure_model_loaded()
        processor = AutoProcessor.from_pretrained(self.hf_model_dir)
        images = None
        if image_path:
            image = Image.open(image_path).convert("RGB").resize(
                VISION_CANONICAL_SIZE, Image.BICUBIC)
            images = [image.copy() for _ in range(frames)]
        samples = None
        if audio_path:
            rate = processor.feature_extractor.sampling_rate
            samples = self._load_audio_samples(audio_path, rate, audio_seconds)

        # The frames first, then the audio. With the clip ahead of the image E4B
        # answers "there is no speech in the audio" (the source model does the
        # same in that order); frames first, both models transcribe it.
        media = [{"type": "image"}] * frames + ([{"type": "audio"}] if audio_path else [])

        def _content(text: str) -> list:
            return media + [{"type": "text", "text": text}]

        def _render(text: str):
            rendered = processor.apply_chat_template(
                [{"role": "user", "content": _content(text)}],
                add_generation_prompt=True, tokenize=False)
            kwargs = {"text": [rendered], "return_tensors": "pt"}
            if images is not None:
                kwargs["images"] = [images]
            if samples is not None:
                kwargs["audio"] = [samples]
                kwargs["sampling_rate"] = processor.feature_extractor.sampling_rate
            return processor(**kwargs)

        if prompt is None:
            prompt = prompt_base or (DEFAULT_IMAGE_AUDIO_PROMPT
                                     if image_path and audio_path and not target_prefill_tokens
                                     else DEFAULT_PROMPT_BASE)
            if target_prefill_tokens:
                prompt = fit_prompt_to_prefill(
                    processor.tokenizer,
                    lambda text: int(_render(text)["input_ids"].shape[1]),
                    int(target_prefill_tokens), prompt)
        self._fitted_prompt = prompt

        # Vision: one real encoder run per frame, features concatenated in order.
        image_features = None
        vis_hw_us, vis_e2e_s = 0.0, 0.0
        for f in range(frames):
            feats, _, _ = self._run_vision_encoder_fpga(image_path, "Describe this image.")
            image_features = feats if image_features is None else torch.cat((image_features, feats), 0)
            vis_hw_us += float(getattr(self, "_vis_last_latency_us", 0.0) or 0.0)
            vis_e2e_s += float(getattr(self, "_vis_e2e_s", 0.0) or 0.0)
            print(f"[media] vision frame {f + 1}/{frames}: {feats.shape[0]} soft tokens")
        if frames:
            # The summary reports the whole vision stage, every frame.
            self._vis_last_latency_us = vis_hw_us
            self._vis_e2e_s = vis_e2e_s
            self._vis_frames = frames

        if audio_path:
            proc_kwargs = {"images": [images]} if images is not None else None
            audio_features, token_ids, mm_types = self._run_audio_encoder_fpga(
                audio_path, prompt, target_seconds=audio_seconds,
                conversation_content=_content(prompt), processor_kwargs=proc_kwargs)
            self._audio_features = audio_features
        else:
            inputs = _render(prompt)
            token_ids = inputs["input_ids"][0].tolist()
            mm_types = inputs["mm_token_type_ids"][0].tolist()
        n_img = sum(t == 1 for t in mm_types)
        n_aud = sum(t == 3 for t in mm_types)
        if image_features is not None and image_features.shape[0] != n_img:
            raise RuntimeError(
                f"{frames} frame(s) produced {image_features.shape[0]} image features "
                f"for {n_img} image-token positions")
        self.prefill_seq = tuple(token_ids)
        self._image_features = image_features
        self._mm_types = mm_types
        self._media_counts = {"image_frames": frames, "image_tokens": n_img,
                              "audio_tokens": n_aud,
                              "audio_seconds": getattr(self, "_audio_seconds", None) if audio_path else None}
        print(f"Media prefill: {len(token_ids)} tokens ({n_img} image over {frames} frame(s), "
              f"{n_aud} audio, {len(token_ids) - n_img - n_aud} text)")

    def _program_image_paths(self, profile: bool = False) -> tuple[str, str]:
        bin_dir = os.path.join(self.script_dir, f"{MODEL_NAME}_bin")
        stem = "programs_profile" if profile else "programs"
        return (os.path.join(bin_dir, stem + ".bin"),
                os.path.join(bin_dir, stem + ".json"))

    # ------------------------------------------------------------------
    # Combined program image: ONE programs.bin holds every ISA section (vision
    # @ 0xa0000000, LM @ 0xc0000000, ...), each at its own baked DRAM base. The
    # bytes and addresses of each section are identical to a standalone build —
    # only the on-disk packaging is shared. programs.json carries a `sections`
    # map {name: {file_offset, size, dram_base, ...extra}}. Compiles merge their
    # section in (preserving others); loaders DMA a section to its dram_base.
    # ------------------------------------------------------------------
    def _read_program_sections(self, profile: bool = False) -> tuple[dict, bytes]:
        """Return ({name: section_meta}, whole_bin_bytes). Empty dict if none."""
        bin_path, meta_path = self._program_image_paths(profile)
        if not (os.path.exists(bin_path) and os.path.exists(meta_path)):
            return {}, b""
        with open(meta_path) as f:
            sections = json.load(f).get("sections", {})
        with open(bin_path, "rb") as f:
            data = f.read()
        return sections, data

    def _get_program_section(self, name: str, profile: bool = False):
        """Return (section_meta, section_bytes) for `name`, or (None, None).

        Served from the in-memory snapshot (_section_cache) when one is set, so
        a timed run never reads programs.bin from disk; see prepare_prefill_chunks."""
        cache = getattr(self, "_section_cache", None)
        if cache is not None and not profile and name in cache:
            return cache[name]
        sections, data = self._read_program_sections(profile)
        s = sections.get(name)
        if s is None:
            return None, None
        if s.get("dram_layout", "legacy") != self.dram_layout:
            return None, None
        # Version 2 aligns every dispatch entry to the jump instruction's
        # 64-byte boundary. Older images skip their first prefill DMA load.
        if s.get("program_format_version") != 2:
            return None, None
        return s, data[s["file_offset"]: s["file_offset"] + s["size"]]

    def _store_program_section(self, name: str, dram_base: int, section_bytes: bytes,
                               extra_meta: dict, profile: bool = False) -> None:
        """Merge one section into the combined programs bin, preserving every
        other section written by THIS run. Rewrites the file so offsets stay
        contiguous; sections are ordered by dram_base (vision 0xa0 before LM 0xc0).

        Fresh-compile hygiene: on a fresh run (``bin_reuse`` False) the FIRST
        section stored to a given image path in this process starts from an EMPTY
        image, so sections a previous run left behind are dropped — e.g. the
        vision_worker*/prefill_worker* sections from an earlier multi-core run
        when the current run is single-core. Without this, a fresh single-core
        image only overwrites its own vision/lm sections and the stale worker
        sections keep inflating the file (and the reported programs.bin size).
        Later stores in the same run merge normally, so this run's vision + LM
        (+ its own workers) all land. With ``--bin-reuse`` nothing is dropped:
        cached sections are preserved and only the recompiled one is replaced.
        """
        bin_path, meta_path = self._program_image_paths(profile)
        started = getattr(self, "_programs_bin_started", None)
        if started is None:
            started = self._programs_bin_started = set()
        if (not getattr(self, "bin_reuse", False)) and (bin_path not in started):
            sections, data = {}, b""          # fresh run: first store starts clean
        else:
            sections, data = self._read_program_sections(profile)
        started.add(bin_path)
        blobs = {k: data[s["file_offset"]: s["file_offset"] + s["size"]] for k, s in sections.items()}
        metas = {k: {kk: vv for kk, vv in s.items() if kk not in ("file_offset", "size")}
                 for k, s in sections.items()}
        blobs[name] = bytes(section_bytes)
        metas[name] = {"dram_base": f"0x{dram_base:X}", **extra_meta,
                       "dram_layout": self.dram_layout,
                       "program_format_version": 2}
        order = sorted(blobs, key=lambda k: int(metas[k]["dram_base"], 16))
        out = bytearray()
        new_sections = {}
        for k in order:
            b = blobs[k]
            new_sections[k] = {"file_offset": len(out), "size": len(b), **metas[k]}
            out.extend(b)
        os.makedirs(os.path.dirname(bin_path), exist_ok=True)
        bin_tmp, meta_tmp = bin_path + ".tmp", meta_path + ".tmp"
        with open(bin_tmp, "wb") as f:
            f.write(bytes(out)); f.flush(); os.fsync(f.fileno())
        with open(meta_tmp, "w") as f:
            json.dump({"sections": new_sections}, f, indent=2); f.flush(); os.fsync(f.fileno())
        os.rename(bin_tmp, bin_path); os.rename(meta_tmp, meta_path)

    def _load_program_section(self, name: str, profile: bool = False) -> dict:
        """DMA the named section's bytes to its baked DRAM base and advance the
        program cursor past it. Returns the section meta (with int dram_base).
        Raises if the section is absent."""
        meta, sect_bytes = self._get_program_section(name, profile)
        if meta is None:
            raise FileNotFoundError(f"program section {name!r} not found in combined programs bin")
        base = int(meta["dram_base"], 16)
        self._next_program_dram_addr = base
        written = self.dma_write(DMA_DEVICE_H2C, base, sect_bytes, len(sect_bytes))
        if written != len(sect_bytes):
            raise RuntimeError(f"section {name}: DMA wrote {written} of {len(sect_bytes)} bytes")
        self.allocate_program_dram(len(sect_bytes))
        return {**meta, "_dram_base_int": base}

    def compile_gemma4(self, layer_size: int | None = None, profile: bool = False) -> None:
        """Capture [prefill][decoder] into one combined image and write it to
        disk (gemma4_e2b_bin/programs.bin + programs.json). No DRAM is touched —
        run_gemma4() loads it.

        Both decoder and prefill are sequence-length agnostic. Prefill is
        captured once with runtime GPR dimensions. FLOP accounting uses the
        current prompt length; the sole legacy preparation matmul remains at
        the configured template maximum.

        set_prefill_seq() MUST have been called first (prefill needs the prompt).
        """
        layer_size = self.LAYER_SIZE if layer_size is None else int(layer_size)
        assert self.prefill_seq is not None, (
            "call set_prefill_seq() before compile_gemma4()")
        prefill_template_seq_len = int(self._cfg["model"].get(
            "prefill_max_seq_len", self.max_prefill_seq_len))
        # A prompt longer than max_prefill_seq_len is prefilled in chunks, each
        # its own compile (run_gemma4 sets _prefill_chunk per chunk); compiling
        # without one builds the first chunk.
        _chunk_pos, _chunk_len = (
            getattr(self, "_prefill_chunk", None)
            or self.prefill_chunks(len(self.prefill_seq) - 1)[0])
        # The position is a runtime register (compile_prefill), so the image
        # depends only on its row count: the chunk rounded up to a 64-row
        # bucket. One image then serves every chunk and conversation turn of
        # that size, and is kept in host memory once built.
        prefill_pos_offset = 0
        prefill_flops_seq_len = self.prefill_program_rows(_chunk_len, _chunk_pos)
        if self.multi_core > 1 and prefill_flops_seq_len < self.multi_core:
            raise ValueError(
                f"{self.multi_core}-engine fixed prefill requires at least "
                f"{self.multi_core} prefill rows")
        prefill_scheduler = self._ensure_prefill_scheduler()
        _mem_key = (prefill_flops_seq_len, self.prefill_kernel, self.decode_kernel,
                    self.multi_core, self.dram_layout)
        _mem = self.__dict__.setdefault("_lm_image_cache", {})
        if not profile and _mem_key in _mem:
            if prefill_scheduler is not None:
                self._stage_prefill_private_state(prefill_scheduler, layer_size)
            self._section_cache = {**(getattr(self, "_section_cache", None) or {}), **_mem[_mem_key]}
            print(f"[compile] reusing the {prefill_flops_seq_len}-row prefill image from host memory")
            self._lm_compile_reused = True
            return
        _lm_meta, _ = self._get_program_section("lm", profile)
        _prefill_worker_metas = [
            self._get_program_section(f"prefill_worker{i}", profile)[0]
            for i in range(1, self.multi_core)
        ]
        if (self.bin_reuse
                and _lm_meta is not None
                and _lm_meta.get("prefill_flops_seq_len") == prefill_flops_seq_len
                and _lm_meta.get("prefill_pos_offset", 0) == prefill_pos_offset
                and _lm_meta.get("prefill_pos_regs") is not None
                and _lm_meta.get("prefill_kernel") == self.prefill_kernel
                and _lm_meta.get("decode_kernel") == self.decode_kernel
                and _lm_meta.get("multi_core", 1) == self.multi_core
                and _lm_meta.get("dram_layout", "legacy") == self.dram_layout
                and bool(_lm_meta.get("strassen", False)) == self._st_on()
                and all(meta is not None
                        and meta.get("prefill_seq_len") == prefill_flops_seq_len
                        and meta.get("prefill_kernel") == self.prefill_kernel
                        for meta in _prefill_worker_metas)):
            bin_path, _ = self._program_image_paths(profile)
            # The image bakes the per-engine weight slices' and scratch
            # addresses; stage them exactly as a compile would.
            if prefill_scheduler is not None:
                self._stage_prefill_private_state(prefill_scheduler, layer_size)
            print(f"[compile] reusing existing instruction image at {bin_path}")
            print("  run without --run-from-bin / --bin-reuse to recompile.")
            self._lm_compile_reused = True
            if not profile:
                self._remember_lm_image(_mem_key)
            return
        if self.run_from_bin:
            raise SystemExit(f"ERROR: --run-from-bin: no cached LM section matching this run "
                             f"({prefill_flops_seq_len} prefill rows, kernels, engines, layout) in "
                             f"{self._program_image_paths(profile)[0]}; run without --run-from-bin to compile it.")
        self._lm_compile_reused = False
        # Every LM build starts at the same program cursors (the first build's):
        # the images are swapped in by DMA, never resident side by side.
        _cursor_engines = [self] + (list(prefill_scheduler.workers) if prefill_scheduler is not None else [])
        _bases = getattr(self, "_lm_cursor_bases", None)
        if _bases is None:
            self._lm_cursor_bases = [(e, int(e._next_program_dram_addr)) for e in _cursor_engines]
        else:
            for e, addr in _bases:
                e._next_program_dram_addr = addr

        print(f"[compile] building combined [prefill-template@{prefill_template_seq_len}, "
              f"kernel={self.prefill_kernel}][decoder, kernel={self.decode_kernel}] image...")
        self._set_silent(True)
        _orig_builtin_print = builtins.print
        builtins.print = lambda *a, **kw: None
        try:
            self.clear_inst_id()
            self.clear_capture_buffer()
            self.start_capture()
            # The shared absolute-jump emitter rounds a 32-byte-only target
            # forward by one instruction. Pad entries before recording them so
            # dispatch cannot silently skip the first DMA or register setup.
            self.generate_instruction_flag_clear()
            instruction_base_addr = self.get_program_dram_addr()
            self._align_dispatch_entry()

            prefill_count_at_start = self.capture_count
            if prefill_scheduler is not None:
                prefill_scheduler.begin_program()
                self._prefill_shard_m_regs = [self.alloc_isa_reg()]
                self._prefill_shard_m_regs.extend(
                    worker.alloc_isa_reg() for worker in prefill_scheduler.workers)
                # Runtime position (every engine) and live attention length (the
                # workers; engine 0 has gpr_aligned_seq_len), primed per run.
                self._prefill_pos_regs = [self.alloc_isa_reg()] + [
                    worker.alloc_isa_reg() for worker in prefill_scheduler.workers]
                self._prefill_aligned_regs = [None] + [
                    worker.alloc_isa_reg() for worker in prefill_scheduler.workers]
                self._active_prefill_scheduler = prefill_scheduler
            else:
                self._prefill_pos_regs = [self.alloc_isa_reg()]
                self._prefill_aligned_regs = None
            _, prefill_total_flops = self.compile_prefill(seq_len=prefill_flops_seq_len,
                                                          pos_offset=prefill_pos_offset,
                                                          layer_size=layer_size,
                                                          profile=profile)
            prefill_program_addr = instruction_base_addr + prefill_count_at_start * INSTRUCTION_SIZE_BYTES
            prefill_size_bytes = (self.capture_count - prefill_count_at_start) * INSTRUCTION_SIZE_BYTES
            prefill_worker_addrs = (prefill_scheduler.finalize()
                                    if prefill_scheduler is not None else [])
            # SNAPSHOT NOW, not at store time. The same worker engines are
            # re-captured for decode below, and begin_program() clears their
            # capture buffers -- reading worker.capture_buffer after that point
            # would store the DECODE image under the prefill section's name.
            self._prefill_worker_images = [
                b"".join(inst.get_bytes() for inst in w.capture_buffer)
                for w in prefill_scheduler.workers] if prefill_scheduler is not None else []
            self._active_prefill_scheduler = None
            _prefill_pos_regs = list(self._prefill_pos_regs)
            _prefill_aligned_regs = (list(self._prefill_aligned_regs)
                                     if self._prefill_aligned_regs is not None else None)
            self._prefill_pos_regs = self._prefill_aligned_regs = None
            if prefill_scheduler is not None:
                for worker in reversed(prefill_scheduler.workers):
                    worker.release_isa_reg()     # aligned
                    worker.release_isa_reg()     # position
                    worker.release_isa_reg()     # rows
                self.release_isa_reg()           # position
                self.release_isa_reg()           # rows
                self._prefill_shard_m_regs = None
            else:
                self.release_isa_reg()           # position

            self._align_dispatch_entry()
            decoder_count_at_start = self.capture_count
            decoder_accounting_seq_len = (
                (len(self.prefill_seq) + 63) // 64) * 64
            # Decode reuses the SAME scheduler as prefill (see
            # _ensure_lm_scheduler); reopening the capture appends decode's worker
            # programs after prefill's, so both stay resident.
            if prefill_scheduler is not None:
                prefill_scheduler.begin_program()
                self._active_decode_scheduler = prefill_scheduler
            _, decoder_program_sizes, decoder_total_flops = self.compile_decoder(
                layer_size=layer_size, profile=profile,
                accounting_seq_len=decoder_accounting_seq_len)
            decoder_worker_addrs = (prefill_scheduler.finalize()
                                    if prefill_scheduler is not None else [])
            self._decode_worker_images = [
                b"".join(inst.get_bytes() for inst in w.capture_buffer)
                for w in prefill_scheduler.workers] if prefill_scheduler is not None else []
            self._active_decode_scheduler = None
            decoder_program_addr = instruction_base_addr + decoder_count_at_start * INSTRUCTION_SIZE_BYTES
            decoder_size_bytes = decoder_program_sizes[0]

            self.stop_capture()
            image_bytes = bytearray()
            for inst in self.capture_buffer:
                image_bytes.extend(inst.get_bytes())
            self.clear_capture_buffer()
        finally:
            self._set_silent(False)
            builtins.print = _orig_builtin_print
            # Capture must leave the program cursor untouched at the base so a
            # subsequent load lands the image where its jumps were baked.
            self._next_program_dram_addr = instruction_base_addr

        lm_meta = {
            "instruction_base_addr": f"0x{instruction_base_addr:X}",
            "prefill_template_seq_len": prefill_template_seq_len,
            "prefill_flops_seq_len": prefill_flops_seq_len,
            "prefill_pos_offset": prefill_pos_offset,
            # Registers the run primes with the first row's position (per engine)
            # and the live attention length (per worker): the position is runtime.
            "prefill_pos_regs": _prefill_pos_regs,
            "prefill_aligned_regs": _prefill_aligned_regs,
            "prefill_program_start_addr": f"0x{prefill_program_addr:X}",
            "prefill_program_size": prefill_size_bytes,
            "prefill_total_flops": prefill_total_flops,
            "decoder_program_start_addr": f"0x{decoder_program_addr:X}",
            "decoder_program_size": decoder_size_bytes,
            "decoder_total_flops": decoder_total_flops[0],
            "decoder_non_attention_flops": self._decoder_non_attention_flops,
            "decoder_accounting_seq_len": decoder_accounting_seq_len,
            "layer_size": layer_size,
            "prefill_kernel": self.prefill_kernel,
            "multi_core": self.multi_core,
            "dram_layout": self.dram_layout,
            "decode_kernel": self.decode_kernel,
            # Strassen lanes change the weight layout (slabs) the image reads.
            "strassen": self._st_on(),
            # Register indices the M-sharded V^T workers read their per-token slice from.
            # Allocated during compile; a run that only LOADS the image would otherwise
            # have no idea which registers its preamble must prime.
            "decoder_attn_worker_regs": getattr(
                self, "_decode_attn_worker_regs", []),
        }
        if profile:
            lm_meta["prefill_profile_checkpoints"] = self._prefill_checkpoints
            lm_meta["decoder_profile_checkpoints"] = self._decoder_checkpoints
        # Merge the LM section into the combined programs bin (vision stays intact).
        # The LM ISA slice runs to the top of the model map, which on the 12-core
        # layout is also the top of the 8 GB device: overrunning it would not
        # fault, so it is checked where the image is written.
        # Under the model map the LM ISA runs to the top of the device, so
        # DRAM_END is the only bound there is. Under the tiled map it is a slice
        # inside window 0 and DRAM_END is 8 GiB away -- overrunning the slice
        # would quietly scribble over that window's scratch and then its
        # neighbour, so the bound is the slice, not the device.
        _lm_isa_limit = (self.MASTER_ISA_LIMIT if self._tiled_map else self.DRAM_END)
        if instruction_base_addr + len(image_bytes) > _lm_isa_limit:
            raise MemoryError(
                f"Gemma4 LM program ends at "
                f"0x{instruction_base_addr + len(image_bytes):X}, beyond its ISA "
                f"limit 0x{_lm_isa_limit:X}")
        self._store_program_section("lm", instruction_base_addr, image_bytes, lm_meta, profile=profile)
        if prefill_scheduler is not None:
            for engine_idx, worker_addr in enumerate(prefill_worker_addrs, start=1):
                worker_bytes = self._prefill_worker_images[engine_idx - 1]
                # The arena owns the bound: this engine's ISA slice, whose
                # neighbour above is its own tensor scratch and then the next
                # engine's window. An overrun would not fault, so it is checked
                # where the image is written.
                self.mc_arena.check_isa_fits(engine_idx, worker_addr, len(worker_bytes))
                self._store_program_section(
                    f"prefill_worker{engine_idx}", worker_addr, worker_bytes,
                    {"parent": "lm", "engine_idx": engine_idx,
                     "multi_core": self.multi_core,
                     "dram_layout": self.dram_layout,
                     "prefill_seq_len": prefill_flops_seq_len,
                     "prefill_kernel": self.prefill_kernel}, profile=profile)
            # Decode workers: their own image per engine, at addresses following
            # the prefill ones in the same ISA slice.
            for engine_idx, worker_addr in enumerate(decoder_worker_addrs, start=1):
                worker_bytes = self._decode_worker_images[engine_idx - 1]
                self.mc_arena.check_isa_fits(engine_idx, worker_addr, len(worker_bytes))
                self._store_program_section(
                    f"decode_worker{engine_idx}", worker_addr, worker_bytes,
                    {"parent": "lm", "engine_idx": engine_idx,
                     "multi_core": self.multi_core,
                     "dram_layout": self.dram_layout,
                     "decode_kernel": self.decode_kernel}, profile=profile)

        print(f"[compile] stored LM section ({len(image_bytes)/1024:.1f} KB @ 0x{instruction_base_addr:X}); "
              f"prefill @ 0x{prefill_program_addr:X} ({prefill_size_bytes/1024:.1f} KB), "
              f"decoder @ 0x{decoder_program_addr:X} ({decoder_size_bytes/1024:.1f} KB)")
        if not profile:
            self._remember_lm_image(_mem_key)

    def _lm_section_names(self) -> list[str]:
        """The sections one LM compile produces (the decoder travels with the prefill)."""
        return (["lm"] + [f"prefill_worker{i}" for i in range(1, self.multi_core)]
                + [f"decode_worker{i}" for i in range(1, self.multi_core)])

    def _remember_lm_image(self, key) -> None:
        """Keep the LM sections just built (or found on disk) in host memory under ``key``."""
        saved, self._section_cache = getattr(self, "_section_cache", None), None
        try:
            snap = {n: self._get_program_section(n) for n in self._lm_section_names()}
        finally:
            self._section_cache = saved
        if all(meta is not None for meta, _ in snap.values()):
            sections = {n: (meta, bytes(data)) for n, (meta, data) in snap.items()}
            self.__dict__.setdefault("_lm_image_cache", {})[key] = sections
            if self._section_cache is not None:
                self._section_cache.update(sections)

    def prefill_program_rows(self, chunk_len: int, pos_offset: int = 0) -> int:
        """Rows the prefill image for a ``chunk_len``-row chunk runs: rounded up to
        16 rows up to 128 (a chat turn is short and prefill time grows with the
        rows) and to 32 above, at least one row per engine, at most
        max_prefill_seq_len -- so a handful of images cover every length. Never
        past the context."""
        rows = max(int(chunk_len), int(self.multi_core))
        step = 16 if rows <= 128 else 32
        rows = min(-(-rows // step) * step, int(self.max_prefill_seq_len))
        rows = min(rows, int(self.MAX_CONTEXT_SIZE) - int(pos_offset))
        return max(rows, int(chunk_len))

    def _snapshot_program_sections(self) -> dict:
        """{name: (meta, bytes)} of every valid section in programs.bin, read once."""
        sections, _ = self._read_program_sections()
        snap = {}
        for name in sections:
            meta, data = self._get_program_section(name)
            if meta is not None:
                snap[name] = (meta, bytes(data))
        return snap

    def prepare_prefill_chunks(self) -> None:
        """Get every prefill chunk's program image ready (built once per row count).

        Call after compile_gemma4(). The position is a runtime register, so a
        chunk's image depends only on its row count (prefill_program_rows); the
        images are kept in host memory (_lm_image_cache) and run_gemma4 DMAs each
        chunk's in before running it -- no compile and no disk read in the run.
        """
        self._section_cache = None
        chunks = self.prefill_chunks(len(self.prefill_seq) - 1)
        # Only the LM sections are needed from here on (vision / audio already
        # ran); anything else still reads programs.bin on demand. Snapshotting
        # the whole file cost ~0.65 s per message.
        base = {}
        self._chunk_sections = []
        for pos_offset, chunk_len in chunks:
            self._prefill_chunk = (pos_offset, chunk_len)
            self._section_cache = dict(base)
            self.compile_gemma4()                       # memory hit, or build + remember
            rows = self.prefill_program_rows(chunk_len, pos_offset)
            key = (rows, self.prefill_kernel, self.decode_kernel, self.multi_core, self.dram_layout)
            self._chunk_sections.append(self._lm_image_cache[key])
        self._prefill_chunk = None
        self._section_cache = {**base, **self._chunk_sections[0]}
        if len(chunks) > 1:
            print(f"[compile] {len(chunks)} prefill chunks ready; images held in host memory")

    def prefill_chunks(self, prompt_len: int) -> list[tuple[int, int]]:
        """Split a prompt into (pos_offset, length) prefill chunks.

        One chunk when it fits max_prefill_seq_len. Otherwise the fewest chunks
        that do, of near-equal length -- so the last one is never a sliver
        (multi-core prefill needs at least one row per engine).
        """
        prompt_len = int(prompt_len)
        if prompt_len > self.MAX_CONTEXT_SIZE - 1:
            raise ValueError(
                f"prompt of {prompt_len + 1} tokens leaves no room to decode in a "
                f"{self.MAX_CONTEXT_SIZE}-token context")
        # A continued conversation (_prefill_start = P) prefills only positions
        # [P, prompt_len): the K/V cache already holds the earlier turns.
        start = int(getattr(self, "_prefill_start", 0) or 0)
        if not 0 <= start < prompt_len:
            raise ValueError(f"prefill start {start} is outside the {prompt_len}-row prompt")
        cap = max(int(self.max_prefill_seq_len), 1)
        n = max(1, -(-(prompt_len - start) // cap))
        base, rem = divmod(prompt_len - start, n)
        chunks, off = [], start
        for i in range(n):
            length = base + (1 if i < rem else 0)
            chunks.append((off, length))
            off += length
        return chunks

    def run_gemma4(self) -> tuple[int, float, float, float, float, float]:
        """Load the combined image from disk into program DRAM, then run one
        prefill pass and decode to the stop token / context limit — the gemma4
        analogue of run_gemma3() (load .bin, preamble-dispatch prefill + decode).
        Requires a prior compile_gemma4().

        Returns (token_cnt_decoded, latency_hw_prefill, latency_hw_decoder,
        flop_rate_hw_decoder, wallclock_prefill_s, wallclock_decoder_s).
        """
        # Load the LM section ([prefill][decoder]) from the combined programs bin
        # into program DRAM at its baked base (PBI jump targets resolve against
        # it), then park the single dispatch preamble just past it.
        meta = self._load_program_section("lm")
        base_addr = meta["_dram_base_int"]
        prefill_program_addr = int(meta["prefill_program_start_addr"], 16)
        decoder_program_addr = int(meta["decoder_program_start_addr"], 16)
        if "decoder_non_attention_flops" in meta:
            self._decoder_non_attention_flops = int(
                meta["decoder_non_attention_flops"])
        self._decode_attn_worker_regs = [
            {k: int(vv) for k, vv in r.items()}
            for r in meta.get("decoder_attn_worker_regs", [])]
        self._preamble_addr = self.get_program_dram_addr()
        print(f"[run] loaded LM section at 0x{base_addr:X} ({meta['prefill_program_size']/1024:.1f} + "
              f"{meta['decoder_program_size']/1024:.1f} KB); dispatch preamble @ 0x{self._preamble_addr:X}")

        print("\n--- Starting prefill ---")
        print(f"--- Prompt begin ({len(self.prefill_seq)} tokens) ---")
        print(f"  [{', '.join(str(t) for t in self.prefill_seq)}]")
        try:
            _prompt_text = self.tokenizer.decode(list(self.prefill_seq), skip_special_tokens=False)
            print(f"  text: {_prompt_text!r}")
        except Exception as _e:
            print(f"  text: (decode failed: {_e})")
        print("--- Prompt end ---")

        timer = time.perf_counter()
        chunks = self.prefill_chunks(len(self.prefill_seq) - 1)
        latency_hw_prefill, prefill_total_flops, program_dma_s = 0.0, 0, 0.0
        if len(chunks) > 1 and len(getattr(self, "_chunk_sections", [])) != len(chunks):
            raise RuntimeError("chunked prefill: call prepare_prefill_chunks() after compile_gemma4()")
        for i, (pos_offset, chunk_len) in enumerate(chunks):
            if i > 0:
                # Chunks past the first run their own image (the offset is baked
                # in), compiled up front by prepare_prefill_chunks: swap its
                # sections in and DMA the LM image to the same base. The worker
                # images are DMA'd by run_prefill, as for the first chunk.
                _c0 = time.perf_counter()
                self._section_cache.update(self._chunk_sections[i])
                meta = self._load_program_section("lm")
                prefill_program_addr = int(meta["prefill_program_start_addr"], 16)
                decoder_program_addr = int(meta["decoder_program_start_addr"], 16)
                self._decode_attn_worker_regs = [
                    {k: int(vv) for k, vv in r.items()}
                    for r in meta.get("decoder_attn_worker_regs", [])]
                self._preamble_addr = self.get_program_dram_addr()
                program_dma_s += time.perf_counter() - _c0
            if len(chunks) > 1:
                print(f"[Prefill] chunk {i + 1}/{len(chunks)}: positions "
                      f"[{pos_offset}, {pos_offset + chunk_len})", flush=True)
            _lat, _rate = self.run_prefill(
                prefill_program_addr, flops=meta["prefill_total_flops"],
                pos_offset=pos_offset, chunk_len=chunk_len)
            latency_hw_prefill += _lat
            prefill_total_flops += meta["prefill_total_flops"]
        self._prefill_chunk = None
        latency_prefill = time.perf_counter() - timer
        _flop_rate_hw_prefill = (prefill_total_flops / (latency_hw_prefill * 1e3)
                                 if latency_hw_prefill else 0.0)
        # Stash prefill metrics for the run-summary writer (write_run_summary).
        self._prefill_seq_len = self.seq_len
        self._prefill_latency_hw_us = latency_hw_prefill
        self._prefill_flop_rate_gflops = _flop_rate_hw_prefill
        self._prefill_total_flops = prefill_total_flops
        self._prefill_e2e_s = latency_prefill
        self._prefill_chunk_count = len(chunks)
        self._prefill_program_dma_s = program_dma_s
        if len(chunks) > 1:
            print(f"[Prefill] {len(chunks)} chunks: HW {latency_hw_prefill / 1e6:.2f} s, "
                  f"wall {latency_prefill:.2f} s (of which {program_dma_s:.2f} s DMA-ing "
                  f"the later chunks' LM images)", flush=True)
        print(f"Prefill execute done in {latency_prefill:.2f} seconds, start decoding...\n", flush=True)

        timer = time.perf_counter()
        token_cnt_decoded, latency_hw_decoder, flop_rate_hw_decoder = self.run_decoder(
            [meta["decoder_program_size"]], decoder_program_addr,
            token_id=self.prefill_seq[-1], flops_per_token=[meta["decoder_total_flops"]])
        latency_decoder = time.perf_counter() - timer
        return (token_cnt_decoded, latency_hw_prefill, latency_hw_decoder,
                flop_rate_hw_decoder, latency_prefill, latency_decoder)

    # Model-FLOP counters. Each converts what a stage actually ran into the
    # logical shape gemma4_e2b_model_flops prices, and returns None rather
    # than raising if a stage did not record what it needs -- a summary must
    # never be the reason a completed run fails to write.

    def _model_flops_vision(self) -> float | None:
        try:
            return float(_model_flops.vision_flops(
                num_patches=int(self._vis_num_patches),
                soft_tokens=int(self._vis_num_soft_tokens),
            ))
        except Exception:
            return None

    def _model_flops_audio(self) -> float | None:
        try:
            return float(_model_flops.audio_flops(
                self._audio_cfg, int(self._aud_mel_frames), int(self.AUD_OUT_DIM)))
        except Exception:
            return None

    def _model_flops_prefill(self) -> float | None:
        # self.seq_len is NOT a safe fallback here: it is live, mutable state
        # that run_gemma4_profile's decode-position probing (_prepare_decode_
        # position) overwrites to test positions like 1023 -- so if this ran
        # after decode profiling, self.seq_len would be the LAST DECODE
        # PROBE's position, not the real prefill length, and would silently
        # price a 1023-token prefill instead of a 272-token one (an earlier
        # version of this fallback did exactly that: 271.7% of peak, an
        # impossible number that was the only reason it got caught). Require
        # the dedicated attribute, which both run_gemma4 (after a straight
        # run) and run_gemma4_profile (right after run_prefill, before any
        # decode probing) set explicitly and stably.
        seq_len = getattr(self, "_prefill_seq_len", None)
        if seq_len is None:
            return None
        try:
            return float(_model_flops.prefill_flops(
                self._cfg, int(seq_len), self._kv_shared_map))
        except Exception:
            return None

    def _model_flops_decode(self, generated: int, final_seq_len: int) -> float | None:
        # Step i attended the KV history it actually had: the run ends at
        # final_seq_len and every step advanced it by one.
        try:
            end = int(final_seq_len)
            n = int(generated)
            contexts = range(end - n, end)
            return float(_model_flops.decode_flops(
                self._cfg, contexts, self._kv_shared_map))
        except Exception:
            return None

    def _model_flops_vision_by_phase(self) -> dict[str, int] | None:
        try:
            return _model_flops.vision_flops_by_phase(
                num_patches=int(self._vis_num_patches),
                soft_tokens=int(self._vis_num_soft_tokens),
            )
        except Exception:
            return None

    def _model_flops_prefill_by_phase(self) -> dict[str, int] | None:
        # See _model_flops_prefill's comment: self.seq_len is not a safe
        # fallback for the same reason it is not one there.
        seq_len = getattr(self, "_prefill_seq_len", None)
        if seq_len is None:
            return None
        try:
            return _model_flops.prefill_flops_by_phase(
                self._cfg, int(seq_len), self._kv_shared_map)
        except Exception:
            return None

    def _weight_dram_regions(self):
        """DRAM ranges [base, end) holding weights in this run (TEST_RESULT "dram_weight_regions").

        The LM weights the params allocator placed (up to the _lm_weight_dram_bytes
        snapshot, without the vision identity allocated last), every engine's private
        projection shards, and the vision weights when the encoder loaded them. Audio
        weights are not counted: their end address is not recorded. None on any error."""
        try:
            regions = []
            arena = getattr(self, "mc_arena", None)
            identity = getattr(self, "_vis_identity_dram", None)
            if self._tiled_map:
                # No params window: allocate_params_dram carved each section from the
                # shared pool, in order, until the snapshot was taken.
                staged = 0
                for item in arena.shared_allocations():
                    if staged >= self._lm_weight_dram_bytes:
                        break
                    if not (item["what"] == "params"
                            or self._dram_addresses.get(item["what"]) == item["base"]):
                        continue
                    staged += item["size"]
                    if item["base"] != identity:
                        regions.append((item["base"], item["base"] + item["size"]))
            else:
                regions.append((self._params_dram_base,
                                identity if identity is not None
                                else self._params_dram_base + self._lm_weight_dram_bytes))
            if arena is not None:
                regions += [(item["base"], item["base"] + item["size"])
                            for item in arena.weight_allocations()]
            if getattr(self, "_vis_weight_end", None) is not None:
                regions.append((self._vis_weight_start, self._vis_weight_end))
            return [[int(_a), int(_b)] for _a, _b in (regions)]
        except Exception:
            return None

    def run_result(self) -> dict:
        """The run's headline numbers as one flat dict (the TEST_RESULT line).

        Every value comes from metrics already stashed by the encoders,
        run_gemma4 and run_decoder; missing ones are None. TTFT (HW) is the
        encoders' HW counters plus prefill's; TTFT (wall) is their run times
        plus prefill's wall time (which includes DMA-ing the later prefill
        chunks' LM images, reported separately as prefill_program_dma_s).
        Compiles are one-time setup and are in neither."""
        def _g(name):
            return getattr(self, name, None)
        clock_ns = self._clock_period_ns
        freq_mhz = 1000.0 / clock_ns if clock_ns else 0.0
        peak = freq_mhz * 0.128 * self.multi_core
        media = _g("_media_counts") or {}
        n_img = media.get("image_tokens")
        if n_img is None and _g("_vis_num_soft_tokens") is not None and _g("_vis_last_latency_us"):
            n_img = int(self._vis_num_soft_tokens)
        vis_us = _g("_vis_last_latency_us")
        aud_us = _g("_audio_hw_latency_us")
        pf_us = _g("_prefill_latency_hw_us")
        pf_seq = _g("_prefill_seq_len")
        pf_model = self._model_flops_prefill()
        gen_n = _g("_decode_generated_n")
        dec_us = _g("_decode_hw_latency_us")
        dec_model = (self._model_flops_decode(gen_n, self.seq_len) if gen_n else None)
        enc_hw_s = sum(v for v in (vis_us, aud_us) if v) / 1e6
        enc_wall_s = sum(v for v in (_g("_vis_e2e_s"), _g("_audio_e2e_s")) if v)
        # ---- shared report keys (model_auto_test.py) --------------------------------
        # One row per stage that ran on the FPGA: the HW latency counter and the FLOPs the
        # programs issued (vision: the encoder section's total_flops x frames; prefill /
        # decode: the counts handed to program_execute). The audio program records no issued
        # count, so its row uses the model-dimension count behind audio_gflops_model and is
        # marked "flops_basis": "model".
        vis_flops = _g("_vis_last_total_flops")
        aud_model = self._model_flops_audio() if aud_us else None
        pf_flops = _g("_prefill_total_flops")
        dec_flops = _g("_decode_total_flops")
        stage_rows = []
        if vis_us:
            stage_rows.append(("vision", vis_us / 1e6,
                               vis_flops * (_g("_vis_frames") or 1) / 1e9 if vis_flops else None,
                               "issued"))
        if aud_us:
            stage_rows.append(("audio", aud_us / 1e6,
                               aud_model / 1e9 if aud_model else None, "model"))
        if pf_us:
            stage_rows.append(("prefill", pf_us / 1e6,
                               pf_flops / 1e9 if pf_flops else None, "issued"))
        if dec_us:
            stage_rows.append(("decode", dec_us / 1e6,
                               dec_flops / 1e9 if dec_flops else None, "issued"))
        prompt_text = _g("_fitted_prompt") or _g("_report_prompt")
        if prompt_text is None:
            try:    # LM default: the config's token ids, shown as the text they encode
                prompt_text = self.tokenizer.decode(list(self.prefill_seq), skip_special_tokens=True)
            except Exception:
                prompt_text = None
        report_input = {"prompt": prompt_text}
        if _g("_report_image") and (vis_us or _g("_vis_device") == "host"):
            report_input["image"] = _g("_report_image")
        if _g("_report_audio") and aud_us:
            report_input["audio"] = _g("_report_audio")
        shared = _shared_report(
            report_input if len(report_input) > 1 else prompt_text,
            self.multi_core, [row[:3] for row in stage_rows],
            prefill_tokens=pf_seq, decoded_tokens=gen_n,
            # HW rate of the first decode step / wall-clock average over the loop
            # (same values as decode_first_token_tok_s / decode_avg_tok_s below).
            decode_first_tok_s=_g("_decode_peak_toks") or None,
            decode_avg_tok_s=_g("_decode_avg_toks") or None,
            peak_gflops=peak or None)
        for stage_row, row in zip(shared["stages"], stage_rows):
            stage_row["flops_basis"] = row[3]
        # Keys this dict already carried keep their exact values (the dict below wins).
        return {
            **shared,
            "model": MODEL_NAME,
            "multi_core": self.multi_core,
            "clock_mhz": round(freq_mhz, 3),
            "peak_gflops": round(peak, 1),
            "max_context_size": self.MAX_CONTEXT_SIZE,
            "prompt_tokens": len(self.prefill_seq),
            "image_frames": media.get("image_frames", 1 if vis_us else 0),
            "image_tokens": n_img or 0,
            "audio_tokens": media.get("audio_tokens"),
            "audio_seconds": media.get("audio_seconds", _g("_audio_seconds")),
            "vision_hw_s": vis_us / 1e6 if vis_us else None,
            "vision_wall_s": _g("_vis_e2e_s"),
            "audio_hw_s": aud_us / 1e6 if aud_us else None,
            "audio_wall_s": _g("_audio_e2e_s"),
            "audio_gflops_model": (self._model_flops_audio() / (aud_us * 1e3)
                                   if aud_us and self._model_flops_audio() else None),
            "prefill_tokens": pf_seq,
            "prefill_chunks": _g("_prefill_chunk_count"),
            "prefill_hw_s": pf_us / 1e6 if pf_us else None,
            "prefill_wall_s": _g("_prefill_e2e_s"),
            "prefill_program_dma_s": _g("_prefill_program_dma_s"),
            "prefill_hw_tok_s": pf_seq / (pf_us * 1e-6) if pf_us and pf_seq else None,
            "prefill_gflops_issued": _g("_prefill_flop_rate_gflops"),
            "prefill_gflops_model": pf_model / (pf_us * 1e3) if pf_model and pf_us else None,
            "ttft_hw_s": enc_hw_s + pf_us / 1e6 if pf_us else None,
            "ttft_wall_s": (enc_wall_s + _g("_prefill_e2e_s")
                            if _g("_prefill_e2e_s") is not None else None),
            "decode_tokens": gen_n,
            "decode_first_token_tok_s": _g("_decode_peak_toks"),
            "decode_avg_tok_s": _g("_decode_avg_toks"),
            "decode_hw_tok_s": gen_n / (dec_us * 1e-6) if gen_n and dec_us else None,
            "decode_gflops_model": dec_model / (dec_us * 1e3) if dec_model and dec_us else None,
            "final_seq_len": self.seq_len,
            "decoded_text": _g("_decoded_text"),
            "dram_weight_regions": self._weight_dram_regions(),
        }

    def write_run_summary(self, out_path: str, args) -> str:
        """Write a per-run Markdown summary (weights/program sizes, per-stage HW
        latency + FLOPS, decode throughput, and the prompt/decoded text) built
        from the metrics stashed on ``self`` during compile_gemma4 / run_gemma4
        (and the vision encoder in --image mode). ``args`` is the parsed CLI
        namespace. Returns the written path.

        Everything read here is either an already-computed attribute or cheap
        host-side bookkeeping (file sizes, program-section metadata, a register
        read) — no FPGA program is launched, so calling this after a run is free.
        """
        clock_ns = self._clock_period_ns
        freq_mhz = 1000.0 / clock_ns if clock_ns else 0.0
        cores = self.multi_core
        peak_gflops = freq_mhz * 0.128 * cores   # freq(MHz) * 128 MAC/cyc/1000 * cores
        try:
            hw_version = self.user_read_reg32(user_dma_core.UE_FPGA_VERSION_ADDR) & 0xFFFFFFFF
            hw_version_str = f"0x{hw_version:08x}"
        except Exception as e:
            hw_version_str = f"(read failed: {e})"

        # Weights.
        weight_bin_path = os.path.join(self.script_dir, self._weights_bin_rel)
        weight_bin_size = os.path.getsize(weight_bin_path) if os.path.exists(weight_bin_path) else 0
        total_weight_dram_mb = getattr(
            self, "_lm_weight_dram_bytes", self.get_params_dram_usage()) / (1024 * 1024)

        # Program image + per-section sizes.
        sections, prog_data = self._read_program_sections()
        prog_bin_path, _ = self._program_image_paths()
        prog_bin_size = os.path.getsize(prog_bin_path) if os.path.exists(prog_bin_path) else 0
        vision_sect = sections.get("vision")
        lm_sect = sections.get("lm")
        vision_prog_size = vision_sect["size"] if vision_sect else None
        prefill_prog_size = lm_sect.get("prefill_program_size") if lm_sect else None
        decoder_prog_size = lm_sect.get("decoder_program_size") if lm_sect else None

        def _mb(n):
            return f"{n / (1024 * 1024):.1f} MB" if n is not None else "n/a"
        def _kb(n):
            return f"{n / 1024:.1f} KB" if n is not None else "n/a"
        def _util(gflops):
            """Reported throughput as a percent of this run's peak GFLOPS."""
            return f"{100.0 * gflops / peak_gflops:.1f}%" if peak_gflops else "n/a"

        is_image = bool(getattr(args, "image", None))
        is_audio = bool(getattr(args, "audio", None))

        lines = []
        lines.append(f"# {MODEL_NAME}_test run summary")
        lines.append("")
        lines.append(f"- **HW version:** {hw_version_str}")
        lines.append(f"- **--dev:** {args.dev}")
        lines.append(f"- **Clock / frequency:** {clock_ns:.1f} ns ({freq_mhz:.1f} MHz)")
        lines.append(f"- **Cores (--multi-core):** {cores}")
        if self._shared_region is not None:
            s_base, s_bytes = self._shared_region
            lines.append(
                f"- **DRAM layout:** {self.dram_layout} ({cores} x "
                f"{self._tile_window_bytes // 2**20} MB private windows at "
                f"[0x0, 0x{s_base:X}), then one shared region "
                f"[0x{s_base:X}, 0x{s_base + s_bytes:X}) of {s_bytes // 2**20} MB for the "
                f"shared weights, the {TILED_TENSOR_EXTENT_BYTES // 2**20} MB tensor "
                f"arena and the KV cache)")
        elif self._tiled_map:
            # No model map to report: the windows cover the device and the
            # shared weights live in their tails.
            lines.append(
                f"- **DRAM layout:** {self.dram_layout} ({cores} x "
                f"{self._tile_window_bytes // 2**20} MB private windows tiling "
                f"[0x0, 0x{self.DRAM_END:X}); shared weights and the "
                f"{TILED_TENSOR_EXTENT_BYTES // 2**20} MB tensor arena carved "
                f"from their tails)")
        else:
            lines.append(f"- **DRAM layout:** {self.dram_layout} "
                         f"(model map 0x{self._params_dram_base:X}..0x{self.DRAM_END:X}"
                         + (f", {cores} x "
                            f"{self.mc_arena.stride // 2**20} MB private "
                            f"windows at " + ", ".join(f"0x{r.base:X}" for r in self.mc_arena.regions)
                            if self._use_multicore_dram_layout else "") + ")")
        lines.append(f"- **Peak throughput:** {peak_gflops:.1f} GFLOPS "
                     f"({freq_mhz:.1f} MHz × 128 × {cores} core(s))")
        dram_read_speed = getattr(self, "_dram_read_speed_mbps", None)
        if dram_read_speed is not None:
            lines.append(f"- **DRAM read speed:** {dram_read_speed:.1f} MB/s "
                         f"({cores}-core aggregate, private regions)")
        lines.append("")

        # --- Weights ---------------------------------------------------------
        lines.append("## Weights")
        lines.append("")
        lines.append(f"- **Weight bin:** `{os.path.basename(weight_bin_path)}` — {_mb(weight_bin_size)}")
        lines.append(f"- **Total weight DRAM (quantized, on FPGA):** {total_weight_dram_mb:.1f} MB")
        if getattr(self, "mc_arena", None) is not None:
            # Per-engine private shards (decode and prefill layouts) live in the
            # engine windows, outside the shared params figure above.
            _priv = self.mc_arena.usage()
            lines.append(f"- **Private weight DRAM (per-engine shards):** "
                         f"{sum(_priv) / 2**20:.1f} MB ({max(_priv) / 2**20:.1f} MB "
                         f"on the fullest engine)")
            lines.append(f"- **All weight DRAM (shared + private):** "
                         f"{total_weight_dram_mb + sum(_priv) / 2**20:.1f} MB")
        lines.append("")

        # --- Program image ---------------------------------------------------
        lines.append(f"## Program image (`{os.path.basename(prog_bin_path)}`)")
        lines.append("")
        lines.append(f"- **Total programs.bin size:** {_mb(prog_bin_size)}")
        if is_image:
            lines.append(f"- **Vision section:** {_mb(vision_prog_size)}")
        lines.append(f"- **Prefill program:** {_kb(prefill_prog_size)}")
        lines.append(f"- **Decoder program:** {_kb(decoder_prog_size)}")
        reuse_bits = []
        if is_image and getattr(self, "_vision_compile_reused", None) is not None:
            reuse_bits.append(f"vision {'reused' if self._vision_compile_reused else 'fresh'}")
        if getattr(self, "_lm_compile_reused", None) is not None:
            reuse_bits.append(f"prefill/decode {'reused' if self._lm_compile_reused else 'fresh'}")
        lines.append(f"- **Program image:** {', '.join(reuse_bits) if reuse_bits else 'n/a'}")
        lines.append("")

        # --- Vision ----------------------------------------------------------
        if is_image:
            vis_kernel = "host" if getattr(args, "vision_host", False) else self.vision_kernel
            vis_lat_us = getattr(self, "_vis_last_latency_us", None)
            vis_gflops = getattr(self, "_vis_last_gflops", None)
            lines.append("## Vision")
            lines.append("")
            lines.append(f"- **Vision kernel:** {vis_kernel}")
            lines.append(f"- **Vision tokens (soft tokens):** {getattr(self, '_vis_num_soft_tokens', 'n/a')}")
            if vis_lat_us is not None:
                lines.append(f"- **Vision FPGA run time (HW latency):** {vis_lat_us / 1e3:.1f} ms "
                             f"({vis_lat_us:.1f} us)")
            else:
                lines.append("- **Vision FPGA run time (HW latency):** n/a (host vision)")
            if vis_gflops is not None:
                lines.append(f"- **Vision reported FLOPS (issued):** {vis_gflops:.1f} GFLOPS")
                lines.append(f"- **Vision utilization (% peak, issued):** {_util(vis_gflops)}")
            else:
                lines.append("- **Vision reported FLOPS:** n/a (host vision)")
            vis_model = self._model_flops_vision() if is_image else None
            if vis_model is not None and vis_lat_us:
                vis_model_gflops = vis_model / (vis_lat_us * 1e3)
                lines.append(f"- **Vision model FLOPS (effective):** {vis_model_gflops:.1f} GFLOPS")
                lines.append(f"- **Vision utilization (% peak, effective):** {_util(vis_model_gflops)}")
                if vis_gflops:
                    lines.append(f"- **Vision useful (model/issued):** "
                                 f"{100.0 * vis_model_gflops / vis_gflops:.1f}%")
            _vis_e2e = getattr(self, "_vis_e2e_s", None)
            lines.append(f"- **Vision end-to-end (CPU timer):** "
                         f"{_vis_e2e:.1f} s" if _vis_e2e is not None else
                         "- **Vision end-to-end (CPU timer):** n/a")
            lines.append("")

        # --- Prefill ---------------------------------------------------------
        pf_seq = getattr(self, "_prefill_seq_len", None)
        pf_lat_us = getattr(self, "_prefill_latency_hw_us", None)
        pf_gflops = getattr(self, "_prefill_flop_rate_gflops", None)
        pf_e2e = getattr(self, "_prefill_e2e_s", None)
        lines.append("## Prefill")
        lines.append("")
        lines.append(f"- **Prefill seq_len:** {pf_seq if pf_seq is not None else 'n/a'}")
        if pf_lat_us is not None:
            lines.append(f"- **Prefill FPGA run time (HW latency):** {pf_lat_us / 1e3:.1f} ms "
                         f"({pf_lat_us:.1f} us)")
        if pf_gflops is not None:
            lines.append(f"- **Prefill reported FLOPS (issued):** {pf_gflops:.1f} GFLOPS")
            lines.append(f"- **Prefill utilization (% peak, issued):** {_util(pf_gflops)}")
        pf_model = self._model_flops_prefill() if pf_seq is not None else None
        if pf_model is not None and pf_lat_us:
            pf_model_gflops = pf_model / (pf_lat_us * 1e3)
            lines.append(f"- **Prefill model FLOPS (effective):** {pf_model_gflops:.1f} GFLOPS")
            lines.append(f"- **Prefill utilization (% peak, effective):** {_util(pf_model_gflops)}")
            if pf_gflops:
                lines.append(f"- **Prefill useful (model/issued):** "
                             f"{100.0 * pf_model_gflops / pf_gflops:.1f}%")
        if pf_e2e is not None:
            lines.append(f"- **Prefill end-to-end (CPU timer):** {pf_e2e:.1f} s")
        # TTFT ends when prefill has produced the first decode-ready state.  In
        # VLM mode it includes the preceding CPU-timed vision pass; otherwise
        # it is the prefill CPU timer alone.
        ttft_s = pf_e2e
        if is_image:
            vis_e2e = getattr(self, "_vis_e2e_s", None)
            ttft_s = (vis_e2e + pf_e2e
                      if vis_e2e is not None and pf_e2e is not None else None)
        if ttft_s is not None:
            lines.append(f"- **Time to first token (TTFT, CPU timer):** {ttft_s:.1f} s")
        ttft_hw_us = pf_lat_us
        if is_image:
            vis_lat_us = getattr(self, "_vis_last_latency_us", None)
            ttft_hw_us = (vis_lat_us + pf_lat_us
                          if vis_lat_us is not None and pf_lat_us is not None else None)
        if ttft_hw_us is not None:
            lines.append(f"- **Time to first token (TTFT, HW counter):** {ttft_hw_us / 1e3:.1f} ms")
        lines.append("")

        # --- Decode ----------------------------------------------------------
        gen_n = getattr(self, "_decode_generated_n", None)
        total_tok = self.seq_len
        peak_toks = getattr(self, "_decode_peak_toks", None)
        avg_toks = getattr(self, "_decode_avg_toks", None)
        dec_e2e = getattr(self, "_decode_e2e_s", None)
        dec_flop_rate = getattr(self, "_decode_total_flop_rate", None)
        avg_gflops = (dec_flop_rate / gen_n) if (dec_flop_rate is not None and gen_n) else None
        lines.append("## Decode")
        lines.append("")
        lines.append(f"- **Decoded tokens:** {gen_n if gen_n is not None else 'n/a'} generated "
                     f"(sequence total {total_tok})")
        if peak_toks is not None:
            lines.append(f"- **First-token speed (peak, HW counter):** {peak_toks:.1f} tok/s")
        if avg_gflops is not None:
            lines.append(f"- **Average FLOPS (issued, mean of per-step rates):** "
                         f"{avg_gflops:.1f} GFLOPS")
            lines.append(f"- **Decode utilization (% peak, issued):** {_util(avg_gflops)}")
        dec_model = (self._model_flops_decode(gen_n, total_tok)
                    if gen_n else None)
        dec_hw_us = getattr(self, "_decode_hw_latency_us", None)
        if dec_model is not None and dec_hw_us:
            # Total model FLOP over total HW time -- NOT the same basis as
            # "Average FLOPS" above (a mean of per-step issued rates), so this
            # is reported as its own number rather than a "useful %" of it;
            # dividing the two would compare a mean-of-rates against a
            # total-over-total and mean something other than useful work.
            dec_model_gflops = dec_model / (dec_hw_us * 1e3)
            lines.append(f"- **Decode model FLOPS (effective, total/total):** "
                         f"{dec_model_gflops:.1f} GFLOPS")
            lines.append(f"- **Decode utilization (% peak, effective):** "
                         f"{_util(dec_model_gflops)}")
        if dec_e2e is not None:
            lines.append(f"- **Decode end-to-end (CPU timer):** {dec_e2e:.1f} s")
        if avg_toks is not None:
            lines.append(f"- **Decode average speed (CPU timer):** {avg_toks:.1f} tok/s")
        lines.append("")

        # --- Text ------------------------------------------------------------
        try:
            prompt_text = self.tokenizer.decode(list(self.prefill_seq), skip_special_tokens=False)
        except Exception:
            prompt_text = "(decode failed)"
        decoded_text = getattr(self, "_decoded_text", None) or "(none)"
        lines.append("## Prompt & output")
        lines.append("")
        lines.append("### Full prefill prompt")
        lines.append("")
        lines.append("```")
        lines.append(prompt_text)
        lines.append("```")
        lines.append("")
        lines.append("### Decoded text")
        lines.append("")
        lines.append("```")
        lines.append(decoded_text)
        lines.append("```")
        lines.append("")

        with open(out_path, "w") as f:
            f.write("\n".join(lines))
        return out_path

    def write_profile_summary(self, out_path: str, args) -> str:
        """Write run metadata followed only by Vision/Prefill/Decode profiles."""
        clock_ns = self._clock_period_ns
        freq_mhz = 1000.0 / clock_ns if clock_ns else 0.0
        cores = self.multi_core
        peak_gflops = self._profile_peak_gflops()
        try:
            hw_version = self.user_read_reg32(
                user_dma_core.UE_FPGA_VERSION_ADDR) & 0xFFFFFFFF
            hw_version_str = f"0x{hw_version:08x}"
        except Exception as e:
            hw_version_str = f"(read failed: {e})"

        weight_bin_path = os.path.join(self.script_dir, self._weights_bin_rel)
        weight_bin_size = (os.path.getsize(weight_bin_path)
                           if os.path.exists(weight_bin_path) else 0)
        total_weight_dram_mb = getattr(
            self, "_lm_weight_dram_bytes", self.get_params_dram_usage()) / (1024 * 1024)
        sections, _ = self._read_program_sections(profile=True)
        prog_bin_path, _ = self._program_image_paths(profile=True)
        prog_bin_size = (os.path.getsize(prog_bin_path)
                         if os.path.exists(prog_bin_path) else 0)
        vision_sect = sections.get("vision")
        lm_sect = sections.get("lm") or {}

        def _mb(n):
            return f"{n / (1024 * 1024):.1f} MB" if n is not None else "n/a"
        def _kb(n):
            return f"{n / 1024:.1f} KB" if n is not None else "n/a"

        lines = [
            "# gemma4_e2b_test profile summary",
            "",
            f"- **HW version:** {hw_version_str}",
            f"- **--dev:** {args.dev}",
            f"- **Clock / frequency:** {clock_ns:.1f} ns ({freq_mhz:.1f} MHz)",
            f"- **Cores (--multi-core):** {cores}",
            f"- **DRAM layout:** {self.dram_layout} "
            f"(model map 0x{self._params_dram_base:X}..0x{self.DRAM_END:X})",
            f"- **Peak throughput:** {peak_gflops:.1f} GFLOPS "
            f"({freq_mhz:.1f} MHz × 128 × {cores} core(s))",
        ]
        dram_read_speed = getattr(self, "_dram_read_speed_mbps", None)
        if dram_read_speed is not None:
            lines.append(f"- **DRAM read speed:** {dram_read_speed:.1f} MB/s "
                         f"({cores}-core aggregate, private regions)")
        lines.extend([
            "",
            "## Weights",
            "",
            f"- **Weight bin:** `{os.path.basename(weight_bin_path)}` — {_mb(weight_bin_size)}",
            f"- **Total weight DRAM (quantized, on FPGA):** {total_weight_dram_mb:.1f} MB",
            "",
            f"## Program image (`{os.path.basename(prog_bin_path)}`)",
            "",
            f"- **Total programs.bin size:** {_mb(prog_bin_size)}",
        ])
        if getattr(args, "image", None):
            lines.append(f"- **Vision section:** "
                         f"{_mb(vision_sect['size'] if vision_sect else None)}")
        lines.extend([
            f"- **Prefill program:** {_kb(lm_sect.get('prefill_program_size'))}",
            f"- **Decoder program:** {_kb(lm_sect.get('decoder_program_size'))}",
            "",
        ])

        def _append_profile_section(title: str, results, level: int = 2,
                                    model_phases: dict[str, int] | None = None) -> None:
            """``model_phases`` keys must match _aggregate_profile_results's
            phase names exactly (the "L<idx>_" prefix stripped) -- e.g.
            "attention", "mlp", "o_proj" -- which is what
            gemma4_e2b_model_flops.py's *_by_phase functions are built to
            produce, read from the SAME compiled-program checkpoint names.
            """
            lines.extend([f"{'#' * level} {title}", ""])
            if not results:
                lines.extend(["Profile data unavailable.", ""])
                return
            rows = self._aggregate_profile_results(results)
            has_model = bool(model_phases)
            header = ["Phase", "Work (GFLOPs)"]
            if has_model:
                header += ["Model (GFLOPs)", "Useful %"]
            header += ["FPGA execution time (ms)", "Throughput (GFLOPS)",
                      "Utilization (% peak)", "Samples"]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "|".join(
                ":--" if h == "Phase" else "--:" for h in header) + "|")
            model_total = 0
            for row in rows:
                work_gflops = (f"{row['flops'] / 1e9:.2f}"
                               if row["flops"] is not None else "n/a")
                gflops = f"{row['gflops']:.1f}" if row["gflops"] is not None else "n/a"
                util = f"{row['util_pct']:.1f}%" if row["util_pct"] is not None else "n/a"
                cells = [row["phase"], work_gflops]
                if has_model:
                    # A phase this module prices at 0 by convention (rope,
                    # permute, q_permute) prints 0.00/0.0% -- a real,
                    # meaningful "this is all overhead by definition" value,
                    # not the SAME as a phase key genuinely absent from the
                    # dict (which would be a real bug in the mapping).
                    phase_model = model_phases.get(row["phase"])
                    if phase_model is None:
                        cells += ["n/a", "n/a"]
                    else:
                        model_total += phase_model
                        model_gflop = phase_model / 1e9
                        useful = (100.0 * phase_model / row["flops"]
                                 if row["flops"] else 0.0)
                        cells += [f"{model_gflop:.2f}", f"{useful:.1f}%"]
                cells += [f"{row['ms']:.1f}", gflops, util, str(row["n"])]
                lines.append("| " + " | ".join(cells) + " |")
            total_ms = sum(row["ms"] for row in rows)
            known_flops = [row["flops"] for row in rows if row["flops"] is not None]
            total_flops = sum(known_flops) if len(known_flops) == len(rows) else None
            total_rate = (total_flops / (total_ms * 1e6)
                          if total_flops is not None and total_ms else None)
            total_util = (100.0 * total_rate / peak_gflops
                          if total_rate is not None and peak_gflops else None)
            total_cells = [
                "**TOTAL**",
                f"**{f'{total_flops / 1e9:.1f}' if total_flops is not None else 'n/a'}**",
            ]
            if has_model:
                total_useful = (100.0 * model_total / total_flops
                                if total_flops else 0.0)
                total_cells += [f"**{model_total / 1e9:.2f}**",
                                f"**{total_useful:.1f}%**"]
            total_cells += [
                f"**{total_ms:.1f}**",
                f"**{f'{total_rate:.1f}' if total_rate is not None else 'n/a'}**",
                f"**{f'{total_util:.1f}%' if total_util is not None else 'n/a'}**",
                "",
            ]
            lines.append("| " + " | ".join(total_cells) + " |")
            lines.append("")

        _append_profile_section(
            "Vision", getattr(self, "_vision_profile_results", None),
            model_phases=(self._model_flops_vision_by_phase()
                         if getattr(args, "image", None) else None))
        _append_profile_section(
            "Prefill", getattr(self, "_prefill_profile_results", None),
            model_phases=self._model_flops_prefill_by_phase())
        lines.extend(["## Decode", ""])
        first_pos = getattr(self, "_decode_first_profile_position", "n/a")
        first_model = (_model_flops.decode_step_flops_by_phase(
                       self._cfg, int(first_pos), self._kv_shared_map)
                       if isinstance(first_pos, int) else None)
        _append_profile_section(
            f"First decode step (position {first_pos})",
            getattr(self, "_decode_profile_results", None), level=3,
            model_phases=first_model)
        target_pos = getattr(self, "_decode_1024_profile_position", 1023)
        target_model = (_model_flops.decode_step_flops_by_phase(
                        self._cfg, int(target_pos), self._kv_shared_map)
                        if isinstance(target_pos, int) else None)
        _append_profile_section(
            f"Token {target_pos + 1} (position {target_pos})",
            getattr(self, "_decode_1024_profile_results", None), level=3,
            model_phases=target_model)

        with open(out_path, "w") as f:
            f.write("\n".join(lines))
        return out_path

    def write_unified_profile_summary(self, out_path: str, args) -> str:
        """Write the cross-model profile schema used by all five LM entrypoints."""
        peak = self._profile_peak_gflops()

        def _rows(results, effective_by_phase):
            rows = []
            for raw in self._aggregate_profile_results(results or []):
                row = measurement(
                    label=raw["phase"], hw_ms=raw["ms"],
                    issued_flops=raw["flops"],
                    effective_flops=(effective_by_phase or {}).get(raw["phase"]),
                    peak_gflops=peak)
                row["samples"] = raw["n"]
                rows.append(row)
            return rows

        prefill_effective = self._model_flops_prefill_by_phase()
        first_pos = self._decode_first_profile_position
        first_effective = _model_flops.decode_step_flops_by_phase(
            self._cfg, first_pos, self._kv_shared_map)
        long_pos = self._decode_1024_profile_position
        long_effective = _model_flops.decode_step_flops_by_phase(
            self._cfg, long_pos, self._kv_shared_map)
        prefill_rows = _rows(self._prefill_profile_results, prefill_effective)
        first_rows = _rows(self._decode_profile_results, first_effective)
        long_rows = _rows(self._decode_1024_profile_results, long_effective)
        annotate_execution(
            prefill_rows, self.multi_core,
            mixed={
                "qkv_vproj": "Q/K/V projection region sharded; V cache scatter primary",
                "attention": "attention heads sharded; output permute primary",
                "mlp": "O/MLP work sharded; reductions/control primary",
            })
        _decode_mixed = {
            "qkv_vproj": "Q/K/V projections sharded; norms/cache work primary",
            "attention": "P@V sharded; Q@K and remaining work primary",
            "o_proj": "o_proj sharded; remaining work primary",
            "mlp": "projections sharded; activation/multiply/residual primary",
            "lm_head": "LM head sharded; output norm primary",
        }
        annotate_execution(first_rows, self.multi_core, mixed=_decode_mixed)
        annotate_execution(long_rows, self.multi_core, mixed=_decode_mixed)

        def _total(rows, key):
            values = [row.get(key) for row in rows]
            return sum(values) if values and all(v is not None for v in values) else None

        overall = [
            measurement(
                label="Prefill", tokens=self._prefill_seq_len,
                hw_ms=sum(row["hw_ms"] for row in prefill_rows),
                cpu_ms=self._prefill_profile_cpu_ms,
                issued_flops=_total(prefill_rows, "issued_flops"),
                effective_flops=_total(prefill_rows, "effective_flops"),
                peak_gflops=peak),
            measurement(
                label="Decode first token", tokens=1, position=first_pos,
                hw_ms=sum(row["hw_ms"] for row in first_rows),
                cpu_ms=self._decode_profile_cpu_ms,
                issued_flops=_total(first_rows, "issued_flops"),
                effective_flops=_total(first_rows, "effective_flops"),
                peak_gflops=peak),
            measurement(
                label="Decode large context", tokens=1, position=long_pos,
                hw_ms=sum(row["hw_ms"] for row in long_rows),
                cpu_ms=self._decode_1024_profile_cpu_ms,
                issued_flops=_total(long_rows, "issued_flops"),
                effective_flops=_total(long_rows, "effective_flops"),
                peak_gflops=peak),
        ]
        hw = user_dma_core.configured_hardware_info()
        return write_profile_markdown(
            out_path, title=f"{MODEL_TITLE} profile summary",
            hardware={
                "HW info": user_dma_core.hardware_info_summary(),
                "DMA device": args.dev,
                "Clock": f"{hw.frequency_mhz:.2f} MHz",
                "AXI width": f"{user_dma_core.UE_AXI_DATA_WIDTH_BITS} bit",
                "Engines": self.multi_core,
                "Peak throughput": f"{peak:.2f} GFLOPS",
                "DRAM layout": self.dram_layout,
                "Vision kernel": self.vision_kernel,
                "Prefill kernel": self.prefill_kernel,
                "Decode kernel": self.decode_kernel,
            },
            overall=overall,
            breakdowns=[
                ("Prefill major-step breakdown", prefill_rows),
                ("Decode first-token breakdown", first_rows),
                ("Decode large-context breakdown", long_rows),
            ],
            notes=["Issued FLOPs come from emitted accelerator cores; effective FLOPs "
                   "come from gemma4_e2b_model_flops.py at the measured sequence/context."],
        )

    def _profile_execute(self, gpr_sets: list[tuple[int, int]], target_addr: int,
                         checkpoints: list, tail_name: str, timeout: float = 120.0,
                         worker_scheduler=None, worker_addrs=None,
                         worker_launch=None) -> list:
        """Run checkpointed segments, returning ``(name, ms, FLOPs)`` samples.
        A preamble at self._preamble_addr primes each
        (reg, value) in ``gpr_sets`` then jumps into ``target_addr``; each
        checkpoint HALT stops the FPGA so the per-segment latency counter can be
        read before resuming from the recorded address. The final ``tail_name``
        segment covers everything after the last checkpoint up to the program's
        terminal HALT. Because the resume addresses are the instruction right
        after each HALT, the segments tile the whole program with no gaps, so the
        summed latencies cover all FPGA execution (see run_gemma4_profile).

        Two-engine (``worker_scheduler``/``worker_addrs``): the worker runs its
        own continuous shard stream once. Master checkpoints sit at the sharded-
        region boundaries, so a master HALT lands while the worker is parked at the
        next region's entry flag — the master's per-segment counter then measures
        each region's fork-to-join wall-time and the master-only phases directly."""
        if target_addr % (2 * INSTRUCTION_SIZE_BYTES):
            raise ValueError(f"Gemma E2B profile entry 0x{target_addr:X} must be 64-byte aligned; recompile the program image")
        self.clear_inst_id()
        self.start_capture()
        for reg, val in gpr_sets:
            self.generate_instruction_add_set(reg, val)
        self.generate_instruction_jump_abs(ue_35bit_addr_shifter(target_addr))
        self.stop_capture()
        self.write_captured_instructions_to_dram(self._preamble_addr)
        self.clear_capture_buffer()

        results = []
        if worker_scheduler is not None:
            # run_prefill() already preclears every engine after loading the
            # worker programs.  Do not preclear again here: that redundant
            # core-0 program corrupts the first segmented latency sample.
            # ``worker_launch`` lets the caller start the workers exactly as its run
            # path does (decode needs this token's V^T slice primed). Everything after
            # is unchanged: the sample is core 0's HW counter, which already contains
            # the wait for the workers because core 0 blocks at the join.
            if worker_launch is not None:
                worker_launch()
            else:
                worker_scheduler.start_workers(worker_addrs or [])
        self.start_execute_from_dram(self._preamble_addr)
        for checkpoint in checkpoints:
            name, resume_hex, *extra = checkpoint
            phase_flops = int(extra[0]) if extra else None
            self.wait_queue(timeout)
            measured_ms = self.report_latency_in_us() / 1e3
            results.append((name, measured_ms,
                            phase_flops))   # ms, FLOPs
            # Debug hook: the master is halted at this checkpoint (workers are
            # parked at a flag), so intermediate buffers can be read back.
            _hook = getattr(self, "_profile_segment_hook", None)
            if _hook is not None:
                _hook(name)
            self.start_execute_from_dram(int(resume_hex, 16))
        self.wait_queue(timeout)   # tail segment: everything up to the terminal HALT
        tail_ms = self.report_latency_in_us() / 1e3
        if worker_scheduler is not None:
            # The master halting does not mean a worker has retired its own HALT;
            # relaunching a still-busy engine desyncs the group (see run_decoder).
            for _w in worker_scheduler.workers:
                _w.wait_queue(timeout)
        if results:
            # The terminal segment is a coverage boundary, not a useful report
            # row. Fold prefill's HALT into inject and decode's position
            # increment/HALT into lm_head.
            prev_name, prev_ms, prev_flops = results[-1]
            results[-1] = (prev_name, prev_ms + tail_ms, prev_flops)
        else:
            results.append((tail_name, tail_ms, 0))
        for worker in (worker_scheduler.workers if worker_scheduler is not None else []):
            worker.wait_queue(timeout)
        return results

    def _decode_profile_execute(self, decoder_addr: int, aligned_seq_len: int,
                                checkpoints: list, timeout: float = 120.0,
                                worker_scheduler=None, worker_addrs=None) -> list:
        """One decode step through the profile-bin's HALT checkpoints. Preamble
        primes gpr_seq_len (=decode_pos) / gpr_aligned_seq_len; the tail segment
        is the add_inc(gpr_seq_len) + terminal HALT."""
        results = self._profile_execute(
            [(self.gpr_seq_len, self.seq_len - 1),
             (self.gpr_aligned_seq_len, aligned_seq_len)],
            decoder_addr, checkpoints, tail_name="tail_addinc", timeout=timeout,
            worker_scheduler=worker_scheduler, worker_addrs=worker_addrs,
            worker_launch=(
                (lambda: self.start_decode_workers(
                    worker_scheduler, worker_addrs or [], aligned_seq_len))
                if worker_scheduler is not None else None))
        # The decoder program is captured with MAX_CONTEXT_SIZE as its template
        # aligned length, so compile-time attention FLOPs describe that maximum.
        # Replace only attention FLOPs with the exact live-length formula used by
        # unified_attention_core_dynamic: Q scale + QK (incl. bias/softmax) + PV.
        adjusted = []
        import re
        for name, ms, flops in results:
            match = re.fullmatch(r"L(\d+)_attention", name)
            if match:
                layer_idx = int(match.group(1))
                head_dim, _, _ = self._get_layer_attention_dims(layer_idx)
                batch = self.num_q_heads
                # The inlined multi-core chain drops the Q pre-scale (gemma's attention
                # scale is exactly 1.0, so it was a multiply by one); single-core still
                # emits it via unified_attention_core.
                flops = ((0 if self.multi_core > 1 else batch * head_dim)
                         + batch * aligned_seq_len * (4 * head_dim + 6))
            adjusted.append((name, ms, flops))
        return adjusted

    def _print_phase_breakdown(self, title: str, results: list, per_token: bool) -> None:
        """Print aggregated phase latency, FLOPs, throughput, and utilization."""
        rows = self._aggregate_profile_results(results)
        total_ms = sum(row["ms"] for row in rows)
        all_flops_known = all(row["flops"] is not None for row in rows)
        total_flops = (sum(row["flops"] for row in rows)
                       if all_flops_known else None)
        print(f"\n=== {title} per-phase FPGA profile ===")
        print(f"{'phase':<16}{'work GFLOPs':>14}{'total ms':>11}{'n':>5}"
              f"{'GFLOPS':>11}{'% peak':>9}")
        print("-" * 66)
        for row in rows:
            flops_s = (f"{row['flops'] / 1e9:.2f}"
                       if row["flops"] is not None else "n/a")
            gflops_s = (f"{row['gflops']:.1f}" if row["gflops"] is not None else "n/a")
            util_s = (f"{row['util_pct']:.1f}%" if row["util_pct"] is not None else "n/a")
            print(f"{row['phase']:<16}{flops_s:>14}{row['ms']:>11.1f}{row['n']:>5}"
                  f"{gflops_s:>11}{util_s:>9}")
        print("-" * 66)
        total_gflops = (total_flops / (total_ms * 1e6)
                        if total_flops is not None and total_ms else None)
        peak = self._profile_peak_gflops()
        total_util = (100.0 * total_gflops / peak
                      if total_gflops is not None and peak else None)
        total_flops_s = (f"{total_flops / 1e9:.2f}"
                         if total_flops is not None else "n/a")
        total_gflops_s = f"{total_gflops:.1f}" if total_gflops is not None else "n/a"
        total_util_s = f"{total_util:.1f}%" if total_util is not None else "n/a"
        print(f"{'TOTAL':<16}{total_flops_s:>14}{total_ms:>11.1f}{'':>5}"
              f"{total_gflops_s:>11}{total_util_s:>9}")
        if per_token and total_ms:
            print(f"Decode HW throughput: {1000.0/total_ms:.1f} tok/s ({total_ms:.1f} ms/token)")

    def _profile_peak_gflops(self) -> float:
        clock_ns = self._clock_period_ns
        freq_mhz = 1000.0 / clock_ns if clock_ns else 0.0
        return freq_mhz * 0.128 * self.multi_core

    def _aggregate_profile_results(self, results: list) -> list[dict]:
        """Aggregate ``L<idx>_<phase>`` samples while preserving phase order."""
        import re
        phases = {}
        for result in results:
            name, ms, *extra = result
            flops = extra[0] if extra else None
            m = re.match(r"L\d+_(.+)", name)
            phase = m.group(1) if m else name
            row = phases.setdefault(phase, {"phase": phase, "ms": 0.0,
                                             "flops": 0, "n": 0,
                                             "flops_known": True})
            row["ms"] += float(ms)
            row["n"] += 1
            if flops is None:
                row["flops_known"] = False
            else:
                row["flops"] += int(flops)
        peak = self._profile_peak_gflops()
        rows = []
        for row in phases.values():
            if not row.pop("flops_known"):
                row["flops"] = None
            row["gflops"] = (row["flops"] / (row["ms"] * 1e6)
                              if row["flops"] is not None and row["ms"] else None)
            phase_peak = peak
            if row["phase"] == "per_layer_prepare" and self.multi_core > 1:
                phase_peak = peak / self.multi_core
            row["util_pct"] = (100.0 * row["gflops"] / phase_peak
                                if row["gflops"] is not None and phase_peak else None)
            rows.append(row)
        return rows

    def run_gemma4_profile(self) -> None:
        """Load the profile image (programs_profile.bin, built with per-phase
        HALT checkpoints), run a profiled prefill and one profiled decode step,
        and print per-phase HW-latency breakdowns aggregated across all layers.
        Use to find where prefill / decode time goes. Requires
        compile_gemma4(profile=True)."""
        meta = self._load_program_section("lm", profile=True)
        base_addr = meta["_dram_base_int"]
        prefill_program_addr = int(meta["prefill_program_start_addr"], 16)
        decoder_program_addr = int(meta["decoder_program_start_addr"], 16)
        prefill_checkpoints = meta.get("prefill_profile_checkpoints", [])
        decoder_checkpoints = meta["decoder_profile_checkpoints"]

        self._preamble_addr = self.get_program_dram_addr()
        print(f"[profile] loaded LM profile section at 0x{base_addr:X}, "
              f"{len(prefill_checkpoints)} prefill + {len(decoder_checkpoints)} decode checkpoints")

        # --- Profiled prefill (segmented). Populates the KV cache AND sets
        # self.seq_len exactly like a straight run, and returns per-phase HW
        # latencies for the whole prefill. ---
        print(f"\n--- Profiling prefill (seq_len={len(self.prefill_seq) - 1}) ---", flush=True)
        _pf_cpu_start = time.perf_counter()
        prefill_results = self.run_prefill(
            prefill_program_addr, flops=meta["prefill_total_flops"],
            profile_checkpoints=prefill_checkpoints)
        self._prefill_profile_cpu_ms = (time.perf_counter() - _pf_cpu_start) * 1e3
        self._prefill_profile_results = prefill_results
        # Captured HERE, before _prepare_decode_position below can overwrite
        # self.seq_len with a decode probe position -- see the long comment
        # on _model_flops_prefill for why that ordering matters.
        self._prefill_seq_len = self.seq_len
        self._print_phase_breakdown("PREFILL", prefill_results, per_token=False)

        # Multi-core decode: upload the workers' decode images from the PROFILE
        # bin. A master checkpoint HALT lands while the workers sit in the next
        # round's entry FLAG_CHECK -- the ordinary steady state whenever the
        # master is slow -- so segmenting the master does not disturb the
        # rendezvous, and each segment measures its round's fork-to-join time.
        _dec_sched = self._ensure_lm_scheduler()
        _dec_worker_addrs = []
        if _dec_sched is not None:
            for engine_idx, worker in enumerate(_dec_sched.workers, start=1):
                w_meta, w_bytes = self._get_program_section(
                    f"decode_worker{engine_idx}", True)
                if w_meta is None:
                    raise FileNotFoundError(
                        f"decode_worker{engine_idx} section not found in the profile "
                        f"programs bin; recompile with --profile")
                w_addr = int(w_meta["dram_base"], 16)
                worker._next_program_dram_addr = w_addr
                worker.dma_write(DMA_DEVICE_H2C, w_addr, w_bytes, len(w_bytes))
                worker.allocate_program_dram(len(w_bytes))   # see run_decoder
                _dec_worker_addrs.append(w_addr)
            print(f"[profile] decode workers loaded at "
                  f"{', '.join(f'0x{a:X}' for a in _dec_worker_addrs)}")

        # Host prep for a decode position (mirrors run_decoder's per-step work).
        token_id = self.prefill_seq[-1]
        self.dma_to_accelerator_memory(
            self.PENALTY_BIAS_DRAM,
            torch.zeros(1, self.EMBEDDING_ELEMENTS, dtype=torch.bfloat16))
        emb = self.get_embedding_for_tokens([token_id])
        pli_embed = self._lookup_per_layer_embeddings([token_id])

        def _prepare_decode_position(context_len: int) -> int:
            self.seq_len = context_len
            aligned = ((context_len + 63) // 64) * 64
            self.dma_to_accelerator_memory(self.LAYER0_INPUT_DRAM, emb)
            self.dma_to_accelerator_memory(self.PER_LAYER_EMBED_DRAM, pli_embed)
            full_bias = torch.full(
                (self.group_size, aligned), -1e36, dtype=torch.bfloat16)
            full_bias[:, :context_len] = 0.0
            self.dma_to_accelerator_memory(
                self.LAYER0_FLASH_BIAS_FULL_DRAM, full_bias)
            if context_len <= self.sliding_window:
                sliding_bias = full_bias
            else:
                sliding_bias = torch.full(
                    (self.group_size, aligned), -1e36, dtype=torch.bfloat16)
                sliding_bias[:, context_len - self.sliding_window:context_len] = 0.0
            self.dma_to_accelerator_memory(
                self.LAYER0_FLASH_BIAS_SLIDING_DRAM, sliding_bias)
            return aligned

        # First decode step immediately following the real prefill.
        first_context_len = self.seq_len + 1
        aligned_seq_len = _prepare_decode_position(first_context_len)
        self._decode_first_profile_position = first_context_len - 1
        print(f"\n--- Profiling first decode step (pos {first_context_len - 1}) ---",
              flush=True)
        _dec_cpu_start = time.perf_counter()
        decode_results = self._decode_profile_execute(
            decoder_program_addr, aligned_seq_len, decoder_checkpoints,
            worker_scheduler=_dec_sched, worker_addrs=_dec_worker_addrs)
        self._decode_profile_cpu_ms = (time.perf_counter() - _dec_cpu_start) * 1e3
        self._decode_profile_results = decode_results
        self._print_phase_breakdown("DECODE (first step)", decode_results, per_token=True)

        # Performance-only large-context profile (1024 tokens unless
        # --profile-context says otherwise). Intermediate KV rows are left as
        # initialized/prefill data; values do not affect the execution path.
        target_context_len = int(getattr(self, "profile_context_len", 1024))
        if not 1 <= target_context_len <= self.MAX_CONTEXT_SIZE:
            raise ValueError(
                f"--profile-context {target_context_len} is outside "
                f"[1, max_context_size={self.MAX_CONTEXT_SIZE}]")
        aligned_seq_len = _prepare_decode_position(target_context_len)
        self._decode_1024_profile_position = target_context_len - 1
        print(f"\n--- Profiling token {target_context_len} (pos {target_context_len - 1}) ---",
              flush=True)
        _dec_long_cpu_start = time.perf_counter()
        decode_1024_results = self._decode_profile_execute(
            decoder_program_addr, aligned_seq_len, decoder_checkpoints,
            worker_scheduler=_dec_sched, worker_addrs=_dec_worker_addrs)
        self._decode_1024_profile_cpu_ms = (
            time.perf_counter() - _dec_long_cpu_start) * 1e3
        self._decode_1024_profile_results = decode_1024_results
        self._print_phase_breakdown(
            f"DECODE (token {target_context_len})", decode_1024_results, per_token=True)

    @staticmethod
    def _parse_offset(val) -> int:
        """Delegate to the module-level helper so the LM method group (in a
        sibling file) reaches it via self without importing this module."""
        return _parse_offset(val)

    @staticmethod
    def _weight_bin_generate(**kwargs) -> str:
        """Delegate to the module-level params.bin generator (see _parse_offset)."""
        return weight_bin_generate(**kwargs)


# --- Shared engine CLI/config -------------------------------------------------
# add_engine_args + resolve_engine_config are the SINGLE source of truth for the
# kernel knobs and their validation. There is no board profile: AXI width, clock,
# DRAM size and engine count all come from HW_INFO, exactly as user_hw_test.py
# reads them.
# gemma4_e2b_numeric.py imports this module and calls both, so anything changed
# here is reflected there automatically (no second arg-parser to keep in sync).
def add_engine_args(parser) -> None:
    """Register the kernel + DMA knobs shared by every gemma4_e2b entrypoint."""
    parser.add_argument("--vision-kernel", choices=("streaming", "matmatmul"),
                        default="matmatmul",
                        help="Quantized projection kernel for FPGA vision (default: matmatmul).")
    parser.add_argument("--prefill-kernel", choices=("streaming", "matmatmul"),
                        default="streaming",
                        help="Quantized projection kernel for LM prefill (default: streaming).")
    parser.add_argument("--decode-kernel", choices=("streaming", "matmatmul"),
                        default="streaming",
                        help="Quantized projection kernel for LM decode, including LM head "
                             "(default: streaming).")
    parser.add_argument("--multi-core", nargs="?", const=2, default=1, type=int,
                        help="Enable multi-engine vision, LM prefill and decode. Bare "
                             "--multi-core selects 2 engines; the ceiling is the engine "
                             "count HW_INFO reports for the loaded bitstream (max 12). "
                             "Private windows follow the board's DDR/HBM controllers; "
                             "at eight or more engines a supported 1 GiB tiled map "
                             "also hosts shared model storage. Multicore prefill uses "
                             "matmatmul.")
    parser.add_argument("--dev", type=str, default="xdma0",
                        help="DMA device name (e.g., xdma0, xdma1, efinix). Default: xdma0")
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="Stop after this many generated tokens without changing the KV-cache layout.")
    parser.add_argument("--dram-poison", type=str, default=None, metavar="SPEC[,SPEC...]",
                        help="Pre-run DRAM fill (default: zero -- the whole device is "
                             "zeroed before the model is built, silently). WORKAROUND, not "
                             "a fix: "
                             "the LM path reads something in the params region that it "
                             "never initialises, and a zero fill makes that read 0.0 "
                             "instead of whatever the last run left. Each SPEC is 'ff' or "
                             "'zero', optionally limited to a hex byte range as "
                             "'ff:START:END'; passes apply in order. Override for debug: "
                             "'ff' makes an uninitialised read NaN, 'off' skips the write "
                             "entirely, and a comma-separated list isolates one region -- "
                             "e.g. --dram-poison zero,ff:0x0:0x80000000 reproduces the "
                             "failure by poisoning params alone.")
    parser.add_argument("--dram-poison-isa", choices=("ff", "zero"), default=None,
                        help="Second pass over the program/ISA region only "
                             "[VISION_ISA_BASE..end of DRAM), applied AFTER the model is "
                             "constructed. Combine with --dram-poison to give ISA a "
                             "different fill from the rest: '--dram-poison ff "
                             "--dram-poison-isa zero' leaves NaN everywhere except ISA, "
                             "so a run that then decodes correctly proves the residual "
                             "being consumed lives in ISA space.")
    parser.add_argument("--dram-poison-range", type=str, default=None, metavar="START:END",
                        help="Restrict --dram-poison to one hex byte range, e.g. "
                             "0xC0000000:0x100000000. Use it to find which region a run "
                             "reads without initialising: poison one arena at a time, then "
                             "halve whichever range reproduces the failure.")
    parser.add_argument("--heartbeat", type=str, nargs="?", default=None, metavar="LOG",
                        const="",
                        help="Sample each engine's busy/flag and retired-instruction count "
                             "while every prefill program runs, one block per program. "
                             "Optional LOG path; default "
                             "gemma4_e2b_heartbeat_<dev>_<timestamp>.log beside this script.")
    parser.add_argument("--heartbeat-interval", type=float, default=1.0, metavar="S",
                        help="Seconds between --heartbeat samples. Default: 1")
    parser.add_argument("--heartbeat-precheck", action="store_true",
                        help="With --heartbeat: before every sampled FPGA program, run "
                             "andromeda's hw_check.py (must be alive, same version) and "
                             "temp_check.tcl (die temperatures, recorded only).")
    parser.add_argument("--run-from-bin", "--bin-reuse", dest="bin_reuse", action="store_true",
                        help="Skip compiling and load the matching cached program image "
                             "(programs.bin / programs_profile.bin); a missing or mismatched "
                             "section is an error. Default: OFF (fresh compile every run).")
    parser.add_argument("--no-strassen", action="store_true",
                        help="Turn off the Strassen prefill MLP (8+ engines: the MLP lanes of "
                             "2560x1280 / 1536x1536 run Strassen at 128+ prefill rows, stored "
                             "as input-column slabs). Off = the plain kernel and weight layout.")


def resolve_engine_config(parser, args) -> dict:
    """Validate the shared knobs against HW_INFO, sync DMA globals, and return
    the kwargs dict for ``Gemma4_UnifiedEngine(...)``.

    Entrypoint-only cross-checks (``--profile`` vs ``--multi-core``,
    ``--vision-host`` requires ``--image``, etc.) stay in each ``main()``, before
    this runs. Every loaded ``gemma4_e2b_*`` module binds ``DMA_DEVICE_*`` by
    value at import, so all of them are refreshed after ``set_dma_device()``.
    """
    if args.multi_core not in range(1, 13):
        parser.error("--multi-core must be between 1 and 12")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    # The real ceiling is per-bitstream and comes from HW_INFO below, once the
    # DMA device is selected and the registers are readable.
    if args.multi_core > 1:
        # Multicore prefill only has a matmatmul (two-pass) shard path.
        args.prefill_kernel = "matmatmul"
    if args.multi_core > 1 and args.vision_kernel != "matmatmul":
        parser.error("--multi-core currently requires --vision-kernel matmatmul")

    if os.environ.get("GEMMA4_PENALTY", "0") == "1":
        parser.error(
            "GEMMA4_PENALTY=1 is temporarily unsupported; dynamic streaming "
            "quantized_matmat_core needs broadcast-bias support first")

    dma_name = args.dev
    set_dma_device(dma_name)
    # Refresh DMA_DEVICE_* on every loaded gemma4_e2b_* module (they import the
    # names by value). Covers test/lm/vision/audio without a hand-kept list.
    for _name, _mod in list(sys.modules.items()):
        if _name.startswith("gemma4_e2b_") and _mod is not None:
            for _attr in ("DMA_DEVICE_H2C", "DMA_DEVICE_C2H", "DMA_DEVICE_USER"):
                if hasattr(_mod, _attr):
                    setattr(_mod, _attr, getattr(user_dma_core, _attr))

    # HW_INFO is the sole source for clock, queue mode, AXI width, DRAM size and
    # engine count (user_hw_test.py reads it the same way). Must run before any
    # UnifiedEngine is constructed.
    user_dma_core.configure_clock_from_hardware()

    # Engine count: the board reports how many cores its bitstream has.
    _cores = user_dma_core.ANDROMEDA_CORE_COUNT
    if _cores and args.multi_core > _cores:
        parser.error(
            f"--multi-core {args.multi_core} exceeds the {_cores} engine(s) this "
            f"board reports in HW_INFO")
    # AXI width: also from HW_INFO (user_dma_core has no board-name mapping, by
    # design). Gemma4 vision has K <= 3072, so its two-pass kernel stays valid on
    # 512-bit AXI; LM prefill and decode include wide MLP-down K=12288 and cannot
    # select matmatmul there.
    _axi_width_bits = user_dma_core.UE_AXI_DATA_WIDTH_BITS
    if _axi_width_bits == 512 and (
            args.prefill_kernel == "matmatmul" or args.decode_kernel == "matmatmul"):
        requested = []
        if args.prefill_kernel == "matmatmul":
            requested.append("--prefill-kernel matmatmul")
        if args.decode_kernel == "matmatmul":
            requested.append("--decode-kernel matmatmul")
        parser.error(
            f"{' and '.join(requested)} unsupported: matmatmul is not supported "
            f"on the {_axi_width_bits}-bit AXI data path; use streaming.")


    print(user_dma_core.hardware_info_summary())
    print(f"Using DMA device: {dma_name}")
    print(f"  H2C: {user_dma_core.DMA_DEVICE_H2C}")
    print(f"  C2H: {user_dma_core.DMA_DEVICE_C2H}")
    print(f"  USER: {user_dma_core.DMA_DEVICE_USER}")
    print(f"Setting CLOCK_CYCLE_TIME_NS = {user_dma_core.CLOCK_CYCLE_TIME_NS}")
    print(f"Kernels: vision={args.vision_kernel}, prefill={args.prefill_kernel}, "
          f"engines={args.multi_core}, decode={args.decode_kernel}")
    print(f"Program image: {'reuse cached' if args.bin_reuse else 'fresh compile every run'}"
          f" (--bin-reuse {'on' if args.bin_reuse else 'off'})")
    strassen = not getattr(args, "no_strassen", False)
    print(f"Strassen prefill MLP: {'on' if strassen else 'off'} (--no-strassen turns it off)")

    return dict(
        vision_kernel=args.vision_kernel,
        prefill_kernel=args.prefill_kernel,
        decode_kernel=args.decode_kernel,
        multi_core=args.multi_core,
        bin_reuse=args.bin_reuse,
        strassen=strassen,
    )


def build_arg_parser():
    """The full gemma4_e2b CLI parser, shared as the SINGLE source of truth.

    gemma4_e2b_numeric.py takes the exact same args by calling this — it just
    runs a numeric SNR check instead of a decode, so any flag added here is
    available there automatically.
    """
    import argparse
    parser = argparse.ArgumentParser(
        description=f"{MODEL_TITLE} LM prefill + decode on the accelerator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  python gemma4_e2b_test.py                          # default prompt
  python gemma4_e2b_test.py --prompt "your prompt"   # custom prompt
  python gemma4_e2b_test.py --dev xdma1 --cycle 5.042

default prompt: "x+3=5, what is x?"
                (pre-tokenized as default_prefill_tokens in gemma4_e2b_config.json)""")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Text prompt. Default is the built-in test question.")
    parser.add_argument("--image", type=str, nargs="?", const=DEFAULT_IMAGE, default=None,
                        help="VLM mode: run the vision encoder on the FPGA and merge image "
                             f"soft-tokens into the prompt. Bare --image uses the default "
                             f"({os.path.basename(DEFAULT_IMAGE)}); omit it for LM-only mode.")
    parser.add_argument("--audio", type=str, nargs="?", const=DEFAULT_AUDIO, default=None,
                        help="Audio mode: run the FPGA audio encoder and merge its "
                             "soft tokens into LM prefill.")
    parser.add_argument("--vision-host", action="store_true",
                        help="With --image, generate image soft-token embeddings on the host "
                             "with the HF vision tower; FPGA prefill/decode are unchanged.")
    add_engine_args(parser)   # --vision-kernel/--prefill-kernel/--decode-kernel/--multi-core/--dev
    parser.add_argument('--profile', action='store_true',
                        help='Compile a profile bin with per-phase HALT checkpoints and run one '
                             'profiled decode step; print a per-phase HW-latency breakdown.')
    parser.add_argument("--frames", type=int, default=1, metavar="N",
                        help="With --image, N camera frames: N image blocks in the prompt, "
                             "each its own FPGA vision-encoder run.")
    parser.add_argument("--audio-seconds", type=float, default=None, metavar="S",
                        help="With --audio, trim the clip to S seconds (or repeat it until it "
                             "is that long), so the audio shape does not depend on the file.")
    parser.add_argument("--target-prefill-tokens", type=int, default=None, metavar="N",
                        help="Grow the text prompt with instruction filler until the whole "
                             "prompt (media included) is N tokens. Ignored with --prompt.")
    parser.add_argument("--prompt-base", type=str, default=None, metavar="TEXT",
                        help="Instruction text --target-prefill-tokens pads with filler "
                             f"(default {DEFAULT_PROMPT_BASE!r}).")
    parser.add_argument("--summary", type=str, default=None, metavar="PATH",
                        help="Write the run summary to PATH instead of the CLI-derived name.")
    parser.add_argument('--profile-context', type=int, default=1024, metavar='N',
                        help='With --profile, the context length of the large-context decode '
                             'probe (default 1024; up to max_context_size).')
    return parser


def run_summary_filename(args) -> str:
    """Build the per-run summary .md filename encoding the full CLI config, e.g.
    ``--dev xdma0 --image --multi-core 2`` ->
    ``gemma4_e2b_test_xdma0_alveo_image_multi-core_2.md``.

    dev / mode are always present (in that order); every other engine
    knob is appended only when it differs from its default, so a plain LM run
    stays short. Call this BEFORE resolve_engine_config(), which mutates
    args.prefill_kernel for multi-core — otherwise an auto-forced kernel would
    leak into the name.
    """
    if args.audio and args.image:
        mode = "image+audio"
    elif args.audio:
        mode = "audio"
    elif args.image:
        mode = "image"
    else:
        mode = "lm"
    tokens = [args.dev, mode]
    if args.image and args.vision_host:
        tokens.append("vision-host")
    if args.multi_core != 1:
        tokens.append(f"multi-core_{args.multi_core}")
    if args.vision_kernel != "matmatmul":
        tokens.append(f"vision-kernel_{args.vision_kernel}")
    if args.prefill_kernel != "streaming":
        tokens.append(f"prefill-kernel_{args.prefill_kernel}")
    if args.decode_kernel != "streaming":
        tokens.append(f"decode-kernel_{args.decode_kernel}")
    if args.bin_reuse:
        tokens.append("bin-reuse")
    suffix = "_profile" if args.profile else ""
    return f"{MODEL_NAME}_test_" + "_".join(str(t) for t in tokens) + suffix + ".md"


def poison_dram(pattern: str = "ff", dram_range: str | None = None,
                ue=None, quiet: bool = False,
                chunk_bytes: int = 64 * 1024 * 1024) -> None:
    """Fill the board's whole DRAM before the model allocates anything. DEBUG AID.

    ``pattern``:
      ``ff``   every byte 0xFF, i.e. every bf16 element NaN. A region this run
               fails to initialise turns whatever consumes it into NaN, which
               propagates -- loud, and impossible to mistake for a real result.
      ``zero`` every byte 0x00. Same coverage test, benign values: a region the
               run fails to initialise reads as 0.0 instead of NaN. Run both and
               compare -- a model that decodes under ``zero`` but not under
               ``ff`` is reading something it never wrote, and the difference
               between the two runs is what localises it.

    ``dram_range`` ("START:END", hex) restricts the fill to one region instead
    of the whole device -- the tool for finding WHICH region a run reads without
    initialising. Poison one arena at a time and see which one reproduces the
    failure; then halve that range and repeat. The model map is params
    [0x80000000, 0xE1000000), tensor [0xE1000000, 0xFF000000), ISA
    [0xFF000000, 0x100000000) -- each + 4 GB on the 12-core layout, where the
    per-engine private windows occupy [0, 0x180000000) instead.

    Size comes from HW_INFO (AVAILABLE_DRAM_SIZE_GB), so this is board-agnostic
    like the rest of resolve_engine_config; it must run AFTER that call and
    BEFORE Gemma4_UnifiedEngine() allocates or uploads anything.
    """
    gb = user_dma_core.AVAILABLE_DRAM_SIZE_GB
    if not gb:
        # Always reported: this one is a real failure to establish known state,
        # not routine progress.
        print("[poison] HW_INFO reports no DRAM size; skipping DRAM poison")
        return
    dram_end = gb * 1024 ** 3
    start, end = 0, dram_end
    if dram_range:
        try:
            _s, _e = dram_range.split(":")
            start, end = int(_s, 0), int(_e, 0)
        except ValueError:
            raise SystemExit(f"--dram-poison-range: expected START:END, got {dram_range!r}")
        if not (0 <= start < end <= dram_end):
            raise SystemExit(
                f"--dram-poison-range 0x{start:X}:0x{end:X} is outside "
                f"[0x0..0x{dram_end:X}]")
    total_bytes = end - start
    # ``ue``: reuse the caller's engine when the model is already loaded. A bare
    # UnifiedEngine() runs init_unified_engine()'s 16 KB DRAM self-test at the
    # HARDCODED DRAM_START_ADDR, which in the single-core map is the params base
    # -- i.e. it would shred the first 16 KB of layer-0 weights on a second pass.
    if ue is None:
        ue = UnifiedEngine()      # bare engine: opens the device, self-tests
    bpe = 2
    # 0xFF: int16 -1 viewed as bf16 gives the 0xFFFF bit pattern. bf16 has no
    # value spelling for it (a literal NaN packs as 0x7FC0) and dma_write ships
    # bf16 bits verbatim.
    fill_word = -1 if pattern == "ff" else 0
    t0 = time.perf_counter()
    offset = 0
    while offset < total_bytes:
        take = min(chunk_bytes, total_bytes - offset) // bpe
        data = torch.full((take,), fill_word, dtype=torch.int16).view(torch.bfloat16)
        # user_dma_core.DMA_DEVICE_H2C, not the name imported at module scope:
        # resolve_engine_config refreshes that name only on modules called
        # gemma4_e2b_*, and this file is __main__ when run directly, so its own
        # copy still points at the default device after --dev selects another.
        wrote = ue.dma_write(user_dma_core.DMA_DEVICE_H2C, start + offset,
                             data, take * bpe)
        if wrote != take * bpe:
            raise RuntimeError(
                f"DRAM poison: dma_write wrote {wrote} of {take * bpe} bytes "
                f"at 0x{start + offset:X}")
        offset += take * bpe
    if not quiet:
        print(f"[poison] wrote 0x{'FF' if pattern == 'ff' else '00'} over "
              f"{total_bytes / 1024**2:.0f} MiB of DRAM "
              f"[0x{start:08X}..0x{end - 1:08X}] in {time.perf_counter()-t0:.1f}s",
              flush=True)
    del ue


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    # Entrypoint-only cross-checks (reference test.py-specific flags); the shared
    # shared kernel validation + HW_INFO wiring lives in resolve_engine_config().
    if args.vision_host and not args.image:
        parser.error("--vision-host requires --image")
    if args.vision_host and args.audio:
        parser.error("--vision-host cannot be combined with --audio")
    if args.frames < 1 or (args.frames > 1 and not args.image):
        parser.error("--frames N needs --image and N >= 1")
    if args.audio_seconds is not None and not args.audio:
        parser.error("--audio-seconds requires --audio")
    # Capture the summary filename now, before resolve_engine_config() mutates
    # args.prefill_kernel (multi-core forces matmatmul) — keeps auto-forced
    # kernels out of the name.
    _summary_name = run_summary_filename(args)
    engine_kwargs = resolve_engine_config(parser, args)

    # Reset every engine this run will use, BEFORE anything else touches the
    # hardware -- this is the first point at which a reset can issue, since
    # resolve_engine_config() is what selects the DMA device and reads HW_INFO.
    # software_reset() is PER-CORE, so a run that died mid-rendezvous leaves
    # cores 1..N-1 spin-waiting on a FLAG_CHECK (which has no timeout) and the
    # next process inherits engines that never accept a program. Clearing them
    # here means the DRAM poison pass, the bandwidth benchmark and the model
    # itself all start from idle cores.
    from user_hw_test import software_reset_test
    print(f"\n--- Software-resetting {args.multi_core} core(s) ---")
    software_reset_test(cores=args.multi_core)

    # Poison DRAM before the model (or the DRAM benchmark) writes anything, so
    # an uninitialised read downstream is NaN rather than an earlier run's data.
    # No --dram-poison given: zero the device silently. It is a workaround for a
    # read of un-established params state, not something the user asked for, so
    # it does not narrate itself. An EXPLICIT --dram-poison is a debug request
    # and does report, including "--dram-poison zero".
    _poison = args.dram_poison if args.dram_poison is not None else "zero"
    _poison_quiet = args.dram_poison is None
    if _poison != "off":
        for _spec in _poison.split(","):
            _spec = _spec.strip()
            if not _spec:
                continue
            _pat, _, _rng = _spec.partition(":")
            if _pat not in ("ff", "zero"):
                parser.error(f"--dram-poison: bad pattern {_pat!r} in {_spec!r} "
                             f"(expected ff or zero)")
            if not _poison_quiet:
                print(f"\n--- Poisoning DRAM with 0x{'FF' if _pat == 'ff' else '00'}"
                      f"{' over ' + _rng if _rng else ''} ---")
            poison_dram(_pat, _rng or args.dram_poison_range,
                        quiet=_poison_quiet)

    # Measure aggregate accelerator-side DRAM reads before model allocation.
    # Each engine reads its OWN private buffer, barrier-synced so the reads
    # overlap. That is the number that matters for this model: the sharded
    # decoder gives every engine a private copy of its Q weight block precisely
    # so the weight streams do not contend, and this benchmark measures the same
    # access pattern. Runs before the model is built, so the low-DRAM buffers it
    # allocates are long gone by the time the private arena is used.
    # Skipped on a single engine: the benchmark is a barrier-synced overlap of
    # per-engine reads, so with nobody to overlap with the whole program is four
    # instructions and engine 0's latency counter reads back 0 -- which is a
    # divide-by-zero in multi_core_dram_speed_test, not a measurement. The .md
    # writers already treat a missing speed as "omit the line".
    dram_read_speed_mbps = None
    if args.multi_core > 1:
        from user_hw_test import multi_core_dram_speed_test
        from ue_sram import bank_bytes
        print(f"\n--- Measuring {args.multi_core}-core aggregate DRAM read speed ---")
        # 512 kB (the default, one full bank) or the live bank on a reduced-depth build.
        dram_read_speed_mbps = multi_core_dram_speed_test(
            data_size_kB=min(512, bank_bytes() // 1024),
            num_engines=args.multi_core)

    ue = Gemma4_UnifiedEngine(**engine_kwargs)
    ue.run_from_bin = args.bin_reuse
    ue.max_new_tokens = args.max_new_tokens
    if args.heartbeat is not None:
        ue.heartbeat_log = args.heartbeat or os.path.join(
            SCRIPT_DIR, f"{MODEL_NAME}_heartbeat_{args.dev}_"
                        f"{time.strftime('%Y%m%d_%H%M%S')}.log")
        ue.heartbeat_interval = args.heartbeat_interval
        ue.heartbeat_precheck = args.heartbeat_precheck
        print(f"[heartbeat] prefill programs sampled every {args.heartbeat_interval:g} s "
              f"-> {ue.heartbeat_log}")

    # ISA-only second pass. After construction so ue.VISION_ISA_BASE is known
    # (it depends on the engine count), and before compile/program load, which
    # are the only things that write this region.
    if args.dram_poison_isa:
        _isa_top = (user_dma_core.AVAILABLE_DRAM_SIZE_GB or 4) * 1024 ** 3
        print(f"\n--- Re-poisoning ISA region with "
              f"0x{'FF' if args.dram_poison_isa == 'ff' else '00'} ---")
        poison_dram(args.dram_poison_isa,
                    f"0x{ue.VISION_ISA_BASE:X}:0x{_isa_top:X}", ue=ue)
    ue._dram_read_speed_mbps = dram_read_speed_mbps

    # Prompt first — the prefill program is compiled for its exact length.
    # VLM mode (--image): run the vision encoder on the FPGA now (separate bin
    # @ VISION_ISA_BASE); it sets prefill_seq + image soft-tokens that run_prefill
    # merges. The LM prefill/decoder then compiles at LM_ISA_BASE.
    if args.audio:
        if not os.path.isfile(args.audio):
            candidate = os.path.join(
                os.path.dirname(DEFAULT_AUDIO), os.path.basename(args.audio))
            if os.path.isfile(candidate):
                args.audio = candidate
        if not os.path.isfile(args.audio):
            raise SystemExit(f"--audio: file not found: {args.audio!r}")
    if args.image and not os.path.isfile(args.image):
        _cand = os.path.join(os.path.dirname(DEFAULT_IMAGE), os.path.basename(args.image))
        if os.path.isfile(_cand):
            args.image = _cand
    _media_mode = ((args.image and args.audio) or args.frames > 1
                   or args.audio_seconds is not None
                   or args.target_prefill_tokens is not None or args.prompt_base is not None)
    if _media_mode and not args.vision_host:
        if args.image and not os.path.isfile(args.image):
            raise SystemExit(f"--image: file not found: {args.image!r}")
        print(f"[Mode] media (FPGA encoders) -- image: {args.image!r} x {args.frames if args.image else 0}, "
              f"audio: {args.audio!r} ({args.audio_seconds} s), "
              f"target prompt tokens: {args.target_prefill_tokens}")
        ue.set_prefill_seq_media(
            image_path=args.image, frames=args.frames, audio_path=args.audio,
            audio_seconds=args.audio_seconds, prompt=args.prompt,
            target_prefill_tokens=args.target_prefill_tokens, prompt_base=args.prompt_base)
    elif args.audio:
        print(f"[Mode] audio (FPGA) -- file: {args.audio!r}")
        ue.set_prefill_seq_audio(args.audio, args.prompt)
    elif args.image:
        # Resolve a bare filename (e.g. --image people.jpg) against the shipped
        # test_samples dir where the default lives; existing/absolute paths pass
        # through unchanged.
        if not os.path.isfile(args.image):
            _cand = os.path.join(os.path.dirname(DEFAULT_IMAGE), os.path.basename(args.image))
            if os.path.isfile(_cand):
                args.image = _cand
        if not os.path.isfile(args.image):
            raise SystemExit(f"--image: file not found: {args.image!r} "
                             f"(also tried {os.path.dirname(DEFAULT_IMAGE)}/)")
        _vision_device = "host" if args.vision_host else "FPGA"
        print(f"[Mode] VLM ({_vision_device} vision) -- image: {args.image!r} "
              f"prompt: {args.prompt!r}")
        ue.set_prefill_seq_vlm(
            args.image, args.prompt, profile=args.profile, vision_host=args.vision_host)
    elif args.prompt:
        print(f"[Mode] LM -- prompt: {args.prompt!r}")
        ue.set_prefill_seq(args.prompt)
    else:
        print("[Mode] LM -- default prompt")
        ue.set_prefill_seq()
    # What went in, for the TEST_RESULT "input" key (the encoders' setters record the
    # prompt they actually used; this covers the plain-LM prompt and the media paths).
    if args.prompt and not args.image and not args.audio:
        ue._report_prompt = args.prompt
    ue._report_image = os.path.abspath(args.image) if args.image else None
    ue._report_audio = os.path.abspath(args.audio) if args.audio else None

    # --profile: build the instrumented bin and print a per-phase decode
    # breakdown instead of the normal generation run.
    if args.profile:
        ue.profile_context_len = args.profile_context
        print("\n--- Compiling profile bin (per-phase checkpoints) ---")
        timer = time.perf_counter()
        ue.compile_gemma4(profile=True)
        print(f"Profile compile done in {time.perf_counter() - timer:.2f} seconds")
        ue.run_gemma4_profile()
        _summary_path = os.path.join(SCRIPT_DIR, _summary_name)
        try:
            ue.write_unified_profile_summary(_summary_path, args)
            print(f"Wrote profile summary: {_summary_path}")
        except Exception as _e:
            print(f"[warn] failed to write profile summary: {_e}")
        print(f"{MODEL_TITLE} decode profile ends.")
        return

    # gemma3-style workflow: compile (decoder + real-seq_len prefill) then run
    # (prefill + decode). See Gemma4_UnifiedEngine.compile_gemma4 / run_gemma4.
    print("\n--- Compiling ---")
    timer = time.perf_counter()
    ue.compile_gemma4()
    ue.prepare_prefill_chunks()
    print(f"Compile done in {time.perf_counter() - timer:.2f} seconds")

    (token_cnt_decoded, latency_hw_prefill, latency_hw_decoder,
     flop_rate_hw_decoder, latency_prefill, latency_decoder) = ue.run_gemma4()

    print(f"\nDecoder done in {latency_prefill + latency_decoder:.2f} seconds, "
          f"speed: {(token_cnt_decoded - len(ue.prefill_seq) + 1) / latency_decoder:.2f} tokens/s, "
          f"total {token_cnt_decoded} tokens.")
    print(f"HW counter: Latency: {(latency_hw_prefill + latency_hw_decoder) / 1e6:.2f} seconds, "
          f"decoder average Gflops: {flop_rate_hw_decoder / (token_cnt_decoded - len(ue.prefill_seq) + 1):.2f} Gflops")

    # Per-run Markdown summary, named for the full CLI config (see
    # run_summary_filename), written next to this script.
    _summary_path = args.summary or os.path.join(SCRIPT_DIR, _summary_name)
    try:
        ue.write_run_summary(_summary_path, args)
        print(f"Wrote run summary: {_summary_path}")
    except Exception as _e:
        print(f"[warn] failed to write run summary: {_e}")
    # One machine-readable line for benchmark.py (and any other driver).
    print("TEST_RESULT: " + json.dumps(ue.run_result(), ensure_ascii=False))
    print(f"{MODEL_TITLE} LM test ends.")


if __name__ == "__main__":
    main()
