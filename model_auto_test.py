#!/usr/bin/env python3
"""
Model auto-test runner.

Runs each registered model test, captures output, parses metrics, and
writes a summary to test_results.txt.

Usage:
    source myvenv/bin/activate && python model_auto_test.py
"""

import json
import os
import re
import shlex
import subprocess
import sys
import time
import zlib
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# DRAM Prewriting Tests
# ---------------------------------------------------------------------------
# When enabled, the harness DMA-writes test data across the FULL DRAM capacity
# reported by HW_INFO (4 GiB on the U50 build, 8 GiB on the U55 build, etc.)
# right before launching each model, so the model (loaded from its bin) starts
# on poisoned DRAM. A PASS then proves model setup writes every byte it reads.
# Off by default: the harness launches each model as it stands, so the times it
# reports are the model's own. Set RANDOMIZE_DRAM=1 in the env to poison first.
RANDOMIZE_DRAM   = os.environ.get("RANDOMIZE_DRAM", "0") == "1"
RANDOM_DRAM_SEED = int(os.environ.get("RANDOM_DRAM_SEED", "0"))
DMA_DEV          = os.environ.get("DMA_DEV", "xdma0")
RUN_FROM_BIN     = False   # --run-from-bin: every model replays its program image on disk


def randomize_dram(seed: int = 0, dev: str = "xdma0",
                   chunk_bytes: int = 64 * 1024 * 1024,
                   total_bytes: int | None = None) -> bool:
    """DMA-write random bf16 values across all HW-reported DRAM, then release the
    device, so the model launched next starts on poisoned DRAM.

    By default the byte count comes from HW_INFO. This matters on the 8 GiB U55
    layout: limiting poison to the historical low 4 GiB leaves the model map in
    the upper half carrying stale state. ``total_bytes`` remains injectable for
    focused tests.

    Uses random bf16 values in [-8, 8] (same method as randomize_dram.py), NOT an
    all-0xFF fill — 0xFF bytes decode to bf16 NaN, which corrupts any DRAM region
    a model's cache-load path doesn't fully rewrite (masking real bugs instead of
    just exercising the rewrite-every-byte guarantee).

    Returns True on success. On any failure it returns False; the caller must not
    run the model because that would not exercise the required poisoned-DRAM state.
    """
    try:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        import torch
        import user_dma_core
        user_dma_core.set_dma_device(dev)
        if total_bytes is None:
            # UnifiedEngine only reads HW_INFO automatically when the process has
            # not configured a clock yet. Read it explicitly here so a long-lived
            # harness and a freshly selected --dev always agree on DRAM capacity.
            user_dma_core.configure_clock_from_hardware()
            dram_gib = user_dma_core.AVAILABLE_DRAM_SIZE_GB
            if not dram_gib:
                raise RuntimeError("HW_INFO did not report a usable DRAM size")
            total_bytes = int(dram_gib) * 1024 ** 3
        if total_bytes <= 0:
            raise ValueError("total_bytes must be positive")
        ue = user_dma_core.UnifiedEngine()           # bare engine: opens device, self-tests
        gen = torch.Generator().manual_seed(seed)
        bpe = 2
        chunk_elements = chunk_bytes // bpe
        offset = 0
        while offset < total_bytes:
            n = min(chunk_bytes, total_bytes - offset)
            take = n // bpe
            data = torch.empty(take, dtype=torch.bfloat16).uniform_(-8.0, 8.0, generator=gen)
            wrote = ue.dma_write(user_dma_core.DMA_DEVICE_H2C, offset, data, take * bpe)
            if wrote != take * bpe:
                raise RuntimeError(
                    f"dma_write wrote {wrote} of {take * bpe} bytes at offset {offset:#x}"
                )
            offset += take * bpe
        print(f"[randomize_dram] wrote {total_bytes / 1024**3:.2f} GiB of random bf16 poison data to "
              f"DRAM [0x00000000..0x{total_bytes - 1:X}]", flush=True)
        del ue                                       # release (dma ops already open/close per call)
        return True
    except Exception as e:
        print(f"[randomize_dram] ERROR: could not poison DRAM ({e}); "
              f"model will not run.", flush=True)
        return False


def zero_dram(dev: str = "xdma0",
              chunk_bytes: int = 64 * 1024 * 1024) -> bool:
    """Zero the FPGA model-working DRAM range before a clean-state-only test."""
    try:
        import user_dma_core
        user_dma_core.set_dma_device(dev)
        # The whole HW-reported DRAM, like randomize_dram(): an 8 GiB board keeps
        # model state above the historical 4 GiB range too.
        user_dma_core.configure_clock_from_hardware()
        dram_gib = user_dma_core.AVAILABLE_DRAM_SIZE_GB
        ue = user_dma_core.UnifiedEngine()
        start = 0 if dram_gib else user_dma_core.DRAM_START_ADDR
        total_bytes = int(dram_gib) * 1024 ** 3 if dram_gib else 0x100000000 - start
        zeros = b"\x00" * chunk_bytes
        offset = 0
        while offset < total_bytes:
            n = min(chunk_bytes, total_bytes - offset)
            wrote = ue.dma_write(
                user_dma_core.DMA_DEVICE_H2C, start + offset, zeros[:n], n
            )
            if wrote != n:
                raise RuntimeError(
                    f"dma_write wrote {wrote} of {n} bytes at offset {start + offset:#x}"
                )
            offset += n
        print(
            f"[zero_dram] wrote {total_bytes / 1024**3:.2f} GiB of zeros to "
            f"DRAM [{start:#010x}..{start + total_bytes - 1:#011x}]",
            flush=True,
        )
        del ue
        return True
    except Exception as e:
        print(f"[zero_dram] ERROR: could not zero DRAM ({e}); model will not run.",
              flush=True)
        return False


# ---------------------------------------------------------------------------
# Test registry
# Each entry: script (relative to SCRIPT_DIR), optional prompt override,
# and a pass_check callable: (decoded_text: str) -> (passed: bool, reason: str)
# ---------------------------------------------------------------------------
def _test_result_field(text, key):
    """Pull `key` out of a `TEST_RESULT: {json}` line in the model's stdout, or None.

    Model scripts that emit this line hand the harness a structured result to check
    against instead of scraping free-form stdout. Returns None when there is no such
    line or it doesn't parse.
    """
    for line in text.splitlines():
        if line.startswith("TEST_RESULT:"):
            try:
                return json.loads(line[len("TEST_RESULT:"):].strip()).get(key)
            except (json.JSONDecodeError, AttributeError):
                return None
    return None


def _check_x_equals_2(text):
    found = bool(re.search(r"x\s*=\s*2", text))
    return found, (
        "found 'x = 2' in decoded output"
        if found
        else "did not find 'x = 2' in decoded output"
    )

def _check_math_opening(text):
    """For the entries whose decode is cut at ~32 tokens (the Qwen thinking models spend
    hundreds of tokens before the answer): pass on 'x = 2', or on a coherent opening that
    restates the question or works on it."""
    if re.search(r"x\s*=\s*2", text):
        return True, "found 'x = 2' in decoded output"
    decoded = _test_result_field(text, "decoded_text")
    if not isinstance(decoded, str) or not decoded.strip():
        decoded = _extract_decode_text(text)
    coherent, reason = _score_coherence(decoded)
    if not coherent:
        return False, reason
    plain = re.sub(r"[$\\*`]", "", decoded)
    if re.search(r"x\s*\+\s*3\s*(=|equals)\s*5", plain, re.IGNORECASE):
        return True, f"{reason}; restates the question (x + 3 = 5)"
    words = ("equation", "solve", "isolate", "subtract", "value", "algebra")
    hits = [w for w in words if re.search(rf"\b{w}", plain, re.IGNORECASE)]
    return len(hits) >= 2, (
        f"{reason}; keywords: {', '.join(hits)}" if len(hits) >= 2
        else f"coherent text but neither the question nor two of {words} in it: {decoded[:120]!r}")

def _check_nonempty(text):
    # Lenient: pass if any non-empty generation came back (didn't crash / NaN-out
    # on poisoned DRAM). Used for encoder models that don't emit LM-style answers.
    found = bool(text.strip())
    return found, ("non-empty generation produced" if found else "empty generation")

def _check_smolvlm2(text):
    decoded = _extract_decode_text(text)
    coherent, reason = _score_coherence(decoded)
    if not coherent:
        return False, reason
    car_words = ("car", "vehicle", "sports car", "corvette", "automobile")
    hits = [word for word in car_words if re.search(
        rf"\b{re.escape(word)}\b", decoded, re.IGNORECASE
    )]
    return bool(hits), (
        f"{reason}; vehicle keywords: {', '.join(hits)}"
        if hits
        else f"coherent response did not identify the vehicle: {decoded[:120]!r}"
    )

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

def _extract_decode_text(text):
    """Extract streamed generation from the supported VLM output formats."""
    formats = (
        (
            "------------------------------ DECODE START ------------------------------",
            ("\nDecode speed:", "\nStop token ", "\nDecoder done in"),
        ),
        (
            "  Generated:",
            ("\n  Decode summary:", "\nDecode summary", "\n  Decode speed"),
        ),
        (
            "--- Decode run ---",
            ("\nStop token ", "\nDecoder done in"),
        ),
        (
            "Response:",
            ("\nStop token ", "\nStopped:", "\nDecoder done in"),
        ),
    )
    for marker, stops in formats:
        if marker not in text:
            continue
        decoded = text.split(marker, 1)[1]
        stop_positions = [decoded.find(stop) for stop in stops if stop in decoded]
        if stop_positions:
            decoded = decoded[:min(stop_positions)]
        return _ANSI_RE.sub("", decoded).strip()
    return ""

def _score_coherence(decoded):
    """Heuristic coherence score over already-extracted decode text."""
    if not decoded:
        return False, "no decoded text found"
    words = re.findall(r"[A-Za-z][A-Za-z']{1,}", decoded)
    unique_words = {w.lower() for w in words if len(w) >= 3}
    longest_char_run = max((len(m.group(0)) for m in re.finditer(r"(.)\1{3,}", decoded)), default=0)
    pipe_count = decoded.count("|")
    alpha_ratio = sum(ch.isalpha() for ch in decoded) / max(1, len(decoded))
    coherent = (
        len(words) >= 8
        and len(unique_words) >= 5
        and alpha_ratio >= 0.35
        and longest_char_run <= 24
        and pipe_count <= max(3, len(decoded) // 40)
    )
    preview = decoded[:120].replace("\n", " ")
    return coherent, (
        f"coherent decoded text found: {preview!r}"
        if coherent
        else (
            "decoded text did not look coherent "
            f"(words={len(words)}, unique={len(unique_words)}, "
            f"alpha_ratio={alpha_ratio:.2f}, longest_run={longest_char_run}, "
            f"pipes={pipe_count}): {preview!r}"
        )
    )

def _check_vlm(text, model_name, keywords, minimum_hits=4):
    """Require coherent generated text and enough image-scene keyword hits."""
    decoded = _test_result_field(text, "decoded_text")
    if not isinstance(decoded, str) or not decoded.strip():
        decoded = _extract_decode_text(text)
    coherent, reason = _score_coherence(decoded)
    if not coherent:
        return False, reason

    hits = [
        kw for kw in keywords
        if re.search(rf"\b{re.escape(kw)}\b", decoded, re.IGNORECASE)
    ]
    if len(hits) < minimum_hits:
        preview = decoded[:120].replace("\n", " ")
        return False, (
            f"{model_name} VLM: only {len(hits)} scene keyword(s) {hits}; "
            f"need >={minimum_hits}; "
            f"decoded preview: {preview!r}"
        )
    return True, f"{reason}; scene keywords: {', '.join(hits)}"


GEMMA4_VLM_KEYWORDS = ("landscape", "lighting", "sun", "horizon")
QWEN_VLM_KEYWORDS = (
    "mountain", "landscape", "valley", "sky", "sun", "sunrise", "sunset",
    "light", "snow", "tree", "forest", "cliff", "rock", "river", "lake",
    "water", "horizon", "fog", "mist", "peak",
)

def _check_gemma4_e2b_vlm(text):
    return _score_coherence(_extract_decode_text(text))

def _check_gemma4_e2b_vette(text):
    decoded = _extract_decode_text(text)
    coherent, reason = _score_coherence(decoded)
    if not coherent:
        return False, reason
    vehicle_words = ("car", "vehicle", "automobile", "convertible", "corvette")
    hits = [word for word in vehicle_words if re.search(
        rf"\b{re.escape(word)}\b", decoded, re.IGNORECASE
    )]
    return bool(hits), (
        f"{reason}; vehicle keywords: {', '.join(hits)}"
        if hits
        else f"coherent response did not identify the vehicle: {decoded[:120]!r}"
    )

def _check_gemma4_e4b_vlm(text):
    # Decode is cut at 32 tokens, so only the opening sentence is there: any two
    # scene words from the wider list, not all four of GEMMA4_VLM_KEYWORDS.
    return _check_vlm(text, "E4B", QWEN_VLM_KEYWORDS, minimum_hits=2)

def _check_qwen_vlm(text, model_name="qwen"):
    # The single-engine VLM entries decode only ~32 tokens (the opening sentence),
    # so two scene words are enough.
    return _check_vlm(text, model_name, QWEN_VLM_KEYWORDS, minimum_hits=2)

def _check_locateanything(text):
    # The script prints the answer three times (live stream, "OUTPUT:", TEST_RESULT);
    # count the boxes of the final answer only.
    if "\nOUTPUT:" in text:
        text = text.rsplit("\nOUTPUT:", 1)[1].split("\n====", 1)[0].split("TEST_RESULT", 1)[0]
    n_boxes = len(re.findall(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", text))
    return n_boxes > 0, (
        f"detected {n_boxes} box(es)"
        if n_boxes > 0
        else "no boxes detected"
    )

def _check_parakeet(text):
    decoded = _test_result_field(text, "decoded_text")
    if not isinstance(decoded, str):
        return False, "missing decoded_text in TEST_RESULT"
    keywords = ("unified engine", "apex computes", "custom ml inference accelerator")
    matched = [keyword for keyword in keywords if keyword in decoded.lower()]
    if not matched:
        return False, "no expected transcription keywords found"
    if len(matched) < len(keywords):
        missing = [keyword for keyword in keywords if keyword not in matched]
        return True, (
            f"WARNING: matched {len(matched)}/{len(keywords)} transcription keywords; "
            f"missing: {', '.join(missing)}"
        )
    return True, f"all expected transcription keywords found: {decoded!r}"

def _check_qwen_omni_audio(text):
    """Check the shipped apex.wav transcription without requiring one phrasing.

    Omni may answer with a literal transcript or wrap it in a short sentence, so
    test concepts rather than an exact string. Restrict the check to generated
    text from TEST_RESULT (or a known decode marker as a compatibility fallback)
    so model/banner log lines cannot satisfy it accidentally.
    """
    decoded = _test_result_field(text, "decoded_text")
    if not isinstance(decoded, str) or not decoded.strip():
        decoded = _extract_decode_text(text)
    coherent, reason = _score_coherence(decoded)
    if not coherent:
        return False, reason

    concepts = {
        "apex": r"\bapex\b",
        "unified engine": r"\bunified\s+engine\b",
        "inference": r"\binference\b",
        "accelerator": r"\baccelerator\b",
    }
    hits = [name for name, pattern in concepts.items()
            if re.search(pattern, decoded, re.IGNORECASE)]
    if len(hits) < 2:
        return False, (
            f"coherent audio response matched only {len(hits)} expected concept(s) "
            f"{hits}; decoded preview: {decoded[:160]!r}"
        )
    return True, f"{reason}; audio concepts: {', '.join(hits)}"

def _check_qwen_omni_joint(text):
    """Require evidence that both media towers contributed to the response."""
    audio_ok, audio_reason = _check_qwen_omni_audio(text)
    image_ok, image_reason = _check_vlm(
        text, "qwen omni joint", QWEN_VLM_KEYWORDS, minimum_hits=2
    )
    return audio_ok and image_ok, f"{image_reason}; {audio_reason}"

def _check_swin(text):
    decoded = _test_result_field(text, "decoded_text")
    if not isinstance(decoded, str):
        return False, "missing decoded_text in TEST_RESULT"
    found = bool(re.search(r"\bsports?_car\b", decoded, re.IGNORECASE))
    return found, (
        f"car-class keyword found: {decoded!r}"
        if found
        else f"expected sports_car or sport_car, got: {decoded!r}"
    )

def _check_mbv2_224(text):
    # vette.jpg is a sports car — expect a car-related ImageNet label
    # Judge the label the script returned, not the whole log (which says "car" anyway).
    label = _test_result_field(text, "decoded_text")
    if not isinstance(label, str):
        return False, "missing decoded_text in TEST_RESULT"
    found = bool(re.search(r"sports.car|sport.car|racer|race.car|car", label, re.IGNORECASE))
    return found, (
        f"car-class label found: {label!r}"
        if found
        else f"unexpected label: {label!r}"
    )

def _check_yolov5s(text):
    # vette.jpg: the yolov5s_test.py wrapper re-emits the runner's TEST_RESULT whose
    # n_detections / decoded_text (comma-joined COCO labels) carry the result. Expect
    # at least one detection and a car-class label.
    n = _test_result_field(text, "n_detections")
    labels = _test_result_field(text, "decoded_text") or ""
    if n is None:
        return False, "missing n_detections in TEST_RESULT"
    if n < 1:
        return False, "no detections on vette.jpg"
    if not re.search(r"\b(car|truck)\b", labels, re.IGNORECASE):
        return False, f"{n} detection(s) but no car/truck label: {labels!r}"
    return True, f"{n} detection(s), labels: {labels!r}"

def _check_yolov5n(text):
    # people.jpg via the yolov5n_test.py wrapper: expect >=1 detection and a person label.
    n = _test_result_field(text, "n_detections")
    labels = _test_result_field(text, "decoded_text") or ""
    if n is None:
        return False, "missing n_detections in TEST_RESULT"
    if n < 1:
        return False, "no detections on people.jpg"
    if not re.search(r"\bperson\b", labels, re.IGNORECASE):
        return False, f"{n} detection(s) but no person label: {labels!r}"
    return True, f"{n} detection(s), labels: {labels!r}"

def _check_yolo26n(text):
    return _check_yolo26(text, 'yolo26n')


def _check_yolo26s(text):
    return _check_yolo26(text, 'yolo26s')


def _check_yolo26(text, model):
    if (_test_result_field(text, "model") != model
            or _test_result_field(text, "head") != "one2one"
            or _test_result_field(text, "nms") is not False):
        return False, f"missing {model} NMS-free head metadata"
    return _check_yolov5n(text)  # Same people.jpg detection smoke check.


def _check_unet(text):
    # unet_test.py runs the bin with --compare, so TEST_RESULT carries mask_agreement
    # (fraction of pixels whose argmax class matches the quantized CPU reference) and
    # logit_rmse. The runner already raises on non-finite logits.
    agreement = _test_result_field(text, "mask_agreement")
    rmse = _test_result_field(text, "logit_rmse")
    if agreement is None:
        return False, "missing mask_agreement in TEST_RESULT (runner not run with --compare?)"
    ok = agreement >= 0.90
    return ok, (f"mask agreement {agreement:.4f} vs CPU reference (logit rmse {rmse})"
                + ("" if ok else " below 0.90"))

def _check_dpdfnet_like(text, label):
    # dpdfnet_test.py / dpdfnet8khz_test.py enhance apex.wav on the FPGA and with the
    # onnxruntime CPU reference, then report snr_db_vs_cpu on the output waveforms.
    # 12 dB == relative L2 of 0.25, the default bound of dpdfnet8khz_compare.py.
    if _test_result_field(text, "frames") is None:
        return False, "missing TEST_RESULT from the FPGA runner"
    if _test_result_field(text, "finite_output") is False:
        return False, f"{label}: non-finite enhanced audio"
    err = _test_result_field(text, "ref_compare_error")
    if err:
        return False, f"{label}: {err}"
    if _test_result_field(text, "exact_match"):
        return True, f"{label}: FPGA output identical to CPU reference"
    snr = _test_result_field(text, "snr_db_vs_cpu")
    if snr is None:
        return False, f"{label}: no snr_db_vs_cpu in TEST_RESULT (run without --no-ref)"
    ok = snr >= 12.0
    return ok, f"{label}: {snr:.2f} dB vs CPU reference" + ("" if ok else " (below 12 dB)")

def _check_dpdfnet(text):
    return _check_dpdfnet_like(text, "dpdfnet 16 kHz")

def _check_dpdfnet8khz(text):
    return _check_dpdfnet_like(text, "dpdfnet 8 kHz")

def _check_bigcodec(text):
    # bigcodec_test.py round-trips apex.wav on the FPGA and the CPU (fp32). End-to-end
    # waveform SNR is dominated by codebook flips (8192-entry nearest-neighbour
    # quantizer), so it is NOT the gate: measured 2026-10-22 e2e 11.3 dB while the
    # decoder alone (CPU-decoded FPGA tokens) was 31.2 dB, PESQ-WB 4.08, STOI 0.994.
    # Gate on the three things that track the hardware: decoder-only SNR, token
    # agreement with the CPU encoder, and whole-signal cosine similarity.
    if _test_result_field(text, "tokens") is None:
        return False, "missing TEST_RESULT from the FPGA runner"
    err = _test_result_field(text, "ref_compare_error")
    if err:
        return False, f"bigcodec: {err}"
    if _test_result_field(text, "finite_output") is False:
        return False, "bigcodec: non-finite reconstructed audio"
    dec = _test_result_field(text, "decoder_snr_db_vs_cpu")
    tokens = _test_result_field(text, "token_match_fraction")
    cos = _test_result_field(text, "cosine_similarity_vs_cpu")
    e2e = _test_result_field(text, "snr_db_vs_cpu")
    if dec is None or tokens is None or cos is None:
        return False, "bigcodec: missing decoder_snr/token_match/cosine in TEST_RESULT (run without --no-ref)"
    bad = []
    if dec < 25.0:
        bad.append(f"decoder SNR {dec:.2f} dB < 25")
    if tokens < 0.75:
        bad.append(f"token match {tokens:.3f} < 0.75")
    if cos < 0.95:
        bad.append(f"cosine {cos:.4f} < 0.95")
    summary = (f"bigcodec: decoder-only {dec:.2f} dB, tokens match {tokens:.3f}, "
               f"cosine {cos:.4f} (e2e {e2e:.2f} dB) vs CPU")
    return (not bad), summary + ("" if not bad else " -- " + "; ".join(bad))

def _check_mbv2_ssd(text):
    # vette.jpg should produce >=1 detection. The model emits a TEST_RESULT line whose
    # n_detections/decoded_text carry the real result; key on that instead of the raw
    # stdout (which is hundreds of lines and never equals "(no detections)" exactly).
    n = _test_result_field(text, "n_detections")
    labels = _test_result_field(text, "decoded_text")
    if n is not None:
        return n > 0, (
            f"{n} detection(s): {labels}"
            if n > 0
            else "no detections above threshold"
        )
    # Fallback (no TEST_RESULT): look for a printed detection row like "  73.2%  car".
    found = bool(re.search(r"\d+\.\d\s*%\s+\S", text))
    return found, (
        "detection row found in output"
        if found
        else "no detections above threshold"
    )

def _check_pi05(text):
    # pi05 is a robot policy (VLA): no text output, no labels. It emits a (10,7) action
    # chunk plus a summary line "nan=False inf=False min=-0.1234 max=0.5678".
    # Pass signal: the run reached the denoise output and the chunk is finite.
    m = re.search(r"nan=(True|False)\s+inf=(True|False)\s+min=(-?[\d.]+)\s+max=(-?[\d.]+)", text)
    if not m:
        return False, "no action-chunk summary line found (run did not reach the denoise output)"
    nan, inf, lo, hi = m.group(1) == "True", m.group(2) == "True", float(m.group(3)), float(m.group(4))
    if nan or inf:
        return False, f"action chunk has nan={nan} inf={inf}"
    return True, f"finite action chunk (min={lo}, max={hi})"

def _check_verapulse(text):
    # verapulse (pulsevla) is a robot policy (VLA) like pi05: no text output, no labels.
    # It prints a denoise summary "denoise: N steps x L layers -> actions (50, 7)
    # absmax=2.7188" followed by a "=== MODEL OUTPUT [n, dof]" table. Different shape
    # from pi05's summary line, hence a separate check rather than reusing _check_pi05.
    m = re.search(r"denoise:.*actions \((\d+), (\d+)\) absmax=(nan|inf|-?[\d.]+)", text)
    if not m:
        return False, "no denoise action summary (run did not reach the action head)"
    chunk, dof, absmax = m.group(1), m.group(2), m.group(3)
    if absmax in ("nan", "inf"):
        return False, f"action chunk absmax={absmax}"
    if "=== MODEL OUTPUT" not in text:
        return False, "denoise finished but no MODEL OUTPUT table was printed"
    hi = float(absmax)
    # An all-zero chunk is finite and would pass a naive nan/inf check. It is a REAL
    # failure mode here: a stage whose output buffer was never written reads back as
    # zeros, which is what a mis-addressed shard or an unlaunched worker produces.
    if hi == 0.0:
        return False, "action chunk is all zeros (absmax=0) -- a stage wrote nothing"
    return True, f"finite action chunk ({chunk}x{dof}, absmax={hi})"


def _check_moonshine(text):
    # moonshine_test.py prints ">>> <transcript>" and, with the default per-stage SNR
    # on, "[tokens] match=<bool>  hw=N ref=M" vs the in-process CPU reference. Exact
    # token match is the pass criterion (HW-proven 2026-10-20); the transcript
    # keywords are the fallback when the match line is absent (--no-snr).
    m = re.search(r"\[tokens\] match=(True|False)\s+hw=(\d+)\s+ref=(\d+)", text)
    if m:
        if m.group(1) == "True":
            return True, f"HW tokens match CPU reference ({m.group(2)} tokens)"
        return False, f"HW tokens differ from CPU reference (hw={m.group(2)} ref={m.group(3)})"
    transcript = None
    for line in text.splitlines():
        if line.startswith(">>> "):
            transcript = line[4:].strip()
    if not transcript:
        return False, "no '>>> <transcript>' line in output"
    keywords = ("unified engine", "apex computes", "custom ml inference accelerator")
    matched = [k for k in keywords if k in transcript.lower()]
    if not matched:
        return False, f"no expected transcription keywords in {transcript!r}"
    return True, f"matched {len(matched)}/{len(keywords)} transcription keywords (no match line): {transcript!r}"


def _check_flux2(text):
    # flux2_klein_4b_test.py prints TEST_RESULT: {finite, embeds_snr_db, velocity0_snr_db,
    # latents_snr_db, image_psnr_db, ...} against the host reference run with the SAME
    # IF4/IF8 weights (flux2_klein_4b_test.quantized_reference). The gate is the STEP-0
    # LATENT SNR (x1 = x0 + dt*v0: one full 25-block DiT forward on identical inputs) plus
    # the text embedding SNR and a loose image PSNR. End-to-end latent SNR is NOT gated:
    # the 4-step schedule amplifies per-step bf16/bf19 noise (bf16 host vs diffusers
    # already drifts to 24 dB), so it only confirms the run lands on the same image.
    # (velocity0_snr_db is reported too but is dominated by bf16 storage rounding of
    # x1 - x0 when dt0 is small, so it is not a gate.) Board baseline 2026-11-03 (U50,
    # 256x256/128 tokens, all phases on FPGA): 1 engine embeds 40.8 dB, step-0 latents
    # 42.9 dB, per-step [42.9, 30.3, 19.9, 9.4] dB, image PSNR 21 dB; 8 engines embeds
    # 42.6 dB, per-step [41.5, 29.8, 20.2, 9.8] dB, image PSNR 21.5 dB.
    if _test_result_field(text, "finite") is None:
        return False, "no TEST_RESULT line (run did not reach the VAE output)"
    if not _test_result_field(text, "finite"):
        return False, "non-finite latents or image"
    steps = _test_result_field(text, "step_latents_snr_db")
    emb = _test_result_field(text, "embeds_snr_db")
    img = _test_result_field(text, "image_psnr_db")
    lat = _test_result_field(text, "latents_snr_db")
    if not steps or img is None:
        return False, "no reference comparison in TEST_RESULT (run with the host reference enabled)"
    s0 = float(steps[0])
    emb_ok = (emb is None) or emb >= 25.0 or emb == float("inf")
    ok = s0 >= 30.0 and img >= 15.0 and emb_ok
    return ok, (f"vs IF4 host reference: embeds {emb} dB, step-0 latents {s0:.1f} dB, per-step {steps} dB, "
                f"final latents {lat:.1f} dB, image PSNR {img:.1f} dB (TE {_test_result_field(text, 'te_s')}s, "
                f"DiT {_test_result_field(text, 'dit_s')}s, VAE[{_test_result_field(text, 'vae')}] {_test_result_field(text, 'vae_s')}s)"
                + ("" if ok else " -- below the gates (step-0 latents >= 30 dB, image PSNR >= 15 dB, embeds >= 25 dB)"))


def _check_alpamayo2_edge(text):
    # Alpamayo 2 Edge (driving VLA) prints TEST_RESULT: {"passed", "traj_max_err_m", "tokens",
    # "engines", "hw_s"}. "passed" is the script's own gates (vision / projector SNR, no NaN,
    # trajectory within 0.5 m of the device-equivalent reference). HW-proven at ~0.2 m.
    m = re.search(r"TEST_RESULT:(\{.*\})", text)
    if not m:
        return False, "no TEST_RESULT line (run did not reach the action expert)"
    try:
        r = json.loads(m.group(1))
    except ValueError:
        return False, "unparseable TEST_RESULT"
    err = float(r.get("traj_max_err_m", float("nan")))
    if not (err == err):
        return False, "trajectory has non-finite values"
    if not r.get("passed", False):
        return False, f"script gates failed (trajectory max err {err:.3f} m)"
    return True, f"trajectory max err {err:.3f} m, {r.get('tokens')} tokens, {r.get('hw_s')} s on {r.get('engines')} engines"


def _check_act(text):
    # ACT (LeRobot, 34M) prints a TEST_RESULT: JSON line with actions_snr_db vs the CPU
    # reference. HW-proven at ~38 dB; gate at 35 so a NaN (-inf / nan) or a scrambled
    # chunk fails while normal bf16 jitter passes.
    m = re.search(r"TEST_RESULT:(\{.*\})", text)
    if not m:
        return False, "no TEST_RESULT line (run did not reach the action head)"
    try:
        r = json.loads(m.group(1))
    except ValueError:
        return False, "unparseable TEST_RESULT"
    if "actions_snr_db" in r:                       # reference.npz present: gate on SNR
        snr = float(r["actions_snr_db"])
        if not (snr == snr) or snr < 35.0:
            return False, f"actions SNR {snr:.1f} dB < 35 dB"
        return True, f"actions SNR {snr:.1f} dB"
    # No CPU golden (self-generated weights): finite and non-zero action chunk.
    if not r.get("actions_finite", False):
        return False, "action chunk has non-finite values"
    if float(r.get("actions_absmax", 0.0)) == 0.0:
        return False, "action chunk is all zeros -- a stage wrote nothing"
    return True, f"finite action chunk (absmax={float(r['actions_absmax']):.4f})"

# Kokoro per-section SNR floors (dB), ~5 dB under the healthy run measured on the CI
# runner 2026-09-21: S1 25.9, S2 29.8 (pred_dur 25.9), S3 39.8/52.3, S4 44.1, S5a 43.1,
# S5b 33.0, S5d 18.5 (5d is a waveform SNR; its CPU-vs-CPU noise floor is ~20 dB).
# A broken run reads S1 at -12 dB, so these separate healthy from broken with margin.
_KOKORO_SNR_FLOORS = {"1": 20.0, "2": 20.0, "3": 32.0, "4": 35.0, "5": 12.0}

def _check_kokoro(text):
    # Kokoro TTS on --fpga prints "[fpga] Section N ... SNR vs CPU: X dB" lines per
    # ported section (1-5d) and finally "Wrote N.NNs of audio".
    if not re.search(r"Wrote [\d.]+s of audio", text):
        return False, "no audio written (run did not finish)"
    sections = re.findall(r"\[fpga\] Section (\d)[^\n]*?SNR[^\n]*?:\s*(-?[\d.]+|nan|inf|-inf) dB", text)
    if not sections:
        return False, "no per-section SNR lines found"
    bad = []
    for sec, val in sections:
        try:
            v = float(val)
        except ValueError:
            v = float("nan")
        floor = _KOKORO_SNR_FLOORS.get(sec, 20.0)
        if not (v == v) or v < floor:
            bad.append(f"S{sec}={val}dB(<{floor:.0f})")
    if bad:
        return False, "section SNR below floor: " + ", ".join(bad)
    lo = min(float(v) for _, v in sections)
    return True, f"{len(sections)} section SNRs ok (min {lo:.1f} dB), audio written"


# Shared algebra prompt: a single-answer math question whose correct result is
# "x = 2" (checked by _check_x_equals_2). Used for all LM/decoder models below.
MATH_PROMPT = "If x + 3 = 5, what is x?"

# Where the default-off conv ports are tested instead (see "default_off" below).
# The whole-graph ports that shard across engines (yolov5s/n, yolo26n/s, unet, bigcodec)
# are NOT default-off: they run here at the board's engine count on an 8-engine, 8 GiB
# board (the U50 nightly). On smaller boards they skip and user_hw_test.py
# conv_model_tests() remains their single-engine check.
_CONV_PORT_UHW = "user_hw_test.py conv_model_tests() runs it against its CPU reference (with FPGA cycles); use that"
_CONV_PORT_NOT = "not in user_hw_test.py conv_model_tests() yet (it runs yolov5s/n, unet, dpdfnet, dpdfnet8khz, bigcodec)"


TESTS = [
    # >>> pi05 RUNS FIRST <<< the harness stops on the first failure, so hoisting pi05
    # to the head gives a full/night run its pi05 verdict in ~2 min instead of after the
    # other 18 models. Move it back down to the vision/encoder group once it is green.
    # Robot policy (VLA): no --prompt, no text output -- emits a (10,7) action chunk from
    # its in-repo LIBERO sample frames in test_samples/ (pi05_libero_base/wrist.png --
    # named for the upstream checkpoint, not the model dir). Runs at the default
    # --engines 1 by default; the harness gives it every engine the board has.
    # pi05 reads DRAM it never writes: its --run-from-bin replay at 8 engines on U50
    # (2026-11-22, 6cc619f) ran right after moonshine and returned an all-NaN action
    # chunk from the leftovers. Until its setup is fixed the harness zeroes DRAM
    # before it, and says so loudly.
    {"name": "pi05", "script": "models/pi05/pi05_test.py", "pass_check": _check_pi05,
     "clear_dram_zero": True,
     "warning": "pi05 INITIALIZATION IS INCOMPLETE: it reads DRAM it never writes. "
                "The harness zero-fills DRAM before it; without that its --run-from-bin "
                "replay fails on NaN leftovers."},

    # The deprecated gemma3_test_IF8.py is deliberately excluded: IF8 is
    # currently not working.
    {"name": "gemma3",      "script": "models/gemma3/gemma3_test.py",                    "replay_max_engines": 1, "prompt": MATH_PROMPT, "pass_check": _check_x_equals_2, "multi_core_max": 8},
    # Gemma4 E2B FPGA vision. No --device: this script reads AXI width, clock,
    # DRAM size and engine count from HW_INFO (see resolve_engine_config).
    # The normal entry compiles fresh (every script's default) with the
    # default yosemite.jpg; the run-from-bin entry ("run_from_bin": the harness
    # passes --run-from-bin; "follows" keeps it right after its compile entry)
    # then runs on vette.jpg and must hit BOTH cached sections. It keeps the
    # default prompt deliberately: the LM cache check compares
    # prefill_flops_seq_len, so a different prompt (7 tokens vs the default's 6)
    # misses the cache, and --run-from-bin then fails. The image is
    # free to differ: it is data, not program, and always yields 256 soft
    # tokens, while the vision cache keys only on kernel + engine count.
    # All three gemma4 entries run on every engine the board has, up to 8 (the
    # tiled map's count): --multi-core min(cores, 8) via "multi_core_max", e.g.
    # 2 on the Kintex7 CI board, 8 on an Alveo. On one engine E4B picks its wide
    # single-engine map by itself (context 2048). Decode is capped at 32
    # tokens: the checks only need a coherent opening with the scene words, and
    # an 8192-token context would otherwise let a description run for ~20 min
    # on Kintex.
    {"name": "gemma4_e2b", "script": "models/gemma4_e2b/gemma4_e2b_test.py", "pass_check": _check_gemma4_e2b_vlm, "extra_args": ["--image", "--max-new-tokens", "32"], "mode": "VLM", "image": "test_samples/yosemite.jpg", "prompt_desc": "Describe this image in detail. (default)", "no_device": True, "multi_core_max": 8},
    {"name": "gemma4_e2b_run_from_bin", "follows": "gemma4_e2b", "script": "models/gemma4_e2b/gemma4_e2b_test.py", "pass_check": _check_gemma4_e2b_vette, "run_from_bin": True, "extra_args": ["--image", "test_samples/vette.jpg", "--max-new-tokens", "32"], "mode": "VLM/bin reuse", "image": "test_samples/vette.jpg", "prompt_desc": "Describe this image in detail. (default)", "no_device": True, "multi_core_max": 8},
    {"name": "gemma4_e4b",  "script": "models/gemma4_e4b/gemma4_e4b_test.py",           "pass_check": _check_gemma4_e4b_vlm, "extra_args": ["--image", "--max-new-tokens", "32"], "mode": "VLM", "image": "test_samples/yosemite.jpg", "prompt_desc": "Describe this image in detail. (default)", "no_device": True, "multi_core_max": 8},
    {"name": "gemma4_e4b_run_from_bin", "follows": "gemma4_e4b", "script": "models/gemma4_e4b/gemma4_e4b_test.py", "pass_check": _check_gemma4_e2b_vette, "run_from_bin": True, "extra_args": ["--image", "test_samples/vette.jpg", "--max-new-tokens", "32"], "mode": "VLM/bin reuse", "image": "test_samples/vette.jpg", "prompt_desc": "Describe this image in detail. (default)", "no_device": True, "multi_core_max": 8},
    {"name": "llama3.2_1b", "script": "models/llama3.2_1b/llama3.2_1b_test.py",  "replay_max_engines": 1, "prompt": MATH_PROMPT, "pass_check": _check_x_equals_2, "multi_core_max": 8},
    {"name": "llama3.2_3b", "script": "models/llama3.2_3b/llama3.2_3b_test.py", "replay_max_engines": 1, "prompt": MATH_PROMPT, "pass_check": _check_x_equals_2},
    {"name": "qwen3_0.6b",  "script": "models/qwen3_0.6b/qwen3_0.6b_test.py",    "replay_max_engines": 1, "prompt": MATH_PROMPT, "pass_check": _check_math_opening, "extra_args": ["--max-new-tokens", "32"], "multi_core_max": 8,
     "multi_engine_warning": "qwen3_0.6b PREFILL RUNS ON ONE ENGINE: only decode is sharded, so --multi-core N speeds up decode alone (2 engines on kintex7: prefill 1.00x, decode 1.44x)."},
    # qwen3_1.7b / qwen3_4b run at the board's engine count (--engines): prefill rows and
    # decode columns sharded; above one engine they write no program image.
    {"name": "qwen3_1.7b",  "script": "models/qwen3_1.7b/qwen3_1.7b_test.py",   "program_image_max_engines": 1, "prompt": MATH_PROMPT, "pass_check": _check_math_opening, "extra_args": ["--max-new-tokens", "32"]},
    {"name": "qwen3_4b",    "script": "models/qwen3_4b/qwen3_4b_test.py",       "program_image_max_engines": 1, "prompt": MATH_PROMPT, "pass_check": _check_math_opening, "extra_args": ["--max-new-tokens", "32"]},
    {"name": "qwen3.5_2b",  "script": "models/qwen3.5_2b/qwen3.5_2b_test.py",   "program_image_max_engines": 1, "prompt": MATH_PROMPT, "pass_check": _check_math_opening, "extra_args": ["--max-new-tokens", "32"], "multi_core_max": 8,
     "multi_engine_warning": "qwen3.5_2b PREFILL IS SINGLE-ENGINE: only decode counts as multi-engine (2 engines on kintex7: prefill 1.06x, decode ~1.07x, 0.8 tok/s)."},
    # qwen3.5_2b VLM: FPGA vision encoder (--vision-enable defaults to on-FPGA vision)
    # on yosemite.jpg; gemma4-style criteria (coherent decode + scene keywords).
    # Single-engine only: the script refuses --multi-core > 1 with vision on
    # ("multicore currently supports text-only generation"); the text entry above
    # covers the same script on several engines.
    {"name": "qwen3.5_2b_vlm", "script": "models/qwen3.5_2b/qwen3.5_2b_test.py",        "max_engines": 1, "pass_check": _check_qwen_vlm, "extra_args": ["--vision-enable", "--vision-on-hardware", "--max-new-tokens", "32"], "mode": "VLM", "image": "test_samples/yosemite.jpg", "prompt_desc": "Describe what you see in this image. (default)"},
    {"name": "qwen2.5_vl_3b", "script": "models/qwen2.5_vl_3b/qwen2.5_vl_3b_test.py", "no_program_cache": True, "pass_check": _check_qwen_vlm, "extra_args": ["--image", "--max-new-tokens", "32"], "mode": "VLM", "image": "test_samples/yosemite.jpg", "prompt_desc": "Describe the picture in details. (default)", "no_device": True, "multi_core_max": 8},

    # Qwen2.5-Omni-7B Thinker-only modes. The model requires the 8 GiB Alveo U55
    # eight-engine layout; unlike scripts that expose --engines, --multi-core is
    # not auto-populated by this harness.
    {"name": "qwen2.5_omni_7b", "script": "models/qwen2.5_omni_7b/qwen2.5_omni_7b_test.py", "prompt": MATH_PROMPT, "pass_check": _check_x_equals_2, "extra_args": ["--multi-core", "8"], "mode": "LM/Thinker (8 engines)", "no_device": True, "minimum_engines": 8, "required_dram_gib": 8, "self_resets": True},
    {"name": "qwen2.5_omni_7b_vlm", "script": "models/qwen2.5_omni_7b/qwen2.5_omni_7b_test.py", "pass_check": _check_qwen_vlm, "extra_args": ["--image", "--multi-core", "8"], "mode": "VLM/Thinker (8 engines)", "image": "test_samples/yosemite.jpg", "prompt_desc": "Describe the picture in detail. (default)", "no_device": True, "minimum_engines": 8, "required_dram_gib": 8, "self_resets": True},
    {"name": "qwen2.5_omni_7b_audio", "script": "models/qwen2.5_omni_7b/qwen2.5_omni_7b_test.py", "prompt": "Transcribe the speech exactly.", "pass_check": _check_qwen_omni_audio, "extra_args": ["--audio", "test_samples/apex.wav", "--multi-core", "8"], "mode": "Audio/Thinker (8 engines)", "audio": "test_samples/apex.wav", "no_device": True, "minimum_engines": 8, "required_dram_gib": 8, "self_resets": True},
    {"name": "qwen2.5_omni_7b_joint", "script": "models/qwen2.5_omni_7b/qwen2.5_omni_7b_test.py", "pass_check": _check_qwen_omni_joint, "extra_args": ["--image", "--audio", "test_samples/apex.wav", "--multi-core", "8"], "mode": "Image+audio/Thinker (8 engines)", "image": "test_samples/yosemite.jpg", "audio": "test_samples/apex.wav", "prompt_desc": "First transcribe the audio. Then briefly describe the image. (default)", "no_device": True, "minimum_engines": 8, "required_dram_gib": 8, "self_resets": True},

    # SmolVLM2 has a read-before-write defect and depends on clean, zero-filled
    # DRAM. Rather than special-casing it in the harness, SmolVLM2 is poisoned
    # before its run like every other model; smolvlm2_test.py zeroes DRAM itself
    # at startup (ue.zero_dram()) before loading weights. Remove that self-zero
    # once the read-before-write gap is fixed.
    {"name": "smolvlm2", "script": "models/smolvlm2/smolvlm2_test.py", "pass_check": _check_smolvlm2, "mode": "VLM", "image": "test_samples/vette.jpg", "prompt_desc": "Describe this image. (default)",
     "warning": "smolvlm2 INITIALIZATION IS INCOMPLETE: it reads DRAM it never writes. "
                "Its own script zero-fills DRAM (ue.zero_dram()) before loading weights; "
                "without that it fails on NaN leftovers."},
    # TODO: SMOLVLM2 LM PATH IS BUGGY — restore the smolvlm2_lm auto-test only after it is fixed.

    # Vision / detection models: no --prompt; emit detections / class labels parsed
    # from stdout.
    # locateanything_3b reads DRAM it never writes: on the NaN the preceding model left
    # behind it decoded only '!' and found no boxes (2026-11-21 single-engine pass at
    # 132af58); on zeroed DRAM it passes. Until its setup is fixed the harness zeroes
    # DRAM before it, and says so loudly.
    # Runs at the board's engine count (--engines); above one engine it writes no
    # program image (worker programs are not in programs.bin).
    {"name": "locateanything_3b", "script": "models/locateanything_3b/locateanything_3b_test.py",            "program_image_max_engines": 1, "pass_check": _check_locateanything,
     "clear_dram_zero": True,
     "warning": "locateanything_3b INITIALIZATION IS INCOMPLETE: it reads DRAM it never writes. "
                "The harness zero-fills DRAM before it; without that it fails on NaN leftovers."},
    {"name": "mobilenetv2_224",   "script": "models/mobilenetv2/mobilenetv2_224_test.py",                    "program_image_max_engines": 1, "pass_check": _check_mbv2_224},
    {"name": "mobilenetv2_ssd",   "script": "models/mobilenetv2/mobilenetv2_ssd_fpnlite_640_test.py",        "program_image_max_engines": 1, "pass_check": _check_mbv2_ssd},

    # Encoder models take no --prompt and emit non-LM output (ASR transcription /
    # segmentation).
    # parakeet reads DRAM it never writes: on NaN left behind (all-0xFF fill, or the
    # data mobilesam leaves) it decodes 640 garbage tokens; on zeros, random bf16 or its
    # own previous run it is fine. Until its setup is fixed the harness zeroes DRAM
    # before it, and says so loudly.
    # Runs at the run's engine count (--engines): stem + encoder sharded, TDT decoder on engine 0.
    {"name": "parakeet",  "script": "models/parakeet/parakeet_test.py",        "pass_check": _check_parakeet,
     "clear_dram_zero": True,
     "warning": "parakeet INITIALIZATION IS INCOMPLETE: it reads DRAM it never writes. "
                "The harness zero-fills DRAM before it; without that it fails on NaN leftovers."},
    # moonshine (ASR, 61M enc-dec on raw PCM): transcribes test_samples/apex.wav and
    # compares HW tokens against its CPU reference. Pass 1 compiles (~85 s) and freezes
    # moonshine_bin/{params,programs}.bin; pass 2 replays the image automatically when
    # the signature matches. Runs at the run's engine count (--engines); the sharded
    # stem/encoder was first HW-checked on 2 engines on 2026-11-21.
    {"name": "moonshine", "script": "models/moonshine/moonshine_test.py",      "pass_check": _check_moonshine},
    {"name": "mobilesam", "script": "models/mobilesam/mobilesam_test.py",      "program_image_max_engines": 1, "pass_check": _check_nonempty,
     "warning": "mobilesam LEAVES NaN / inf IN DRAM (measured on a zeroed 8 GiB board: 21,248 NaN "
                "elements at 0xE0000000.., 785,713 inf at 0x80000000.. and 0xD8000000..): a model "
                "that reads uninitialised DRAM after it (parakeet) breaks."},
    {"name": "swin",      "script": "models/swin/swin_test.py",                        "program_image_max_engines": 1, "pass_check": _check_swin},

    # verapulse (pulsevla): SmolVLA-derived robot policy. No --prompt and no text output
    # -- vision -> prefix -> denoise, emitting a [50, 32] action chunk of which the first
    # 10x7 is executed. Runs at the board's core count (see _device_max_engines), and the
    # bins are keyed per engine configuration, so pass 1 compiles + dumps and a later pass
    # on the same runner loads them.
    {"name": "verapulse", "script": "models/verapulse/verapulse_test.py",                "pass_check": _check_verapulse},

    # act (LeRobot ACT): 2 cams + 7-dof -> [chunk, 14] actions, SNR vs CPU reference.
    # --engines is added by the harness generically. Caches params/programs in act_bin/.
    {"name": "act",     "script": "models/act/act_test.py",         "pass_check": _check_act},
    # alpamayo2_edge (NVIDIA Alpamayo 2 Edge, driving VLA): 22 camera frames -> SigLIP2 vision
    # -> 4-bit LM prefill + decode -> flow-matching action expert -> 6.4 s trajectory, checked
    # against the device-equivalent host reference. Needs the 8-engine / 8 GiB layout; about
    # 80 s on the board per pass and no program bin yet, so every pass compiles.
    {"name": "alpamayo2_edge", "script": "models/alpamayo2_edge/alpamayo2_edge_test.py", "no_program_cache": True, "pass_check": _check_alpamayo2_edge,
     "mode": "VLA (8 engines)", "no_device": True, "minimum_engines": 8, "required_dram_gib": 8},
    # kokoro (TTS): --fpga runs the ported sections on hardware with per-section SNR
    # bisects vs the CPU reference (on by default) and writes a wav. Bins cached in
    # kokoro_bin/ (frozen instruction image), reused on the next pass.
    {"name": "kokoro",  "script": "models/kokoro/kokoro_test.py",   "max_engines": 1, "pass_check": _check_kokoro, "extra_args": ["--fpga"]},

    # FLUX.2 [klein] 4B text-to-image: Qwen3-4B text encoder + 25-block DiT (4 Euler
    # steps, one statically unrolled program per engine) on the standard image, VAE
    # decoder through the conv drivers (convs sharded across engines). The harness adds
    # --engines <cores>: on the 8-engine U50 the CI geometry (256x256, 128 text tokens) is
    # 2.6 s TE + 34 s DiT + ~10 s VAE (270 s DiT on one engine); --max-seq-len auto pads
    # the prompt only to the next multiple of 64 (256x256 then takes ~40 s in total). Bins (params_te/params_dit/vae_weights/programs) are cached in
    # flux2_klein_4b_bin/ and reused on pass 2 (the program signature covers geometry,
    # engine count and the compiler source). The first entry decodes the VAE on the host
    # (standard image); the second runs all three phases on the FPGA, VAE convs included.
    {"name": "flux2_klein_4b", "script": "models/flux2_klein_4b/flux2_klein_4b_test.py", "pass_check": _check_flux2,
     "extra_args": ["--height", "256", "--width", "256", "--max-seq-len", "128", "--vae", "host"],
     "mode": "T2I (TE+DiT on FPGA, VAE host)", "prompt_desc": "A photo of a red sports car on a mountain road at sunset (default)"},
    {"name": "flux2_klein_4b_vae", "script": "models/flux2_klein_4b/flux2_klein_4b_test.py", "pass_check": _check_flux2,
     "extra_args": ["--height", "256", "--width", "256", "--max-seq-len", "128", "--vae", "fpga"],
     "mode": "T2I (all phases on FPGA)", "prompt_desc": "A photo of a red sports car on a mountain road at sunset (default)"},

    # --- Andromeda conv/audio ports (synced from pcie_utils) ---------------------
    # These run a precompiled single-bin image through native CONV2D/MAXPOOL opcodes.
    # Each <model>_test.py wrapper compiles the bin on pass 1 and reuses it on pass 2.
    # Not run by default: these ports are tested board-side by user_hw_test.py
    # (conv_model_tests(): FPGA vs CPU reference, FPGA cycles). The entries stay as
    # an interface; name one with --only, or set UE_RUN_CONV_MODELS=1, to run it here.
    # flux2_klein_4b_vae above stays in the default run.
    {"name": "yolov5s", "script": "models/yolov5s/yolov5s_test.py", "pass_check": _check_yolov5s, "image": "test_samples/vette.jpg", "minimum_engines": 8, "required_dram_gib": 8},
    {"name": "yolov5n", "script": "models/yolov5n/yolov5n_test.py", "pass_check": _check_yolov5n, "image": "test_samples/people.jpg", "minimum_engines": 8, "required_dram_gib": 8},
    {"name": "yolo26n", "script": "models/yolo26n/yolo26n_test.py", "pass_check": _check_yolo26n, "image": "test_samples/people.jpg", "minimum_engines": 8, "required_dram_gib": 8},
    {"name": "yolo26s", "script": "models/yolo26s/yolo26s_test.py", "pass_check": _check_yolo26s, "image": "test_samples/people.jpg", "minimum_engines": 8, "required_dram_gib": 8},
    {"name": "unet",    "script": "models/unet/unet_test.py",       "pass_check": _check_unet,    "image": "test_samples/vette.jpg",  "minimum_engines": 8, "required_dram_gib": 8},
    {"name": "dpdfnet", "script": "models/dpdfnet/dpdfnet_test.py", "pass_check": _check_dpdfnet, "audio": "test_samples/apex.wav",   "default_off": _CONV_PORT_UHW},
    {"name": "dpdfnet8khz", "script": "models/dpdfnet8khz/dpdfnet8khz_test.py", "pass_check": _check_dpdfnet8khz, "audio": "test_samples/apex.wav", "default_off": _CONV_PORT_UHW},
    {"name": "bigcodec", "script": "models/bigcodec/bigcodec_test.py", "pass_check": _check_bigcodec, "audio": "test_samples/apex.wav", "minimum_engines": 8, "required_dram_gib": 8},

]


# ---------------------------------------------------------------------------
# Device reset
# ---------------------------------------------------------------------------

def reset_device(dev: str = "xdma0") -> None:
    """Initialize the FPGA once before the suite: instantiate the engine and
    software-reset it. (Optional zero-fill DRAM with 0x00 is left commented —
    0xff would be NaN in bf16; 0x00 is a safe 0.0 — enable if cross-model
    contamination resurfaces.) Runs in this orchestrator process, not during a
    model's own device access.
    """
    try:
        import user_dma_core
        ue = user_dma_core.UnifiedEngine(device_name=dev)
        ue.software_reset()
        # ue.clear_dram(fill_byte=0x00)
    except Exception as e:
        print(f"[reset_device] WARNING: reset failed: {e}", flush=True)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

_CI_MAX_ENGINES = "unset"          # sentinel: not probed yet (None means "unknown")
_CI_CAPACITY = "unset"             # (device, engines, dram_gib), or None


def _device_capacity(dev: str):
    """Return the selected board's HW_INFO engine/DRAM tuple, if readable."""
    global _CI_CAPACITY
    if _CI_CAPACITY is None:
        return None, None
    if _CI_CAPACITY != "unset" and _CI_CAPACITY is not None:
        cached_dev, cores, dram_gib = _CI_CAPACITY
        if cached_dev == dev:
            return cores, dram_gib
    try:
        import user_dma_core
        user_dma_core.set_dma_device(dev)
        user_dma_core.configure_clock_from_hardware()
        cores = user_dma_core.ANDROMEDA_CORE_COUNT
        dram_gib = user_dma_core.AVAILABLE_DRAM_SIZE_GB
        _CI_CAPACITY = (dev, cores, dram_gib)
        # Offline compiles (precompiled conv models, bin builders) run in model
        # subprocesses that never read the board: give them the activation-SRAM
        # depth the driver uses (HW_INFO, or a smaller ANDROMEDA_SRAM_SIZE limit),
        # as andromeda's CI does (select_engine_geometry.sh). Full depth exports nothing.
        size_code = user_dma_core.engine_config.active_sram_size_code()
        if size_code:
            size = user_dma_core.engine_config.SRAM_SIZES[size_code]
            if os.environ.get("ANDROMEDA_SRAM_SIZE", "").lower() != size:
                os.environ["ANDROMEDA_SRAM_SIZE"] = size
                print(f"[ci] activation SRAM: {size} ({user_dma_core.URAM_ROWS} rows per bank) "
                      f"from {dev}; ANDROMEDA_SRAM_SIZE={size} for every model")
        return cores, dram_gib
    except Exception as exc:
        print(f"[ci] could not read board capacity ({exc!r}); "
              "model entry points will validate their own requirements")
        _CI_CAPACITY = None
        return None, None


def _device_max_engines():
    """How many engines THIS board has, from the HW_INFO register. None if unknown.

    CI should exercise the configuration the accelerator actually ships in, not the
    single-engine fallback: every multi-engine model clamps its own per-stage ceiling
    against this number anyway (a barrier addressed at an engine the fabric does not have
    spins forever -- FLAG_CHECK has no timeout), so handing it the board's core count is
    the same as asking each model for "as many as this device supports".

    UE_CI_ENGINES overrides it, for a runner that wants to pin a count (or set 1 to get
    the old single-engine behaviour back without editing the registry).
    """
    global _CI_MAX_ENGINES
    if _CI_MAX_ENGINES != "unset":
        return _CI_MAX_ENGINES
    override = os.environ.get("UE_CI_ENGINES")
    if override:
        try:
            _CI_MAX_ENGINES = max(1, int(override))
            print(f"[ci] engine count pinned to {_CI_MAX_ENGINES} (--engines / UE_CI_ENGINES)")
            return _CI_MAX_ENGINES
        except ValueError:
            print(f"[ci] ignoring non-integer UE_CI_ENGINES={override!r}")
    try:
        import user_dma_core
        if getattr(user_dma_core, "ANDROMEDA_CORE_COUNT", None) is None:
            user_dma_core.configure_clock_from_hardware()
        _CI_MAX_ENGINES = user_dma_core.ANDROMEDA_CORE_COUNT
    except Exception as exc:
        # No device, no driver, or a bitstream without HW_INFO: fall back to each
        # model's own default rather than failing the run for a reporting detail.
        print(f"[ci] could not read the board core count ({exc!r}); "
              f"models keep their default engine count")
        _CI_MAX_ENGINES = None
    if _CI_MAX_ENGINES:
        print(f"[ci] board reports {_CI_MAX_ENGINES} core(s); "
              f"multi-engine models will run with --engines {_CI_MAX_ENGINES}")
    return _CI_MAX_ENGINES


def _script_supports_flag(script_path: str, flag: str) -> bool:
    """True when the model script declares `flag` in its own argparse.

    Not every entry point accepts --dev / --device yet, and argparse hard-fails
    on unknown flags, so the harness forwards a flag only after sniffing the script source for the quoted
    literal ('--dev' won't false-match '--device' because the closing quote is
    part of the pattern).
    """
    try:
        with open(script_path, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
    except OSError:
        return False
    return f"'{flag}'" in src or f'"{flag}"' in src


def run_test(test: dict, verbose: bool = False,
             dev: str = None, device: str = None) -> dict:
    """Run one model test as a subprocess.

    verbose=True  — stream the model's stdout live, as it prints (tee to console).
    verbose=False — show only the banner + verdict; the model's own run log is
                    captured for parsing but not echoed.
    dev / device  — DMA device name / FPGA board profile, forwarded as --dev /
                    --device to model scripts that declare the flag (see
                    _script_supports_flag). None means don't forward.
    """
    _t_harness = time.perf_counter()
    rel_script = test["script"]
    script = os.path.join(SCRIPT_DIR, rel_script)
    # -u: force the child's stdout unbuffered so verbose mode streams live
    # instead of arriving in big blocks (its stdout is a pipe, not a TTY).
    cmd = [sys.executable, "-u", script]
    if test.get("prompt"):
        cmd += ["--prompt", test["prompt"]]
    cmd += test.get("extra_args", [])
    # Max engines, for every script that takes --engines. Generic rather than a
    # per-entry opt-in so a model added later is covered the day its entry lands; an
    # explicit --engines in extra_args still wins, for a case that must pin its own count.
    if "--engines" not in cmd and _script_supports_flag(script, "--engines"):
        _ne = _device_max_engines()
        # Unpinned (--engines max): a single-engine-only entry falls back to its
        # max_engines, passed explicitly so a script defaulting higher still obeys it.
        _fallback = (test.get("max_engines") is not None and not os.environ.get("UE_CI_ENGINES")
                     and _ne and _ne > test["max_engines"])
        if _fallback:
            _ne = test["max_engines"]
        # A pinned count (UE_CI_ENGINES) is passed even when it is 1: a script whose own
        # default is several engines (act: 2) would otherwise ignore a single-engine pass.
        if _ne and (_ne > 1 or os.environ.get("UE_CI_ENGINES") or _fallback):
            cmd += ["--engines", str(_ne)]
            # smolvlm2 shards decode only with its own --decode-engines (default 1):
            # without it a multi-engine run leaves decode on one engine.
            if (_ne > 1 and "--decode-engines" not in cmd
                    and _script_supports_flag(script, "--decode-engines")):
                cmd += ["--decode-engines", str(_ne)]
    # --multi-core at the board's engine count, capped by the entry's
    # "multi_core_max" (gemma4: 8, its tiled map's engine count), for entries
    # that opt in and do not pin --multi-core themselves. UE_CI_ENGINES still
    # overrides the board count.
    _mc_cap = test.get("multi_core_max")
    if _mc_cap and "--multi-core" not in cmd:
        _override = os.environ.get("UE_CI_ENGINES")
        _cores = (int(_override) if _override and _override.isdigit()
                  else _device_capacity(dev or DMA_DEV)[0])
        if _cores and _cores > 1:
            cmd += ["--multi-core", str(min(int(_cores), int(_mc_cap)))]
    # Program image: every script compiles it by default. A run_from_bin entry (or a
    # --run-from-bin run) passes --run-from-bin, and the script replays the image on
    # disk. --run-from-bin never falls back to compiling: where it is impossible the
    # entry FAILS without running. Per entry:
    #   "no_program_cache": the script keeps no image at all;
    #   "program_image_max_engines": N: above N engines it writes no image;
    #   "replay_max_engines": N: above N engines it writes an image but cannot
    #       replay it (worker programs are not in the image).
    # Without --run-from-bin these entries compile as usual; the first two then
    # skip the image check (no image is written).
    _run_ne = 1
    for _flag in ("--multi-core", "--engines"):
        if _flag in cmd[:-1] and cmd[cmd.index(_flag) + 1].isdigit():
            _run_ne = max(_run_ne, int(cmd[cmd.index(_flag) + 1]))
    _image_cap = test.get("program_image_max_engines")
    _replay_cap = test.get("replay_max_engines")
    _image_note = None      # set: no image this run, so nothing to check
    _no_replay = None       # set: --run-from-bin is impossible for this run
    if test.get("no_program_cache"):
        _image_note = "the script keeps no program image"
    elif _image_cap is not None and _run_ne > _image_cap:
        _image_note = f"no program image at {_run_ne} engines (written up to {_image_cap})"
    elif _replay_cap is not None and _run_ne > _replay_cap:
        _no_replay = (f"no replay at {_run_ne} engines (up to {_replay_cap}): "
                      "worker programs are not in the image")
    elif not _script_supports_flag(script, "--run-from-bin"):
        _no_replay = "script has no --run-from-bin"
    _no_replay = _no_replay or _image_note
    _want_bin = bool(test.get("run_from_bin") or RUN_FROM_BIN)
    _from_bin = _want_bin and _no_replay is None
    _mode_note = _image_note
    if _from_bin:
        cmd.append("--run-from-bin")
    unsupported = []
    for flag, value in (("--dev", dev), ("--device", device)):
        if value is None:
            continue
        if flag == "--device" and test.get("no_device"):
            # Deliberate: this script takes AXI width, clock, DRAM size and
            # engine count from HW_INFO and has no board profile to select.
            # Not a gap, so it is not reported as unsupported.
            continue
        if _script_supports_flag(script, flag):
            cmd += [flag, value]
        else:
            unsupported.append(f"{flag} {value}")

    print(f"\n{'='*60}")
    print(f"Running test : {test['name']}")
    print(f"Script       : {rel_script}")
    display_cmd = [os.path.basename(sys.executable), "-u", rel_script] + cmd[3:]
    print(f"Command      : {shlex.join(display_cmd)}")
    if test.get("warning"):
        print(f"!!! WARNING  : {test['warning']}")
    _mew_active = None
    if test.get("multi_engine_warning"):
        _p = os.environ.get("UE_CI_ENGINES")
        _run_ne = int(_p) if _p and _p.isdigit() else _device_capacity(dev or DMA_DEV)[0]
        if _run_ne and int(_run_ne) > 1:
            _mew_active = test["multi_engine_warning"]
            print(f"!!! WARNING  : {_mew_active}")
    if test.get("mode"):
        print(f"Mode         : {test['mode']}")
    print("Execution    : FPGA")
    if test.get("image"):
        print(f"Image        : {test['image']}")
    if test.get("audio"):
        print(f"Audio        : {test['audio']}")
    if test.get("prompt_desc"):
        print(f"Prompt       : {test['prompt_desc']}")
    if unsupported:
        print(f"Note         : script does not accept {', '.join(unsupported)} — not forwarded")
    if _want_bin and not _from_bin:
        print(f"Program image: --run-from-bin NOT SUPPORTED ({_no_replay})")
    else:
        print(f"Program image: {'run from bin (--run-from-bin)' if _from_bin else 'compile'}"
              + (f" ({_mode_note})" if _mode_note else ""))
    if test.get("prompt") and not test.get("prompt_desc"):
        print(f"Prompt       : {test['prompt']}")
    print(f"{'='*60}\n", flush=True)

    required_engines = test.get("required_engines")
    minimum_engines = test.get("minimum_engines")
    required_dram_gib = test.get("required_dram_gib")
    if (required_engines is not None or minimum_engines is not None
            or required_dram_gib is not None):
        actual_engines, actual_dram_gib = _device_capacity(dev or DMA_DEV)
        mismatch = (
            actual_engines is not None
            and required_engines is not None
            and actual_engines != required_engines
        ) or (
            actual_engines is not None
            and minimum_engines is not None
            and actual_engines < minimum_engines
        ) or (
            actual_dram_gib is not None
            and required_dram_gib is not None
            and actual_dram_gib != required_dram_gib
        )
        if mismatch:
            engine_requirement = (
                str(required_engines) if required_engines is not None
                else f">={minimum_engines}"
            )
            reason = (
                f"requires {engine_requirement} engines/{required_dram_gib} GiB; "
                f"HW_INFO reports {actual_engines} engines/{actual_dram_gib} GiB"
            )
            print(f"SKIP         : {reason}\n", flush=True)
            result = _parse_output(test, "", 0, 0.0)
            result.update(passed=True, skipped=True, pass_reason=reason)
            return result

    # A pinned single-engine pass (UE_CI_ENGINES below the entry's need) skips the
    # entries that only run multi-engine: the ones with "minimum_engines", and the
    # ones whose script picks several engines by default ("multi_engine_default").
    _pinned = os.environ.get("UE_CI_ENGINES")
    _needed = minimum_engines or required_engines or (2 if test.get("multi_engine_default") else None)
    if _pinned and _pinned.isdigit() and _needed and max(1, int(_pinned)) < _needed:
        reason = f"runs on >={_needed} engines; --engines {_pinned} selects fewer"
        print(f"SKIP         : {reason}\n", flush=True)
        result = _parse_output(test, "", 0, 0.0)
        result.update(passed=True, skipped=True, pass_reason=reason)
        return result

    # "max_engines": the script has no multi-engine path. A pinned run above that
    # (--engines N) is a multi-engine test, so the entry is skipped there; its
    # single-engine result comes from --engines 1. An unpinned run (--engines max, the
    # CI default) falls back: the entry runs on max_engines engines instead.
    _max_ne = test.get("max_engines")
    _engine_fallback = None
    if _max_ne is not None:
        if not (_pinned and _pinned.isdigit()):
            _cores = _device_capacity(dev or DMA_DEV)[0]
            if _cores and int(_cores) > _max_ne:
                _engine_fallback = (f"single-engine model: runs on {_max_ne} engine(s) of the "
                                    f"board's {_cores} (--engines max fallback)")
                print(f"FALLBACK     : {_engine_fallback}", flush=True)
        elif int(_pinned) > _max_ne:
            _run_ne = int(_pinned)
            reason = (f"single-engine model (no multi-engine path in the script); this run "
                      f"uses {_run_ne} engines. Covered by --engines 1")
            print(f"SKIP         : {reason}\n", flush=True)
            result = _parse_output(test, "", 0, 0.0)
            result.update(passed=True, skipped=True, pass_reason=reason)
            return result

    if (test.get("default_off") and not test.get("_requested")
            and os.environ.get("UE_RUN_CONV_MODELS") != "1"):
        reason = (f"not run by default: {test['default_off']}. "
                  "To run it here: --only " + test["name"] + " or UE_RUN_CONV_MODELS=1")
        print(f"SKIP         : {reason}\n", flush=True)
        result = _parse_output(test, "", 0, 0.0)
        result.update(passed=True, skipped=True, pass_reason=reason)
        return result

    # After the skips (a skipped entry stays skipped), before any DRAM work.
    if _want_bin and not _from_bin:
        reason = f"--run-from-bin not supported: {_no_replay}; model was not run"
        print(f"ERROR        : {reason}\n", flush=True)
        result = _parse_output(test, "", 1, 0.0)
        result["pass_reason"] = reason
        return result

    # Check immediately before poisoning. Model worktrees are sometimes updated
    # while a long suite is running; do not spend time writing all device DRAM when the
    # subprocess entry point is no longer present.
    if not os.path.isfile(script):
        result = _parse_output(test, "", 1, 0.0)
        result["pass_reason"] = f"model script not found: {rel_script}"
        return result

    # Per-test escape hatch: a test may set clear_dram_zero to start from zero
    # (for a model with a known read-before-write defect that cannot self-zero).
    # pi05, parakeet and locateanything_3b use it; SmolVLM2 zeroes DRAM inside its own script.
    if test.get("clear_dram_zero"):
        print(f"[zero_dram] {test['name']} requested clean DRAM; "
              "zeroing before run ...", flush=True)
        clear_start = time.perf_counter()
        cleared = zero_dram(dev=DMA_DEV)
        clear_elapsed = time.perf_counter() - clear_start
        print(f"{'-'*60}\n", flush=True)
        if not cleared:
            result = _parse_output(test, "", 1, clear_elapsed)
            result["pass_reason"] = "DRAM zero-fill failed; model was not run"
            return result
    # Normal models start from random data across the full HW-reported DRAM, so
    # setup must rewrite every byte it reads. On U55 this includes the upper
    # 4 GiB used by 8 GiB model layouts.
    elif RANDOMIZE_DRAM:
        model_seed = (
            RANDOM_DRAM_SEED + zlib.crc32(test["name"].encode("utf-8"))
        ) & 0xFFFFFFFF
        print(f"[randomize_dram] poisoning full HW-reported DRAM "
              f"(seed={model_seed}) before {test['name']} ...", flush=True)
        poison_start = time.perf_counter()
        poisoned = randomize_dram(seed=model_seed, dev=DMA_DEV)
        poison_elapsed = time.perf_counter() - poison_start
        print(f"{'-'*60}\n", flush=True)
        if not poisoned:
            result = _parse_output(test, "", 1, poison_elapsed)
            result["pass_reason"] = "DRAM poisoning failed; model was not run"
            return result

    _bins_before = _bin_snapshot(script)
    t_start = time.perf_counter()
    if verbose:
        # Stream live while still capturing for the pass-check / summary. Read raw
        # bytes: os.read() returns as soon as ANY data is available (it does NOT wait
        # for a newline), so partial lines and \r progress updates appear the instant
        # the child emits them. If the screen stops updating, the child is genuinely
        # stalled — not just buffered behind a missing newline.
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=0, cwd=SCRIPT_DIR,
        )
        captured = []
        fd = proc.stdout.fileno()
        while True:
            chunk = os.read(fd, 4096)
            if not chunk:                       # EOF — child closed stdout
                break
            text = chunk.decode("utf-8", errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            captured.append(text)
        proc.wait()
        stdout, returncode = "".join(captured), proc.returncode
    else:
        # concise: capture but do not echo the model's run log. Still print a
        # heartbeat so a long compile / prefill / decode does not look hung.
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=SCRIPT_DIR,
        )
        heartbeat_s = 10.0
        while True:
            try:
                stdout, _ = proc.communicate(timeout=heartbeat_s)
                break
            except subprocess.TimeoutExpired:
                elapsed_now = time.perf_counter() - t_start
                print(f"[running] {test['name']} still running ... {elapsed_now:.0f}s",
                      flush=True)
        returncode = proc.returncode
    elapsed = time.perf_counter() - t_start

    result = _parse_output(test, stdout, returncode, elapsed)
    if _mew_active:
        result["multi_engine_warning"] = _mew_active
    if _engine_fallback:
        result["engine_fallback"] = _engine_fallback
    if not verbose and not result["passed"]:
        print(f"--- {test['name']} failed; last {FAIL_TAIL_LINES} lines of its output:")
        for l in _fail_tail(result):
            print("    | " + l)
    result["bins"] = _bin_states(_bins_before, _bin_snapshot(script))
    # The script's own pass check cannot tell a fresh program from a replayed one,
    # so the harness checks the image files: a compile run must rewrite one, a
    # run-from-bin run must rewrite none.
    # An entry that writes no program image this run (see _image_note) is not checked:
    # images on disk then belong to another engine count.
    _problem = None if _image_note else _program_image_problem(result["bins"], _from_bin)
    if _problem and result["passed"]:
        result["passed"] = False
        result["pass_reason"] = _problem
        print(f"--- {test['name']}: {_problem}")
    result["harness_s"] = time.perf_counter() - _t_harness
    return result


def _dram_weight_bytes(regions) -> int:
    """Bytes covered by a list of [base, end) DRAM ranges, overlaps counted once; 0 if none."""
    try:
        spans = sorted((int(b), int(e)) for b, e in (regions or []) if int(e) > int(b))
    except (TypeError, ValueError):
        return 0
    total, cur_b, cur_e = 0, None, None
    for b, e in spans:
        if cur_e is None or b > cur_e:
            if cur_e is not None:
                total += cur_e - cur_b
            cur_b, cur_e = b, e
        else:
            cur_e = max(cur_e, e)
    return total + (cur_e - cur_b if cur_e is not None else 0)


def _parse_output(test: dict, stdout: str, returncode: int, elapsed: float) -> dict:
    result = {
        "name": test["name"],
        "stdout": stdout,
        "returncode": returncode,
        "elapsed_s": elapsed,
        "prefill_text": test.get("prompt") or test.get("prompt_desc", "(default)"),
        "prefill_tokens": None,
        "decoded_text": "",
        "decoded_tokens": None,
        "prefill_speed_tok_s": None,
        "decode_speed_tok_s": None,
        "prefill_size_kb": None,
        "decoder_size_kb": None,
        "skipped": False,
        "passed": False,
        "pass_reason": "",
        "report": {},
    }

    # Extract structured result from TEST_RESULT: <json> line emitted by the model script
    for line in stdout.splitlines():
        if line.startswith("TEST_RESULT:"):
            try:
                data = json.loads(line[len("TEST_RESULT:"):].strip())
                result["report"] = data
                result["prefill_tokens"]     = data.get("prefill_tokens")
                result["decoded_text"]       = data.get("decoded_text", "")
                result["decoded_tokens"]     = data.get("decoded_tokens")
                result["prefill_speed_tok_s"] = data.get("prefill_speed_tok_s")
                result["decode_speed_tok_s"] = data.get("decode_speed_tok_s")
                result["prefill_size_kb"]    = data.get("prefill_size_kb")
                result["decoder_size_kb"]    = data.get("decoder_size_kb")
            except json.JSONDecodeError as e:
                result["pass_reason"] = f"TEST_RESULT JSON parse error: {e}"
            # no break: a script may print an early line and a fuller final one;
            # the last one wins.

    # Pass check — run against the FULL captured stdout, not just the parsed
    # TEST_RESULT json. Most models don't emit a TEST_RESULT line yet, so stdout
    # (which contains the live-streamed decoded text) is the source of truth.
    if not result["decoded_text"]:
        result["decoded_text"] = _extract_decode_text(stdout)
    check_text = stdout or result["decoded_text"]
    if returncode != 0:
        result["passed"] = False
        result["pass_reason"] = f"process exited with code {returncode}"
    else:
        # passed, reason = test["pass_check"](result["decoded_text"])  # old: TEST_RESULT json only
        passed, reason = test["pass_check"](check_text)
        result["passed"] = passed
        result["pass_reason"] = reason

    return result


# ---------------------------------------------------------------------------
# Summary writer
# ---------------------------------------------------------------------------

# What a model's TEST_RESULT line carries for the summary (key names are shared,
# anything else on the line is the model's own business and is not printed):
#   input            prompt text, or {"prompt", "image", "audio"}, or a description
#   decoded_text     (LM / VLM / ASR) the text that came out
#   output           (everything else) a one-line description of the result
#   engines, peak_gflops
#   stages           [{"name", "wall_s", "hw_s", "gflop"[, "engines"]}, ...] in run order
#   prefill_tokens, decoded_tokens, decode_first_tok_s (hardware timer)
_REPORT_REQUIRED = ("input", "engines", "peak_gflops", "stages")


def _bin_snapshot(script: str) -> dict:
    """Weight / program images next to a model script: {relative path: (size, mtime_ns)}."""
    found = {}
    model_dir = os.path.dirname(script)
    try:
        bin_dirs = [d for d in os.listdir(model_dir) if d.endswith("_bin")]
        if len(bin_dirs) > 1:
            # Several models share this directory (mobilenetv2 + its SSD variant):
            # keep the bin directories this script names.
            with open(script, errors="replace") as handle:
                source = handle.read()
            named = [d for d in bin_dirs if d in source]
            bin_dirs = named or bin_dirs
    except OSError:
        return found
    for bin_dir in bin_dirs:
        root = os.path.join(model_dir, bin_dir)
        for base, dirs, files in os.walk(root, followlinks=False):
            depth = os.path.relpath(base, root).count(os.sep) + (base != root)
            dirs[:] = [d for d in dirs if depth < 1 and not os.path.islink(os.path.join(base, d))]
            for name in files:
                path = os.path.join(base, name)
                # the path below the model directory: act keeps its images as
                # act_bin/programs_e<N>/<stage>.bin
                low = os.path.relpath(path, model_dir).lower()
                low = low.split(os.sep, 1)[1] if os.sep in low else low
                if not low.endswith(".bin") or not any(
                        word in low for word in ("param", "weight", "program", "instruction")):
                    continue
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                found[os.path.relpath(path, model_dir)] = (st.st_size, st.st_mtime_ns)
    return found


def _is_program_image(path: str) -> bool:
    low = path.lower()
    return "program" in low or "instruction" in low


def _program_image_problem(bins: list, from_bin: bool) -> str | None:
    """Why the program images on disk contradict the run mode, or None.

    A compile run must rewrite at least one program image it finds on disk (other
    images may belong to another engine count or mode). A run-from-bin run must find
    one and rewrite none.
    """
    programs = [(path, state) for kind, path, _, state in bins if kind == "program"]
    written = [path for path, state in programs if state != "reuse"]
    if from_bin:
        if not programs:
            return "run-from-bin: no program image on disk to replay"
        if written:
            return f"run-from-bin recompiled: {', '.join(written)} rewritten"
    elif programs and not written:
        return ("stale program image: no program image was rebuilt this run "
                f"({', '.join(path for path, _ in programs)} replayed)")
    return None


def _bin_states(before: dict, after: dict) -> list:
    """[(kind, path, size_bytes, state)]; state is newly built / overwrite / reuse."""
    rows = []
    for path, (size, mtime) in sorted(after.items()):
        kind = "program" if _is_program_image(path) else "weight"
        if path not in before:
            state = "newly built"
        elif before[path] != (size, mtime):
            state = "overwrite"
        else:
            state = "reuse"
        rows.append((kind, path, size, state))
    return sorted(rows, key=lambda row: (row[0] != "weight", row[1]))


def _fmt(value, width, digits=1):
    return f"{value:>{width}.{digits}f}" if isinstance(value, (int, float)) else f"{'-':>{width}}"


def _fmt_s(value, width):
    """Seconds: one decimal, two below a second (0.15 rather than 0.1)."""
    return _fmt(value, width, 2 if isinstance(value, (int, float)) and value < 1 else 1)


def _performance_lines(r: dict) -> list:
    report = r.get("report") or {}
    stages = report.get("stages") or []
    lines = ["  Performance"]
    script_s = r["elapsed_s"]
    staged = sum(v for v in ((st.get("wall_s") if isinstance(st.get("wall_s"), (int, float)) else st.get("hw_s"))
                             for st in stages) if isinstance(v, (int, float)))
    lines.append(f"    total time : {script_s:.1f} s  (the model script, host wall)")
    lines.append(f"      setup    : {max(0.0, script_s - staged):.1f} s  load weights, compile / load programs, init")
    lines.append(f"      runtime  : {staged:.1f} s  the stages below")
    engines, peak = report.get("engines"), report.get("peak_gflops")
    if engines:
        lines.append(f"    engines    : {engines}" + (f", peak {peak:.1f} GFLOP/s" if isinstance(peak, (int, float)) else ""))
    if not stages:
        lines.append("    (the script returned no stage breakdown)")
        return lines
    per_engine = peak / engines if isinstance(peak, (int, float)) and engines else None
    lines.append(f"    {'stage':<22}{'tokens':>7}{'time s':>9}{'tok/s':>8}{'1st tok/s':>10}"
                 f"{'GFLOP':>9}{'GFLOP/s':>9}{'% peak':>8}")
    sum_s, sum_g, hw_used = 0.0, 0.0, False
    for st in stages:
        name = str(st.get("name", "?"))
        low = name.lower()
        tokens = (report.get("prefill_tokens") if low.startswith("prefill")
                  else report.get("decoded_tokens") if low.startswith("decod") else None)
        seconds = st.get("wall_s")
        if not isinstance(seconds, (int, float)):
            seconds = st.get("hw_s")
            if isinstance(seconds, (int, float)):
                hw_used = True
                name += " *"
        gflop = st.get("gflop")
        rate = gflop / seconds if isinstance(gflop, (int, float)) and seconds else None
        stage_peak = per_engine * (st.get("engines") or engines) if per_engine else None
        pct = 100.0 * rate / stage_peak if rate is not None and stage_peak else None
        tok_s = tokens / seconds if isinstance(tokens, (int, float)) and tokens and seconds else None
        first = report.get("decode_first_tok_s") if low.startswith("decod") else None
        lines.append(f"    {name[:22]:<22}{(str(tokens) if tokens else '-'):>7}{_fmt_s(seconds, 9)}{_fmt(tok_s, 8)}"
                     f"{_fmt(first, 10)}{_fmt(gflop, 9)}{_fmt(rate, 9)}{_fmt(pct, 8)}")
        if isinstance(seconds, (int, float)):
            sum_s += seconds
        if isinstance(gflop, (int, float)):
            sum_g += gflop
    all_gflop = all(isinstance(st.get("gflop"), (int, float)) for st in stages)
    total_rate = sum_g / sum_s if all_gflop and sum_s else None
    same_engines = all((st.get("engines") or engines) == engines for st in stages)
    total_pct = 100.0 * total_rate / peak if total_rate is not None and peak and same_engines else None
    lines.append(f"    {'all stages':<22}{'':>7}{_fmt_s(sum_s, 9)}{'':>8}{'':>10}"
                 f"{_fmt(sum_g if all_gflop else None, 9)}{_fmt(total_rate, 9)}{_fmt(total_pct, 8)}")
    lines.append("    time, tok/s and GFLOP/s are host wall time; 1st tok/s is the hardware timer"
                 + ("; * = hardware timer, the script returned no wall time for that stage" if hw_used else ""))
    return lines


FAIL_TAIL_LINES = 30


def _fail_tail(r: dict) -> list:
    """Last lines of a failed model's own output (stdout + stderr), so the reason
    is in the console and the report even when the run was not --verbose."""
    out = (r.get("stdout") or "").replace("\r", "\n")
    tail = [l.rstrip() for l in out.splitlines() if l.strip()][-FAIL_TAIL_LINES:]
    return tail or ["(the model printed nothing)"]


def _test_lines(r: dict, test: dict) -> list:
    report = r.get("report") or {}
    status = "SKIP" if r.get("skipped") else ("PASS" if r["passed"] else "FAIL")
    lines = [f"Test: {r['name']}" + (f"  [{test['mode']}]" if test.get("mode") else "")]
    if not test.get("pass_check"):
        lines.append(f"  Result     : {status} (no result check)")
    else:
        lines.append(f"  Result     : {status}")
        lines.append(f"  Pass reason: {' '.join(str(r['pass_reason']).split())[:300]}")
    if test.get("warning"):
        lines.append(f"  !!! WARNING: {test['warning']}")
    if r.get("engine_fallback"):
        lines.append(f"  Engines    : {r['engine_fallback']}")
    if r.get("multi_engine_warning"):
        lines.append(f"  !!! WARNING: {r['multi_engine_warning']}")
    if r.get("triage"):
        # run_ci.sh greps these two lines together ("^  (Predecessor|Triage) ")
        lines.append(f"  Predecessor : {r.get('predecessor', '-')}")
        lines.append(f"  Triage      : {r['triage']}")
    if r.get("skipped"):
        return lines + [""]
    if not r["passed"]:
        lines.append(f"  Output tail (last {FAIL_TAIL_LINES} lines of the model's output):")
        lines += ["    | " + l[:300] for l in _fail_tail(r)]

    lines.append("  Input")
    given = report.get("input")
    if isinstance(given, dict):
        for key, value in given.items():
            if value not in (None, ""):
                if key.startswith(("image", "audio")) and isinstance(value, str):
                    value = os.path.normpath(value)
                lines.append(f"    {key:<7}: {value}")
    elif given:
        lines.append(f"    {'prompt' if (test.get('prompt') or test.get('prompt_desc')) else 'input':<7}: {given}")
    else:
        lines.append(f"    prompt : {test.get('prompt') or test.get('prompt_desc') or '(not returned)'}")
        for key in ("image", "audio"):
            if test.get(key):
                lines.append(f"    {key:<7}: {test[key]}")

    lines.append("  Output")
    text = report.get("decoded_text") if report.get("output") is None else report.get("output")
    if not text:
        text = r.get("decoded_text") or "(not returned)"
    lines += [f"    {line}" for line in str(text).splitlines()]

    lines.append("  Bins")
    bins = r.get("bins") or []
    engines = report.get("engines")
    shown = 0
    kinds = set()
    for kind, path, size, state in bins:
        # an engine-count tag below the bin directory: programs_e2_2_1.bin,
        # programs_e8/primary.bin, programs/256x256x128x4_e8.bin
        below = path.split(os.sep, 1)[1] if os.sep in path else path
        tagged = re.search(r"_e(\d+)(?=[_./])", below)
        if state == "reuse" and tagged and engines and int(tagged.group(1)) != engines:
            continue      # an image for another engine count, not this run's
        lines.append(f"    {kind:<8}{path:<58}{size / 1e6:>9.1f} MB  {state}")
        shown += 1
        kinds.add(kind)
    if "weight" not in kinds:
        lines.append("    weight  none on disk: the script loads its weights from the checkpoint every run")
    if "program" not in kinds:
        lines.append("    program none on disk: the script compiles its programs every run")
    # The weights actually placed in DRAM (the weight bin above is the file on disk):
    # the union of the [base, end) ranges the script reports in TEST_RESULT
    # "dram_weight_regions" (shared copies count once, per-engine copies each count).
    dram = _dram_weight_bytes(report.get("dram_weight_regions"))
    if dram:
        lines.append(f"    dram    weights {dram / 1e6:.1f} MB loaded in DRAM")
    else:
        lines.append("    dram    weights not reported by the script")

    lines += _performance_lines(r)
    missing = [k for k in _REPORT_REQUIRED if report.get(k) in (None, "", [])]
    if not (report.get("decoded_text") or report.get("output")):
        missing.append("decoded_text/output")
    if missing:
        lines.append(f"  Not returned by the script: {', '.join(missing)}")
    return lines + [""]


# Run and board facts for the summary header, collected once in main().
RUN_INFO: dict = {}


def _git(*args) -> str:
    try:
        return subprocess.run(["git", "-C", SCRIPT_DIR, *args], capture_output=True,
                              text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def collect_run_info(args, dev: str) -> dict:
    """What ran, where, and on which board: the header of model_auto_test_results.txt."""
    import platform
    import socket
    info = {
        "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(),
        "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
        "python": platform.python_version(),
    }
    branch, commit = _git("rev-parse", "--abbrev-ref", "HEAD"), _git("rev-parse", "--short=8", "HEAD")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    info["git"] = (f"{branch} @ {commit}" + (f" (+{len(dirty.splitlines())} uncommitted file(s))"
                                            if dirty else "")) if commit else "unknown"
    pinned = os.environ.get("UE_CI_ENGINES")
    info["engines_arg"] = args.engines
    info["engines_pinned"] = int(pinned) if pinned and pinned.isdigit() else None
    info["dram_fill"] = ("random bf16 before each model (RANDOMIZE_DRAM=1)" if RANDOMIZE_DRAM
                         else "none; entries with clear_dram_zero are zeroed first")
    info["conv_ports"] = os.environ.get("UE_RUN_CONV_MODELS") == "1"
    info["order"] = (f"shuffled, seed {args.shuffle_seed}" if args.shuffle_seed is not None
                     else "registry" + (f", --first {' '.join(args.first)}" if args.first else ""))
    info["programs"] = ("--run-from-bin: every model replays the program image on disk"
                        if args.run_from_bin else
                        "compiled fresh by every model (run_from_bin entries replay it)")
    info["dev"] = dev
    try:
        import struct
        import user_dma_core as u
        u.set_dma_device(dev)
        u.configure_clock_from_hardware()
        fd = os.open(u.DMA_DEVICE_USER, os.O_RDONLY)
        try:
            raw = os.pread(fd, 4, u.UE_0_BASE_ADDR + u.UE_FPGA_VERSION_ADDR
                           - u.AXI_LITE_TRANSLATION_OFFSET)
        finally:
            os.close(fd)
        info["hw_version"] = f"0x{struct.unpack(u.REG32_FORMAT, raw)[0] & 0xFFFFFFFF:08x}"
        info["hw_info"] = u.hardware_info_summary()
        hi = u.configured_hardware_info()
        cores, freq = u.ANDROMEDA_CORE_COUNT, u.CORE_CLOCK_FREQ_HZ
        lanes = getattr(hi, "lanes", None) or u.UE_VECTOR_SIZE
        info.update(cores=cores, dram_gib=u.AVAILABLE_DRAM_SIZE_GB, lanes=lanes,
                    axi_bits=u.UE_AXI_DATA_WIDTH_BITS, clock_mhz=freq / 1e6 if freq else None,
                    period_ns=u.CLOCK_CYCLE_TIME_NS,
                    # One multiply-add per lane per cycle: the peak the per-model
                    # "% peak" columns use (42.7 GFLOP/s per engine at 333 MHz, 64 lanes).
                    peak_engine=2 * lanes * freq / 1e9 if freq else None)
    except Exception as exc:
        info["hw_error"] = repr(exc)
    return info


def _header_lines(info: dict) -> list:
    if not info:
        return []
    def fmt(v, f="{}", none="unknown"):
        return none if v is None else f.format(v)
    cores, peak = info.get("cores"), info.get("peak_engine")
    used = info.get("engines_pinned") or cores
    lines = [
        "Run",
        f"  started     : {info['started']}",
        f"  host        : {info['host']}",
        f"  git         : {info['git']}",
        f"  command     : {info['command']}",
        f"  python      : {info['python']}",
        f"  engines     : --engines {info['engines_arg']}"
        + (f" -> {used} engine(s)" if used else "")
        + (" (pinned)" if info.get("engines_pinned") else " (board's HW_INFO count)"),
        f"  DRAM fill   : {info['dram_fill']}",
        f"  conv ports  : {'run (UE_RUN_CONV_MODELS=1)' if info['conv_ports'] else 'default-off (see user_hw_test.py)'}",
        f"  order       : {info['order']}",
        f"  programs    : {info['programs']}",
        "",
        "Hardware",
        f"  device      : {info['dev']}",
    ]
    if "hw_error" in info:
        return lines + [f"  (could not read the board: {info['hw_error']})", "", "=" * 60, ""]
    lines += [
        f"  HW version  : {info['hw_version']}",
        f"  cores       : {fmt(cores)}",
        f"  clock       : {fmt(info.get('clock_mhz'), '{:.2f} MHz')} (period {fmt(info.get('period_ns'), '{:.3f} ns')})",
        f"  DRAM        : {fmt(info.get('dram_gib'), '{} GiB')}",
        f"  AXI width   : {fmt(info.get('axi_bits'), '{} bits')}",
        f"  lanes       : {fmt(info.get('lanes'))} per engine",
        f"  peak        : {fmt(peak, '{:.1f} GFLOP/s')} per engine, "
        f"{fmt(peak * cores if peak and cores else None, '{:.1f} GFLOP/s')} for all {fmt(cores)} core(s)"
        + (f", {peak * used:.1f} GFLOP/s for the {used} engine(s) of this run"
           if peak and used and used != cores else ""),
        f"  HW_INFO     : {info['hw_info']}",
        "",
        "=" * 60,
        "",
    ]
    return lines


def write_summary(results: list, output_path: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "Model Auto Test Summary",
        f"Generated : {ts}",
        "=" * 60,
        "",
    ] + _header_lines(RUN_INFO)
    by_name = {t["name"]: t for t in TESTS}
    for r in results:
        lines += _test_lines(r, by_name.get(r["name"], {}))

    skipped = sum(1 for r in results if r.get("skipped"))
    tested = len(results) - skipped
    passed = sum(1 for r in results if r["passed"] and not r.get("skipped"))
    overall = f"Overall: {passed}/{tested} tested passed"
    if skipped:
        overall += f", {skipped} skipped"
    lines += [
        "=" * 60,
        overall,
    ]

    text = "\n".join(lines) + "\n"
    with open(output_path, "w") as f:
        f.write(text)

    print(f"\nSummary written to: {output_path}")
    print(text)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def triage_failure(prev: dict | None, test: dict, verbose: bool = False,
                   dev: str = None, device: str = None) -> str:
    """Classify a failure of `test` that occurred right after `prev`.

    1. reset, run `test` alone      -> FAIL: the model's own bin-reload path is broken
    2. reset, run prev then test    -> FAIL: confirmed contamination pair prev->test
                                       PASS: not reproducible (flaky / HW)
    Each step runs the entry as configured: a compile entry compiles again, a
    run_from_bin entry (or a --run-from-bin run) replays the image on disk.
    """
    reset_device(dev or DMA_DEV)
    alone = run_test(test, verbose=verbose, dev=dev, device=device)
    if not alone["passed"]:
        return f"BIN-RELOAD: {test['name']} fails alone after reset ({alone['pass_reason']})"
    if prev is None:
        return f"FLAKY: {test['name']} passed alone; no predecessor to replay"
    reset_device(dev or DMA_DEV)
    run_test(prev, verbose=verbose, dev=dev, device=device)
    again = run_test(test, verbose=verbose, dev=dev, device=device)
    if not again["passed"]:
        return (f"CONTAMINATION: {prev['name']} -> {test['name']} reproduces "
                f"({again['pass_reason']}); passes alone")
    return f"FLAKY: {test['name']} passes alone and after {prev['name']} on replay"


def main():
    global DMA_DEV
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", metavar="NAME", help="Run only these named tests")
    ap.add_argument("--first", nargs="+", metavar="NAME", default=None,
                    help="Hoist these named tests to the FRONT of the run order, keeping "
                         "the rest in registry order. The harness stops on the first "
                         "failure, so this is how CI gets an early verdict on one model "
                         "without permanently reordering TESTS.")
    ap.add_argument("--verbose", action="store_true",
                    help="Stream each model's live stdout as it runs (full run log)")
    ap.add_argument("--list-names", action="store_true",
                    help="Print the registered test names (space-separated) and exit")
    ap.add_argument("--dev", type=str, default=DMA_DEV,
                    help="DMA device name (e.g., xdma0, xdma1). Used for the harness's "
                         "own reset / DRAM poisoning and forwarded to model scripts "
                         f"that accept --dev. Default: {DMA_DEV} (env DMA_DEV)")
    ap.add_argument("--shuffle-seed", type=int, default=None, metavar="SEED",
                    help="Run the selected tests in a seeded random order, so every model "
                         "gets a different predecessor each night. A run_from_bin entry stays "
                         "right after the entry it follows. The order is printed and "
                         "reproducible from SEED. Default (unset): registry order.")
    ap.add_argument("--run-from-bin", action="store_true",
                    help="Replay the program image each model's last compile left on disk: "
                         "--run-from-bin is passed to every script that takes it, which then "
                         "skips compiling and fails if the image is missing or stale. "
                         "Default: every model compiles its program image fresh.")
    ap.add_argument("--engines", default="max", metavar="N|max",
                    help="Engine count for the run. 'max' (default): the core count the "
                         "board reports in HW_INFO. N: pin every model to N engines; it is "
                         "passed as --engines N / --multi-core N to the scripts that take "
                         "them, and entries that need more than N engines SKIP; above 1, so do the single-engine-only entries (max_engines 1), which under 'max' fall back to 1 engine instead. N above the "
                         "board's core count is an error. Same as env UE_CI_ENGINES=N, "
                         "which --engines N replaces.")
    ap.add_argument("--continue-on-fail", action="store_true",
                    help="Do not stop on the first failure; run every selected test.")
    ap.add_argument("--triage", action="store_true",
                    help="On a failure in the run, re-run the failed model ALONE (after reset) "
                         "and, if that passes, PREDECESSOR->model again, to classify the "
                         "failure as bin-reload / contamination-pair / flaky.")
    ap.add_argument("--device", type=str, default=None,
                    help="FPGA board / bitstream profile (kintex7, rk, puzhi, bittware, "
                         "bittware_256, alveo): affects UE_AXI_DATA_WIDTH_BITS and default "
                         "--cycle. Forwarded to model scripts that accept --device only when "
                         "explicitly provided.")
    args = ap.parse_args()
    # Model checkpoints and weight bins come from the host's ~/model_cache
    # (model_cache.py): symlinked into models/<m>/<X>_bin before any model runs.
    from model_cache import link_model_cache
    link_model_cache(os.path.join(SCRIPT_DIR, "models"))

    # --dev also selects the device the harness itself resets and poisons.
    DMA_DEV = args.dev
    global RUN_FROM_BIN
    RUN_FROM_BIN = args.run_from_bin

    if args.list_names:
        print(" ".join(t["name"] for t in TESTS))
        return

    summary_path = os.path.join(SCRIPT_DIR, "model_auto_test_results.txt")
    results = []

    # Resolve the test subset (and validate --only names) BEFORE touching the
    # FPGA, so an unknown --only NAME fails fast without resetting the device.
    known_names = {test["name"] for test in TESTS}
    if args.only:
        unknown = sorted(set(args.only) - known_names)
        if unknown:
            ap.error(f"unknown test name(s): {', '.join(unknown)}")
        tests = [test for test in TESTS if test["name"] in args.only]
        for test in tests:
            test["_requested"] = True      # runs a default-off entry too
    else:
        tests = list(TESTS)

    # --engines: N pins the run through the same UE_CI_ENGINES path the rest of the
    # harness already reads (--engines/--multi-core forwarding, multi-engine SKIPs).
    if args.engines != "max":
        try:
            n_engines = int(args.engines)
        except ValueError:
            ap.error(f"--engines must be an integer or 'max' (got {args.engines!r})")
        if n_engines < 1:
            ap.error("--engines must be >= 1")
        board_cores, _ = _device_capacity(DMA_DEV)
        if board_cores and n_engines > board_cores:
            ap.error(f"--engines {n_engines} exceeds the {board_cores} core(s) {DMA_DEV} reports")
        os.environ["UE_CI_ENGINES"] = str(n_engines)
        print(f"[engines] --engines {n_engines}: every model runs on {n_engines} engine(s); "
              f"entries that need more SKIP")
    elif os.environ.get("UE_CI_ENGINES"):
        print(f"[engines] --engines max, but env UE_CI_ENGINES={os.environ['UE_CI_ENGINES']} "
              f"pins the count (unset it to use the board's HW_INFO count)")
    else:
        board_cores, _ = _device_capacity(DMA_DEV)
        print(f"[engines] --engines max: {board_cores or 'unknown'} core(s) from {DMA_DEV} HW_INFO")

    RUN_INFO.update(collect_run_info(args, DMA_DEV))

    # --first: hoist without reordering the registry. Validated against the SAME
    # known_names set as --only so a typo fails fast, before the device is touched.
    if args.first:
        unknown = sorted(set(args.first) - known_names)
        if unknown:
            ap.error(f"unknown --first test name(s): {', '.join(unknown)}")
        hoisted = [t for name in args.first for t in tests if t["name"] == name]
        tests = hoisted + [t for t in tests if t not in hoisted]
        if hoisted:
            print(f"[order] hoisted to front: {' '.join(t['name'] for t in hoisted)}")

    # --shuffle-seed: seeded random order. Cross-model NaN/corruption bugs are almost
    # always leftover state from the PREDECESSOR (DRAM/URAM/flag leakage), so the unit
    # of failure is the ordered pair (prev -> model). One shuffle per night with a
    # date-derived seed covers a new set of adjacent pairs every run at zero extra cost.
    if args.shuffle_seed is not None:
        import random
        # A run-from-bin entry ("follows": <compile entry>) replays the program
        # image its compile entry just built, so the two move as one unit: the
        # units are shuffled, and each follower stays right after its entry.
        selected = {t["name"] for t in tests}
        units, unit_of = [], {}
        for t in tests:
            if t.get("follows") not in selected:
                unit_of[t["name"]] = [t]
                units.append(unit_of[t["name"]])
        for t in tests:
            if t.get("follows") not in selected:
                continue
            if t["follows"] in unit_of:
                unit_of[t["follows"]].append(t)
            else:  # follows another follower: no chains, keep it on its own
                units.append([t])
        random.Random(args.shuffle_seed).shuffle(units)
        tests = [t for unit in units for t in unit]
        print(f"[order] shuffled with seed {args.shuffle_seed}: "
              f"{' '.join(t['name'] for t in tests)}")

    # Most models rely on the harness's release-image initialization. Models
    # that support multiple installed builds validate and reset their selected
    # engines themselves; constructing the generic engine first would reject a
    # valid image and misleadingly ask the user to replace it.
    if any(not test.get("self_resets", False) for test in tests):
        reset_device(DMA_DEV)
    else:
        print(
            "[reset_device] selected model entrypoint(s) validate and reset "
            "their own engines; preserving the installed FPGA image",
            flush=True,
        )

    try:
        prev = None
        for test in tests:
            result = run_test(test, verbose=args.verbose,
                              dev=args.dev, device=args.device)
            result["predecessor"] = prev["name"] if prev else "-"
            results.append(result)
            status = (
                "SKIP" if result.get("skipped")
                else ("PASS" if result["passed"] else "FAIL")
            )
            print(f"\n>>> {test['name']}: {status} — {result['pass_reason']}"
                  f"  (after {result['predecessor']})\n")
            if not result["passed"] and args.triage:
                result["triage"] = triage_failure(prev, test, verbose=args.verbose,
                                                  dev=args.dev, device=args.device)
                print(f">>> triage {test['name']}: {result['triage']}\n")
            if not result.get("skipped"):
                prev = test
            if not result["passed"] and args.continue_on_fail:
                continue
            if not result["passed"]:
                if not args.verbose and result.get("stdout"):
                    print(f"{'='*60}")
                    print(f"Failing run log: {test['name']}")
                    print(f"{'='*60}")
                    print(result["stdout"], end="" if result["stdout"].endswith("\n") else "\n")
                    print(f"{'='*60}")
                    print("Stopping on first failure.")
                elif args.verbose:
                    print("Stopping on first failure.")
                else:
                    print("Stopping on first failure; no model run log was captured.")
                break
    except KeyboardInterrupt:
        print("\n[interrupted] writing summary for completed tests so far ...")
    finally:
        if results:
            write_summary(results, summary_path)

    all_passed = bool(results) and all(r["passed"] for r in results)

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
