#!/usr/bin/env python3
"""alpamini on the accelerator (FPGA path), 1..N engines.

alpamini (huggingface.co/Rohit-R-Rao/alpamini) is a variant of Alpamayo 2 Edge, so this file is
a thin layer over models/alpamayo2_edge/alpamayo2_edge_test.py: the same engine class, DRAM map,
vision / projector / prefill / expert emitters and multi-engine rounds, driven by
alpamini_config.json. What is different:

Vision tower (the base emitters, which follow the config's widths)
  * 12 heads x 72: q / k use the 72 -> 128 strip write-back as native, in 12 strips.
  * o_proj reads 864 lanes; a matmul needs K in whole 64 blocks, so it runs at 896 with zero
    weight columns over lanes nothing writes (the native MLP pad, 4304 -> 4352, is the same trick).
  * MLP 3200 needs no pad; it runs as 5 fc1 / fc2 pairs of 640 lanes.
  * A parallel adapter per block: LayerNorm -> 1152 -> 64 (GELU) -> 1152, added to the block output.
  * Three image shapes: 20x36 (front tele), 14x26 (front wide), 6x12 (the other four cameras).

Prompt
  * The host drops 75% of the past-frame image tokens (seeded; front tele and the t0 frames keep
    all). The tower and the projector still encode every frame; only the copy of image rows into
    the prompt follows the kept list. Kept tokens keep their original M-RoPE positions.
  * Every prompt token is prefilled (native keeps the last one for the first decode step).

Reasoning: one pass instead of a token loop (stage "slots")
  * 40 learned slot embeddings, one non-causal pass over [prompt KV ; slots], the native 4-bit
    LM weights plus a rank-128 LoRA on all six linears. Each linear runs as
        T = x . A^T (bf16, 128 wide)   L = T . B^T (bf16)   y = act(x . W4bit^T + L)
    where the last step is the decode kernel (one row, 1-pass quantized dot) taking L as its
    bias, so the activation lands after the sum. The 40 rows are split over the engines by row
    (every op of a row stays on its engine); attention is its own round, by KV head.
  * The slot K/V go to the first 64-aligned KV slot after the prompt (one V^T block refresh
    covers them); the gap is masked.
  * Host: per-slot pick from the logits. n = up to and including the first
    <|traj_future_start|>; the expert then attends [prompt ; first n slots ; itself].

One instruction stream
  There is no token loop, so vision -> projector -> image scatter -> prefill -> V^T build ->
  slot pass is ONE program and one launch: everything the host writes for it (pixels, prompt
  text rows, RoPE tables, masks, slot embeddings) is in DRAM before the launch. The action expert
  follows as one launch per Euler step: the host has to pick n from the slot logits first, and
  each step's input is sin / cos features of the current action (no sin core on the device).

Usage (from the repo root):
  python models/apex-alpamini/alpamini_test.py                              # the whole model, every engine
  python models/apex-alpamini/alpamini_test.py --engines 1                  # single engine
  python models/apex-alpamini/alpamini_test.py --stop-at vision --images 3  # debug: tower + projector on 3 images
  python models/apex-alpamini/alpamini_test.py --staged vision --image-index 0 --stop-after L0.out
  python models/apex-alpamini/alpamini_test.py --variant apex               # apex-alpamini (apex_alpamini_test.py)
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_BASE = os.path.join(os.path.dirname(_HERE), "alpamayo2_edge")
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, _BASE)
sys.path.insert(0, _HERE)

# Variants of alpamini: the config each runs on. "apex" (apex-alpamini: 64-lane vision heads, two
# projectors, a narrower 4-bit LM) has its own driver, apex_alpamini_test.py, built on this
# file's engine class; --variant apex here hands the whole run over to it.
VARIANTS = {"alpamini": "alpamini_config.json", "apex": "apex_alpamini_config.json"}


def _variant():
    """--variant from the command line, else ALPAMINI_VARIANT (set by a variant's own driver), else alpamini."""
    for i, a in enumerate(sys.argv[1:], 1):
        if a == "--variant" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--variant="):
            return a.split("=", 1)[1]
    return os.environ.get("ALPAMINI_VARIANT") or "alpamini"


VARIANT = _variant()
assert VARIANT in VARIANTS, f"--variant {VARIANT}: choose from {', '.join(VARIANTS)}"
if VARIANT == "apex" and __name__ == "__main__":
    import runpy

    runpy.run_path(os.path.join(_HERE, "apex_alpamini_test.py"), run_name="__main__")
    sys.exit(0)
os.environ["A2E_CONFIG"] = os.path.join(_HERE, VARIANTS[VARIANT])     # before the base module reads its config

import torch
from safetensors.torch import load_file

import alpamayo2_edge_test as A        # the base port: engine class + emitters, on this model's config
import user_dma_core
from user_dma_core import TYPE, UE_VECTOR_SIZE

from alpamini_cpu_reference import (   # host oracle + inputs; no hardware in there
    LM, NUM_SLOTS, PROJ, THIN_EXEMPT, VIS, AlpaminiRef, KVCache, cos_sim, resolve_model_dir, snr_db, synthetic_packed,
    thin_prompt,
)

CFG = A.CFG
LH, LML, LI, LQW, KVW, HD, VOCAB, VH = A.LH, A.LML, A.LI, A.LQW, A.KVW, A.HD, A.VOCAB, A.VH
NWAY, MERGE2, BPE = A.NWAY, A.MERGE2, A.BPE
RANK = CFG["alpamini"]["lora_rank"]
SLOT_PAD = 127      # KV slots kept after the prompt: room for the 64-aligned slot block

# Strassen: the projector and the prefill matmuls have the native shapes (board-proven there).
# The tower's o_proj / fc2 have new widths (896, 3200); they stay plain until measured
# (--strassen-ops v.o,v.fc2,... turns them on).
A.ST_DEFAULT_OPS = tuple(o for o in A.ST_ALL_OPS if not o.startswith("v."))
if not os.environ.get("A2E_STRASSEN_OPS"):
    A.ST_OPS = A.ST_DEFAULT_OPS
# This model's map: weights end near 2.66 GB (the slot LoRA adds 264 MB, the smaller tower gives
# 200 MB back), the tensors need ~0.55 GB (half the native KV length).
A.ST_LAYOUT = {k: int(CFG["dram_layout"][k], 16) for k in ("tensor_dram_base", "program_dram_base")}
# The one stream: the base front half, then the slot pass.
A.FRONT = A.FRONT + ("load_slots", "slots")


class Alpamini_UnifiedEngine(A.Alpamayo2Edge_UnifiedEngine):

    # ---------------------------------------------------------------- slot LoRA: weights

    def lora_weight_init(self, ref):
        """bf16 A [128, K] and scale * B [N, 128] per layer and linear. fc1 / fc2 run as two 4608
        halves (as the 4-bit weights do): fc1 halves are row blocks of B, fc2 halves column blocks of A."""
        half, self.lo = LI // 2, []
        st = lambda t: self._store(t.float().cpu())
        for li in range(LML):
            lo, d = ref.lora[li], {}
            for short in ("q", "k", "v", "o"):
                d[short] = (st(lo[short][0]), st(lo[short][1] * ref.lora_scale))
            a1, b1 = st(lo["fc1"][0]), st(lo["fc1"][1] * ref.lora_scale)
            b2 = st(lo["fc2"][1] * ref.lora_scale)
            for i in range(2):
                d[f"fc1_{i}"] = (a1, b1 + i * half * RANK * BPE)
                d[f"fc2_{i}"] = (st(lo["fc2"][0][:, i * half : (i + 1) * half].contiguous()), b2)
            self.lo.append(d)
        end = self.get_params_dram_addr()
        assert end <= self.tensor_base, f"params 0x{end:X} ran into the tensor arena"
        print(f"slot LoRA stored (bf16, rank {RANK}): params DRAM {self.get_params_dram_usage() / 2**20:.0f} MB")

    # ---------------------------------------------------------------- slot pass: tensors

    def slot_tensor_init(self, K):
        """After lm_tensor_init(P, SLOT_PAD). Slot KV block: the first 64-aligned slot at or after P."""
        self.K, self.SL0 = K, -(-self.P // UE_VECTOR_SIZE) * UE_VECTOR_SIZE
        assert K <= UE_VECTOR_SIZE and self.SL0 + UE_VECTOR_SIZE <= self.S, "slot block does not fit before the action tokens"
        b = self.buf
        b["ROPE_SLOT"], b["MASK_SLOT"] = self._alloc(K * 2 * HD), self._alloc(K * self.KV_CAP)
        b["SHID"], b["SLOGITS"] = self._alloc(K * LH), self._alloc(K * VOCAB)
        b["SLOT_EMB"] = self._alloc(K * LH)             # host-written before the launch; copied to X_A after prefill
        rows = -(-K // self.NE)                         # rows one engine owns
        self._palloc("LT", rows * RANK)                 # x . A^T
        self._palloc("LB", rows * (LI // 2))            # (x . A^T) . B^T, the widest output (fc1 half)
        print(f"slot pass: {K} slots at KV slots [{self.SL0}, {self.SL0 + K}), prompt [0, {self.P}), "
              f"action tokens [{self.E0}, {self.E0 + NWAY}), KV_CAP {self.KV_CAP}")

    # ---------------------------------------------------------------- slot pass: emitters

    def _lora_mm(self, E, r0, n, K, N, A_in, W, OUT, lora, act):
        """Rows [r0, r0 + n) of OUT = act(x . W^T + (x . A^T) . B^T). W: an IF4 pack or its
        input-column slabs. The low-rank product is this engine's private scratch; the 4-bit
        matmul runs a row at a time on the decode kernel and takes it as its bias, slab by slab
        (ping-pong between OUT and the private SLAB row, ending in OUT), activation on the last."""
        p, ue = self.pbuf[E.e], E.ue
        a, out = A_in + r0 * K * BPE, OUT + r0 * N * BPE
        self._mmw(E, n, K, RANK, a, lora[0], p["LT"])
        self._mmw(E, n, RANK, N, p["LT"], lora[1], p["LB"])
        slabs = W if isinstance(W, list) else [W]
        g, k = len(slabs), K // len(slabs)
        self._flops_acc += 2 * n * K * N
        for r in range(n):
            o_r, prev = out + r * N * BPE, p["LB"] + r * N * BPE
            for j, (wd, ws) in enumerate(slabs):
                dst = o_r if (g - 1 - j) % 2 == 0 else p["SLAB"]
                ue.quantized_matmat_core(M=1, K=k, N=N, A_DRAM_ADDR=a + (r * K + j * k) * BPE, B_DRAM_ADDR=wd,
                                         OUTPUT_DRAM_ADDR=dst, SCALE_DRAM_ADDR=ws, data_type=TYPE.IF4,
                                         C_DRAM_ADDR=prev, bias_mode="full_matrix", **(act if j == g - 1 else {}))
                prev = dst

    def slot_compile(self):
        """28 LM layers on the K slot rows + final norm + lm_head, one program. The op table is the
        base layer's (norms, RoPE, attention, residuals, relu^2 square) with every matmul replaced
        by its LoRA form, scheduled by rows."""
        b, K, half = self.buf, self.K, LI // 2
        clamp = dict(clamp_enable=True, clamp_min=0.0, clamp_max=float("inf"))
        spec = {"q": (LH, LQW, b["LNORM"], b["LQ"], {}), "k": (LH, KVW, b["LNORM"], b["LK"], {}),
                "v": (LH, KVW, b["LNORM"], b["LV"], {}), "o": (LQW, LH, b["ATT"], b["LO"], {}),
                "fc1_0": (LH, half, b["LNORM"], b["HA"], clamp), "fc1_1": (LH, half, b["LNORM"], b["HB"], clamp),
                "fc2_0": (half, LH, b["HA"], b["MA"], {}), "fc2_1": (half, LH, b["HB"], b["MB"], {})}
        base, x = self._stack_ops("S", K, LH, self.lw["layers"], b["ROPE_SLOT"], self.SL0, self.KV_CAP, b["MASK_SLOT"])
        ops = []
        for label, kind, fn, addr, shape in base:
            if kind[0] != "mm":
                ops.append((label, kind, fn, addr, shape))
                continue
            li, short = label[1:].split(".")
            Kd, N, a_in, out, act = spec[short]
            assert out == addr and N == kind[1], f"slot op table out of step with the base layer at {label}"
            wl = self.lw["layers"][int(li)]
            W = wl[short] if short in wl else wl[short[:3]][int(short[-1])]
            ops.append((label, ("row",), lambda E, r0, n, c0, cn, s=(Kd, N, a_in, W, out, self.lo[int(li)][short], act):
                        self._lora_mm(E, r0, n, *s), addr, shape))
        ops.append(("S.norm", ("row",), lambda E, r0, n, c0, cn, x=x: E.ue.rms_norm_core_dram(epsilon=A.LM_RMS_EPS,
            M=n, N=LH, A_DRAM_ADDR=x + r0 * LH * BPE, OUTPUT_DRAM_ADDR=b["SHID"] + r0 * LH * BPE,
            GAMMA_DRAM_ADDR=self.lw["norm"], gpr_M_reg=E.r_M), b["SHID"], (K, LH)))

        def head(E, r0, n, c0, cn):         # the decode kernel, one slot row at a time
            for r in range(r0, r0 + n):
                self._mmw(E, 1, LH, VOCAB, b["SHID"] + r * LH * BPE, self.lw["head"], b["SLOGITS"] + r * VOCAB * BPE)
        ops.append(("S.head", ("row",), head, b["SLOGITS"], (K, VOCAB)))

        def load_slots():       # slot embeddings -> the layer-input rows, once prefill is done with them
            self.accelerator_memory_to_sram(accelerator_dram_address=b["SLOT_EMB"], sram_address=0x00000, element_size=K * LH)
            self.sram_to_accelerator_memory(sram_address=0x00000, accelerator_dram_address=b["X_A"], element_size=K * LH)
        self._compile("load_slots", load_slots)
        self._compile("slots", lambda ops=ops: self._emit_ops(ops, K, "rows"), parallel=True)
        self.stage_ops["slots"] = (ops, K)


# ----------------------------------------------------------------------------- driver

def report(name, ref, got, extra=""):
    s, c = snr_db(ref, got), cos_sim(ref, got)
    print(f"  {name:22s} {str(tuple(got.shape)):>16s}  snr {s:6.1f} dB  cos {c:.5f}  {extra}")
    return s, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=list(VARIANTS), default="alpamini", help="apex: run apex_alpamini_test.py instead")
    ap.add_argument("--dev", default=CFG["defaults"]["dev"])
    ap.add_argument("--engines", default="max", help="engine count, or 'max' = every core the bitstream reports")
    ap.add_argument("--inputs", default=None, help="packed.safetensors at alpamini's resolutions (default: the repo's "
                                                   "two sample photos as 22 camera frames)")
    ap.add_argument("--model-dir", default=None, help="native Alpamayo2-Edge checkpoint directory (default: HF cache)")
    ap.add_argument("--weights", default=None, help="alpamini.safetensors or its directory (default: HF cache, downloaded once)")
    ap.add_argument("--ref-device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stop-at", choices=["vision", "expert"], default="expert",
                    help="vision: debug run of the tower + projector alone (their own programs)")
    ap.add_argument("--images", type=int, default=None, help="with --stop-at vision: run only the first K images")
    ap.add_argument("--staged", choices=["vision"], default=None,
                    help="one image op by op with NaN + per-layer SNR checks, single engine")
    ap.add_argument("--image-index", type=int, default=0, help="image for --staged vision")
    ap.add_argument("--stop-after", default=None, help="--staged: stop after this label, e.g. L0.attn_h0 / L0.out")
    ap.add_argument("--causal-blocks", type=int, default=8)
    ap.add_argument("--strassen-level", type=int, default=None, choices=(0, 1, 2, 3))
    ap.add_argument("--strassen-ops", default=None,
                    help=f"comma list of {', '.join(A.ST_ALL_OPS)}; default {','.join(A.ST_DEFAULT_OPS)}")
    ap.add_argument("--keep-frac", type=float, default=CFG["alpamini"]["keep_frac"], help="past-frame image tokens kept")
    ap.add_argument("--thin-seed", type=int, default=0, help="seed of the past-frame token choice")
    ap.add_argument("--steps", type=int, default=CFG["action_expert"]["flow_steps"])
    ap.add_argument("--seed", type=int, default=0, help="expert noise")
    ap.add_argument("--min-snr", type=float, default=20.0, help="vision / projector gate vs the hw-gelu reference (dB)")
    ap.add_argument("--min-cos", type=float, default=0.99)
    ap.add_argument("--max-traj-err", type=float, default=0.5, help="gate: max |xyz error| vs the device-equivalent reference (m)")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true", help="not supported: this script always compiles")
    args = ap.parse_args()
    if args.run_from_bin:
        sys.exit("--run-from-bin: alpamini_test.py has no program-image cache (it always compiles)")
    vision_only = args.stop_at == "vision" or args.staged == "vision"
    if args.strassen_level is not None or args.strassen_ops is not None:
        A.ST_LEVEL = 1 if args.strassen_level is None else args.strassen_level
        A.ST_OPS = (tuple(o for o in args.strassen_ops.split(",") if o) if args.strassen_ops else A.ST_DEFAULT_OPS) if A.ST_LEVEL else ()
    assert all(o in A.ST_ALL_OPS for o in A.ST_OPS), f"--strassen-ops: unknown entry in {A.ST_OPS}"
    if A.ST_LEVEL:
        print(f"Strassen level {A.ST_LEVEL} on {', '.join(A.ST_OPS)}")

    model_dir = resolve_model_dir(args.model_dir)
    packed = load_file(args.inputs) if args.inputs else synthetic_packed(model_dir)
    pixels = packed["tokenized_data.pixel_values"].float()
    grid = packed["tokenized_data.image_grid_thw"].long()
    grids = [(int(h), int(w)) for _, h, w in grid.tolist()]
    sizes = [h * w for h, w in grids]
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    print(f"input {args.inputs or 'synthetic (2 sample photos as 22 frames)'}: {len(grids)} images, {sum(sizes)} patches, "
          f"grids {sorted(set(grids), reverse=True)}")

    # Oracle = the host reference made device-equivalent: hw GELU in vision / projector, IF4 LM.
    dtype = torch.bfloat16 if args.ref_device.startswith("cuda") else torch.float32
    ref = AlpaminiRef(model_dir, args.weights, device=args.ref_device, dtype=dtype, prefixes=(VIS, PROJ) if vision_only else None)
    print(f"alpamini weights: {ref.weights_path}")
    image_ids = [args.image_index] if args.staged == "vision" else list(range(len(grids)))[: args.images if vision_only else None]

    def reference(i, hw_gelu):
        stages, layers = {}, []
        out = ref.vision_encode(pixels[starts[i] : starts[i] + sizes[i]], grid[i : i + 1], stages=stages, hw_gelu=hw_gelu, layer_outs=layers)
        return stages["vision_embed"], layers, out

    user_dma_core.set_dma_device(args.dev)
    user_dma_core.configure_clock_from_hardware()
    cores = getattr(user_dma_core, "ANDROMEDA_CORE_COUNT", None) or 1
    engines = 1 if args.staged else (cores if args.engines == "max" else int(args.engines))
    assert 1 <= engines <= cores, f"--engines {engines} but the bitstream reports {cores} core(s)"
    print(f"engines: {engines} of {cores}")
    ue = Alpamini_UnifiedEngine(dev=args.dev, engines=engines)
    mhz = 1e3 / ue._clock_period_ns
    print(f"clock {mhz:.1f} MHz -> raw peak {engines * 128 * mhz / 1e3:.1f} GFLOPS ({engines} x 128 FLOP/cycle)")
    ue.causal_blocks = args.causal_blocks
    if not vision_only:
        ue.defer = set(A.FRONT)         # every stage up to the slot pass is part of the one stream
    ue.vision_weight_init(ref, sorted(set(grids)))
    ue.vision_tensor_init(grids)
    ue.vision_upload_pixels(pixels)

    if args.staged == "vision":
        with torch.no_grad():
            emb, layers, out = reference(args.image_index, hw_gelu=True)
        ue.vision_run_staged(args.image_index, emb, layers, out, stop_after=args.stop_after)
        return

    ok, hw_ms = True, {}
    rows = sum(sizes[i] for i in image_ids)
    ue.projector_init(ref)

    # ------------------------------------------------------------ vision + projector
    ue.vision_compile(image_ids)
    ue.projector_compile(rows)
    if vision_only:
        hw_ms["vision"] = ue._exec("vision", timeout=3600.0) / 1e3
        hw_ms["projector"] = ue._exec("projector") / 1e3
        A.utilization(ue, "vision", ["vision"], hw_ms["vision"] * 1e3)
        A.utilization(ue, "projector", ["projector"], hw_ms["projector"] * 1e3)

    def check_vision():         # read the vision / projector outputs back and gate them; -> image embeddings
        nonlocal ok
        print(f"\n{'image':>5} {'grid':>6} | vs hw-gelu ref: {'snr dB':>7} {'cos':>8} | vs published: {'snr dB':>7} {'cos':>8}")
        hw, pub, got = [], [], []
        with torch.no_grad():
            for i in image_ids:
                dev_out = ue.vision_read(i)
                r_hw, r_pub = reference(i, True)[2].float().cpu(), reference(i, False)[2].float().cpu()
                hw.append(r_hw); pub.append(r_pub); got.append(dev_out)
                s, c = snr_db(r_hw, dev_out), cos_sim(r_hw, dev_out)
                bad = bool(torch.isnan(dev_out).any()) or s < args.min_snr or c < args.min_cos
                ok &= not bad
                print(f"{i:5d} {grids[i][0]:>3}x{grids[i][1]:<2} | {s:23.1f} {c:8.5f} | "
                      f"{snr_db(r_pub, dev_out):21.1f} {cos_sim(r_pub, dev_out):8.5f}{'  FAIL' if bad else ''}")
            hw, pub, got = torch.cat(hw), torch.cat(pub), torch.cat(got)
            print(f"\nall {len(image_ids)} images: vs hw-gelu ref {snr_db(hw, got):.1f} dB cos {cos_sim(hw, got):.5f} | "
                  f"vs published {snr_db(pub, got):.1f} dB cos {cos_sim(pub, got):.5f}")
            img = ue.projector_read(rows)
            on = lambda t: t.to(ref.dev, ref.dt)
            iso, e2e_hw, e2e_pub = (ref.project(on(got), hw_gelu=True).float().cpu(),
                                    ref.project(on(hw), hw_gelu=True).float().cpu(), ref.project(on(pub)).float().cpu())
        s, c = snr_db(iso, img), cos_sim(iso, img)
        proj_bad = bool(torch.isnan(img).any()) or s < args.min_snr or c < args.min_cos
        ok &= not proj_bad
        print(f"projector {tuple(img.shape)}: isolated {s:.1f} dB cos {c:.5f}{'  FAIL' if proj_bad else ''} | "
              f"end to end vs hw-gelu ref {snr_db(e2e_hw, img):.1f} dB cos {cos_sim(e2e_hw, img):.5f} | "
              f"vs published {snr_db(e2e_pub, img):.1f} dB cos {cos_sim(e2e_pub, img):.5f}")
        return img

    if vision_only:
        check_vision()
        print(f"hw ms: {hw_ms}")
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    # ------------------------------------------------------------ prompt: thin the past-frame image tokens
    ids_full = packed["tokenized_data.input_ids"][0]
    keep, keep_img, removed = thin_prompt(ids_full, grid, ref.merge, ref.image_token, args.keep_frac, THIN_EXEMPT, args.thin_seed)
    pos_full, delta_full = ref.mrope_positions(packed["tokenized_data.mm_token_type_ids"][0], grid)
    ids, pos, delta = ids_full[keep], pos_full[:, keep], delta_full + removed     # index + delta = the unthinned position
    P, K = int(ids.shape[0]), NUM_SLOTS             # every prompt token is prefilled
    print(f"prompt: {ids_full.shape[0]} tokens -> {P} after thinning ({removed} of {int(keep_img.numel())} image tokens dropped, "
          f"keep {args.keep_frac}, seed {args.thin_seed})")

    # ------------------------------------------------------------ LM setup
    packs = A.prepare_lm_if4(ref)
    ue.lm_weight_init(ref, packs)
    del packs
    ue.expert_weight_init(ref)
    ue.lora_weight_init(ref)
    ue.lm_tensor_init(P, SLOT_PAD)
    ue.slot_tensor_init(K)
    S, CAP = ue.S, ue.KV_CAP
    emb_table = ref.w[LM + "embed_tokens.weight"]

    # prompt embeddings: text rows from the host table, the KEPT image rows scattered on the device
    # from the projector output. Pad rows [P, S) repeat text rows (finite, never attended by real rows).
    is_img = ids == ref.image_token
    x = emb_table[ids.to(ref.dev)].float().cpu()
    x[is_img] = 0
    text_rows = torch.nonzero(~is_img).flatten()
    x_pad = torch.cat([x, x[text_rows[torch.arange(S - P) % len(text_rows)]]])
    ue.dma_to_accelerator_memory(ue.buf["X_A"], x_pad.to(torch.bfloat16).contiguous().flatten())
    runs, row, src = [], 0, 0           # (prompt row, image-embed row, count): runs of kept tokens
    full_img = (ids_full == ref.image_token).tolist()
    for i, kept in enumerate(keep.tolist()):
        if full_img[i]:
            if kept:
                if runs and runs[-1][0] + runs[-1][2] == row and runs[-1][1] + runs[-1][2] == src:
                    runs[-1][2] += 1
                else:
                    runs.append([row, src, 1])
            src += 1
        row += kept
    assert src == rows // MERGE2 and row == P, f"{src} image placeholders vs {rows // MERGE2} image embeddings; {row} rows vs P {P}"
    ue.lm_write_rope("ROPE_PRE", *ref.rope_cos_sin(torch.cat([pos, (torch.arange(P, S) + delta).expand(3, -1)], 1)))
    ue.lm_compile([tuple(r) for r in runs], 0, decode=False)
    ue.slot_compile()

    # ------------------------------------------------------------ the one stream: vision ... slot pass
    slots = torch.arange(CAP)
    spos = (P + delta + torch.arange(K)).expand(3, K)
    ue.dma_to_accelerator_memory(ue.buf["SLOT_EMB"], ref.slots.to(torch.bfloat16).cpu().contiguous().flatten())
    ue.lm_write_rope("ROPE_SLOT", *ref.rope_cos_sin(spos))
    ue.lm_write_mask("MASK_SLOT", K, (slots < P) | ((slots >= ue.SL0) & (slots < ue.SL0 + K)))
    ue.front_compile()
    stream_us = ue._exec("front", timeout=3600.0)
    hw_ms["stream"] = stream_us / 1e3
    print(f"\none stream (vision -> projector -> prefill -> slot pass): {stream_us / 1e6:.2f} s on the device")
    A.utilization(ue, "stream", ["front"], stream_us)
    img = check_vision()

    # prefill, checked through what it leaves behind: the prompt's K/V (the slot pass has reused the layer buffers)
    with torch.no_grad():
        embeds = ref.embed_prompt(ids, img.to(ref.dev, ref.dt)[keep_img.to(ref.dev)])
        cache = KVCache(ref.n_lm, ref.kv_heads, P + K, ref.hd, ref.dev, ref.dt)
        ref.lm_forward(embeds, pos, cache)
    print("\nLM prefill (reference = IF4 weights, fed the device's image embeddings)")
    for layer in (0, LML - 1):
        for name, store in (("KC", cache.K), ("VC", cache.V)):
            got = ue.lm_read_kv(name, layer, P)
            ok &= not bool(torch.isnan(got).any())
            report(f"{name[0].lower()} cache layer {layer}", store[layer, :, :P].float().cpu(), got)

    # the one-shot reasoning pass
    logits = ue.dma_from_accelerator_memory(ue.buf["SLOGITS"], (K, VOCAB)).float()
    with torch.no_grad():
        ref_logits = torch.nn.functional.linear(ref.slot_pass(cache, spos), ref.w["vlm.lm_head.weight"]).float().cpu()
    out, n = ref.pick_slots(logits)
    ref_out, ref_n = ref.pick_slots(ref_logits)
    agree = sum(a == b for a, b in zip(out, ref_out))
    ok &= not bool(torch.isnan(logits).any())
    print("\nslot pass (one-shot reasoning)")
    report("slot logits", ref_logits, logits)
    print(f"  device pick agrees with the reference's on {agree}/{K} slots; the expert reads {n} slots (reference: {ref_n})")
    print(f"  device tokens:    {out[:n]}\n  reference tokens: {ref_out[:ref_n]}")
    for name, store in (("KC", cache.K), ("VC", cache.V)):      # slot K/V of the last layer, where the device put them
        got = ue.dma_from_accelerator_memory(ue._kv(name, LML - 1, 0), (A.KVH, CAP, HD))[:, ue.SL0 : ue.SL0 + K].float()
        report(f"slot {name[0].lower()} layer {LML - 1}", store[LML - 1, :, P : P + K].float().cpu(), got)
    try:
        from tokenizers import Tokenizer
        text = Tokenizer.from_file(str(ref.dir / "tokenizer.json")).decode(out[: n - 1] if ref.anchor in out else out, skip_special_tokens=False)
        print("  reasoning:", text.strip())
    except Exception as exc:        # the text is cosmetic; never fail the run on it
        print(f"  (reasoning text not decoded: {exc})")

    # ------------------------------------------------------------ action expert
    # Host per Euler step: Fourier features of the current action (no sin/cos core) and the update.
    nw, n_cached = NWAY, P + n
    ue.lm_write_rope("ROPE_EXP", *ref.rope_cos_sin((n_cached + delta + torch.arange(nw)).expand(3, nw)))
    ue.lm_write_mask("MASK_EXP", nw, (slots < P) | ((slots >= ue.SL0) & (slots < ue.SL0 + n))
                     | ((slots >= ue.E0) & (slots < ue.E0 + nw)))
    x0 = torch.randn(nw, 2, generator=torch.Generator().manual_seed(args.seed))
    ts = torch.linspace(0.0, 1.0, args.steps + 1)
    xa, exp_us, v_dev = x0.clone(), 0.0, []
    for i in range(args.steps):
        f = ref.features(xa.to(ref.dev), ts[i].to(ref.dev))
        feat = torch.zeros(nw, UE_VECTOR_SIZE)
        feat[:, : f.shape[1]] = f.float().cpu()
        ue.dma_to_accelerator_memory(ue.buf["FEAT"], feat.to(torch.bfloat16).flatten())
        exp_us += ue._exec("expert")
        v = ue.dma_from_accelerator_memory(ue.buf["VOUT"], (nw, UE_VECTOR_SIZE)).float()[:, :2]
        ok &= not bool(torch.isnan(v).any())
        v_dev.append(v)
        xa = xa + (ts[i + 1] - ts[i]) * v
    hw_ms["expert"] = exp_us / 1e3
    with torch.no_grad():
        st = {}
        cache.n = n_cached          # the reference reads the same n slots the device did
        act_ref = ref.denoise(cache, delta, x0, args.steps, st).float().cpu()
    hist_xyz = packed["traj_data.ego_history_xyz"].reshape(-1, 3)
    hist_rot = packed["traj_data.ego_history_rot"].reshape(-1, 3, 3)
    xyz_dev, _ = ref.action_to_traj(xa, hist_xyz, hist_rot)
    xyz_ref, _ = ref.action_to_traj(act_ref, hist_xyz, hist_rot)
    print("\naction expert")
    v_ref = st["v_steps"].float().cpu()
    print("  v per step dB:", " ".join(f"{snr_db(v_ref[i], v_dev[i]):.0f}" for i in range(args.steps)))
    report("action", act_ref, xa, f"hw {exp_us / 1e6:.1f} s")
    A.utilization(ue, "expert", ["expert"], exp_us)
    err = float((xyz_dev - xyz_ref).abs().max())
    report("trajectory xyz", xyz_ref, xyz_dev, f"max |err| {err:.3f} m vs device-equivalent reference")
    ok &= err <= args.max_traj_err

    total_ms = sum(hw_ms.values())
    fl, us = sum(v[0] for v in ue.util.values()), sum(v[1] for v in ue.util.values())
    peak = ue.NE * 128 * 1e3 / ue._clock_period_ns / 1e3
    gflops = fl / us / 1e3 if us else 0.0
    print(f"\n{'launch':22s} {'TFLOP':>8} {'time s':>8} {'GFLOPS':>8} {'of peak':>8}")
    names = {"stream": "vision..slot pass (1)", "expert": f"expert ({args.steps} steps)"}
    for stage, (f_, u_, rate, frac) in ue.util.items():
        print(f"{names.get(stage, stage):22s} {f_ / 1e12:8.2f} {u_ / 1e6:8.2f} {rate:8.0f} {100 * frac:7.0f}%")
    print(f"\nTOTAL ({engines} engine{'s' if engines > 1 else ''}): {total_ms / 1e3:.2f} s on the device, {fl / 1e12:.2f} TFLOP "
          f"-> {gflops:.0f} GFLOPS, {100 * gflops / peak:.0f}% of the {peak:.0f} GFLOPS peak "
          f"(matmul FLOPs incl. attention; norms, RoPE and elementwise ops are not counted)")
    result = {"passed": bool(ok), "traj_max_err_m": round(err, 4), "tokens": n, "engines": engines,
              "hw_s": round(total_ms / 1e3, 2), "stage_hw_s": {k: round(v / 1e3, 3) for k, v in hw_ms.items()},
              "input": (f"{len(grids)} camera images (patch grids {'/'.join(f'{h}x{w}' for h, w in grids)}, {sum(sizes)} patches), "
                        f"prompt {int(ids_full.shape[0])} -> {P} tokens, {K} slots, expert noise seed {args.seed}"),
              "output": (f"trajectory xyz {tuple(xyz_dev.shape)}, max |err| {err:.3f} m vs device-equivalent reference; "
                         f"{n} slots read ({agree}/{K} picks agree with the reference), {args.steps} flow steps"),
              "peak_gflops": peak, "total_gflop": fl / 1e9, "avg_gflops": gflops, "avg_pct_peak": 100 * gflops / peak,
              "prefill_tokens": P, "decoded_tokens": n,
              "dram_weight_regions": [[getattr(ue, "_params_dram_base", 0), getattr(ue, "_next_params_dram_addr", 0)]]}
    print("TEST_RESULT:" + json.dumps(result))
    print("PASS" if ok else f"FAIL (gates: vision/projector snr >= {args.min_snr} dB, no NaN, trajectory max err <= {args.max_traj_err} m)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
