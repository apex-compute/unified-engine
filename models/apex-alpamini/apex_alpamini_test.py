#!/usr/bin/env python3
"""apex-alpamini on the accelerator (FPGA path), 1..N engines.

apex-alpamini (~/apex-alpamini-release) is alpamini refit for this accelerator, so this file is
a thin layer over alpamini_test.py (the engine class with the one-shot slot pass) and, under it,
models/alpamayo2_edge/alpamayo2_edge_test.py (vision / projector / prefill / expert emitters),
all driven by apex_alpamini_config.json. What is different from alpamini:

Vision tower (the base emitters, which follow the config's widths)
  * 12 heads x 64: q / k / v are 768 wide, so o_proj reads whole 64-lane blocks and needs no pad
    (alpamini: 864 -> 896). q / k still land in 128-lane slots through the strip write-back, the
    path proven with 72-lane heads; --head-lanes 64 drops the 64 pad lanes (score matmul over
    64 instead of 128; not yet run on a board).
  * Three image shapes: 20x36 (front tele), 14x24 (front wide), 6x12 (the other four cameras).
  * The model's own activation is the hardware GELU, so the reference IS the published model:
    there is no separate "vs published" column any more.
  * The file stores the tower and the projectors 4-bit. They are uploaded as their dequantized
    bf16 weights (bit-identical to what the model was evaluated with) and run on the bf16
    emitters.

Projectors: two (stage "vision" early rounds and stage "projector")
  * 2x2 merge, 4608 -> 11520 -> 2048, for the front cameras: the base projector, Strassen fc2.
  * 3x3 merge, 10368 -> 8192 -> 2048, for the side / rear cameras (8 tokens an image).
  * An image's tokens are no longer its patch rows / 4, so every image carries its token offset
    and its merge; a projector call always stays inside one image.

LM
  * MLP 6144, run as two 3072 halves (the native 9216 runs as two 4608 halves): same op table.
  * The file's 4-bit codes are re-packed into the device's IF4 bytes with no re-quantization
    (int blocks carry a negative scale, FP4 blocks a positive one), so the device and the
    reference hold the same LM weights by construction. Only the lm_head is quantized here.

Prompt thinning, the one-shot slot pass with its LoRA, the single instruction stream
(vision -> projector -> image scatter -> prefill -> V^T build -> slot pass) and the action
expert (one launch per Euler step) are alpamini's: see alpamini_test.py.

Usage (from the repo root):
  python models/apex-alpamini/apex_alpamini_test.py                              # the whole model, every engine
  python models/apex-alpamini/alpamini_test.py --variant apex                    # the same, through the variant selector
  python models/apex-alpamini/apex_alpamini_test.py --engines 1                  # single engine
  python models/apex-alpamini/apex_alpamini_test.py --stop-at vision --images 4  # debug: tower + projectors on 4 images
  python models/apex-alpamini/apex_alpamini_test.py --staged vision --image-index 3 --stop-after L0.out
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "alpamayo2_edge"))
sys.path.insert(0, _HERE)
os.environ["ALPAMINI_VARIANT"] = "apex"         # alpamini_test (and the base port under it) load this variant's config

import torch
from safetensors.torch import load_file

import alpamini_test as M              # alpamini's engine class (slot pass + LoRA), on this variant's config
import user_dma_core
from user_dma_core import UE_VECTOR_SIZE

from apex_alpamini_cpu_reference import (   # host oracle + inputs; no hardware in there
    FRONT_MERGE, GRID_MERGE, PROJ_FRONT, SIDE_MERGE, THIN_EXEMPT, THIN_SEED, ApexAlpaminiRef, synthetic_packed,
)
from alpamini_cpu_reference import LM, NUM_SLOTS, PROJ, KVCache, cos_sim, resolve_model_dir, snr_db, thin_prompt

A = M.A                                # the base port: emitters, on this variant's config
assert M.VARIANT == "apex", f"alpamini_test loaded variant {M.VARIANT!r} (--variant on the command line must be apex)"
CFG = A.CFG
LH, LML, LI, HD, VOCAB, VH, NWAY, BPE, PJ_OUT = A.LH, A.LML, A.LI, A.HD, A.VOCAB, A.VH, A.NWAY, A.BPE, A.PJ_OUT


class ApexAlpamini_UnifiedEngine(M.Alpamini_UnifiedEngine):

    # ---------------------------------------------------------------- images: tokens per merge

    def set_image_merges(self, merges):
        """After vision_tensor_init. merges: merge side of every image, in prompt order."""
        tok = 0
        for im, m in zip(self.images, merges):
            assert im["n"] % (m * m) == 0, f"{im['n']} patches do not merge {m}x{m}"
            im["merge"], im["tok_off"], im["tokens"] = m, tok, im["n"] // (m * m)
            tok += im["tokens"]
        self.total_tokens = tok

    def image_tokens(self, i):
        """Image i -> (first token, token count) in IMG."""
        return self.images[i]["tok_off"], self.images[i]["tokens"]

    # ---------------------------------------------------------------- projectors

    def projector_init(self, ref):
        """Both projectors in bf16, keyed by merge side. fc2 of the front one (the base shape,
        11520 -> 2048) gets the Strassen weights; the side one projects 8 tokens an image and stays plain."""
        w, st = ref.w, self._store
        self.pj = {}
        for m, p in ((SIDE_MERGE, PROJ), (FRONT_MERGE, PROJ_FRONT)):
            hid, k = w[p + "linear_fc1.weight"].shape
            assert k == m * m * VH and tuple(w[p + "linear_fc2.weight"].shape) == (PJ_OUT, hid), f"projector {p}: unexpected shapes"
            assert k % UE_VECTOR_SIZE == 0 and hid % UE_VECTOR_SIZE == 0, f"projector {p}: widths must be whole 64-lane blocks"
            front = (k, hid) == (A.PJ_IN, A.PJ_HID)
            self.pj[m] = {"m2": m * m, "K": k, "HID": hid,
                          "ln_w": st(w[p + "norm.weight"]), "ln_b": st(w[p + "norm.bias"]),
                          "fc1": st(w[p + "linear_fc1.weight"]), "fc1_b": st(w[p + "linear_fc1.bias"]),
                          "fc2": st(w[p + "linear_fc2.weight"]), "fc2_b": st(w[p + "linear_fc2.bias"]),
                          "st_fc2": self._st_node(w[p + "linear_fc2.weight"], w[p + "linear_fc2.bias"],
                                                  getattr(self, "pj_level", 0), "SV") if front else None}
        assert all(im["merge"] in self.pj for im in self.images)
        self.pj_hid = max(pw["HID"] for pw in self.pj.values())     # hidden slot of a token; a call's rows sit packed at its own width from its first slot
        self.buf["PJ_LN"] = self._alloc(self.total_real * VH)
        self.buf["PJ_HID"] = self._alloc(self.total_tokens * self.pj_hid)
        self.buf["IMG"] = self._alloc(self.total_tokens * PJ_OUT)
        shapes = ", ".join(f"{m}x{m}: {pw['K']} -> {pw['HID']} -> {PJ_OUT}" for m, pw in sorted(self.pj.items()))
        print(f"projectors stored ({shapes}): params DRAM {self.get_params_dram_usage() / 2**20:.0f} MB")

    def projector_compile(self, rows=None):
        """The image tokens vision_compile's round did not already project (plan_images), split evenly."""
        planned = sum(self.images[i]["tokens"] for a in self.assign for i in a)
        done = sum(self.image_tokens(i)[1] for a in self.early for i in a) + sum(n for l in self.late for _, n in l)
        assert done == planned, f"{done} tokens planned vs {planned}"
        self._compile("projector", lambda: self.emit_late(self.late), parallel=True)

    def emit_projector(self, E, t0, n):
        """Tokens [t0, t0 + n) -- always inside ONE image -- on engine E: that image's projector on
        the tokens' m x m patch rows of VIS_OUT -> IMG. The base emitter with the patch-row
        address, the widths and the weights taken from the image's merge."""
        im = next(im for im in self.images if im["tok_off"] <= t0 < im["tok_off"] + im["tokens"])
        assert t0 + n <= im["tok_off"] + im["tokens"], "a projector call must stay inside one image"
        b, pw, ue = self.buf, self.pj[im["merge"]], E.ue
        m2, K, HID = pw["m2"], pw["K"], pw["HID"]
        row0 = im["out_off"] + (t0 - im["tok_off"]) * m2            # first patch row of token t0
        a_vis, a_ln = b["OUT"] + row0 * VH * BPE, b["PJ_LN"] + row0 * VH * BPE
        a_hid, a_img = b["PJ_HID"] + t0 * self.pj_hid * BPE, b["IMG"] + t0 * PJ_OUT * BPE
        self._flops_acc += 2 * n * K * HID + 2 * n * HID * PJ_OUT
        ue.reset_isa_reg_counter()
        r_tok = ue.alloc_isa_reg()
        ue.generate_instruction_add_set(r_tok, n)
        ue.layer_norm_core_dram(M=n * m2, N=VH, A_DRAM_ADDR=a_vis, OUTPUT_DRAM_ADDR=a_ln,
                                GAMMA_DRAM_ADDR=pw["ln_w"], BETA_DRAM_ADDR=pw["ln_b"],
                                epsilon=A.PROJ_LN_EPS)   # reference projector norm eps (1e-6)
        ue.matmat_mul_core(M=n, K=K, N=HID, A_DRAM_ADDR=a_ln, B_DRAM_ADDR=pw["fc1"], OUTPUT_DRAM_ADDR=a_hid,
                           C_DRAM_ADDR=pw["fc1_b"], bias_mode="broadcast_N", gelu_enable=True, gpr_M_reg=r_tok)
        fc2 = lambda rows, a, o, r: ue.matmat_mul_core(M=rows, K=HID, N=PJ_OUT, A_DRAM_ADDR=a, B_DRAM_ADDR=pw["fc2"],
                                                       OUTPUT_DRAM_ADDR=o, C_DRAM_ADDR=pw["fc2_b"], bias_mode="broadcast_N", gpr_M_reg=r)
        if pw["st_fc2"] is None or n < A.ST_MIN_ROWS:
            fc2(n, a_hid, a_img, r_tok)
            return
        self._flops_acc -= 2 * n * HID * PJ_OUT             # counted by _st_rows / the tail below instead
        keep, E.r_M = E.r_M, None
        for r0 in range(0, n, A.PJ_ST_ROWS):                # Strassen in bounded row blocks; an odd row runs plain
            rows = min(A.PJ_ST_ROWS, n - r0)
            E.r_M = ue.alloc_isa_reg()
            ue.generate_instruction_add_set(E.r_M, rows)

            def native(m, a, o):
                self._flops_acc += 2 * m * HID * PJ_OUT
                fc2(m, a, o, E.r_M)
            if rows < A.ST_MIN_ROWS:
                native(rows, a_hid + r0 * HID * BPE, a_img + r0 * PJ_OUT * BPE)
            else:
                self._st_rows(E, rows, HID, PJ_OUT, a_hid + r0 * HID * BPE, pw["st_fc2"], a_img + r0 * PJ_OUT * BPE, native)
            ue.release_isa_reg()
        E.r_M = keep

    def projector_read(self, image_ids):
        """The image tokens of image_ids, in that order: (tokens, 2048)."""
        img = self.dma_from_accelerator_memory(self.buf["IMG"], (self.total_tokens, PJ_OUT)).float()
        return torch.cat([img[t0 : t0 + n] for t0, n in map(self.image_tokens, image_ids)])


# ----------------------------------------------------------------------------- host weight prep

_FP4_INDEX = torch.full((13,), -1, dtype=torch.int16)       # |2 x level| of the FP4 set -> its magnitude code 0..7
for _i, _c in enumerate((0, 1, 2, 3, 4, 6, 8, 12)):
    _FP4_INDEX[_c] = _i


def q4_pack(codes, scale, is_int):
    """The file's 4-bit linear -> the device's IF4 pack (data bytes, scale bytes, N, K), the layout
    quant_lib.quantize("if4") writes, with nothing re-quantized. codes int8 (N, K) = 2 x level;
    scale bf16 (N, K / 64); is_int uint8 (N, K / 64). Nibble: an int block's level in two's
    complement; an FP4 block's magnitude code 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6) + 8 when negative.
    The scale's sign picks the decode on the device: negative = int, positive = FP4."""
    n, k = codes.shape
    c = codes.to(torch.int16)
    use_int = is_int.bool()
    mag = _FP4_INDEX[c.abs().clamp(max=12).long()]
    wide = use_int.repeat_interleave(UE_VECTOR_SIZE, 1)
    assert not bool(((c % 2 != 0) & wide).any()) and not bool(((mag < 0) & ~wide).any()), "codes outside the 4-bit level sets"
    assert bool((scale.float() > 0).all()), "4-bit scales must be positive (the device reads the sign as the level set)"
    nib = torch.where(wide, (c >> 1) & 0xF, mag + 8 * (c < 0)).to(torch.uint8)
    data = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous().numpy().tobytes()
    s = torch.where(use_int, -scale.float(), scale.float()).to(torch.bfloat16).contiguous()
    return data, s.view(torch.int16).numpy().tobytes(), n, k


def prepare_lm_packs(ref):
    """IF4 packs keyed as the base lm_weight_init wants them: the 28 layers straight from the
    file's codes (fc1 as two row halves, fc2 as two input-column halves; 64-aligned, blocks
    intact), and the lm_head quantized here. The reference already holds the layers' dequantized
    weights (the same bits); the lm_head's dequantized weight is installed into it."""
    import quant_lib
    t0, half, packs = time.time(), LI // 2, {}
    hb = half // UE_VECTOR_SIZE
    for li in range(LML):
        p = f"{LM}layers.{li}."
        for short, name in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj")):
            packs[f"{li}.{short}"] = q4_pack(*ref.q4[p + name + ".weight"])
        c, s, f = ref.q4[p + "mlp.fc1.weight"]
        assert tuple(c.shape) == (LI, LH), f"LM fc1 {tuple(c.shape)}, config says {(LI, LH)}"
        for i in range(2):
            rows = slice(i * half, (i + 1) * half)
            packs[f"{li}.fc1.{i}"] = q4_pack(c[rows], s[rows], f[rows])
        c, s, f = ref.q4[p + "mlp.fc2.weight"]
        for i in range(2):
            packs[f"{li}.fc2.{i}"] = q4_pack(c[:, i * half : (i + 1) * half], s[:, i * hb : (i + 1) * hb], f[:, i * hb : (i + 1) * hb])
    print(f"IF4 packs of the LM layers made from the file's 4-bit codes in {time.time() - t0:.0f}s")

    # lm_head: native weight, quantized by this port. The native port's pack cache holds the same head.
    own = Path(_HERE) / "apex_alpamini_bin" / "head_if4.pt"
    shared = Path(A._HERE) / "alpamayo2_edge_bin" / "lm_if4.pt"
    name = "vlm.lm_head.weight"
    if own.exists():
        packs["head"] = torch.load(own, weights_only=False)
        print(f"lm_head IF4 pack loaded from {own}")
    elif shared.exists():
        packs["head"] = torch.load(shared, weights_only=False)["head"]
        own.parent.mkdir(exist_ok=True)
        torch.save(packs["head"], own)          # next run loads the head alone, not the native port's whole pack file
        print(f"lm_head IF4 pack loaded from {shared}")
    else:
        t0, t = time.time(), ref.w[name]
        data, scale = quant_lib.quantize("if4", t.float().cpu().to(torch.bfloat16).contiguous(), block_size=64)
        packs["head"] = (data, scale, t.shape[0], t.shape[1])
        own.parent.mkdir(exist_ok=True)
        torch.save(packs["head"], own)
        print(f"lm_head IF4 pack built in {time.time() - t0:.0f}s -> {own}")
    data, scale, n, k = packs["head"]
    assert (n, k) == tuple(ref.w[name].shape), f"lm_head pack {(n, k)} vs the checkpoint's {tuple(ref.w[name].shape)}"
    ref.w[name] = quant_lib.dequant("if4", data, scale, n, k).to(ref.w[name].device, ref.w[name].dtype)
    return packs


# ----------------------------------------------------------------------------- driver

def report(name, ref, got, extra=""):
    s, c = snr_db(ref, got), cos_sim(ref, got)
    print(f"  {name:22s} {str(tuple(got.shape)):>16s}  snr {s:6.1f} dB  cos {c:.5f}  {extra}")
    return s, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["apex"], default="apex", help="(set by alpamini_test.py --variant apex)")
    ap.add_argument("--dev", default=CFG["defaults"]["dev"])
    ap.add_argument("--engines", default="max", help="engine count, or 'max' = every core the bitstream reports")
    ap.add_argument("--inputs", default=None, help="packed.safetensors at apex-alpamini's grids (default: the repo's "
                                                   "two sample photos as 22 camera frames)")
    ap.add_argument("--model-dir", default=None, help="native Alpamayo2-Edge checkpoint directory (default: HF cache)")
    ap.add_argument("--weights", default=None, help=f"apex-alpamini.safetensors or its directory (default: "
                                                    f"APEX_ALPAMINI_WEIGHTS, else {CFG['alpamini']['weights_dir']})")
    ap.add_argument("--ref-device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stop-at", choices=["vision", "expert"], default="expert",
                    help="vision: debug run of the tower + projectors alone (their own programs)")
    ap.add_argument("--images", type=int, default=None, help="with --stop-at vision: run only the first K images")
    ap.add_argument("--staged", choices=["vision"], default=None,
                    help="one image op by op with NaN + per-layer SNR checks, single engine")
    ap.add_argument("--image-index", type=int, default=0, help="image for --staged vision")
    ap.add_argument("--stop-after", default=None, help="--staged: stop after this label, e.g. L0.attn_h0 / L0.out")
    ap.add_argument("--head-lanes", type=int, choices=(128, 64), default=CFG["vision"]["head_dim_padded"],
                    help="lanes of a vision head's q / k slot. 128: the 64 real lanes + 64 zero (the path proven with "
                         "72-lane heads). 64: no pad lanes, half the score matmul (not yet run on a board)")
    ap.add_argument("--causal-blocks", type=int, default=8)
    ap.add_argument("--strassen-level", type=int, default=None, choices=(0, 1, 2, 3))
    ap.add_argument("--strassen-ops", default=None,
                    help=f"comma list of {', '.join(A.ST_ALL_OPS)}; default {','.join(A.ST_DEFAULT_OPS)}")
    ap.add_argument("--keep-frac", type=float, default=CFG["alpamini"]["keep_frac"], help="past-frame image tokens kept")
    ap.add_argument("--thin-seed", type=int, default=THIN_SEED, help="seed of the past-frame token choice (the model's fixed draw)")
    ap.add_argument("--steps", type=int, default=CFG["action_expert"]["flow_steps"])
    ap.add_argument("--seed", type=int, default=0, help="expert noise")
    ap.add_argument("--min-snr", type=float, default=20.0, help="vision / projector gate vs the reference (dB)")
    ap.add_argument("--min-cos", type=float, default=0.99)
    ap.add_argument("--max-traj-err", type=float, default=0.5, help="gate: max |xyz error| vs the device-equivalent reference (m)")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true", help="not supported: this script always compiles")
    args = ap.parse_args()
    if args.run_from_bin:
        sys.exit("--run-from-bin: apex_alpamini_test.py has no program-image cache (it always compiles)")
    vision_only = args.stop_at == "vision" or args.staged == "vision"
    if args.strassen_level is not None or args.strassen_ops is not None:
        A.ST_LEVEL = 1 if args.strassen_level is None else args.strassen_level
        A.ST_OPS = (tuple(o for o in args.strassen_ops.split(",") if o) if args.strassen_ops else A.ST_DEFAULT_OPS) if A.ST_LEVEL else ()
    assert all(o in A.ST_ALL_OPS for o in A.ST_OPS), f"--strassen-ops: unknown entry in {A.ST_OPS}"
    if A.ST_LEVEL:
        print(f"Strassen level {A.ST_LEVEL} on {', '.join(A.ST_OPS)}")
    A.VDP = args.head_lanes             # every base emitter reads the slot width when it runs
    assert A.VDP >= A.VD and A.VDP % UE_VECTOR_SIZE == 0

    model_dir = resolve_model_dir(args.model_dir)
    packed = load_file(args.inputs) if args.inputs else synthetic_packed(model_dir)
    pixels = packed["tokenized_data.pixel_values"].float()
    grid = packed["tokenized_data.image_grid_thw"].long()
    grids = [(int(h), int(w)) for _, h, w in grid.tolist()]
    assert all(g in GRID_MERGE for g in grids), f"input grids {sorted(set(grids))} are not this model's {sorted(GRID_MERGE)}"
    sizes = [h * w for h, w in grids]
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    print(f"input {args.inputs or 'synthetic (2 sample photos as 22 frames)'}: {len(grids)} images, {sum(sizes)} patches, "
          f"grids {sorted(set(grids), reverse=True)}")

    # Oracle = the host reference made device-equivalent. The tower, the projectors and the LM
    # layers already are (hardware GELU, the file's 4-bit weights); the lm_head follows below.
    dtype = torch.bfloat16 if args.ref_device.startswith("cuda") else torch.float32
    ref = ApexAlpaminiRef(model_dir, args.weights, device=args.ref_device, dtype=dtype, vision_only=vision_only)
    merges = ref.merges(grid)
    print(f"apex-alpamini weights: {ref.weights_path}")
    image_ids = [args.image_index] if args.staged == "vision" else list(range(len(grids)))[: args.images if vision_only else None]

    def reference(i):
        stages, layers = {}, []
        out = ref.vision_encode(pixels[starts[i] : starts[i] + sizes[i]], grid[i : i + 1], stages=stages, layer_outs=layers)
        return stages["vision_embed"], layers, out

    user_dma_core.set_dma_device(args.dev)
    user_dma_core.configure_clock_from_hardware()
    cores = getattr(user_dma_core, "ANDROMEDA_CORE_COUNT", None) or 1
    engines = 1 if args.staged else (cores if args.engines == "max" else int(args.engines))
    assert 1 <= engines <= cores, f"--engines {engines} but the bitstream reports {cores} core(s)"
    print(f"engines: {engines} of {cores}")
    ue = ApexAlpamini_UnifiedEngine(dev=args.dev, engines=engines)
    mhz = 1e3 / ue._clock_period_ns
    print(f"clock {mhz:.1f} MHz -> raw peak {engines * 128 * mhz / 1e3:.1f} GFLOPS ({engines} x 128 FLOP/cycle)")
    ue.causal_blocks = args.causal_blocks
    if not vision_only:
        ue.defer = set(A.FRONT)         # every stage up to the slot pass is part of the one stream
    ue.vision_weight_init(ref, sorted(set(grids)))
    ue.vision_tensor_init(grids)
    ue.set_image_merges(merges)
    ue.vision_upload_pixels(pixels)

    if args.staged == "vision":
        with torch.no_grad():
            emb, layers, out = reference(args.image_index)
        ue.vision_run_staged(args.image_index, emb, layers, out, stop_after=args.stop_after)
        return

    ok, hw_ms = True, {}
    ue.projector_init(ref)

    # ------------------------------------------------------------ vision + projectors
    ue.vision_compile(image_ids)
    ue.projector_compile()
    if vision_only:
        hw_ms["vision"] = ue._exec("vision", timeout=3600.0) / 1e3
        hw_ms["projector"] = ue._exec("projector") / 1e3
        A.utilization(ue, "vision", ["vision"], hw_ms["vision"] * 1e3)
        A.utilization(ue, "projector", ["projector"], hw_ms["projector"] * 1e3)

    def check_vision():         # read the vision / projector outputs back and gate them; -> image tokens of image_ids
        nonlocal ok
        print(f"\n{'image':>5} {'grid':>6} {'merge':>5} | vs reference: {'snr dB':>7} {'cos':>8}")
        want, got = [], []
        with torch.no_grad():
            for i in image_ids:
                dev_out = ue.vision_read(i)
                r = reference(i)[2].float().cpu()
                want.append(r); got.append(dev_out)
                s, c = snr_db(r, dev_out), cos_sim(r, dev_out)
                bad = bool(torch.isnan(dev_out).any()) or s < args.min_snr or c < args.min_cos
                ok &= not bad
                print(f"{i:5d} {grids[i][0]:>3}x{grids[i][1]:<2} {merges[i]:>3}x{merges[i]} | {s:21.1f} {c:8.5f}{'  FAIL' if bad else ''}")
            want, got = torch.cat(want), torch.cat(got)
            print(f"\nall {len(image_ids)} images: vs reference {snr_db(want, got):.1f} dB cos {cos_sim(want, got):.5f}")
            # Projectors: isolated (reference projectors fed the DEVICE vision output) and end to end.
            img = ue.projector_read(image_ids)
            on = lambda t: t.to(ref.dev, ref.dt)
            sub = grid[image_ids]
            iso, e2e = ref.project(on(got), sub).float().cpu(), ref.project(on(want), sub).float().cpu()
        s, c = snr_db(iso, img), cos_sim(iso, img)
        proj_bad = bool(torch.isnan(img).any()) or s < args.min_snr or c < args.min_cos
        ok &= not proj_bad
        print(f"projectors {tuple(img.shape)}: isolated {s:.1f} dB cos {c:.5f}{'  FAIL' if proj_bad else ''} | "
              f"end to end {snr_db(e2e, img):.1f} dB cos {cos_sim(e2e, img):.5f}")
        first = [sum(ue.images[j]["tokens"] for j in image_ids[:k]) for k in range(len(image_ids))]     # row of each image in img
        for m in sorted(set(merges[i] for i in image_ids)):     # the two projectors apart
            sel = torch.cat([torch.arange(a, a + ue.images[i]["tokens"]) for a, i in zip(first, image_ids) if merges[i] == m])
            print(f"  {m}x{m} merge, {len(sel)} tokens: isolated {snr_db(iso[sel], img[sel]):.1f} dB cos {cos_sim(iso[sel], img[sel]):.5f}")
        return img

    if vision_only:
        check_vision()
        print(f"hw ms: {hw_ms}")
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    # ------------------------------------------------------------ prompt: thin the past-frame image tokens
    ids_full = packed["tokenized_data.input_ids"][0]
    keep, keep_img, removed = thin_prompt(ids_full, grid, merges, ref.image_token, args.keep_frac, THIN_EXEMPT, args.thin_seed)
    pos_full, delta_full = ref.mrope_positions(packed["tokenized_data.mm_token_type_ids"][0], grid)
    ids, pos, delta = ids_full[keep], pos_full[:, keep], delta_full + removed     # index + delta = the unthinned position
    P, K = int(ids.shape[0]), NUM_SLOTS             # every prompt token is prefilled
    print(f"prompt: {ids_full.shape[0]} tokens -> {P} after thinning ({removed} of {int(keep_img.numel())} image tokens dropped, "
          f"keep {args.keep_frac}, seed {args.thin_seed})")

    # ------------------------------------------------------------ LM setup
    packs = prepare_lm_packs(ref)
    ue.lm_weight_init(ref, packs)
    del packs
    ue.expert_weight_init(ref)
    ue.lora_weight_init(ref)
    ue.lm_tensor_init(P, M.SLOT_PAD)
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
    runs, row, src = [], 0, 0           # (prompt row, image-token row, count): runs of kept tokens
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
    assert src == ue.total_tokens and row == P, f"{src} image placeholders vs {ue.total_tokens} image tokens; {row} rows vs P {P}"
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
    print(f"\none stream (vision -> projectors -> prefill -> slot pass): {stream_us / 1e6:.2f} s on the device")
    A.utilization(ue, "stream", ["front"], stream_us)
    img = check_vision()

    # prefill, checked through what it leaves behind: the prompt's K/V (the slot pass has reused the layer buffers)
    with torch.no_grad():
        embeds = ref.embed_prompt(ids, img.to(ref.dev, ref.dt)[keep_img.to(ref.dev)])
        cache = KVCache(ref.n_lm, ref.kv_heads, P + K, ref.hd, ref.dev, ref.dt)
        ref.lm_forward(embeds, pos, cache)
    print("\nLM prefill (reference = the file's 4-bit weights, fed the device's image tokens)")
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
              "input": (f"{len(grids)} camera images (patch grids {'/'.join(f'{h}x{w}' for h, w in grids)}, {sum(sizes)} patches, "
                        f"{ue.total_tokens} image tokens), prompt {int(ids_full.shape[0])} -> {P} tokens, {K} slots, "
                        f"expert noise seed {args.seed}"),
              "output": (f"trajectory xyz {tuple(xyz_dev.shape)}, max |err| {err:.3f} m vs device-equivalent reference; "
                         f"{n} slots read ({agree}/{K} picks agree with the reference), {args.steps} flow steps"),
              "peak_gflops": peak, "total_gflop": fl / 1e9, "avg_gflops": gflops, "avg_pct_peak": 100 * gflops / peak,
              "prefill_tokens": P, "decoded_tokens": n, "vision_head_lanes": args.head_lanes,
              "dram_weight_regions": [[getattr(ue, "_params_dram_base", 0), getattr(ue, "_next_params_dram_addr", 0)]]}
    print("TEST_RESULT:" + json.dumps(result))
    print("PASS" if ok else f"FAIL (gates: vision/projector snr >= {args.min_snr} dB, no NaN, trajectory max err <= {args.max_traj_err} m)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
