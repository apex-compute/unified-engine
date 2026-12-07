#!/usr/bin/env python3
"""alpamini host reference (CPU / CUDA) in plain PyTorch -- no transformers, no alpamini package.

alpamini (huggingface.co/Rohit-R-Rao/alpamini) is NVIDIA Alpamayo 2 Edge with:

  inputs     per-camera resolution: front tele full, front wide 75% side, the other four 50%
  vision     SigLIP2 tower pruned to 12 heads x 72 and MLP 3200, plus a parallel adapter per
             block: x_out += up(gelu(down(LayerNorm(x_in)))), rank 64
  prompt     past-frame image tokens thinned to 25% (random; front tele and the t0 frames keep
             all), the kept tokens at their ORIGINAL M-RoPE positions
  reasoning  one non-causal pass over 40 learned slots that see the prompt KV and each other,
             with a rank-128 LoRA on the six LM linears for that pass only. n = first slot whose
             pick is <|traj_future_start|> (+1); the expert reads the prompt + the first n slots.
  expert     same shapes as native, retrained weights

The LM, its embeddings and the lm_head are the native checkpoint's. Everything else comes from
alpamini.safetensors, laid over the native weights by name. Built on the Alpamayo 2 Edge
reference (models/alpamayo2_edge), which holds the shared math.

  # host only: synthetic 22-frame input through the whole model, prints the slots and the trajectory
  python models/apex-alpamini/alpamini_cpu_reference.py --device cuda --dtype bfloat16
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

_HERE = Path(__file__).resolve().parent
_BASE = _HERE.parent / "alpamayo2_edge"
sys.path[:0] = [str(_BASE), str(_BASE / "sim")]

import edge_inputs  # noqa: E402  (raw frames -> packed tensors; no NVIDIA package)
from alpamayo2_edge_cpu_reference import (  # noqa: E402
    AIP, EXP, LM, PROJ, STAT_KEYS, VIS, Alpamayo2EdgeRef, KVCache, apply_rope, attention, cos_sim, layer_norm,
    resolve_model_dir, rms_norm, snr_db,
)

# A2E_CONFIG: a variant of alpamini (apex_alpamini_test.py) runs this file on its own config.
CFG = json.loads(Path(os.environ.get("A2E_CONFIG") or _HERE / "alpamini_config.json").read_text())
AM = CFG["alpamini"]
CAMERA_SIDES = {int(c): s for c, s in AM.get("camera_sides", {}).items()}
KEEP_FRAC, THIN_EXEMPT, NUM_SLOTS = AM["keep_frac"], tuple(AM["thin_exempt"]), AM["num_slots"]
# prompt order: camera id ascending, then capture time; the last frame of a camera is t0
CAMERA_IDS = tuple(sorted(edge_inputs.CAMERA_FRAME_COUNTS))
FRAME_COUNTS = tuple(edge_inputs.CAMERA_FRAME_COUNTS[c] for c in CAMERA_IDS)
LORA_OPS = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
            "fc1": "mlp.fc1", "fc2": "mlp.fc2"}


def resolve_weights(path=None):
    """alpamini.safetensors: the given file / directory, else the Hugging Face cache (downloaded once)."""
    if path:
        p = Path(path).expanduser()
        return p / AM["weights_file"] if p.is_dir() else p
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(AM["hf_repo"], AM["weights_file"], local_files_only=True))
    except Exception:
        return Path(hf_hub_download(AM["hf_repo"], AM["weights_file"]))


# ----------------------------------------------------------------------------- inputs

class AlpaminiInputBuilder(edge_inputs.EdgeInputBuilder):
    """The Alpamayo 2 Edge input builder at alpamini's per-camera pixel budget (budget x side^2)."""

    def pixels(self, frame, camera):
        lo, hi = edge_inputs.CAMERA_PIXEL_BOUNDS[camera]
        side = CAMERA_SIDES.get(int(camera), 1.0) ** 2
        chw = edge_inputs.as_chw_uint8(frame)
        h, w = edge_inputs.smart_resize(chw.shape[1], chw.shape[2], self.patch * self.merge, int(lo * side), int(hi * side))
        patches, gh, gw = edge_inputs.patchify(edge_inputs.resize_bicubic_uint8(chw, h, w), self.patch, self.merge)
        x = patches.float().reshape(-1, self.patch ** 2, 3)
        x.sub_(self.mean).div_(self.std)
        return x.reshape(-1, self.patch ** 2 * 3), gh, gw


def thin_prompt(ids, grid_thw, merge, image_token, keep_frac=KEEP_FRAC, exempt=THIN_EXEMPT, seed=0):
    """Which prompt tokens stay. A past-frame (not t0) image token of a camera outside `exempt` is
    kept with probability keep_frac; everything else stays. merge: the projector's merge side, or
    one per image (a variant whose cameras merge differently).
    -> (keep over the prompt, keep over the image tokens, tokens removed)."""
    past, i = [], 0
    for cam, n in zip(CAMERA_IDS, FRAME_COUNTS):
        for k in range(n):
            t, h, w = grid_thw[i].tolist()
            m = merge[i] if isinstance(merge, (list, tuple)) else merge
            past.append(torch.full((t * (h // m) * (w // m),), k < n - 1 and cam not in exempt, dtype=torch.bool))
            i += 1
    assert i == grid_thw.shape[0], f"expected {i} images, got {grid_thw.shape[0]}"
    past = torch.cat(past)
    img_pos = (ids == image_token).nonzero().squeeze(1)
    assert past.shape[0] == img_pos.shape[0], "image placeholders do not match the grids"
    if keep_frac >= 1:
        drop = torch.zeros_like(past)
    else:
        drop = past & (torch.rand(past.shape[0], generator=torch.Generator().manual_seed(seed)) >= keep_frac)
    keep = torch.ones(ids.shape[0], dtype=torch.bool)
    keep[img_pos[drop]] = False
    return keep, ~drop, int(drop.sum())


# ----------------------------------------------------------------------------- model

class AlpaminiRef(Alpamayo2EdgeRef):
    def __init__(self, model_dir, weights=None, device="cpu", dtype=torch.float32, prefixes=None):
        """prefixes: as the base class (e.g. (VIS, PROJ) for the vision stage alone)."""
        super().__init__(model_dir, device, dtype, prefixes)
        self.weights_path = resolve_weights(weights)
        tensors = load_file(str(self.weights_path))
        lm_only = prefixes is None
        self.lora = [dict() for _ in range(self.n_lm)]
        self.lora_scale = AM["lora_alpha"] / AM["lora_rank"]
        freqs, stats = {}, {}
        for name in list(tensors):
            t = tensors.pop(name)
            if name.startswith(("vlm.", "expert.")):                    # replaces the native tensor of that name
                if prefixes is None or name.startswith(tuple(prefixes)):
                    self.w[name] = t.to(self.dev, dtype)
            elif not lm_only:
                continue
            elif name.startswith("lora."):                              # lora.<layer>.<module path>.<A|B>
                _, li, rest = name.split(".", 2)
                path, ab = rest.rsplit(".", 1)
                short = next(s for s, p in LORA_OPS.items() if p == path)
                self.lora[int(li)].setdefault(short, [None, None])[ab == "B"] = t.to(self.dev, dtype)
            elif name == "slots":
                self.slots = t.to(self.dev, dtype)
            elif name.startswith("buffer.expert.action_in_proj.") and name.endswith(".freqs"):
                freqs[name[len("buffer.expert.action_in_proj."):-len(".freqs")]] = t.float().flatten().to(self.dev)
            elif name.startswith("buffer.expert.action_space."):
                stats[name.rsplit(".", 1)[1]] = float(t.float())
        if lm_only:
            assert self.slots.shape[0] == NUM_SLOTS and all(len(d) == len(LORA_OPS) for d in self.lora)
            # the buffers the evaluated expert really held (bf16-rounded): action x0, x1, timestep
            self.freqs3 = [freqs["sinus.0"], freqs["sinus.1"], freqs["timestep_fourier_encoder"]]
            self.stats = {k: stats[k] for k in STAT_KEYS}

    # ------------------------------------------------------------------ vision (pruned + adapter)

    def vision_encode(self, pixel_values, grid_thw, stages=None, hw_gelu=False, layer_outs=None):
        """As the base tower, with the head count read off q_proj (12 x 72) and the block adapter."""
        w = self.w
        act = (lambda h: h * torch.sigmoid(1.702 * h)) if hw_gelu else (lambda h: F.gelu(h, approximate="tanh"))
        x = F.linear(pixel_values.to(self.dev, self.dt), w[VIS + "embeddings.patch_embedding.weight"], w[VIS + "embeddings.patch_embedding.bias"])
        x = x + self.vision_pos_embed(grid_thw)
        if stages is not None:
            stages["vision_embed"] = x
        sizes = [h * wd for _, h, wd in grid_thw.tolist()]
        # 72: pruning removed heads, not lanes of a head. A variant with narrower heads sets vis_head_dim.
        D = getattr(self, "vis_head_dim", None) or x.shape[-1] // self.vis_heads
        for layer in range(self.n_vis):
            p = f"{VIS}encoder.layers.{layer}."
            x_in = x
            h = layer_norm(x, w[p + "layer_norm1.weight"], w[p + "layer_norm1.bias"], self.vis_eps)
            q = F.linear(h, w[p + "self_attn.q_proj.weight"], w[p + "self_attn.q_proj.bias"])
            k = F.linear(h, w[p + "self_attn.k_proj.weight"], w[p + "self_attn.k_proj.bias"])
            v = F.linear(h, w[p + "self_attn.v_proj.weight"], w[p + "self_attn.v_proj.bias"])
            H = q.shape[-1] // D
            outs, s = [], 0
            for n in sizes:
                qi, ki, vi = (a[s : s + n].view(n, H, D).transpose(0, 1) for a in (q, k, v))
                outs.append(attention(qi, ki, vi, D ** -0.5).transpose(0, 1).reshape(n, H * D))
                s += n
            x = x + F.linear(torch.cat(outs), w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"])
            h = layer_norm(x, w[p + "layer_norm2.weight"], w[p + "layer_norm2.bias"], self.vis_eps)
            h = act(F.linear(h, w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.bias"]))
            x = x + F.linear(h, w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.bias"])
            a = p + "adapter.adapter_"
            if a + "down.weight" in w:
                h = layer_norm(x_in, w[a + "norm.weight"], w[a + "norm.bias"], 1e-6)
                h = act(F.linear(h, w[a + "down.weight"], w[a + "down.bias"]))
                x = x + F.linear(h, w[a + "up.weight"], w[a + "up.bias"])
            if layer_outs is not None:
                layer_outs.append(x)
        return layer_norm(x, w[VIS + "post_layernorm.weight"], w[VIS + "post_layernorm.bias"], self.vis_eps)

    # ------------------------------------------------------------------ LM layer with the slot LoRA

    def block(self, prefix, layer, x, cos, sin, past=None, mask=None, lora=None):
        """The base layer; lora = {q, k, v, o, fc1, fc2: (A, B)} adds scale * B A x to each linear."""
        w, p, L = self.w, f"{prefix}layers.{layer}.", x.shape[0]

        def lin(short, h):
            y = F.linear(h, w[p + LORA_OPS[short] + ".weight"])
            if lora is not None:
                A, B = lora[short]
                y = y + (F.linear(F.linear(h, A), B) * self.lora_scale).to(y.dtype)
            return y

        h = rms_norm(x, w[p + "input_layernorm.weight"], self.rms_eps)
        q = lin("q", h).view(L, self.q_heads, self.hd).transpose(0, 1)
        k = lin("k", h).view(L, self.kv_heads, self.hd).transpose(0, 1)
        v = lin("v", h).view(L, self.kv_heads, self.hd).transpose(0, 1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        K, V = (k, v) if past is None else (torch.cat([past[0], k], 1), torch.cat([past[1], v], 1))
        rep = self.q_heads // self.kv_heads
        o = attention(q, K.repeat_interleave(rep, 0), V.repeat_interleave(rep, 0), self.hd ** -0.5, mask)
        x = x + lin("o", o.transpose(0, 1).reshape(L, -1))
        h = rms_norm(x, w[p + "post_attention_layernorm.weight"], self.rms_eps)
        h = F.relu(lin("fc1", h)).square()
        return x + lin("fc2", h), k, v

    def slot_pass(self, cache, pos3):
        """The one-shot reasoning pass: the 40 slots at pos3 (3, 40) attend the cached prompt and
        each other (no mask), LoRA on. Their K/V go into the cache after the prompt; cache.n is
        left alone (the caller sets it to prompt + n). -> final-norm hidden (40, 2048)."""
        cos, sin = self.rope_cos_sin(pos3)
        x = self.slots
        for layer in range(self.n_lm):
            x, k, v = self.block(LM, layer, x, cos, sin, cache.past(layer), lora=self.lora[layer])
            cache.put(layer, k, v)
        return rms_norm(x, self.w[LM + "norm.weight"], self.rms_eps)

    def pick_slots(self, logits):
        """logits (40, vocab) -> (token per slot, n): n = slots the expert reads = up to and
        including the first <|traj_future_start|>, or all of them."""
        logits = logits.float().clone()
        for start, count in self.masked:
            logits[:, start : start + count] = float("-inf")
        if self.eos != self.anchor:
            logits[:, self.eos] = float("-inf")
        pred = logits.argmax(-1).tolist()
        return pred, (pred.index(self.anchor) + 1 if self.anchor in pred else len(pred))

    # ------------------------------------------------------------------ action expert input

    def features(self, x, t):
        """x (64, 2) noisy action, t scalar -> the 60 Fourier features (x0 | x1 | t)."""
        def enc(u, fr):
            arg = u.float()[..., None] * fr * 2 * math.pi
            return torch.cat([arg.sin(), arg.cos()], -1) * math.sqrt(2)
        return torch.cat([enc(x[:, 0], self.freqs3[0]), enc(x[:, 1], self.freqs3[1]), enc(t, self.freqs3[2]).expand(x.shape[0], -1)], -1)

    def action_in_proj(self, x, t):
        w = self.w
        f = self.features(x, t).to(self.dt)
        h = F.silu(F.linear(f, w[AIP + "encoder.trunk.0.weight"], w[AIP + "encoder.trunk.0.bias"]))
        h = rms_norm(h, w[AIP + "encoder.trunk.2.weight"], 1e-5)
        h = F.silu(F.linear(h, w[AIP + "encoder.trunk.3.weight"], w[AIP + "encoder.trunk.3.bias"]))
        h = rms_norm(h, w[AIP + "encoder.trunk.5.weight"], 1e-5)
        h = F.linear(h, w[AIP + "encoder.trunk.6.weight"], w[AIP + "encoder.trunk.6.bias"])
        return layer_norm(h, w[AIP + "norm.weight"], w[AIP + "norm.bias"], 1e-5)


def synthetic_packed(model_dir):
    """The repo's two sample photos as 22 camera frames at alpamini's resolutions."""
    return AlpaminiInputBuilder(model_dir).pack(**edge_inputs.synthetic_raw())


# ----------------------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", help="native Alpamayo2-Edge checkpoint directory (default: HF cache snapshot)")
    ap.add_argument("--weights", help="alpamini.safetensors or its directory (default: HF cache, downloaded once)")
    ap.add_argument("--inputs", help="packed.safetensors at alpamini's resolutions (default: the synthetic 22 frames)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="expert noise")
    ap.add_argument("--thin-seed", type=int, default=0)
    ap.add_argument("--keep-frac", type=float, default=KEEP_FRAC)
    ap.add_argument("--hw-gelu", action="store_true", help="vision + projector GELU = x*sigmoid(1.702x), the accelerator's activation")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    model_dir = resolve_model_dir(args.model_dir)
    m = AlpaminiRef(model_dir, args.weights, args.device, getattr(torch, args.dtype))
    print(f"loaded {len(m.w)} tensors + alpamini ({m.weights_path}) on {args.device}/{args.dtype} in {time.perf_counter() - t0:.1f}s")
    inp = load_file(args.inputs) if args.inputs else synthetic_packed(model_dir)
    ids_full, grid = inp["tokenized_data.input_ids"][0], inp["tokenized_data.image_grid_thw"]
    clock = {}

    def timed(name, fn):
        t = time.perf_counter()
        out = fn()
        if m.dev.type == "cuda":
            torch.cuda.synchronize()
        clock[name] = time.perf_counter() - t
        return out

    vis = timed("vision", lambda: m.vision_encode(inp["tokenized_data.pixel_values"], grid, hw_gelu=args.hw_gelu))
    img = timed("projector", lambda: m.project(vis, hw_gelu=args.hw_gelu))
    keep, keep_img, removed = thin_prompt(ids_full, grid, m.merge, m.image_token, args.keep_frac, seed=args.thin_seed)
    pos, delta = m.mrope_positions(inp["tokenized_data.mm_token_type_ids"][0], grid)
    ids, pos, delta = ids_full[keep], pos[:, keep], delta + removed
    P, K = ids.shape[0], NUM_SLOTS
    cache = KVCache(m.n_lm, m.kv_heads, P + K, m.hd, m.dev, m.dt)
    timed("prefill", lambda: m.lm_forward(m.embed_prompt(ids, img[keep_img.to(m.dev)]), pos, cache))
    hid = timed("slots", lambda: m.slot_pass(cache, (P + delta + torch.arange(K)).expand(3, K)))
    pred, n = m.pick_slots(F.linear(hid, m.w["vlm.lm_head.weight"]))
    cache.n = P + n
    x0 = torch.randn(m.n_way, 2, generator=torch.Generator().manual_seed(args.seed))
    action = timed("expert", lambda: m.denoise(cache, delta, x0, args.steps))
    xyz, _ = m.action_to_traj(action, inp["traj_data.ego_history_xyz"].reshape(-1, 3), inp["traj_data.ego_history_rot"].reshape(-1, 3, 3))
    print(f"{grid.shape[0]} images, {int(grid.prod(-1).sum())} patches, prompt {ids_full.shape[0]} -> {P} tokens ({removed} image tokens thinned)")
    print(f"slots: {n} of {K} read by the expert; tokens {pred[:n]}")
    tok_json = m.dir / "tokenizer.json"
    if tok_json.exists():
        from tokenizers import Tokenizer

        print("reasoning:", Tokenizer.from_file(str(tok_json)).decode(pred[: n - 1] if m.anchor in pred else pred, skip_special_tokens=False).strip())
    print("trajectory end (x, y) m:", [round(float(c), 2) for c in xyz[-1, :2]], "| " + ", ".join(f"{k} {v:.2f}s" for k, v in clock.items()))
    assert torch.isfinite(xyz).all(), "trajectory is not finite"


if __name__ == "__main__":
    main()
