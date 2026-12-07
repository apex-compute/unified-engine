#!/usr/bin/env python3
"""apex-alpamini host reference (CPU / CUDA) in plain PyTorch -- no transformers, no apex_alpamini package.

apex-alpamini (~/apex-alpamini-release) is alpamini refit for the Apex Compute unified engine.
Against alpamini (alpamini_cpu_reference.py, which this file builds on):

  inputs     every camera is resized to a fixed patch grid: side / rear 6x12, front wide 15x24,
             front tele 21x36. The two front cameras then lose their top patch row (14x24, 20x36)
             so a 2x2 merge divides them.
  vision     12 heads x 64 lanes (q / k / v 768 wide), MLP 3200, rank-64 block adapters, and the
             accelerator's GELU x * sigmoid(1.702 x) everywhere (the model was trained with it).
  projector  two of them: 3x3 merge, 10368 -> 8192 -> 2048, for the side / rear cameras
             (0, 2, 3, 5); 2x2 merge, 4608 -> 11520 -> 2048, for the front cameras (1, 6).
             An image's patches are packed in blocks of its own merge.
  LM         the native layers with the MLP narrowed 9216 -> 6144, frozen.
  weights    tower, projectors and LM linears are stored 4-bit: `<linear>.codes` int8 = 2 x level,
             `.scale` bf16 per 64-weight block, `.int` uint8 (1 = levels -8..7, 0 = the FP4 set
             0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6). weight = bf16(codes / 2 * scale).
  thinning   25% of the past-frame image tokens kept, front tele exempt, a FIXED draw (seed 1000).

One-shot reasoning (40 slots, slot LoRA) and the action expert are alpamini's. The LM token
embeddings and the lm_head are the native checkpoint's.

  # host only: synthetic 22-frame input through the whole model, prints the slots and the trajectory
  python models/apex-alpamini/apex_alpamini_cpu_reference.py --device cuda --dtype bfloat16
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

_HERE = Path(__file__).resolve().parent
_BASE = _HERE.parent / "alpamayo2_edge"
sys.path[:0] = [str(_HERE), str(_BASE), str(_BASE / "sim")]
os.environ["A2E_CONFIG"] = str(_HERE / "apex_alpamini_config.json")     # before alpamini_cpu_reference reads its config

import edge_inputs  # noqa: E402  (raw frames -> packed tensors; no NVIDIA package)
from alpamayo2_edge_cpu_reference import (  # noqa: E402
    LM, PROJ, STAT_KEYS, VIS, Alpamayo2EdgeRef, KVCache, cos_sim, layer_norm, resolve_model_dir, snr_db,
)
from alpamini_cpu_reference import AM, CFG, LORA_OPS, NUM_SLOTS, AlpaminiRef, thin_prompt  # noqa: E402

assert AM.get("variant") == "apex", "alpamini_cpu_reference was imported on another variant's config before this file"
PROJ_FRONT = "vlm.model.projector_front."
BLOCK = 64                                                  # weights per 4-bit scale block
GRIDS = {int(c): tuple(g) for c, g in AM["grids"].items()}  # camera -> (patch rows, patch columns) it is resized to
SIDE_MERGE, FRONT_MERGE, FRONT_CAMS = AM["merge"], AM["front_merge"], tuple(AM["front_cams"])
KEEP_FRAC, THIN_EXEMPT, THIN_SEED = AM["keep_frac"], tuple(AM["thin_exempt"]), AM["thin_seed"]


def camera_merge(camera):
    return FRONT_MERGE if int(camera) in FRONT_CAMS else SIDE_MERGE


def tower_grid(camera):
    """(patch rows, patch columns) the tower sees: the resize grid less the top rows its merge cannot use."""
    h, w = GRIDS[int(camera)]
    return h - h % camera_merge(camera), w


# tower grid -> merge. The shapes of the two merges never coincide, so an image's grid names its projector.
GRID_MERGE = {}
for _cam in GRIDS:
    assert GRID_MERGE.setdefault(tower_grid(_cam), camera_merge(_cam)) == camera_merge(_cam), "one grid, two merges"


def resolve_weights(path=None):
    """apex-alpamini.safetensors: the given file / directory, else APEX_ALPAMINI_WEIGHTS, else the release directory."""
    p = Path(path or os.environ.get("APEX_ALPAMINI_WEIGHTS") or AM["weights_dir"]).expanduser()
    p = p / AM["weights_file"] if p.is_dir() else p
    if not p.exists():
        raise FileNotFoundError(f"{p}: apex-alpamini weights not found (pass --weights or set APEX_ALPAMINI_WEIGHTS)")
    return p


def dequant(codes, scale):
    """4-bit weight: int8 codes (N, K) = 2 x level, bf16 scale (N, K / 64) -> bf16 (N, K), as the model ran it."""
    n = codes.shape[0]
    return (codes.float().view(n, -1, BLOCK) / 2 * scale.float()[..., None]).view(n, -1).to(torch.bfloat16)


# ----------------------------------------------------------------------------- inputs

class ApexInputBuilder(edge_inputs.EdgeInputBuilder):
    """The Alpamayo 2 Edge input builder at apex-alpamini's fixed per-camera grids and merges."""

    def pixels(self, frame, camera):
        """-> (patches (n, 768) in blocks of the camera's merge, patch rows, patch columns, merge)."""
        (gh, gw), m = GRIDS[int(camera)], camera_merge(camera)
        chw = edge_inputs.resize_bicubic_uint8(edge_inputs.as_chw_uint8(frame), gh * self.patch, gw * self.patch)
        chw = chw[:, (gh % m) * self.patch :]               # the front cameras drop their top patch row
        patches, gh, gw = edge_inputs.patchify(chw, self.patch, m)
        x = patches.float().reshape(-1, self.patch ** 2, 3)
        x.sub_(self.mean).div_(self.std)
        return x.reshape(-1, self.patch ** 2 * 3), gh, gw, m

    def pack(self, frames, camera_ids, timestamps_us, ego_history_xyz, ego_history_rot, nav_text):
        """As the base pack, with each image's placeholder count from its own merge."""
        import numpy as np

        camera_ids = [int(c) for c in camera_ids]
        timestamps_us = [int(t) for t in timestamps_us]
        counts = {c: camera_ids.count(c) for c in set(camera_ids)}
        if len(frames) != edge_inputs.NUM_FRAMES or counts != edge_inputs.CAMERA_FRAME_COUNTS:
            raise ValueError(f"need frames per camera id {edge_inputs.CAMERA_FRAME_COUNTS}, got {counts}")
        xyz = torch.as_tensor(np.asarray(ego_history_xyz), dtype=torch.float32).reshape(-1, 3)
        rot = torch.as_tensor(np.asarray(ego_history_rot), dtype=torch.float32).reshape(-1, 3, 3)
        if xyz.shape[0] != edge_inputs.HISTORY_STEPS or rot.shape[0] != edge_inputs.HISTORY_STEPS:
            raise ValueError(f"ego history must be {edge_inputs.HISTORY_STEPS} poses")
        order = edge_inputs.canonical_order(camera_ids, timestamps_us)
        cams, stamps = [camera_ids[i] for i in order], [timestamps_us[i] for i in order]
        pixel_values, grids, tokens = [], [], []
        for i, cam in zip(order, cams):
            p, gh, gw, m = self.pixels(frames[i], cam)
            pixel_values.append(p)
            grids.append([1, gh, gw])
            tokens.append(gh * gw // m ** 2)
        text = edge_inputs.build_prompt(cams, stamps, tokens, nav_text)
        ids = torch.tensor(self.tokenizer(text, add_special_tokens=False)["input_ids"], dtype=torch.int64)
        types = (ids == self.image_token).long()
        pad = ids == self.history_pad
        assert int(pad.sum()) == (edge_inputs.HISTORY_STEPS - 1) * 3, "history placeholders were not tokenized one-to-one"
        ids = ids.masked_scatter(pad, edge_inputs.history_token_ids(xyz, self.history_id0))
        return {
            "tokenized_data.input_ids": ids[None],
            "tokenized_data.attention_mask": torch.ones_like(ids)[None],
            "tokenized_data.mm_token_type_ids": types[None],
            "tokenized_data.image_grid_thw": torch.tensor(grids, dtype=torch.int64),
            "tokenized_data.pixel_values": torch.cat(pixel_values),
            "traj_data.ego_history_xyz": xyz[None, None].contiguous(),
            "traj_data.ego_history_rot": rot[None, None].contiguous(),
        }


def synthetic_packed(model_dir):
    """The repo's two sample photos as 22 camera frames at apex-alpamini's grids."""
    return ApexInputBuilder(model_dir).pack(**edge_inputs.synthetic_raw())


# ----------------------------------------------------------------------------- model

class ApexAlpaminiRef(AlpaminiRef):
    def __init__(self, model_dir, weights=None, device="cpu", dtype=torch.float32, vision_only=False):
        """Native checkpoint: config, LM token embeddings, lm_head. Everything else: the apex-alpamini file.
        vision_only: the tower and the two projectors alone.
        self.q4[name] = (codes, scale, int flags) of every LM linear, for the device's 4-bit packs."""
        native = ("none",) if vision_only else (LM + "embed_tokens.", "vlm.lm_head.")
        Alpamayo2EdgeRef.__init__(self, model_dir, device, dtype, native)
        self.weights_path = resolve_weights(weights)
        self.vis_head_dim = AM["vis_head_dim"]
        self.lora = [dict() for _ in range(self.n_lm)]
        self.lora_scale = AM["lora_alpha"] / AM["lora_rank"]
        self.q4, freqs, stats = {}, {}, {}
        vision = (VIS, PROJ, PROJ_FRONT)
        with safe_open(str(self.weights_path), framework="pt", device="cpu") as f:
            self.arch = json.loads(f.metadata()["arch"])
            assert self.arch.get("format") == AM["format"], f"weights format {self.arch.get('format')}, expected {AM['format']}"
            for key in ("grids", "merge", "front_merge", "front_cams", "vis_head_dim", "num_slots", "lora_rank", "lora_alpha",
                        "keep_frac", "thin_exempt"):
                assert self.arch[key] == AM[key], f"weights file {key} = {self.arch[key]}, config says {AM[key]}"
            assert self.arch["hw_gelu"], "this reference runs the hardware GELU only"
            for name in f.keys():
                if name.endswith((".scale", ".int")):
                    continue
                quant = name.endswith(".codes")
                src = name[: -len(".codes")] if quant else name
                dst = LM + src[len("lm."):] if src.startswith("lm.") else src
                if vision_only and not dst.startswith(vision):
                    continue
                if quant:                                               # a 4-bit linear -> the bf16 weight the model ran
                    codes, scale = f.get_tensor(name), f.get_tensor(src + ".scale")
                    if dst.startswith(LM):
                        self.q4[dst] = (codes, scale, f.get_tensor(src + ".int"))
                    self.w[dst] = dequant(codes.to(self.dev), scale.to(self.dev)).to(dtype)
                elif dst.startswith(("vlm.", "expert.")):
                    self.w[dst] = f.get_tensor(name).to(self.dev, dtype)
                elif name.startswith("lora."):                          # lora.<layer>.<module path>.<A|B>
                    _, li, rest = name.split(".", 2)
                    path, ab = rest.rsplit(".", 1)
                    short = next(s for s, p in LORA_OPS.items() if p == path)
                    self.lora[int(li)].setdefault(short, [None, None])[ab == "B"] = f.get_tensor(name).to(self.dev, dtype)
                elif name == "slots":
                    self.slots = f.get_tensor(name).to(self.dev, dtype)
                elif name.startswith("buffer.expert.action_in_proj.") and name.endswith(".freqs"):
                    freqs[name[len("buffer.expert.action_in_proj."):-len(".freqs")]] = f.get_tensor(name).float().flatten().to(self.dev)
                elif name.startswith("buffer.expert.action_space."):
                    stats[name.rsplit(".", 1)[1]] = float(f.get_tensor(name).float())
        mlp = self.w[f"{VIS}encoder.layers.0.mlp.fc1.weight"].shape[0]
        assert mlp == CFG["vision"]["intermediate_size"], f"vision MLP {mlp} in the file, {CFG['vision']['intermediate_size']} in the config"
        if not vision_only:
            assert self.slots.shape[0] == NUM_SLOTS and all(len(d) == len(LORA_OPS) for d in self.lora)
            lm_mlp = self.w[f"{LM}layers.0.mlp.fc1.weight"].shape[0]
            assert lm_mlp == CFG["lm"]["intermediate_size"], f"LM MLP {lm_mlp} in the file, {CFG['lm']['intermediate_size']} in the config"
            self.freqs3 = [freqs["sinus.0"], freqs["sinus.1"], freqs["timestep_fourier_encoder"]]
            self.stats = {k: stats[k] for k in STAT_KEYS}

    # ------------------------------------------------------------------ per-image merge

    @staticmethod
    def merges(grid_thw):
        """Merge side of every image, from its tower grid."""
        return [GRID_MERGE[(h, w)] for _, h, w in grid_thw.tolist()]

    def vision_pos_embed(self, grid_thw):
        """The base table resize, each image in blocks of its own merge."""
        pe = self.w[VIS + "embeddings.position_embedding.weight"].float()
        side = int(round(pe.shape[0] ** 0.5))
        pe = pe.reshape(side, side, -1).permute(2, 0, 1)[None]
        out, memo = [], {}
        for (t, h, wd), m in zip(grid_thw.tolist(), self.merges(grid_thw)):
            if (h, wd) not in memo:
                r = F.interpolate(pe, size=(h, wd), mode="bilinear", align_corners=False, antialias=True)
                r = r[0].permute(1, 2, 0).reshape(h // m, m, wd // m, m, -1)
                memo[(h, wd)] = r.transpose(1, 2).reshape(h * wd, -1).to(self.dt)
            out.append(memo[(h, wd)].repeat(t, 1))
        return torch.cat(out)

    def vision_encode(self, pixel_values, grid_thw, stages=None, hw_gelu=True, layer_outs=None):
        """alpamini's tower at 64-lane heads. The hardware GELU is this model's own activation."""
        return super().vision_encode(pixel_values, grid_thw, stages=stages, hw_gelu=True, layer_outs=layer_outs)

    def project(self, vis, grid_thw):
        """(patches, 1152) of the images in grid_thw -> (tokens, 2048): each image through the
        projector of its merge; the m x m patches of a block are adjacent rows."""
        w, out, s = self.w, [], 0
        for (t, h, wd), m in zip(grid_thw.tolist(), self.merges(grid_thw)):
            n, p = t * h * wd, PROJ_FRONT if m == FRONT_MERGE else PROJ
            x = layer_norm(vis[s : s + n], w[p + "norm.weight"], w[p + "norm.bias"], 1e-6)
            x = F.linear(x.reshape(-1, m * m * vis.shape[-1]), w[p + "linear_fc1.weight"], w[p + "linear_fc1.bias"])
            out.append(F.linear(x * torch.sigmoid(1.702 * x), w[p + "linear_fc2.weight"], w[p + "linear_fc2.bias"]))
            s += n
        assert s == vis.shape[0], f"{vis.shape[0]} patch rows for grids that hold {s}"
        return torch.cat(out)

    def mrope_positions(self, mm_types, grid_thw):
        """As the base: text advances all three axes; an image holds t, spans h / w over ITS token
        grid, then advances by the longer side of that grid. -> (pos (3, L), delta)."""
        types = mm_types.tolist()
        L = len(types)
        pos = torch.zeros(3, L, dtype=torch.long)
        grids = iter(zip(grid_thw.tolist(), self.merges(grid_thw)))
        cur = i = 0
        while i < L:
            j = i
            while j < L and types[j] == types[i]:
                j += 1
            if types[i] == 0:
                pos[:, i:j] = torch.arange(j - i) + cur
                cur += j - i
            else:
                (t, h, wd), m = next(grids)
                gh, gw = h // m, wd // m
                assert j - i == t * gh * gw, "image placeholder count does not match its grid"
                pos[0, i:j] = cur
                pos[1, i:j] = (torch.arange(gh) + cur).view(gh, 1).expand(gh, gw).reshape(-1)
                pos[2, i:j] = (torch.arange(gw) + cur).view(1, gw).expand(gh, gw).reshape(-1)
                cur += max(gh, gw)
            i = j
        return pos, int(pos.max()) + 1 - L


# ----------------------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", help="native Alpamayo2-Edge checkpoint directory (default: HF cache snapshot)")
    ap.add_argument("--weights", help=f"apex-alpamini.safetensors or its directory (default: {AM['weights_dir']})")
    ap.add_argument("--inputs", help="packed.safetensors at apex-alpamini's grids (default: the synthetic 22 frames)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--steps", type=int, default=CFG["action_expert"]["flow_steps"])
    ap.add_argument("--seed", type=int, default=0, help="expert noise")
    ap.add_argument("--thin-seed", type=int, default=THIN_SEED)
    ap.add_argument("--keep-frac", type=float, default=KEEP_FRAC)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    model_dir = resolve_model_dir(args.model_dir)
    m = ApexAlpaminiRef(model_dir, args.weights, args.device, getattr(torch, args.dtype))
    print(f"loaded {len(m.w)} tensors from {m.weights_path} + native embeddings on {args.device}/{args.dtype} in {time.perf_counter() - t0:.1f}s")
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

    vis = timed("vision", lambda: m.vision_encode(inp["tokenized_data.pixel_values"], grid))
    img = timed("projector", lambda: m.project(vis, grid))
    keep, keep_img, removed = thin_prompt(ids_full, grid, m.merges(grid), m.image_token, args.keep_frac, THIN_EXEMPT, args.thin_seed)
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
    print(f"{grid.shape[0]} images, {int(grid.prod(-1).sum())} patches, {img.shape[0]} image tokens, "
          f"prompt {ids_full.shape[0]} -> {P} tokens ({removed} image tokens thinned)")
    print(f"slots: {n} of {K} read by the expert; tokens {pred[:n]}")
    tok_json = m.dir / "tokenizer.json"
    if tok_json.exists():
        from tokenizers import Tokenizer

        print("reasoning:", Tokenizer.from_file(str(tok_json)).decode(pred[: n - 1] if m.anchor in pred else pred, skip_special_tokens=False).strip())
    print("trajectory end (x, y) m:", [round(float(c), 2) for c in xyz[-1, :2]], "| " + ", ".join(f"{k} {v:.2f}s" for k, v in clock.items()))
    assert torch.isfinite(xyz).all(), "trajectory is not finite"


if __name__ == "__main__":
    main()
