#!/usr/bin/env python3
"""apex-alpamini on the accelerator as an AlpaSim backend (A2E_MODEL=apex in edge_policy.py).

Same contract as edge_device.DeviceRunner: weights and programs go to the board once, then
run(packed, seed) does one whole plan there and returns (xyz, rot, tokens). The engine class,
the weight packing and the host glue are models/apex-alpamini/apex_alpamini_test.py's (HW-proven
2026-12-03: 27.5 s a plan at 8 engines), without the reference comparisons.

Launches per plan:
  vision    vision tower + both projectors -> IMG: the full program, or with the frame cache
            only the frames no earlier plan has seen (edge_device_cached.py); the cached
            frames' image tokens are written into IMG by the host
  lm_<i>    image scatter -> prefill -> V^T build -> slot pass, one stream; compiled once per
            prompt shape (the navigation text changes the prompt length by a few tokens)
  expert    one launch per Euler step (host: Fourier features + update)

The host keeps what the test keeps: thinning (the model's fixed draw), token embeddings, RoPE
tables, masks, the slot pick, the Fourier features, the unicycle integration.

  A2E_VISION_CACHE=1     the frame cache (ApexCachedDeviceRunner)
  A2E_NOISE=release      expert start noise drawn as the apex_alpamini runtime draws it (initial_noise)
  APEX_ALPAMINI_WEIGHTS  apex-alpamini.safetensors or its directory (default ~/apex-alpamini-release)

Without the simulator (the board runs, nothing else):
  python models/alpamayo2_edge/sim/apex_device.py drive 8          # 8 plans 0.5 s apart, frame cache on
  python models/alpamayo2_edge/sim/apex_device.py drive 8 nocache  # the same, every frame through vision
  python models/alpamayo2_edge/sim/apex_device.py replay <dump dir> [plan indices]   # plans saved by a sim drive
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ALPAMINI = HERE.parents[1] / "apex-alpamini"
for p in (str(ALPAMINI), str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["ALPAMINI_VARIANT"] = "apex"         # alpamini_test (and the base port under it) load apex-alpamini's config

from edge_device import DeviceRunner                    # noqa: E402
from edge_device_cached import CachedDeviceRunner       # noqa: E402

def initial_noise(n, seed):
    """x0 for the flow-matching expert, (n, 2) on the CPU.

    A2E_NOISE=release draws it the way the apex_alpamini runtime does (decode.sample): CUDA generator,
    randn(1, n, 2), seed A2E_NOISE_SEED (default 0, what predict() passes) for every plan. The trajectory
    depends strongly on x0, so this is what makes a drive here comparable to one run with the release
    runtime. Default: the per-plan CPU draw used so far (seed = the driver's plan seed)."""
    if os.environ.get("A2E_NOISE") == "release":
        g = torch.Generator(device="cuda").manual_seed(int(os.environ.get("A2E_NOISE_SEED", 0)))
        return torch.randn(1, n, 2, device="cuda", generator=g).reshape(n, 2).cpu()
    return torch.randn(n, 2, generator=torch.Generator().manual_seed(int(seed)))


LM_STREAM = ("scatter_img", "prefill", "build_vt", "load_slots", "slots")      # one launch, this order


def apex_inputs(model_dir=None):
    """The input builder at apex-alpamini's camera grids and merges (host only, no device layer)."""
    from apex_alpamini_cpu_reference import ApexInputBuilder
    from edge_inputs import default_model_dir

    return ApexInputBuilder(model_dir or default_model_dir())


class ApexDeviceRunner(DeviceRunner):
    def __init__(self, model_dir, sample, ref_device="cuda", steps=None):
        """sample: one packed input (apex_inputs().pack) -- fixes the image grids and the first
        prompt shape to compile for."""
        import apex_alpamini_test as X          # the engine class + 4-bit packs; imports the device layer
        import user_dma_core
        from alpamini_cpu_reference import LM, NUM_SLOTS
        from apex_alpamini_cpu_reference import ApexAlpaminiRef

        self.X, self.T = X, X.A
        T = self.T
        dev = os.environ.get("A2E_DEV", T.CFG["defaults"]["dev"])
        self.steps = steps or T.CFG["action_expert"]["flow_steps"]
        t0 = time.time()
        user_dma_core.set_dma_device(dev)
        user_dma_core.configure_clock_from_hardware()
        cores = getattr(user_dma_core, "ANDROMEDA_CORE_COUNT", None) or 1
        engines = int(os.environ.get("A2E_ENGINES", cores))
        ref_device = torch.device(ref_device)
        dtype = torch.bfloat16 if ref_device.type == "cuda" else torch.float32
        self.ref = ref = ApexAlpaminiRef(model_dir, None, device=ref_device, dtype=dtype)
        print(f"[device] apex-alpamini weights: {ref.weights_path}", flush=True)
        grid = sample["tokenized_data.image_grid_thw"].long()
        self.grids = [(int(h), int(w)) for _, h, w in grid.tolist()]
        self.rows = sum(h * w for h, w in self.grids)
        self.merges = ref.merges(grid)

        ue = self.ue = X.ApexAlpamini_UnifiedEngine(dev=dev, engines=engines)
        ue.defer = set(LM_STREAM)               # compiled as one stream per prompt shape (_programs)
        ue.vision_weight_init(ref, sorted(set(self.grids)))
        ue.vision_tensor_init(self.grids)
        ue.set_image_merges(self.merges)
        ue.projector_init(ref)
        self._compile_vision()
        packs = X.prepare_lm_packs(ref)         # the LM straight from the file's 4-bit codes; IF4 lm_head
        ue.lm_weight_init(ref, packs)
        del packs
        ue.expert_weight_init(ref)
        ue.lora_weight_init(ref)
        self.emb_table = ref.w[LM + "embed_tokens.weight"]
        ids, pos, delta, runs = self._prompt(sample)
        ue.lm_tensor_init(ids.shape[0], X.M.SLOT_PAD)
        ue.slot_tensor_init(NUM_SLOTS)
        ue.dma_to_accelerator_memory(ue.buf["SLOT_EMB"], ref.slots.to(torch.bfloat16).cpu().contiguous().flatten())
        self.cache, self.lm_cost = {}, 0
        self.cooldown, self.idle_from = float(os.environ.get("A2E_COOLDOWN", 0)), None   # idle seconds between plans
        self._programs(ids.shape[0], runs)
        print(f"[device] {engines} engines ready in {time.time() - t0:.0f} s (prompt {ids.shape[0]} tokens after thinning, "
              f"S {ue.S}, {ue.total_tokens} image tokens)", flush=True)

    # ---------------------------------------------------------------- program memory

    def _workers(self):
        return self.ue.sched.workers if self.ue.sched else []

    def _used(self):
        return [self.ue.get_program_dram_addr()] + [w.get_program_dram_usage() for w in self._workers()]

    def _free(self):
        """Program bytes left on the engine with the least."""
        return min([self.ue.program_limit - self.ue.get_program_dram_addr()]
                   + [self.T.PRIVATE_ISA_BYTES - w.get_program_dram_usage() for w in self._workers()])

    # ---------------------------------------------------------------- prompt

    def _prompt(self, packed):
        """Thinned prompt (the model's fixed draw) -> (ids, M-RoPE positions, delta, image runs).
        runs: [(prompt row, image-token row in IMG, count)] of the kept image tokens."""
        from alpamini_cpu_reference import thin_prompt
        from apex_alpamini_cpu_reference import KEEP_FRAC, THIN_EXEMPT, THIN_SEED

        ref = self.ref
        grid = packed["tokenized_data.image_grid_thw"].long()
        ids_full = packed["tokenized_data.input_ids"][0]
        keep, _, removed = thin_prompt(ids_full, grid, self.merges, ref.image_token, KEEP_FRAC, THIN_EXEMPT, THIN_SEED)
        pos_full, delta_full = ref.mrope_positions(packed["tokenized_data.mm_token_type_ids"][0], grid)
        ids, pos, delta = ids_full[keep], pos_full[:, keep], delta_full + removed     # index + delta = the unthinned position
        runs, row, src = [], 0, 0
        for is_img, kept in zip((ids_full == ref.image_token).tolist(), keep.tolist()):
            if is_img:
                if kept:
                    if runs and runs[-1][0] + runs[-1][2] == row and runs[-1][1] + runs[-1][2] == src:
                        runs[-1][2] += 1
                    else:
                        runs.append([row, src, 1])
                src += 1
            row += kept
        assert src == self.ue.total_tokens, f"{src} image placeholders vs {self.ue.total_tokens} image tokens"
        return ids, pos, delta, [tuple(r) for r in runs]

    def _programs(self, P, runs):
        """The LM stream for this prompt shape -> its program name; compiled the first time it is seen.
        The expert does not depend on the prompt: compiled with the first shape, kept."""
        ue = self.ue
        key = (P, tuple(runs))
        if key not in self.cache:
            sl0 = -(-P // self.T.UE_VECTOR_SIZE) * self.T.UE_VECTOR_SIZE
            if P + 1 + self.X.M.SLOT_PAD > ue.S or sl0 + self.T.UE_VECTOR_SIZE > ue.S:
                raise RuntimeError(f"a {P}-token prompt does not fit the buffers sized at start-up (S = {ue.S})")
            if self.lm_cost and self._free() < self.lm_cost * 1.1:
                raise RuntimeError(f"program memory full: {self._free() / 2**20:.0f} MB left, a prompt shape needs "
                                   f"{self.lm_cost / 2**20:.0f} MB ({len(self.cache)} shapes compiled)")
            t0, before = time.time(), self._used()
            ue.P, ue.SL0 = P, sl0
            ue.lm_compile(list(runs), 0, decode=False)
            ue.slot_compile()
            ue.defer.add("expert")
            name = f"lm_{len(self.cache)}"
            ue._compile(name, lambda: [ue.emit[n]() for n in LM_STREAM], parallel=True)
            self.cache[key] = (name, sl0)
            cost = max(a - b for a, b in zip(self._used(), before))
            self.lm_cost = max(self.lm_cost, cost)
            print(f"[device] LM stream for a {P}-token prompt compiled in {time.time() - t0:.0f} s "
                  f"({cost / 2**20:.0f} MB on the fullest engine, {self._free() / 2**20:.0f} MB left)", flush=True)
        name, ue.SL0 = self.cache[key]
        ue.P = P
        return name

    # ---------------------------------------------------------------- one plan

    @torch.no_grad()
    def run(self, packed, seed):
        """packed dict -> (xyz (64, 3), rot (64, 3, 3), slot tokens the expert read, anchor last)."""
        ue, T, ref = self.ue, self.T, self.ref
        b, V64 = ue.buf, T.UE_VECTOR_SIZE
        f = Path.home() / "a2e_cooldown"            # a number of seconds in this file overrides A2E_COOLDOWN, live
        cooldown = float(f.read_text()) if f.exists() else self.cooldown
        if self.idle_from is not None and cooldown:
            time.sleep(max(0.0, self.idle_from + cooldown - time.time()))
        t_wall, ms = time.time(), {}
        grid = packed["tokenized_data.image_grid_thw"].long()
        assert [(int(h), int(w)) for _, h, w in grid.tolist()] == self.grids, "image sizes changed since start-up"
        ids, pos, delta, runs = self._prompt(packed)
        P = int(ids.shape[0])
        name = self._programs(P, runs)
        S, CAP, K = ue.S, ue.KV_CAP, ue.K

        self._vision(packed, ms)                    # image tokens of every frame -> IMG

        # prompt rows: text from the host table, kept image rows scattered on the device; pad rows repeat text rows
        is_img = ids == ref.image_token
        x = self.emb_table[ids.to(self.emb_table.device)].float().cpu()
        x[is_img] = 0
        text_rows = torch.nonzero(~is_img).flatten()
        x_pad = torch.cat([x, x[text_rows[torch.arange(S - P) % len(text_rows)]]])
        ue.dma_to_accelerator_memory(b["X_A"], x_pad.to(torch.bfloat16).contiguous().flatten())
        ue.lm_write_rope("ROPE_PRE", *ref.rope_cos_sin(torch.cat([pos, (torch.arange(P, S) + delta).expand(3, -1)], 1)))
        slots = torch.arange(CAP)
        ue.lm_write_rope("ROPE_SLOT", *ref.rope_cos_sin((P + delta + torch.arange(K)).expand(3, K)))
        ue.lm_write_mask("MASK_SLOT", K, (slots < P) | ((slots >= ue.SL0) & (slots < ue.SL0 + K)))
        ms["prefill+slots"] = ue._exec(name, timeout=600.0) / 1e3

        logits = ue.dma_from_accelerator_memory(b["SLOGITS"], (K, T.VOCAB)).float()
        assert not bool(torch.isnan(logits).any()), "NaN slot logits from the device"
        out, n = ref.pick_slots(logits)

        # action expert: host Fourier features + Euler update around one device step
        nw, n_cached = T.NWAY, P + n
        ue.lm_write_rope("ROPE_EXP", *ref.rope_cos_sin((n_cached + delta + torch.arange(nw)).expand(3, nw)))
        ue.lm_write_mask("MASK_EXP", nw, (slots < P) | ((slots >= ue.SL0) & (slots < ue.SL0 + n))
                         | ((slots >= ue.E0) & (slots < ue.E0 + nw)))
        xa = initial_noise(nw, seed)
        ts, us = torch.linspace(0.0, 1.0, self.steps + 1), 0.0
        for i in range(self.steps):
            feat_ = ref.features(xa.to(ref.dev), ts[i].to(ref.dev))
            feat = torch.zeros(nw, V64)
            feat[:, : feat_.shape[1]] = feat_.float().cpu()
            ue.dma_to_accelerator_memory(b["FEAT"], feat.to(torch.bfloat16).flatten())
            us += ue._exec("expert")
            v = ue.dma_from_accelerator_memory(b["VOUT"], (nw, V64)).float()[:, :2]
            assert not bool(torch.isnan(v).any()), "NaN velocity from the device"
            xa = xa + (ts[i + 1] - ts[i]) * v
        ms["expert"] = us / 1e3
        xyz, rot = ref.action_to_traj(xa, packed["traj_data.ego_history_xyz"].reshape(-1, 3),
                                      packed["traj_data.ego_history_rot"].reshape(-1, 3, 3))
        tokens = list(out[:n]) + ([] if out[n - 1] == ref.anchor else [ref.anchor])
        print(f"[device] inference {sum(ms.values()) / 1e3:.1f} s on the board (" + ", ".join(f"{k} {v / 1e3:.1f}" for k, v in ms.items())
              + f"), {time.time() - t_wall:.0f} s wall, prompt {P}, {n} slots", flush=True)
        self.idle_from = time.time()
        return xyz, rot, tokens


class ApexCachedDeviceRunner(CachedDeviceRunner, ApexDeviceRunner):
    """The frame cache of edge_device_cached.py on apex-alpamini: a frame seen in an earlier plan
    (same pixels) has its image tokens written into IMG by the host; only new frames run the tower
    and their projector. Program memory for new-frame sets stops short of what two more prompt
    shapes need."""

    def _program(self, new):
        if new not in self.sets and self._free() < self.full_cost + 2 * self.lm_cost:
            return None
        return super()._program(new)


class ApexHostBackend:
    """apex-alpamini on the GPU (the published model: bf16 weights as the file dequantizes them,
    native lm_head): BACKENDS=host, for a drive to compare the board's with. No device layer."""

    def __init__(self, model_dir=None, device="cuda", steps=None):
        from apex_alpamini_cpu_reference import ApexAlpaminiRef
        from edge_inputs import default_model_dir

        device = torch.device(device)
        self.m = ApexAlpaminiRef(model_dir or default_model_dir(), None, device,
                                 torch.bfloat16 if device.type == "cuda" else torch.float32)
        self.steps = steps or 10

    @torch.no_grad()
    def run(self, packed, seed):
        from alpamini_cpu_reference import NUM_SLOTS, KVCache, thin_prompt
        from apex_alpamini_cpu_reference import KEEP_FRAC, THIN_EXEMPT, THIN_SEED

        m, t0 = self.m, time.time()
        ids_full, grid = packed["tokenized_data.input_ids"][0], packed["tokenized_data.image_grid_thw"]
        img = m.project(m.vision_encode(packed["tokenized_data.pixel_values"], grid), grid)
        keep, keep_img, removed = thin_prompt(ids_full, grid, m.merges(grid), m.image_token, KEEP_FRAC, THIN_EXEMPT, THIN_SEED)
        pos, delta = m.mrope_positions(packed["tokenized_data.mm_token_type_ids"][0], grid)
        ids, pos, delta = ids_full[keep], pos[:, keep], delta + removed
        P, K = ids.shape[0], NUM_SLOTS
        cache = KVCache(m.n_lm, m.kv_heads, P + K, m.hd, m.dev, m.dt)
        m.lm_forward(m.embed_prompt(ids, img[keep_img.to(m.dev)]), pos, cache)
        hid = m.slot_pass(cache, (P + delta + torch.arange(K)).expand(3, K))
        out, n = m.pick_slots(torch.nn.functional.linear(hid, m.w["vlm.lm_head.weight"]))
        cache.n = P + n
        x0 = initial_noise(m.n_way, seed)
        action = m.denoise(cache, delta, x0, self.steps)
        xyz, rot = m.action_to_traj(action, packed["traj_data.ego_history_xyz"].reshape(-1, 3),
                                    packed["traj_data.ego_history_rot"].reshape(-1, 3, 3))
        print(f"[host] apex-alpamini plan in {time.time() - t0:.1f} s, prompt {P}, {n} slots", flush=True)
        return xyz, rot, list(out[:n]) + ([] if out[n - 1] == m.anchor else [m.anchor])


# ----------------------------------------------------------------------------- without the simulator

def _drive_raw(plan, step_us=500_000, t_start_us=4_000_000):
    """Plan `plan` of a synthetic drive, one plan per step_us: every capture time has its own
    image (a sample photo shifted by the time and the camera), so a frame repeats across plans
    exactly when its camera and capture time do -- the frame cache sees the reuse pattern of the
    simulator (10 of 22 frames from the fifth plan on)."""
    from edge_inputs import synthetic_raw

    raw = synthetic_raw(t_start_us + plan * step_us, "Continue straight")
    for i, (frame, cam, t) in enumerate(zip(raw["frames"], raw["camera_ids"], raw["timestamps_us"])):
        raw["frames"][i] = np.roll(frame, ((t // 100_000) * 7, cam * 37), axis=(1, 0))
    return raw


def cli():
    builder = apex_inputs()
    model_dir = builder.dir
    args = sys.argv[1:]
    if args[:1] == ["replay"] and len(args) > 1:       # replay <dump dir> [plan indices]: board vs the dumped plans
        files = sorted(Path(args[1]).glob("plan_*.pt"))
        files = [files[int(i)] for i in args[2:]] or files
        Runner = ApexCachedDeviceRunner if os.environ.get("A2E_VISION_CACHE", "1") == "1" else ApexDeviceRunner
        runner = Runner(model_dir, torch.load(files[0], weights_only=False)["packed"])
        for f in files:
            d = torch.load(f, weights_only=False)
            xyz, _, out = runner.run(d["packed"], d["seed"])
            xyz, ref = xyz.float().cpu(), d["xyz"].float()
            print(f"[replay] {f.stem}: tokens {'same' if list(out) == list(d['tokens']) else 'DIFFER'}, "
                  f"max |xyz err| {float((xyz - ref).abs().max()):.3f} m, nav {d['nav_text']!r}", flush=True)
        return
    if args[:1] != ["drive"]:
        sys.exit(__doc__)
    n = int(args[1]) if len(args) > 1 else 8
    Runner = ApexDeviceRunner if "nocache" in args else ApexCachedDeviceRunner
    raws = [_drive_raw(i) for i in range(n)]
    runner = Runner(model_dir, builder.pack(**raws[0]))
    times = []
    for i, raw in enumerate(raws):
        t = time.time()
        xyz, _, out = runner.run(builder.pack(**raw), seed=1000 + i)
        times.append(time.time() - t)
        print(f"[drive] plan {i}: end point ({float(xyz[-1, 0]):.2f}, {float(xyz[-1, 1]):+.2f}) m, "
              f"reasoning {builder.tokenizer.decode(out[:-1]).strip()!r}", flush=True)
    print(f"[drive] {Runner.__name__}: wall per plan {', '.join(f'{t:.1f}' for t in times)} s "
          f"(board times are on the [device] lines)")


if __name__ == "__main__":
    cli()
