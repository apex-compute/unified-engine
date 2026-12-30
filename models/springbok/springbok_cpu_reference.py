#!/usr/bin/env python3
"""comma.ai Springbok ("big_driving_supercombo") host reference in plain PyTorch.

The released artifact is a single stateful ONNX graph (fp16, opset 20, 382M params). This
file is the same forward pass written out by hand, with the weights read straight from the
ONNX initializers, so each stage can be lifted onto the engine separately. Stages:

  queues     img queue (2 cams x 5 frames), desire queue (132), feature queue (128); all 20 Hz
  vision     ConvNeXt-XL, depths 3/3/27/3, dims 256/512/1024/2048, 24-ch stem (2 cams x
             2 frames x YUV420 6-plane, 128x256), head LN + 1x1 conv -> 32 tokens x 512 (4x8)
  point      mean of the 32 tokens -> 2 residual MLPs -> lane lines, road edges, meta,
             desire_pred, pose, road_transform, wide_from_device_euler   (current frame only)
  temporal   x2 (off_policy, on_policy), separate weights: 9 frames at 5 Hz x 32 tokens = 288
             tokens, + temporal/spatial pos + desire + traffic + action_t embeddings ->
             4 layers x 512, 8 heads x 64, qk-LayerNorm attention, token-causal, GELU(tanh)
             MLP 1024 -> last token -> heads
               off_policy: plan (33 x 15, mean+std), lead, lead_prob, desire_state
               on_policy:  action (lat accel, long accel; mean+std)   <- the RL-tuned head

  # parity against onnxruntime on random inputs, carrying the queues over several steps
  python models/springbok/springbok_cpu_reference.py --onnx big_driving_supercombo.onnx --check
  python models/springbok/springbok_cpu_reference.py --onnx ... --check --device cuda --dtype fp16
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

HF_URL = ("https://huggingface.co/commaai/openpilot_driving_models/resolve/main/"
          "f835f455-7196-4230-b07e-b2108db6ffb5/24576/big_driving_supercombo.onnx")

DEPTHS, DIMS = (3, 3, 27, 3), (256, 512, 1024, 2048)
N_TOK, D = 32, 512            # tokens per frame (4 x 8), token width
N_FRAMES, STRIDE = 9, 4       # temporal context: 9 frames, every 4th model step (5 Hz)
N_HIST = 33                   # feature/desire history points at 5 Hz (32 past + current)
DESIRE_WIN = 25               # desire history points fed per frame (5 s)
HEADS, HEAD_DIM = 8, 64

# Layout of the flat `outputs` vector (the ONNX metadata `output_slices`).
OUTPUT_SLICES = {
    "lane_lines": (0, 528), "lane_lines_prob": (528, 536), "road_edges": (536, 800),
    "meta": (800, 855), "desire_pred": (855, 887), "pose": (887, 899),
    "wide_from_device_euler": (899, 905), "road_transform": (905, 917), "plan": (917, 1907),
    "lead": (1907, 2051), "lead_prob": (2051, 2054), "desire_state": (2054, 2062),
    "action": (2062, 2066), "hidden_state": (2066, 18450), "pad": (18450, 18452),
}


def load_weights(onnx_path):
    """ONNX initializers -> ({name: tensor}, {layernorm prefix: eps}).

    The exporter left Linear weights that feed a MatMul, the ConvNeXt layer-scale gammas and
    the temporal position table unnamed; they are named here from the graph around them.
    Linear weights are returned as [out, in].
    """
    if str(onnx_path).endswith(".pt"):             # cache written by --save-weights (no onnx needed)
        cached = torch.load(onnx_path, map_location="cpu")
        return cached["W"], cached["eps"]
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(onnx_path).graph
    init = {i.name: i for i in graph.initializer}
    consumers = {}
    for node in graph.node:
        for x in node.input:
            consumers.setdefault(x, []).append(node)

    def arr(name):
        return torch.from_numpy(numpy_helper.to_array(init[name]).copy())

    W = {n[len("model."):]: arr(n) for n in init if n.startswith("model.")}
    eps, last = {}, None
    for node in graph.node:
        named = [x[len("model."):] for x in node.input if x.startswith("model.")]
        anon = [x for x in node.input if x in init and not x.startswith("model.")]
        key = None
        if node.op_type == "LayerNormalization":
            eps[named[0][:-len(".weight")]] = next(a.f for a in node.attribute if a.name == "epsilon")
        elif node.op_type == "MatMul" and anon:
            bias = [x for n in consumers[node.output[0]] if n.op_type == "Add"
                    for x in n.input if x.startswith("model.") and x.endswith(".bias")]
            if bias:
                key = bias[0][len("model."):-len("bias")] + "weight"
            elif last.endswith((".norm.weight", ".norm.bias")):
                key = last.rsplit(".norm.", 1)[0] + ".c_fc.weight"
            elif last.endswith(".c_fc.weight"):
                key = last[:-len("c_fc.weight")] + "c_proj.weight"
            elif last.endswith(".net.0.bias"):
                key = last[:-len("0.bias")] + "2.weight"
            else:
                raise ValueError(f"cannot name MatMul weight {anon[0]} after {last}")
            W[key] = arr(anon[0]).T.contiguous()
        elif node.op_type == "Mul" and anon and last and ".blocks." in last and list(init[anon[0]].dims)[2:] == [1, 1]:
            key = last.split(".mlp.")[0] + ".gamma"
            W[key] = arr(anon[0]).flatten()
        elif node.op_type == "Add" and anon and list(init[anon[0]].dims) == [N_FRAMES, 1, D]:
            key = last.rsplit(".", 2)[0] + ".temporal_pos"
            W[key] = arr(anon[0])
        if named:
            last = named[-1]
        if key:
            last = key
    return W, eps


class Springbok:
    def __init__(self, onnx_path, device="cpu", dtype=torch.float32):
        W, self.eps = load_weights(onnx_path)
        self.W = {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device)) for k, v in W.items()}
        self.device, self.dtype = device, dtype
        self.causal = torch.tril(torch.ones(N_FRAMES * N_TOK, N_FRAMES * N_TOK, dtype=torch.bool, device=device))
        self.desire_idx = (torch.arange(N_FRAMES)[:, None] + torch.arange(DESIRE_WIN)[None]).to(device)

    # ---- small pieces -------------------------------------------------------------------
    def ln(self, x, p):
        return F.layer_norm(x, x.shape[-1:], self.W[p + ".weight"], self.W[p + ".bias"], self.eps[p])

    def lin(self, x, p):
        return F.linear(x, self.W[p + ".weight"], self.W.get(p + ".bias"))

    def gelu(self, x, approximate="none"):         # the model's own: exact in vision, tanh elsewhere
        return F.gelu(x, approximate=approximate)

    def res_mlp(self, x, p):                       # pre-LN residual MLP, no biases
        return x + self.lin(self.gelu(self.lin(self.ln(x, p + ".norm"), p + ".c_fc"), "tanh"), p + ".c_proj")

    def silu_mlp(self, x, p):
        return self.lin(F.silu(self.lin(x, p + ".net.0")), p + ".net.2")

    # ---- vision: ConvNeXt-XL ------------------------------------------------------------
    def vision(self, img):                         # [1, 24, 128, 256] uint8 -> [1, 32, 512]
        W, p = self.W, "vision.encoder."
        x = (img.to(self.dtype) - W["vision._mean"]) / W["vision._std"]
        x = F.conv2d(x, W[p + "stem.0.weight"], W[p + "stem.0.bias"], stride=4)
        x = self.ln(x.permute(0, 2, 3, 1), p + "stem.1").permute(0, 3, 1, 2)
        for s, depth in enumerate(DEPTHS):
            sp = f"{p}stages.{s}."
            if s:
                x = self.ln(x.permute(0, 2, 3, 1), sp + "downsample.0").permute(0, 3, 1, 2)
                x = F.conv2d(x, W[sp + "downsample.1.weight"], W[sp + "downsample.1.bias"], stride=2)
            for b in range(depth):
                bp = f"{sp}blocks.{b}"
                y = F.conv2d(x, W[bp + ".conv_dw.weight"], W[bp + ".conv_dw.bias"], padding=3, groups=x.shape[1])
                y = self.ln(y.permute(0, 2, 3, 1), bp + ".norm")
                y = self.lin(self.gelu(self.lin(y, bp + ".mlp.fc1")), bp + ".mlp.fc2")
                x = x + y.permute(0, 3, 1, 2) * W[bp + ".gamma"].view(1, -1, 1, 1)
        x = self.ln(x.permute(0, 2, 3, 1), p + "head.norm").permute(0, 3, 1, 2)
        x = F.conv2d(x, W[p + "head.fc.weight"], W[p + "head.fc.bias"])
        return x.permute(0, 2, 3, 1).reshape(1, N_TOK, D)

    # ---- point policy: current frame only -----------------------------------------------
    def point_policy(self, tokens):
        p = "point_policy."
        x = self.res_mlp(self.res_mlp(tokens.mean(1), p + "summarizer.mlp1"), p + "summarizer.mlp2")
        out = {k: self.lin(x, f"{p}hydra.final_layer.{k}") for k in
               ("lane_lines", "lane_lines_prob", "road_edges", "meta", "desire_pred",
                "road_transform", "wide_from_device_euler")}
        pose = self.lin(self.res_mlp(x, p + "hydra.head_mlp.pose"), p + "hydra.final_layer.pose")
        out["pose"] = pose * self.W[p + "hydra.scale_layer.pose.scale"]
        return out

    # ---- temporal policy (off_policy / on_policy share this structure) -------------------
    def attention(self, x, p):
        B, T, _ = x.shape
        q, k, v = self.lin(self.ln(x, p + ".norm"), p + ".c_attn").view(B, T, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        att = self.ln(q, p + ".q_norm") @ self.ln(k, p + ".k_norm").transpose(-1, -2) * HEAD_DIM ** -0.5
        att = att.masked_fill(~self.causal, float("-inf")).softmax(-1)
        return x + self.lin((att @ v).transpose(1, 2).reshape(B, T, D), p + ".c_proj")

    def temporal_policy(self, name, feats, desire, traffic, action_t, heads, scaled):
        """feats [1, 9, 32, 512], desire [1, 9, 200], traffic/action_t [1, 2]."""
        W, p = self.W, f"{name}.temporal_summarizer"
        x = self.res_mlp(self.res_mlp(feats, p + ".mlp1"), p + ".mlp2")
        x = x + W[p + ".temporal_pos"] + W[p + ".spatial_pos_embedding.weight"]          # [9,1,D] + [32,D]
        x = x + self.silu_mlp(desire, p + ".desire_encoder")[:, :, None]                  # per frame
        x = x + self.silu_mlp(traffic, p + ".traffic_encoder") + self.silu_mlp(action_t, p + ".action_t_encoder")
        x = x.reshape(1, N_FRAMES * N_TOK, D)
        for layer in range(4):
            lp = f"{p}.transformer.layers.{layer}"
            x = self.attention(x, lp + ".attention")
            h = self.ln(x, lp + ".mlp.norm")
            x = x + self.lin(self.gelu(self.lin(h, lp + ".mlp.c_fc"), "tanh"), lp + ".mlp.c_proj")
        x, out, hp = x[:, -1], {}, f"{name}.temporal_hydra"
        for k in heads:
            out[k] = self.lin(self.res_mlp(x, f"{hp}.head_mlp.{k}"), f"{hp}.final_layer.{k}")
            if k in scaled:
                out[k] = out[k] * W[f"{hp}.scale_layer.{k}.scale"]
        return out

    # ---- one 20 Hz step -----------------------------------------------------------------
    def init_state(self):
        return {"state_img_q": torch.zeros(2, 5, 6, 128, 256, dtype=torch.uint8, device=self.device),
                "state_desire_q": torch.zeros(132, 1, 8, device=self.device),
                "state_feat_q": torch.zeros(128, 1, N_TOK * D, device=self.device)}

    @torch.no_grad()
    def step(self, new_img, desire, traffic_convention, action_t, state):
        """new_img uint8 [2, 6, 128, 256] (cam 0 = road, cam 1 = wide road), desire [8] pulse,
        traffic_convention [1, 2] one-hot (index 1 = RHD), action_t [1, 2] = (lat, long)
        lookahead seconds. Returns (outputs [1, 18452] float32, next state)."""
        img_q = torch.cat([state["state_img_q"][:, 1:], new_img[:, None]], 1)
        desire_q = torch.cat([state["state_desire_q"][1:], desire.view(1, 1, 8)], 0)

        # frames t-4 and t of each camera, stacked on channels: [cam0 t-4, cam0 t, cam1 t-4, cam1 t]
        tokens = self.vision(img_q[:, ::STRIDE].reshape(1, 24, 128, 256))

        # 5 Hz history: every 4th entry of the feature queue (t-128 ... t-4) plus the current frame
        hist = state["state_feat_q"][::STRIDE].transpose(0, 1).reshape(1, N_HIST - 1, N_TOK, D).to(self.dtype)
        feats = torch.cat([hist, tokens[:, None]], 1)[:, -N_FRAMES:]
        # desire pulses max-pooled to 5 Hz; each frame sees the 25 points (5 s) ending at its
        # own time, flattened to 200
        d5 = desire_q.view(N_HIST, STRIDE, 1, 8).amax(1).transpose(0, 1).to(self.dtype)
        d = d5[:, self.desire_idx].reshape(1, N_FRAMES, DESIRE_WIN * 8)
        cond = (d, traffic_convention.to(self.dtype), action_t.to(self.dtype))

        out = self.point_policy(tokens)
        out |= self.temporal_policy("off_policy", feats, *cond,
                                    heads=("plan", "lead", "lead_prob", "desire_state"), scaled=("plan", "lead"))
        out |= self.temporal_policy("on_policy", feats, *cond, heads=("action",), scaled=("action",))
        out["hidden_state"] = tokens.reshape(1, N_TOK * D)
        out["pad"] = torch.zeros(1, 2, dtype=self.dtype, device=self.device)
        outputs = torch.cat([out[k] for k in OUTPUT_SLICES], 1).float()

        feat_q = torch.cat([state["state_feat_q"][1:], out["hidden_state"].float()[None]], 0)
        return outputs, {"state_img_q": img_q, "state_desire_q": desire_q, "state_feat_q": feat_q}


# ---- host side of the accelerator port (no weights): queues in, `outputs` vector out ------------
COND_K = 256                  # condition row: desire window (200) | traffic (2) | action_t (2) | zeros


def device_inputs(new_img, desire, traffic_convention, action_t, state):
    """What the host writes to the board for one step, from the same arguments as Springbok.step.

    Returns (inputs, img_q, desire_q); pass the two queues on to finish_step.
      pix       [2048, 384]  stem patches, raw 0..255, K ordered (ky, kx, channel)
      hist      [256, 512]   the 8 history frames x 32 tokens, oldest first
      hist_ln   [256, 512]   the same, with exactly-zero rows (frames not seen yet) swapped for a
                             dummy row: the device LayerNorm has no epsilon
      keep      [288]        0 for those rows, 1 for every other row (the 32 current tokens too)
      cond      [288, 256]   per token: its frame's desire window | traffic | action_t
    """
    img_q = torch.cat([state["state_img_q"][:, 1:], new_img[:, None]], 1)
    desire_q = torch.cat([state["state_desire_q"][1:], desire.view(1, 1, 8)], 0)
    x = img_q[:, ::STRIDE].reshape(24, 128, 256).permute(1, 2, 0).float()                     # HWC
    pix = x.view(32, 4, 64, 4, 24).permute(0, 2, 1, 3, 4).reshape(2048, 384)
    hist = state["state_feat_q"][::STRIDE].reshape(N_HIST - 1, N_TOK, D)[-(N_FRAMES - 1):].float()
    hist = hist.reshape((N_FRAMES - 1) * N_TOK, D)
    keep = torch.ones(N_FRAMES * N_TOK)
    keep[:hist.shape[0]] = (hist != 0).any(-1).float()
    hist_ln = hist.clone()
    dummy = torch.ones(D)
    dummy[1::2] = -1.0
    hist_ln[keep[:hist.shape[0]] == 0] = dummy
    d5 = desire_q.view(N_HIST, STRIDE, 8).amax(1).float()                                     # [33, 8]
    idx = torch.arange(N_FRAMES)[:, None] + torch.arange(DESIRE_WIN)[None]
    cond = torch.zeros(N_FRAMES, COND_K)
    cond[:, :DESIRE_WIN * 8] = d5[idx].reshape(N_FRAMES, DESIRE_WIN * 8)
    cond[:, 200:202] = traffic_convention.reshape(2).float()
    cond[:, 202:204] = action_t.reshape(2).float()
    inputs = {"pix": pix, "hist": hist, "hist_ln": hist_ln, "keep": keep,
              "cond": cond.repeat_interleave(N_TOK, 0)}
    return inputs, img_q, desire_q


def finish_step(heads, tokens, state, img_q, desire_q):
    """Board results -> (outputs [1, 18452] float32, next state), as Springbok.step returns them.
    heads: {name: 1-D tensor} for every OUTPUT_SLICES entry but hidden_state and pad; tokens [32, 512]."""
    out = {k: v.reshape(1, -1).float() for k, v in heads.items()}
    out["hidden_state"] = tokens.reshape(1, N_TOK * D).float()
    out["pad"] = torch.zeros(1, 2)
    outputs = torch.cat([out[k] for k in OUTPUT_SLICES], 1)
    assert outputs.shape[1] == OUTPUT_SLICES["pad"][1]
    feat_q = torch.cat([state["state_feat_q"][1:], out["hidden_state"][None]], 0)
    return outputs, {"state_img_q": img_q, "state_desire_q": desire_q, "state_feat_q": feat_q}


def snr_db(want, got):
    want, got = want.float().flatten(), got.float().flatten()
    noise = (want - got).pow(2).sum()
    if not torch.isfinite(noise):
        return float("nan")
    return float(10 * torch.log10(want.pow(2).sum() / noise.clamp_min(1e-30)))


def cos_sim(want, got):
    want, got = want.float().flatten(), got.float().flatten()
    return float(torch.dot(want, got) / (want.norm() * got.norm()).clamp_min(1e-30))


DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def check(args, model=None):
    """Run `model` (default: Springbok) next to onnxruntime; True if every output is within args.tol."""
    import onnxruntime as ort

    t0 = time.time()
    model = model or Springbok(args.onnx, args.device, DTYPES[args.dtype])
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    print(f"loaded in {time.time() - t0:.1f}s; reference on {args.device}/{args.dtype}, golden = onnxruntime CPU (fp16 graph)")

    rng = np.random.default_rng(args.seed)
    state = model.init_state()
    ort_state = {k: v.cpu().numpy() for k, v in state.items()}
    worst = 0.0
    for it in range(args.steps):
        desire = np.zeros(8, np.float32)
        if it == 1:
            desire[3] = 1                                  # one lane-change pulse
        feed = {"new_img": rng.integers(0, 256, (2, 6, 128, 256), dtype=np.uint8), "desire": desire,
                "traffic_convention": np.array([[1, 0]], np.float32),
                "action_t": np.array([[0.25, 0.35]], np.float32)}
        gold, *nxt = sess.run(None, feed | ort_state)
        ort_state = dict(zip(ort_state, nxt))             # both sides carry their own queues
        t0 = time.time()
        ours, state = model.step(*(torch.from_numpy(v).to(args.device) for v in feed.values()), state)
        dt, ours = time.time() - t0, ours.cpu().numpy()
        parts = []
        for k, (a, b) in OUTPUT_SLICES.items():
            if k == "pad":
                continue
            err = np.abs(ours[0, a:b] - gold[0, a:b]).max() / max(np.abs(gold[0, a:b]).max(), 1e-6)
            worst = max(worst, err)
            parts.append(f"{k} {err:.1e}")
        queues_ok = all(np.array_equal(state[k].cpu().numpy(), ort_state[k]) for k in ("state_img_q", "state_desire_q"))
        print(f"step {it} ({dt * 1e3:.0f} ms) max|diff|/max|gold|: " + ", ".join(parts) + f" | img/desire queues equal: {queues_ok}")
    print(f"worst relative error {worst:.2e} -> {'PASS' if worst < args.tol else 'FAIL'} (tol {args.tol})")
    return worst < args.tol


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", required=True, help=f"big_driving_supercombo.onnx ({HF_URL})")
    ap.add_argument("--check", action="store_true", help="compare against onnxruntime on random inputs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument("--save-weights", metavar="PT",
                    help="write the named weights to a .pt file; pass that file as --onnx / onnx_path "
                         "where the onnx package is not installed (the AlpaSim driver environment)")
    args = ap.parse_args()
    if args.save_weights:
        W, eps = load_weights(args.onnx)
        torch.save({"W": W, "eps": eps}, args.save_weights)
        print(f"wrote {args.save_weights}: {len(W)} tensors")
        raise SystemExit(0)
    if not args.check:
        ap.error("nothing to do: pass --check or --save-weights")
    raise SystemExit(0 if check(args) else 1)
