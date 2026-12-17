#!/usr/bin/env python3
"""Springbok as the engine will run it: every convolution lowered to a matmul stage.

Same weights and queues as springbok_cpu_reference.py, restructured so each step is one
engine primitive -- A[M,K] @ B[N,K]^T (+bias, +fused activation), LayerNorm, eltwise add,
causal attention -- with activations kept [pixels, channels] (HWC) throughout:

  stem        4x4/s4 conv      -> patchify to [2048, 384] @ W[256, 384]; the (x-127.5)/63.75
                                  input normalisation is folded into W and the bias
  downsample  2x2/s2 conv      -> patchify to [P, 4C] @ W[2C, 4C]
  depthwise   7x7 pad 3        -> per group of G channels (G = 64, one vector lane block):
                                  im2col to [HW, 49G] @ block-diagonal W[G, 49G]
  block MLP   fc1 / fc2        -> [HW, C] @ W[4C, C] + GELU, then @ W[C, 4C] with the
                                  layer-scale gamma folded into fc2
  head        1x1 conv         -> [32, 2048] @ W[512, 2048]

Engine arithmetic, both on by default:
  --gelu engine   x * sigmoid(1.702 x), the fused LALU activation, at every GELU site
  --ln-eps zero   LayerNorm without epsilon (a zero-variance row normalises to zeros)

  # the restructuring alone is exact: model arithmetic, compared with onnxruntime
  python models/springbok/springbok_matmul_staged.py --onnx big_driving_supercombo.onnx --gelu model --ln-eps model
  # engine arithmetic (the golden for hardware bring-up) and its distance from the ONNX
  python models/springbok/springbok_matmul_staged.py --onnx big_driving_supercombo.onnx --stages
"""

import argparse
from collections import defaultdict

import torch

from springbok_cpu_reference import DEPTHS, DTYPES, HEAD_DIM, HEADS, HF_URL, N_TOK, D, Springbok, check

GELU_B = 1.702


class SpringbokMatmulStaged(Springbok):
    def __init__(self, onnx_path, device="cpu", dtype=torch.float32, gelu="engine", ln_eps="zero", dw_group=64):
        super().__init__(onnx_path, device, dtype)
        self.engine_gelu, self.zero_eps, self.G = gelu == "engine", ln_eps == "zero", dw_group
        self.stages = defaultdict(lambda: [0, 0])          # (kind, group, M, K, N) -> [calls, flops]
        self._recording = True
        self._lower_convs()

    # ---- weight lowering (float32 math, then cast) --------------------------------------
    def _lower_convs(self):
        W, p, f = self.W, "vision.encoder.", lambda t: t.float()
        hwc = lambda w: f(w).permute(0, 2, 3, 1).flatten(1)                  # [O,C,kh,kw] -> [O, kh*kw*C]
        M = {}
        w = hwc(W[p + "stem.0.weight"]) / f(W["vision._std"]).flatten().repeat(16)
        M["stem.weight"] = w
        M["stem.bias"] = f(W[p + "stem.0.bias"]) - w @ f(W["vision._mean"]).flatten().repeat(16)
        for s, depth in enumerate(DEPTHS):
            sp = f"{p}stages.{s}."
            if s:
                M[f"down{s}.weight"], M[f"down{s}.bias"] = hwc(W[sp + "downsample.1.weight"]), W[sp + "downsample.1.bias"]
            for b in range(depth):
                bp = f"{sp}blocks.{b}"
                dw = f(W[bp + ".conv_dw.weight"]).flatten(1)                 # [C, 49], taps (ky, kx)
                C, G = dw.shape[0], self.G
                blk = torch.zeros(C // G, G, G, 49, device=dw.device)        # [group, out c, in c, tap]
                idx = torch.arange(G, device=dw.device)
                blk[:, idx, idx] = dw.view(C // G, G, 49)
                M[f"s{s}b{b}.dw.weight"] = blk.permute(0, 1, 3, 2).flatten(2)  # K ordered (tap, in c)
                gamma = f(W[bp + ".gamma"])
                M[f"s{s}b{b}.fc2.weight"] = f(W[bp + ".mlp.fc2.weight"]) * gamma[:, None]
                M[f"s{s}b{b}.fc2.bias"] = f(W[bp + ".mlp.fc2.bias"]) * gamma
        M["head.weight"], M["head.bias"] = hwc(W[p + "head.fc.weight"]), W[p + "head.fc.bias"]
        self.M = {k: v.to(self.dtype) for k, v in M.items()}

    # ---- engine primitives --------------------------------------------------------------
    def note(self, kind, group, M, K, N, flops, calls=1):
        if self._recording:
            st = self.stages[(kind, group, M, K, N)]
            st[0] += calls
            st[1] += flops * calls

    def matmul(self, a, w, bias=None, act=None, group="vision"):
        """A[M,K] @ W[N,K]^T (+bias) (+fused GELU)."""
        self.note("matmul" + ("+gelu" if act else ""), group, a.shape[-2], a.shape[-1], w.shape[-2], 2 * a.shape[-2] * a.shape[-1] * w.shape[-2])
        y = a @ w.transpose(-1, -2)
        if bias is not None:
            y = y + bias
        return self.gelu(y) if act else y

    def gelu(self, x, approximate="none"):
        return x * torch.sigmoid(GELU_B * x) if self.engine_gelu else super().gelu(x, approximate)

    def ln(self, x, p):
        if not self.zero_eps:
            return super().ln(x, p)
        xc = x - x.mean(-1, keepdim=True)
        var = xc.float().pow(2).mean(-1, keepdim=True)
        y = torch.where(var > 0, xc.float() * var.rsqrt(), 0).to(x.dtype)
        return y * self.W[p + ".weight"] + self.W[p + ".bias"]

    def lin(self, x, p):                           # policy Linear layers are already matmuls
        w = self.W[p + ".weight"]
        self.note("matmul", p.split(".")[0], x.numel() // x.shape[-1], w.shape[1], w.shape[0],
                  2 * (x.numel() // x.shape[-1]) * w.shape[1] * w.shape[0])
        return super().lin(x, p)

    def attention(self, x, p):
        T = x.shape[1]
        self.note("attention QK^T", p.split(".")[0], T, HEAD_DIM, T, 2 * T * HEAD_DIM * T, HEADS)
        self.note("attention PV", p.split(".")[0], T, T, HEAD_DIM, 2 * T * T * HEAD_DIM, HEADS)
        return super().attention(x, p)

    # ---- vision as matmul stages --------------------------------------------------------
    @staticmethod
    def patchify(x, H, W, k):                      # [H*W, C] -> [(H/k)*(W/k), k*k*C], K ordered (ky, kx, c)
        C = x.shape[-1]
        return x.view(H // k, k, W // k, k, C).permute(0, 2, 1, 3, 4).reshape((H // k) * (W // k), k * k * C)

    def depthwise(self, x, H, W, name):            # [H*W, C] -> [H*W, C]
        C, G = x.shape[-1], self.G
        xp = torch.nn.functional.pad(x.view(H, W, C), (0, 0, 3, 3, 3, 3))
        win = xp.unfold(0, 7, 1).unfold(1, 7, 1)                              # [H, W, C, ky, kx]
        a = win.reshape(H * W, C // G, G, 49).permute(1, 0, 3, 2).reshape(C // G, H * W, 49 * G)
        bias = self.W[name + ".conv_dw.bias"].view(C // G, 1, G)
        self.note("matmul (depthwise)", "vision", H * W, 49 * G, G, 2 * H * W * 49 * G * G, C // G)
        y = torch.baddbmm(bias, a, self.M[self._key + ".dw.weight"].transpose(1, 2))
        return y.permute(1, 0, 2).reshape(H * W, C)

    def vision(self, img):                         # [1, 24, 128, 256] uint8 -> [1, 32, 512]
        M, p, (H, Wd) = self.M, "vision.encoder.", (32, 64)
        x = img[0].permute(1, 2, 0).reshape(128 * 256, 24).to(self.dtype)     # raw 0..255, HWC
        x = self.matmul(self.patchify(x, 128, 256, 4), M["stem.weight"], M["stem.bias"])
        x = self.ln(x, p + "stem.1")
        for s, depth in enumerate(DEPTHS):
            sp = f"{p}stages.{s}."
            if s:
                x = self.patchify(self.ln(x, sp + "downsample.0"), H, Wd, 2)
                H, Wd = H // 2, Wd // 2
                x = self.matmul(x, M[f"down{s}.weight"], M[f"down{s}.bias"])
            for b in range(depth):
                bp, self._key = f"{sp}blocks.{b}", f"s{s}b{b}"
                y = self.ln(self.depthwise(x, H, Wd, bp), bp + ".norm")
                y = self.matmul(y, self.W[bp + ".mlp.fc1.weight"], self.W[bp + ".mlp.fc1.bias"], act=True)
                x = x + self.matmul(y, M[self._key + ".fc2.weight"], M[self._key + ".fc2.bias"])
        x = self.matmul(self.ln(x, p + "head.norm"), M["head.weight"], M["head.bias"])
        return x.view(1, N_TOK, D)

    def step(self, *a, **k):
        out = super().step(*a, **k)
        self._recording = False                    # the stage list describes one step
        return out

    def print_stages(self):
        total = sum(f for _, f in self.stages.values())
        print(f"\n{'stage':20s} {'group':13s} {'M':>6s} {'K':>6s} {'N':>6s} {'calls':>6s} {'GFLOP':>8s} {'share':>6s}")
        for (kind, group, M, K, N), (calls, flops) in sorted(self.stages.items(), key=lambda kv: -kv[1][1]):
            if flops / total >= 0.002:
                print(f"{kind:20s} {group:13s} {M:6d} {K:6d} {N:6d} {calls:6d} {flops / 1e9:8.2f} {flops / total:6.1%}")
        by = defaultdict(float)
        for (kind, group, *_), (_, flops) in self.stages.items():
            by["vision depthwise" if "depthwise" in kind else group] += flops
        print("per step: " + ", ".join(f"{k} {v / 1e9:.1f}" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))
              + f" -> total {total / 1e9:.1f} GFLOP (matmul and attention only)")


def make_case(onnx_path, seed=0, warm=0, device=None):
    """One test step for the accelerator port, in engine arithmetic: `warm` steps on random frames
    to fill the queues, then the step under test. Returns numpy arrays: the step's four inputs, the
    state going in (in.*), the reference `outputs`, and the state coming out (out.*)."""
    import numpy as np

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SpringbokMatmulStaged(onnx_path, device, torch.float32)
    rng = np.random.default_rng(seed)
    state = model.init_state()
    for it in range(warm + 1):
        desire = np.zeros(8, np.float32)
        if it == 1:
            desire[3] = 1                                  # one lane-change pulse
        feed = {"new_img": rng.integers(0, 256, (2, 6, 128, 256), dtype=np.uint8), "desire": desire,
                "traffic_convention": np.array([[1, 0]], np.float32),
                "action_t": np.array([[0.25, 0.35]], np.float32)}
        before = state
        outputs, state = model.step(*(torch.from_numpy(v).to(device) for v in feed.values()), state)
    case = dict(feed)
    case |= {f"in.{k}": v.cpu().numpy() for k, v in before.items()}
    case |= {f"out.{k}": v.cpu().numpy() for k, v in state.items()}
    case["outputs"] = outputs.cpu().numpy()
    return case


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", required=True, help=f"big_driving_supercombo.onnx ({HF_URL})")
    ap.add_argument("--gelu", default="engine", choices=("engine", "model"))
    ap.add_argument("--ln-eps", default="zero", choices=("zero", "model"))
    ap.add_argument("--dw-group", type=int, default=64, help="channels per depthwise matmul")
    ap.add_argument("--stages", action="store_true", help="print the per-step stage list")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="fp32", choices=tuple(DTYPES))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=2e-2)
    args = ap.parse_args()
    model = SpringbokMatmulStaged(args.onnx, args.device, DTYPES[args.dtype], args.gelu, args.ln_eps, args.dw_group)
    ok = check(args, model)
    if args.stages:
        model.print_stages()
    exact = args.gelu == "model" and args.ln_eps == "model"
    raise SystemExit(0 if ok or not exact else 1)   # engine arithmetic is expected to differ from the ONNX
