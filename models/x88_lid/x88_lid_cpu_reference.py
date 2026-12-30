"""pi0.5 x88 lid policy: host reference (plain PyTorch, no device code).

Two 640x480 RGB frames + 6 joint values -> 50 actions. Used by x88_lid_test.py for the host-side
steps (image preprocessing, the prompt rows, constant tables) and as the per-stage oracle the
board is compared against.

    python models/x88_lid/x88_lid_cpu_reference.py            # every stage vs the package's golden file
    python models/x88_lid/x88_lid_cpu_reference.py --hw-gelu  # same, with the device's GELU (expect lower SNR)
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

HEAD_DIM = 256                # language model and action expert
VIS_HEAD_DIM = 72
ROPE_THETA = 10000.0
NORM_EPS = 1e-6               # RMS norms and the tower's LayerNorms


def load_port_config() -> dict:
    with open(os.path.join(SCRIPT_DIR, "x88_lid_config.json")) as f:
        return json.load(f)


def package_dir(cfg: dict | None = None) -> str:
    cfg = cfg or load_port_config()
    return os.path.expanduser(cfg["paths"]["package_dir"])


def snr_db(ref: torch.Tensor, got: torch.Tensor) -> float:
    ref, got = ref.double().flatten(), got.double().flatten()
    if not bool(torch.isfinite(got).all()):
        return float("nan")
    noise = (ref - got).pow(2).sum().item()
    return 200.0 if noise == 0 else 10.0 * math.log10(ref.pow(2).sum().item() / noise)


def cos_sim(ref: torch.Tensor, got: torch.Tensor) -> float:
    ref, got = ref.double().flatten(), got.double().flatten()
    den = (ref.norm() * got.norm()).item()
    return float("nan") if den == 0 or not math.isfinite(den) else (ref @ got).item() / den


def rope_angles(positions: torch.Tensor, dim: int = HEAD_DIM) -> torch.Tensor:
    """(n,) positions -> (n, dim / 2) angles; pair j of a head is (lane j, lane j + dim / 2)."""
    inv = ROPE_THETA ** (torch.arange(dim // 2, dtype=torch.float64) / (dim // 2))
    return positions.double()[:, None] / inv


def rope_table(positions: torch.Tensor, dim: int = HEAD_DIM) -> torch.Tensor:
    """Device table, one row per rotated row: [cos x dim | sin x dim] with the first half of the sin
    block negated, so out = x*cos + swap_halves(x)*sin gives [a*c - b*s, b*c + a*s]."""
    ang = rope_angles(positions, dim)
    c, s = ang.cos(), ang.sin()
    return torch.cat([c, c, -s, s], dim=1).float()


def rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """x (rows, heads, dim)."""
    ang = rope_angles(positions, x.shape[-1]).float()
    c, s = ang.cos()[:, None], ang.sin()[:, None]
    a, b = x.chunk(2, -1)
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def time_embedding(t: float, width: int = 1024) -> torch.Tensor:
    """Flow time t -> (width,) [sin | cos], periods 0.004 .. 4."""
    frac = torch.linspace(0.0, 1.0, width // 2, dtype=torch.float64)
    a = t * 2 * math.pi / (4e-3 * (4.0 / 4e-3) ** frac)
    return torch.cat([a.sin(), a.cos()]).float()


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


def rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + NORM_EPS)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q (Tq, H, 256), k / v (Tk, 256): H query heads over ONE shared key / value head -> (Tq, H * 256)."""
    w = torch.softmax(torch.einsum("qhd,kd->hqk", q, k) / math.sqrt(HEAD_DIM), -1)
    return torch.einsum("hqk,kd->qhd", w, v).reshape(q.shape[0], -1)


class HostIO:
    """The host's share of a decision: image -> patches, joint values -> prompt rows, actions out.
    Needs the statistics, the package config and the 23-row token table, not the whole weights file."""

    def __init__(self, stats: dict, cfg: dict, embed: torch.Tensor):
        self.stats_json, self.cfg = stats, cfg
        self.stats = {k: torch.tensor(v, dtype=torch.float32) for k, v in stats.items()}
        self.embed = embed.float()
        self.hidden = int(cfg["lm"]["hidden"])
        self.max_prompt = len(cfg["tokens"]["head"]) + 6 * 4 + len(cfg["tokens"]["tail"])     # 6 three-digit bins

    def preprocess(self, rgb_u8) -> torch.Tensor:
        """uint8 (480, 640, 3) -> float (3, 112, 112) in [-1, 1]: squashed (not cropped), area average
        to 224 x 224, rounded, then 2 x 2 block mean to 112 x 112, rounded."""
        x = torch.as_tensor(np.asarray(rgb_u8)).permute(2, 0, 1)[None].float()
        x = F.interpolate(x, size=(224, 224), mode="area").round().clamp(0, 255)
        x = F.avg_pool2d(x, 2).round()
        return x[0] / 255.0 * 2 - 1

    @staticmethod
    def patches(pixels: torch.Tensor) -> torch.Tensor:
        """(3, 112, 112) -> (64, 588): patches in row order, (channel, y, x) inside each patch."""
        return pixels.view(3, 8, 14, 8, 14).permute(1, 3, 0, 2, 4).reshape(64, 588)

    def prompt_ids(self, state) -> torch.Tensor:
        """"Task: pick up the lid, State: b0 .. b5;\\nAction: " as rows of the reduced token table: each
        joint value binned 0..255 over its training range, written digit by digit after a space."""
        t = self.cfg["tokens"]
        s = np.asarray(state, np.float32)
        lo, hi = self.stats["state_min"].numpy(), self.stats["state_max"].numpy()
        bins = np.digitize(2 * (s - lo) / (hi - lo) - 1, np.linspace(-1, 1, 257)[:-1]) - 1
        ids = list(t["head"])
        for b in bins:
            ids += [t["space"]] + [t["digits"][int(ch)] for ch in str(int(b))]
        return torch.tensor(ids + t["tail"])

    def prompt_rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Token rows as they enter the language model (scaled by sqrt(hidden))."""
        return self.embed[ids] * math.sqrt(self.hidden)

    def pad_row(self) -> torch.Tensor:
        """What the unused prompt rows of the fixed-size prefix hold: a real token row, so every
        norm sees a finite, non-zero row. Those rows are masked as keys and never read."""
        return self.embed[self.cfg["tokens"]["space"]] * math.sqrt(self.hidden)

    def unnormalize_actions(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :6] * (self.stats["action_std"] + 1e-8) + self.stats["action_mean"]


class X88LidReference:
    """fp32 math on the package's bf16 weights. hw_gelu=True uses the device's GELU everywhere the
    model uses tanh-GELU (the board's oracle); False is the package's own arithmetic."""

    def __init__(self, folder: str | None = None, hw_gelu: bool = True):
        cfg = load_port_config()
        self.folder = folder or package_dir(cfg)
        p = cfg["paths"]
        with open(os.path.join(self.folder, p["package_config"])) as f:
            self.cfg = json.load(f)
        with open(os.path.join(self.folder, p["stats"])) as f:
            stats = json.load(f)
        self.w = {k: t.float() for k, t in load_file(os.path.join(self.folder, p["weights"])).items()}
        self.io = HostIO(stats, self.cfg, self.w["embed.weight"])
        self.act = quick_gelu if hw_gelu else (lambda x: F.gelu(x, approximate="tanh"))
        self.steps = int(self.cfg["flow_steps"])
        self.chunk = int(self.cfg["chunk"])
        self.nt, self.nl = self.cfg["vision"]["num_layers"], self.cfg["lm"]["num_layers"]

    def lin(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    # ---------------- vision tower, per camera ----------------
    def vision(self, patches: torch.Tensor) -> torch.Tensor:
        """(64, 588) -> (64, 2048): 8 pre-norm layers of width 1152 (16 heads of 72, MLP 1024), projected."""
        w = self.w
        x = F.linear(patches, w["patch.weight"].flatten(1), w["patch.bias"]) + w["pos"]
        ln = lambda y, n: F.layer_norm(y, (1152,), w[n + ".weight"], w[n + ".bias"], NORM_EPS)
        for i in range(self.nt):
            p = f"tower.{i}."
            h = ln(x, p + "ln1")
            q, k, v = (self.lin(p + n, h).view(-1, 16, VIS_HEAD_DIM).transpose(0, 1) for n in "qkv")
            a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(VIS_HEAD_DIM), -1) @ v
            x = x + self.lin(p + "o", a.transpose(0, 1).reshape(-1, 1152))
            x = x + self.lin(p + "fc2", self.act(self.lin(p + "fc1", ln(x, p + "ln2"))))
        return self.lin("proj", ln(x, "post_ln"))

    # ---------------- language model: prefix K / V ----------------
    def prefix(self, x: torch.Tensor, trace: dict | None = None) -> list:
        """x (T, 2048): top 64, wrist 64, prompt rows -> per layer (K rotated, V), each (T, 256)."""
        w, T = self.w, x.shape[0]
        pos = torch.arange(T)
        kv = []
        for i in range(self.nl):
            p = f"lm.{i}."
            h = rms(x) * (1 + w[p + "n1.weight"])
            k, v = rope(self.lin(p + "k", h)[:, None], pos)[:, 0], self.lin(p + "v", h)
            kv.append((k, v))
            if i + 1 == self.nl:
                break                               # the last layer only makes K and V
            q = rope(self.lin(p + "q", h).view(T, -1, HEAD_DIM), pos)
            x = x + self.lin(p + "o", attend(q, k, v))
            h = rms(x) * (1 + w[p + "n2.weight"])
            x = x + self.lin(p + "down", self.act(self.lin(p + "gate", h)) * self.lin(p + "up", h))
            if trace is not None:
                trace[f"lm.{i}.out"] = x
        return kv

    # ---------------- action expert ----------------
    def cond(self, t: float) -> torch.Tensor:
        """Time embedding of t -> (1024,), feeds every expert norm. The same for every action row."""
        return F.silu(self.lin("time_out", F.silu(self.lin("time_in", time_embedding(t)))))

    def norm_consts(self, name: str, c: torch.Tensor) -> tuple:
        """(scale, shift, gate) of a time-conditioned norm: out = rms(x) * (1 + scale) + shift, and
        gate multiplies the residual branch that reads it."""
        return self.lin(name + ".dense", c).chunk(3)

    def velocity(self, kv: list, x_t: torch.Tensor, t: float) -> torch.Tensor:
        """(50, 32) noisy actions at flow time t -> (50, 32) velocity."""
        c = self.cond(t)
        x = self.lin("action_in", x_t)
        C, T = x.shape[0], kv[0][0].shape[0]
        pos = T + torch.arange(C)
        for i, (pk, pv) in enumerate(kv):
            p = f"expert.{i}."
            scale, shift, gate = self.norm_consts(p + "n1", c)
            h = rms(x) * (1 + scale) + shift
            k, v = rope(self.lin(p + "k", h)[:, None], pos)[:, 0], self.lin(p + "v", h)
            q = rope(self.lin(p + "q", h).view(C, 8, HEAD_DIM), pos)
            x = x + self.lin(p + "o", attend(q, torch.cat([pk, k]), torch.cat([pv, v]))) * gate
            scale, shift, gate = self.norm_consts(p + "n2", c)
            h = rms(x) * (1 + scale) + shift
            x = x + self.lin(p + "down", self.act(self.lin(p + "gate", h)) * self.lin(p + "up", h)) * gate
        scale, shift, _ = self.norm_consts("expert_norm", c)
        return self.lin("action_out", rms(x) * (1 + scale) + shift)

    # ---------------- one decision ----------------
    @torch.no_grad()
    def run(self, top_rgb, wrist_rgb, state, noise) -> dict:
        """Every stage's output, keyed like the package's golden file (plus the host-side inputs)."""
        io, tr = self.io, {}
        for c, im in (("top", top_rgb), ("wrist", wrist_rgb)):
            tr[f"pixels.{c}"] = io.preprocess(im)
            tr[f"patches.{c}"] = io.patches(tr[f"pixels.{c}"])
            tr[f"vision.{c}"] = self.vision(tr[f"patches.{c}"])
        ids = io.prompt_ids(state)
        tr["token_rows"] = ids
        kv = self.prefix(torch.cat([tr["vision.top"], tr["vision.wrist"], io.prompt_rows(ids)]), tr)
        for i, (k, v) in enumerate(kv):
            tr[f"lm.{i}.k"], tr[f"lm.{i}.v"] = k, v
        x = torch.as_tensor(noise).float()
        for s in range(self.steps):
            tr[f"velocity.step{s}"] = self.velocity(kv, x, 1.0 - s / self.steps)
            x = x - tr[f"velocity.step{s}"] / self.steps
        tr["actions_normalised"] = x[:, :6]
        tr["actions"] = io.unnormalize_actions(x)
        return tr


def load_golden(folder: str | None = None) -> dict:
    cfg = load_port_config()
    return load_file(os.path.join(folder or package_dir(cfg), cfg["paths"]["golden"]))


def golden_inputs(golden: dict, frame: int) -> tuple:
    f = f"frame{frame}."
    return golden[f + "top_rgb"], golden[f + "wrist_rgb"], golden[f + "state"], golden[f + "noise"]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="x88 lid host reference vs the package's golden file")
    ap.add_argument("--hw-gelu", action="store_true", help="use the device's GELU (the board's oracle)")
    args = ap.parse_args()
    golden = load_golden()
    model = X88LidReference(hw_gelu=args.hw_gelu)
    worst = float("inf")
    for frame in (0, 1):
        tr = model.run(*golden_inputs(golden, frame))
        for k, v in tr.items():
            name = f"frame{frame}.{k}"
            if name not in golden or k == "token_rows":
                assert k != "token_rows" or torch.equal(golden[name].long(), v), "prompt rows differ"
                continue
            s = snr_db(golden[name].float(), v)
            worst = min(worst, s)
            if s < 60:
                print(f"  {name}: {s:.1f} dB")
    print(f"worst stage SNR {worst:.0f} dB")


if __name__ == "__main__":
    main()
