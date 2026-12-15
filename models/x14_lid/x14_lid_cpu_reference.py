"""x14 lid policy: host reference (plain PyTorch, no device code).

Two 640x480 RGB frames + 6 joint values -> 50 actions. Used by x14_lid_test.py for the host-side
steps (image preprocessing, state normalisation, constant tables) and as the per-stage oracle the
board is compared against.

    python models/x14_lid/x14_lid_cpu_reference.py            # every stage vs the package's golden file
    python models/x14_lid/x14_lid_cpu_reference.py --hw-gelu  # same, with the device's GELU (expect lower SNR)
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

ROOT = "model.vlm_with_expert."
VIS = ROOT + "vlm.model.vision_model."
LM = ROOT + "vlm.model.text_model."
AE = ROOT + "lm_expert."
CONNECTOR = ROOT + "vlm.model.connector.modality_projection.proj"
HEAD_DIM = 64
ROPE_THETA = 10000.0


def load_port_config() -> dict:
    with open(os.path.join(SCRIPT_DIR, "x14_lid_config.json")) as f:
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


def rope_angles(positions: torch.Tensor) -> torch.Tensor:
    """(n,) positions -> (n, 32) angles; pair j of a head is (lane j, lane j + 32)."""
    inv = ROPE_THETA ** (torch.arange(HEAD_DIM // 2, dtype=torch.float64) / (HEAD_DIM // 2))
    return positions.double()[:, None] / inv


def rope_table(positions: torch.Tensor) -> torch.Tensor:
    """Device table, one row per rotated row: [cos x 64 | sin x 64] with the first half of the sin
    block negated, so out = x*cos + swap_halves(x)*sin gives [a*c - b*s, b*c + a*s]."""
    ang = rope_angles(positions)
    c, s = ang.cos(), ang.sin()
    return torch.cat([c, c, -s, s], dim=1).float()


def time_embedding(t: float, width: int = 720) -> torch.Tensor:
    """Flow time t -> (width,) [sin | cos], periods 0.004 .. 4."""
    frac = torch.linspace(0, 1, width // 2, dtype=torch.float64)
    a = t * 2 * math.pi / (0.004 * 1000.0 ** frac)
    return torch.cat([a.sin(), a.cos()]).float()


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """x (rows, heads, 64)."""
    ang = rope_angles(positions).float()
    c, s = ang.cos()[:, None], ang.sin()[:, None]
    a, b = x.chunk(2, -1)
    return torch.cat([a * c - b * s, b * c + a * s], -1)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """q (Tq, 15|12, 64), k/v (Tk, 5|12, 64); mask (Tq, Tk), True = may attend. Returns (Tq, heads*64)."""
    g = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    a = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(HEAD_DIM)
    if mask is not None:
        a = a.masked_fill(~mask, float("-inf"))
    return torch.einsum("hqk,khd->qhd", a.softmax(-1), v).flatten(1)


class HostIO:
    """The host's share of a decision: image -> patches, state in, actions out. Needs only the
    normalisation statistics, so a policy server can use it without the weights file."""

    def __init__(self, stats: dict):
        """stats: the package's normalization_stats.json content."""
        self.stats_json = stats
        self.stats = {k: {m: torch.tensor(x, dtype=torch.float32) for m, x in s.items()} for k, s in stats.items()}

    @classmethod
    def from_package(cls, folder: str | None = None) -> "HostIO":
        cfg = load_port_config()
        with open(os.path.join(folder or package_dir(cfg), cfg["paths"]["stats"])) as f:
            return cls(json.load(f))

    def preprocess(self, rgb_u8) -> torch.Tensor:
        """480x640x3 uint8 -> (48, 3072): patches in row order, (channel, y, x) inside each patch."""
        x = torch.as_tensor(rgb_u8).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, size=(192, 256), mode="bilinear", align_corners=False, antialias=True)[0] * 2 - 1
        return x.view(3, 6, 32, 8, 32).permute(1, 3, 0, 2, 4).reshape(48, 3072)

    def normalize_state(self, state) -> torch.Tensor:
        """(6,) joint values -> (32,) normalised, zero-padded."""
        s = self.stats["observation.state"]
        return F.pad((torch.as_tensor(state).float() - s["mean"]) / (s["std"] + 1e-8), (0, 26))

    def unnormalize_actions(self, x: torch.Tensor) -> torch.Tensor:
        a = self.stats["action"]
        return x[:, :6] * a["std"] + a["mean"]


class X14LidReference:
    """fp32 reference. hw_gelu=True uses the device's GELU in the vision MLP (the board's oracle)."""

    def __init__(self, folder: str | None = None, hw_gelu: bool = True, bf16_weights: bool = False):
        cfg = load_port_config()
        self.folder = folder or package_dir(cfg)
        p = cfg["paths"]
        with open(os.path.join(self.folder, p["package_config"])) as f:
            self.cfg = json.load(f)
        w = load_file(os.path.join(self.folder, p["weights"]))
        self.w = {k: (t.to(torch.bfloat16).float() if bf16_weights else t.float()) for k, t in w.items()}
        self.io = HostIO.from_package(self.folder)
        self.preprocess, self.normalize_state = self.io.preprocess, self.io.normalize_state
        self.unnormalize_actions = self.io.unnormalize_actions
        self.act = quick_gelu if hw_gelu else (lambda x: F.gelu(x, approximate="tanh"))
        self.text_ids = torch.tensor(self.cfg["prompt_token_ids"])
        self.steps = int(self.cfg["flow_steps"])
        self.chunk = int(self.cfg["chunk"])

    def lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    # ---------------- host side ----------------
    def text_rows(self) -> torch.Tensor:
        """The fixed prompt's 5 embedding rows, already scaled by sqrt(960)."""
        return self.w[LM + "embed_tokens.weight"][self.text_ids] * math.sqrt(960)

    # ---------------- device side ----------------
    def vision(self, patches: torch.Tensor) -> torch.Tensor:
        """(48, 3072) -> (48, 768); 8 register tokens ride along after the patches and are dropped."""
        h = F.linear(patches, self.w[VIS + "embeddings.patch_embedding.weight"].flatten(1),
                     self.w[VIS + "embeddings.patch_embedding.bias"])
        h = torch.cat([h + self.w[VIS + "embeddings.position_embedding.weight"], self.w["registers"]])
        ln = lambda x, n: F.layer_norm(x, (768,), self.w[n + ".weight"], self.w[n + ".bias"], 1e-6)
        for i in range(self.cfg["vision"]["num_layers"]):
            p = f"{VIS}encoder.layers.{i}."
            x = ln(h, p + "layer_norm1")
            q, k, v = (self.lin(x, p + f"self_attn.{n}_proj").view(-1, 12, 64) for n in "qkv")
            h = h + self.lin(attend(q, k, v), p + "self_attn.out_proj")
            h = h + self.lin(self.act(self.lin(ln(h, p + "layer_norm2"), p + "mlp.fc1")), p + "mlp.fc2")
        return ln(h, VIS + "post_layernorm")[:48]

    def connector(self, h: torch.Tensor) -> torch.Tensor:
        """2x2 merge on the 6x8 grid: (48, 768) -> (12, 3072) -> (12, 960)."""
        h = h.view(3, 2, 4, 2, 768).permute(0, 2, 1, 3, 4).reshape(12, 3072)
        return self.lin(h, CONNECTOR)

    def prefix_embed(self, top: torch.Tensor, wrist: torch.Tensor, state) -> torch.Tensor:
        """[12 top, 12 wrist, 5 text, 1 state] -> (30, 960)."""
        img = torch.cat([top, wrist]) * math.sqrt(960)
        return torch.cat([img, self.text_rows(), self.lin(self.normalize_state(state), "model.state_proj")[None]])

    def prefix(self, x: torch.Tensor) -> list:
        """Language model, once per decision: per layer (K after RoPE, V), each (30, 5, 64)."""
        T, n = len(x), self.cfg["lm"]["num_layers"]
        pos = torch.arange(T)
        mask = torch.ones(T, T, dtype=torch.bool)
        mask[:-1, -1] = False                       # only the state row sees the state row
        kv = []
        for i in range(n):
            p = f"{LM}layers.{i}."
            h = rms_norm(x, self.w[p + "input_layernorm.weight"])
            k = rope(self.lin(h, p + "self_attn.k_proj").view(T, 5, 64), pos)
            v = self.lin(h, p + "self_attn.v_proj").view(T, 5, 64)
            kv.append((k, v))
            if i == n - 1:
                break                               # only the last layer's K/V are read
            q = rope(self.lin(h, p + "self_attn.q_proj").view(T, 15, 64), pos)
            x = x + self.lin(attend(q, k, v, mask), p + "self_attn.o_proj")
            h = rms_norm(x, self.w[p + "post_attention_layernorm.weight"])
            x = x + self.lin(F.silu(self.lin(h, p + "mlp.gate_proj")) * self.lin(h, p + "mlp.up_proj"),
                             p + "mlp.down_proj")
        return kv

    def cross_kv(self, kv: list) -> dict:
        """Odd expert layers re-project the prefix K/V; constant over the flow steps."""
        return {i: tuple(self.lin(t.flatten(1), f"{AE}layers.{i}.self_attn.{n}_proj").view(-1, 5, 64)
                         for n, t in zip("kv", kv[i])) for i in range(1, len(kv), 2)}

    def velocity(self, x_t: torch.Tensor, t: float, kv: list, xkv: dict) -> torch.Tensor:
        """(50, 32) noisy actions at flow time t -> (50, 32) velocity."""
        C = self.chunk
        temb = time_embedding(t).expand(C, 720)
        h = torch.cat([self.lin(x_t, "model.action_in_proj"), temb], -1)
        h = self.lin(F.silu(self.lin(h, "model.action_time_mlp_in")), "model.action_time_mlp_out")
        T = len(kv[0][0])
        r = torch.arange(C)
        causal = torch.cat([torch.ones(C, T, dtype=torch.bool), r[:, None] >= r[None]], 1)
        for i in range(len(kv)):
            p = f"{AE}layers.{i}."
            y = rms_norm(h, self.w[p + "input_layernorm.weight"])
            q = self.lin(y, p + "self_attn.q_proj").view(C, 15, 64)
            if i % 2 == 0:      # self-attention over prefix + actions, causal among the actions
                k = torch.cat([kv[i][0], rope(self.lin(y, p + "self_attn.k_proj").view(C, 5, 64), T + r)])
                v = torch.cat([kv[i][1], self.lin(y, p + "self_attn.v_proj").view(C, 5, 64)])
                o = attend(rope(q, T + r), k, v, causal)
            else:               # cross-attention to the prefix; query positions restart at 0
                o = attend(rope(q, r), *xkv[i])
            h = h + self.lin(o, p + "self_attn.o_proj")
            y = rms_norm(h, self.w[p + "post_attention_layernorm.weight"])
            h = h + self.lin(F.silu(self.lin(y, p + "mlp.gate_proj")) * self.lin(y, p + "mlp.up_proj"),
                             p + "mlp.down_proj")
        return self.lin(rms_norm(h, self.w[AE + "norm.weight"]), "model.action_out_proj")

    @torch.no_grad()
    def run(self, top_rgb, wrist_rgb, state, noise) -> dict:
        """One decision; returns every stage's output keyed like the package's golden file."""
        tr = {}
        for c, im in (("top", top_rgb), ("wrist", wrist_rgb)):
            tr[f"patches_{c}"] = self.preprocess(im)
            tr[f"vision_{c}"] = self.vision(tr[f"patches_{c}"])
            tr[f"tokens_{c}"] = self.connector(tr[f"vision_{c}"])
        tr["prefix_in"] = self.prefix_embed(tr["tokens_top"], tr["tokens_wrist"], state)
        kv = self.prefix(tr["prefix_in"])
        for i, (k, v) in enumerate(kv):
            tr[f"prefix_k{i}"], tr[f"prefix_v{i}"] = k, v
        xkv = self.cross_kv(kv)
        x = torch.as_tensor(noise).float()
        for s in range(self.steps):
            tr[f"velocity{s}"] = self.velocity(x, 1.0 - s / self.steps, kv, xkv)
            x = x - tr[f"velocity{s}"] / self.steps
        tr["actions_norm"] = x[:, :6]
        tr["actions"] = self.unnormalize_actions(x)
        return tr


def load_golden(folder: str | None = None) -> dict:
    cfg = load_port_config()
    return load_file(os.path.join(folder or package_dir(cfg), cfg["paths"]["golden"]))


def golden_inputs(golden: dict, frame: int) -> tuple:
    f = f"frame{frame}."
    return golden[f + "top_rgb"], golden[f + "wrist_rgb"], golden[f + "state"], golden[f + "noise"]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="x14 lid host reference vs the package's golden file")
    ap.add_argument("--hw-gelu", action="store_true", help="use the device's GELU (the board's oracle)")
    ap.add_argument("--bf16-weights", action="store_true", help="round the weights to bf16 first")
    args = ap.parse_args()
    golden = load_golden()
    model = X14LidReference(hw_gelu=args.hw_gelu, bf16_weights=args.bf16_weights)
    worst = float("inf")
    for frame in (0, 1):
        tr = model.run(*golden_inputs(golden, frame))
        for k, v in tr.items():
            s = snr_db(golden[f"frame{frame}.{k}"].float(), v)
            worst = min(worst, s)
            if s < 60:
                print(f"  frame{frame}.{k}: {s:.1f} dB")
    print(f"worst stage SNR {worst:.0f} dB")


if __name__ == "__main__":
    main()
