#!/usr/bin/env python3
"""
Haru-4B CPU/CUDA reference (higurashi-ai/Haru-4B). NO HARDWARE.

A self-contained port of the upstream PyTorch implementation
(https://github.com/higurashi-ai/Haru, Apache-2.0, commit 7fe6b76) written as the
flat matmul / conv / eltwise op sequence the accelerator path will mirror, so each
stage has a CPU oracle. Loads the raw safetensors state dict directly; neither
`transformers` nor the upstream `haru` package is needed except for `--validate`.

Also owns the host-side plumbing the accelerator path will share: weight lookup,
tokenizer, audio load/resample, prompt build, text sampling, golden dump.

Usage (repo root):
  python models/haru_4b/haru_4b_cpu_reference.py                       # apex.wav as the user, cuda if available
  python models/haru_4b/haru_4b_cpu_reference.py --device cpu --audio user.wav --reference voice.wav
  python models/haru_4b/haru_4b_cpu_reference.py --system-prompt "..." --speak-first --stereo
  python models/haru_4b/haru_4b_cpu_reference.py --validate            # exit 0 iff every stage matches upstream
  python models/haru_4b/haru_4b_cpu_reference.py --dump-golden         # haru_4b_bin/cpu_golden.npz
  python models/haru_4b/haru_4b_cpu_reference.py --lm-quant fp4 --dump-golden   # golden with the device's FP4 LM weights
  python models/haru_4b/haru_4b_cpu_reference.py --device-exact --dump-golden   # + FP4 flow head / codec, exp-form GELU

Full duplex, one LM position per 133 ms frame (3200 samples @ 24 kHz):

  user PCM frame t  --codec encoder-->  user latent[64] --user_audio_proj--+
  model latent t (fed back)  ---------------------------model_audio_proj--+--> sum [2560]
  model text token t (fed back)  -----------------------embed_tokens------+
        sum --> Qwen3.5-4B (32 layers) --> hidden [2560]
        hidden --> tied LM head --> text token t+1   (PAD = silent, EOP = about to speak)
        hidden + noise[64] --> MeanFlow head (1 step) --> latent t+1 --codec decoder--> PCM frame t+1

Architecture (upstream shapes, unpadded):
  LM x32      : pre-RMSNorm(1+w) -> mixer -> residual -> pre-RMSNorm -> gated-SiLU MLP (9216) -> residual
    linear x24: Gated DeltaNet. in_proj_qkv(8192) -> causal depthwise conv k4 -> silu -> q,k [16 heads x 128],
                v [32 heads x 128]; q,k L2-normed and shared by value-head pairs; per head state S[128,128]:
                S *= g; S += k (beta (v - S^T k))^T; y = S^T q; RMSNorm(y) * silu(z) -> out_proj
    full x8   : layers 3,7,..,31. q_proj -> [q, gate] per head (16 x 256), k/v 4 heads, q/k RMSNorm,
                partial RoPE (first 64 lanes, half-split, theta 1e7), causal SDPA, * sigmoid(gate) -> o_proj
  projector x2: fc1(64->2560) -> RMSNorm -> fc2(2560->2560), on (latent + latent_bias) * latent_scale
  flow head   : c = silu(cond_proj(hidden) + 4 scalar embeds); x = latent_proj(noise);
                4 x [x += gate * ffn(rms(x) * w * (1 + scale) + shift)], (shift, scale, gate) = ada(c);
                final: proj(rms(x) * (1 + scale) + shift); latent = noise + velocity
  codec       : causal conv stacks, 7 stages, channels 32..2048, total stride 3200. Block = RMSNorm ->
                depthwise conv k7 -> *gamma -> residual -> RMSNorm -> fc1 -> gelu -> fc2 -> *ffn_gamma -> residual

Precision follows upstream: weights and activations in `--dtype` (bf16 on CUDA by default, the released
dtype; fp32 on CPU), with float32 islands for norms, softmax, the delta-rule state and the PAD/EOP logits.

Accelerator obligations: see haru_4b_config.json hw_notes.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


with open(os.path.join(SCRIPT_DIR, "haru_4b_config.json")) as _f:
    CFG = json.load(_f)


def _cfg():
    return CFG


# ---------------------------------------------------------------------------
# primitive ops (each maps to one accelerator core)
# ---------------------------------------------------------------------------

def linear(x, w, b=None):
    return F.linear(x, w, b)


def rms_unit(x, eps):
    """x / rms(x) over the last dim, computed in float32, returned in x.dtype."""
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


def qwen_rms_norm(x, w, eps):
    """Qwen3_5RMSNorm: float32 norm with a (1 + w) gain (w is stored zero-centred)."""
    return (F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * (1.0 + w.float())).to(x.dtype)


def gated_rms_norm(y, z, w, eps):
    """Qwen3_5RMSNormGated: norm in float32, raw gain w, then * silu(z) in float32."""
    n = w * rms_unit(y, eps)
    return (n * F.silu(z.float())).to(y.dtype)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def rope_tables(pos0, T, rotary_dim, theta, device, dtype):
    """cos/sin [T, rotary_dim] for positions pos0..pos0+T-1 (half-split layout: emb = cat(freqs, freqs)).
    Text-only Qwen3.5 collapses the interleaved mRoPE sections to one 1-D position."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.int64, device=device).float() / rotary_dim))
    pos = torch.arange(pos0, pos0 + T, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin):
    """x [heads, T, D]; rotates the first rotary_dim lanes, the rest pass through."""
    r = cos.shape[-1]
    x_rot, x_pass = x[..., :r], x[..., r:]
    x1, x2 = x_rot[..., : r // 2], x_rot[..., r // 2:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return torch.cat([x_rot * cos + rotated * sin, x_pass], dim=-1)


# FP4 E2M1 code values, in code order (the accelerator's 4-bit weight format).
_FP4_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def fp4_64_roundtrip(w, rows_per_chunk=1024):
    """What an FP4_64 weight decodes to on the accelerator: 64-element blocks along
    the flattened row-major weight, one bf16 scale per block (absmax / 6), each element
    the nearest E2M1 code.  Same arithmetic, dtype and tie-breaking (CPU bf16, first
    minimum) as quantize_fp4_64 in haru_4b_test.py, so the golden uses the exact
    weights the device multiplies by."""
    assert w.dim() == 2 and w.shape[1] % 64 == 0
    table = torch.tensor(_FP4_E2M1, dtype=torch.bfloat16)
    out = torch.empty(w.shape, dtype=torch.float32)
    for r in range(0, w.shape[0], rows_per_chunk):
        x = w[r:r + rows_per_chunk].to(device="cpu", dtype=torch.bfloat16)
        blocks = x.reshape(-1, 64)
        scales = (blocks.abs().max(dim=1).values / torch.tensor(6.0, dtype=torch.bfloat16)
                  ).clamp(min=1e-8).to(torch.bfloat16)
        scaled = (blocks / scales[:, None]).to(torch.bfloat16)
        codes = torch.argmin(torch.abs(scaled.unsqueeze(-1) - table), dim=-1)
        out[r:r + rows_per_chunk] = (table[codes].float() * scales[:, None].float()).reshape(x.shape)
    return out.to(device=w.device, dtype=w.dtype)


def int8_64_roundtrip(w, rows_per_chunk=1024):
    """What an INT8 (the IF8 INT path) weight decodes to on the accelerator: 64-element
    blocks, one bf16 scale each (absmax / 127), codes -128..127.  Same bf16 arithmetic as
    quant_lib.quantize_int8, which haru_4b_test.py --lm-quant int8 packs the weights with."""
    assert w.dim() == 2 and w.shape[1] % 64 == 0
    out = torch.empty(w.shape, dtype=torch.float32)
    for r in range(0, w.shape[0], rows_per_chunk):
        x = w[r:r + rows_per_chunk].to(device="cpu", dtype=torch.bfloat16)
        blocks = x.reshape(-1, 64)
        scales = (blocks.abs().max(dim=1).values / torch.tensor(127.0, dtype=torch.bfloat16)
                  ).clamp(min=1e-8).to(torch.bfloat16)
        q = (blocks / scales[:, None]).to(torch.bfloat16).round().clamp(-128, 127)
        out[r:r + rows_per_chunk] = (q.float() * scales[:, None].float()).reshape(x.shape)
    return out.to(device=w.device, dtype=w.dtype)


# ---- accelerator weight layouts (shared with haru_4b_test.py) ----------------
# The device lowers every codec convolution to matmuls on channels-last [time, channel]
# rows.  These pure reshapes define the lowered matrices (B = [N_out, K_in], row-major);
# the *_merge functions are their exact inverses, so the reference can quantize a lowered
# matrix and run the original convolution with the decoded values.

def conv_down_split(w, stride):
    """CausalConv1d weight [Co, Ci, 2s] -> (Wa, Wb), each [Co, s*Ci] with K flattened as
    (time, channel).  out[j] = Wa . block[j] + Wb . block[j+1] over s-row blocks of [state; x]."""
    co, ci, k = w.shape
    m = w.permute(0, 2, 1).reshape(co, k * ci)
    return m[:, : stride * ci], m[:, stride * ci:]


def conv_down_merge(wa, wb, ci):
    co = wa.shape[0]
    return torch.cat([wa, wb], dim=1).reshape(co, -1, ci).permute(0, 2, 1)


def conv_up_split(w, stride):
    """CausalConvTranspose1d weight [Ci, Co, 2s] -> (Wcur, Wprev), each [s*Co, Ci].
    out block t = Wcur . x[t] + Wprev . x[t-1], N flattened as (time, channel)."""
    ci, co, _ = w.shape
    cur = w[:, :, :stride].permute(2, 1, 0).reshape(stride * co, ci)
    prev = w[:, :, stride:].permute(2, 1, 0).reshape(stride * co, ci)
    return cur, prev


def conv_up_merge(cur, prev, co):
    ci = cur.shape[1]
    f = lambda m: m.reshape(-1, co, ci).permute(2, 1, 0)
    return torch.cat([f(cur), f(prev)], dim=2)


def gelu_tanh(x):
    """The accelerator's previous GELU (HARU_CODEC_GELU=tanh on the device, --codec-gelu tanh
    here): x * sigmoid(1.59577 x + 0.071355 x^3), |error| < 4.8e-4 vs erf GELU, built from
    eltwise ops and an identity-matmul sigmoid.  The device default is gelu_exp."""
    return x * torch.sigmoid(1.5957691216057308 * x + 0.07135481282852834 * x * x * x)


def gelu_quick(x):
    """The accelerator's FUSED matmul activation, x * sigmoid(1.702 x) (LALU ACT mode,
    free on fc1's write-back).  |error| <= 2.03e-2 vs erf GELU, a systematic bias of the
    same sign in every block; measure it with --codec-gelu quick before using it."""
    return x * torch.sigmoid(1.702 * x)


# exp(R(m)) ~ 1 - Phi(|x|) for m = -|x|: bf16-exact Horner coefficients r0..r3 (fit in
# float64, max |GELU error| 2.9e-4; r3 > 0 and r2 < 0 keep R -> -inf on the tail).
GELU_EXP_POLY = (-0.6953125, 0.78125, -0.345703125, 0.0172119140625)


def gelu_exp(x):
    """The accelerator's native 64-lane GELU (no identity matmul): with xp = max(x, 0)
    and m = -|x| = (x - xp) - xp,  GELU(x) = xp + m * exp(R(m)).  Same op order as
    haru_4b_test._gelu_sram: MAXPOOL max, two subtracts, Horner with scalar
    multiply/adds, EXP, multiply, add.  The EXP argument is always <= r0 < 0."""
    r0, r1, r2, r3 = GELU_EXP_POLY
    xp = torch.clamp(x, min=0)
    m = (x - xp) - xp
    r = ((m * r3 + r2) * m + r1) * m + r0
    return xp + m * torch.exp(r)


CODEC_GELUS = {"erf": F.gelu, "tanh": gelu_tanh, "quick": gelu_quick, "exp": gelu_exp}


def codec_gelu_name(fn):
    return next((k for k, v in CODEC_GELUS.items() if v is fn), "custom")


def snr_db(ref, got):
    ref = ref.float().flatten()
    got = got.float().flatten()
    err = (ref - got).norm()
    return float("inf") if err == 0 else 20 * torch.log10(ref.norm() / err).item()


def cos_sim(ref, got):
    return F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

class HaruReference:
    def __init__(self, state_dict, cfg, device="cpu", dtype=torch.float32):
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        # Move tensor by tensor and drop the source so the bf16 -> fp32 peak stays near one copy.
        self.w = {}
        for k in list(state_dict.keys()):
            self.w[k] = state_dict.pop(k).to(device=self.device, dtype=dtype)

        m, lm = cfg["model"], cfg["lm"]
        self.sample_rate = m["sample_rate"]
        self.frame_samples = m["frame_samples"]
        self.latent_dim = m["latent_dim"]
        self.pad_id, self.eop_id, self.eos_id = m["pad_token_id"], m["eop_token_id"], m["eos_token_id"]

        self.H = lm["hidden_size"]
        self.num_layers = lm["num_layers"]
        self.eps = lm["rms_norm_eps"]
        self.linear_layers = set(lm["linear_attn_layer_indices"])
        fa, la = lm["full_attn"], lm["linear_attn"]
        self.Hq, self.Hkv, self.D = fa["num_heads"], fa["num_kv_heads"], fa["head_dim"]
        self.rotary_dim, self.rope_theta = fa["rotary_dim"], fa["rope_theta"]
        self.Hk, self.Hv = la["num_k_heads"], la["num_v_heads"]
        self.Dk, self.Dv = la["head_k_dim"], la["head_v_dim"]
        self.key_dim, self.value_dim, self.conv_dim = la["key_dim"], la["value_dim"], la["conv_dim"]
        self.conv_k = la["conv_kernel_size"]

        self.proj_eps = cfg["audio_proj"]["norm_eps"]
        hd = cfg["head"]
        self.head_layers, self.head_eps = hd["num_layers"], hd["norm_eps"]
        self.head_interval, self.head_steps = hd["interval_embed"], hd["num_steps"]
        half = hd["frequency_dim"] // 2
        self.head_freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=self.device) / half)

        cd = cfg["codec"]
        self.codec_eps = cd["norm_eps"]
        self.codec_noise = cd["latent_std"] / cd["sample_noise_div"]
        self.enc_seq = self._codec_sequence("encoder", cd["encoder_depths"], cd["encoder_strides"])
        self.dec_seq = self._codec_sequence("decoder", cd["decoder_depths"], cd["ratios"])
        self._silence = None
        self.lm_quant = self.head_quant = self.codec_quant = "none"
        self.codec_fp4_min = cd["fp4_min_elements"]
        self.codec_gelu = F.gelu

    # ---- language model ----------------------------------------------------

    def quantize_lm_int8(self):
        """The same projections as quantize_lm_fp4, in the accelerator's INT8 codec."""
        global fp4_64_roundtrip
        keep, fp4_64_roundtrip = fp4_64_roundtrip, int8_64_roundtrip
        try:
            self.quantize_lm_fp4()
        finally:
            fp4_64_roundtrip = keep
        self.lm_quant = "int8"

    def quantize_lm_fp4(self):
        """Replace every LM projection the accelerator stores as FP4_64 by its decoded
        value (in place).  Norm gains, in_proj_a / in_proj_b, conv1d and the delta-rule
        scalars stay bf16 on the device, and so here."""
        linear = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj")
        full = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
        mlp = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
        for i in range(self.num_layers):
            for name in (linear if i in self.linear_layers else full) + mlp:
                key = f"lm.layers.{i}.{name}.weight"
                self.w[key] = fp4_64_roundtrip(self.w[key])
        self.lm_quant = "fp4"

    def quantize_head_fp4(self, rt=None):
        """Flow-head matrices the accelerator stores as FP4_64 (latent_proj, final.proj and the
        scalar-embedding MLPs stay bf16 / fold into a constant)."""
        names = ["head.cond_proj", "head.final.ada"]
        for i in range(self.head_layers):
            names += [f"head.layers.{i}.{n}" for n in ("ada", "ffn.gate_proj", "ffn.up_proj", "ffn.down_proj")]
        for n in names:
            self.w[n + ".weight"] = (rt or fp4_64_roundtrip)(self.w[n + ".weight"])
        self.head_quant = "fp4" if rt is None else "int8"

    def quantize_codec_fp4(self, decoder_rt=None):
        """Codec matrices with >= fp4_min_elements go to FP4_64 on the accelerator, in their
        LOWERED layout (see conv_down_split / conv_up_split); everything smaller stays bf16."""
        thr = self.codec_fp4_min
        for kind, p, stride in self.enc_seq + self.dec_seq:
            # decoder_rt: the decoder's codec when it differs from FP4 (int8 quality profile)
            fp4_64_roundtrip = (decoder_rt if decoder_rt is not None and p.startswith("codec.decoder")
                                else globals()["fp4_64_roundtrip"])
            if kind == "block":
                for n in (".fc1.weight", ".fc2.weight"):
                    if self.w[p + n].numel() >= thr:
                        self.w[p + n] = fp4_64_roundtrip(self.w[p + n])
            elif kind == "conv" and stride > 1:
                w = self.w[p + ".weight"]
                wa, wb = conv_down_split(w, stride)
                if wa.numel() >= thr:
                    self.w[p + ".weight"] = conv_down_merge(
                        fp4_64_roundtrip(wa.contiguous()), fp4_64_roundtrip(wb.contiguous()), w.shape[1]).contiguous()
            elif kind == "up":
                w = self.w[p + ".weight"]
                cur, prev = conv_up_split(w, stride)
                if cur.numel() >= thr:
                    self.w[p + ".weight"] = conv_up_merge(
                        fp4_64_roundtrip(cur.contiguous()), fp4_64_roundtrip(prev.contiguous()), w.shape[1]).contiguous()
        self.codec_quant = "fp4" if decoder_rt is None else "fp4 encoder / int8 decoder"

    def lm_new_state(self):
        """Per-layer state: Gated DeltaNet = conv left context + fast-weight memory (constant size);
        full attention = growing K/V cache."""
        layers = []
        for i in range(self.num_layers):
            if i in self.linear_layers:
                layers.append({
                    "conv": torch.zeros(self.conv_dim, self.conv_k - 1, device=self.device, dtype=self.dtype),
                    "S": torch.zeros(self.Hv, self.Dk, self.Dv, device=self.device, dtype=torch.float32),
                })
            else:
                layers.append({
                    "k": torch.zeros(self.Hkv, 0, self.D, device=self.device, dtype=self.dtype),
                    "v": torch.zeros(self.Hkv, 0, self.D, device=self.device, dtype=self.dtype),
                })
        return {"pos": 0, "layers": layers}

    def _linear_attn(self, i, x, s):
        """Gated DeltaNet mixer. x [T, H] (already pre-normed) -> [T, H]; updates s in place."""
        w, p = self.w, f"lm.layers.{i}.linear_attn."
        T = x.shape[0]
        qkv = linear(x, w[p + "in_proj_qkv.weight"])                         # [T, conv_dim]
        z = linear(x, w[p + "in_proj_z.weight"]).reshape(T, self.Hv, self.Dv)
        b = linear(x, w[p + "in_proj_b.weight"])                             # [T, Hv]
        a = linear(x, w[p + "in_proj_a.weight"])                             # [T, Hv]

        # causal depthwise conv over time, left context carried in s["conv"]
        xin = torch.cat([s["conv"], qkv.t()], dim=-1)                        # [conv_dim, K-1+T]
        s["conv"] = xin[:, -(self.conv_k - 1):].clone()
        mixed = F.silu(F.conv1d(xin[None], w[p + "conv1d.weight"], groups=self.conv_dim))[0].t()

        q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(T, self.Hk, self.Dk)
        k = k.reshape(T, self.Hk, self.Dk)
        v = v.reshape(T, self.Hv, self.Dv)

        beta = torch.sigmoid(b).float()
        g = -w[p + "A_log"].float().exp() * F.softplus(a.float() + w[p + "dt_bias"])   # log decay, float32
        rep = self.Hv // self.Hk
        if rep > 1:                                                          # each key head serves `rep` value heads
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)

        # gated delta rule, float32, state S [Hv, Dk, Dv]
        q = l2norm(q).float() * (self.Dk ** -0.5)
        k = l2norm(k).float()
        v32 = v.float()
        S = s["S"]
        out = torch.empty(T, self.Hv, self.Dv, device=x.device, dtype=torch.float32)
        for t in range(T):
            S = S * g[t].exp()[:, None, None]
            kv_mem = (S * k[t][:, :, None]).sum(dim=-2)                      # [Hv, Dv]: what memory predicts for k
            delta = (v32[t] - kv_mem) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = (S * q[t][:, :, None]).sum(dim=-2)
        s["S"] = S

        y = gated_rms_norm(out.to(x.dtype), z, w[p + "norm.weight"], self.eps)
        return linear(y.reshape(T, self.value_dim), w[p + "out_proj.weight"])

    def _full_attn(self, i, x, s, cos, sin):
        """GQA with partial RoPE and a sigmoid output gate. x [T, H] (pre-normed) -> [T, H]."""
        w, p = self.w, f"lm.layers.{i}.self_attn."
        T = x.shape[0]
        qg = linear(x, w[p + "q_proj.weight"]).view(T, self.Hq, 2 * self.D)
        q, gate = qg.chunk(2, dim=-1)                                        # per head: [q, gate]
        gate = gate.reshape(T, self.Hq * self.D)
        q = qwen_rms_norm(q, w[p + "q_norm.weight"], self.eps).transpose(0, 1)                # [Hq, T, D]
        k = qwen_rms_norm(linear(x, w[p + "k_proj.weight"]).view(T, self.Hkv, self.D),
                          w[p + "k_norm.weight"], self.eps).transpose(0, 1)                   # [Hkv, T, D]
        v = linear(x, w[p + "v_proj.weight"]).view(T, self.Hkv, self.D).transpose(0, 1)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        past = s["k"].shape[1]
        s["k"] = torch.cat([s["k"], k], dim=1)
        s["v"] = torch.cat([s["v"], v], dim=1)
        groups = self.Hq // self.Hkv
        kk = s["k"].repeat_interleave(groups, dim=0)                         # [Hq, past+T, D]
        vv = s["v"].repeat_interleave(groups, dim=0)

        scores = torch.matmul(q, kk.transpose(1, 2)) * (self.D ** -0.5)      # [Hq, T, past+T]
        if T > 1:
            cols = torch.arange(past + T, device=x.device)[None, :]
            rows = past + torch.arange(T, device=x.device)[:, None]
            scores = scores.masked_fill(cols > rows, float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn, vv).transpose(0, 1).reshape(T, self.Hq * self.D)
        out = out * torch.sigmoid(gate)
        return linear(out, w[p + "o_proj.weight"])

    def lm_forward(self, x, state, layer_dump=None):
        """Run new positions x [T, H] on top of `state` -> final-normed hidden [T, H].
        `layer_dump` (list) receives each layer's output [T, H]."""
        w = self.w
        T = x.shape[0]
        cos, sin = rope_tables(state["pos"], T, self.rotary_dim, self.rope_theta, x.device, x.dtype)
        for i in range(self.num_layers):
            p = f"lm.layers.{i}."
            h = qwen_rms_norm(x, w[p + "input_layernorm.weight"], self.eps)
            if i in self.linear_layers:
                h = self._linear_attn(i, h, state["layers"][i])
            else:
                h = self._full_attn(i, h, state["layers"][i], cos, sin)
            x = x + h
            h = qwen_rms_norm(x, w[p + "post_attention_layernorm.weight"], self.eps)
            h = linear(F.silu(linear(h, w[p + "mlp.gate_proj.weight"])) * linear(h, w[p + "mlp.up_proj.weight"]),
                       w[p + "mlp.down_proj.weight"])
            x = x + h
            if layer_dump is not None:
                layer_dump.append(x)
        state["pos"] += T
        return qwen_rms_norm(x, w["lm.norm.weight"], self.eps)

    def logits(self, hidden):
        """Text logits [T, vocab] in float32 through the tied embedding."""
        return (hidden @ self.w["lm.embed_tokens.weight"].T).float()

    def logits_fp32(self, hidden, tokens):
        """Logits of a few tokens computed entirely in float32 (the PAD / EOP decision is
        often closer than bf16 resolves at the magnitude of those logits)."""
        return hidden.float() @ self.w["lm.embed_tokens.weight"][tokens].float().T

    # ---- input streams -----------------------------------------------------

    def scale_latents(self, raw):
        """Codec latents -> the normalized space of the head and projectors."""
        return (raw.float() + self.w["latent_bias"].float()) * self.w["latent_scale"].float()

    def unscale_latents(self, normalized):
        return normalized.float() / self.w["latent_scale"].float() - self.w["latent_bias"].float()

    def audio_proj(self, name, raw):
        """raw latents [T, 64] -> LM embedding space [T, H]."""
        w = self.w
        x = self.scale_latents(raw).to(self.dtype)
        x = linear(x, w[name + ".fc1.weight"], w[name + ".fc1.bias"])
        x = F.rms_norm(x, (x.shape[-1],), weight=w[name + ".norm.weight"], eps=self.proj_eps)
        return linear(x, w[name + ".fc2.weight"], w[name + ".fc2.bias"])

    def embed(self, tokens, model_latents=None, user_latents=None, model_mask=None, user_mask=None):
        """Sum the three streams: tokens [T] and raw latents [T, 64] -> [T, H]. A mask [T]
        zeroes an audio stream at positions that have none (card: neither; reference: no user)."""
        x = self.w["lm.embed_tokens.weight"][tokens]
        for name, latents, mask in (("model_audio_proj", model_latents, model_mask),
                                    ("user_audio_proj", user_latents, user_mask)):
            if latents is None:
                continue
            y = self.audio_proj(name, latents)
            if mask is not None:
                y = y * mask[:, None].to(y.dtype)
            x = x + y
        return x

    # ---- MeanFlow head -----------------------------------------------------

    def _scalar_embed(self, name, value):
        """Sinusoidal features of a scalar (tensor [1] in model dtype) -> two-layer MLP -> [H]."""
        w = self.w
        args = value.float()[:, None] * self.head_freqs
        feats = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(self.dtype)
        return linear(F.silu(linear(feats, w[f"head.{name}.fc1.weight"])), w[f"head.{name}.fc2.weight"])[0]

    def _head_ffn(self, p, x):
        w = self.w
        return linear(F.silu(linear(x, w[p + "gate_proj.weight"])) * linear(x, w[p + "up_proj.weight"]),
                      w[p + "down_proj.weight"])

    def head_velocity(self, z, cond, t, h, guidance):
        """z [64], projected condition cond [H] -> mean velocity [64]."""
        w = self.w

        def scalar(v):
            return torch.full((1,), v, device=self.device, dtype=self.dtype)

        omega = (1.0 - 1.0 / torch.full((1,), float(guidance), device=self.device)).to(self.dtype)
        c = cond + self._scalar_embed("t_embed", scalar(t))
        c = c + self._scalar_embed("dt_embed", scalar(self.head_interval))
        c = c + self._scalar_embed("h_embed", scalar(h))
        c = c + self._scalar_embed("omega_embed", omega)
        c = F.silu(c)
        x = linear(z, w["head.latent_proj.weight"])
        for i in range(self.head_layers):
            p = f"head.layers.{i}."
            shift, scale, gate = linear(c, w[p + "ada.weight"]).chunk(3, dim=-1)
            hh = rms_unit(x, self.head_eps) * w[p + "norm.weight"]
            x = x + gate * self._head_ffn(p + "ffn.", hh * (1 + scale) + shift)
        shift, scale = linear(c, w["head.final.ada.weight"]).chunk(2, dim=-1)
        return linear(rms_unit(x, self.head_eps) * (1 + scale) + shift, w["head.final.proj.weight"])

    def head_sample(self, hidden, noise, guidance):
        """LM hidden [H] and noise [64] -> normalized latent [64] (z += h * u, num_steps steps)."""
        cond = linear(hidden.to(noise.dtype), self.w["head.cond_proj.weight"])
        z, h = noise, 1.0 / self.head_steps
        for i in range(self.head_steps):
            z = z + h * self.head_velocity(z, cond, i * h, h, guidance)
        return z

    # ---- VibeVoice codec ---------------------------------------------------

    def _codec_sequence(self, side, depths, strides):
        """Flat layer list [(kind, weight prefix, stride)] in execution order."""
        seq = []
        for i, depth in enumerate(depths):
            if i == 0:
                seq.append(("conv", f"codec.{side}.stem", 1))
            elif side == "encoder":
                seq.append(("conv", f"codec.encoder.down.{i - 1}", strides[i - 1]))
            else:
                seq.append(("up", f"codec.decoder.up.{i - 1}", strides[i - 1]))
            seq.extend(("block", f"codec.{side}.stages.{i}.{j}", 1) for j in range(depth))
        seq.append(("conv", f"codec.{side}.head", 1))
        return seq

    def codec_new_state(self, seq):
        """Zero left context per layer: conv = (in_channels, kernel - stride) columns,
        block = its depthwise conv's (C, 6), transposed conv = (out_channels, stride) overlap tail."""
        state = []
        for kind, p, stride in seq:
            if kind == "conv":
                wt = self.w[p + ".weight"]
                shape = (wt.shape[1], wt.shape[2] - stride)
            elif kind == "block":
                wt = self.w[p + ".conv.weight"]
                shape = (wt.shape[0], wt.shape[2] - 1)
            else:
                shape = (self.w[p + ".weight"].shape[1], stride)
            state.append(torch.zeros(1, *shape, device=self.device, dtype=self.dtype))
        return state

    def _causal_conv(self, p, x, state, stride=1, groups=1):
        """x [1, C, T] with explicit left context -> (y, new context)."""
        wt = self.w[p + ".weight"]
        tail = x.shape[-1] % stride
        if tail:                                    # final partial hop of a whole-clip encode
            x = F.pad(x, (0, stride - tail))
        x = torch.cat([state, x], dim=-1)
        y = F.conv1d(x, wt, self.w[p + ".bias"], stride=stride, groups=groups)
        context = wt.shape[-1] - stride
        return y, x[..., x.shape[-1] - context:]

    def _causal_conv_transpose(self, p, x, state, stride):
        """kernel = 2 * stride; the state is the overlap tail added to the next call's head."""
        y = F.conv_transpose1d(x, self.w[p + ".weight"], stride=stride)
        n = x.shape[-1] * stride
        head = y[..., :n]
        head = torch.cat([head[..., :stride] + state, head[..., stride:]], dim=-1)
        return head + self.w[p + ".bias"][:, None], y[..., n:]

    def _codec_block(self, p, x, state):
        w = self.w
        h = rms_unit(x.transpose(1, 2), self.codec_eps) * w[p + ".norm.weight"]
        y, state = self._causal_conv(p + ".conv", h.transpose(1, 2), state, groups=x.shape[1])
        x = x + y * w[p + ".gamma"][:, None]
        h = rms_unit(x.transpose(1, 2), self.codec_eps) * w[p + ".ffn_norm.weight"]
        h = linear(self.codec_gelu(linear(h, w[p + ".fc1.weight"], w[p + ".fc1.bias"])),
                   w[p + ".fc2.weight"], w[p + ".fc2.bias"])
        return x + (h * w[p + ".ffn_gamma"]).transpose(1, 2), state

    def _codec_run(self, seq, x, state):
        new_state = []
        for (kind, p, stride), s in zip(seq, state):
            if kind == "conv":
                x, s = self._causal_conv(p, x, s, stride=stride)
            elif kind == "block":
                x, s = self._codec_block(p, x, s)
            else:
                x, s = self._causal_conv_transpose(p, x, s, stride)
            new_state.append(s)
        return x, new_state

    def codec_encode(self, audio, state=None):
        """audio [N] -> latent means [ceil(N / 3200), 64]. state=None encodes a whole clip from
        zero context; otherwise `state` (list) is updated in place for frame-by-frame streaming."""
        st = self.codec_new_state(self.enc_seq) if state is None else state
        x = audio.to(self.device, self.dtype)[None, None]
        x, new = self._codec_run(self.enc_seq, x, st)
        if state is not None:
            state[:] = new
        return x[0].t()

    def codec_decode(self, latents, state=None):
        """raw latents [T, 64] -> audio [T * 3200]."""
        st = self.codec_new_state(self.dec_seq) if state is None else state
        x = latents.to(self.device, self.dtype).t()[None]
        x, new = self._codec_run(self.dec_seq, x, st)
        if state is not None:
            state[:] = new
        return x[0, 0]

    def codec_sample(self, mean, generator):
        """Draw latents around mean [T, 64]: one noise scale for the call (upstream RNG order/shapes)."""
        m = mean[None]
        scale = torch.randn(1, 1, 1, device=m.device, dtype=m.dtype, generator=generator)
        noise = torch.randn(m.shape, device=m.device, dtype=m.dtype, generator=generator)
        return (m + scale * self.codec_noise * noise)[0]

    def silence_latent(self):
        """Latent of digital silence: the input of an audio stream with no sound yet."""
        if self._silence is None:
            silence = torch.zeros(16 * self.frame_samples)
            self._silence = self.codec_encode(silence)[-1].float()
        return self._silence


# ---------------------------------------------------------------------------
# text sampling (host side on the accelerator path too)
# ---------------------------------------------------------------------------

def dry_penalties(history, cfg):
    """{token: penalty} for tokens that would extend an earlier repeat (DRY)."""
    n = len(history)
    if n < max(1, cfg["allowed_length"]):
        return {}
    longest = {}
    last = history[-1]
    for j in range(n - 2, max(0, n - 1 - cfg["lookback"]) - 1, -1):
        if history[j] != last:
            continue
        length = 1
        while (length < cfg["max_match_length"] and j - length >= 0
               and history[j - length] == history[n - 1 - length]):
            length += 1
        if length >= cfg["allowed_length"]:
            candidate = history[j + 1]
            if length > longest.get(candidate, 0):
                longest[candidate] = length
    return {tok: min(cfg["max_penalty"], cfg["multiplier"] * cfg["base"] ** (length - cfg["allowed_length"]))
            for tok, length in longest.items()}


class DryState:
    """Running DRY history of the text stream; exempt tokens (PAD/EOP/EOS) never count."""

    def __init__(self, cfg, exempt):
        self.cfg, self.exempt = cfg, exempt
        self.history, self.penalties = [], {}
        self.history_size = cfg["lookback"] + cfg["max_match_length"] + 1

    def update(self, token):
        if token in self.exempt:
            return
        self.history.append(token)
        extra = len(self.history) - self.history_size
        if extra > 0:
            del self.history[:extra]
        self.penalties = {t: p for t, p in dry_penalties(self.history, self.cfg).items() if t not in self.exempt}

    def apply(self, logits):
        if self.penalties:
            ids = torch.tensor(list(self.penalties), device=logits.device)
            logits[ids] -= torch.tensor(list(self.penalties.values()), device=logits.device, dtype=logits.dtype)


def sample_token(logits, temperature, top_k, top_p, generator):
    """logits [1, vocab] float32 -> token id tensor [1]. temperature <= 0 is greedy."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if 0 < top_k < logits.shape[-1]:
        values, indices = torch.topk(logits, top_k, dim=-1)
    else:
        values, indices = torch.sort(logits, dim=-1, descending=True)
    probs = torch.softmax(values, dim=-1)
    if 0 < top_p < 1:
        probs = probs * (probs.cumsum(dim=-1) - probs < top_p)
    choice = torch.multinomial(probs, 1, generator=generator)
    return indices.gather(-1, choice)[:, 0]


class StreamDetokenizer:
    """Incremental text: a run of PAD / EOP renders as one space; a multi-byte character
    is held back until all of its tokens have arrived."""

    def __init__(self, tokenizer, silent_ids):
        self.tokenizer, self.silent_ids = tokenizer, silent_ids
        self._pending, self._in_gap = [], False

    def push(self, token):
        if token in self.silent_ids:
            if self._in_gap:
                return ""
            self._in_gap = True
            return " "
        self._in_gap = False
        self._pending.append(token)
        text = self.tokenizer.decode(self._pending, skip_special_tokens=False)
        if text.endswith("�"):
            return ""
        self._pending.clear()
        return text


# ---------------------------------------------------------------------------
# duplex session: prompt, then one user frame in / one model frame out
# ---------------------------------------------------------------------------

def build_prompt(model, tokenizer, system_prompt, reference, speak_first, generator):
    """Positions [0,P) system card (text only), [P,S) voice reference (model audio, text PAD..PAD EOP),
    then with speak_first an opening [PAD, EOP] grid carrying room tone / silence."""
    pad, eop, D = model.pad_id, model.eop_id, model.latent_dim
    card = []
    if system_prompt:
        card = tokenizer.encode(f"<|im_start|>system\n{system_prompt}<|im_end|>\n", add_special_tokens=False).ids
    ref_latents = None
    if reference is not None and len(reference):
        ref_latents = model.codec_sample(model.codec_encode(reference), generator).float()
    n_ref = 0 if ref_latents is None else ref_latents.shape[0]
    grid = [pad, eop] if speak_first else []
    if not card and not n_ref and not grid:
        grid = [pad]
    tokens = card + ([pad] * (n_ref - 1) + [eop] if n_ref else []) + grid
    n, n_card, n_grid = len(tokens), len(card), len(grid)

    model_latents = torch.zeros(n, D, device=model.device)
    user_latents = torch.zeros(n, D, device=model.device)
    if n_ref:
        model_latents[n_card:n_card + n_ref] = ref_latents
    if n_grid:
        tone = model.silence_latent()
        whole = 0 if reference is None else len(reference) // model.frame_samples
        if ref_latents is not None and whole:      # the reference's quietest frame = the speaker's noise floor
            energy = reference[: whole * model.frame_samples].reshape(whole, -1).square().mean(dim=1)
            tone = ref_latents[int(energy.argmin())]
        model_latents[n - n_grid:] = tone
        user_latents[n - n_grid:] = model.silence_latent()
    positions = torch.arange(n, device=model.device)
    return {
        "tokens": torch.tensor(tokens, device=model.device),
        "model_latents": model_latents, "user_latents": user_latents,
        "model_mask": positions >= n_card, "user_mask": positions >= n - n_grid,
    }


class DuplexSession:
    """Frame t of the model comes from the hidden state at the previous position. When user frame t
    arrives, the position text[t] + model_audio[t] + user_audio[t] runs and yields frame t + 1."""

    PREFILL_CHUNK = 512

    def __init__(self, model, tokenizer, system_prompt="", reference=None, seed=0, guidance=None,
                 temperature=None, top_k=None, top_p=None, eop_bias=None, speak_first=False,
                 use_dry=True, dump=None):
        sp = model.cfg["sampling"]
        self.model, self.tokenizer = model, tokenizer
        self.system_prompt, self.reference = system_prompt, reference
        self.seed, self.speak_first = seed, speak_first
        self.guidance = model.cfg["head"]["guidance_scale"] if guidance is None else guidance
        self.temperature = sp["temperature"] if temperature is None else temperature
        self.top_k = sp["top_k"] if top_k is None else top_k
        self.top_p = sp["top_p"] if top_p is None else top_p
        self.eop_bias = sp["eop_bias"] if eop_bias is None else eop_bias
        self.silent = {model.pad_id, model.eop_id}
        self.banned = sorted(self.silent | {model.eos_id})
        self.stream_ids = torch.tensor([model.pad_id, model.eop_id], device=model.device)
        self.dry = DryState(sp["dry"], set(self.banned)) if use_dry else None
        self.detok = StreamDetokenizer(tokenizer, self.silent)
        self.generator = torch.Generator(device=model.device)
        self.dump = dump
        self.index = 0
        self.prompt_length = 0

    @torch.no_grad()
    def start(self):
        """Run the prompt and produce model frame 0. Returns (audio[3200] float32 np, token id, text)."""
        m = self.model
        self.generator.manual_seed(self.seed)
        self.enc_state = m.codec_new_state(m.enc_seq)
        self.dec_state = m.codec_new_state(m.dec_seq)
        self.lm_state = m.lm_new_state()
        prompt = build_prompt(m, self.tokenizer, self.system_prompt, self.reference, self.speak_first, self.generator)
        self.force_text = 1 if self.speak_first else 0
        n = prompt["tokens"].shape[0]
        hidden = None
        for s in range(0, n, self.PREFILL_CHUNK):
            e = min(n, s + self.PREFILL_CHUNK)
            emb = m.embed(prompt["tokens"][s:e], prompt["model_latents"][s:e], prompt["user_latents"][s:e],
                          prompt["model_mask"][s:e], prompt["user_mask"][s:e])
            if self.dump is not None:
                self.dump.setdefault("prompt_embeds", []).append(emb)
            hidden = m.lm_forward(emb, self.lm_state)[-1]
        self.prompt_length = n
        if self.dump is not None:
            self.dump["prompt_tokens"] = prompt["tokens"]
        return self._emit(hidden)

    @torch.no_grad()
    def step(self, user_audio):
        """Consume one user frame (3200 samples @ 24 kHz); return the next model frame."""
        m = self.model
        audio = torch.as_tensor(user_audio, dtype=torch.float32).reshape(-1)
        if audio.shape[0] != m.frame_samples:
            raise ValueError(f"a user frame is {m.frame_samples} samples, got {audio.shape[0]}")
        user_mean = m.codec_encode(audio, self.enc_state)                    # [1, 64]
        user_latent = m.codec_sample(user_mean, self.generator).float()
        emb = m.embed(self.token, self.latent, user_latent)                  # [1, H]
        layers = [] if self.dump is not None else None
        hidden = m.lm_forward(emb, self.lm_state, layer_dump=layers)[-1]
        if self.dump is not None:
            self.dump.setdefault("user_mean", []).append(user_mean[0])
            self.dump.setdefault("user_latent", []).append(user_latent[0])
            self.dump.setdefault("lm_in", []).append(emb[0])
            self.dump.setdefault("layer_out", []).append(torch.stack([x[0] for x in layers]))
        return self._emit(hidden)

    def _emit(self, hidden):
        """Sample the next frame's text token and audio from hidden [H]."""
        m = self.model
        logits = m.logits(hidden[None])                                      # [1, vocab] float32
        if self.dry is not None:
            self.dry.apply(logits[0])
        logits[:, self.stream_ids] = m.logits_fp32(hidden[None], self.stream_ids)
        if self.eop_bias:
            logits[:, m.eop_id] += self.eop_bias
        if self.force_text > 0:
            logits[:, self.banned] = float("-inf")
            self.force_text -= 1
        token = sample_token(logits, self.temperature, self.top_k, self.top_p, self.generator)

        noise = torch.randn(1, m.latent_dim, device=m.device, dtype=m.dtype, generator=self.generator)
        normalized = m.head_sample(hidden, noise[0], self.guidance)          # [64]
        latent = m.unscale_latents(normalized)[None]                         # raw latent [1, 64]
        audio = m.codec_decode(latent, self.dec_state).float().clamp(-1.0, 1.0)

        self.token, self.latent = token, latent
        token_id = int(token)
        if self.dry is not None:
            self.dry.update(token_id)
        if self.dump is not None:
            d = self.dump
            d.setdefault("hidden", []).append(hidden)
            if len(d["hidden"]) <= 4:           # text-head oracle: raw tied-embedding logits (before DRY / fp32 fix)
                d.setdefault("logits", []).append(m.logits(hidden[None])[0])
            d.setdefault("token_ids", []).append(token_id)
            d.setdefault("noise", []).append(noise[0])
            d.setdefault("latent_norm", []).append(normalized)
            d.setdefault("latent", []).append(latent[0])
        self.index += 1
        return audio.cpu().numpy(), token_id, self.detok.push(token_id)


@torch.no_grad()
def encoder_fp32_oracle(model, user_pcm, frames, gelu=None):
    """The codec encoder in float32 on the same (possibly FP4-decoded) weights, streaming.
    On near-silent input the bf16 encoder is ill-conditioned: RMSNorm amplifies rounding noise
    and two bf16 implementations agree to only ~10 dB.  This is the oracle that tells such
    frames apart from real errors.  gelu: None = the model's own codec GELU; pass F.gelu
    for the erf oracle a GELU lowering is judged against."""
    sd = {k: v.detach().float().cpu() for k, v in model.w.items() if k.startswith("codec.encoder.")}
    enc = HaruReference(sd, model.cfg, device="cpu", dtype=torch.float32)
    enc.dec_seq, enc.codec_gelu = [], (model.codec_gelu if gelu is None else gelu)
    state = enc.codec_new_state(enc.enc_seq)
    fs = enc.frame_samples
    pcm = torch.as_tensor(user_pcm, dtype=torch.float32)
    return torch.cat([enc.codec_encode(pcm[i * fs:(i + 1) * fs], state) for i in range(frames)])


@torch.no_grad()
def decoder_fp32_oracle(model, latents, gelu=None):
    """The codec decoder in float32 on the same weights and the same raw latents, streaming
    -> PCM [frames * 3200].  Quiet output frames are ill-conditioned in bf16 like quiet input
    frames are for the encoder."""
    sd = {k: v.detach().float().cpu() for k, v in model.w.items() if k.startswith("codec.decoder.")}
    dec = HaruReference(sd, model.cfg, device="cpu", dtype=torch.float32)
    dec.enc_seq, dec.codec_gelu = [], (model.codec_gelu if gelu is None else gelu)
    state = dec.codec_new_state(dec.dec_seq)
    lat = torch.as_tensor(latents, dtype=torch.float32)
    return torch.cat([dec.codec_decode(lat[t:t + 1], state) for t in range(lat.shape[0])])


@torch.no_grad()
def lm_fp32_oracle(model, prompt_embeds, lm_in):
    """Teacher-forced float32 LM on the same (possibly FP4-decoded) weights and the SAME inputs
    the bf16 run saw -> hidden [1 + frames, H].  The LM computed in bf16 is only 15-40 dB from
    float32 at its last layers (measured), so a bf16 implementation can only be judged against
    another bf16 one THROUGH this oracle: both should sit equally far from it."""
    sd = {k: v.detach().float().cpu() for k, v in model.w.items()
          if k.startswith("lm.layers.") or k == "lm.norm.weight"}
    lm = HaruReference(sd, model.cfg, device="cpu", dtype=torch.float32)
    state = lm.lm_new_state()
    hidden = [lm.lm_forward(torch.as_tensor(prompt_embeds, dtype=torch.float32), state)[-1]]
    x = torch.as_tensor(lm_in, dtype=torch.float32)
    for t in range(x.shape[0]):
        hidden.append(lm.lm_forward(x[t:t + 1], state)[-1])
    return torch.stack(hidden)


def run_conversation(session, user_pcm):
    """Feed a recording of the user frame by frame. Model frame t is heard while the user speaks
    frame t and was computed from the user's frames before t, so the last user frame needs no step."""
    fs = session.model.frame_samples
    count = len(user_pcm) // fs
    frames = [session.start()]
    times = []
    for i in range(count - 1):
        t0 = time.time()
        frames.append(session.step(user_pcm[i * fs:(i + 1) * fs]))
        times.append(time.time() - t0)
    reply = np.concatenate([f[0] for f in frames])
    tokens = [f[1] for f in frames]
    text = "".join(f[2] for f in frames).strip()
    return reply, tokens, text, times


# ---------------------------------------------------------------------------
# weights / tokenizer / audio
# ---------------------------------------------------------------------------

HF_REPO = CFG["paths"]["hf_model_repo"]
BIN_DIR = os.path.join(SCRIPT_DIR, CFG["paths"]["weights_dir"])
WEIGHT_FILES = ["model.safetensors", "config.json", "tokenizer.json"]
SAMPLE_RATE = CFG["model"]["sample_rate"]
FRAME_SAMPLES = CFG["model"]["frame_samples"]
DEFAULT_AUDIO = os.path.normpath(os.path.join(SCRIPT_DIR, CFG["defaults"]["default_audio"]))
DEFAULT_OUTPUT = os.path.join(SCRIPT_DIR, CFG["defaults"]["default_output"])
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def ensure_weights():
    """haru_4b_bin/ if the files are there, else the Hugging Face cache (10.5 GB, downloaded once)."""
    os.makedirs(BIN_DIR, exist_ok=True)
    if all(os.path.exists(os.path.join(BIN_DIR, f)) for f in WEIGHT_FILES):
        print(f"Using weights in {BIN_DIR}")
        root = BIN_DIR
    else:
        from huggingface_hub import snapshot_download
        root = snapshot_download(HF_REPO, allow_patterns=WEIGHT_FILES)
        print(f"Using weights from the Hugging Face cache: {root}")
    return {f: os.path.join(root, f) for f in WEIGHT_FILES}


def load_state_dict(path):
    from safetensors.torch import load_file
    return load_file(path)


def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def load_audio(path, max_seconds=None):
    """Returns float32 mono 24 kHz numpy [N]."""
    import soundfile as sf
    pcm, sr = sf.read(path, dtype="float32", always_2d=True)
    pcm = pcm.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), SAMPLE_RATE)
        pcm = resample_poly(pcm, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    if max_seconds is not None and len(pcm) > int(max_seconds * SAMPLE_RATE):
        print(f"[warn] audio {len(pcm)/SAMPLE_RATE:.1f}s truncated to {max_seconds}s")
        pcm = pcm[: int(max_seconds * SAMPLE_RATE)]
    return pcm.astype(np.float32)


def pad_to_frames(pcm):
    count = max(1, -(-len(pcm) // FRAME_SAMPLES))
    return np.pad(pcm, (0, count * FRAME_SAMPLES - len(pcm)))


def prepare_reference(pcm, max_seconds):
    """Voice reference: leading/trailing audio quieter than -45 dBFS cut (20 ms RMS windows,
    0.2 s margin), then at most the last max_seconds."""
    window = SAMPLE_RATE // 50
    count = len(pcm) // window
    if count:
        rms = np.sqrt(np.mean(pcm[: count * window].reshape(count, window) ** 2, axis=1) + 1e-12)
        voiced = np.flatnonzero(20.0 * np.log10(rms) > -45.0)
        if voiced.size == 0:
            return pcm[:0]
        margin = int(0.2 * SAMPLE_RATE)
        pcm = pcm[max(0, int(voiced[0]) * window - margin): min(len(pcm), (int(voiced[-1]) + 1) * window + margin)]
    return pcm[-int(max_seconds * SAMPLE_RATE):]


# ---------------------------------------------------------------------------
# validation against upstream (pip install -e <Haru checkout>/haru)
# ---------------------------------------------------------------------------

def validate_vs_upstream(up, ref_model, tokenizer, user_pcm, reference, system_prompt, seed, threshold):
    """Stage by stage with identical inputs, then a seeded end-to-end run. Returns True iff every
    stage clears `threshold` dB and the next-token argmax agrees at every checked position."""
    from haru.prompt import build_prompt as up_build_prompt
    from haru.session import DuplexConfig as UpConfig, DuplexSession as UpSession

    dev, fs = ref_model.device, ref_model.frame_samples
    ok = True

    def check(name, a, b):
        nonlocal ok
        s = snr_db(a, b)
        ok = ok and s >= threshold
        print(f"[validate] {name:<24s} SNR {s:7.1f} dB  cos {cos_sim(a, b):.6f}  {'ok' if s >= threshold else 'FAIL'}")

    with torch.no_grad():
        pcm = torch.from_numpy(user_pcm)
        # 1/2 codec: upstream whole-clip vs ours frame-by-frame streaming
        up_mean = up.codec.encode(pcm)[0]
        st = ref_model.codec_new_state(ref_model.enc_seq)
        our_mean = torch.cat([ref_model.codec_encode(pcm[i:i + fs], st) for i in range(0, len(pcm), fs)])
        check("codec encoder (stream)", up_mean, our_mean)
        up_audio = up.codec.decode(up_mean[None])[0]
        st = ref_model.codec_new_state(ref_model.dec_seq)
        our_audio = torch.cat([ref_model.codec_decode(up_mean[i:i + 1], st) for i in range(up_mean.shape[0])])
        check("codec decoder (stream)", up_audio, our_audio)

        # 3 prompt embeddings + LM prefill (upstream uses the chunked delta rule, ours the recurrence)
        ref_clip = reference if reference is not None else pcm[: 2 * SAMPLE_RATE]
        gen = torch.Generator(device=dev).manual_seed(seed)
        prompt = up_build_prompt(up.config, up.codec, up.tokenizer, system_prompt, ref_clip, False, gen)
        up_emb = up.embed(prompt.tokens[None], prompt.model_latents[None], prompt.user_latents[None],
                          prompt.model_mask[None], prompt.user_mask[None])
        our_emb = ref_model.embed(prompt.tokens, prompt.model_latents, prompt.user_latents,
                                  prompt.model_mask, prompt.user_mask)
        check("embed (3 streams)", up_emb[0], our_emb)
        cache = up.new_cache()
        up_hid = up(up_emb, cache)[0]
        state = ref_model.lm_new_state()
        our_hid = ref_model.lm_forward(our_emb, state)
        check(f"LM prefill T={our_emb.shape[0]}", up_hid, our_hid)
        argmax_ok = bool((up.logits(up_hid).argmax(-1) == ref_model.logits(our_hid).argmax(-1)).all())

        # 4 LM single-position steps on top of the cache (the live-frame path)
        tok = torch.tensor([ref_model.pad_id], device=dev)
        up_h, our_h = [], []
        for i in range(min(8, up_mean.shape[0] - 1)):
            lat, ulat = up_mean[i:i + 1].float(), up_mean[i + 1:i + 2].float()
            up_h.append(up(up.embed(tok[None], lat[None], ulat[None]), cache)[0, -1])
            our_h.append(ref_model.lm_forward(ref_model.embed(tok, lat, ulat), state)[-1])
        if up_h:
            up_h, our_h = torch.stack(up_h), torch.stack(our_h)
            check(f"LM decode x{len(up_h)}", up_h, our_h)
            argmax_ok = argmax_ok and bool(
                (up.logits(up_h).argmax(-1) == ref_model.logits(our_h).argmax(-1)).all())
        print(f"[validate] next-token argmax match: {argmax_ok}")
        ok = ok and argmax_ok

        # 5 flow head on upstream's hidden state
        noise = torch.randn(1, ref_model.latent_dim, device=dev, dtype=ref_model.dtype, generator=gen)
        g = ref_model.cfg["head"]["guidance_scale"]
        check("flow head", up.head.sample(up_hid[-1:], noise, g)[0], ref_model.head_sample(up_hid[-1], noise[0], g))

        # 6 seeded end-to-end (informational: sampling makes it chaotic past the first mismatch)
        n = min(16, len(pcm) // fs)
        sess = UpSession(up, system_prompt, reference, UpConfig(seed=seed, max_frames=n + 1))
        up_frames = [sess.start()] + [sess.step(pcm[i * fs:(i + 1) * fs]) for i in range(n - 1)]
        ours = DuplexSession(ref_model, tokenizer, system_prompt, reference, seed=seed)
        reply, tokens, _, _ = run_conversation(ours, user_pcm[: n * fs])
        up_tokens = [f.token for f in up_frames]
        same = sum(a == b for a, b in zip(tokens, up_tokens))
        up_reply = torch.from_numpy(np.concatenate([f.audio for f in up_frames]))
        print(f"[validate] end-to-end {n} frames: tokens {same}/{n} equal, "
              f"reply audio SNR {snr_db(up_reply, torch.from_numpy(reply)):.1f} dB (informational)")
    return ok


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Haru-4B full-duplex speech -- CPU/CUDA reference (no hardware)")
    ap.add_argument("--audio", default=DEFAULT_AUDIO, help="recording of the user (any rate, mixed to mono)")
    ap.add_argument("--output", default=DEFAULT_OUTPUT, help="the model's reply (24 kHz WAV)")
    ap.add_argument("--reference", help="voice the model speaks with (3-180 s of one speaker)")
    ap.add_argument("--system-prompt", default="", help="character card text")
    ap.add_argument("--speak-first", action="store_true", help="the model opens the conversation")
    ap.add_argument("--stereo", action="store_true", help="write the user on the left channel, the model on the right")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=sorted(DTYPES), help="default: bf16 on cuda (released dtype), fp32 on cpu")
    ap.add_argument("--max-seconds", type=float, default=CFG["defaults"]["max_seconds"])
    ap.add_argument("--seed", type=int, default=CFG["defaults"]["seed"])
    ap.add_argument("--temperature", type=float, default=CFG["sampling"]["temperature"], help="<= 0 is greedy")
    ap.add_argument("--top-k", type=int, default=CFG["sampling"]["top_k"])
    ap.add_argument("--guidance-scale", type=float, default=CFG["head"]["guidance_scale"])
    ap.add_argument("--no-dry", action="store_true", help="disable the DRY repetition penalty")
    ap.add_argument("--device-exact", action="store_true",
                    help="everything the accelerator does differently: FP4 LM + flow-head + large codec "
                         "weights and the exp-form GELU (the golden for haru_4b_test.py --stages)")
    ap.add_argument("--lm-quant", choices=["none", "fp4", "int8"], default="none",
                    help="fp4: run the LM projections with the accelerator's FP4_64 weights "
                         "(use for the golden haru_4b_test.py compares against)")
    ap.add_argument("--validate", action="store_true", help="compare every stage against the upstream haru package")
    ap.add_argument("--dump-golden", action="store_true", help="write haru_4b_bin/cpu_golden.npz")
    ap.add_argument("--golden-out", help="write the golden here instead of haru_4b_bin/cpu_golden.npz")
    ap.add_argument("--codec-gelu", choices=sorted(CODEC_GELUS),
                    help="codec activation: erf (released model), exp (--device-exact default: the "
                         "device's native MAXPOOL + EXP lowering), tanh (the device with "
                         "HARU_CODEC_GELU=tanh), quick (the hardware's fused x * sigmoid(1.702 x))")
    args = ap.parse_args()

    device = args.device
    dtype = DTYPES[args.dtype or ("bf16" if device.startswith("cuda") else "fp32")]

    files = ensure_weights()
    tok = load_tokenizer(files["tokenizer.json"])
    user_pcm = pad_to_frames(load_audio(args.audio, args.max_seconds))
    n_frames = len(user_pcm) // FRAME_SAMPLES
    print(f"audio: {args.audio}  {len(user_pcm)/SAMPLE_RATE:.2f}s @ {SAMPLE_RATE} Hz = {n_frames} frames")
    reference = None
    if args.reference:
        reference = torch.from_numpy(prepare_reference(load_audio(args.reference),
                                                       CFG["defaults"]["reference_seconds"]))
        print(f"reference: {args.reference}  {len(reference)/SAMPLE_RATE:.2f}s")

    t0 = time.time()
    up = None
    if args.validate:
        # Build ours on upstream's tensors so the 5.27B parameters exist once.
        from haru.models.loaders import load_model
        up = load_model(os.path.dirname(files["model.safetensors"]), device=device, dtype=dtype)
        state = dict(up.state_dict())
    else:
        state = load_state_dict(files["model.safetensors"])
    model = HaruReference(state, CFG, device=device, dtype=dtype)
    print(f"weights loaded ({len(model.w)} tensors) in {time.time()-t0:.1f}s on {device} "
          f"as {'bf16' if dtype == torch.bfloat16 else 'fp32'}")

    if args.device_exact and args.lm_quant == "none":
        args.lm_quant = "fp4"
    if args.lm_quant == "int8":
        t0 = time.time()
        model.quantize_lm_int8()
        print(f"LM projections replaced by their INT8_64 values in {time.time()-t0:.1f}s")
    if args.lm_quant == "fp4":
        if args.validate:
            sys.exit("--lm-quant fp4 changes the weights; --validate compares the released weights")
        t0 = time.time()
        model.quantize_lm_fp4()
        print(f"LM projections replaced by their FP4_64 values in {time.time()-t0:.1f}s")
    if args.device_exact:
        t0 = time.time()
        # int8 profile: LM, flow head and codec decoder in 8-bit; codec encoder stays FP4
        rt = int8_64_roundtrip if args.lm_quant == "int8" else None
        model.quantize_head_fp4(rt)
        model.quantize_codec_fp4(rt)
        model.codec_gelu = gelu_exp
        print(f"flow head ({model.head_quant}) + large codec matrices ({model.codec_quant}), "
              f"codec GELU -> exp form ({time.time()-t0:.1f}s)")
    if args.codec_gelu:
        model.codec_gelu = CODEC_GELUS[args.codec_gelu]
        print(f"codec GELU -> {args.codec_gelu}")

    if args.validate:
        threshold = 60.0 if dtype == torch.float32 else 25.0
        ok = validate_vs_upstream(up, model, tok, user_pcm, reference, args.system_prompt, args.seed, threshold)
        print(f"[validate] {'PASS' if ok else 'FAIL'} (threshold {threshold:.0f} dB)")
        sys.exit(0 if ok else 1)

    dump = {} if args.dump_golden else None
    session = DuplexSession(model, tok, args.system_prompt, reference, seed=args.seed,
                            guidance=args.guidance_scale, temperature=args.temperature, top_k=args.top_k,
                            speak_first=args.speak_first, use_dry=not args.no_dry, dump=dump)
    t0 = time.time()
    reply, tokens, text, times = run_conversation(session, user_pcm)
    dt = time.time() - t0
    step_ms = 1000 * float(np.median(times)) if times else 0.0
    silent = sum(t in session.silent for t in tokens)
    print(f"\n>>> {text}\n({n_frames} frames, prompt {session.prompt_length} positions, "
          f"{silent}/{len(tokens)} silent text frames, {step_ms:.1f} ms/frame median "
          f"vs {CFG['model']['frame_ms']:.1f} ms budget, total {dt:.2f}s, RTF {dt/(len(user_pcm)/SAMPLE_RATE):.3f})")

    import soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    sf.write(args.output, np.stack([user_pcm, reply], axis=1) if args.stereo else reply, SAMPLE_RATE)
    print(f"reply written: {args.output}")

    if args.dump_golden:
        out = args.golden_out or os.path.join(SCRIPT_DIR, CFG["paths"]["golden_file"])
        arrays = {}
        for k, v in dump.items():
            if k == "token_ids":
                arrays[k] = np.array(v, dtype=np.int64)
            elif k == "prompt_tokens":
                arrays[k] = v.cpu().numpy()
            elif k == "prompt_embeds":
                arrays[k] = torch.cat(v).float().cpu().numpy()
            else:
                arrays[k] = torch.stack(v).float().cpu().numpy()
        if "user_mean" in arrays:
            arrays["user_mean_fp32"] = encoder_fp32_oracle(model, user_pcm, arrays["user_mean"].shape[0]).numpy()
        arrays["reply_pcm_fp32"] = decoder_fp32_oracle(model, arrays["latent"]).numpy()
        if "lm_in" in arrays:
            t0 = time.time()
            arrays["hidden_fp32"] = lm_fp32_oracle(model, arrays["prompt_embeds"], arrays["lm_in"]).numpy()
            print(f"float32 LM oracle ({time.time()-t0:.1f}s)")
        np.savez(out, **arrays, user_pcm=user_pcm, reply_pcm=reply, lm_quant=np.array(model.lm_quant),
                 head_quant=np.array(model.head_quant), codec_quant=np.array(model.codec_quant),
                 codec_gelu=np.array(codec_gelu_name(model.codec_gelu)))
        print(f"golden written: {out} ({ {k: v.shape for k, v in arrays.items()} })")


if __name__ == "__main__":
    main()
