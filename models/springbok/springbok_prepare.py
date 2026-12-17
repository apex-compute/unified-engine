#!/usr/bin/env python3
"""Download Springbok and write its engine-ready weights.

  1. fetch big_driving_supercombo.onnx (766 MB) into models/springbok/springbok_bin/ and
     verify its sha256
  2. lower it as springbok_matmul_staged.py does -- convs to [N, K] matmul weights, input
     normalisation folded into the stem, layer-scale folded into fc2, depthwise 7x7 as
     block-diagonal [groups, 64, 3136] -- and drop the tensors that lowering replaces
  3. write springbok_weights.bin plus a sibling .json manifest, readable by
     nn_lib.load_weight_cache: {name: {offset, size, shape, dtype}}, tensors 128-byte aligned

Names: "vision.lowered.*" are the lowered conv/MLP weights (see SpringbokMatmulStaged.M);
everything else keeps its ONNX name without the "model." prefix. Linear weights are [N, K].

  python models/springbok/springbok_prepare.py                 # fp16, the checkpoint's own format
  python models/springbok/springbok_prepare.py --format bf16
"""

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import torch

from springbok_cpu_reference import HF_URL
from springbok_matmul_staged import SpringbokMatmulStaged

ONNX_SHA256 = "4eca9a8288968bf0a7d2e0d783b2d4cf02438ed189b06d25380872f06ec7c772"
BIN_DIR = Path(__file__).resolve().parent / "springbok_bin"
ALIGN = 128
# replaced by a "vision.lowered.*" tensor, or folded into one
REPLACED = ("stem.0.weight", "stem.0.bias", "downsample.1.weight", "downsample.1.bias", "conv_dw.weight",
            "mlp.fc2.weight", "mlp.fc2.bias", ".gamma", "head.fc.weight", "head.fc.bias",
            "vision._mean", "vision._std", "_supercombo_mask")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(path):
    if path.exists() and sha256(path) == ONNX_SHA256:
        print(f"ONNX: {path} (cached, sha256 ok)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    print(f"ONNX: downloading {HF_URL}")
    with urllib.request.urlopen(HF_URL) as r, open(tmp, "wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {done / 1048576:.0f} / {total / 1048576:.0f} MB", end="", flush=True)
    print()
    if (got := sha256(tmp)) != ONNX_SHA256:
        raise SystemExit(f"sha256 mismatch for {tmp}: got {got}, want {ONNX_SHA256}")
    os.replace(tmp, path)
    print(f"ONNX: {path} (sha256 ok)")


def engine_tensors(onnx_path, dw_group):
    """{name: float32 tensor} of everything the staged forward pass reads."""
    model = SpringbokMatmulStaged(onnx_path, "cpu", torch.float32, dw_group=dw_group)
    out = {k: v for k, v in model.W.items() if v.is_floating_point() and not k.endswith(REPLACED)}
    out |= {f"vision.lowered.{k}": v for k, v in model.M.items()}
    return out


def write_bin(tensors, bin_path, fmt):
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[fmt]
    manifest, worst = {}, (0.0, None)
    with open(bin_path, "wb") as f:
        for name, t in tensors.items():
            q = t.to(dtype)
            if not torch.isfinite(q).all():
                raise SystemExit(f"{name} overflows {fmt}")
            err = ((q.float() - t.float()).abs().max() / t.float().abs().max().clamp_min(1e-12)).item()
            worst = max(worst, (err, name), key=lambda e: e[0])
            f.write(b"\0" * (-f.tell() % ALIGN))
            raw = q.contiguous().view(torch.int16).numpy().tobytes()          # little-endian host
            manifest[name] = {"offset": f.tell(), "size": len(raw), "shape": list(t.shape), "dtype": fmt}
            f.write(raw)
    with open(bin_path.with_suffix(".json"), "w") as f:
        json.dump(manifest, f)
    n = sum(t.numel() for t in tensors.values())
    print(f"Weights: {len(tensors)} tensors, {n / 1e6:.1f}M values, {bin_path.stat().st_size / 1048576:.1f} MB -> {bin_path}")
    print(f"  worst {fmt} rounding error {worst[0]:.1e} of the tensor's max ({worst[1]})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", type=Path, default=BIN_DIR / "big_driving_supercombo.onnx",
                    help="where the ONNX is, or is downloaded to")
    ap.add_argument("--out", type=Path, default=BIN_DIR / "springbok_weights.bin")
    ap.add_argument("--format", default="fp16", choices=("fp16", "bf16"))
    ap.add_argument("--dw-group", type=int, default=64, help="channels per depthwise matmul")
    args = ap.parse_args()
    download(args.onnx)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_bin(engine_tensors(str(args.onnx), args.dw_group), args.out, args.format)
