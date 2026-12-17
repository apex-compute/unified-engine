#!/usr/bin/env python3
"""Carvana U-Net CI entry point for model_auto_test.py.

Andromeda two-stage port: unet_compile.py downloads the pinned milesial
checkpoint and builds one fixed-resolution single-HALT bin; unet_run_from_bin.py
executes it. This wrapper gives the harness its one-script contract:

  1. recompile the bin (with --download; overwrites it), unless --run-from-bin,
     which reuses the bin on disk and fails if it is missing;
  2. run it on the board with test_samples/vette.jpg and --compare, which adds
     logit_rmse and mask_agreement vs the quantized CPU reference to TEST_RESULT;
  3. re-emit that TEST_RESULT with wrapper timings added.

Hardware needs the CONV2D/MAXPOOL queue-CONFIG image (AXI-256 or AXI-512).

Usage:
  python models/unet/unet_test.py --dev xdma0 [--image test_samples/vette.jpg]
                                  [--resolution 256x256] [--run-from-bin] [--cpu] [--conv-router]
                                  [--engines N|max]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR.parent
COMPILE = SCRIPT_DIR / "unet_compile.py"
RUNNER = SCRIPT_DIR / "unet_run_from_bin.py"
BIN_DIR = SCRIPT_DIR / "unet_bin"
BIN = BIN_DIR / "unet-andromeda.bin"
ROUTER_BIN = BIN_DIR / "unet-andromeda-router.bin"
DEFAULT_IMAGE = MODELS_DIR / "test_samples" / "vette.jpg"


def _stream(cmd: list[str]) -> tuple[int, dict | None]:
    """Run cmd, echo its stdout live, and return (rc, last TEST_RESULT json)."""
    print(f"[unet_test] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        cwd=str(MODELS_DIR.parent), env={**os.environ, "PYTHONUNBUFFERED": "1"})
    result = None
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith("TEST_RESULT:"):
            try:
                result = json.loads(line[len("TEST_RESULT:"):].strip())
            except json.JSONDecodeError:
                pass
            continue
        print(line, end="", flush=True)
    return proc.wait(), result


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discard_corrupt(path: Path, *, zip_archive: bool = False, sha256: str | None = None, tag: str) -> None:
    """Delete a cached artifact that a box reboot mid-write left truncated.

    The compile scripts treat an existing file as authoritative (and refuse to
    overwrite a checkpoint with a bad hash), so a half-written file would be
    reused forever. torch.save bins and .pt/.pth checkpoints are zip archives;
    ONNX / other files are checked by SHA256 when one is pinned.
    """
    if not path.is_file():
        return
    ok = True
    if zip_archive:
        import zipfile
        try:
            ok = zipfile.ZipFile(path).testzip() is None
        except Exception:
            ok = False
    if ok and sha256 is not None:
        ok = _sha256(path) == sha256
    if not ok:
        print(f"[{tag}] cached {path.name} is truncated/corrupt; deleting so it is rebuilt", flush=True)
        path.unlink()


def _resolve_engines(args) -> int:
    """--engines N|max -> int. 'max' reads HW_INFO (a CPU run uses 1)."""
    value = str(args.engines).strip().lower()
    if value != "max":
        engines = int(value)
        if engines < 1:
            raise SystemExit("--engines must be >= 1")
        return engines
    if args.cpu:
        return 1
    for path in (MODELS_DIR / "yolov5s", MODELS_DIR.parent):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from whole_graph_engines import resolve_engines
    return resolve_engines("max", dev=args.dev, device=args.device)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Carvana U-Net on the UnifiedEngine FPGA (CI entry)")
    ap.add_argument("--dev", default="xdma0", help="XDMA device name")
    ap.add_argument("--device", default="rk",
                    help="board profile from the harness; only 'efinix' changes the transport")
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--resolution", default="256x256", metavar="WIDTHxHEIGHT",
                    help="compiled resolution; the bin holds exactly one")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--force", action="store_true",
                    help="rebuild the bin (now the default; kept for compatibility)")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                    help="skip compiling and run the existing bin (error if missing)")
    ap.add_argument("--cpu", action="store_true",
                    help="run the quantized CPU backend instead of the FPGA (host smoke test)")
    ap.add_argument("--conv-router", action="store_true",
                    help="3x3 convs from 128 channels via conv2d_auto(strategy='wino'); separate bin")
    ap.add_argument("--engines", default="1",
                    help="engines to shard the whole graph across (N or 'max' = what the board "
                         "reports; default 1). N>1 builds and runs a separate _e<N> bin")
    args = ap.parse_args(argv)
    engines = _resolve_engines(args)
    bin_path = ROUTER_BIN if args.conv_router else BIN
    if engines > 1:
        bin_path = bin_path.with_name(f"{bin_path.stem}_e{engines}{bin_path.suffix}")
    router = ["--conv-router"] if args.conv_router else []
    engine_args = ["--engines", str(engines)]

    py = sys.executable
    timings = {}
    cfg = json.loads((SCRIPT_DIR / "unet_config.json").read_text())
    _discard_corrupt(bin_path, zip_archive=True, tag="unet_test")
    _discard_corrupt(BIN_DIR / "unet_carvana_scale0.5_epoch2.pth", zip_archive=True,
                     sha256=cfg["source"]["weights_sha256"], tag="unet_test")

    if not args.run_from_bin:
        t0 = time.perf_counter()
        cmd = [py, "-u", str(COMPILE), "--download", "--resolution", args.resolution,
               "--output", str(bin_path)] + router + engine_args
        cmd.append("--force")
        rc, _ = _stream(cmd)
        timings["compile_s"] = round(time.perf_counter() - t0, 3)
        if rc != 0 or not bin_path.is_file():
            print(f"[unet_test] compile failed (rc={rc}); bin missing: {bin_path}")
            return rc or 1
    elif not bin_path.is_file():
        print(f"[unet_test] --run-from-bin: bin missing: {bin_path} "
              f"(run once without --run-from-bin to compile it)")
        return 1
    else:
        print(f"[unet_test] reusing bin {bin_path}")
        timings["compile_s"] = 0.0

    transport = "efinix" if args.device == "efinix" else "rk"
    output = BIN_DIR / f"ci_{args.image.stem}_{args.resolution}{'_router' if args.conv_router else ''}_mask.png"
    cmd = [py, "-u", str(RUNNER), "--bin", str(bin_path),
           "--image", str(args.image.resolve()), "--resolution", args.resolution,
           "--output", str(output), "--timeout", str(args.timeout), "--compare"] + router + engine_args
    if args.cpu:
        cmd += ["--backend", "cpu-quantized"]
    else:
        cmd += ["--backend", "hardware", "--dev", args.dev, "--device", transport]

    t0 = time.perf_counter()
    rc, result = _stream(cmd)
    timings["run_s"] = round(time.perf_counter() - t0, 3)
    if rc != 0:
        print(f"[unet_test] runner failed (rc={rc})")
        return rc
    if result is None:
        print("[unet_test] runner produced no TEST_RESULT line")
        return 1

    result.update(timings)
    result.setdefault("engines", engines)
    result["ci_entry"] = "unet_test.py"
    result["bin"] = str(bin_path)
    print("TEST_RESULT:" + json.dumps(result, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
