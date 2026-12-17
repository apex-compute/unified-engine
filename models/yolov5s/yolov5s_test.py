#!/usr/bin/env python3
"""YOLOv5s CI entry point for model_auto_test.py.

The Andromeda port ships as two stages: yolov5s_compile.py builds the single
fixed-address bin from the pinned v7.0 checkpoint, and yolov5s_run_from_bin.py
executes that bin on the FPGA. The harness runs ONE script per model and expects
a TEST_RESULT: JSON line, so this wrapper:

  1. recompiles the bin (overwriting it) via the compile script, unless
     --run-from-bin, which reuses the bin on disk and fails if it is missing;
  2. runs the bin on the board with a fixed test_samples/ image;
  3. re-emits the runner's TEST_RESULT with wrapper timings added.

Pass 1 of the nightly compiles + runs; pass 2 (shuffled, --run-from-bin) reuses
the bin on disk and only runs. Hardware needs the CONV2D/MAXPOOL queue-CONFIG image.

Usage:
  python models/yolov5s/yolov5s_test.py --dev xdma0 [--image test_samples/vette.jpg]
                                        [--resolution 640x480] [--run-from-bin] [--cpu]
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
COMPILE = SCRIPT_DIR / "yolov5s_compile.py"
RUNNER = SCRIPT_DIR / "yolov5s_run_from_bin.py"
CONFIG = SCRIPT_DIR / "yolov5s_config.json"
DEFAULT_IMAGE = MODELS_DIR / "test_samples" / "vette.jpg"


def _config() -> dict:
    with CONFIG.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _bin_path() -> Path:
    return (SCRIPT_DIR / _config()["paths"]["artifact"]).resolve()


def _stream(cmd: list[str]) -> tuple[int, dict | None]:
    """Run cmd, echo its stdout live, and return (rc, last TEST_RESULT json)."""
    print(f"[yolov5s_test] $ {' '.join(cmd)}", flush=True)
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
            continue  # re-emitted (merged) by the wrapper below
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
    for path in (SCRIPT_DIR, MODELS_DIR.parent):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from whole_graph_engines import resolve_engines
    return resolve_engines("max", dev=args.dev, device=args.device)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="YOLOv5s on the UnifiedEngine FPGA (CI entry)")
    ap.add_argument("--dev", default="xdma0", help="XDMA device name")
    ap.add_argument("--device", default="rk",
                    help="board profile from the harness; only 'efinix' changes the transport")
    ap.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    ap.add_argument("--resolution", default="640x480", metavar="WIDTHxHEIGHT")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--force", action="store_true",
                    help="rebuild the bin (now the default; kept for compatibility)")
    ap.add_argument("--run-from-bin", dest="run_from_bin", action="store_true",
                    help="skip compiling and run the existing bin (error if missing)")
    strategy = ap.add_mutually_exclusive_group()
    strategy.add_argument("--winograd", "--optimize", dest="winograd", action="store_true",
                          default=True, help="Use the optimized artifact (default)")
    strategy.add_argument("--native", dest="winograd", action="store_false",
                          help="Use the native convolution baseline")
    ap.add_argument("--cpu", action="store_true",
                    help="run the quantized CPU backend instead of the FPGA (host smoke test)")
    ap.add_argument("--engines", default="1",
                    help="engines to shard the graph across: N or 'max' (what the board "
                         "reports). The bin is per engine count (<name>_e<N>.bin)")
    args = ap.parse_args(argv)
    engines = _resolve_engines(args)

    py = sys.executable
    bin_path = _bin_path()
    if args.winograd:
        bin_path = bin_path.with_name(bin_path.stem + '_winograd.bin')
    if engines > 1:
        bin_path = bin_path.with_name(f"{bin_path.stem}_e{engines}{bin_path.suffix}")
    timings = {}
    cfg = _config()
    _discard_corrupt(bin_path, zip_archive=True, tag="yolov5s_test")
    _discard_corrupt((SCRIPT_DIR / cfg["paths"]["weights"]).resolve(), zip_archive=True,
                     sha256=cfg["source"]["weights_sha256"], tag="yolov5s_test")

    if not args.run_from_bin:
        t0 = time.perf_counter()
        rc, _ = _stream([py, "-u", str(COMPILE), "--force", "--engines", str(engines)]
                        + (["--winograd"] if args.winograd else ["--native"]))
        timings["compile_s"] = round(time.perf_counter() - t0, 3)
        if rc != 0 or not bin_path.is_file():
            print(f"[yolov5s_test] compile failed (rc={rc}); bin missing: {bin_path}")
            return rc or 1
    elif not bin_path.is_file():
        print(f"[yolov5s_test] --run-from-bin: bin missing: {bin_path} "
              f"(run once without --run-from-bin to compile it)")
        return 1
    else:
        print(f"[yolov5s_test] reusing bin {bin_path}")
        timings["compile_s"] = 0.0

    transport = "efinix" if args.device == "efinix" else "rk"
    out_dir = bin_path.parent
    output = out_dir / f"ci_{args.image.stem}_{args.resolution}.jpg"
    cmd = [py, "-u", str(RUNNER), "--bin", str(bin_path),
           "--image", str(args.image.resolve()), "--resolution", args.resolution,
           "--output", str(output), "--timeout", str(args.timeout),
           "--engines", str(engines)]
    if args.cpu:
        cmd += ["--cpu"]
    else:
        cmd += ["--dev", args.dev, "--device", transport]

    t0 = time.perf_counter()
    rc, result = _stream(cmd)
    timings["run_s"] = round(time.perf_counter() - t0, 3)
    if rc != 0:
        print(f"[yolov5s_test] runner failed (rc={rc})")
        return rc
    if result is None:
        print("[yolov5s_test] runner produced no TEST_RESULT line")
        return 1

    result.update(timings)
    result.setdefault("engines", engines)
    result["ci_entry"] = "yolov5s_test.py"
    result["bin"] = str(bin_path)
    print("TEST_RESULT:" + json.dumps(result, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
