#!/usr/bin/env python3
"""Compile a YOLOv5 variant into one-kick whole-graph artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for path in (SCRIPT_DIR, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from yolov5_artifact import artifact_engine_count, compile_single_bin, load_single_bin
from whole_graph_engines import engine_suffix, parse_engines, resolve_engines
from yolov5_common import (
    ensure_checkpoint,
    get_yolov5_variant,
    load_yolov5_config,
    load_official_yolov5,
    sha256_file,
)


def build_artifact(*, variant: str = "s", checkpoint: Path | None = None,
                   config_path: Path | None = None, output: Path | None = None,
                   force: bool = False, winograd: bool = True,
                   engines: int = 1) -> Path:
    profile, config, resource_dir = load_yolov5_config(variant, config_path)
    if output is None:
        native = resource_dir / config["paths"]["artifact"]
        output = native.with_name(
            native.stem + ("_winograd" if winograd else "")
            + engine_suffix(engines) + native.suffix)
    output = output.resolve()
    if output.is_file() and not force:
        payload = load_single_bin(output)
        if ("winograd_layers" in payload["hardware"]) != winograd:
            raise RuntimeError("existing artifact uses a different convolution strategy; pass --force")
        if artifact_engine_count(payload) != engines:
            raise RuntimeError(
                f"existing artifact was built for {artifact_engine_count(payload)} "
                f"engine(s), not {engines}; pass --force")
        expected = config["source"]["weights_sha256"]
        if payload.get("checkpoint_sha256") != expected:
            raise RuntimeError(
                f"existing artifact was built from {payload.get('checkpoint_sha256')}, "
                f"expected {expected}; pass --force to rebuild")
        print(f"Single bin already valid: {output}")
        print(f"  size={output.stat().st_size / 2**20:.2f} MiB "
              f"sha256={sha256_file(output)}")
        return output

    checkpoint = (checkpoint or resource_dir / config["paths"]["weights"]).resolve()
    checkpoint = ensure_checkpoint(
        checkpoint,
        url=config["source"]["weights_url"],
        sha256=config["source"]["weights_sha256"])
    model = load_official_yolov5(checkpoint, variant=profile.key)
    report = compile_single_bin(
        model, output,
        image_size=int(config["model"]["input_size"]),
        input_resolutions=tuple(config["model"]["input_resolutions"]),
        checkpoint_sha256=config["source"]["weights_sha256"],
        variant=profile.key, winograd=winograd, engines=engines)
    print(f"Single bin written: {report['path']} (engines={report['engines']})")
    print(f"  size={report['size'] / 2**20:.2f} MiB sha256={report['sha256']}")
    print(f"  operations={report['operations']} convs={report['convolutions']}")
    print(f"  default_model_image={report['model_bytes'] / 2**20:.2f} MiB "
          f"whole_graph_program={report['program_bytes']} bytes")
    print("  profiles=" + ", ".join(
        f"{key}:{size}B" for key, size in
        report["profile_program_bytes"].items()))
    return output


def main(argv=None, *, pinned_variant: str = "s",
         config_path: Path | None = None) -> None:
    model_name = get_yolov5_variant(pinned_variant).model_name
    parser = argparse.ArgumentParser(
        description=f"Compile {model_name} into one Andromeda bin")
    parser.set_defaults(variant=pinned_variant)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--winograd", "--optimize", dest="winograd", action="store_true",
                          default=True, help="Use BF16 Winograd for eligible 3x3 layers (default)")
    strategy.add_argument("--native", dest="winograd", action="store_false",
                          help="Compile the native convolution baseline instead")
    parser.add_argument("--engines", type=parse_engines, default=1,
                        help="engines to shard the graph across (N or 'max' = what the "
                             "board reports; reads HW_INFO). Default 1 = the original bin")
    args = parser.parse_args(argv)
    build_artifact(
        variant=args.variant, config_path=config_path, checkpoint=args.checkpoint,
        output=args.output, force=args.force, winograd=args.winograd,
        engines=resolve_engines(args.engines))


if __name__ == "__main__":
    main()
