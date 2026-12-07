"""Compile a fixed-resolution, single-HALT U-Net deployment image."""
import argparse
import json
from pathlib import Path
import os
import urllib.request
import torch
from unet_common import build_layers, sha256
from unet_precompiled import FORMAT, compile_hardware
from whole_graph_engines import engine_suffix, parse_engines, resolve_engines

HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--conv-router', action='store_true',
                        help="run 3x3 convs with >=128 input channels through conv2d_auto(strategy='wino') "
                             '(bf16 weights); default bin unet-andromeda-router.bin')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--resolution', default='256x256')
    parser.add_argument('--engines', type=parse_engines, default=1,
                        help="engines to shard the graph across (N or 'max' = what the board "
                             'reports; reads HW_INFO). Default 1 = the original bin')
    args = parser.parse_args()
    engines = resolve_engines(args.engines)
    args.output = args.output or HERE/(('unet_bin/unet-andromeda-router' if args.conv_router
                                        else 'unet_bin/unet-andromeda') + engine_suffix(engines) + '.bin')
    try:
        width,height = map(int,args.resolution.lower().split('x'))
        if min(width,height) < 16 or width%16 or height%16:
            raise ValueError()
    except ValueError:
        parser.error('resolution must be WIDTHxHEIGHT, both multiples of 16')
    torch.set_num_threads(min(4,torch.get_num_threads()))
    config = json.loads((HERE/'unet_config.json').read_text())
    checkpoint = args.checkpoint or HERE/'unet_bin/unet_carvana_scale0.5_epoch2.pth'
    if args.output.exists() and not args.force:
        parser.error('output exists; pass --force to rebuild')
    if not checkpoint.exists():
        if not args.download:
            parser.error('checkpoint missing; provide --checkpoint or --download')
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temp = checkpoint.with_suffix('.download')
        urllib.request.urlretrieve(config['source']['weights_url'], temp)
        os.replace(temp, checkpoint)
    digest = sha256(checkpoint)
    if args.checkpoint is None and digest != config['source']['weights_sha256']:
        raise ValueError(f'official checkpoint SHA256 mismatch: {digest}')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    layers = build_layers(state)
    hardware = compile_hardware(layers,height,width,router=args.conv_router,engines=engines)
    payload = dict(format=FORMAT, precision='IF8-INT/BF16', checkpoint_sha256=digest,
                   layers=layers, mask_values=state.get('mask_values',[0,1]),
                   hardware=hardware, full_graph=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix('.tmp')
    torch.save(payload, temp)
    os.replace(temp, args.output)
    print(f'Artifact: {args.output}\nCheckpoint SHA256: {digest}')
    print(f'{len(layers)} lowered convolutions; full_graph=true, one HALT; '
          f'image={hardware["model_image"].numel()} bytes, '
          f'program={hardware["program_size"]//32} instructions')
    multi = hardware.get('multi_engine')
    if multi is not None:
        print(f'engines={engines}: {multi["regions"]} sharded rounds, '
              f'{multi["primary_only_ops"]} primary-only ops, worker programs '
              + ', '.join(f'{w["program_size"]}B@0x{w["program_address"]:X}' for w in multi['workers']))

if __name__ == '__main__':
    main()
