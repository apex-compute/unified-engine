#!/usr/bin/env python3
"""Download, compile, and run Ternary Bonsai 1.7B with hardware argmax.

    python bonsai_test.py --prompt "Answer in English: solve x^2 + 1 = 0."
    python bonsai_test.py --recompile
    python bonsai_test.py --compile-only
    python bonsai_test.py --engines max

--engines N|max (default 1) splits every decode projection and the output head
by 128-column blocks over N engines; --engines 1 is the original program.

All generated files stay beside this script: source/, converted/, bundle/,
tokenizer/, and run.json. A compatible compiled bundle is reused automatically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile


MODEL_DIR = Path(__file__).resolve().parent
DRAM_BASE = 0x80000000
DRAM_BYTES = 2 * 1024**3
MODEL_WINDOWS = {'1.7b': (DRAM_BASE, DRAM_BYTES), '8b': (0, 4 * 1024**3)}


class InsufficientDeviceMemory(RuntimeError):
    def __init__(self, device, available_gb, required_gb):
        self.device = device
        self.available_gb = available_gb
        self.required_gb = required_gb
        super().__init__(f'{device} reports {available_gb} GiB; at least {required_gb} GiB '
                         'of FPGA DRAM is required')


def _dependencies():
    import torch

    # Large defaults on many-core hosts make the small compiler tensor
    # operations much slower. Respect a smaller user-configured thread count.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if __package__:
        from . import session, weights
    else:
        import session
        import weights
    return session, weights


def compiler_signature(manifest, axi_width, context_length, *,
                       dram_base=DRAM_BASE, dram_bytes=DRAM_BYTES, output_mode='argmax', engines=1, sram_size_code=0):
    """Invalidate generated instructions on compiler, model, or profile changes.

    Hash source bytes rather than the Git commit so a rebase or squash does not
    trigger an unnecessary recompilation.
    """
    source_dir = Path(__file__).resolve().parent
    driver_dir = source_dir.parents[1]
    sources = [source_dir / name for name in (
        'model.py', 'backend.py', 'bundle.py', 'weights.py',
        'session.py',
    )] + [driver_dir / name for name in (
        'user_dma_core.py', 'engine_config.py', 'andromeda_hw_info.py',
    )]
    digest = hashlib.sha256()
    for path in sources:
        digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    model_bytes = json.dumps(manifest, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()
    return dict(version=1, compiler_sha256=digest.hexdigest(),
                model_manifest_sha256=hashlib.sha256(model_bytes).hexdigest(),
                axi_width=axi_width, context_length=context_length, sram_size_code=sram_size_code,
                dram_base=dram_base, dram_bytes=dram_bytes, vector_size=128, output_mode=output_mode,
                # A bundle is never replayed at another engine count: the
                # primary of an N-engine image waits on N-1 worker programs.
                num_engines=engines,
                engine_layout='single' if engines == 1 else 'decode-columns-128')


def reusable_bundle(directory, signature, load_bundle):
    """Only reuse a complete, hash-verified bundle from the same compiler inputs."""
    try:
        manifest = json.loads((directory / 'bundle.json').read_text())
        engines = signature.get('num_engines', 1)
        if (not isinstance(manifest, dict)
                or manifest.get('compiler_signature') != signature
                or manifest.get('format_version') != (4 if engines == 1 else 5)
                or manifest.get('engines', {}).get('count', 1) != engines
                or manifest.get('output_mode') != signature['output_mode']
                or manifest.get('vector_size') != 128
                or not isinstance(manifest.get('hardware'), dict)
                or not isinstance(manifest.get('memory'), dict)
                or manifest.get('hardware', {}).get('axi_width') != signature['axi_width']
                or manifest['hardware'].get('sram_size_code', 0) != signature['sram_size_code']
                or manifest.get('memory', {}).get('context_length') != signature['context_length']):
            return False
        files = manifest['files']
        if not isinstance(files, dict) or set(files) != {'program.bin', 'params.bin', 'model.json'}:
            return False
        if not all(isinstance(entry, dict) and (directory / name).stat().st_size == entry['bytes']
                   for name, entry in files.items()):
            return False
        load_bundle(directory)
        return True
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def _stamp_bundle(directory, signature):
    path = directory / 'bundle.json'
    manifest = json.loads(path.read_text())
    manifest['compiler_signature'] = signature
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory,
                                         prefix='.compiler-', delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare_bundle(args, session, weights):
    model_dir = Path(getattr(args, 'model_dir', MODEL_DIR))
    model_size = getattr(args, 'model_size', '1.7b')
    dram_base, dram_bytes = MODEL_WINDOWS[model_size]
    pinned = weights.PINNED_8B if model_size == '8b' else weights.PINNED_1_7B
    converted = model_dir / 'converted'
    bundle = model_dir / 'bundle'
    if not all((converted / name).is_file() for name in ('manifest.json', 'params.bin')):
        print('Preparing pinned Bonsai weights in source/ ...', file=sys.stderr, flush=True)
        source = (weights.download_model(model_dir / 'source', model_size=model_size)
                  if model_size != '1.7b' else weights.download_model(model_dir / 'source'))
        print('Converting 128-lane INT2 weights into converted/ ...', file=sys.stderr, flush=True)
        weights.convert_model(source, converted, overwrite=True)
    manifest = weights.load_manifest(converted)
    if manifest.get('source', {}).get('sha256') != pinned['sha256']:
        raise ValueError(f'converted/ does not contain the pinned Ternary Bonsai {model_size.upper()} model')
    engines = getattr(args, 'engines', 1)
    signature = compiler_signature(manifest, args.axi_width, args.context_length,
                                   dram_base=dram_base, dram_bytes=dram_bytes, output_mode=args.output_mode,
                                   engines=engines, sram_size_code=session.core.engine_config.active_sram_size_code())
    label = f'AXI {args.axi_width}, context {args.context_length}, {engines} engine(s)'
    if args.recompile or not reusable_bundle(bundle, signature, session.load_bundle):
        print(f'Compiling bundle/ for {label} ...', file=sys.stderr, flush=True)
        session.compile_bundle(argparse.Namespace(
            model_dir=converted, bundle=bundle, axi_width=args.axi_width,
            context_length=args.context_length, dram_base=dram_base,
            dram_bytes=dram_bytes, output_mode=args.output_mode, recompile=True,
            engines=engines))
        _stamp_bundle(bundle, signature)
    else:
        print(f'Reusing bundle/ ({label}).', file=sys.stderr, flush=True)
    return bundle


def detect_axi_width(core, device, requested=None, *, model_size='1.7b'):
    """Read HW_INFO without constructing an engine or writing device registers."""
    core.set_dma_device(device)
    info = core.read_hardware_info()
    minimum_gb = MODEL_WINDOWS[model_size][1] // 1024**3
    if model_size == '8b' and info.dram_size_gb < minimum_gb:
        raise InsufficientDeviceMemory(device, info.dram_size_gb, minimum_gb)
    if info.vector_size != 128:
        raise RuntimeError(f'Bonsai requires a 128-lane FPGA image; {device} '
                           f'HW_INFO reports {info.vector_size} lanes. '
                           'Load an updated 128-lane INT2 image that sets HW_INFO[20]=1; '
                           'older 128-lane images must also be rebuilt and reprogrammed.')
    if not info.queue_mode or info.dram_size_gb < minimum_gb:
        raise RuntimeError(f'Bonsai {model_size.upper()} requires queue mode and at least '
                           f'{minimum_gb} GiB of FPGA DRAM; {device} reports '
                           f'{info.dram_size_gb} GiB. The model must fit entirely on the FPGA.')
    width = info.axi_data_width_bits
    if requested is not None and requested != width:
        raise ValueError(f'--axi-width {requested} disagrees with {device} (AXI {width})')
    if width not in (256, 512):
        raise ValueError(f'unsupported FPGA AXI width: {width}')
    return width


def resolve_engines(requested, cores=None):
    """--engines N|max -> engine count. Without a device (--compile-only) only
    a number is accepted; with one, N may not exceed the HW_INFO core count."""
    if requested == 'max':
        if cores is None:
            raise ValueError('--engines max reads the FPGA core count; pass a number with --compile-only')
        return cores
    try:
        engines = int(requested)
    except ValueError:
        raise ValueError(f"--engines takes a number or 'max', got {requested!r}") from None
    if engines < 1:
        raise ValueError('--engines must be at least 1')
    if cores is not None and engines > cores:
        raise ValueError(f'--engines {engines}: the FPGA reports {cores} engine(s)')
    return engines


def main(argv=None, *, model_size='1.7b', model_dir=None):
    if model_size not in MODEL_WINDOWS:
        raise ValueError(f'unsupported Bonsai model size: {model_size}')
    model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    description = __doc__
    if model_size == '8b':
        description = description.replace('1.7B', '8B').replace('bonsai_test.py', 'bonsai8b_test.py')
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prompt', default='Answer briefly in English: solve x^2 + 1 = 0.')
    parser.add_argument('--dev', default='xdma0')
    parser.add_argument('--max-new-tokens', type=int,
                        help='Stop after this many output tokens (default: remaining context, or EOS)')
    parser.add_argument('--context-length', type=int, default=4096)
    parser.add_argument('--output-mode', choices=('argmax', 'logits'), default='argmax',
                        help='FPGA argmax ID (default) or BF16 logits for CPU selection')
    parser.add_argument('--timeout', type=float, default=7200)
    parser.add_argument('--recompile', action='store_true', help='Rebuild bundle/ in place')
    parser.add_argument('--compile-only', action='store_true', help='Download and compile without opening the FPGA')
    parser.add_argument('--axi-width', type=int, choices=(256, 512),
                        help='Detected from hardware; offline compilation defaults to 256')
    parser.add_argument('--verify-readback', action='store_true', help='Check every uploaded byte before generation')
    parser.add_argument('--verify', action='store_true', help='Compare tokens on CPU after device timing')
    parser.add_argument('--trials', type=int, default=1, help='Run 1..5 measured sessions')
    parser.add_argument('--expected-version', type=lambda value: int(value, 0),
                        help='Require this FPGA version register value')
    parser.add_argument('--output', type=Path, default=model_dir / 'run.json', help='Timing report (default: model-local run.json)')
    parser.add_argument('--engines', default='1',
                        help="Engines to run on: a number or 'max' (default 1, the single-engine program)")
    args = parser.parse_args(argv)
    args.model_size = model_size
    args.model_dir = model_dir
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    if args.context_length < 1:
        parser.error('--context-length must be positive')
    if not 1 <= args.trials <= 5 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--trials must be 1..5 and --timeout must be finite and positive')
    try:
        session, weights = _dependencies()
        if session.core.UE_VECTOR_SIZE != 128:
            raise RuntimeError('Bonsai requires INT2 with 128 lanes; start a fresh process without a 64-lane override')
        if args.compile_only:
            args.axi_width = args.axi_width or 256
            args.engines = resolve_engines(args.engines)
        else:
            try:
                args.axi_width = detect_axi_width(session.core, args.dev, args.axi_width,
                                                 model_size=model_size)
            except InsufficientDeviceMemory as error:
                message = f'Skipping Bonsai 8B: {error}.'
                print(message, file=sys.stderr, flush=True)
                # Replace any old successful report so automation cannot use
                # stale throughput when this device cannot run the model.
                report = dict(status='skipped', model='Ternary Bonsai 8B',
                              reason=message, throughput_valid=False, trials=[],
                              requested_engines=args.engines,
                              hardware=dict(device=error.device,
                                            dram_size_gb=error.available_gb),
                              required_dram_size_gb=error.required_gb)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + '\n')
                return 0
            args.engines = resolve_engines(args.engines, session.core.read_hardware_info().core_count)
        if args.engines > 1:
            print(f'Engines: {args.engines} (decode projections and output head split by columns).',
                  file=sys.stderr, flush=True)
        bundle = prepare_bundle(args, session, weights)
        if args.compile_only:
            print('Bundle ready in bundle/.', file=sys.stderr)
            return 0
        return session.run_bundle(argparse.Namespace(
            bundle=bundle, dev=args.dev, base_addr=None, expected_version=args.expected_version,
            tokenizer=None, token_ids=None, prompt=args.prompt, raw_prompt=False,
            tokenizer_cache=model_dir / 'tokenizer',
            max_new_tokens=args.max_new_tokens, timeout=args.timeout, trials=args.trials,
            verify_readback=args.verify_readback,
            reference_model=model_dir / 'converted' if args.verify else None,
            output=args.output, quiet=False))
    except (OSError, RuntimeError, ValueError, MemoryError) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
