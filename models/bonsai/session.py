#!/usr/bin/env python3
"""Compile one resident Bonsai decoder and run CPU-controlled generation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

try:
    from .backend import HardwareEngine, core
    from .bundle import load_bundle
except ImportError:
    from backend import HardwareEngine, core
    from bundle import load_bundle


def tokenizer_for(manifest, local_path=None, *, cache_dir=None):
    from transformers import AutoTokenizer
    if local_path:
        tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True, trust_remote_code=False)
    else:
        source = manifest.get('tokenizer_source')
        if not source:
            raise ValueError("artifact has no pinned tokenizer; pass --tokenizer with its local directory")
        options = dict(revision=source['revision'], trust_remote_code=False,
                       cache_dir=Path(cache_dir) if cache_dir is not None else
                       Path(__file__).resolve().parent / 'tokenizer')
        try:
            tokenizer = AutoTokenizer.from_pretrained(source['repo'], local_files_only=True, **options)
        except OSError:
            # Not cached: fetch it, retrying transient Hugging Face errors (a gateway
            # timeout or a dropped connection surfaces here as OSError).
            from weights import retry_download
            tokenizer = retry_download(lambda: AutoTokenizer.from_pretrained(source['repo'], **options),
                                       f"tokenizer {source['repo']}",
                                       transient=lambda error: isinstance(error, OSError))
    metadata = manifest.get('tokenizer', {})
    tokens = metadata.get('tokenizer.ggml.tokens')
    if tokens is None or len(tokens) != manifest['config']['vocab_size']:
        raise ValueError('artifact lacks the tokenizer vocabulary needed to validate token IDs')
    if tokenizer.convert_ids_to_tokens(list(range(len(tokens)))) != tokens:
        raise ValueError('tokenizer token-to-ID mapping differs from the converted model')
    eos = metadata.get('tokenizer.ggml.eos_token_id')
    if eos is not None and tokenizer.eos_token_id != eos:
        raise ValueError('tokenizer EOS differs from the converted model')
    return tokenizer


def compile_bundle(args):
    # Compiler and tensor-building code are imported only by the offline command.
    try:
        from .model import BonsaiModel
        from .backend import CaptureEngine
        from .bundle import write_bundle
        from .weights import verify_parameters
    except ImportError:
        from model import BonsaiModel
        from backend import CaptureEngine
        from bundle import write_bundle
        from weights import verify_parameters
    started = time.perf_counter()
    verify_parameters(args.model_dir)
    engines = getattr(args, 'engines', 1)
    if type(engines) is not int or engines < 1:
        raise ValueError(f'engines must be a positive integer, got {engines!r}')
    print('Compiling resident decoder program' + (f' for {engines} engines' if engines > 1 else '')
          + '...', file=sys.stderr, flush=True)
    dram_bytes = getattr(args, 'dram_bytes', 2 * 1024**3)
    engine = CaptureEngine(axi_width=args.axi_width, dram_base=args.dram_base,
                           dram_bytes=dram_bytes)
    # --engines N > 1: offline capture engines for workers 1..N-1. Nothing here
    # opens a device; their programs become bundle setup segments.
    workers = [CaptureEngine(axi_width=args.axi_width, dram_base=args.dram_base, dram_bytes=dram_bytes)
               for _ in range(engines - 1)]
    model = BonsaiModel(args.model_dir, engine, context_length=args.context_length, workers=workers)
    try:
        model.load()
        compiled = model.compile_decoder(output_mode=getattr(args, 'output_mode', 'argmax'))
        setup_writes = engine.setup_writes
        if workers:
            setup_writes = dict(setup_writes)
            for worker in workers:
                if set(worker.setup_writes) & set(setup_writes):
                    raise ValueError('worker program overlaps another setup write')
                setup_writes.update(worker.setup_writes)
        print('Writing and validating bundle...', file=sys.stderr, flush=True)
        manifest = write_bundle(args.bundle, setup_writes=setup_writes,
                                model_dir=args.model_dir,
                                overwrite=getattr(args, 'recompile', False), **compiled)
    finally:
        model.close()
    print(json.dumps(dict(bundle=str(args.bundle.resolve()), engines=engines,
                          offline_seconds=time.perf_counter()-started,
                          program_bytes=manifest['files']['program.bin']['bytes'],
                          memory_reserved_bytes=manifest['memory']['reserved_bytes']), indent=2))
    return manifest


def run_session(bundle, engine, ids, count, eos, tokenizer, timeout, stream):
    # N engines: one ARGMAX1 register per engine plus one 64-byte candidate
    # logit window each; a single engine reads only its register.
    """CPU prompt traversal, EOS and feedback; token selection follows the bundle."""
    ids, count = bundle.validate_request(ids, count, eos)
    started = time.perf_counter()
    records, printed = [], ''
    first_received = None
    bundle.reset(engine)

    def evaluate(token, include_logits=True):
        remaining = timeout - (time.perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError('generation exceeded the session timeout')
        return bundle.step(engine, token, include_logits=include_logits, timeout=remaining)

    for index, token in enumerate(ids):
        output = evaluate(token, include_logits=index == len(ids)-1)
    while len(records) < count:
        # Hardware excludes padding before reduction. Logits-mode callers get
        # the unpadded BF16 vector and may use a different CPU sampling policy.
        token = output if bundle.output_mode == 'argmax' else int(output.argmax())
        received = time.perf_counter()
        if first_received is None:
            first_received = received
        records.append(dict(index=len(records), token_id=token,
                            received_seconds_from_submit=received-started))
        if stream and token != eos:
            text = (tokenizer.decode([r['token_id'] for r in records], skip_special_tokens=True)
                    if tokenizer else ' '.join(str(r['token_id']) for r in records))
            if text.startswith(printed) and not text.endswith('\ufffd'):
                print(text[len(printed):], end='', flush=True)
                printed = text
        if token == eos or len(records) == count:
            break
        output = evaluate(token)
    tokens = [r['token_id'] for r in records]
    if stream:
        final_text = (tokenizer.decode(tokens, skip_special_tokens=True) if tokenizer else
                      ' '.join(str(token) for token in tokens if token != eos))
        if final_text.startswith(printed):
            print(final_text[len(printed):], end='', flush=True)
        print()
    finished = time.perf_counter()
    decode_seconds = finished-first_received
    evaluations = len(tokens)-1
    non_eos_decode = sum(token != eos for token in tokens[1:])
    vocabulary = bundle.model_manifest['config']['vocab_size']
    engines = bundle.num_engines
    return dict(token_records=records, generated_token_ids=tokens, engines=engines,
                output_text=tokenizer.decode(tokens, skip_special_tokens=True) if tokenizer else None,
                session_seconds=finished-started,
                time_to_first_token_seconds=first_received-started,
                accelerator_time_to_first_token_seconds=None,
                prompt_evaluations=len(ids), decode_evaluations=evaluations,
                non_eos_decode_tokens=non_eos_decode, first_observation_batch_size=1,
                host_timed_evaluations=evaluations,
                host_timed_non_eos_decode_tokens=non_eos_decode,
                decode_seconds=decode_seconds, accelerator_decode_seconds=None,
                raw_host_tokens_per_second=(non_eos_decode/decode_seconds
                                            if decode_seconds > 0 and evaluations > 0 else None),
                raw_accelerator_tokens_per_second=None,
                request_header_bytes_per_launch=128,
                output_mode=bundle.output_mode,
                argmax_register_bytes=len(tokens)*4*engines if bundle.output_mode == 'argmax' else 0,
                logits_readback_bytes=((0 if engines == 1 else len(tokens) * 64 * engines)
                                       if bundle.output_mode == 'argmax' else
                                       len(tokens) * ((vocabulary + 127)//128) * 256),
                launches=len(ids)+evaluations,
                stop_reason='eos' if tokens[-1] == eos else 'token_limit')


def print_timing(report):
    """Report measured decode rates even when optional CPU checking is disabled."""
    first = report['trials'][0]
    print(f"First token: {first['time_to_first_token_seconds']:.3f}s from submit; "
          f"{report['time_to_first_token_including_setup_seconds']:.3f}s including setup. "
          f"{first['launches']} decoder launches; "
          f"{'FPGA argmax' if first.get('output_mode') == 'argmax' else 'CPU token selection'}, CPU prints tokens.", file=sys.stderr)
    rates = []
    for key, label in (('raw_host_tokens_per_second', 'host observed'),
                       ('raw_accelerator_tokens_per_second', 'device')):
        values = [trial[key] for trial in report['trials'] if trial[key] is not None]
        if values:
            rates.append(f'{statistics.mean(values):.3f} tokens/s ({label})')
    if rates:
        print('Decode: ' + '; '.join(rates) + '.', file=sys.stderr)
    else:
        print('Decode: not enough tokens to measure tokens/s.', file=sys.stderr)
    if report['correctness']['status'] == 'pass':
        print('CPU token comparison: passed.', file=sys.stderr)


def run_bundle(args):
    started = time.perf_counter()
    report = dict(status='running', backend='hardware', mode='host',
                  utc_started=datetime.now(timezone.utc).isoformat(), trials=[], phase_seconds={},
                  correctness={'status': 'not_requested'}, throughput_valid=False,
                  timing_notes={'offline_compile': 'One decoder is compiled offline and remains resident; only its 128-byte header changes per token.',
                                'first_token': 'Session start through the first token received and selected; includes cache reset when needed and all prompt evaluations.',
                                'decode': 'First generated token through final output printing; excludes the first token from the numerator and includes header DMA, launches, output readback, token selection, and printing. Argmax bundles read FPGA-selected token IDs; logits bundles read BF16 logits for CPU selection.',
                                'accelerator': 'No device-only throughput is reported; measurements use host monotonic time.',
                                'correctness': 'Optional full CPU transformer reference runs after FPGA trials, outside timing.'})
    engine = tokenizer = None
    workers = []
    error = None
    try:
        phase = time.perf_counter()
        print('Validating bundle...', file=sys.stderr, flush=True)
        bundle = load_bundle(args.bundle)
        report['phase_seconds']['bundle_validation'] = time.perf_counter()-phase
        report.update(model_source=bundle.model_manifest.get('source'),
                      bundle_files=bundle.manifest['files'],
                      memory_reserved_bytes=bundle.memory['reserved_bytes'],
                      program_bytes=len(bundle.program), context_length=bundle.memory['context_length'],
                      engines=bundle.num_engines)
        # The driver directory is inside Git in both this checkout and the
        # synced unified-engine layout, where models/ sits at the repo root.
        repo = Path(__file__).resolve().parents[2]
        report['git_sha'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
        report['tracked_changes'] = bool(subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=repo, text=True).strip())
        phase = time.perf_counter()
        print('Preparing tokenizer and prompt...', file=sys.stderr, flush=True)
        if args.token_ids is not None:
            ids = [int(item) for item in args.token_ids.split(',') if item.strip()]
        else:
            tokenizer = tokenizer_for(bundle.model_manifest, args.tokenizer,
                                      cache_dir=getattr(args, 'tokenizer_cache', None))
            ids = (tokenizer.encode(args.prompt, add_special_tokens=False) if args.raw_prompt else
                   tokenizer.apply_chat_template([{'role': 'user', 'content': args.prompt}], tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False, return_dict=False))
        report['phase_seconds']['tokenization'] = time.perf_counter()-phase
        eos = bundle.model_manifest.get('tokenizer', {}).get('tokenizer.ggml.eos_token_id')
        if tokenizer is not None:
            eos = tokenizer.eos_token_id
        max_new_tokens = bundle.generation_limit(len(ids), args.max_new_tokens)
        bundle.validate_request(ids, max_new_tokens, eos)  # Validate before device access.
        report.update(prompt_token_ids=ids, eos_token_id=eos, prompt_tokens=len(ids),
                      max_new_tokens=max_new_tokens)
        phase = time.perf_counter()
        core.set_dma_device(args.dev, base_addr=args.base_addr)
        core.configure_clock_from_hardware()
        engine = HardwareEngine(dram_base=bundle.memory['dram_base'],
                                  dram_bytes=bundle.memory['dram_bytes'])
        info = bundle.check_hardware(engine)
        if bundle.num_engines > 1:
            # Built after check_hardware confirmed the core count. Construction
            # performs no DRAM self-test, so it cannot disturb loaded memory.
            stride = bundle.manifest['engines']['register_stride']
            for index in range(1, bundle.num_engines):
                workers.append(HardwareEngine(dram_base=bundle.memory['dram_base'],
                                              dram_bytes=bundle.memory['dram_bytes'],
                                              BASE_ADDR=core.UE_0_BASE_ADDR + index * stride))
        version = engine.read_reg32(core.UE_FPGA_VERSION_ADDR)
        if args.expected_version is not None and version != args.expected_version:
            raise RuntimeError(f'FPGA version mismatch: expected {args.expected_version:#x}, got {version:#x}')
        report['hardware'] = dict(asdict(info), fpga_version=hex(version), device=args.dev)
        print('Loading bundle onto FPGA' + (' and verifying upload...' if args.verify_readback else '...'),
              file=sys.stderr, flush=True)
        bundle.load(engine, verify_readback=args.verify_readback, workers=workers)
        report['phase_seconds']['device_load'] = time.perf_counter()-phase
        report['all_uploaded_bytes_read_back'] = args.verify_readback
        setup_done = time.perf_counter()
        report['setup_seconds'] = setup_done-started
        for index in range(args.trials):
            print(f'Generating (trial {index+1}/{args.trials})...', file=sys.stderr, flush=True)
            trial = run_session(bundle, engine, ids, max_new_tokens, eos, tokenizer,
                                args.timeout, not args.quiet)
            if args.max_new_tokens is None and trial['stop_reason'] == 'token_limit':
                trial['stop_reason'] = 'context_limit'
            trial['trial'] = index+1
            report['trials'].append(trial)
            if index == 0:
                report['time_to_first_token_including_setup_seconds'] = report['setup_seconds']+trial['time_to_first_token_seconds']
        report['hardware_trials_wall_seconds'] = time.perf_counter()-setup_done
        if args.reference_model:
            import torch
            try:
                from .reference import CPUReference
            except ImportError:
                from reference import CPUReference
            phase = time.perf_counter()
            print('FPGA generation complete. Checking tokens on CPU (outside measured time)...',
                  file=sys.stderr, flush=True)
            report['correctness'] = {'status': 'running', 'policy': 'All returned token IDs must match independent CPU greedy generation.'}
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(min(previous_threads, 4))
            try:
                with CPUReference(args.reference_model, context_length=bundle.memory['context_length']) as reference:
                    token = int(reference.forward(ids, use_cache=True)[-1].argmax())
                    expected = [token]
                    while token != eos and len(expected) < max_new_tokens:
                        token = int(reference.step(token).argmax())
                        expected.append(token)
                        if len(expected) % 16 == 0:
                            print(f'CPU comparison: {len(expected)}/{max_new_tokens} tokens...',
                                  file=sys.stderr, flush=True)
            finally:
                torch.set_num_threads(previous_threads)
            report['correctness']['expected_token_ids'] = expected
            if any(trial['generated_token_ids'] != expected for trial in report['trials']):
                report['correctness']['status'] = 'fail'
                raise RuntimeError('FPGA decoder token sequence differs from CPU reference')
            report['correctness']['status'] = 'pass'
            report['phase_seconds']['correctness'] = time.perf_counter()-phase
        report['throughput_valid'] = all(t['non_eos_decode_tokens'] > 0
                                         and t['raw_host_tokens_per_second'] is not None
                                         for t in report['trials'])
        if report['throughput_valid']:
            for trial in report['trials']:
                trial['tokens_per_second'] = trial['raw_host_tokens_per_second']
                trial['accelerator_tokens_per_second'] = trial['raw_accelerator_tokens_per_second']
            report['mean_tokens_per_second'] = statistics.mean(t['tokens_per_second'] for t in report['trials'])
        report['status'] = 'complete'
    except Exception as exc:
        error = exc
        report.update(status='error', error=f'{type(exc).__name__}: {exc}')
    finally:
        for worker in workers:
            worker.close()
        if engine is not None:
            engine.close()
        report['wall_seconds'] = time.perf_counter()-started
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        if error:
            print(report['error'], file=sys.stderr)
        elif report['trials']:
            print_timing(report)
    return 1 if error else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    compile_parser = commands.add_parser('compile', help='Build once offline; never opens the FPGA')
    compile_parser.add_argument('--model-dir', required=True, type=Path)
    compile_parser.add_argument('--bundle', required=True, type=Path)
    compile_parser.add_argument('--context-length', type=int, default=4096)
    compile_parser.add_argument('--output-mode', choices=('argmax', 'logits'), default='argmax')
    compile_parser.add_argument('--axi-width', type=int, choices=(256, 512), default=256)
    compile_parser.add_argument('--dram-base', type=lambda x: int(x, 0), default=0x80000000)
    compile_parser.add_argument('--dram-bytes', type=lambda x: int(x, 0), default=2 * 1024**3)
    compile_parser.add_argument('--engines', type=int, default=1,
                                help='Engines the decoder is compiled for (default 1)')
    compile_parser.add_argument('--recompile', action='store_true', help='Replace the existing bundle after validation')
    run = commands.add_parser('run', help='Upload once; run the resident decoder with CPU EOS and feedback')
    run.add_argument('--bundle', required=True, type=Path)
    run.add_argument('--dev', default='xdma0')
    run.add_argument('--base-addr', type=lambda x: int(x, 0))
    run.add_argument('--expected-version', type=lambda x: int(x, 0))
    run.add_argument('--tokenizer', type=Path)
    run.add_argument('--token-ids')
    run.add_argument('--prompt', default='List the numbers from 1 to 20, separated by spaces. Do not add any other text.')
    run.add_argument('--raw-prompt', action='store_true')
    run.add_argument('--max-new-tokens', type=int,
                     help='Output limit (default: remaining compiled context, or EOS)')
    run.add_argument('--timeout', type=float, default=7200)
    run.add_argument('--trials', type=int, default=1)
    run.add_argument('--verify-readback', action='store_true', help='Compare every uploaded byte before generation')
    run.add_argument('--reference-model', type=Path, help='Compare all tokens on CPU after device measurements')
    run.add_argument('--output', type=Path, help='Write timings and validation as JSON')
    run.add_argument('--quiet', action='store_true', help='Suppress token printing')
    args = parser.parse_args(argv)
    if args.command == 'compile':
        compile_bundle(args)
        return 0
    if not 1 <= args.trials <= 5 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('trials must be 1..5 and timeout must be finite and positive')
    return run_bundle(args)


if __name__ == '__main__':
    raise SystemExit(main())
