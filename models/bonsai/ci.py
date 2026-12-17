#!/usr/bin/env python3
"""Run and verify Bonsai CI benchmarks for the selected 128-lane device.

Run: python models/bonsai/ci.py run --dev xdma0 [--engines N|max]
Report: python models/bonsai/ci.py report --results bonsai_results --expected-sha SHA

Model weights, converted files and bundles stay in their model directories.
The report command uses only the Python standard library.
"""
import argparse
import json
import math
import os
import hashlib
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import re
import statistics
import sys

PCIE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PCIE))
from andromeda_hw_info import decode_hardware_info


MODELS = (('bonsai', '1.7B'), ('bonsai8b', '8B'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            'invalid timing value')
    return value


def same_time(reported, measured):
    require(math.isclose(positive(reported), positive(measured), rel_tol=1e-9),
            'reported timing disagrees with raw host timestamps')


def read_json(directory, name):
    return json.loads((directory / name).read_text())


def validate_model(directory, model, label, identity):
    report = read_json(directory, f'{model}_benchmark.json')
    bundle = read_json(directory, f'{model}_bundle.json')
    require(report['status'] == 'complete' and report['throughput_valid'] is True,
            'model did not complete with verified throughput')
    require(report['mode'] == 'host' and report['backend'] == 'hardware', 'unexpected execution mode')
    require(report['git_sha'] == identity['host_sha'], 'model source mismatch')
    require(report['tracked_changes'] == bool(identity['allowed_tracked_changes']), 'source changes mismatch')
    require(report['correctness']['status'] == 'pass' and report['all_uploaded_bytes_read_back'] is True,
            'CPU comparison or upload verification did not pass')
    require(report['context_length'] == 4096 and report['max_new_tokens'] == 65,
            'unexpected benchmark context or generation budget')
    version = bundle['format_version']
    require(bundle['format'] == 'andromeda-bonsai-host-decoder'
            and type(version) is int and version in (3, 4, 5),
            'obsolete decoder bundle')
    # Version 5 is the --engines N > 1 image; it must say how many engines ran.
    engines = bundle['engines']['count'] if version == 5 else 1
    require(type(engines) is int and engines >= (2 if version == 5 else 1)
            and report.get('engines', 1) == engines
            and engines <= identity['hardware']['core_count'], 'engine count mismatch')
    output_mode = bundle.get('output_mode', 'logits' if version == 3 else None)
    require(output_mode in ('argmax', 'logits') and (version != 3 or output_mode == 'logits'),
            'unsupported decoder output mode')
    require(report.get('output_mode', output_mode) == output_mode, 'report output mode mismatch')
    expected = {'axi_width': identity['hardware']['axi_data_width_bits'], 'vector_size': 128}
    if identity['hardware'].get('sram_size_code', 0):
        expected['sram_size_code'] = identity['hardware']['sram_size_code']
    require(bundle['hardware'] == expected, 'unexpected bundle geometry')
    memory = bundle['memory']
    expected_window = (0, 4 * 1024**3) if model == 'bonsai8b' else (0x80000000, 2 * 1024**3)
    require(memory['context_length'] == 4096 and (memory['dram_base'], memory['dram_bytes']) == expected_window,
            'unexpected model memory window')
    require(0 < report['memory_reserved_bytes'] == memory['reserved_bytes'] <= expected_window[1],
            'model allocation exceeds its memory window')
    require(report['program_bytes'] == bundle['files']['program.bin']['bytes'] > 0,
            'decoder size mismatch')
    for key in ('raw', 'device', 'fpga_version', 'queue_mode', 'core_count', 'dram_size_gb',
                'axi_data_width_bits', 'frequency_hz', 'vector_size'):
        require(report['hardware'][key] == identity['hardware'][key], 'hardware identity mismatch')
    expected = report['correctness']['expected_token_ids']
    require(len(expected) == 65 and len(report['trials']) == 3, 'incomplete trials')
    require(all(type(token) is int and token >= 0 for token in expected), 'invalid reference tokens')
    prompt = report['prompt_token_ids']
    require(prompt and report['prompt_tokens'] == len(prompt)
            and all(type(token) is int and token >= 0 for token in prompt), 'invalid prompt tokens')
    eos = report['eos_token_id']
    require(eos not in expected[:-1], 'tokens generated after EOS')
    decode_tokens = sum(token != eos for token in expected[1:])
    require(decode_tokens > 0, 'no timed decode tokens')
    trials = []
    for index, trial in enumerate(report['trials'], 1):
        require(trial['trial'] == index and trial['generated_token_ids'] == expected, 'CPU token mismatch')
        # Older logits-only reports did not declare a mode or register-read
        # count. Version 4 reports must identify their selected output path.
        require(trial.get('output_mode', 'logits' if version == 3 else None) == output_mode,
                'trial output mode mismatch')
        if version >= 4 or 'argmax_register_bytes' in trial:
            count = trial.get('argmax_register_bytes')
            require(type(count) is int and count == (len(expected) * 4 * engines
                                                     if output_mode == 'argmax' else 0),
                    'invalid argmax readback byte count')
        if version >= 4 or 'logits_readback_bytes' in trial:
            # N engines compare one 64-byte candidate logit window per engine.
            count = trial.get('logits_readback_bytes')
            require(type(count) is int and (count == (0 if engines == 1 else len(expected) * 64 * engines)
                                            if output_mode == 'argmax'
                    else count > 0 and count % (len(expected) * 256) == 0),
                    'invalid logits readback byte count')
        require(trial['prompt_evaluations'] == len(prompt) and trial['decode_evaluations'] == 64
                and trial['host_timed_evaluations'] == 64
                and trial['launches'] == len(prompt) + 64, 'invalid decoder launch counts')
        require(trial['non_eos_decode_tokens'] == trial['host_timed_non_eos_decode_tokens'] == decode_tokens,
                'invalid non-EOS decode count')
        require(trial['request_header_bytes_per_launch'] == 128
                and trial['first_observation_batch_size'] == 1, 'unexpected host decoder protocol')
        require(all(trial[key] is None for key in ('raw_accelerator_tokens_per_second',
                    'accelerator_tokens_per_second', 'accelerator_time_to_first_token_seconds',
                    'accelerator_decode_seconds')), 'device-only timings are not measured')
        records = trial['token_records']
        require([record['token_id'] for record in records] == expected
                and [record['index'] for record in records] == list(range(65)), 'invalid token records')
        received = [positive(record['received_seconds_from_submit']) for record in records]
        require(all(b > a for a, b in zip(received, received[1:])), 'invalid host timestamps')
        require(trial['session_seconds'] >= received[-1], 'session ended before receiving its output')
        decode_seconds = positive(trial['session_seconds'] - received[0])
        host_rate = decode_tokens / decode_seconds
        same_time(trial['decode_seconds'], decode_seconds)
        same_time(trial['raw_host_tokens_per_second'], host_rate)
        same_time(trial['tokens_per_second'], host_rate)
        same_time(trial['time_to_first_token_seconds'], received[0])
        trials.append(dict(trial=index, generated_tokens=len(expected), decode_tokens=decode_tokens,
                           launches=trial['launches'], tokens_per_second=host_rate,
                           time_to_first_token_seconds=received[0]))
    rates = [trial['tokens_per_second'] for trial in trials]
    same_time(report['mean_tokens_per_second'], statistics.mean(rates))
    setup = report['setup_seconds']
    require(type(setup) in (int, float) and math.isfinite(setup) and setup >= 0, 'invalid setup time')
    same_time(report['time_to_first_token_including_setup_seconds'],
              setup + trials[0]['time_to_first_token_seconds'])
    result = dict(model=label, trials=trials, mean_tokens_per_second=statistics.mean(rates),
                min_tokens_per_second=min(rates), max_tokens_per_second=max(rates),
                correctness='pass', all_uploaded_bytes_read_back=True,
                context_length=4096, memory_reserved_bytes=report['memory_reserved_bytes'],
                program_bytes=report['program_bytes'],
                time_to_first_token_including_setup_seconds=report['time_to_first_token_including_setup_seconds'])
    # Preserve the saved-summary shape of historical version-3 evidence.
    if version >= 4:
        result['output_mode'] = output_mode
    if version == 5:
        result['engines'] = engines
    return result


def validate_identity(identity, expected_sha):
    require(re.fullmatch(r'[0-9a-f]{40}', expected_sha) is not None, 'invalid expected source')
    require(identity['host_sha'] == expected_sha, 'source identity mismatch')
    mode = identity.get('mode', 'fresh')
    require(mode in ('fresh', 'existing'), 'unknown image provenance mode')
    if mode == 'fresh':
        require(set(identity['allowed_tracked_changes']) <= {VERSION_FILE},
                'unexpected source modifications')
    elif identity['allowed_tracked_changes']:
        require(re.fullmatch('[0-9a-f]{64}', identity.get('source_diff_sha256', '')) is not None,
                'missing modified-source fingerprint')
    hardware = identity['hardware']
    raw = hardware['raw']
    require(type(raw) is int and 0 <= raw <= 0xffffffff, 'invalid raw HW_INFO')
    try:
        decoded = decode_hardware_info(raw)
    except RuntimeError as error:
        raise ValueError('invalid raw HW_INFO') from error
    for field in ('queue_mode', 'core_count', 'dram_size_gb', 'axi_data_width_bits',
                  'vector_size', 'frequency_hz'):
        require(hardware[field] == getattr(decoded, field), 'hardware fields disagree with raw HW_INFO')
    require(hardware['dram_size_gb'] >= 2 and hardware['core_count'] >= 1
            and hardware['axi_data_width_bits'] in (256, 512)
            and hardware['vector_size'] == 128, 'unexpected hardware geometry')
    require(hardware['queue_mode'] is True and hardware['queue_busy'] is False, 'hardware was not idle in queue mode')
    positive(hardware['frequency_hz'])
    version = int(hardware['fpga_version'], 16)
    require(0 <= version <= 0xffffffff and version != 0xdeadbeef, 'invalid FPGA version')
    if mode == 'fresh':
        require(version == int(expected_sha[:8], 16), 'FPGA version mismatch')
    image = identity.get('image')
    if image is not None:
        require(mode == 'fresh' and image['name'] and image['bytes'] > 0
                and re.fullmatch('[0-9a-f]{64}', image['sha256']) is not None,
                'invalid exact image provenance')


def validate_reports(directory, expected_sha):
    identity = read_json(directory, 'hardware_identity.json')
    validate_identity(identity, expected_sha)
    if 'source_diff_sha256' in identity:
        require(hashlib.sha256((directory / 'source_changes.patch').read_bytes()).hexdigest()
                == identity['source_diff_sha256'], 'source diff fingerprint mismatch')
    hardware = identity['hardware']
    models, skipped = [], []
    for model, label in MODELS:
        if model == 'bonsai8b' and hardware['dram_size_gb'] < 4:
            report = read_json(directory, f'{model}_benchmark.json')
            require(report['status'] == 'skipped' and report['throughput_valid'] is False
                    and report['trials'] == [] and report['required_dram_size_gb'] == 4
                    and report['hardware'] == hardware and report['git_sha'] == expected_sha,
                    'invalid memory-guard skip')
            skipped.append(dict(model=label, reason='requires at least 4 GiB DRAM'))
        else:
            models.append(validate_model(directory, model, label, identity))
    return dict(status='pass', identity=identity, models=models, skipped=skipped)


def table_header():
    return ['### Bonsai throughput', '',
            '| Model | Host tokens/s | First token (s) | Context | CPU / upload readback |',
            '| --- | ---: | ---: | ---: | --- |']


def render_verified(summary):
    hardware = summary['identity']['hardware']
    output_modes = {model.get('output_mode', 'logits') for model in summary['models']}
    if output_modes == {'argmax'}:
        output_timing = 'FPGA argmax register reads, CPU EOS handling and printing'
    elif output_modes == {'logits'}:
        output_timing = 'logits readback, CPU token selection and printing'
    else:
        output_timing = 'FPGA argmax register reads or logits readback and CPU token selection, EOS handling and printing'
    selection = '; '.join(
        f"{model['model']}: " + ('FPGA argmax' if model.get('output_mode', 'logits') == 'argmax'
                               else 'CPU argmax from BF16 logits')
        for model in summary['models'])
    rows = [f"| {model['model']} | {model['mean_tokens_per_second']:.3f} | "
            f"{statistics.mean(trial['time_to_first_token_seconds'] for trial in model['trials']):.3f} "
            '| 4096 | Passed / passed |' for model in summary['models']]
    rows += [f"| {model['model']} | — | — | — | Skipped: {model['reason']} |" for model in summary['skipped']]
    count = sum(trial['generated_tokens'] for model in summary['models'] for trial in model['trials'])
    provenance = ('Fresh source/version verified' if summary['identity'].get('mode', 'fresh') == 'fresh'
                  else 'Existing image; its version is recorded, not asserted to match the host source')
    provenance += '; bitstream hash recorded.' if summary['identity'].get('image') else '; no bitstream file supplied.'
    if summary['identity']['allowed_tracked_changes']:
        provenance += f" Modified tracked files: {len(summary['identity']['allowed_tracked_changes'])}; source diff recorded."
    return '\n'.join(table_header() + rows + ['',
        f'Means of three 65-token sessions per model; all {count} output IDs matched CPU reference.',
        'First-token times start at submission. Decode rates exclude compilation, upload, prompt evaluation and CPU reference checking.',
        f'Host timing includes each decoder launch, header update, {output_timing}. The first token and EOS are excluded from the decode count.',
        f'Output selection — {selection}.',
        f"FPGA `{hardware['fpga_version']}`, {hardware['frequency_hz'] / 1e6:.6f} MHz, 128 lanes, AXI{hardware['axi_data_width_bits']}, {hardware['dram_size_gb']} GiB.",
        provenance,
        'One resident decoder program; one launch per prompt/decode evaluation. Device-only throughput is not measured.', ''])


def render(directory, expected_sha):
    try:
        require((directory / 'exit_status.txt').read_text().strip() == 'exit_status=0 phase=complete',
                'Bonsai benchmark did not complete')
        summary = validate_reports(directory, expected_sha)
        require(read_json(directory, 'benchmark_summary.json') == summary, 'saved validation summary mismatch')
        return render_verified(summary)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        rows = [f'| {label} | — | — | — | Not verified |' for _, label in MODELS]
        return '\n'.join(table_header() + rows + ['',
            'No verified Bonsai throughput is available for this run. See the benchmark logs for failed or unfinished stages.', ''])


PROMPT = 'List the numbers from 1 to 100, separated by spaces. Do not add any other text.'
VERSION_FILE = 'Vivado/hdl/fpga_version_pkg.sv'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_snapshot(expected_sha=None):
    """Bind the benchmark to tracked source before preparing either model."""
    repo = Path(subprocess.check_output(
        ['git', '-C', str(PCIE), 'rev-parse', '--show-toplevel'], text=True).strip())
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=repo)
    sha = git('rev-parse', 'HEAD').decode().strip()
    require(re.fullmatch('[0-9a-f]{40}', sha), 'invalid source commit')
    if expected_sha is not None:
        require(sha == expected_sha, 'host source differs from expected SHA')
    changed = git('diff', '--name-only', 'HEAD').decode().splitlines()
    if expected_sha is not None:
        require(set(changed) <= {VERSION_FILE}, f'unexpected tracked source changes: {changed}')
    stamp_path = repo / VERSION_FILE
    stamp = stamp_path.read_bytes() if stamp_path.exists() else None
    if expected_sha is not None:
        expected_stamp = ("package fpga_version_pkg;\n"
                          f"    localparam logic [31:0] FPGA_VERSION = 32'h{sha[:8]};\n"
                          "endpackage\n").encode()
        require(stamp == expected_stamp, 'unexpected build version stamp')
    patch = git('diff', '--binary', 'HEAD')
    return dict(host_sha=sha, allowed_tracked_changes=changed,
                mode='fresh' if expected_sha is not None else 'existing',
                source_diff_sha256=hashlib.sha256(patch).hexdigest(),
                version_stamp_sha256=hashlib.sha256(stamp).hexdigest() if stamp is not None else None), patch


def read_hardware(core, device):
    """Claim the normal device lock, then read identity without register writes."""
    from dataclasses import asdict
    core.set_dma_device(device)
    fd = os.open(core.DMA_DEVICE_USER, os.O_RDONLY)
    try:
        def read(address):
            raw = os.pread(fd, 4, core.UE_0_BASE_ADDR + address - core.AXI_LITE_TRANSLATION_OFFSET)
            if len(raw) != 4:
                raise OSError(f'short register read at {address:#x}')
            return int.from_bytes(raw, 'little')
        return dict(asdict(core.decode_hardware_info(read(core.UE_HW_INFO_ADDR))),
                    device=device, fpga_version=hex(read(core.UE_FPGA_VERSION_ADDR)),
                    queue_busy=bool(read(core.UE_QUEUE_CTRL_ADDR) & (1 << 8)))
    finally:
        os.close(fd)


def image_identity(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024**2), b''):
            digest.update(chunk)
    return dict(name=path.name, bytes=path.stat().st_size, sha256=digest.hexdigest())


def run_logged(command, path):
    environment = dict(os.environ)
    for key in ('PYTHONHOME', 'PYTHONPATH'):
        environment.pop(key, None)
    environment.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                       ANDROMEDA_VECTOR_SIZE='128')
    # The driver propagates the parent's normal device-lock claim to these
    # sequential children. The workflow retains its host programming lease.
    with path.open('w') as log, subprocess.Popen(
            command, cwd=PCIE, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end='', flush=True)
        status = process.wait()
    if status:
        raise RuntimeError(f'{Path(command[1]).name} failed with exit status {status}; see {path}')


def load_core():
    # Report-only imports must not require Torch or open a hardware device.
    if __package__:
        from .backend import core
    else:
        from backend import core
    return core


def run(args):
    """Produce raw reports and fail unless every eligible model is verified."""
    directory = args.results.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    phase, status, core, owned_before = 'hardware_identity', 1, None, None
    # Invalidate old successful evidence before any source or device access.
    (directory / 'exit_status.txt').write_text('exit_status=1 phase=hardware_identity\n')
    (directory / 'progress.log').write_text('')
    for name in ('benchmark_summary.json', 'benchmark_summary.md'):
        (directory / name).unlink(missing_ok=True)
    def progress(value):
        nonlocal phase
        phase = value
        line = f'{datetime.now(timezone.utc).isoformat()} {phase}\n'
        with (directory / 'progress.log').open('a') as handle:
            handle.write(line)
        print(line, end='', flush=True)
    try:
        progress('hardware_identity')
        require(not args.image or args.expected_sha,
                '--image requires --expected-sha for fresh-build provenance')
        require(args.base_addr is None,
                'Bonsai model tests do not support --base-addr; use the device default or --tests int2')
        source_identity, patch = source_snapshot(args.expected_sha)
        identity = dict(source_identity)
        # Keep imports lazy: report does not require Torch or a DMA device.
        os.environ['ANDROMEDA_VECTOR_SIZE'] = '128'
        core = load_core()
        owned_before = core._DEVICE_LOCK_FD
        require(owned_before is None or core._current_device_name() == args.dev,
                'cannot switch devices while the caller owns a different device lock')
        require(not os.environ.get('UE_ALLOW_SHARED_DEVICE'),
                'Bonsai CI requires the normal exclusive device lock')
        identity['hardware'] = read_hardware(core, args.dev)
        identity['image'] = image_identity(args.image.resolve()) if args.image else None
        write_json(directory / 'hardware_identity.json', identity)
        (directory / 'source_changes.patch').write_bytes(patch)
        validate_identity(identity, identity['host_sha'])
        require(core.UE_VECTOR_SIZE == 128, 'host must select 128 lanes before importing the driver')
        width = identity['hardware']['axi_data_width_bits']
        cores = identity['hardware']['core_count']
        engines = cores if args.engines == 'max' else int(args.engines)
        require(1 <= engines <= cores, f'--engines {args.engines}: the FPGA reports {cores} engine(s)')
        for model, label in MODELS:
            output = directory / f'{model}_benchmark.json'
            output.unlink(missing_ok=True)
            if model == 'bonsai8b' and identity['hardware']['dram_size_gb'] < 4:
                progress('bonsai8b_skipped_memory')
                write_json(output, dict(status='skipped', model=label, throughput_valid=False,
                                        trials=[], required_dram_size_gb=4,
                                        reason='requires at least 4 GiB DRAM',
                                        hardware=identity['hardware'], git_sha=identity['host_sha']))
                continue
            model_dir = PCIE / 'models' / model
            entry = model_dir / ('bonsai_test.py' if model == 'bonsai' else 'bonsai8b_test.py')
            command = [sys.executable, str(entry)]
            progress(f'{model}_compile')
            run_logged(command + ['--compile-only', '--axi-width', str(width),
                                  '--context-length', '4096', '--engines', str(engines)],
                       directory / f'{model}_compile.log')
            shutil.copyfile(model_dir / 'bundle/bundle.json', directory / f'{model}_bundle.json')
            shutil.copyfile(model_dir / 'converted/manifest.json', directory / f'{model}_model.json')
            progress(f'{model}_generation_and_cpu_verification')
            run_logged(command + ['--dev', args.dev, '--expected-version', identity['hardware']['fpga_version'],
                                  '--context-length', '4096', '--prompt', PROMPT,
                                  '--max-new-tokens', '65', '--trials', '3', '--timeout', '600',
                                  '--verify-readback', '--verify', '--output', str(output),
                                  '--engines', str(engines)],
                       directory / f'{model}_benchmark.log')
        progress('validating_results')
        require(source_snapshot(args.expected_sha) == (source_identity, patch),
                'tracked sources changed during benchmarking')
        summary = validate_reports(directory, identity['host_sha'])
        write_json(directory / 'benchmark_summary.json', summary)
        text = render_verified(summary)
        (directory / 'benchmark_summary.md').write_text(text)
        print(text, end='')
        progress('complete')
        status = 0
        return 0
    finally:
        try:
            (directory / 'exit_status.txt').write_text(f'exit_status={status} phase={phase}\n')
        finally:
            if core is not None and owned_before is None:
                core.release_dma_device()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    execution = subparsers.add_parser('run', help='Benchmark eligible Bonsai models on this device')
    execution.add_argument('--dev', default='xdma0')
    execution.add_argument('--base-addr', type=lambda value: int(value, 0),
                           help='Custom register bases are unsupported for model tests')
    execution.add_argument('--results', type=Path, default=PCIE / 'bonsai_results')
    execution.add_argument('--expected-sha', default=os.environ.get('ANDROMEDA_TEST_SHA') or None)
    execution.add_argument('--image', type=Path, default=os.environ.get('ANDROMEDA_TEST_IMAGE') or None)
    execution.add_argument('--engines', default='1',
                           help="Engines per model: a number or 'max' (default 1)")
    report = subparsers.add_parser('report', help='Validate raw evidence and write the throughput table')
    report.add_argument('--results', type=Path, required=True)
    report.add_argument('--expected-sha', required=True, help='Expected host source SHA')
    report.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            return run(args)
        output = args.output or args.results / 'benchmark_summary.md'
        try:
            require((args.results / 'exit_status.txt').read_text().strip() == 'exit_status=0 phase=complete',
                    'Bonsai benchmark did not complete')
            summary = validate_reports(args.results, args.expected_sha)
            write_json(args.results / 'benchmark_summary.json', summary)
            text, status = render_verified(summary), 0
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
            text, status = render(args.results, args.expected_sha), 1
            print(f'Bonsai evidence validation failed: {error}', file=sys.stderr)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)
        print(text, end='')
        return status
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
