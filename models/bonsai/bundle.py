"""Persistent decoder images with CPU-controlled token generation.

One program.bin is uploaded once. The host patches a 128-byte request header
per token, launches the decoder, and reads its declared output after HALT. params.bin keeps
setup data before packed weights. Every payload and patch is validated before
any device write; the host never recompiles the graph during generation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

try:
    from .backend import core, validate_memory_window
except ImportError:
    from backend import core, validate_memory_window


FORMAT = 'andromeda-bonsai-host-decoder'
FORMAT_VERSION = 4
# --engines N > 1 bundles: a version-4 runtime would launch only the primary,
# which then waits forever at its first rendezvous, so they get their own
# version that older loaders reject. Single-engine bundles stay version 4.
MULTI_ENGINE_FORMAT_VERSION = 5
MAX_ENGINES = 31
SW_RESET_COMMAND = 0x80008000
PARAMS_ALIGNMENT = 64
CHUNK_BYTES = 4 * 1024**2


def _integer(value, name, minimum=0, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f'invalid {name}: {value!r}')
    return value


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _range(address, size, base, capacity, name):
    _integer(address, f'{name} address')
    _integer(size, f'{name} size', 1)
    if address < base or address + size > base + capacity:
        raise ValueError(f'{name} lies outside its allocated memory window')


def _nonoverlap(regions, name):
    regions = sorted(regions)
    for previous, current in zip(regions, regions[1:]):
        if previous[0] + previous[1] > current[0]:
            raise ValueError(f'{name} overlap: {previous[2]} and {current[2]}')


def _set_instruction(program, offset):
    _integer(offset, 'ADD_SET patch offset')
    if offset % 32 or offset + 32 > len(program):
        raise ValueError('ADD_SET patch is not an instruction inside the program')
    words = struct.unpack_from('<8I', program, offset)
    instruction_type, mode = (words[0] >> 8) & 15, words[1] & 15
    destination = (words[1] >> 10) & 63
    if instruction_type not in (core.INSTRUCTION_REG_ALU_PREFETCH, core.INSTRUCTION_REG_ALU_NONPREFETCH) or mode != core.ALU_MODE_SET or destination == 0:
        raise ValueError('session patches may only modify an existing ADD_SET to a nonzero GPR')
    return words


def _patch_immediate(program, offset, value):
    _integer(value, 'ADD_SET immediate', 0, 0xffffffff)
    words = list(_set_instruction(program, offset))
    words[1] = (words[1] & 0x003fffff) | ((value & 0x3ff) << 22)
    words[2] = (words[2] & 0xffc00000) | (value >> 10)
    struct.pack_into('<8I', program, offset, *words)


def _validate_patches(program, patches, context_length):
    if not isinstance(patches, dict) or set(patches) != {'token_id', 'position', 'include_logits'}:
        raise ValueError('decoder needs token_id, position, and include_logits patches')
    offsets, registers = [], []
    for _name, offset in patches.items():
        words = _set_instruction(program, offset)
        if offset >= 128:
            raise ValueError('decoder patches must fit the 128-byte request header')
        offsets.append(offset)
        registers.append((words[1] >> 10) & 63)
    if len(set(offsets)) != len(offsets) or len(set(registers)) != len(registers):
        raise ValueError('decoder patch locations or registers overlap')
    # Reject obsolete generation opcodes even when a stale bundle is relabelled.
    for offset in range(0, len(program), 32):
        if (struct.unpack_from('<I', program, offset)[0] >> 8) & 15 == 3:
            raise ValueError('decoder program contains retired SYSTEM instructions')


def write_bundle(output_dir, *, program, setup_writes, model_dir, memory,
                 program_address, patches, hardware, output_mode='logits', zero_regions=None, overwrite=False,
                 engines=None):
    """Package one graph and params.bin containing setup data before weights.

    Setup segment offsets refer to the beginning of the combined params.bin.
    ``weights_offset`` locates the original converted parameters after a
    64-byte-aligned setup prefix. Device addresses and tensor-relative weight
    offsets are unchanged. The converted model directory is never modified.

    ``patches`` identifies the token, position, and include-logits ADD_SET
    instructions inside the first 128 bytes of the resident program.

    ``engines`` (``--engines N > 1`` only) describes the worker programs, which
    travel as setup segments, and the per-engine output-head columns.

    With ``overwrite=True``, recompile into the existing directory. Build and
    validate the replacement before touching the previous bundle. Only bundle
    files are replaced; unrelated files in the directory are preserved.
    """
    output, model_dir = Path(output_dir), Path(model_dir)
    if output.resolve() == model_dir.resolve():
        raise ValueError('bundle directory must differ from the converted model directory')
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError(f'bundle destination must be a directory: {output}')
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f'bundle directory is not empty: {output}; use --recompile to replace it')
    output.parent.mkdir(parents=True, exist_ok=True)
    # This private staging directory is on the same filesystem as the fixed
    # bundle destination, so publication needs no second copy of the weights.
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-build-', dir=output.parent) as temporary:
        staged = Path(temporary)
        manifest = _write_bundle_files(
            staged, program=program, setup_writes=setup_writes, model_dir=model_dir,
            memory=memory, program_address=program_address, patches=patches,
            hardware=hardware, output_mode=output_mode, zero_regions=zero_regions,
            engines=engines)
        _publish_bundle(staged, output, overwrite=overwrite)
    return manifest


def _publish_bundle(staged, output, *, overwrite):
    names = ('program.bin', 'params.bin', 'model.json', 'setup.bin', 'bundle.json')
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f'bundle directory is not empty: {output}')
    for name in names:
        if (output / name).is_dir():
            raise IsADirectoryError(f'refusing to replace a directory: {output / name}')
    output.mkdir(parents=True, exist_ok=True)
    previous = staged / 'previous'
    previous.mkdir()
    saved, published = [], []
    try:
        # Publish the manifest last. Readers validate every payload checksum and
        # will reject a partial publication instead of uploading mixed versions.
        for name in names:
            destination = output / name
            if destination.exists() or destination.is_symlink():
                os.replace(destination, previous / name)
                saved.append(name)
            if (staged / name).exists():
                os.replace(staged / name, destination)
                published.append(name)
    except BaseException:
        for name in reversed(published):
            (output / name).unlink()
        for name in reversed(saved):
            os.replace(previous / name, output / name)
        raise


def _write_bundle_files(output, *, program, setup_writes, model_dir, memory,
                        program_address, patches, hardware, output_mode, zero_regions, engines=None):
    if output_mode not in ('argmax', 'logits'):
        raise ValueError('output_mode must be argmax or logits')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'bundle directory is not empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    program = bytes(program)
    model_manifest = json.loads((model_dir / 'manifest.json').read_text())
    setup_segments = []
    with (output / 'params.bin').open('wb') as handle:
        for address, raw in sorted(setup_writes.items()):
            raw = bytes(raw)
            if not raw:
                continue
            offset = handle.tell()
            handle.write(raw)
            setup_segments.append(dict(address=int(address), offset=offset, bytes=len(raw),
                                       sha256=hashlib.sha256(raw).hexdigest()))
        handle.write(bytes(-handle.tell() % PARAMS_ALIGNMENT))
        weights_offset = handle.tell()
        with (model_dir / 'params.bin').open('rb') as weights:
            shutil.copyfileobj(weights, handle, CHUNK_BYTES)
    (output / 'program.bin').write_bytes(program)
    _json_write(output / 'model.json', model_manifest)
    if zero_regions is None:
        zero_regions = [key for key in ('key_cache', 'value_cache') if key in memory['regions']]
    manifest = dict(format=FORMAT, format_version=FORMAT_VERSION,
                    vector_size=128, hardware=dict(hardware), memory=memory, output_mode=output_mode,
                    program_address=program_address, entrypoint=program_address,
                    patches=patches, setup_segments=setup_segments, weights_offset=weights_offset,
                    zero_regions=list(zero_regions), files={})
    if engines is not None:
        manifest['format_version'] = MULTI_ENGINE_FORMAT_VERSION
        manifest['engines'] = engines
    for name in ('program.bin', 'params.bin', 'model.json'):
        path = output / name
        manifest['files'][name] = dict(bytes=path.stat().st_size, sha256=_sha256(path))
    _json_write(output / 'bundle.json', manifest)
    # Perform the same validation that runtime uses; malformed compile output
    # never becomes a loadable bundle even if every file checksum is correct.
    load_bundle(output)
    return manifest


class Bundle:
    def __init__(self, directory, manifest, model_manifest, program):
        self.directory = Path(directory)
        self.manifest = manifest
        self.model_manifest = model_manifest
        self.program = program
        self._loaded_engine = None
        self._verify_readback = False
        self.position = 0
        self._failed = False
        self._workers = ()
        self._worker_headers = ()
        self._worker_include = []

    @property
    def num_engines(self):
        return self.manifest.get('engines', {}).get('count', 1)

    @property
    def memory(self):
        return self.manifest['memory']

    @property
    def output_mode(self):
        return self.manifest.get('output_mode', 'logits')

    def read_token(self, engine):
        """Read the declared hardware result after this request's HALT/idle."""
        if self.output_mode != 'argmax':
            raise RuntimeError('bundle has no hardware argmax output; recompile with output_mode=argmax')
        if self.num_engines > 1:
            return self._read_token_sharded(engine)
        token = engine.read_reg32(core.UE_ARGMAX1_INDEX)
        if not 0 <= token < self.model_manifest['config']['vocab_size']:
            self._failed = True
            raise RuntimeError(f'hardware argmax returned an invalid token ID: {token}')
        return token

    def _read_token_sharded(self, engine):
        """Global argmax of a column-sharded head: each engine's ARGMAX1 is local
        to its vocabulary block, and there is no max-value register, so compare
        the N candidates' BF16 logits (written back by every shard). Engines
        are in column order and ``>`` is strict, so ties keep the lowest ID."""
        logits = self.memory['regions']['logits']['address']
        best_token = best_value = None
        for index, (device, (first, columns)) in enumerate(
                zip((engine, *self._workers), self.manifest['engines']['head_columns'])):
            local = device.read_reg32(core.UE_ARGMAX1_INDEX)
            if not 0 <= local < columns:
                self._failed = True
                raise RuntimeError(f'engine {index} argmax {local} lies outside its '
                                   f'{columns}-column vocabulary block')
            token = first + local
            window = (logits + token * 2) & ~63
            raw = bytearray(64)
            if engine.dma_read(engine.c2h_device, window, raw, 64) != 64:
                raise OSError('short argmax candidate readback')
            offset = logits + token * 2 - window
            value = struct.unpack('<f', bytes(2) + bytes(raw[offset:offset + 2]))[0]
            if value != value:
                self._failed = True
                raise RuntimeError(f'engine {index} argmax candidate {token} is NaN')
            if best_value is None or value > best_value:
                best_token, best_value = token, value
        if not 0 <= best_token < self.model_manifest['config']['vocab_size']:
            self._failed = True
            raise RuntimeError(f'hardware argmax returned an invalid token ID: {best_token}')
        return best_token

    @property
    def weights_offset(self):
        return self.manifest['weights_offset']

    @property
    def setup_file(self):
        return 'params.bin'

    def check_hardware(self, engine):
        """Capability/profile checks use MMIO reads only, before any DMA write."""
        required = self.manifest['hardware']
        info = core.decode_hardware_info(engine.read_reg32(core.UE_HW_INFO_ADDR))
        size_code = max(info.sram_size_code, core.engine_config.requested_sram_size_code())
        if required.get('sram_size_code', 0) != size_code:
            raise RuntimeError('FPGA activation SRAM size disagrees with compiled bundle; recompile for this device')
        if info.vector_size != 128:
            raise RuntimeError('FPGA HW_INFO lane count disagrees with the 128-lane bundle; '
                               'load an updated 128-lane INT2 image with HW_INFO[20]=1')
        if (not info.queue_mode or info.axi_data_width_bits != required['axi_width']
                or info.dram_size_gb * 1024**3 < self.memory['dram_bytes']):
            raise RuntimeError('FPGA geometry disagrees with compiled bundle')
        if 'frequency_mhz' in required and info.frequency_mhz != required['frequency_mhz']:
            raise RuntimeError('FPGA clock disagrees with compiled bundle')
        if 'fpga_version' in required and engine.read_reg32(core.UE_FPGA_VERSION_ADDR) != required['fpga_version']:
            raise RuntimeError('FPGA version disagrees with compiled bundle')
        if (engine.dram_base != self.memory['dram_base'] or
                engine.dram_bytes < self.memory['dram_bytes']):
            raise RuntimeError('backend memory window disagrees with compiled addresses')
        if engine.is_queue_busy():
            raise RuntimeError('engine is busy; refusing to replace the session memory')
        if self.num_engines > 1 and info.core_count < self.num_engines:
            raise RuntimeError(f'bundle was compiled for {self.num_engines} engines; the FPGA '
                               f'reports {info.core_count}. Recompile with fewer --engines')
        return info

    def _check_workers(self, engine, workers):
        """Worker engines for an N-engine bundle: same window, register blocks at
        the compiled stride, and idle (a killed run leaves workers spinning on a
        flag; a register-only SW_RESET clears that without touching DRAM)."""
        workers = tuple(workers)
        if len(workers) != self.num_engines - 1:
            raise RuntimeError(f'bundle needs {self.num_engines - 1} worker engine(s), got {len(workers)}')
        stride = self.manifest['engines']['register_stride'] if workers else 0
        for index, worker in enumerate(workers, start=1):
            if (worker.dram_base != engine.dram_base or worker.dram_bytes != engine.dram_bytes
                    or worker._base_addr != engine._base_addr + index * stride):
                raise RuntimeError(f'worker engine {index} does not match the compiled layout')
            if worker.is_queue_busy():
                worker.write_reg32(core.UE_QUEUE_CTRL_ADDR, SW_RESET_COMMAND)
                deadline = time.monotonic() + 0.5
                while worker.is_queue_busy() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if worker.is_queue_busy():
                    raise RuntimeError(f'worker engine {index} is still busy after SW_RESET; '
                                       'reload the bitstream')
        return workers

    def _clear_flags(self, engines, verify_readback):
        """Run FLAG_CLEAR+HALT on every engine once, so no flag left by an earlier
        program satisfies the first rendezvous."""
        base = self.manifest['engines']['flag_clear_address']
        for index, device in enumerate(engines):
            device.clear_capture_buffer()
            device.clear_inst_id()
            device.start_capture()
            device.generate_instruction_flag_clear()
            device.generate_instruction_halt()
            device.stop_capture()
            device.pad_capture_to_64b_boundary()
            raw = b''.join(instruction.get_bytes() for instruction in device.capture_buffer)
            device.clear_capture_buffer()
            if len(raw) > 128:
                raise RuntimeError('flag-clear program exceeds its slot')
            self._write(device, base + index * 128, raw, verify_readback)
        for index, device in enumerate(engines):
            device.start_execute_from_dram(base + index * 128)
        deadline = time.monotonic() + 5.0
        for index, device in enumerate(engines):
            while device.is_queue_busy():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'engine {index} flag-clear program did not halt')
                time.sleep(0.001)

    @staticmethod
    def _write(engine, address, raw, verify_readback=False):
        count = engine.dma_write(engine.h2c_device, address, raw, len(raw))
        if count != len(raw):
            raise OSError(f'short bundle DMA write at {address:#x}: {count}/{len(raw)}')
        if verify_readback:
            actual = bytearray(len(raw))
            count = engine.dma_read(engine.c2h_device, address, actual, len(raw))
            if count != len(raw) or actual != raw:
                raise OSError(f'bundle DMA readback differs at {address:#x}')

    def _upload_file(self, engine, name, address, *, offset=0, size=None, verify_readback=False):
        path = self.directory / name
        if size is None:
            size = path.stat().st_size - offset
        with path.open('rb') as handle:
            handle.seek(offset)
            consumed = 0
            while consumed < size:
                chunk = handle.read(min(CHUNK_BYTES, size-consumed))
                if not chunk:
                    raise ValueError(f'bundle file truncated during upload: {name}')
                self._write(engine, address + consumed, chunk, verify_readback)
                consumed += len(chunk)

    def load(self, engine, *, verify_readback=False, workers=()):
        """Upload parameters/state once, optionally verifying every DMA byte.

        Readback also covers each request header before its decoder launch.
        It verifies transferred data, not numerical computation. Header readback
        requested by this option is included in per-token latency.
        """
        self.check_hardware(engine)
        workers = self._check_workers(engine, workers)
        # Catch replaced/corrupted files even if a Bundle object was kept alive
        # between validation and loading. All checks precede the first write.
        current = load_bundle(self.directory)
        if current.manifest != self.manifest or current.model_manifest != self.model_manifest or current.program != self.program:
            raise ValueError('bundle changed after it was opened')
        self._loaded_engine = None
        self._verify_readback = False
        self.position = 0
        self._failed = False
        self._upload_file(engine, 'params.bin', self.memory['regions']['weights']['address'],
                          offset=self.weights_offset, size=self.model_manifest['weights_bytes'],
                          verify_readback=verify_readback)
        zero = bytes(CHUNK_BYTES)
        for name in self.manifest['zero_regions']:
            region = self.memory['regions'][name]
            for offset in range(0, region['bytes'], CHUNK_BYTES):
                self._write(engine, region['address'] + offset,
                            zero[:min(CHUNK_BYTES, region['bytes']-offset)], verify_readback)
        for segment in self.manifest['setup_segments']:
            self._upload_file(engine, self.setup_file, segment['address'],
                              offset=segment['offset'], size=segment['bytes'],
                              verify_readback=verify_readback)
        self._write(engine, self.manifest['program_address'], self.program, verify_readback)
        if workers:
            headers = []
            with (self.directory / self.setup_file).open('rb') as handle:
                for worker in self.manifest['engines']['workers']:
                    segment = next(s for s in self.manifest['setup_segments']
                                   if s['address'] == worker['program_address'])
                    handle.seek(segment['offset'])
                    headers.append(handle.read(128))
            self._clear_flags((engine, *workers), verify_readback)
            self._worker_headers = tuple(headers)
        self._workers = workers
        self._worker_include = [None] * len(workers)
        self._loaded_engine = engine
        self._verify_readback = bool(verify_readback)

    def generation_limit(self, prompt_length, requested=None):
        """Use the remaining context by default; only EOS or the requested limit stops generation."""
        context = self.memory['context_length']
        _integer(prompt_length, 'prompt length', 1, context)
        available = context - prompt_length + 1
        count = available if requested is None else _integer(requested, 'max_new_tokens', 1, 0xffffffff)
        if count > available:
            raise ValueError(f'{prompt_length} prompt tokens and {count} requested output tokens '
                             f'exceed context length {context}; use --max-new-tokens {available} or less, '
                             'or recompile with a larger --context-length')
        return count

    def validate_request(self, prompt_ids, requested=None, eos_token_id=None):
        prompt = list(prompt_ids)
        count = self.generation_limit(len(prompt), requested)
        vocabulary = self.model_manifest['config']['vocab_size']
        for token in prompt:
            _integer(token, 'prompt token ID', 0, vocabulary-1)
        if eos_token_id is not None:
            _integer(eos_token_id, 'EOS token ID', 0, vocabulary-1)
        return prompt, count

    def request_header(self, token, position, include_logits=True):
        _integer(token, 'token ID', 0, self.model_manifest['config']['vocab_size']-1)
        _integer(position, 'token position', 0, self.memory['context_length']-1)
        if type(include_logits) is not bool:
            raise ValueError('include_logits must be boolean')
        header = bytearray(self.program[:128])
        for key, value in (('token_id', token), ('position', position),
                           ('include_logits', int(include_logits))):
            _patch_immediate(header, self.manifest['patches'][key], value)
        return bytes(header)

    def reset(self, engine):
        """Start another conversation while retaining weights and the decoder."""
        if self._loaded_engine is not engine:
            raise RuntimeError('load this bundle into the engine before resetting')
        if engine.is_queue_busy():
            raise RuntimeError('engine is busy; cannot reset its cache')
        if self.position or self._failed:
            zero = bytes(CHUNK_BYTES)
            for name in self.manifest['zero_regions']:
                region = self.memory['regions'][name]
                for offset in range(0, region['bytes'], CHUNK_BYTES):
                    self._write(engine, region['address'] + offset,
                                zero[:min(CHUNK_BYTES, region['bytes']-offset)], self._verify_readback)
        self.position, self._failed = 0, False

    def step(self, engine, token, *, include_logits=True, timeout=120.0,
             max_cycles=100_000_000):
        """Run a decoder step; return an argmax ID or BF16 logits after HALT.

        include_logits is the existing header's output-head enable bit. In
        argmax mode it enables the reduction, without writing logits to DRAM.
        """
        import torch
        if self._loaded_engine is not engine:
            raise RuntimeError('load this bundle into the engine before decoding')
        if self._failed:
            raise RuntimeError('decoder failed; reset the cache before another request')
        header = self.request_header(token, self.position, include_logits)
        if engine.is_queue_busy():
            raise RuntimeError('engine is busy; cannot update its decoder header')
        try:
            self._write(engine, self.manifest['program_address'], header, self._verify_readback)
            if self._workers:
                self._launch_workers(include_logits)
            started = time.monotonic()
            engine.execute(self.manifest['entrypoint'], timeout=timeout, max_cycles=max_cycles)
            if self._workers:
                self._wait_workers(max(0.0, timeout - (time.monotonic() - started)))
            self.position += 1
            if not include_logits:
                return None
            if self.output_mode == 'argmax':
                return self.read_token(engine)
            vocabulary = self.model_manifest['config']['vocab_size']
            padded = (vocabulary + 127) // 128 * 128
            logits = torch.empty(padded, dtype=torch.bfloat16)
            count = engine.dma_read(engine.c2h_device,
                                    self.memory['regions']['logits']['address'], logits, padded * 2)
            if count != padded * 2:
                raise OSError('short decoder logits readback')
            logits = logits[:vocabulary].float()
            if not torch.isfinite(logits).all():
                raise RuntimeError('decoder produced non-finite logits')
            return logits
        except Exception:
            self._failed = True
            self._worker_include = [None] * len(self._workers)
            raise

    def _launch_workers(self, include_logits):
        """Patch each worker's header when its include_logits bit changes, then
        start the workers BEFORE the primary, which releases their first round."""
        for index, (worker, template, spec) in enumerate(
                zip(self._workers, self._worker_headers, self.manifest['engines']['workers'])):
            if worker.is_queue_busy():
                raise RuntimeError(f'worker engine {index + 1} is busy; cannot launch the decoder')
            if self._worker_include[index] != include_logits:
                header = bytearray(template)
                _patch_immediate(header, spec['patches']['include_logits'], int(include_logits))
                self._worker_include[index] = None
                self._write(worker, spec['program_address'], bytes(header), self._verify_readback)
                self._worker_include[index] = include_logits
        for worker, spec in zip(self._workers, self.manifest['engines']['workers']):
            worker.start_execute_from_dram(spec['program_address'])

    def _wait_workers(self, timeout):
        deadline = time.monotonic() + timeout
        for index, worker in enumerate(self._workers, start=1):
            while worker.is_queue_busy():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'worker engine {index} did not halt after the decoder step')
                time.sleep(0.0005)


def _validate_engines(manifest, directory, regions, vocabulary):
    """Check an N-engine bundle's worker programs, flag slots and head split."""
    engines = manifest.get('engines')
    if not isinstance(engines, dict) or set(engines) != {
            'count', 'layout', 'register_stride', 'flag_clear_address', 'head_columns', 'workers'}:
        raise ValueError('multi-engine bundle lacks a valid engine layout')
    count = _integer(engines['count'], 'engine count', 2, MAX_ENGINES)
    if not isinstance(engines['layout'], str):
        raise ValueError('invalid engine layout name')
    _integer(engines['register_stride'], 'engine register stride', 1)
    clear = regions.get('flag_clear')
    if (clear is None or engines['flag_clear_address'] != clear['address']
            or clear['bytes'] < 128 * count or 'flag_clear' in manifest['zero_regions']):
        raise ValueError('multi-engine bundle needs one flag-clear slot per engine')
    head = engines['head_columns']
    width = vocabulary if manifest['output_mode'] == 'argmax' else (vocabulary + 127) // 128 * 128
    expected = 0
    if not isinstance(head, list) or len(head) != count:
        raise ValueError('output-head split must list every engine')
    for item in head:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError('invalid output-head split entry')
        first = _integer(item[0], 'head first column')
        # Argmax needs a candidate from every engine; logits may leave one idle.
        columns = _integer(item[1], 'head columns', 1 if manifest['output_mode'] == 'argmax' else 0)
        if first != expected or first % 128:
            raise ValueError('output-head split is not contiguous 128-column blocks')
        expected += columns
    if expected != width:
        raise ValueError('output-head split does not cover the vocabulary')
    workers = engines['workers']
    if not isinstance(workers, list) or [w.get('engine') for w in workers] != list(range(1, count)):
        raise ValueError('multi-engine bundle must list workers 1..N-1')
    segments = {segment['address']: segment for segment in manifest['setup_segments']}
    with (directory / 'params.bin').open('rb') as handle:
        for worker in workers:
            region = regions.get(f'worker_program_{worker["engine"]}')
            address = worker['program_address']
            size = _integer(worker['bytes'], 'worker program bytes', 128)
            segment = segments.get(address)
            if (region is None or address != region['address'] or size % 64
                    or size > region['bytes'] or segment is None or segment['bytes'] != size):
                raise ValueError(f'worker {worker["engine"]} program is not a setup segment in its region')
            patches = worker['patches']
            if not isinstance(patches, dict) or set(patches) != {'include_logits'}:
                raise ValueError('worker programs need exactly one include_logits patch')
            handle.seek(segment['offset'])
            header = handle.read(128)
            offset = patches['include_logits']
            _set_instruction(header, offset)
            if offset >= 128:
                raise ValueError('worker patches must fit the 128-byte request header')


def load_bundle(directory):
    """Verify a complete bundle without opening a hardware device."""
    directory = Path(directory)
    manifest = json.loads((directory / 'bundle.json').read_text())
    version = manifest.get('format_version')
    if (manifest.get('format') != FORMAT or type(version) is not int
            or version not in (3, FORMAT_VERSION, MULTI_ENGINE_FORMAT_VERSION)
            or manifest.get('vector_size') != 128):
        raise ValueError('unsupported host decoder bundle format/geometry; recompile the bundle')
    if ((version == 3 and manifest.get('output_mode', 'logits') != 'logits') or
            (version != 3 and manifest.get('output_mode') not in ('argmax', 'logits'))):
        raise ValueError('unsupported decoder output mode')
    if (version == MULTI_ENGINE_FORMAT_VERSION) != ('engines' in manifest):
        raise ValueError('engine layout and bundle version disagree; recompile the bundle')
    required_files = {'program.bin', 'params.bin', 'model.json'}
    if set(manifest['files']) != required_files:
        raise ValueError('bundle must contain exactly the expected payload files')
    for name in required_files:
        expected, path = manifest['files'][name], directory / name
        size = _integer(expected['bytes'], f'{name} byte count')
        if path.stat().st_size != size or _sha256(path) != expected['sha256']:
            raise ValueError(f'bundle checksum/size mismatch: {name}')
    hardware, memory = manifest['hardware'], manifest['memory']
    if (hardware.get('axi_width') not in (256, 512)
            or hardware.get('vector_size', 128) != 128
            or hardware.get('sram_size_code', 0) not in (0, 1, 2)
            or 'generation_caps' in hardware):
        raise ValueError('unsupported bundle hardware/ISA requirements')
    base = _integer(memory['dram_base'], 'DRAM base')
    capacity = _integer(memory['dram_bytes'], 'DRAM bytes', 1, 4*1024**3)
    validate_memory_window(base, capacity)
    context = _integer(memory['context_length'], 'context length', 1)
    regions = memory['regions']
    if not {'weights', 'program', 'logits'} <= regions.keys():
        raise ValueError('bundle must reserve weights, program, and logits regions')
    occupied = []
    for name, region in regions.items():
        _range(region['address'], region['bytes'], base, capacity, name)
        occupied.append((region['address'], region['bytes'], name))
    _nonoverlap(occupied, 'memory regions')
    program = (directory / 'program.bin').read_bytes()
    address = _integer(manifest['program_address'], 'program address')
    if address % 64 or len(program) < 128 or len(program) % 64 or manifest['entrypoint'] != address:
        raise ValueError('program and entrypoint must share an aligned fixed base')
    _range(address, len(program), regions['program']['address'], regions['program']['bytes'], 'program')
    model = json.loads((directory / 'model.json').read_text())
    weights_offset = _integer(manifest.get('weights_offset'), 'weights offset')
    weights_bytes = _integer(model.get('weights_bytes'), 'converted weight bytes', 1)
    if (weights_offset % PARAMS_ALIGNMENT or model.get('vector_size') != 128
            or model.get('format_version') != 1
            or weights_offset + weights_bytes != manifest['files']['params.bin']['bytes']):
        raise ValueError('converted parameter manifest disagrees with bundle')
    vocabulary = _integer(model['config']['vocab_size'], 'vocabulary size', 1, 1 << 18)
    _range(regions['logits']['address'], ((vocabulary + 127) // 128) * 256,
           regions['logits']['address'], regions['logits']['bytes'], 'logits')
    _range(regions['weights']['address'], model['weights_bytes'],
           regions['weights']['address'], regions['weights']['bytes'], 'weights')
    _validate_patches(program, manifest['patches'], context)
    zero_regions = manifest['zero_regions']
    if len(zero_regions) != len(set(zero_regions)) or any(name not in regions or name in ('weights', 'program') for name in zero_regions):
        raise ValueError('invalid bundle zero-initialization regions')
    transfers = [(regions['weights']['address'], model['weights_bytes'], 'weights'),
                 (address, len(program), 'program')]
    transfers.extend((regions[name]['address'], regions[name]['bytes'], name) for name in zero_regions)
    setup_file = 'params.bin'
    setup_size = weights_offset
    payload_intervals = []
    with (directory / setup_file).open('rb') as handle:
        for index, segment in enumerate(manifest['setup_segments']):
            label = f'setup segment {index}'
            _range(segment['address'], segment['bytes'], base, capacity, label)
            _range(segment['offset'], segment['bytes'], 0, setup_size, label)
            if not any(region['address'] <= segment['address'] and segment['address'] + segment['bytes'] <= region['address'] + region['bytes'] for region in regions.values()):
                raise ValueError(f'{label} is outside all allocated regions')
            handle.seek(segment['offset'])
            if hashlib.sha256(handle.read(segment['bytes'])).hexdigest() != segment['sha256']:
                raise ValueError(f'{label} checksum mismatch')
            transfers.append((segment['address'], segment['bytes'], label))
            payload_intervals.append((segment['offset'], segment['bytes'], label))
    _nonoverlap(transfers, 'bundle transfers')
    _nonoverlap(payload_intervals, 'setup payloads')
    if version == MULTI_ENGINE_FORMAT_VERSION:
        _validate_engines(manifest, directory, regions, vocabulary)
    return Bundle(directory, manifest, model, program)
