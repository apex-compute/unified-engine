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
    for name, offset in patches.items():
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
                 program_address, patches, hardware, output_mode='logits', zero_regions=None, overwrite=False):
    """Package one graph and params.bin containing setup data before weights.

    Setup segment offsets refer to the beginning of the combined params.bin.
    ``weights_offset`` locates the original converted parameters after a
    64-byte-aligned setup prefix. Device addresses and tensor-relative weight
    offsets are unchanged. The converted model directory is never modified.

    ``patches`` identifies the token, position, and include-logits ADD_SET
    instructions inside the first 128 bytes of the resident program.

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
            hardware=hardware, output_mode=output_mode, zero_regions=zero_regions)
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
                        program_address, patches, hardware, output_mode, zero_regions):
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
        token = engine.read_reg32(core.UE_ARGMAX1_INDEX)
        if not 0 <= token < self.model_manifest['config']['vocab_size']:
            self._failed = True
            raise RuntimeError(f'hardware argmax returned an invalid token ID: {token}')
        return token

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
        return info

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

    def load(self, engine, *, verify_readback=False):
        """Upload parameters/state once, optionally verifying every DMA byte.

        Readback also covers each request header before its decoder launch.
        It verifies transferred data, not numerical computation. Header readback
        requested by this option is included in per-token latency.
        """
        self.check_hardware(engine)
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
            engine.execute(self.manifest['entrypoint'], timeout=timeout, max_cycles=max_cycles)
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
            raise


def load_bundle(directory):
    """Verify a complete bundle without opening a hardware device."""
    directory = Path(directory)
    manifest = json.loads((directory / 'bundle.json').read_text())
    version = manifest.get('format_version')
    if (manifest.get('format') != FORMAT or type(version) is not int or version not in (3, FORMAT_VERSION)
            or manifest.get('vector_size') != 128):
        raise ValueError('unsupported host decoder bundle format/geometry; recompile the bundle')
    if ((version == 3 and manifest.get('output_mode', 'logits') != 'logits') or
            (version == FORMAT_VERSION and manifest.get('output_mode') not in ('argmax', 'logits'))):
        raise ValueError('unsupported decoder output mode')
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
    return Bundle(directory, manifest, model, program)
