"""Stream PrismML PQ2_0 GGUF weights into Andromeda's 128-lane INT2 layout.

Requires NumPy, but neither PyTorch nor accelerator access. Matrix dimensions in
the manifest are [output rows, input columns]; codes and scales are row-major.
FP16 scales and FP32 norms are rounded to BF16 using round-to-nearest-even.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np


VECTOR_SIZE = 128
ALIGNMENT = 256
PQ2_0 = 142
F32 = 0
BLOCK_BYTES = 34
CHUNK_BLOCKS = 32768
MODEL_DIR = Path(__file__).resolve().parent
PINNED_1_7B = {
    "repo": "prism-ml/Ternary-Bonsai-1.7B-gguf",
    "revision": "983b5dec2ff16aab79990711ba0f828a499a7e6a",
    "filename": "Ternary-Bonsai-1.7B-PQ2_0.gguf",
    "sha256": "de68ba48a8dacb21979915991e7741b917869d71410a370df951c0c3a237ae50",
    "size": 463290464,
}
# Deterministic native INT2/BF16 payload produced from the pinned GGUF above.
PINNED_NATIVE_SHA256 = "3455d42a0b2d2a5632abc883ec86dee799dc2a715d0737b91f42380901b8bb32"
PINNED_TOKENIZER_1_7B = {
    "repo": "prism-ml/Ternary-Bonsai-1.7B-unpacked",
    "revision": "3aca840085293d026ce6f6b80fafdae937fd2eeb",
}
PINNED_8B = {
    "repo": "prism-ml/Ternary-Bonsai-8B-gguf",
    "revision": "c2aefbeb4b24469cd11579c3384b990404c17a30",
    "filename": "Ternary-Bonsai-8B-PQ2_0.gguf",
    "sha256": "1376f942aa90e60f7b570c1d81b3916fea1315ff85aa1c4d19006af68fb4b922",
    "size": 2182184672,
}
PINNED_NATIVE_SHA256_8B = "97dd0f9bc3c1ae0ec9d61e778ff93dd2ce9b7b7afb656a3f85bb2dc3b6f7d5ba"
PINNED_TOKENIZER_8B = {
    "repo": "prism-ml/Ternary-Bonsai-8B-unpacked",
    "revision": "ac20f03fc62e872399218b659c8e949dfca05769",
}
MODEL_SPECS = {
    "1.7b": {"source": PINNED_1_7B, "tokenizer": PINNED_TOKENIZER_1_7B},
    "8b": {"source": PINNED_8B, "tokenizer": PINNED_TOKENIZER_8B},
}


def model_spec(model_size="1.7b"):
    """Return the pinned native ternary source and tokenizer for one model."""
    try:
        return MODEL_SPECS[model_size]
    except (KeyError, TypeError):
        raise ValueError(f"Unsupported Bonsai model size: {model_size!r}") from None


def model_directory(model_size="1.7b"):
    """Keep each model's downloads and compiled artifacts in its own folder."""
    model_spec(model_size)
    return MODEL_DIR if model_size == "1.7b" else MODEL_DIR.parent / "bonsai8b"


def _align(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def float32_to_bf16(values) -> np.ndarray:
    """Return little-endian BF16 words; reject nonfinite or overflowing input."""
    values = np.asarray(values, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite floating-point value")
    bits = values.view("<u4")
    rounded = ((bits.astype(np.uint64) + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    if np.any((rounded & 0x7F80) == 0x7F80):
        raise ValueError("Value overflows finite BF16 range")
    return rounded


def bf16_to_float32(words) -> np.ndarray:
    return (np.asarray(words, dtype="<u2").astype("<u4") << 16).view("<f4")


def _code_tables():
    raw = np.arange(256, dtype=np.uint16)
    positive = np.zeros(256, dtype=np.uint8)
    negative = np.zeros(256, dtype=np.uint8)
    invalid = np.zeros(256, dtype=bool)
    for shift in (0, 2, 4, 6):
        code = (raw >> shift) & 3
        invalid |= code == 3
        positive |= np.asarray([3, 0, 1, 0], dtype=np.uint8)[code] << shift
        negative |= np.asarray([1, 0, 3, 0], dtype=np.uint8)[code] << shift
    return positive, negative, invalid


_POSITIVE_CODES, _NEGATIVE_CODES, _INVALID_CODES = _code_tables()


def convert_pq2_blocks(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Convert whole 34-byte PQ2_0 blocks to packed INT2 and BF16 scales."""
    if len(raw) % BLOCK_BYTES:
        raise ValueError("Truncated PQ2_0 block")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
    scales = blocks[:, :2].copy().view("<f2").reshape(-1).astype("<f4")
    codes = blocks[:, 2:]
    if _INVALID_CODES[codes].any():
        raise ValueError("Reserved PQ2_0 code 11 (+2) is not ternary")
    packed = _POSITIVE_CODES[codes]
    negative = np.signbit(scales)
    packed[negative] = _NEGATIVE_CODES[codes[negative]]
    return packed, float32_to_bf16(np.abs(scales))


class GGUFReader:
    """Bounded GGUFv3 metadata reader with on-demand source tensor access.

    ``tensors[name]`` contains ``shape`` (NumPy order), ``gguf_shape``, ``type``,
    absolute file ``offset``, and ``nbytes``. No weight payload is read at init.
    Only the source types supported by the Bonsai importer are accepted.
    """

    _FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
                7: "?", 10: "Q", 11: "q", 12: "d"}
    MAX_HEADER = 64 * 1024 * 1024
    MAX_ARRAY = 2_000_000

    def __init__(self, path):
        self.path = Path(path)
        self.file_size = self.path.stat().st_size
        self.metadata = {}
        self.tensors = {}
        with self.path.open("rb") as self._handle:
            if self._take(4) != b"GGUF" or self._scalar("I") != 3:
                raise ValueError("Expected little-endian GGUF version 3")
            tensor_count, metadata_count = self._scalar("Q"), self._scalar("Q")
            if not 0 < tensor_count <= 10000 or metadata_count > 1024:
                raise ValueError("Unreasonable GGUF tensor/metadata count")
            for _ in range(metadata_count):
                key = self._string()
                if key in self.metadata:
                    raise ValueError(f"Duplicate metadata key: {key}")
                self.metadata[key] = self._value(self._scalar("I"))
            alignment = self.metadata.get("general.alignment", 32)
            if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
                raise ValueError("Invalid GGUF alignment")
            for _ in range(tensor_count):
                name, ndim = self._string(), self._scalar("I")
                if not name or name in self.tensors or ndim not in (1, 2):
                    raise ValueError(f"Duplicate/invalid tensor descriptor: {name}")
                dims = [self._scalar("Q") for _ in range(ndim)]
                typ, offset = self._scalar("I"), self._scalar("Q")
                if any(dim == 0 for dim in dims) or offset % alignment:
                    raise ValueError(f"Invalid shape/alignment: {name}")
                count = math.prod(dims)
                if typ == PQ2_0 and ndim == 2 and dims[0] % VECTOR_SIZE == 0:
                    nbytes = count // VECTOR_SIZE * BLOCK_BYTES
                elif typ == F32 and ndim == 1:
                    nbytes = count * 4
                else:
                    raise ValueError(f"Unsupported tensor type/shape for {name}: type={typ}, shape={dims}")
                self.tensors[name] = {"shape": dims[::-1], "gguf_shape": dims,
                                      "type": typ, "offset": offset, "nbytes": nbytes}
            self.data_offset = _align(self._handle.tell(), alignment)
        end = self.data_offset
        for name, tensor in sorted(self.tensors.items(), key=lambda item: item[1]["offset"]):
            tensor["offset"] += self.data_offset
            offset = tensor["offset"]
            if offset < end or offset + tensor["nbytes"] > self.file_size:
                raise ValueError(f"Overlapping or out-of-bounds tensor: {name}")
            end = offset + tensor["nbytes"]

    def _take(self, length):
        if length < 0 or self._handle.tell() + length > min(self.file_size, self.MAX_HEADER):
            raise ValueError("Truncated or oversized GGUF header")
        result = self._handle.read(length)
        if len(result) != length:
            raise ValueError("Truncated GGUF header")
        return result

    def _scalar(self, fmt):
        return struct.unpack("<" + fmt, self._take(struct.calcsize("<" + fmt)))[0]

    def _string(self):
        return self._take(self._scalar("Q")).decode("utf-8")

    def _value(self, typ):
        if typ in self._FORMATS:
            return self._scalar(self._FORMATS[typ])
        if typ == 8:
            return self._string()
        if typ == 9:
            subtype, count = self._scalar("I"), self._scalar("Q")
            if count > self.MAX_ARRAY or subtype not in (*self._FORMATS, 8):
                raise ValueError("Invalid or oversized metadata array")
            return [self._value(subtype) for _ in range(count)]
        raise ValueError(f"Unsupported GGUF metadata type: {typ}")

    def read_rows(self, name, start=0, stop=None, *, converted_scales=False):
        """Read/dequantize selected matrix rows to float32 (not a full model)."""
        tensor = self.tensors[name]
        if tensor["type"] != PQ2_0:
            raise ValueError("read_rows requires a PQ2_0 matrix")
        rows, cols = tensor["shape"]
        stop = rows if stop is None else stop
        if not 0 <= start <= stop <= rows:
            raise ValueError("Matrix row range out of bounds")
        with self.path.open("rb") as handle:
            handle.seek(tensor["offset"] + start * cols // VECTOR_SIZE * BLOCK_BYTES)
            raw = handle.read((stop - start) * cols // VECTOR_SIZE * BLOCK_BYTES)
        # Reuse the converter's strict code/scale validation.
        packed, bf16 = convert_pq2_blocks(raw)
        blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK_BYTES)
        if converted_scales:
            code = ((packed[:, :, None] >> np.array([0, 2, 4, 6])) & 3).reshape(-1, VECTOR_SIZE)
            values = np.asarray([0, 1, 0, -1], dtype=np.float32)[code]
            scales = bf16_to_float32(bf16)
        else:
            code = ((blocks[:, 2:, None] >> np.array([0, 2, 4, 6])) & 3).reshape(-1, VECTOR_SIZE)
            values = code.astype(np.float32) - 1
            scales = blocks[:, :2].copy().view("<f2").reshape(-1).astype(np.float32)
        return (values * scales[:, None]).reshape(stop - start, cols)

    def read_tensor(self, name, *, converted_scales=False):
        """Read a source tensor; matrices may be large, prefer read_rows."""
        tensor = self.tensors[name]
        if tensor["type"] == PQ2_0:
            return self.read_rows(name, converted_scales=converted_scales)
        with self.path.open("rb") as handle:
            handle.seek(tensor["offset"])
            values = np.frombuffer(handle.read(tensor["nbytes"]), dtype="<f4").copy()
        rounded = float32_to_bf16(values)
        return bf16_to_float32(rounded) if converted_scales else values


def _model_config(reader):
    metadata = reader.metadata
    if metadata.get("general.architecture") != "qwen3":
        raise ValueError("Only Qwen3 Bonsai models are supported")

    def integer(key):
        value = metadata.get("qwen3." + key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid/missing model dimension: {key}")
        return value

    def positive_float(key):
        value = metadata.get("qwen3." + key)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid/missing model parameter: {key}")
        return float(value)

    hidden, intermediate = integer("embedding_length"), integer("feed_forward_length")
    layers, heads = integer("block_count"), integer("attention.head_count")
    kv_heads, head_dim = integer("attention.head_count_kv"), integer("attention.key_length")
    if hidden % VECTOR_SIZE or intermediate % VECTOR_SIZE or head_dim != VECTOR_SIZE:
        raise ValueError("Model requires unsupported vector/head geometry")
    if integer("attention.value_length") != head_dim or heads % kv_heads or layers > 4096:
        raise ValueError("Invalid GQA/head geometry")
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens or any(not isinstance(t, str) for t in tokens):
        raise ValueError("Missing/invalid authoritative tokenizer vocabulary")
    vocab = len(tokens)
    scaling_type = metadata.get("qwen3.rope.scaling.type", "none")
    if scaling_type == "yarn":
        scaling = {"rope_type": "yarn", "factor": positive_float("rope.scaling.factor"),
                   "original_max_position_embeddings": integer("rope.scaling.original_context_length")}
    elif scaling_type in ("none", "linear"):
        scaling = None if scaling_type == "none" else {
            "rope_type": "linear", "factor": positive_float("rope.scaling.factor")}
    else:
        raise ValueError(f"Unsupported RoPE scaling: {scaling_type}")
    config = {
        "hidden_size": hidden, "intermediate_size": intermediate, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": head_dim,
        "vocab_size": vocab, "rms_norm_eps": positive_float("attention.layer_norm_rms_epsilon"),
        "rope_theta": positive_float("rope.freq_base"), "rope_scaling": scaling,
        "tie_word_embeddings": "output.weight" not in reader.tensors,
        "max_position_embeddings": integer("context_length"),
    }
    expected = {"token_embd.weight": [vocab, hidden], "output_norm.weight": [hidden]}
    if not config["tie_word_embeddings"]:
        expected["output.weight"] = [vocab, hidden]
    for layer in range(layers):
        shapes = {
            "attn_q.weight": [heads * head_dim, hidden],
            "attn_k.weight": [kv_heads * head_dim, hidden],
            "attn_v.weight": [kv_heads * head_dim, hidden],
            "attn_output.weight": [hidden, heads * head_dim],
            "ffn_gate.weight": [intermediate, hidden], "ffn_up.weight": [intermediate, hidden],
            "ffn_down.weight": [hidden, intermediate], "attn_norm.weight": [hidden],
            "ffn_norm.weight": [hidden], "attn_q_norm.weight": [head_dim],
            "attn_k_norm.weight": [head_dim],
        }
        expected.update({f"blk.{layer}.{name}": shape for name, shape in shapes.items()})
    if reader.tensors.keys() != expected.keys():
        missing, extra = expected.keys() - reader.tensors.keys(), reader.tensors.keys() - expected.keys()
        raise ValueError(f"Unexpected model tensor inventory: missing={sorted(missing)}, extra={sorted(extra)}")
    for name, shape in expected.items():
        if reader.tensors[name]["shape"] != shape:
            raise ValueError(f"Wrong shape for {name}: expected {shape}, got {reader.tensors[name]['shape']}")
    return config


def convert_model(source_path, output_dir, *, overwrite=False) -> dict:
    """Validate and stream one GGUF into params.bin and manifest.json.

    Existing outputs are preserved unless ``overwrite=True``. Replacements are
    fully converted in a private staging directory before publishing; a failed
    conversion leaves previous files intact. Source provenance is pinned only
    when the file hash matches the known official artifact.
    """
    source_path, output_dir = Path(source_path), Path(output_dir)
    if overwrite:
        if output_dir.is_symlink() or (output_dir.exists() and not output_dir.is_dir()):
            raise ValueError(f'converted destination must be a directory: {output_dir}')
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.{output_dir.name}-convert-', dir=output_dir.parent) as temporary:
            staged = Path(temporary)
            manifest = convert_model(source_path, staged)
            _publish_conversion(staged, output_dir)
        return manifest
    reader = GGUFReader(source_path)
    config = _model_config(reader)
    digest = _sha256(source_path)
    source = {"repo": None, "revision": None, "filename": source_path.name, "sha256": digest}
    specification = next((spec for spec in MODEL_SPECS.values()
                          if digest == spec["source"]["sha256"]), None)
    if specification is not None:
        source.update({key: specification["source"][key] for key in source})
    tensors, cursor = {}, 0
    for name, tensor in reader.tensors.items():
        shape = tensor["shape"]
        cursor = _align(cursor)
        entry = {"shape": shape, "data_offset": cursor}
        if tensor["type"] == PQ2_0:
            rows, cols = shape
            padded = _align(rows, VECTOR_SIZE)
            entry.update(dtype="int2", padded_shape=[padded, cols], data_bytes=padded * cols // 4)
            entry["scale_offset"] = _align(cursor + entry["data_bytes"])
            entry["scale_bytes"] = padded * cols // VECTOR_SIZE * 2
            cursor = entry["scale_offset"] + entry["scale_bytes"]
        else:
            entry.update(dtype="bf16", padded_shape=shape, data_bytes=shape[0] * 2,
                         scale_offset=None, scale_bytes=0)
            cursor += entry["data_bytes"]
        tensors[name] = entry
    if config["tie_word_embeddings"]:
        tensors["output.weight"] = dict(tensors["token_embd.weight"], alias_of="token_embd.weight")
    manifest = {"format_version": 1, "vector_size": VECTOR_SIZE, "config": config,
                "tensors": tensors, "weights_bytes": _align(cursor), "source": source,
                "tokenizer": {key: value for key, value in reader.metadata.items() if key.startswith("tokenizer.")},
                "scale_rounding": "nearest_even", "alignment": ALIGNMENT}
    if specification is not None:
        manifest["tokenizer_source"] = dict(specification["tokenizer"])
    # Validate metadata JSON before creating output files (NaN is not JSON).
    json.dumps(manifest, ensure_ascii=False, allow_nan=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    params_path, manifest_path = output_dir / "params.bin", output_dir / "manifest.json"
    if params_path.exists() or manifest_path.exists():
        raise FileExistsError(f"Converted model already exists in {output_dir}")
    temporary = []
    published_params = False
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=output_dir, prefix=".params-", delete=False) as dst:
            temporary.append(Path(dst.name))
            dst.truncate(manifest["weights_bytes"])
            with source_path.open("rb") as src:
                for name, tensor in reader.tensors.items():
                    entry = tensors[name]
                    src.seek(tensor["offset"])
                    if tensor["type"] == F32:
                        raw = src.read(tensor["nbytes"])
                        if len(raw) != tensor["nbytes"]:
                            raise ValueError(f"Truncated tensor: {name}")
                        dst.seek(entry["data_offset"])
                        dst.write(float32_to_bf16(np.frombuffer(raw, dtype="<f4")).tobytes())
                        continue
                    blocks = math.prod(tensor["shape"]) // VECTOR_SIZE
                    for first in range(0, blocks, CHUNK_BLOCKS):
                        take = min(CHUNK_BLOCKS, blocks - first)
                        raw = src.read(take * BLOCK_BYTES)
                        if len(raw) != take * BLOCK_BYTES:
                            raise ValueError(f"Truncated tensor: {name}")
                        try:
                            packed, scales = convert_pq2_blocks(raw)
                        except ValueError as error:
                            raise ValueError(f"{name}, blocks {first}:{first + take}: {error}") from error
                        dst.seek(entry["data_offset"] + first * 32)
                        dst.write(packed.tobytes())
                        dst.seek(entry["scale_offset"] + first * 2)
                        dst.write(scales.tobytes())
                    padding_blocks = entry["scale_bytes"] // 2 - blocks
                    dst.seek(entry["scale_offset"] + blocks * 2)
                    dst.write(np.full(padding_blocks, 0x3F80, dtype="<u2").tobytes())
            dst.flush()
            os.fsync(dst.fileno())
        # Conversion writes codes and scales into separate contiguous ranges.
        # Hash the completed file as a stream, including alignment and row padding.
        manifest["params_sha256"] = _sha256(temporary[0])
        manifest_json = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir,
                                         prefix=".manifest-", delete=False) as meta:
            temporary.append(Path(meta.name))
            meta.write(manifest_json)
            meta.flush()
            os.fsync(meta.fileno())
        os.replace(temporary[0], params_path)
        published_params = True
        os.replace(temporary[1], manifest_path)
    except BaseException:
        if published_params:
            params_path.unlink(missing_ok=True)
        raise
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)
    return manifest


def _publish_conversion(staged, output):
    names = ('params.bin', 'manifest.json')
    for name in names:
        if (output / name).is_dir():
            raise IsADirectoryError(f'refusing to replace a directory: {output / name}')
    output.mkdir(parents=True, exist_ok=True)
    previous = staged / 'previous'
    previous.mkdir()
    saved, published = [], []
    try:
        for name in names:
            destination = output / name
            if destination.exists() or destination.is_symlink():
                os.replace(destination, previous / name)
                saved.append(name)
            os.replace(staged / name, destination)
            published.append(name)
    except BaseException:
        for name in reversed(published):
            (output / name).unlink()
        for name in reversed(saved):
            os.replace(previous / name, output / name)
        raise


def load_manifest(output_dir) -> dict:
    """Load a complete artifact and verify its version, geometry, and bounds."""
    directory = Path(output_dir)
    with (directory / "manifest.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format_version") != 1 or manifest.get("vector_size") != VECTOR_SIZE:
        raise ValueError("Unsupported manifest version/vector size")
    size = (directory / "params.bin").stat().st_size
    if manifest.get("weights_bytes") != size:
        raise ValueError("params.bin size disagrees with manifest")
    occupied = []
    for name, entry in manifest["tensors"].items():
        shape, padded = entry["shape"], entry["padded_shape"]
        if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"Invalid manifest shape: {name}")
        if entry["dtype"] == "int2":
            if (len(shape) != 2 or shape[1] % VECTOR_SIZE
                    or padded != [_align(shape[0], VECTOR_SIZE), shape[1]]
                    or entry["data_bytes"] != math.prod(padded) // 4
                    or entry["scale_bytes"] != math.prod(padded) // VECTOR_SIZE * 2):
                raise ValueError(f"Invalid INT2 manifest layout: {name}")
        elif entry["dtype"] == "bf16":
            if (len(shape) != 1 or padded != shape or entry["data_bytes"] != shape[0] * 2
                    or entry["scale_offset"] is not None or entry["scale_bytes"] != 0):
                raise ValueError(f"Invalid BF16 manifest layout: {name}")
        else:
            raise ValueError(f"Invalid manifest dtype: {name}")
        alias = entry.get("alias_of")
        if alias is not None:
            if alias not in manifest["tensors"] or alias == name or {
                key: value for key, value in entry.items() if key != "alias_of"
            } != manifest["tensors"][alias]:
                raise ValueError(f"Invalid tensor alias: {name}")
        for offset_key, size_key in (("data_offset", "data_bytes"), ("scale_offset", "scale_bytes")):
            offset, count = entry[offset_key], entry[size_key]
            if offset is None and count == 0:
                continue
            if (type(offset) is not int or type(count) is not int or offset < 0 or count < 0
                    or offset % ALIGNMENT or offset + count > size):
                raise ValueError(f"Out-of-bounds/misaligned manifest tensor: {name}")
            if alias is None:
                occupied.append((offset, offset + count, name))
    last_end = 0
    for offset, end, name in sorted(occupied):
        if offset < last_end:
            raise ValueError(f"Overlapping manifest tensor: {name}")
        last_end = end
    return manifest


def verify_parameters(directory, manifest=None):
    """Verify converted parameter contents before packaging a new executable.

    Official models have pinned native payload hashes. Custom models may
    provide ``params_sha256`` in their manifest; otherwise they have no content
    hash to check. Existing runtime bundles have their own payload checksums.
    """
    directory = Path(directory)
    if manifest is None:
        manifest = load_manifest(directory)
    source_hash = manifest.get('source', {}).get('sha256')
    official_hashes = {PINNED_1_7B['sha256']: PINNED_NATIVE_SHA256,
                       PINNED_8B['sha256']: PINNED_NATIVE_SHA256_8B}
    expected = official_hashes.get(source_hash, manifest.get('params_sha256'))
    if expected is None:
        return None
    actual = _sha256(directory / 'params.bin')
    if actual != expected:
        raise ValueError(f'Converted params.bin SHA256 mismatch in {directory}; '
                         'reconvert the source model before compiling')
    return actual


# Hugging Face downloads: retry transient failures (gateway timeouts, rate
# limits, dropped connections) with a growing wait; a size or hash mismatch
# is not retried.
DOWNLOAD_ATTEMPTS = 6
DOWNLOAD_FIRST_WAIT_S = 30
DOWNLOAD_MAX_WAIT_S = 300
_RETRY_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


def is_transient_download_error(error) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in _RETRY_HTTP_CODES
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def retry_download(fetch, what, *, attempts=None, first_wait=None, max_wait=None,
                   transient=is_transient_download_error, sleep=time.sleep):
    """Call fetch() until it succeeds, waiting between attempts after a transient error."""
    attempts = DOWNLOAD_ATTEMPTS if attempts is None else attempts
    wait = DOWNLOAD_FIRST_WAIT_S if first_wait is None else first_wait
    max_wait = DOWNLOAD_MAX_WAIT_S if max_wait is None else max_wait
    for attempt in range(1, attempts + 1):
        try:
            return fetch()
        except Exception as error:  # noqa: BLE001 - re-raised unless transient
            if attempt == attempts or not transient(error):
                raise
            print(f"{what}: attempt {attempt}/{attempts} failed ({error}); retrying in {wait:.0f} s",
                  file=sys.stderr, flush=True)
            sleep(wait)
            wait = min(wait * 2, max_wait)


def download_model(cache_dir=None, model_size="1.7b") -> Path:
    """Download and hash-check an official 128-element PQ2_0 artifact."""
    source = model_spec(model_size)["source"]
    cache = Path(cache_dir) if cache_dir is not None else model_directory(model_size) / 'source'
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / source["filename"]
    if destination.exists():
        if destination.stat().st_size != source["size"] or _sha256(destination) != source["sha256"]:
            raise ValueError(f"Cached artifact has an incorrect size/hash: {destination}")
        return destination
    url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{source['filename']}"
    return retry_download(lambda: _fetch_pinned(url, source, cache, destination), f"download {source['filename']}")


def _fetch_pinned(url, source, cache, destination) -> Path:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=cache, prefix=".download-", delete=False) as out:
            temporary = Path(out.name)
            digest, count = hashlib.sha256(), 0
            with urllib.request.urlopen(url, timeout=60) as response:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    count += len(chunk)
                    if count > source["size"]:
                        raise ValueError("Downloaded artifact exceeds its pinned size")
                    digest.update(chunk)
                    out.write(chunk)
            if count != source["size"] or digest.hexdigest() != source["sha256"]:
                raise ValueError("Downloaded artifact does not match its pinned size/SHA256")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf", type=Path)
    source.add_argument("--download", choices=tuple(MODEL_SPECS), help="Download pinned official PQ2_0")
    parser.add_argument("--cache-dir", type=Path, help="Defaults to the selected model's source folder")
    parser.add_argument("--output", type=Path, help="Defaults to the selected model's converted folder")
    args = parser.parse_args()
    if args.output is None:
        args.output = model_directory(args.download or "1.7b") / 'converted'
    path = args.gguf if args.gguf else download_model(args.cache_dir, model_size=args.download)
    manifest = convert_model(path, args.output)
    print(json.dumps({"output": str(args.output.resolve()), "weights_bytes": manifest["weights_bytes"],
                      "source": manifest["source"], "config": manifest["config"]}, indent=2))


if __name__ == "__main__":
    main()
