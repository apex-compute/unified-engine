"""Load-time conversion of MLX rows and the normalized Hadamard transform."""
import numpy as np
import torch


# Each little-endian MLX field stores w + 1. The native INT2 datapath
# expects the low two bits of w, with one positive BF16 scale per 128 weights.
source = np.arange(256, dtype=np.uint16)
_INT2 = np.zeros(256, dtype=np.uint8)
_INVALID = np.zeros(256, dtype=bool)
for shift in (0, 2, 4, 6):
    code = (source >> shift) & 3
    _INVALID |= code == 3
    _INT2 |= (((code - 1) & 3) << shift).astype(np.uint8)


def pack_rows(weights, path, rows, columns=None):
    key = "language_model." + path
    words = weights.get_slice(key + ".weight")[rows].numpy()
    scale = weights.get_slice(key + ".scales")[rows]
    bias = weights.get_slice(key + ".biases")[rows]
    if columns is not None:
        words = words[:, columns.start // 16:columns.stop // 16]
        scale = scale[:, columns.start // 128:columns.stop // 128]
        bias = bias[:, columns.start // 128:columns.stop // 128]
    if (words.dtype != np.uint32 or scale.shape != (len(words), words.shape[1] // 8)
            or not torch.equal(-scale, bias) or not torch.isfinite(scale).all() or (scale < 0).any()):
        raise ValueError(f"Unexpected ternary packing or affine parameters in {path}")
    raw = words.view(np.uint8)
    if _INVALID[raw].any():
        raise ValueError(f"Non-ternary weight code in {path}")
    return torch.from_numpy(_INT2[raw]), scale.bfloat16()


def hadamard():
    """Sylvester matrix in native INT2, with the normalization in its scales."""
    h = torch.ones((1, 1), dtype=torch.int8)
    for _ in range(10):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    fields = (h.view(1024, 256, 4).byte() & 3) << torch.tensor([0, 2, 4, 6], dtype=torch.uint8)
    return fields.sum(-1).byte(), torch.full((1024, 8), 1 / 32, dtype=torch.bfloat16)
