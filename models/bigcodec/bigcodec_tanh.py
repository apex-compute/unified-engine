"""Compensated BF16 Padé tanh with a BF16 high and low part per value.

The native arithmetic rounds through BF19 before BF16 writeback. Product
residuals and an approximate TwoSum retain the smaller terms across Horner
evaluation and one reciprocal Newton correction. This is finite arithmetic
for LSTM arguments clamped to [-4,4], not a general IEEE double-double API.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from bigcodec_lstm import (_arithmetic_slot_bytes, _arithmetic_tiles, _operand_mirror,
                           _binary_a, _identity_sram, _two_product_sram, _two_sum_sram, udc)


_NUMERATOR = (1 / 135135, 378 / 135135, 17325 / 135135, 1.)
_DENOMINATOR = (28 / 135135, 3150 / 135135, 62370 / 135135, 1.)


class PairedWorkspace:
    """Bank-A vectors shared by the compensated sigmoid, tanh and cell kernels."""

    def __init__(self, slot_bytes):
        slots = [0x10000 + i * slot_bytes for i in range(32)]
        self.zero = slots[31]
        self.x = (slots[0], self.zero)
        (self.square, self.num, self.den, self.coeff, self.inverse, self.product,
         self.negative, self.error, self.result) = (tuple(slots[i:i + 2]) for i in range(1, 19, 2))
        self.hi, self.lo, self.cross_a, self.cross_b, self.correction = slots[19:24]


@lru_cache(maxsize=3)
def _workspace_for(slot_bytes):
    return PairedWorkspace(slot_bytes)


def workspace():
    return _workspace_for(_arithmetic_slot_bytes())


def _constant_pair(engine, value, output, count):
    w = workspace()
    value = torch.tensor(value, dtype=torch.float32)
    high = value.bfloat16().float()
    low = (value - high).bfloat16().float()
    for scalar, address in zip((high, low), output):
        engine.broadcast_add(float(scalar), w.zero, address, count)


def _add_pair(engine, left, right, output, count):
    """Allow output to alias either input pair; common work is disjoint."""
    w = workspace()
    _two_sum_sram(engine, left[0], right[0], w.hi, w.lo, count)
    _binary_a(engine, "add", left[1], right[1], w.correction, count)
    _binary_a(engine, "add", w.correction, w.lo, w.correction, count)
    _two_sum_sram(engine, w.hi, w.correction, output[0], output[1], count)


def _multiply_pair(engine, left, right, output, count):
    w = workspace()
    _two_product_sram(engine, left[0], right[0], w.hi, w.lo, count)
    _binary_a(engine, "mul", left[0], right[1], w.cross_a, count)
    _binary_a(engine, "mul", left[1], right[0], w.cross_b, count)
    _binary_a(engine, "add", w.cross_a, w.cross_b, w.correction, count)
    _binary_a(engine, "add", w.correction, w.lo, w.correction, count)
    _two_sum_sram(engine, w.hi, w.correction, output[0], output[1], count)


def _polynomial(engine, coefficients, output, count):
    w = workspace()
    _constant_pair(engine, coefficients[0], output, count)
    for coefficient in coefficients[1:]:
        _multiply_pair(engine, output, w.square, output, count)
        _constant_pair(engine, coefficient, w.coeff, count)
        _add_pair(engine, output, w.coeff, output, count)


def compensated_tanh_sram(engine, source, output, count, *, identity=0x80000):
    """Emit tanh for 64..4096 pad64 values in low URAM_A, allowing aliasing.

    The paired workspace starts at A0x10000 and uses a mirror in bank B.
    Gate and cell vectors below A0x10000 remain live across tiles. The
    identity matrix stays resident throughout the operation.
    """
    if not isinstance(count, int) or count <= 0 or count > 4096 or count % 64:
        raise ValueError("Compensated tanh requires 64..4096 pad64 elements")
    if any(not isinstance(address, int) or address < 0 or address % 128
           or address + count * 2 > 0x10000 for address in (source, output)):
        raise ValueError("Compensated tanh input/output must be aligned below A0x10000")
    if (not isinstance(identity, int) or identity % 128 or identity < 0x80000
            or identity + 64 * 64 * 2 > _operand_mirror()):
        raise ValueError("Compensated tanh identity must fit in B below the operand mirror")

    if count * 2 > _arithmetic_slot_bytes():
        for offset, take in _arithmetic_tiles(count, reverse=source < output < source + count * 2):
            compensated_tanh_sram(engine, source + offset, output + offset, take, identity=identity)
        return
    w = workspace()
    # Clamp before populating polynomial vectors: the wide clamp uses A0x20000.
    _identity_sram(engine, source, w.x[0], count, identity, udc.LALU_MODE.CLAMP,
                   lower=-4., upper=4.)
    engine.broadcast_mul(0., w.x[0], w.zero, count)
    _two_product_sram(engine, w.x[0], w.x[0], w.square[0], w.square[1], count)
    _polynomial(engine, _NUMERATOR, w.num, count)
    _polynomial(engine, _DENOMINATOR, w.den, count)

    # y <- y + y*(1 - denominator*y), retaining denominator/product residuals.
    _identity_sram(engine, w.den[0], w.inverse[0], count, identity,
                   udc.LALU_MODE.MODE_RECIP)
    engine.broadcast_mul(0., w.zero, w.inverse[1], count)
    _multiply_pair(engine, w.den, w.inverse, w.product, count)
    for source_part, negative_part in zip(w.product, w.negative):
        engine.broadcast_mul(-1., source_part, negative_part, count)
    _constant_pair(engine, 1., w.coeff, count)
    _add_pair(engine, w.coeff, w.negative, w.error, count)
    _binary_a(engine, "add", w.error[0], w.error[1], w.result[0], count)
    _binary_a(engine, "mul", w.inverse[0], w.result[0], w.result[0], count)
    engine.broadcast_mul(0., w.zero, w.result[1], count)
    _add_pair(engine, w.inverse, w.result, w.inverse, count)

    _multiply_pair(engine, w.num, w.inverse, w.product, count)
    _multiply_pair(engine, w.product, w.x, w.result, count)
    _binary_a(engine, "add", w.result[0], w.result[1], output, count)
    _identity_sram(engine, output, output, count, identity, udc.LALU_MODE.CLAMP,
                   lower=-1., upper=1.)
