"""Activation-SRAM layout helpers for unified-engine model code.

The engine's two activation banks (URAM_A, URAM_B) can be built full, half or
quarter depth (andromeda HW_INFO reports it; user_dma_core reads it and sets
URAM_ROWS / URAM_BANK_BYTES at runtime). Bank B always starts at the physical
boundary URAM_B_BASE (0x80000 with 64 lanes); only the usable size shrinks.

Model code used to hard-code a full-depth layout (scratch at 0x10000, 0x20000,
0x40000 in bank A, 0xC0000 in bank B, 131072-element chunks, ...). Use these
helpers instead:

* ``sram(addr)`` maps an address written for the full-depth layout onto the
  live bank by scaling its offset inside its bank (bank A: offset from 0;
  bank B: offset from URAM_B_BASE) by URAM_ROWS / URAM_HW_ROWS. On a full bank
  the result is ``addr`` itself, so full-depth programs stay byte-identical.
  The result is rounded down to a whole row. Pass ``nbytes`` to check that the
  region still fits the live bank.
* ``bank_bytes()``, ``bank_rows()``, ``bank_elements()`` and
  ``near_full_elements()`` give the live capacity for chunk planning.
* ``scaled(n)`` scales a full-depth count (rows, elements, bytes) the same way,
  for chunk sizes that were written as fractions of a full bank.

Everything reads user_dma_core at call time, so it follows HW_INFO and the
ANDROMEDA_SRAM_SIZE / half_uram_size software limits.
"""
import user_dma_core as _udc


def _cfg():
    return _udc.engine_config


def hw_rows() -> int:
    """Rows the address map reserves per bank (4096 for 64 or 128 lanes)."""
    return _cfg().URAM_HW_ROWS


def bank_rows() -> int:
    """Usable rows per bank on this board (4096, 2048 or 1024)."""
    return _udc.URAM_ROWS


def row_bytes() -> int:
    return _cfg().UE_ROW_BYTES


def bank_bytes() -> int:
    """Usable bytes per bank."""
    return _udc.URAM_BANK_BYTES


def bank_elements() -> int:
    """Usable bf16 elements per bank."""
    return _udc.URAM_FULL_ELEMENTS


def near_full_elements() -> int:
    """bf16 elements that fit one bank minus its last row (the drivers' usual cap)."""
    return _udc.URAM_NEAR_FULL_ELEMENTS


def b_base() -> int:
    """Byte address of bank B (the physical boundary; does not move)."""
    return _udc.URAM_B_BASE


def scale() -> tuple:
    """(numerator, denominator) of the live depth against the full depth."""
    return bank_rows(), hw_rows()


def scaled(n: int) -> int:
    """Scale a full-depth count (rows, elements or bytes) to the live depth (floor)."""
    num, den = scale()
    return n * num // den


def is_reduced() -> bool:
    return bank_rows() < hw_rows()


def sram(addr: int, nbytes: int = 0) -> int:
    """Map a full-depth-layout SRAM byte address onto the live bank.

    Bank A addresses are offsets from 0, bank B addresses are offsets from
    URAM_B_BASE; each offset is scaled by bank_rows()/hw_rows() and rounded
    down to a row. With ``nbytes`` the region [result, result + nbytes) must
    end inside the live bank, else ValueError (an overlap with a neighbouring
    region is not checked: callers keep their full-depth ordering).
    """
    base = b_base()
    if not 0 <= addr < 2 * base:
        raise ValueError(f"SRAM address {addr:#x} is outside both banks")
    bank_start = base if addr >= base else 0
    rb = row_bytes()
    off = scaled(addr - bank_start) // rb * rb
    out = bank_start + off
    if nbytes and off + nbytes > bank_bytes():
        bank = "B" if bank_start else "A"
        raise ValueError(
            f"SRAM region {addr:#x}+{nbytes} B (live {out:#x}) does not fit URAM_{bank}: "
            f"{bank_bytes():#x} usable bytes ({bank_rows()} rows)")
    return out


def sram_row(row: int) -> int:
    """Map a full-depth absolute row number (instruction row field) onto the live bank."""
    return scaled(row)


def fits(nbytes: int, start: int = 0) -> bool:
    """Whether [start, start + nbytes) fits one live bank (start is an in-bank offset)."""
    return start + nbytes <= bank_bytes()
