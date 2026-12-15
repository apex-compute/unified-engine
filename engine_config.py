"""Host geometry; this must match the bitstream's MAX_N parameter.

HW_INFO bit 20 reports MAX_N (0=64, 1=128). The default is 64 lanes;
ANDROMEDA_INT2=1 selects 128. ANDROMEDA_VECTOR_SIZE remains a compatibility
override when it does not contradict an explicit mode setting.
"""

import os

if __package__:
    from .andromeda_hw_info import INT2_VECTOR_SIZE, LEGACY_VECTOR_SIZE, SRAM_SIZES
else:
    from andromeda_hw_info import INT2_VECTOR_SIZE, LEGACY_VECTOR_SIZE, SRAM_SIZES

_int2 = os.environ.get("ANDROMEDA_INT2")
if _int2 not in (None, "0", "1"):
    raise ValueError("ANDROMEDA_INT2 must be 0 or 1")
_default_size = INT2_VECTOR_SIZE if _int2 == "1" else LEGACY_VECTOR_SIZE
UE_VECTOR_SIZE = int(os.environ.get("ANDROMEDA_VECTOR_SIZE", _default_size))
if UE_VECTOR_SIZE not in (LEGACY_VECTOR_SIZE, INT2_VECTOR_SIZE):
    raise ValueError("ANDROMEDA_VECTOR_SIZE must be 64 or 128")
if _int2 is not None and UE_VECTOR_SIZE != _default_size:
    raise ValueError("ANDROMEDA_VECTOR_SIZE contradicts the explicit ANDROMEDA_INT2 setting")
UE_VECTOR_SHIFT = UE_VECTOR_SIZE.bit_length() - 1
UE_ROW_BYTES = UE_VECTOR_SIZE * 2
UE_ROW_BYTE_SHIFT = UE_VECTOR_SHIFT + 1
# The host address map reserves URAM_HW_ROWS rows for each bank. The usable
# depth may be smaller on a half-size bitstream or when emulating one.
URAM_HW_ROWS = 4096
URAM_ROWS = URAM_HW_ROWS
URAM_BANK_BYTES = URAM_ROWS * UE_ROW_BYTES
URAM_B_BASE = URAM_HW_ROWS * UE_ROW_BYTES


def active_sram_size_code() -> int:
    """SRAM reduction currently used by the instruction compiler."""
    return (URAM_HW_ROWS // URAM_ROWS).bit_length() - 1


def requested_sram_size_code() -> int:
    """Offline compilation size or a software limit for a hardware run."""
    legacy_half = os.environ.get("half_uram_size", "").strip().lower() in ("1", "true", "yes", "on")
    size = os.environ.get("ANDROMEDA_SRAM_SIZE", "half" if legacy_half else "full").lower()
    if size not in SRAM_SIZES:
        raise ValueError(f"ANDROMEDA_SRAM_SIZE must be full, half, or quarter, got {size!r}")
    return SRAM_SIZES.index(size)


def configure_uram_rows(rows: int, hw_rows: int = None) -> None:
    """Configure usable rows and the board's bank address stride in rows.

    ``hw_rows`` defaults to ``rows``. A smaller ``rows`` (half_uram_size) only
    shrinks what the driver uses; bank B stays at the physical bank boundary.
    """
    global URAM_HW_ROWS, URAM_ROWS, URAM_BANK_BYTES, URAM_B_BASE
    hw_rows = rows if hw_rows is None else hw_rows
    if hw_rows not in (2048, 4096):
        raise ValueError(f"Unsupported activation-RAM depth: {hw_rows} rows")
    if rows not in (hw_rows, hw_rows // 2, hw_rows // 4):
        raise ValueError(f"Usable URAM depth {rows} is incompatible with a {hw_rows}-row address map")
    URAM_HW_ROWS = hw_rows
    URAM_ROWS = rows
    URAM_BANK_BYTES = rows * UE_ROW_BYTES
    URAM_B_BASE = hw_rows * UE_ROW_BYTES
