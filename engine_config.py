"""Host geometry; this must match the bitstream's MAX_N parameter.

HW_INFO bit 20 reports MAX_N (0=64, 1=128). The default is 64 lanes;
ANDROMEDA_INT2=1 selects 128. ANDROMEDA_VECTOR_SIZE remains a compatibility
override when it does not contradict an explicit mode setting.
"""

import os

if __package__:
    from .andromeda_hw_info import INT2_VECTOR_SIZE, LEGACY_VECTOR_SIZE
else:
    from andromeda_hw_info import INT2_VECTOR_SIZE, LEGACY_VECTOR_SIZE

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
URAM_ROWS = 4096
URAM_BANK_BYTES = URAM_ROWS * UE_ROW_BYTES
URAM_B_BASE = URAM_BANK_BYTES


def configure_uram_rows(rows: int) -> None:
    """Configure the physical row count of each activation-RAM bank."""
    global URAM_ROWS, URAM_BANK_BYTES, URAM_B_BASE
    if rows not in (2048, 4096):
        raise ValueError(f"Unsupported activation-RAM depth: {rows} rows")
    URAM_ROWS = rows
    URAM_BANK_BYTES = rows * UE_ROW_BYTES
    URAM_B_BASE = URAM_BANK_BYTES
