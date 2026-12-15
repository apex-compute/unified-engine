"""Select a fixed deployment's lane ABI before importing shared engine code."""

from __future__ import annotations

import importlib
import os
import sys

if __package__ == "pcie_utils.models":
    from ..andromeda_hw_info import LEGACY_VECTOR_SIZE
else:
    from andromeda_hw_info import LEGACY_VECTOR_SIZE


def fixed_64_lane_driver(*, model: str = "Non-Bonsai model"):
    """Load a fixed deployment ABI without changing already loaded geometry.

    Non-Bonsai models retain their established 64-lane deployment ABI.
    The driver defaults to that geometry; mixed-width use in one
    Python process requires separate processes, not patching imported globals.
    """
    message = (
        f"{model} deployments require 64 lanes. "
        "Use a fresh process with ANDROMEDA_INT2 unset, ANDROMEDA_VECTOR_SIZE=64, "
        "and a 64-lane FPGA; "
        "128-lane compilation and execution are not supported by these models."
    )
    selected = os.environ.get("ANDROMEDA_VECTOR_SIZE")
    if os.environ.get("ANDROMEDA_INT2", "0") != "0" or selected not in (None, str(LEGACY_VECTOR_SIZE)):
        raise RuntimeError(message)
    for base in ("engine_config", "user_dma_core", "quant_lib", "nn_lib"):
        for name in (base, "pcie_utils." + base):
            module = sys.modules.get(name)
            if module is not None and getattr(module, "UE_VECTOR_SIZE", LEGACY_VECTOR_SIZE) != LEGACY_VECTOR_SIZE:
                raise RuntimeError(message + f" {name} already uses another geometry.")
    driver = importlib.import_module("user_dma_core")
    if driver.UE_VECTOR_SIZE != LEGACY_VECTOR_SIZE or driver.UE_ROW_BYTES != 2 * LEGACY_VECTOR_SIZE:
        raise RuntimeError(message)
    return driver


def validate_64_lane_artifact(hardware: dict, *, model: str,
                              error_type: type[Exception] = RuntimeError) -> None:
    """Legacy formats without a lane field were exclusively compiled for 64."""
    lanes = hardware.get("vector_size", LEGACY_VECTOR_SIZE)
    if type(lanes) is not int or lanes != LEGACY_VECTOR_SIZE:
        raise error_type(f"{model} bin must target 64 lanes, got {lanes!r}")


def validate_activation_bank_rows(hardware: dict, live_rows: int, *, model: str) -> None:
    """Programs predating the depth field used the full 4096-row address space."""
    compiled_rows = hardware.get("activation_bank_rows", 4096)
    if type(compiled_rows) is not int or compiled_rows != live_rows:
        raise RuntimeError(f"{model} program targets {compiled_rows} activation SRAM rows per bank. "
                           f"Recompile for the device's {live_rows} rows.")
