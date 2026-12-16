"""Encoding helpers for the Andromeda 0x00A0 hardware-info register."""

from dataclasses import dataclass


UE_HW_INFO_ADDR = 0x000000A0
MAX_FREQUENCY_MHZ_Q8 = 0xFFFFF
LEGACY_VECTOR_SIZE = 64
INT2_VECTOR_SIZE = 128
SRAM_SIZES = ("full", "half", "quarter")


@dataclass(frozen=True)
class HardwareInfo:
    raw: int
    queue_mode: bool
    axi_data_width_bits: int
    dram_size_code: int
    dram_size_gb: int
    core_count: int
    vector_size: int
    sram_size_code: int
    frequency_mhz_q8: int
    frequency_mhz: float
    frequency_hz: float


def format_hardware_info(info: HardwareInfo) -> str:
    """Format fields decoded from one HW_INFO register read."""
    return (
        f"HW_INFO[0x{UE_HW_INFO_ADDR:04x}]=0x{info.raw:08x}: "
        f"queue={int(info.queue_mode)}, "
        f"AXI={info.axi_data_width_bits} bits, "
        f"DRAM={info.dram_size_gb} GiB, "
        f"cores={info.core_count}, "
        f"lanes={info.vector_size}, "
        f"sram={SRAM_SIZES[info.sram_size_code]}, "
        f"clock_q8=0x{info.frequency_mhz_q8:06x}, "
        f"clock={info.frequency_mhz:.6f} MHz, "
        f"period={1000.0 / info.frequency_mhz:.9f} ns"
    )


def hardware_profile_word(raw: int | None) -> int | None:
    """Ignore SRAM depth when matching board topology and memory windows."""
    if raw is not None and raw & (1 << 30):
        return raw & ~((1 << 30) | 3)
    return raw


def decode_hardware_info(raw_value: int) -> HardwareInfo:
    """Decode queue, AXI, DRAM, topology, lane width, activation SRAM, and the engine clock."""
    raw = raw_value & 0xFFFFFFFF
    queue_mode = bool((raw >> 31) & 0x1)
    # Bit 30 was always clear on legacy images, whose two lowest bits
    # belong to the Q12.8 clock. Reduced-depth images use Q12.6 and a tag.
    tagged = bool(raw & (1 << 30))
    sram_size_code = raw & 3 if tagged else 0
    if sram_size_code == 3:
        raise RuntimeError(f"Reserved HW_INFO activation SRAM size 11 in 0x{raw:08x}")
    axi_data_width_bits = 512 if raw & (1 << 29) else 256
    dram_size_code = (raw >> 26) & 0x7
    # Encoding contract: 0 -> 2 GiB, 1 -> 4 GiB, 2 -> 8 GiB, ...
    dram_size_gb = 2 << dram_size_code
    core_count = (raw >> 21) & 0x1F
    if core_count == 0:
        raise RuntimeError(f"Invalid HW_INFO core count 0 in 0x{raw:08x}")
    vector_size = INT2_VECTOR_SIZE if raw & (1 << 20) else LEGACY_VECTOR_SIZE
    frequency_mhz_q8 = raw & (0xFFFFC if tagged else MAX_FREQUENCY_MHZ_Q8)
    frequency_mhz = frequency_mhz_q8 / 256.0
    frequency_hz = frequency_mhz * 1_000_000.0
    if frequency_mhz_q8 == 0:
        raise RuntimeError(
            f"Invalid HW_INFO clock 0 MHz in 0x{raw:08x}"
        )
    return HardwareInfo(
        raw=raw,
        queue_mode=queue_mode,
        axi_data_width_bits=axi_data_width_bits,
        dram_size_code=dram_size_code,
        dram_size_gb=dram_size_gb,
        core_count=core_count,
        vector_size=vector_size,
        sram_size_code=sram_size_code,
        frequency_mhz_q8=frequency_mhz_q8,
        frequency_mhz=frequency_mhz,
        frequency_hz=frequency_hz,
    )


def _user_device(device: str, base_addr: int | None) -> tuple[str, int]:
    """Resolve the same user BAR and default base as set_dma_device, without it."""
    import os
    import re

    if not re.fullmatch(r"[A-Za-z0-9_]+", device):
        raise ValueError(f"Invalid DMA device name: {device!r}")
    if device in ("efinix", "efinix_m2"):
        dma = os.environ.get("EFINIX_DMA_DEVICE")
        if dma is not None:
            if not re.fullmatch(r"pcie_dma[0-9]+", dma):
                raise ValueError(f"Invalid EFINIX_DMA_DEVICE: {dma!r}")
        else:
            defaults = {"efinix": "0000:02:00.0", "efinix_m2": "0000:81:00.0"}
            bdf = os.environ.get("EFINIX_PCIE_BDF", defaults[device])
            root = "/sys/class/edma"
            for entry in os.listdir(root) if os.path.isdir(root) else ():
                if re.fullmatch(r"pcie_dma[0-9]+_user", entry):
                    path = os.path.realpath(os.path.join(root, entry, "device"))
                    if os.path.basename(path) == bdf:
                        dma = entry.removesuffix("_user")
                        break
            if dma is None:
                raise RuntimeError(f"No pcie_dma device is mapped to Efinix PCIe BDF {bdf}")
        path, default_base = f"/dev/{dma}_user", 0
    else:
        path, default_base = f"/dev/{device}_user", 0x02000000
    base = default_base if base_addr is None else int(base_addr)
    if base < 0 or base % 4:
        raise ValueError("AXI-Lite base must be nonnegative and 4-byte aligned")
    return path, base


def probe_registers(device: str, offsets: tuple[int, ...], base_addr: int | None = None,
                    *, wait_seconds: float | None = None) -> tuple[int, ...]:
    """Read 32-bit registers from one user BAR under one board lease."""
    import contextlib
    import os
    import struct
    import sys
    if __package__:
        from . import pcie_lock
    else:
        import pcie_lock

    path, base = _user_device(device, base_addr)
    lock_fd = None
    try:
        if not pcie_lock.disabled() and pcie_lock.inherited_holder(device) is None:
            # Keep --json/--vector-size stdout machine-readable while waiting.
            with contextlib.redirect_stdout(sys.stderr):
                try:
                    lock_fd = pcie_lock.acquire(device, wait_seconds)
                except RuntimeError as exc:
                    if wait_seconds != 0:
                        raise
                    raise BlockingIOError(f"{device} is in use") from exc
        fd = os.open(path, os.O_RDONLY)
        try:
            values = []
            for offset in offsets:
                raw = os.pread(fd, 4, base + offset)
                if len(raw) != 4:
                    raise OSError(f"Short read from {path} register {offset:#06x}: expected 4 bytes, got {len(raw)}")
                values.append(struct.unpack("=I", raw)[0])
            return tuple(values)
        finally:
            os.close(fd)
    finally:
        if lock_fd is not None:
            pcie_lock.release(device, lock_fd)


def probe_hardware_info(device: str = "xdma0", base_addr: int | None = None) -> HardwareInfo:
    """Read and decode HW_INFO under the normal board lease before host ABI import."""
    raw, = probe_registers(device, (UE_HW_INFO_ADDR,), base_addr)
    return decode_hardware_info(raw)


def main(argv=None) -> int:
    """Read-only geometry query shared by CI and the hardware test runner."""
    import argparse
    from dataclasses import asdict
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", default="xdma0")
    parser.add_argument("--base-addr", type=lambda value: int(value, 0))
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--vector-size", action="store_true")
    args = parser.parse_args(argv)
    try:
        info = probe_hardware_info(args.dev, args.base_addr)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(info)) if args.json else info.vector_size if args.vector_size else format_hardware_info(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
