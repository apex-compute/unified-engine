"""Read-only board identity for the native web UI."""
import threading
from datetime import datetime, timezone
from pathlib import Path

from andromeda_hw_info import SRAM_SIZES, UE_HW_INFO_ADDR, decode_hardware_info, probe_registers


def pci_device(device):
    path = Path("/sys/class/xdma") / (device + "_user") / "device"
    try:
        address = path.resolve(strict=True).name
        ids = [int((path / field).read_text(), 16) for field in ("vendor", "device")]
        return address, f"{ids[0]:04x}:{ids[1]:04x}"
    except (OSError, ValueError):
        return None, None


def tp_devices(configured):
    if configured:
        return [d.strip() for d in configured.split(",")]
    nodes = Path("/sys/class/xdma").glob("xdma*_user")
    ordered = sorted(((n / "device").resolve().name, n.name.removesuffix("_user")) for n in nodes)
    return [dev for _, dev in ordered[:5]]


class Inventory:
    def __init__(self):
        self.lock = threading.Lock()
        self.last = {}

    def snapshot(self, devices):
        with self.lock:
            return [self.read(device) for device in devices]

    def read(self, device):
        pci, pci_id = pci_device(device)
        identity = {"device": device, "pci_address": pci, "pci_id": pci_id}
        try:
            version, raw = probe_registers(device, (0, UE_HW_INFO_ADDR), wait_seconds=0)
        except BlockingIOError:
            # A resident runner owns the lease. Label the last successful read,
            # and never reuse it across a PCI remapping of the XDMA name.
            cached = self.last.get(device, {})
            if pci is not None and cached.get("pci_address") == pci and cached.get("pci_id") == pci_id:
                return {**identity, **cached, "status": "busy"}
            return {**identity, "status": "busy"}
        except (OSError, RuntimeError, ValueError) as exc:
            self.last.pop(device, None)
            return {**identity, "status": "unavailable", "error": str(exc)}
        result = {**identity, "status": "live", "read_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "firmware": f"0x{version:08x}", "hw_info": f"0x{raw:08x}"}
        try:
            info = decode_hardware_info(raw)
            result.update(queue=info.queue_mode, axi_bits=info.axi_data_width_bits, dram_gib=info.dram_size_gb,
                          cores=info.core_count, lanes=info.vector_size, sram=SRAM_SIZES[info.sram_size_code],
                          clock_mhz=info.frequency_mhz)
        except (RuntimeError, ValueError) as exc:
            result.update(status="invalid", error=str(exc))
        self.last[device] = result
        return result
