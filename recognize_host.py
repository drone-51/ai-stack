#!/usr/bin/env python3
"""
System capability inspection script.
Collects information about CPU, Memory, Disk, GPU, Kernel, and Linux OS,
and saves the output to config/server-config.yaml.
"""

from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import psutil
import yaml
from logger import setup_logger

logger = setup_logger("recognize_host")


def _format_bytes(bytes_val: int) -> str:
    """Format bytes into human-readable string."""
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    val = float(bytes_val)
    unit_idx = 0
    while val >= 1024.0 and unit_idx < len(units) - 1:
        val /= 1024.0
        unit_idx += 1
    return f"{val:.2f} {units[unit_idx]}"


def get_linux_info() -> Dict[str, Any]:
    """Retrieve Linux OS distribution information."""
    os_info: Dict[str, Any] = {
        "system": platform.system(),
        "release_name": None,
        "version": None,
        "id": None,
        "id_like": None,
        "pretty_name": None,
    }

    try:
        freedesktop_info = platform.freedesktop_os_release()
        os_info.update(
            {
                "pretty_name": freedesktop_info.get("PRETTY_NAME"),
                "release_name": freedesktop_info.get("NAME"),
                "version": freedesktop_info.get("VERSION")
                or freedesktop_info.get("VERSION_ID"),
                "id": freedesktop_info.get("ID"),
                "id_like": freedesktop_info.get("ID_LIKE"),
            }
        )
    except Exception:
        # Fallback to /etc/os-release manual parse if platform call fails
        os_release_path = Path("/etc/os-release")
        if os_release_path.is_file():
            data: Dict[str, str] = {}
            for line in os_release_path.read_text().splitlines():
                if "=" in line:
                    key, val = line.split("=", 1)
                    data[key.strip()] = val.strip().strip('"').strip("'")
            os_info["pretty_name"] = data.get("PRETTY_NAME")
            os_info["release_name"] = data.get("NAME")
            os_info["version"] = data.get("VERSION") or data.get("VERSION_ID")
            os_info["id"] = data.get("ID")
            os_info["id_like"] = data.get("ID_LIKE")

    return os_info


def get_kernel_info() -> Dict[str, Any]:
    """Retrieve kernel version and architecture details."""
    uname = platform.uname()
    arch = uname.machine
    # Ensure exact match with `uname -m` if available
    try:
        arch = subprocess.check_output(["uname", "-m"], text=True, stderr=subprocess.DEVNULL).strip() or arch
    except Exception:
        pass

    return {
        "kernel_release": uname.release,
        "kernel_version": uname.version,
        "architecture": arch,
        "hostname": uname.node,
    }


def get_cpu_info() -> Dict[str, Any]:
    """Retrieve CPU architecture, core counts, and model names."""
    arch = platform.machine()
    try:
        arch = subprocess.check_output(["uname", "-m"], text=True, stderr=subprocess.DEVNULL).strip() or arch
    except Exception:
        pass

    cpu_data: Dict[str, Any] = {
        "architecture": arch,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "models": [],
    }

    # Attempt to query lscpu for exact CPU models and frequencies
    lscpu_bin = shutil.which("lscpu")
    if lscpu_bin:
        try:
            output = subprocess.check_output([lscpu_bin], text=True)
            models = []
            for line in output.splitlines():
                if line.startswith("Model name:"):
                    name = line.split(":", 1)[1].strip()
                    if name and name not in models:
                        models.append(name)
            if models:
                cpu_data["models"] = models
        except Exception:
            pass

    # Fallback to /proc/cpuinfo if models list is still empty
    if not cpu_data["models"]:
        cpuinfo_path = Path("/proc/cpuinfo")
        if cpuinfo_path.is_file():
            models = []
            for line in cpuinfo_path.read_text().splitlines():
                if any(line.startswith(k) for k in ["model name", "Hardware", "Processor"]):
                    val = line.split(":", 1)[1].strip()
                    if val and val not in models:
                        models.append(val)
            if models:
                cpu_data["models"] = models

    # Read CPU frequency if available
    try:
        freq = psutil.cpu_freq()
        if freq:
            cpu_data["frequency_mhz"] = {
                "current": freq.current,
                "min": freq.min,
                "max": freq.max,
            }
    except Exception:
        pass

    return cpu_data


def get_memory_info() -> Dict[str, Any]:
    """Retrieve RAM and Swap memory capacity and usage."""
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()

    return {
        "ram": {
            "total_bytes": vm.total,
            "total_readable": _format_bytes(vm.total),
            "available_bytes": vm.available,
            "available_readable": _format_bytes(vm.available),
            "used_bytes": vm.used,
            "used_readable": _format_bytes(vm.used),
            "percent_used": vm.percent,
        },
        "swap": {
            "total_bytes": swap.total,
            "total_readable": _format_bytes(swap.total),
            "free_bytes": swap.free,
            "free_readable": _format_bytes(swap.free),
            "used_bytes": swap.used,
            "used_readable": _format_bytes(swap.used),
            "percent_used": swap.percent,
        },
    }


def get_storage_info() -> Dict[str, Any]:
    """Retrieve disk partitions and storage space info."""
    partitions = []
    seen_mounts = set()

    for part in psutil.disk_partitions(all=False):
        # Ignore pseudo / loop mounts
        if part.mountpoint in seen_mounts or part.fstype in {"squashfs", "tmpfs", "devtmpfs"}:
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
            seen_mounts.add(part.mountpoint)
            partitions.append(
                {
                    "device": part.device,
                    "mountpoint": part.mountpoint,
                    "fstype": part.fstype,
                    "total_bytes": usage.total,
                    "total_readable": _format_bytes(usage.total),
                    "used_bytes": usage.used,
                    "used_readable": _format_bytes(usage.used),
                    "free_bytes": usage.free,
                    "free_readable": _format_bytes(usage.free),
                    "percent_used": usage.percent,
                }
            )
        except (PermissionError, OSError):
            continue

    # Summary for root filesystem
    root_usage = psutil.disk_usage("/")
    root_summary = {
        "mountpoint": "/",
        "total_bytes": root_usage.total,
        "total_readable": _format_bytes(root_usage.total),
        "used_bytes": root_usage.used,
        "used_readable": _format_bytes(root_usage.used),
        "free_bytes": root_usage.free,
        "free_readable": _format_bytes(root_usage.free),
        "percent_used": root_usage.percent,
    }

    return {
        "root_disk": root_summary,
        "partitions": partitions,
    }


def get_gpu_info() -> List[Dict[str, Any]]:
    """
    Detect GPUs via multiple methods:
    1. NVIDIA SMI (nvidia-smi)
    2. ROCm SMI (rocm-smi)
    3. Apple Silicon DRM / Asahi driver
    4. lspci (VGA, 3D display controllers)
    """
    gpus: List[Dict[str, Any]] = []

    # 1. NVIDIA
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            output = subprocess.check_output(
                [
                    nvidia_smi,
                    "--query-gpu=gpu_name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in output.strip().splitlines():
                if line:
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        gpus.append(
                            {
                                "vendor": "NVIDIA",
                                "name": parts[0],
                                "memory_total": f"{parts[1]} MiB",
                                "driver_version": parts[2],
                                "type": "discrete",
                            }
                        )
        except Exception:
            pass

    # 2. ROCm (AMD)
    rocm_smi = shutil.which("rocm-smi")
    if rocm_smi:
        try:
            output = subprocess.check_output(
                [rocm_smi, "--showproductname"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in output.splitlines():
                if "Card model:" in line or "GPU" in line:
                    gpus.append(
                        {
                            "vendor": "AMD",
                            "name": line.strip(),
                            "type": "discrete",
                        }
                    )
        except Exception:
            pass

    # 3. Apple Silicon (Asahi DRM / Device Tree)
    dt_model_path = Path("/proc/device-tree/model")
    apple_model = None
    if dt_model_path.is_file():
        try:
            apple_model = dt_model_path.read_text(errors="ignore").strip("\x00").strip()
        except Exception:
            pass

    drm_cards = glob.glob("/sys/class/drm/card[0-9]")
    for card in drm_cards:
        uevent_file = Path(card) / "device" / "uevent"
        if uevent_file.is_file():
            try:
                content = uevent_file.read_text()
                driver_match = None
                compatible_match = None
                for line in content.splitlines():
                    if line.startswith("DRIVER="):
                        driver_match = line.split("=", 1)[1]
                    elif line.startswith("OF_COMPATIBLE_0="):
                        compatible_match = line.split("=", 1)[1]

                if driver_match == "asahi" or (
                    driver_match and "apple" in driver_match
                ):
                    # Only register actual GPU render/compute engines (such as asahi / agx)
                    if "display-subsystem" in str(compatible_match) or driver_match == "apple-drm":
                        continue
                    card_name = f"Apple Silicon Integrated GPU ({compatible_match or 'AGX'})"
                    if apple_model:
                        card_name += f" - {apple_model}"
                    gpus.append(
                        {
                            "vendor": "Apple",
                            "name": card_name,
                            "driver": driver_match,
                            "card_node": card,
                            "type": "integrated",
                        }
                    )
            except Exception:
                pass

    # 4. Standard PCI GPU detection (lspci)
    lspci_bin = shutil.which("lspci")
    if lspci_bin:
        try:
            output = subprocess.check_output([lspci_bin], text=True, stderr=subprocess.DEVNULL)
            for line in output.splitlines():
                lower_line = line.lower()
                if any(k in lower_line for k in ["vga compatible controller", "3d controller", "display controller"]):
                    # Avoid duplicate if already detected via NVIDIA / Apple
                    if not any(g.get("name", "").lower() in lower_line for g in gpus):
                        parts = line.split(":", 2)
                        pci_desc = parts[-1].strip() if len(parts) >= 3 else line
                        vendor = "Unknown"
                        if "intel" in lower_line:
                            vendor = "Intel"
                        elif "amd" in lower_line or "advanced micro devices" in lower_line or "ati" in lower_line:
                            vendor = "AMD"
                        elif "nvidia" in lower_line:
                            vendor = "NVIDIA"
                        elif "apple" in lower_line:
                            vendor = "Apple"

                        gpus.append(
                            {
                                "vendor": vendor,
                                "name": pci_desc,
                                "type": "pci",
                            }
                        )
        except Exception:
            pass

    return gpus


def collect_server_capabilities() -> Dict[str, Any]:
    """Collect all localhost hardware and system capabilities."""
    return {
        "linux_version": get_linux_info(),
        "kernel_version": get_kernel_info(),
        "cpu": get_cpu_info(),
        "memory": get_memory_info(),
        "hdd_space": get_storage_info(),
        "gpu": get_gpu_info(),
    }


def main() -> None:
    output_path = Path("config/server-config.yaml")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Recognising localhost capabilities...")
    capabilities = collect_server_capabilities()

    with output_path.open("w", encoding="utf-8") as f:
        yaml.dump(capabilities, f, default_flow_style=False, sort_keys=False)

    logger.info(f"Capabilities successfully stored in {output_path}")


if __name__ == "__main__":
    main()
