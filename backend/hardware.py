"""Cross-platform GPU & hardware accelerator detection (NVIDIA CUDA, AMD DirectML/ROCm, Apple Metal/CoreML)."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass

import onnxruntime as ort


@dataclass
class HardwareInfo:
    os_name: str
    arch: str
    gpu_name: str
    gpu_vendor: str          # 'nvidia' | 'amd' | 'apple' | 'intel' | 'cpu'
    ort_providers: list[str]
    active_provider: str
    accelerated: bool
    badge: str
    install_hint: str | None = None

    def to_dict(self) -> dict:
        return {
            "os": self.os_name,
            "arch": self.arch,
            "gpu_name": self.gpu_name,
            "gpu_vendor": self.gpu_vendor,
            "ort_providers": self.ort_providers,
            "active_provider": self.active_provider,
            "accelerated": self.accelerated,
            "badge": self.badge,
            "install_hint": self.install_hint,
        }


def _detect_physical_gpus(os_name: str) -> list[str]:
    gpus: list[str] = []
    try:
        if os_name == "Windows":
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController).Name",
                ],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
            gpus = [line.strip() for line in out.splitlines() if line.strip()]
        elif os_name == "Darwin":
            out = subprocess.check_output(
                ["system_profiler", "SPDisplaysDataType"],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                if "Chipset Model:" in line:
                    gpus.append(line.split(":", 1)[1].strip())
        elif os_name == "Linux":
            # Try nvidia-smi first, then lspci
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    text=True,
                    timeout=3,
                    stderr=subprocess.DEVNULL,
                )
                gpus.extend([l.strip() for l in out.splitlines() if l.strip()])
            except Exception:
                pass
            if not gpus:
                out = subprocess.check_output(["lspci"], text=True, timeout=3, stderr=subprocess.DEVNULL)
                for line in out.splitlines():
                    low = line.lower()
                    if "vga" in low or "3d controller" in low or "display controller" in low:
                        gpus.append(line.split(":", 2)[-1].strip())
    except Exception:
        pass
    return gpus


def _pick_primary_gpu(gpus: list[str], os_name: str, arch: str) -> tuple[str, str]:
    """Pick the best discrete/primary GPU over integrated graphics."""
    if os_name == "Darwin" and ("arm" in arch.lower() or "apple" in " ".join(gpus).lower()):
        name = gpus[0] if gpus else "Apple Silicon GPU (Metal)"
        return name, "apple"

    # Prefer discrete NVIDIA or AMD RX/Radeon Pro over generic integrated graphics
    scored: list[tuple[int, str, str]] = []
    for g in gpus:
        low = g.lower()
        if "nvidia" in low or "geforce" in low or "rtx" in low or "quadro" in low:
            score = 100 if any(k in low for k in ("rtx", "gtx", "a100", "h100", "l40", "quadro")) else 85
            scored.append((score, g, "nvidia"))
        elif "amd" in low or "radeon" in low:
            # Prefer discrete RX / Pro / Instinct over integrated "AMD Radeon(TM) Graphics"
            is_discrete = any(k in low for k in ("rx ", "pro ", "vega", "xt", "xtx", "instinct"))
            scored.append((95 if is_discrete else 50, g, "amd"))
        elif "apple" in low:
            scored.append((90, g, "apple"))
        elif "intel" in low:
            is_arc = "arc" in low
            scored.append((70 if is_arc else 30, g, "intel"))

    if not scored:
        return "CPU", "cpu"
    scored.sort(key=lambda x: x[0], reverse=True)
    _, name, vendor = scored[0]
    return name, vendor


def detect_hardware() -> HardwareInfo:
    os_name = platform.system()
    arch = platform.machine()
    gpus = _detect_physical_gpus(os_name)
    gpu_name, vendor = _pick_primary_gpu(gpus, os_name, arch)

    available = set(ort.get_available_providers())
    preferred: list[str] = []

    if os_name == "Darwin":
        preferred = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    elif vendor == "nvidia":
        preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    elif vendor == "amd":
        if os_name == "Windows":
            preferred = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            preferred = ["ROCMExecutionProvider", "CPUExecutionProvider"]
    elif vendor == "intel":
        preferred = ["DmlExecutionProvider", "OpenVINOExecutionProvider", "CPUExecutionProvider"]
    else:
        preferred = ["CPUExecutionProvider"]

    chosen = [p for p in preferred if p in available]
    if "CPUExecutionProvider" not in chosen:
        chosen.append("CPUExecutionProvider")

    active = chosen[0]
    accelerated = active != "CPUExecutionProvider"

    provider_labels = {
        "CUDAExecutionProvider": "CUDA",
        "DmlExecutionProvider": "DirectML",
        "ROCMExecutionProvider": "ROCm",
        "CoreMLExecutionProvider": "Metal / CoreML",
        "OpenVINOExecutionProvider": "OpenVINO",
        "CPUExecutionProvider": "CPU",
    }
    short_backend = provider_labels.get(active, active)

    install_hint = None
    if not accelerated and vendor != "cpu":
        if os_name == "Windows" and vendor in ("amd", "intel"):
            install_hint = "pip uninstall -y onnxruntime && pip install onnxruntime-directml"
        elif vendor == "nvidia":
            install_hint = "pip uninstall -y onnxruntime && pip install onnxruntime-gpu"
        elif os_name == "Darwin":
            install_hint = "pip install -U onnxruntime"
        elif os_name == "Linux" and vendor == "amd":
            install_hint = "pip install onnxruntime-rocm"

    if accelerated:
        badge = f"{gpu_name} ({short_backend})"
    elif vendor != "cpu":
        badge = f"{gpu_name} · CPU fallback"
    else:
        badge = f"CPU ({arch})"

    return HardwareInfo(
        os_name=os_name,
        arch=arch,
        gpu_name=gpu_name,
        gpu_vendor=vendor,
        ort_providers=chosen,
        active_provider=active,
        accelerated=accelerated,
        badge=badge,
        install_hint=install_hint,
    )


HARDWARE = detect_hardware()
