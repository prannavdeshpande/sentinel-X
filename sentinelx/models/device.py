"""GPU/CPU selection. Never assumes a GPU exists."""

from __future__ import annotations

from typing import Any


def select_device(preference: str = "auto") -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if preference == "cpu":
        return "cpu"
    if preference in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if preference in ("auto", "mps") and mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def hardware_summary() -> dict[str, Any]:
    import os
    import platform

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        info["torch"] = None
    try:
        with open("/proc/meminfo") as fh:
            first = fh.readline()
        info["mem_total_kb"] = int(first.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return info
