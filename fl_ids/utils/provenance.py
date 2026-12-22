"""Reproducibility metadata for new benchmark JSON outputs."""

import hashlib
import os
import platform
import subprocess
import sys
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch


SAMPLER_VERSION = "nf_ton_iot_v2_stratified_reservoir_v1"


def _git_commit_hash() -> str:
    repo_root = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    try:
        return subprocess.check_output(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _dataset_sha256(dataset_path: str) -> str:
    digest = hashlib.sha256()
    with open(dataset_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cpu_model() -> str:
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return str(value).strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def _memory_bytes() -> int:
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong),
                    ("available_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total_physical)
        except Exception:
            pass
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        return 0


def build_provenance(
    seeds: Iterable[int],
    dataset_path: str,
    sampler_version: str = SAMPLER_VERSION,
) -> dict:
    """Build a JSON-safe provenance block for benchmark outputs."""
    return {
        "git_commit": _git_commit_hash(),
        "sampler_version": str(sampler_version),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "pandas": pd.__version__,
        "cpu_model": _cpu_model(),
        "logical_core_count": int(os.cpu_count() or 0),
        "ram_bytes": _memory_bytes(),
        "os": platform.platform(),
        "dataset_sha256": _dataset_sha256(dataset_path),
        "seeds": [int(seed) for seed in seeds],
    }
