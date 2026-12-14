"""Reproducibility, device, dtype, and hardware-measurement utilities."""

from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from typing import Dict, Iterator

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device() -> torch.device:
    """Select CUDA if available, then Apple MPS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve a safe torch.dtype for the given device."""
    name = dtype_name.lower()
    if device.type == "cpu":
        return torch.float32
    if device.type == "mps":
        # float32 avoids MPSGraph mixed-dtype errors in Transformer/LayerNorm ops
        return torch.float32
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if name in {"fp16", "float16"}:
        return torch.float16
    return torch.float32


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
    }


def reset_peak_memory(device: torch.device) -> None:
    """Reset peak GPU memory statistics if running on CUDA."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_memory_mb(device: torch.device) -> float:
    """Return peak allocated GPU memory in MB on CUDA, or 0.0 otherwise."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return 0.0


@contextmanager
def measure_runtime(device: torch.device) -> Iterator[Dict[str, float]]:
    """Measure wall-clock latency in seconds, synchronizing CUDA if needed."""
    stats: Dict[str, float] = {"elapsed_sec": 0.0}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        yield stats
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        stats["elapsed_sec"] = time.perf_counter() - start


def ensure_dir(path: str) -> str:
    """Create directory if missing and return the path."""
    os.makedirs(path, exist_ok=True)
    return path
