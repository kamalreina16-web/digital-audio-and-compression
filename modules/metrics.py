"""Reusable, defensive performance metrics."""
from __future__ import annotations
import math
import numpy as np


def mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    a, b = _aligned(original, reconstructed)
    return float(np.mean((a - b) ** 2)) if a.size else 0.0


def snr_db(original: np.ndarray, reconstructed: np.ndarray) -> float:
    a, b = _aligned(original, reconstructed)
    signal = float(np.sum(a * a)); error = float(np.sum((a - b) ** 2))
    if error == 0: return math.inf
    if signal == 0: return -math.inf
    return 10.0 * math.log10(signal / error)


def entropy(symbols: np.ndarray) -> float:
    x = np.asarray(symbols).ravel()
    if not x.size: return 0.0
    _, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def actual_bitrate(payload_bytes: int, duration_s: float) -> float:
    if payload_bytes < 0 or duration_s <= 0: raise ValueError("positive duration and nonnegative size required")
    return 8.0 * payload_bytes / duration_s


def compression_ratio(original_bytes: int, compressed_bytes: int) -> float:
    if original_bytes < 0 or compressed_bytes <= 0: raise ValueError("invalid sizes")
    return original_bytes / compressed_bytes


def data_reduction(original_bytes: int, compressed_bytes: int) -> float:
    if original_bytes <= 0 or compressed_bytes < 0: raise ValueError("invalid sizes")
    return 100.0 * (1.0 - compressed_bytes / original_bytes)


def _aligned(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    aa = np.asarray(a, dtype=np.float64).ravel(); bb = np.asarray(b, dtype=np.float64).ravel()
    n = min(aa.size, bb.size)
    return aa[:n], bb[:n]

