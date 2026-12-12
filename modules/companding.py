"""Mathematical mu-law and A-law companding pipelines."""
from __future__ import annotations
import numpy as np
from .pcm import quantize


def mu_compress(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    x = np.clip(np.asarray(x, float), -1, 1)
    return np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)


def mu_expand(y: np.ndarray, mu: float = 255.0) -> np.ndarray:
    y = np.clip(np.asarray(y, float), -1, 1)
    return np.sign(y) * np.expm1(np.abs(y) * np.log1p(mu)) / mu


def a_compress(x: np.ndarray, A: float = 87.6) -> np.ndarray:
    x = np.clip(np.asarray(x, float), -1, 1); ax = np.abs(x); d = 1 + np.log(A)
    mag = np.where(ax < 1 / A, A * ax / d, (1 + np.log(np.maximum(A * ax, 1))) / d)
    return np.sign(x) * mag


def a_expand(y: np.ndarray, A: float = 87.6) -> np.ndarray:
    y = np.clip(np.asarray(y, float), -1, 1); ay = np.abs(y); d = 1 + np.log(A)
    mag = np.where(ay < 1 / d, ay * d / A, np.exp(ay * d - 1) / A)
    return np.sign(y) * mag


def companded_roundtrip(x: np.ndarray, bits: int = 8, law: str = "mu") -> tuple[np.ndarray, np.ndarray]:
    c = mu_compress(x) if law == "mu" else a_compress(x)
    idx, cq = quantize(c, bits)
    return idx, mu_expand(cq) if law == "mu" else a_expand(cq)

