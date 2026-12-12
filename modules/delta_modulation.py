"""Synchronized fixed and adaptive one-bit delta modulation."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class DeltaResult:
    bits: np.ndarray
    reconstructed: np.ndarray
    steps: np.ndarray

def encode_decode(x: np.ndarray, step: float, adaptive: bool = False, multiplier: float = 1.5,
                  min_step: float = 1e-4, max_step: float = .5) -> DeltaResult:
    if step <= 0: raise ValueError("step must be positive")
    x = np.asarray(x, float).ravel(); bits=np.zeros(x.size,np.uint8); y=np.zeros(x.size); steps=np.zeros(x.size)
    estimate=0.0; delta=float(step); previous=None
    for n, sample in enumerate(x):
        bit = 1 if sample >= estimate else 0
        estimate = float(np.clip(estimate + (delta if bit else -delta), -1, 1))
        bits[n]=bit; y[n]=estimate; steps[n]=delta
        if adaptive and previous is not None:
            delta = delta * multiplier if bit == previous else delta / multiplier
            delta = float(np.clip(delta, min_step, max_step))
        previous=bit
    return DeltaResult(bits, y, steps)

def decode(bits: np.ndarray, step: float, adaptive: bool = False, multiplier: float = 1.5,
           min_step: float = 1e-4, max_step: float = .5) -> np.ndarray:
    b=np.asarray(bits,np.uint8).ravel(); y=np.zeros(b.size); estimate=0.; delta=float(step); previous=None
    for n, bit in enumerate(b):
        estimate=float(np.clip(estimate + (delta if bit else -delta),-1,1)); y[n]=estimate
        if adaptive and previous is not None:
            delta=float(np.clip(delta*multiplier if bit==previous else delta/multiplier,min_step,max_step))
        previous=int(bit)
    return y

