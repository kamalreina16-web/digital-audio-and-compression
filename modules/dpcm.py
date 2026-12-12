"""Closed-loop DPCM; decoder uses only indices, coefficients and metadata."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class DPCMResult:
    indices: np.ndarray
    reconstructed: np.ndarray
    predictions: np.ndarray
    residuals: np.ndarray

def encode(x: np.ndarray, bits: int = 4, coefficients: tuple[float,...] = (.9,), residual_range: float = 1.0) -> DPCMResult:
    x=np.asarray(x,float).ravel(); levels=1<<bits; idx=np.zeros(x.size,np.uint16); y=np.zeros(x.size); pred=np.zeros(x.size); err=np.zeros(x.size)
    for n in range(x.size):
        p=sum(c*y[n-k-1] for k,c in enumerate(coefficients) if n>k); pred[n]=p; e=x[n]-p; err[n]=e
        q=int(np.clip(np.floor((np.clip(e,-residual_range,residual_range)+residual_range)*levels/(2*residual_range)),0,levels-1)); idx[n]=q
        eq=(q+.5)*2*residual_range/levels-residual_range; y[n]=np.clip(p+eq,-1,1)
    return DPCMResult(idx,y,pred,err)

def decode(indices: np.ndarray, bits: int = 4, coefficients: tuple[float,...] = (.9,), residual_range: float = 1.0) -> np.ndarray:
    q=np.asarray(indices,np.uint16).ravel(); levels=1<<bits; y=np.zeros(q.size)
    for n,value in enumerate(q):
        p=sum(c*y[n-k-1] for k,c in enumerate(coefficients) if n>k)
        eq=(int(value)+.5)*2*residual_range/levels-residual_range; y[n]=np.clip(p+eq,-1,1)
    return y

