"""Educational backward-adaptive 4-bit ADPCM with synchronized states."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ADPCMResult:
    indices: np.ndarray
    reconstructed: np.ndarray
    predictions: np.ndarray
    steps: np.ndarray

def _frame_predictor(reconstructed, n, frame_size, coefficient):
    if frame_size and n and n % frame_size == 0:
        frame = reconstructed[n-frame_size:n]
        return float(np.clip(wiener_hopf_coefficients(frame, 1)[0], -.98, .98))
    return coefficient


def encode(x: np.ndarray, bits: int=4, predictor: float=.85, initial_step: float=.02,
           *, frame_size: int | None = None) -> ADPCMResult:
    """With frame_size, both ends fit the next predictor on the previous decoded frame."""
    x=np.asarray(x,float).ravel(); levels=1<<bits; mid=levels//2
    q=np.zeros(x.size,np.uint8); y=np.zeros(x.size); p=np.zeros(x.size); steps=np.zeros(x.size); step=initial_step
    for n,sample in enumerate(x):
        predictor = _frame_predictor(y, n, frame_size, predictor)
        pred=predictor*(y[n-1] if n else 0.); p[n]=pred; code=int(np.clip(np.round((sample-pred)/step)+mid,0,levels-1)); q[n]=code
        eq=(code-mid)*step; y[n]=np.clip(pred+eq,-1,1); steps[n]=step
        magnitude=abs(code-mid)/(mid-1 if mid>1 else 1); step=float(np.clip(step*(.92+0.55*magnitude),1e-4,.5))
    return ADPCMResult(q,y,p,steps)

def decode(indices: np.ndarray, bits: int=4, predictor: float=.85, initial_step: float=.02,
           *, frame_size: int | None = None) -> np.ndarray:
    q=np.asarray(indices,np.uint8).ravel(); levels=1<<bits; mid=levels//2; y=np.zeros(q.size); step=initial_step
    for n,code_u in enumerate(q):
        predictor = _frame_predictor(y, n, frame_size, predictor)
        code=int(code_u); pred=predictor*(y[n-1] if n else 0.); y[n]=np.clip(pred+(code-mid)*step,-1,1)
        magnitude=abs(code-mid)/(mid-1 if mid>1 else 1); step=float(np.clip(step*(.92+0.55*magnitude),1e-4,.5))
    return y

def wiener_hopf_coefficients(frame: np.ndarray, order: int, regularization: float=1e-6) -> np.ndarray:
    x=np.asarray(frame,float).ravel()
    if order < 1 or x.size <= order or np.max(np.abs(x)) < 1e-10: return np.zeros(order)
    corr=np.correlate(x,x,mode="full")[x.size-1:x.size+order] / x.size
    R=np.empty((order,order))
    for i in range(order):
        for j in range(order): R[i,j]=corr[abs(i-j)]
    return np.linalg.solve(R+regularization*np.eye(order),corr[1:order+1])

