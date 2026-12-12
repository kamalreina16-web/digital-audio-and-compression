"""FM, ADSR and band-limited wavetable-style synthesis."""
from __future__ import annotations
import numpy as np
from scipy.signal import sawtooth, square

def adsr(sample_rate:int, duration:float, attack:float, decay:float, sustain_level:float, release:float)->np.ndarray:
    n=max(1,int(sample_rate*duration)); a=int(attack*sample_rate); d=int(decay*sample_rate); r=int(release*sample_rate)
    if a+d+r>n: raise ValueError("attack + decay + release exceeds duration")
    s=n-a-d-r; parts=[]
    if a: parts.append(np.linspace(0,1,a,endpoint=False))
    if d: parts.append(np.linspace(1,sustain_level,d,endpoint=False))
    if s: parts.append(np.full(s,sustain_level))
    if r: parts.append(np.linspace(sustain_level,0,r,endpoint=True))
    return np.concatenate(parts) if parts else np.zeros(n)

def fm(carrier:float, modulator:float, index:float, duration:float, sample_rate:int, envelope:np.ndarray|None=None)->np.ndarray:
    t=np.arange(int(duration*sample_rate))/sample_rate
    x=np.cos(2*np.pi*carrier*t+index*np.cos(2*np.pi*modulator*t))
    return .7*x*(envelope if envelope is not None else 1.)

def oscillator(kind:str, frequency:float, duration:float, sample_rate:int)->np.ndarray:
    t=np.arange(int(duration*sample_rate))/sample_rate
    if kind=="Sine": return .7*np.sin(2*np.pi*frequency*t)
    # Additive band-limited series avoids discontinuity aliasing better than naive tables.
    max_h=max(1,int((sample_rate/2)/frequency)); y=np.zeros_like(t)
    if kind=="Square":
        for k in range(1,max_h+1,2): y += np.sin(2*np.pi*k*frequency*t)/k
        return .7*y/(np.max(np.abs(y)) or 1)
    if kind=="Sawtooth":
        for k in range(1,max_h+1): y += ((-1)**(k+1))*np.sin(2*np.pi*k*frequency*t)/k
        return .7*y/(np.max(np.abs(y)) or 1)
    for k in range(1,max_h+1,2): y += ((-1)**((k-1)//2))*np.sin(2*np.pi*k*frequency*t)/(k*k)
    return .7*y/(np.max(np.abs(y)) or 1)

