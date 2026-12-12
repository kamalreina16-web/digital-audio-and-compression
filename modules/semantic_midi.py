"""Experimental compact text + MIDI-like prosody binary codec.

Format SM01: fixed 24-byte header, optional zlib text, then bit-packed frame
records. Decoder has no access to the source waveform.
"""
from __future__ import annotations
from dataclasses import dataclass
import struct, zlib
import numpy as np
from scipy.signal import resample

HEADER=struct.Struct(">4sBBHHHIfI")

@dataclass(frozen=True)
class SemanticDecoded:
    text:str; duration:float; frame_ms:int; pitch_hz:np.ndarray; energy:np.ndarray; voiced:np.ndarray
    text_bytes:int; prosody_bytes:int; header_bytes:int

def extract_prosody(x:np.ndarray, sample_rate:int, frame_ms:int=40)->tuple[np.ndarray,np.ndarray,np.ndarray]:
    x=np.asarray(x,float).ravel(); size=max(16,int(sample_rate*frame_ms/1000)); pitches=[]; energy=[]; voiced=[]
    for start in range(0,x.size,size):
        frame=x[start:start+size]
        if frame.size<size: frame=np.pad(frame,(0,size-frame.size))
        rms=float(np.sqrt(np.mean(frame*frame))); energy.append(rms)
        centered=frame-np.mean(frame); is_voiced=rms>0.01
        if is_voiced:
            corr=np.correlate(centered,centered,mode="full")[size-1:]
            lo=max(1,sample_rate//400); hi=min(corr.size-1,sample_rate//60)
            lag=lo+int(np.argmax(corr[lo:hi+1])); strength=corr[lag]/(corr[0]+1e-12); is_voiced=strength>.25
            f0=sample_rate/lag if is_voiced else 0.
        else: f0=0.
        pitches.append(f0); voiced.append(is_voiced)
    return np.asarray(pitches),np.asarray(energy),np.asarray(voiced,bool)

def _pack(values:list[tuple[int,int]])->bytes:
    out=bytearray(); acc=0; n=0
    for value,bits in values:
        acc=(acc<<bits)|(value&((1<<bits)-1)); n+=bits
        while n>=8: n-=8; out.append((acc>>n)&255); acc&=(1<<n)-1
    if n: out.append((acc<<(8-n))&255)
    return bytes(out)

def _unpack(data:bytes,widths:list[int])->list[int]:
    out=[]; acc=0; n=0; pos=0
    for width in widths:
        while n<width:
            if pos>=len(data): raise ValueError("truncated prosody")
            acc=(acc<<8)|data[pos]; pos+=1; n+=8
        n-=width; out.append((acc>>n)&((1<<width)-1)); acc&=(1<<n)-1
    return out

def encode(text:str,duration:float,frame_ms:int,pitch_hz:np.ndarray,energy:np.ndarray,voiced:np.ndarray,
           pitch_bits:int=7,energy_bits:int=5,compress_text:bool=True,include_prosody:bool=True)->bytes:
    if not 4<=pitch_bits<=10 or not 3<=energy_bits<=8: raise ValueError("unsupported precision")
    raw=text.encode("utf-8"); stored=zlib.compress(raw,9) if compress_text else raw; flags=(1 if compress_text else 0)|(2 if include_prosody else 0)
    frames=len(pitch_hz) if include_prosody else 0; values=[]
    for i in range(frames):
        note=0 if not voiced[i] or pitch_hz[i]<=0 else int(np.clip(round(69+12*np.log2(pitch_hz[i]/440)),1,(1<<pitch_bits)-1))
        eq=int(np.clip(round(float(energy[i])/.5*((1<<energy_bits)-1)),0,(1<<energy_bits)-1))
        values.extend([(1 if voiced[i] else 0,1),(note,pitch_bits),(eq,energy_bits)])
    body=_pack(values)
    header=HEADER.pack(b"SM01",flags,pitch_bits,energy_bits,frame_ms,frames,len(stored),float(duration),len(body))
    return header+stored+body

def decode(payload:bytes)->SemanticDecoded:
    if len(payload)<HEADER.size: raise ValueError("payload too short")
    magic,flags,pbits,ebits,frame_ms,frames,tlen,duration,plen=HEADER.unpack(payload[:HEADER.size])
    if magic!=b"SM01": raise ValueError("not Semantic-MIDI SM01")
    text_data=payload[HEADER.size:HEADER.size+tlen]; text=(zlib.decompress(text_data) if flags&1 else text_data).decode("utf-8")
    data=payload[HEADER.size+tlen:HEADER.size+tlen+plen]; vals=_unpack(data,[w for _ in range(frames) for w in (1,pbits,ebits)]) if frames else []
    pitch=[]; energy=[]; voiced=[]
    for i in range(frames):
        v,note,e=vals[3*i:3*i+3]; voiced.append(bool(v)); pitch.append(440*2**((note-69)/12) if v and note else 0.); energy.append(.5*e/((1<<ebits)-1))
    return SemanticDecoded(text,float(duration),frame_ms,np.asarray(pitch),np.asarray(energy),np.asarray(voiced),tlen,plen,HEADER.size)

def apply_prosody(tts:np.ndarray,sample_rate:int,decoded:SemanticDecoded)->np.ndarray:
    """Align overlapping speech grains and apply bounded local pitch and energy changes."""
    target = max(1, int(decoded.duration * sample_rate))
    tts = np.asarray(tts, dtype=float)
    if not len(tts):
        return np.zeros(target)
    if not decoded.energy.size:
        return np.clip(resample(tts, target), -1, 1)

    hop = max(2, round(.02 * sample_rate))
    grain = 2 * hop
    search = max(1, round(.009 * sample_rate))
    sample_offsets = np.arange(grain)
    offsets = np.arange(-search, search + 1, max(1, sample_rate // 4000))
    weights = np.linspace(0, 1, hop)
    out = np.zeros(target + grain)
    tts_positions = np.arange(len(tts))
    voiced = decoded.voiced & (decoded.pitch_hz > 0)
    median = np.median(decoded.pitch_hz[voiced]) if voiced.any() else 120.0
    frame = max(1, round(decoded.frame_ms * sample_rate / 1000))
    pitch_ratios = np.ones(len(voiced))
    pitch_ratios[voiced] = np.clip((decoded.pitch_hz[voiced] / median)**.35, .94, 1.06)
    for start in range(0, target, hop):
        index = min(start // frame, len(pitch_ratios) - 1)
        center = start * len(tts) / target
        ratio = pitch_ratios[index]
        candidates = center + offsets[:, None] + ratio * sample_offsets
        if start:
            heads = np.interp(candidates[:, :hop], tts_positions, tts, left=0., right=0.)
            tail = out[start:start + hop]
            similarity = np.einsum("ij,j->i", heads, tail) / (
                np.linalg.norm(heads, axis=1) * np.linalg.norm(tail) + 1e-9
            )
            best = np.argmax(similarity - .08 * np.abs(offsets) / search)
        else:
            best = np.argmin(np.abs(offsets))
        block = np.interp(candidates[best], tts_positions, tts, left=0., right=0.)
        if start:
            out[start:start + hop] = out[start:start + hop] * (1 - weights) + block[:hop] * weights
        else:
            out[:hop] = block[:hop]
        out[start + hop:start + grain] = block[hop:]

    out = out[:target]
    starts = np.arange(0, target, frame)[:len(decoded.energy)]
    gains = []
    for start, energy in zip(starts, decoded.energy):
        rms = np.sqrt(np.mean(out[start:start + frame] ** 2))
        gains.append(np.clip(np.sqrt(energy / (rms + 1e-9)), .55, 1.8))
    envelope = np.interp(np.arange(target), starts + frame / 2, gains)
    return np.clip(out * envelope, -1, 1)

