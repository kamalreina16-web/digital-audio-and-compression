"""Minimal Standard MIDI File writer plus matching sine renderer."""
from __future__ import annotations
from io import BytesIO
import struct, wave
import numpy as np
from .audio_utils import wav_bytes

def _varlen(value:int)->bytes:
    buf=[value&0x7f]; value >>= 7
    while value: buf.append((value&0x7f)|0x80); value >>= 7
    return bytes(reversed(buf))

def create_midi(notes:list[tuple[int,int,float]], program:int=0, bpm:int=120, channel:int=0)->bytes:
    """notes are (MIDI pitch, velocity, duration beats), sequential."""
    tpq=480; track=bytearray(b"\x00\xff\x51\x03"+int(60_000_000/bpm).to_bytes(3,"big"))
    track += b"\x00"+bytes([0xC0|channel,program])
    for pitch,velocity,beats in notes:
        track += b"\x00"+bytes([0x90|channel,pitch,velocity])
        track += _varlen(max(1,int(beats*tpq)))+bytes([0x80|channel,pitch,0])
    track += b"\x00\xff\x2f\x00"
    return b"MThd"+struct.pack(">IHHH",6,0,1,tpq)+b"MTrk"+struct.pack(">I",len(track))+track

def render_notes(notes:list[tuple[int,int,float]], bpm:int=120, sample_rate:int=16000)->np.ndarray:
    chunks=[]
    for pitch,velocity,beats in notes:
        dur=beats*60/bpm; t=np.arange(int(dur*sample_rate))/sample_rate; freq=440*2**((pitch-69)/12)
        env=np.minimum(1,t/.02)*np.minimum(1,np.maximum(0,(dur-t)/.08))
        chunks.append((velocity/127)*.6*np.sin(2*np.pi*freq*t)*env)
    return np.concatenate(chunks) if chunks else np.zeros(0)

