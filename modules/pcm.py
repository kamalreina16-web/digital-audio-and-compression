"""Uniform mid-rise PCM with independently decodable packed indices."""
from __future__ import annotations
from dataclasses import dataclass
import struct
import numpy as np


@dataclass(frozen=True)
class PCMEncoded:
    bits: int
    length: int
    indices: np.ndarray
    payload: bytes


def quantize(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    if not 2 <= bits <= 16: raise ValueError("bits must be 2..16")
    levels = 1 << bits
    idx = np.clip(np.floor((np.clip(x, -1, 1) + 1) * levels / 2), 0, levels - 1).astype(np.uint16)
    return idx, (idx.astype(np.float64) + 0.5) * 2 / levels - 1


def pack_indices(indices: np.ndarray, bits: int) -> bytes:
    out = bytearray(); acc = 0; nbits = 0
    for value in np.asarray(indices).ravel():
        acc = (acc << bits) | int(value); nbits += bits
        while nbits >= 8:
            nbits -= 8; out.append((acc >> nbits) & 255); acc &= (1 << nbits) - 1
    if nbits: out.append((acc << (8 - nbits)) & 255)
    return bytes(out)


def unpack_indices(payload: bytes, bits: int, length: int) -> np.ndarray:
    out = []; acc = 0; nbits = 0
    for byte in payload:
        acc = (acc << 8) | byte; nbits += 8
        while nbits >= bits and len(out) < length:
            nbits -= bits; out.append((acc >> nbits) & ((1 << bits) - 1)); acc &= (1 << nbits) - 1
    if len(out) != length: raise ValueError("truncated PCM payload")
    return np.asarray(out, dtype=np.uint16)


def encode(x: np.ndarray, bits: int) -> PCMEncoded:
    idx, _ = quantize(x, bits); body = pack_indices(idx, bits)
    return PCMEncoded(bits, idx.size, idx, struct.pack(">4sBI", b"PCM1", bits, idx.size) + body)


def decode(payload: bytes) -> np.ndarray:
    magic, bits, length = struct.unpack(">4sBI", payload[:9])
    if magic != b"PCM1": raise ValueError("not PCM1")
    idx = unpack_indices(payload[9:], bits, length)
    return (idx.astype(np.float64) + 0.5) * 2 / (1 << bits) - 1

