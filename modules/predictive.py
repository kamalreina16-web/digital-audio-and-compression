"""Lossless predictive coding, signed mapping, and canonical Huffman coding."""
from __future__ import annotations
from collections import Counter
import heapq, json, struct, zlib
import numpy as np


def zigzag_encode(v: int) -> int: return 2 * v if v >= 0 else -2 * v - 1
def zigzag_decode(u: int) -> int: return u // 2 if u % 2 == 0 else -(u + 1) // 2


def predictive_encode(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(samples, dtype=np.int32).ravel()
    init = x[:2].copy(); residual = np.empty(max(0, x.size - 2), np.int32)
    for n in range(2, x.size): residual[n - 2] = x[n] - ((int(x[n-1]) + int(x[n-2])) // 2)
    return init, residual


def predictive_decode(init: np.ndarray, residual: np.ndarray) -> np.ndarray:
    r = np.asarray(residual, np.int32).ravel(); out = [int(v) for v in np.asarray(init, np.int32)]
    for e in r: out.append((out[-1] + out[-2]) // 2 + int(e))
    return np.asarray(out, np.int32)


def su_sd_tokens(residual: np.ndarray) -> list[str]:
    """Unambiguous course-friendly tokens: SU:k means +k, SD:k means -k."""
    return [f"SU:{int(e)}" if e >= 0 else f"SD:{-int(e)}" for e in residual]


def shift32_tokens(value: int) -> tuple[str | int, ...]:
    """Use signed shifts of 32 and a final symbol in the deck's −15…16 range."""
    shifts, remainder = divmod(int(value) + 15, 32)
    return ("SU" if shifts >= 0 else "SD",) * abs(shifts) + (remainder - 15,)


def decode_shift32(tokens: tuple[str | int, ...]) -> int:
    if not tokens or not isinstance(tokens[-1], int) or not -15 <= tokens[-1] <= 16:
        raise ValueError("A final integer symbol from −15 to 16 is required.")
    shifts = {"SU": 32, "SD": -32}
    return sum(shifts[token] for token in tokens[:-1]) + tokens[-1]


def build_huffman(symbols: np.ndarray) -> dict[int, str]:
    counts = Counter(map(int, np.asarray(symbols).ravel()))
    if not counts: return {}
    heap = []; serial = 0
    for s, c in sorted(counts.items()): heapq.heappush(heap, (c, serial, s)); serial += 1
    if len(heap) == 1: return {next(iter(counts)): "0"}
    while len(heap) > 1:
        a = heapq.heappop(heap); b = heapq.heappop(heap)
        heapq.heappush(heap, (a[0] + b[0], serial, (a[2], b[2]))); serial += 1
    codes: dict[int, str] = {}
    def walk(node, prefix):
        if isinstance(node, int): codes[node] = prefix or "0"
        else: walk(node[0], prefix + "0"); walk(node[1], prefix + "1")
    walk(heap[0][2], "")
    return codes


def huffman_encode(symbols: np.ndarray) -> bytes:
    x = np.asarray(symbols, np.int32).ravel(); codes = build_huffman(x)
    bits = "".join(codes[int(v)] for v in x); pad = (-len(bits)) % 8; bits += "0" * pad
    body = bytes(int(bits[i:i+8], 2) for i in range(0, len(bits), 8))
    header = json.dumps({"n": int(x.size), "bits": len(bits)-pad, "codes": {str(k): v for k,v in codes.items()}}, separators=(",", ":")).encode()
    return struct.pack(">4sI", b"HUF1", len(header)) + header + body


def huffman_decode(payload: bytes) -> np.ndarray:
    magic, hlen = struct.unpack(">4sI", payload[:8])
    if magic != b"HUF1": raise ValueError("not HUF1")
    meta = json.loads(payload[8:8+hlen]); reverse = {v: int(k) for k,v in meta["codes"].items()}
    bits = "".join(f"{b:08b}" for b in payload[8+hlen:])[:meta["bits"]]
    out=[]; token=""
    for bit in bits:
        token += bit
        if token in reverse: out.append(reverse[token]); token=""
    if len(out) != meta["n"]: raise ValueError("invalid Huffman payload")
    return np.asarray(out, np.int32)


def _canonical(lengths: dict[int, int]) -> dict[int, str]:
    codes = {}
    value = previous = 0
    for symbol, length in sorted(lengths.items(), key=lambda item: (item[1], item[0])):
        value <<= length - previous
        codes[symbol] = format(value, f"0{length}b")
        value += 1
        previous = length
    return codes


def _pack_code_lengths(lengths: dict[int, int]) -> bytes:
    table = bytearray()
    previous = 0
    for symbol, length in sorted(lengths.items()):
        delta = zigzag_encode(symbol - previous)
        while delta >= 128:
            table.append((delta & 127) | 128)
            delta >>= 7
        table.extend((delta, length))
        previous = symbol
    return zlib.compress(table)


def _unpack_code_lengths(compressed: bytes) -> dict[int, int]:
    raw = iter(zlib.decompress(compressed))
    lengths = {}
    symbol = 0
    for byte in raw:
        delta = byte & 127
        shift = 7
        while byte & 128:
            byte = next(raw, -1)
            if byte < 0 or shift > 35:
                raise ValueError("Invalid Huffman codebook delta")
            delta |= (byte & 127) << shift
            shift += 7
        symbol += zigzag_decode(delta)
        length = next(raw, 0)
        if not length or symbol in lengths:
            raise ValueError("Invalid Huffman codebook entry")
        lengths[symbol] = length
    return lengths


def compact_huffman_encode(symbols: np.ndarray) -> tuple[bytes, int, int]:
    """Return the HUF2 packet, compressed codebook bytes, and unpadded data bits."""
    source = np.asarray(symbols, np.int32).ravel()
    lengths = {symbol: len(code) for symbol, code in build_huffman(source).items()}
    table = _pack_code_lengths(lengths)
    codes = _canonical(lengths)
    stream = "".join(codes[int(symbol)] for symbol in source)
    count = len(stream)
    stream += "0" * (-count % 8)
    data = bytes(int(stream[offset:offset+8], 2) for offset in range(0, len(stream), 8))
    header = struct.pack(">4sIII", b"HUF2", len(table), count, source.size)
    return header + table + data, len(table), count


def compact_huffman_decode(payload: bytes) -> np.ndarray:
    magic, table_size, bit_count, size = struct.unpack(">4sIII", payload[:16])
    if magic != b"HUF2" or len(payload) != 16 + table_size + (bit_count+7)//8:
        raise ValueError("Invalid HUF2 stream")
    lengths = _unpack_code_lengths(payload[16:16+table_size])
    reverse = {code: symbol for symbol, code in _canonical(lengths).items()}
    result = []
    prefix = ""
    stream = "".join(f"{byte:08b}" for byte in payload[16+table_size:])
    for bit in stream[:bit_count]:
        prefix += bit
        if prefix in reverse:
            result.append(reverse[prefix])
            prefix = ""
    if prefix or len(result) != size:
        raise ValueError("Invalid HUF2 data")
    return np.asarray(result, dtype=np.int32)

