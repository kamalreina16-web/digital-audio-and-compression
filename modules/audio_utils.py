"""Audio decoding, validation, resampling and WAV serialization."""
from __future__ import annotations
from dataclasses import dataclass
from io import BytesIO
import wave
import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class AudioData:
    samples: np.ndarray
    sample_rate: int
    channels: int = 1
    source_bytes: int = 0

    @property
    def duration(self) -> float: return self.samples.size / self.sample_rate


def decode_wav(data: bytes) -> AudioData:
    with wave.open(BytesIO(data), "rb") as w:
        channels, rate, width, frames = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(frames)
    if width == 1: x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
    elif width == 2: x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768
    elif width == 4: x = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648
    else: raise ValueError(f"unsupported WAV sample width: {width * 8} bits")
    if channels > 1: x = x.reshape(-1, channels).mean(axis=1)
    return AudioData(sanitize(x), int(rate), channels, len(data))


def sanitize(x: np.ndarray, normalize: bool = False) -> np.ndarray:
    y = np.nan_to_num(np.asarray(x, dtype=np.float64).ravel())
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if normalize and peak > 0: y = y * (0.99 / peak)
    return np.clip(y, -1.0, 1.0)


def resample_audio(x: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    from math import gcd
    if source_rate <= 0 or target_rate <= 0: raise ValueError("sample rates must be positive")
    if source_rate == target_rate: return np.asarray(x, dtype=np.float64).copy()
    g = gcd(source_rate, target_rate)
    return sanitize(resample_poly(np.asarray(x), target_rate // g, source_rate // g))


def wav_bytes(x: np.ndarray, sample_rate: int) -> bytes:
    y = np.round(sanitize(x) * 32767).astype("<i2")
    out = BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sample_rate); w.writeframes(y.tobytes())
    return out.getvalue()


def demo_speech_like(sample_rate: int = 16000, duration: float = 3.0) -> AudioData:
    """Clearly labeled deterministic voiced/unvoiced demonstration signal."""
    t = np.arange(int(sample_rate * duration)) / sample_rate
    f0 = 125 + 28 * np.sin(2 * np.pi * 0.55 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sample_rate
    voiced = 0.35 * np.sin(phase) + 0.16 * np.sin(2 * phase) + 0.08 * np.sin(3 * phase)
    env = np.minimum(1, t / .12) * np.minimum(1, (duration - t) / .18)
    env *= (0.35 + 0.65 * (np.sin(2 * np.pi * .9 * t) ** 2))
    x = voiced * np.clip(env, 0, 1)
    x[(t > 1.25) & (t < 1.48)] = 0
    return AudioData(sanitize(x), sample_rate, 1, 0)

