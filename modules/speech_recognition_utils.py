"""Optional local Whisper adapter; failure is explicit and never replaced by canned text."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from .audio_utils import resample_audio

@lru_cache(maxsize=2)
def load_model(model_size="tiny.en"):
    try: from faster_whisper import WhisperModel
    except ImportError as exc: raise RuntimeError("Install the dependencies from requirements.txt.") from exc
    return WhisperModel(model_size, device="cpu", compute_type="int8")

def transcribe_local(x,sample_rate:int,model_size:str="tiny.en")->str:
    audio = resample_audio(np.asarray(x), sample_rate, 16000).astype(np.float32)
    if not audio.size or np.max(np.abs(audio)) < 1e-4:
        raise RuntimeError("The recording is silent.")
    model = load_model(model_size)
    segments, _ = model.transcribe(audio, language="en", vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    if not text: raise RuntimeError("ASR returned no speech")
    return text

