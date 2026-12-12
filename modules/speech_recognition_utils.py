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
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-4:
        raise RuntimeError("The recording is silent.")
    # Browser microphone recordings can be very quiet. Normalize speech before
    # Whisper's voice-activity detector so short, low-level clips are not lost.
    if peak < 0.8:
        audio = audio * (0.8 / peak)
    model = load_model(model_size)
    for use_vad in (True, False):
        segments, _ = model.transcribe(audio, language="en", vad_filter=use_vad,
                                       beam_size=5, condition_on_previous_text=False)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if text:
            return text
    raise RuntimeError(
        "No words were recognized. Record a clear English sentence for 4–8 seconds, "
        "speak close to the microphone, then try again."
    )

