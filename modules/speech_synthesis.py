"""Offline synthesis using a synchronous Windows SAPI file stream."""
from __future__ import annotations
from pathlib import Path
import tempfile
import sys
from .audio_utils import decode_wav

def synthesize_local(text:str):
    if not text.strip(): raise ValueError("text is empty")
    if sys.platform == "win32":
        import pythoncom
        from win32com.client import Dispatch

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tts.wav"
            pythoncom.CoInitialize()
            try:
                voice = Dispatch("SAPI.SpVoice")
                stream = Dispatch("SAPI.SpFileStream")
                stream.Open(str(path), 3, False)
                try:
                    voice.AudioOutputStream = stream
                    voice.Speak(text, 16)  # SVSFIsNotXML, synchronous
                finally:
                    stream.Close()
                del voice, stream
                result = decode_wav(path.read_bytes())
            finally:
                pythoncom.CoUninitialize()
        if not result.samples.size or not result.samples.any():
            raise RuntimeError("The installed SAPI voice returned empty audio.")
        return result
    try: import pyttsx3
    except ImportError as exc: raise RuntimeError("pyttsx3 is not installed") from exc
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"tts.wav"; engine=pyttsx3.init(); engine.save_to_file(text,str(path)); engine.runAndWait(); engine.stop()
        if not path.exists(): raise RuntimeError("local TTS engine did not create audio")
        return decode_wav(path.read_bytes())

