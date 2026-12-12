"""Offline synthesis using a synchronous Windows SAPI file stream."""
from __future__ import annotations
from pathlib import Path
import tempfile
import sys
import shutil
import subprocess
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
    # On headless Linux hosts (including Streamlit Cloud), pyttsx3's event-loop
    # file writer can finish without creating its WAV. Use eSpeak NG's native
    # file-output mode instead; send text over stdin so punctuation is safe.
    if sys.platform.startswith("linux"):
        executable = shutil.which("espeak-ng")
        if executable:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "tts.wav"
                completed = subprocess.run(
                    [executable, "-w", str(path), "--stdin"],
                    input=text + "\n", text=True, capture_output=True, timeout=45,
                )
                if completed.returncode != 0:
                    details = completed.stderr.strip() or completed.stdout.strip()
                    raise RuntimeError(f"eSpeak NG synthesis failed: {details}")
                if not path.is_file() or path.stat().st_size < 44:
                    raise RuntimeError("eSpeak NG did not create a valid WAV file.")
                result = decode_wav(path.read_bytes())
                if not result.samples.size or not result.samples.any():
                    raise RuntimeError("eSpeak NG returned empty audio.")
                return result
    try: import pyttsx3
    except ImportError as exc: raise RuntimeError("pyttsx3 is not installed") from exc
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"tts.wav"; engine=pyttsx3.init(); engine.save_to_file(text,str(path)); engine.runAndWait(); engine.stop()
        if not path.exists(): raise RuntimeError("local TTS engine did not create audio")
        return decode_wav(path.read_bytes())

