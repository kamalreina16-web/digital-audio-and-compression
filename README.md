# Digital Audio & Speech Compression Laboratory

A modular Streamlit laboratory for a fifth-year Multimedia course project. It demonstrates synthesis/MIDI, sampling and companding, predictive and differential codecs, educational ADPCM, and an experimental Semantic-MIDI speech representation. Measurements are computed from the selected source; the application does not ship fabricated benchmark values.

## Supported environment

- Windows 10/11, 64-bit
- Python 3.11 or 3.12 recommended (the tested dependency pins target Python 3.12)
- A browser with microphone permission for live recording

Python 3.13 is intentionally not the documented target because binary audio/ML packages often lag new interpreter releases.

## Installation (PowerShell)

```powershell
cd speech_compression_lab
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` for that terminal only.

## Presentation rehearsal and offline speech

The app opens on one demonstration screen. Choose a technique to show its visual, available audio, bitrate and quality. Open **Final comparison** for the table or **Advanced Details** for optional details. **More tools** in the sidebar opens the legacy slide demos and Engineering mode. See [the live demo guide](PRESENTATION_DEMO_GUIDE.md) for a 6:35 run.

All classical codecs work offline. Recognition uses faster-whisper and downloads the English Tiny model on first use. Windows synthesis uses the locally installed SAPI voice. To warm the recognizer while connected:

```powershell
python -c "from modules.speech_recognition_utils import load_model; load_model()"
```

Place your recording at `audio/reference_voice.wav`, select **Reference recording**, choose **Semantic-MIDI**, and click **Compress & Reconstruct Speech**. A successful run saves a local ZIP with the actual SM01 payload and both reconstructed WAVs. On a fresh session the app labels and displays that backup when its recording fingerprint matches. Test it offline before class. Engineering mode still offers manual transcript entry.

## Five tabs

1. FM/ADSR, band-limited oscillators, and an actual Standard MIDI File.
2. Filtered/unfiltered sampling, packed uniform PCM, μ-law and A-law.
3. Lossless prediction, SU/SD tokens, Huffman, DM/ADM, and closed-loop DPCM.
4. Backward-adaptive ADPCM, Wiener–Hopf analysis, blind listening, and a live benchmark.
5. Pitch/RMS/voicing extraction, compact `SM01` binary payload, independent decode, offline TTS and approximate transmitted-prosody application.

## Troubleshooting

- **`python.exe` opens the Store:** install Python 3.12 from python.org, enable “Add Python to PATH”, then use `py -3.12`.
- **Microphone unavailable:** grant browser microphone permission or upload a PCM WAV.
- **TTS creates no audio:** install/enable a Windows speech voice and restart the app.
- **Whisper model missing:** install the optional dependency and pre-download while online.
- **Slow interface:** use the 3-second demo, 40/80 ms Semantic frames, and trigger ASR/TTS only with their buttons.

## Tests

`python -m pytest -q` validates packed PCM sizing, companding inverses, exact lossless/Huffman reconstruction, synchronized DM/DPCM/ADPCM decoding, resampling, metrics, Semantic-MIDI packing, silence, and decoded-prosody reconstruction.

