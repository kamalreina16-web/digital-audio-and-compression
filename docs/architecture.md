# Architecture

The application has three layers: `modules/` contains stateless DSP and binary codecs, `ui/` contains five Streamlit views, and `app.py` owns the shared audio source and session invalidation. Source audio remains at its original sample rate for aliasing; a separate anti-aliased 8 kHz mono signal feeds speech codecs.

The default view dispatches to `ui/presentation.py` for the selected section only. Engineering mode dispatches to the existing detailed views. Deterministic source processing, PCM and differential reconstructions use bounded Streamlit caches. Whisper reuses the loaded model across runs. A successful Semantic-MIDI run on the reference recording writes the payload and both playback WAVs to a local archive indexed by the source WAV fingerprint.

## Data flow

`WAV/microphone/demo → decode + mono + validation → {original high-rate, 8 kHz speech} → codec encoder → bytes/indices → independent decoder → audio + metrics + plots`.

Changing the source SHA-256 fingerprint removes cached Semantic-MIDI, ASR, and TTS products so results cannot leak across recordings.

## Classical codecs

PCM packs indices bitwise behind a `PCM1` header. Predictive coding carries two initialization samples and residuals; Huffman payloads carry their codebook. DM/ADM synchronize estimates and step rules. DPCM and ADPCM make predictions exclusively from reconstructed samples. The ADPCM view distinguishes the 32 kbps four-bit residual rate from Python/container overhead and does not claim G.726 compliance.

## SM01 Semantic-MIDI format

The big-endian fixed header is `>4sBBHHHIfI`: magic/version, flags, pitch precision, energy precision, frame milliseconds, frame count, stored text byte count, original duration, and packed prosody byte count. Text is UTF-8 and optionally zlib-compressed. Every prosody frame stores one voiced bit, quantized MIDI-inspired pitch, and quantized RMS energy. The decoder needs only these bytes. Header, text, and prosody sizes are reported separately.

