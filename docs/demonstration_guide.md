# 20-minute demonstration guide

## Before class

Run the tests, launch the app, record microphone permission, and cache Whisper if it will be used. Prepare one clean 3–5 second English WAV plus the built-in labeled demo. Do not rely on classroom internet.

## Live sequence

1. **Source (1 min):** select the uploaded voice, point out original rate versus the separate 8 kHz codec signal.
2. **Synthesis/MIDI (2 min):** raise FM index to show new sidebands; play ADSR output; download MIDI and compare its actual bytes with rendered WAV bytes.
3. **PCM/companding (4 min):** compare filter on/off at 4 kHz; move PCM from 4 to 12 bits and relate measured versus theoretical SQNR; compare the quiet-sample transfer curves.
4. **Prediction/differential (4 min):** show residual entropy, exact integer reconstruction and Huffman payload; move DM step from 0.005 to 0.10 to contrast overload and granular noise; show independent DPCM consistency.
5. **ADPCM (3 min):** state “educational, not G.726,” play blind A/B, reveal labels, and export the freshly computed benchmark CSV.
6. **Semantic-MIDI (5 min):** use the verified transcript/ASR, encode at 40 ms with 7 pitch and 5 energy bits, quote the measured (not target) bitrate, download and re-upload `speech.smidi`, synthesize, then compare text-only versus prosody-enhanced audio.
7. **Conclusion (1 min):** PCM/ADPCM preserve waveforms; Semantic-MIDI preserves linguistic content with approximate prosody, trading identity, background audio, latency, and recognition reliability for bitrate.

If ASR or TTS fails, state the failure, use a manually verified transcript, and do not claim live ASR. The codec and binary download remain demonstrable.

