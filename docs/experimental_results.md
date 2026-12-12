# Experimental results

## Presentation-mode offline smoke test

The one-button workflow ran on the public 11.000 s human-speech fixture from the [Whisper test suite](https://github.com/openai/whisper/blob/main/tests/jfk.flac) with model networking disabled. The 40 ms preset generated 574–577 bytes across runs with different transcript renderings, or 0.417–0.420 kbps. The prosody reconstruction lasted 11.000 s. Re-recognition recovered the encoded words from both reconstructions in the check. This machine check does not validate the original transcript against ground truth. Listening and prosody evaluation on the students’ reference recording are still pending. A fresh Streamlit test session successfully loaded the saved backup.

On the same clip, DPCM and frame-adaptive ADPCM ran at 32 kbps nominal and measured 12.02 and 15.92 dB SNR. Fixed and adaptive delta modulation measured 0.47 and 2.56 dB at 8 kbps. Uniform 8-bit PCM, μ-law and A-law measured 35.94, 37.92 and 38.16 dB on the full clip at 64 kbps. The interactive companding view measures its selected quiet excerpt separately.

The legacy JSON Huffman stream measured 457.29 kbps on this clip. The compact binary stream measured 108.19 kbps and recovered every 16-bit input sample. Its codebook occupied 9,756 bytes and the encoded residuals used 1,111,834 bits before byte padding. The measured rate includes the codebook, header, initial samples and padded data. For this clip, the result is below the 128 kbps rate of the 16-bit integer input. Codebook overhead and rate vary by recording.

## Original synthetic baseline

This historical baseline uses a labeled 3.000 s synthetic demonstration signal and the original fixed-predictor ADPCM. The current presentation uses frame-adaptive prediction. The students' reference WAV is still needed for a rehearsal with their speech.

| Codec | Actual/nominal payload | MSE | SQNR |
|---|---:|---:|---:|
| Packed 8-bit PCM (`PCM1`, including 9-byte header) | 24,009 B | 5.8568e-6 | 37.332 dB |
| 8-bit mathematical μ-law indices | 24,000 B | 5.1439e-6 | 37.896 dB |
| 4-bit closed-loop DPCM indices | 12,000 B / 32 kbps | 1.2998e-3 | 13.870 dB |
| 4-bit educational ADPCM indices | 12,000 B / 32 kbps | 7.6660e-5 | 26.163 dB |

For the suggested 66-character transcript, 40 ms frames, 7 pitch bits, 5 energy bits and zlib text, `SM01` measured **213 bytes = 0.568 kbps**. This is close to, but above, the 0.5 kbps research target. It is a format-size result on the demo signal, not a speech-quality or ASR result.

## Reproducible collection procedure

1. Select the final presentation WAV.
2. Open the ADPCM tab; download `benchmark.csv`.
3. In Semantic-MIDI, enter/verify the transcript, encode each desired frame/precision setting, and record the displayed payload components and bitrate.
4. Download each `.smidi` file and reconstructed WAV from the browser where offered.
5. Record hardware, Python version, model name, source duration, and whether transcript was ASR or manual.

Interpret residual entropy from the actual signal, distinguish nominal residual rate from total bytes, and report Semantic-MIDI rates even when they miss 0.5 kbps. Manual listening/microphone checks and WER against a human-verified reference remain required before presentation.

