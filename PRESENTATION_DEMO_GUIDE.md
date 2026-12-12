# 6:35 simulation

Use the same short English recording throughout. Upload a WAV, record live, or place the file at `audio/reference_voice.wav` and choose **Reference recording**. Before class, run **Compress & Reconstruct Speech** on the reference recording to save an offline backup. Check its transcript and listen to the result.

| Time | Choose from the dropdown | Show and say |
|---:|---|---|
| 0:25 | FM & MIDI | Move the modulation index and play the FM sound. Point to the ADSR envelope and actual MIDI versus WAV sizes. |
| 0:25 | Sampling and aliasing | Turn the filter off and on. Point to the 3 kHz output peak and how the filter suppresses it. |
| 0:30 | Uniform PCM | Switch from 8 to 4 bits. Point to the larger steps, the lower bitrate, and the measured SQNR. |
| 0:40 | μ-law PCM and A-law PCM | Point to the steep curves near zero. Play the quiet excerpt through uniform PCM and a compander. Both use 64 kbps. |
| 0:25 | Lossless prediction + Huffman | Compare the histograms and point to exact sample recovery. Read the measured rate. A short recording can still expand due to the codebook. |
| 0:20 | DPCM | Point to the reconstructed waveform and 32 kbps rate. Play the reconstruction briefly. |
| 0:30 | Delta modulation | Use about 0.005 on the steep ramp, then about 0.15 on the flat region. Point to the lag and the chatter. |
| 0:25 | Adaptive delta modulation | Compare the two staircases and read the measured SNRs. |
| 0:30 | ADPCM | Compare DPCM and ADPCM at 32 kbps. Read the SNRs and point to the 50% nominal reduction versus 64 kbps PCM. |
| 2:00 | Semantic-MIDI | Run the button or use the labeled backup. Point to the transcript, pitch and energy. Play the reconstructed speech and read the actual bitrate and ratio. |
| 0:25 | Final comparison | Expand the table. Identify the closest lossy waveform and the lowest bitrate on your chosen recording. |

Keep **Advanced Details** closed during the timed demo. The blind listening test is available there for ADPCM. The 0.45 kbps figure on the slides is a design target. The demo's 32 kbps ADPCM is educational. It refits its first-order predictor from each previous decoded 20 ms frame and adapts the quantizer step.
