# Algorithms and defensible talking points

## Synthesis and MIDI

FM evaluates `A(t) cos(2πfct + I cos(2πfmt))`. ADSR is piecewise linear and rejects phase sums longer than the signal. Square, triangle and sawtooth oscillators use only harmonics below Nyquist. The MIDI writer emits tempo, program change, Note On, Note Off and end-of-track events. MIDI is symbolic music data, not speech-waveform compression.

## Sampling, PCM and companding

Filtered downsampling uses a polyphase anti-aliasing resampler. The filter-off path samples by time interpolation without an implicit low-pass filter, exposing aliases. A mid-rise N-bit quantizer maps `[-1,1]` into `2^N` indices, packs exactly N bits/index, and independently decodes bin centers. The `6.02N + 1.76 dB` formula is only the ideal full-scale sinusoid result.

μ-law applies `sign(x) ln(1+μ|x|)/ln(1+μ)` and its exponential inverse. A-law implements both branches around `1/A`. Companding reallocates levels toward quiet samples; at equal bit depth it does not lower bitrate.

## Prediction, Huffman, DM and DPCM

The integer predictor is `floor((x[n-1]+x[n-2])/2)`. Two initial samples make decoding unambiguous. Following slide 13, each SU adds 32, each SD subtracts 32, and the final symbol is between −15 and 16. For example, 100 becomes SU, SU, SU, 4. The original HUF1 format wrote each codeword as text in JSON. HUF2 stores compressed binary symbol/length pairs and rebuilds canonical Huffman codes at the decoder. Reported size includes the two starting samples, codebook, packet header and padded bitstream.

DM sends one comparison bit per sample. A small fixed step causes slope overload; a large step causes granular noise. ADM multiplies the step after equal consecutive bits and divides it after direction changes, with bounds; encoder and decoder run the identical update.

Closed-loop DPCM predicts from reconstructed samples, quantizes the residual, and feeds the same reconstruction back to encoder state. This avoids an encoder-only predictor trajectory.

## ADPCM and Wiener–Hopf

The educational ADPCM refits its first-order predictor every 20 ms using the same previous reconstructed frame on both sides. That frame supplies autocorrelations for the regularized Wiener–Hopf solve `R a = r`. The bounded quantizer step is updated from transmitted code magnitude. The demo assumes that both sides know the starting parameters, frame size and sample count. No predictor coefficients are sent, so four residual bits per sample give a nominal 32 kbps at 8 kHz. This implementation demonstrates backward adaptation and does not implement the G.726 bitstream.

## Semantic-MIDI

Frames measure RMS and estimate F0 by autocorrelation over 60–400 Hz with energy and correlation-strength voicing tests. Voiced pitch maps to `69+12 log2(F0/440)`. The `SM01` payload packs text and per-frame voicing, pitch and energy. Independent decoding recovers the duration and contours. A waveform-similarity overlap-add step stretches local TTS to the transmitted duration. Decoded pitch controls bounded resampling within each grain. A smoothed gain curve follows the decoded RMS targets. This method approximates prosody using the installed synthesizer's voice.

Waveform MSE is meaningful for waveform codecs but misleading for new TTS speech. Semantic evaluation should emphasize verified transcript/WER, duration, aligned pitch/energy correlation, listening, latency, and actual payload bitrate.

