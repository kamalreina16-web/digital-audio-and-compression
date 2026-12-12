"""Compact presentation views. Only the selected experiment is rendered."""
from pathlib import Path
from io import BytesIO
from secrets import randbelow
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from modules import adpcm as adpcm_codec, dpcm, pcm, semantic_midi
from modules.audio_utils import decode_wav, resample_audio, wav_bytes
from modules.companding import a_compress, companded_roundtrip, mu_compress
from modules.delta_modulation import decode as decode_dm, encode_decode as encode_dm
from modules.metrics import actual_bitrate, entropy, snr_db
from modules.midi_utils import create_midi, render_notes
from modules.predictive import compact_huffman_decode, compact_huffman_encode, huffman_encode, predictive_decode, predictive_encode
from modules.speech_recognition_utils import transcribe_local
from modules.speech_synthesis import synthesize_local
from modules.synthetic import adsr, fm
from modules.visualization import waveform

SR = 8000
BLUE, GREEN, ORANGE = "#2563eb", "#16a34a", "#ea580c"


def chart(fig, height=210):
    fig.update_layout(height=height, margin=dict(l=18, r=18, t=34, b=16),
                      legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, use_container_width=True)


def plot_signals(signals, rate, title="", height=210, staircase=False):
    fig = waveform(signals, rate, title)
    if staircase:
        fig.data[1].line.shape = "hv"
    chart(fig, height)


def audio_clips(clips, rate=SR):
    for column, (name, audio) in zip(st.columns(len(clips)), clips):
        column.caption(name)
        column.audio(audio if isinstance(audio, bytes) else wav_bytes(audio, rate), format="audio/wav")


def synthetic():
    st.header("Synthetic Audio & MIDI")
    st.caption("MIDI stores musical instructions in place of audio samples.")
    controls = st.columns(2)
    index = controls[0].slider("Modulation index", 0.0, 8.0, 2.0)
    presets = {"Sharp sound": (.02, .12, .48, .14),
               "Soft sound": (.23, .25, .62, .32),
               "Long release": (.06, .2, .68, .88)}
    preset = controls[1].selectbox("ADSR preset", presets)
    rate = 16000
    carrier = fm(440, 110, 0, 2, rate)
    modulated = fm(440, 110, index, 2, rate)
    envelope = adsr(rate, 2, *presets[preset])
    left, right = st.columns(2)
    with left:
        st.caption("Carrier and FM signal")
        fig = waveform({"Carrier": carrier[:240], "FM signal": modulated[:240]}, rate, "")
        fig.data[0].line.color, fig.data[1].line.color = BLUE, GREEN
        chart(fig, 180)
    with right:
        st.caption("ADSR amplitude envelope")
        plot_signals({"Reconstructed": envelope}, rate, height=180)
    notes = [(60, 92, 1), (64, 100, 1), (67, 106, 1), (72, 110, 2)]
    midi = create_midi(notes)
    melody = wav_bytes(render_notes(notes, sample_rate=rate), rate)
    cols = st.columns(3)
    cols[0].metric("MIDI file", f"{len(midi):,} B")
    cols[1].metric("WAV file", f"{len(melody):,} B")
    cols[2].metric("WAV / MIDI", f"{len(melody)/len(midi):.0f}×")
    audio_clips([("FM with ADSR", modulated * envelope), ("Same notes as the MIDI file", melody)], rate)


def experiment(key, options):
    return st.radio("Experiment", options, horizontal=True, key=key, label_visibility="collapsed")


def digitization(x):
    st.header("PCM & Companding")
    choice = experiment("pcm_demo", ["Aliasing", "Uniform PCM", "Companding"])
    if choice == "Aliasing":
        aliasing()
    elif choice == "Uniform PCM":
        bits = st.radio("Bit depth", [4, 8, 12], index=1, horizontal=True)
        y = uniform(x, bits)
        cols = st.columns(2)
        cols[0].metric("Nominal bitrate", f"{bits*8} kbps")
        cols[1].metric("Reconstruction SQNR", f"{snr_db(x,y):.1f} dB")
        start = loud_window(x)
        sl = slice(start, start + 128)
        plot_signals({"Original": x[sl], "Reconstructed": y[sl]}, SR, staircase=True)
        st.caption("A short excerpt shows the quantization steps. Lower bit depth saves bits per sample.")
        audio_clips([("Original speech", x), ("Uniform PCM", y)])
    else:
        companding(x)


def loud_window(x):
    return max(0, min(int(np.argmax(np.abs(x))) - 48, len(x) - 128))


@st.cache_data(max_entries=12, show_spinner=False)
def uniform(x, bits):
    return pcm.decode(pcm.encode(x, bits).payload)


def alias_demo(filtered):
    source_rate = 48000
    original = .7 * np.sin(2 * np.pi * 5000 * np.arange(source_rate // 2) / source_rate)
    sampled = resample_audio(original, source_rate, SR) if filtered else original[::6]
    return source_rate, original, sampled


def aliasing():
    st.caption("Sampling a 5 kHz tone at 8 kHz folds it to 3 kHz unless a filter removes it first.")
    filtered = st.toggle("Anti-aliasing filter", False)
    original_rate, x, y = alias_demo(filtered)
    st.caption("Input 5 kHz · Sampling 8 kHz · Nyquist 4 kHz · Expected alias 3 kHz")
    fig = go.Figure()
    for label, signal, rate, color in [("Input", x, original_rate, BLUE), ("Sampled", y, SR, GREEN)]:
        win = np.hanning(len(signal))
        db = 20 * np.log10(np.maximum(2 * np.abs(np.fft.rfft(win*signal)) / win.sum(), 1e-6))
        hz = np.fft.rfftfreq(len(signal), 1/rate)
        show = hz <= 6000
        fig.add_scatter(x=hz[show]/1000, y=db[show], name=label, line_color=color)
        if label == "Sampled":
            alias_level = db[np.argmin(np.abs(hz - 3000))]
    fig.update_xaxes(title="Frequency (kHz)", range=[0, 6])
    fig.update_yaxes(title="Amplitude (dBFS)", range=[-85, 2])
    fig.add_vline(x=4, line_dash="dot", line_color=ORANGE)
    chart(fig, 250)
    st.markdown(f"**8 kHz sampling** · **3 kHz alias at {alias_level:.1f} dBFS**")
    audio_clips([("Input tone", wav_bytes(x, original_rate)), ("Sampled tone", y)])


def companding(x):
    size = min(SR, len(x))
    starts = np.arange(0, len(x) - size + 1, max(1, size // 4))
    rms = np.array([np.sqrt(np.mean(x[i:i+size]**2)) for i in starts])
    eligible = np.flatnonzero(rms > max(1e-5, rms.max() * .12))
    start = starts[eligible[np.argmin(rms[eligible])]] if len(eligible) else 0
    quiet = x[start:start+size]
    uniform_audio = uniform(quiet, 8)
    mu_audio = companded_roundtrip(quiet, 8, "mu")[1]
    law_audio = companded_roundtrip(quiet, 8, "a")[1]
    st.caption(f"Quiet excerpt {start/SR:.2f}–{(start+size)/SR:.2f} s · 8 bits and 64 kbps for each codec")
    cols = st.columns(3)
    for col, (name, output) in zip(cols, [("Uniform PCM", uniform_audio), ("μ-law", mu_audio), ("A-law", law_audio)]):
        value = f"{snr_db(quiet,output):.1f} dB" if np.any(quiet) else "Unavailable"
        col.metric(f"{name} SQNR", value)
    audio_clips([("Original", quiet), ("Uniform PCM", uniform_audio), ("μ-law", mu_audio), ("A-law", law_audio)])
    st.write("Companding gives quiet amplitudes finer quantization steps at the same bitrate.")


@st.cache_data(max_entries=8, show_spinner=False)
def dpcm_samples(x):
    encoded = dpcm.encode(x)
    return dpcm.decode(encoded.indices)


@st.cache_data(max_entries=8, show_spinner=False)
def adpcm_samples(x):
    frame_size = SR // 50
    encoded = adpcm_codec.encode(x, frame_size=frame_size)
    body = pcm.pack_indices(encoded.indices, 4)
    indices = pcm.unpack_indices(body, 4, len(x))
    return adpcm_codec.decode(indices, frame_size=frame_size), len(body)


def predictive(x):
    st.header("Predictive & Differential Coding")
    choice = experiment("pred_demo", ["Temporal redundancy", "DPCM", "Delta modulation"])
    if choice == "Temporal redundancy":
        samples = np.rint(x * 32767).astype(np.int32)
        init, residual = predictive_encode(samples)
        edge = max(1, int(np.max(np.abs(samples))), int(np.max(np.abs(residual))))
        bins = np.linspace(-edge, edge, 81)
        cols = st.columns(2)
        for col, (name, values, color) in zip(cols, [("Original samples", samples, BLUE), ("Prediction residuals", residual, ORANGE)]):
            with col:
                st.metric(f"{name} entropy", f"{entropy(values):.2f} bits/symbol")
                counts, _ = np.histogram(values, bins)
                fig = go.Figure(go.Bar(x=(bins[1:]+bins[:-1])/2, y=counts/counts.sum(), marker_color=color))
                fig.update_xaxes(range=[-edge, edge], title="Integer sample units")
                fig.update_yaxes(title="Fraction of values")
                chart(fig)
        exact = np.array_equal(samples, predictive_decode(init, residual))
        st.write(f"Exact lossless reconstruction · **{'Verified' if exact else 'Failed'}**")
    elif choice == "DPCM":
        y = dpcm_samples(x)
        cols = st.columns(2)
        cols[0].metric("Nominal bitrate", "32 kbps")
        cols[1].metric("Reconstruction SNR", f"{snr_db(x,y):.1f} dB")
        start = loud_window(x)
        sl = slice(start, start + 128)
        plot_signals({"Original": x[sl], "Reconstructed": y[sl]}, SR)
        audio_clips([("Original speech", x), ("Four-bit DPCM", y)])
    else:
        delta()


def delta():
    presets = {"Small step · Slope overload": .006, "Balanced step": .035, "Large step · Granular noise": .16}
    preset = st.radio("Step size Δ", presets, index=1, horizontal=True)
    step = presets[preset]
    t = np.arange(200)
    target = np.interp(t, [0, 25, 48, 85, 105, 145, 164, 199], [0, 0, .68, .68, -.43, -.43, .05, .05])
    fixed = decode_dm(encode_dm(target, step).bits, step)
    adaptive = decode_dm(encode_dm(target, step, True).bits, step, True)
    st.caption(f"Δ = {step:g} · One bit per sample · Nominal speech rate 8 kbps")
    left, right = st.columns(2)
    for col, (label, result) in zip((left,right), [("Fixed DM", fixed), ("Adaptive DM", adaptive)]):
        with col:
            st.caption(label)
            plot_signals({"Original": target, "Reconstructed": result}, SR, staircase=True)
    st.write("Compare the steep ramps and flat regions as you change the step.")


def adpcm(x):
    st.header("ADPCM")
    cols = st.columns(3)
    for col, (label, value) in zip(cols, [("PCM nominal", "64 kbps"), ("ADPCM residual", "32 kbps"), ("Nominal reduction", "50%")]):
        col.metric(label, value)
    y, packed_size = adpcm_samples(x)
    st.caption(f"At 32 kbps · DPCM {snr_db(x,dpcm_samples(x)):.1f} dB SNR · ADPCM {snr_db(x,y):.1f} dB SNR")
    st.caption(f"Packed residual: {packed_size:,} B. The decoder refits the predictor from its previous reconstructed 20 ms frame.")
    blind_test(x, y)


def blind_test(x, y):
    if "blind_order_presentation" not in st.session_state:
        st.session_state.blind_order_presentation = randbelow(2)
    names = ["ADPCM", "μ-law PCM"]
    clips = [y, companded_roundtrip(x, 8, "mu")[1]]
    first = st.session_state.blind_order_presentation
    audio_clips([("Clip A", clips[first]), ("Clip B", clips[1-first])])
    cols = st.columns(2)
    if cols[0].button("Reveal codecs"):
        st.session_state.blind_reveal = True
    if cols[1].button("New blind test"):
        st.session_state.blind_order_presentation = 1-first
        st.session_state.blind_reveal = False
        st.rerun()
    if st.session_state.get("blind_reveal"):
        st.write(f"Clip A · {names[first]} | Clip B · {names[1-first]}")


def reference_backup(path, result=None):
    if result is None:
        with ZipFile(path) as archive:
            return tuple(archive.read(name) for name in ("speech.smidi", "text-only.wav", "text-prosody.wav"))
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, content in zip(("speech.smidi", "text-only.wav", "text-prosody.wav"), result):
            archive.writestr(name, content)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(buffer.getvalue())
    temporary.replace(path)


def get_semantic_result(x, fingerprint, has_recording, reference_dir, show_button, label):
    cache_path = reference_dir / f"semantic-v2-{fingerprint}.zip" if reference_dir else None
    if not has_recording:
        if show_button:
            st.info("Upload or record speech to try Semantic-MIDI.")
        return None
    if show_button and st.button(label, type="primary"):
        st.session_state.pop("presentation_error", None)
        st.session_state.pop("presentation_result", None)
        with st.status("Recognizing speech…") as status:
            try:
                words = transcribe_local(x, SR)
                status.update(label="Extracting pitch and energy and packing the payload…")
                pitch, energy, voiced = semantic_midi.extract_prosody(x, SR, 40)
                payload = semantic_midi.encode(words, len(x)/SR, 40, pitch, energy, voiced,
                                               compress_text=False)
                decoded = semantic_midi.decode(payload)
                status.update(label="Synthesizing from the decoded words and prosody…")
                voice = synthesize_local(decoded.text)
                base = resample_audio(voice.samples, voice.sample_rate, SR)
                shaped = semantic_midi.apply_prosody(base, SR, decoded)
                result = (payload, wav_bytes(base, SR), wav_bytes(shaped, SR))
                st.session_state.presentation_result = result
                status.update(label="Compression and reconstruction complete", state="complete", expanded=False)
                if cache_path:
                    try:
                        reference_backup(cache_path, result)
                    except OSError as exc:
                        st.warning(f"Reference backup could not be saved · {exc}")
            except Exception as exc:
                status.update(label="Live processing failed", state="error")
                st.session_state.presentation_error = str(exc)
    if show_button and st.session_state.get("presentation_error"):
        st.error(st.session_state.presentation_error)
    result = st.session_state.get("presentation_result")
    if result is None and cache_path and cache_path.is_file():
        try:
            result = reference_backup(cache_path)
            if show_button:
                st.caption("Playing the saved reconstruction.")
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            if show_button:
                st.warning(f"Reference backup unavailable · {exc}")
    return result


def semantic(x, fingerprint, has_recording, reference_dir: Path | None):
    st.header("Semantic-MIDI")
    st.caption("Send the words and approximate pitch, loudness and timing.")
    st.markdown("**1 · Original speech**")
    st.audio(wav_bytes(x, SR), format="audio/wav")
    result = get_semantic_result(x, fingerprint, has_recording, reference_dir, True,
                                 "Compress & Reconstruct Speech")
    if result:
        payload, base_wav, shaped_wav = result
        decoded = semantic_midi.decode(payload)
        st.markdown("**2 · Extracted information**")
        st.write(decoded.text)
        cols = st.columns(2)
        t = (np.arange(len(decoded.pitch_hz)) + .5) * decoded.frame_ms / 1000
        for col, values, units, label in [
            (cols[0], np.where(decoded.voiced, decoded.pitch_hz, np.nan), "Pitch (Hz)", "Voiced pitch"),
            (cols[1], decoded.energy, "RMS amplitude", "Energy envelope"),
        ]:
            with col:
                st.caption(label)
                fig = go.Figure(go.Scatter(x=t, y=values, mode="lines+markers", line_color=GREEN))
                fig.update_xaxes(title="Time (s)")
                fig.update_yaxes(title=units)
                chart(fig, 155)
        st.caption("Contours show the values recovered every 40 ms. Playback uses the installed Windows synthesizer.")
        st.markdown("**3 · Compression**")
        reference = len(x)
        rate = actual_bitrate(len(payload), decoded.duration) / 1000
        cols = st.columns(5)
        for col, (label, value) in zip(cols, [
            ("PCM reference", f"{reference:,} B"), ("Payload", f"{len(payload):,} B"),
            ("Measured rate", f"{rate:.3f} kbps"), ("Size ratio", f"{reference/len(payload):.1f}×"),
            ("Data reduction", f"{100*(1-len(payload)/reference):.2f}%"),
        ]):
            col.metric(label, value)
        st.caption("Reference is 8 kHz × 8-bit PCM. Research target is approximately 0.45–0.5 kbps.")
        st.markdown("**4 · Reconstruction**")
        audio_clips([("Original speech", x), ("Text only", base_wav), ("Text + prosody", shaped_wav)])
        st.caption("Listen for intelligibility, pause placement and changes in loudness and pitch.")
    st.button("Compare codecs", on_click=lambda: st.session_state.update(main_section="Compare codecs"))


@st.cache_data(max_entries=8, show_spinner=False)
def waveform_comparison(x):
    step = .025
    delta_audio = decode_dm(encode_dm(x, step).bits, step)
    adaptive_delta_audio = decode_dm(encode_dm(x, step, True).bits, step, True)
    samples = np.rint(x * 32767).astype(np.int32)
    init, residual = predictive_encode(samples)
    packet, book_bytes, data_bits = compact_huffman_encode(residual)
    lossless_payload = init.astype(">i2").tobytes() + packet
    initial_samples = np.frombuffer(lossless_payload[:4], dtype=">i2")
    recovered = predictive_decode(initial_samples, compact_huffman_decode(lossless_payload[4:]))
    exact = np.array_equal(samples, recovered)
    lossless_rate = actual_bitrate(len(lossless_payload), len(x)/SR) / 1000
    codecs = {
        "Uniform PCM (8-bit)": (64, uniform(x, 8)),
        "μ-law PCM": (64, companded_roundtrip(x, 8, "mu")[1]),
        "A-law PCM": (64, companded_roundtrip(x, 8, "a")[1]),
        "DPCM": (32, dpcm_samples(x)),
        "Delta modulation": (8, delta_audio),
        "Adaptive delta modulation": (8, adaptive_delta_audio),
        "ADPCM": (32, adpcm_samples(x)[0]),
    }
    scores = {name: snr_db(x, restored) for name, (_, restored) in codecs.items()}
    lossless_stats = {
        "codebook bytes": book_bytes,
        "data bits": data_bits,
        "legacy kbps": actual_bitrate(len(huffman_encode(residual)) + 4, len(x)/SR) / 1000,
    }
    return codecs, scores, exact, lossless_rate, recovered / 32767, residual, lossless_stats


def speech_stats(rate, quality, *, measured=False, baseline=64, baseline_text=None):
    ratio = baseline / rate
    tag = "measured" if measured else "nominal"
    reference = baseline_text or f"{baseline:g} kbps PCM"
    rate_text = f"{rate:.3f}" if measured and rate < 1 else f"{rate:.4g}"
    st.markdown(f"**{rate_text} kbps** {tag} · **{ratio:.2f}×** vs {reference} · **{quality}**")


def waveform_zoom(x, tracks, staircase=False, samples=160):
    start = min(loud_window(x), max(0, len(x) - samples))
    part = slice(start, start + samples)
    fig = go.Figure()
    for (name, y), color in zip([("Original", x), *tracks], [BLUE, GREEN, ORANGE]):
        fig.add_scatter(x=np.arange(start, start + len(y[part])) / SR * 1000, y=y[part],
                        name=name, line=dict(color=color, shape="hv" if staircase and name != "Original" else "linear"))
    fig.update_xaxes(title="Time (ms)")
    fig.update_yaxes(title="Amplitude")
    chart(fig, 315)


def fm_midi_demo():
    st.caption("FM shapes the sound, and MIDI represents a melody as note events.")
    index = st.slider("Modulation index", 0.0, 8.0, 2.0)
    rate = 16000
    envelope = adsr(rate, 2, .07, .22, .62, .35)
    fig = waveform({"ADSR envelope": envelope}, rate, "")
    fig.data[0].line.color = GREEN
    chart(fig, 280)
    notes = [(60, 92, 1), (64, 100, 1), (67, 106, 1), (72, 110, 2)]
    midi = create_midi(notes)
    melody = render_notes(notes, sample_rate=rate)
    wav = wav_bytes(melody, rate)
    bitrate = 8 * len(midi) / (len(melody) / rate) / 1000
    st.markdown(f"**MIDI {len(midi)} B** · **WAV {len(wav):,} B** · **{len(wav)/len(midi):.0f}×** smaller · **{bitrate:.3f} kbps** MIDI file rate")
    audio_clips([("FM sound", fm(440, 110, index, 2, rate)*envelope), ("Rendered MIDI melody", wav)], rate)


def companding_demo(x, law):
    st.caption("Companding gives quiet samples finer quantization steps at the same bitrate.")
    grid = np.linspace(-1, 1, 501)
    fig = go.Figure()
    for label, y, color in [("Uniform", grid, BLUE), ("μ-law", mu_compress(grid), GREEN), ("A-law", a_compress(grid), ORANGE)]:
        fig.add_scatter(x=grid, y=y, name=label, line_color=color)
    fig.update_xaxes(title="Input amplitude")
    fig.update_yaxes(title="Encoded amplitude")
    chart(fig, 300)
    size = min(SR, len(x))
    starts = np.arange(0, len(x)-size+1, max(1, size//4))
    rms = np.array([np.sqrt(np.mean(x[i:i+size]**2)) for i in starts])
    candidates = np.flatnonzero(rms >= .12*rms.max())
    start = starts[candidates[np.argmin(rms[candidates])]]
    quiet = x[start:start+size]
    raw_pcm = uniform(quiet, 8)
    restored = companded_roundtrip(quiet, 8, law)[1]
    name = "μ-law" if law == "mu" else "A-law"
    speech_stats(64, f"Quiet SQNR {name} {snr_db(quiet, restored):.1f} dB · Uniform {snr_db(quiet, raw_pcm):.1f} dB")
    audio_clips([("Quiet original", quiet), ("Uniform PCM", raw_pcm), (name, restored)])


def lossless_demo(x, residual):
    st.caption("Prediction sends the differences so the receiver can recover every integer sample.")
    source = np.rint(x * 32767)
    limit = max(1, np.max(np.abs(source)), np.max(np.abs(residual)))
    bins = np.linspace(-limit, limit, 64)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Original samples", "Prediction residuals"))
    for col, values, color in [(1, source, BLUE), (2, residual, ORANGE)]:
        counts, _ = np.histogram(values, bins)
        fig.add_bar(x=(bins[1:] + bins[:-1])/2, y=100*counts/counts.sum(),
                    marker_color=color, showlegend=False, row=1, col=col)
    fig.update_xaxes(title="Sample value", range=[-limit, limit])
    fig.update_yaxes(title="Samples (%)", row=1, col=1)
    chart(fig, 300)


@st.cache_data(max_entries=8, show_spinner=False)
def fixed_delta_samples(x, step):
    return decode_dm(encode_dm(x, step).bits, step)


def delta_staircase(step):
    t = np.arange(160)
    target = np.interp(t, [0, 24, 44, 100, 120, 159], [0, 0, .66, .66, -.42, -.42])
    restored = decode_dm(encode_dm(target, step).bits, step)
    fig = waveform({"Original": target, "Reconstructed": restored}, SR, "")
    fig.data[1].line.shape = "hv"
    fig.add_vrect(x0=24/SR, x1=44/SR, fillcolor=ORANGE, opacity=.15, line_width=0,
                  annotation_text="Steep ramp", annotation_position="bottom left")
    fig.add_vrect(x0=49/SR, x1=97/SR, fillcolor=GREEN, opacity=.12, line_width=0,
                  annotation_text="Flat region", annotation_position="bottom left")
    chart(fig, 315)


def semantic_demo(x, result, rate):
    packet = semantic_midi.decode(result[0])
    st.write(f"**Transcript:** {packet.text}")
    t = (np.arange(len(packet.pitch_hz)) + .5) * packet.frame_ms / 1000
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.12)
    fig.add_scatter(x=t, y=np.where(packet.voiced, packet.pitch_hz, np.nan), mode="lines+markers",
                    line_color=GREEN, row=1, col=1)
    fig.add_scatter(x=t, y=packet.energy, line_color=ORANGE, row=2, col=1)
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title="Pitch (Hz)", row=1, col=1)
    fig.update_yaxes(title="Energy (RMS)", row=2, col=1)
    fig.update_xaxes(title="Time (s)", row=2, col=1)
    chart(fig, 340)
    restored = decode_wav(result[2]).samples
    frame_size = round(packet.frame_ms * SR / 1000)
    frames = len(packet.energy)
    aligned = np.zeros(frames * frame_size)
    count = min(len(restored), len(aligned))
    aligned[:count] = restored[:count]
    delivered = np.sqrt(np.mean(aligned.reshape(frames, frame_size)**2, axis=1))
    match = "Loudness match unavailable"
    if frames > 1 and np.std(packet.energy) > 1e-9 and np.std(delivered) > 1e-9:
        correlation = np.corrcoef(packet.energy, delivered)[0, 1]
        match = f"Loudness match r = {correlation:.2f}"
    speech_stats(rate, f"{len(result[0]):,} bytes · {match}", measured=True)
    audio_clips([("Original speech", x), ("Reconstructed speech", result[2])])


def compare_codecs(x, fingerprint, reference_dir, has_recording=True):
    codecs, scores, exact, lossless_rate, lossless_audio, residual, lossless_stats = waveform_comparison(x)
    lossless = "Lossless prediction + Huffman"
    options = ["FM & MIDI", "Sampling and aliasing", "Uniform PCM (8-bit)", "μ-law PCM", "A-law PCM",
               lossless, "DPCM", "Delta modulation", "Adaptive delta modulation", "ADPCM", "Semantic-MIDI"]
    choice = st.selectbox("Choose a technique", options, index=2, key="codec_to_hear",
                          format_func=lambda name: "Uniform PCM" if name == "Uniform PCM (8-bit)" else name)
    if choice == "Semantic-MIDI":
        st.caption("Semantic-MIDI sends the words plus pitch and loudness instead of waveform samples.")
    result = get_semantic_result(x, fingerprint, has_recording, reference_dir,
                                 choice == "Semantic-MIDI", "Compress & Reconstruct Speech")
    semantic_rate = None
    if result:
        packet = semantic_midi.decode(result[0])
        semantic_rate = actual_bitrate(len(result[0]), packet.duration) / 1000

    if choice == "FM & MIDI":
        fm_midi_demo()
    elif choice == "Sampling and aliasing":
        aliasing()
    elif choice == "Uniform PCM (8-bit)":
        st.caption("Uniform PCM rounds each sample to one of a fixed number of equally spaced levels.")
        bits = st.radio("Bit depth", [4, 8, 12], index=1, horizontal=True, key="demo_pcm_bits")
        restored = uniform(x, bits)
        waveform_zoom(x, [("Quantized", restored)], staircase=True)
        speech_stats(bits*8, f"SQNR {snr_db(x, restored):.1f} dB")
        audio_clips([("Original", x), ("Uniform PCM", restored)])
    elif choice in ("μ-law PCM", "A-law PCM"):
        companding_demo(x, "mu" if choice == "μ-law PCM" else "a")
    elif choice == lossless:
        lossless_demo(x, residual)
        recovery = "Exact integer samples" if exact else "Sample check failed"
        speech_stats(lossless_rate, recovery, measured=True, baseline=128, baseline_text="16-bit PCM")
        audio_clips([("Input integer samples", np.rint(x * 32767) / 32767),
                     ("Lossless reconstruction", lossless_audio)])
    elif choice == "Delta modulation":
        st.caption("A small step falls behind steep changes, while a large step can chatter on flat sections.")
        step = st.slider("Step size", .002, .2, .025, step=.001, format="%.3f")
        delta_staircase(step)
        restored = fixed_delta_samples(x, step)
        speech_stats(8, f"Speech SNR {snr_db(x, restored):.1f} dB")
        audio_clips([("Original speech", x), ("Fixed-step DM", restored)])
    elif choice == "Adaptive delta modulation":
        st.caption("Adaptive delta modulation changes its step size as the signal changes.")
        fixed, adaptive = "Delta modulation", "Adaptive delta modulation"
        waveform_zoom(x, [("Fixed DM", codecs[fixed][1]), ("Adaptive DM", codecs[adaptive][1])],
                      staircase=True, samples=230)
        speech_stats(8, f"SNR fixed {scores[fixed]:.1f} dB · adaptive {scores[adaptive]:.1f} dB")
        audio_clips([("Original", x), ("Fixed DM", codecs[fixed][1]), ("Adaptive DM", codecs[adaptive][1])])
    elif choice == "DPCM":
        st.caption("DPCM sends a quantized prediction error for each sample.")
        restored = codecs[choice][1]
        waveform_zoom(x, [("DPCM", restored)])
        speech_stats(32, f"SNR {scores[choice]:.1f} dB")
        audio_clips([("Original", x), ("DPCM", restored)])
    elif choice == "ADPCM":
        st.caption("ADPCM adapts its predictor and quantizer while keeping the rate at 32 kbps.")
        restored = codecs[choice][1]
        waveform_zoom(x, [("DPCM", codecs["DPCM"][1]), ("ADPCM", restored)], samples=230)
        speech_stats(32, f"50% less than PCM · SNR DPCM {scores['DPCM']:.1f} dB · ADPCM {scores[choice]:.1f} dB")
        audio_clips([("Original", x), ("DPCM", codecs["DPCM"][1]), ("ADPCM", restored)])
    elif result:
        semantic_demo(x, result, semantic_rate)
    rates = {name: rate for name, (rate, _) in codecs.items()}
    rates[lossless] = lossless_rate
    if semantic_rate is not None:
        rates["Semantic-MIDI"] = semantic_rate
    minimum = min(rates.values())
    smallest = [name for name, rate in rates.items() if rate == minimum]
    label = " / ".join(smallest)
    best, size = st.columns(2)
    winner = max(scores, key=scores.get) if np.any(x) else "Speech needed"
    best.markdown(f"**Closest lossy waveform**  \n{winner}")
    size.markdown(f"**Lowest bitrate tested**  \n{label} · {minimum:.3g} kbps")

    rows = [("Raw PCM (20 kHz, 12-bit)", "240 theoretical", "—", "—")]
    for name, rate in rates.items():
        if name == "Semantic-MIDI":
            rows.append((name, f"{rate:.3f} measured", f"{64/rate:.1f}×", "Listen to reconstruction"))
        elif name == lossless:
            rows.append((name, f"{rate:.3f} measured", f"{64/rate:.2f}×",
                         "Exact integer samples" if exact else "Verification failed"))
        else:
            rows.append((name, f"{rate:g} nominal", f"{64/rate:g}×",
                         f"{scores[name]:.1f} dB" if np.any(x) else "—"))
    if semantic_rate is None:
        rows.append(("Semantic-MIDI", "0.45 design target", "—", "Run to measure"))
    with st.expander("Final comparison"):
        st.dataframe(pd.DataFrame(rows, columns=["Method", "Rate (kbps)", "64 kbps / rate", "Waveform SNR"]),
                     hide_index=True, use_container_width=True, height=35 * (len(rows) + 1) + 3)
        if np.any(x):
            best_32 = max(("DPCM", "ADPCM"), key=scores.get)
            st.caption(f"Closest waveform at 32 kbps is {best_32} ({scores[best_32]:.1f} dB).")
        st.caption("Waveform rates use the standard demo settings. Semantic-MIDI is measured when run. Its design target is about 0.45 kbps.")
    with st.expander("Advanced Details"):
        if choice == lossless:
            st.write(f"Legacy JSON stream {lossless_stats['legacy kbps']:.2f} kbps. "
                     f"Compact stream {lossless_rate:.2f} kbps, including "
                     f"{lossless_stats['codebook bytes']:,} codebook bytes and "
                     f"{lossless_stats['data bits']:,} encoded data bits.")
            st.caption("A per-clip codebook can outweigh the savings, especially with short clips or many unique residuals.")
        elif choice == "ADPCM":
            st.caption("The encoder and decoder refit an order-one Wiener–Hopf predictor on the previous reconstructed 20 ms frame. Shared settings need no per-frame side data. This is an educational codec.")
            blind_test(x, codecs["ADPCM"][1])
        elif choice == "Semantic-MIDI" and result:
            st.audio(result[1], format="audio/wav")
            st.caption("Text-only synthesis. The main result also uses the decoded prosody. Loudness match is the correlation between the transmitted and reconstructed RMS envelopes. Use the audio to judge intelligibility.")
