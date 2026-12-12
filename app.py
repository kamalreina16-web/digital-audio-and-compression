from __future__ import annotations
import hashlib
from pathlib import Path
import streamlit as st
from modules.audio_utils import decode_wav,demo_speech_like,resample_audio
from modules.visualization import waveform
from ui import tab1_synthetic,tab2_pcm,tab3_predictive,tab4_adpcm,tab5_semantic

st.set_page_config(page_title="Speech Compression Laboratory",page_icon="🎙️",layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.25rem;padding-bottom:1rem}
.stMetric{border:1px solid #e7cbd4;padding:7px 10px;border-radius:8px}
h1,h2,h3{color:#74233e}h1{font-size:1.9rem}h2{font-size:1.35rem}
</style>""",unsafe_allow_html=True)
st.title("Speech Compression")

reference_path = Path(__file__).resolve().parent / "audio" / "reference_voice.wav"

@st.cache_data(max_entries=8, show_spinner=False)
def prepare(data):
    original = decode_wav(data) if data is not None else demo_speech_like()
    if original.samples.size == 0:
        raise ValueError("The WAV contains no audio samples.")
    speech = resample_audio(original.samples, original.sample_rate, 8000)
    if speech.size < 3:
        raise ValueError("The recording has fewer than three samples after resampling.")
    return original, speech

with st.sidebar:
    st.header("Shared audio source")
    source=st.radio("Source",["Reference recording","Upload WAV","Record live"])
    raw=None
    if source=="Upload WAV": raw=st.file_uploader("WAV file",type=["wav"])
    elif source=="Record live": raw=st.audio_input("Record speech")

try:
    is_reference = source == "Reference recording" and reference_path.is_file()
    data = raw.getvalue() if raw else reference_path.read_bytes() if is_reference else None
    audio, processed = prepare(data)
    fingerprint = hashlib.sha256(data).hexdigest() if data is not None else "demo-v1"
    if data is None:
        st.sidebar.caption("Using a demo signal. Upload or record speech to try Semantic-MIDI.")
    if st.session_state.get("audio_fingerprint")!=fingerprint:
        for key in ["semantic_payload","semantic_decoded","tts_pair","semantic_text","asr_time",
                    "presentation_result","presentation_error","blind_reveal"]:
            st.session_state.pop(key,None)
        st.session_state.audio_fingerprint=fingerprint
except Exception as exc:
    st.error(f"Audio input failed validation: {exc}"); st.stop()

with st.sidebar:
    with st.expander("More tools"):
        extra_demos = st.toggle("Show slide demos", key="extra_demos")
        engineering = st.toggle("Engineering mode", key="engineering")
        if engineering:
            st.write(f"Source {audio.sample_rate:,} Hz · {len(audio.samples):,} samples · {audio.channels} channel(s) · {audio.source_bytes:,} bytes")
            st.caption("Downmixed to mono and resampled with an anti-aliasing filter for speech coding.")

if not (extra_demos or engineering):
    from ui import presentation

    presentation.compare_codecs(processed, fingerprint, reference_path.parent if is_reference else None,
                                has_recording=data is not None)
    st.stop()

if engineering:
    with st.expander("Shared source overview"):
        st.plotly_chart(waveform({"Original":audio.samples},audio.sample_rate,"Original high-rate source"),use_container_width=True)

sections = ["Synthetic & MIDI", "PCM & Companding", "Predictive Coding", "ADPCM", "Semantic-MIDI"]
menu = sections if engineering else ["Compare codecs", *sections]
if st.session_state.get("main_section") not in menu:
    st.session_state.main_section = menu[0]
selected = st.radio("Experiment", menu, horizontal=True, label_visibility="collapsed", key="main_section")
if selected == "Compare codecs":
    from ui import presentation

    presentation.compare_codecs(processed, fingerprint, reference_path.parent if is_reference else None,
                                has_recording=data is not None)
    st.stop()
index = sections.index(selected)
if engineering:
    views = [tab1_synthetic.render,
             lambda: tab2_pcm.render(audio.samples, audio.sample_rate, processed, 8000),
             lambda: tab3_predictive.render(processed, 8000),
             lambda: tab4_adpcm.render(processed, 8000),
             lambda: tab5_semantic.render(processed, 8000)]
    views[index]()
else:
    from ui import presentation

    views = [presentation.synthetic, lambda: presentation.digitization(processed),
             lambda: presentation.predictive(processed), lambda: presentation.adpcm(processed),
             lambda: presentation.semantic(processed, fingerprint, data is not None,
                                           reference_path.parent if is_reference else None)]
    views[index]()

