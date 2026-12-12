from __future__ import annotations
import time
import numpy as np
import streamlit as st
from modules.semantic_midi import extract_prosody,encode,decode,apply_prosody
from modules.speech_recognition_utils import transcribe_local
from modules.speech_synthesis import synthesize_local
from modules.audio_utils import resample_audio,wav_bytes
from modules.metrics import actual_bitrate,compression_ratio
from modules.visualization import waveform

def render(x,sr:int):
    st.header("5 · Hybrid Semantic-MIDI Innovation"); st.write("Experimental content-oriented compression: text plus quantized pitch, energy, voicing and duration. It is not a standard MIDI speech codec and does not preserve background sounds or speaker identity.")
    c1,c2,c3=st.columns(3); frame_ms=c1.selectbox("Frame duration (ms)",[20,40,80],index=1); pbits=c2.slider("Pitch bits",4,10,7); ebits=c3.slider("Energy bits",3,8,5)
    include=st.toggle("Transmit prosody",True); compress=st.toggle("Compress UTF-8 text",True)
    st.subheader("Transcript")
    if st.button("Run optional local Whisper ASR"):
        with st.spinner("Transcribing locally..."):
            try:
                start=time.perf_counter(); st.session_state.semantic_text=transcribe_local(x,sr); st.session_state.asr_time=time.perf_counter()-start
            except Exception as exc: st.error(str(exc))
    text=st.text_area("Recognized text or clearly labeled manual fallback",value=st.session_state.get("semantic_text",""),placeholder="Enter a verified transcript if offline ASR is unavailable.")
    if text and "semantic_text" not in st.session_state: st.caption("Transcript source: manual entry (no ASR performance claim).")
    pitch,energy,voiced=extract_prosody(x,sr,frame_ms); st.line_chart({"F0 Hz":pitch,"RMS energy":energy,"Voiced":voiced.astype(float)})
    if st.button("Encode and independently decode",type="primary",disabled=not text.strip()):
        payload=encode(text,len(x)/sr,frame_ms,pitch,energy,voiced,pbits,ebits,compress,include); decoded=decode(payload)
        st.session_state.semantic_payload=payload; st.session_state.semantic_decoded=decoded
    payload=st.session_state.get("semantic_payload"); decoded=st.session_state.get("semantic_decoded")
    upload=st.file_uploader("Or upload an SM01 payload",type=["smidi","bin"])
    if upload:
        try: payload=upload.getvalue(); decoded=decode(payload); st.success("Uploaded payload decoded independently.")
        except Exception as exc: st.error(str(exc))
    if payload and decoded:
        bitrate=actual_bitrate(len(payload),decoded.duration); reference_bytes=int(decoded.duration*sr*1)
        a,b,c,d=st.columns(4); a.metric("Total payload",f"{len(payload)} B"); b.metric("Actual bitrate",f"{bitrate/1000:.3f} kbps"); c.metric("Text / prosody",f"{decoded.text_bytes} / {decoded.prosody_bytes} B"); d.metric("vs 64 kbps PCM",f"{(64000)/(bitrate):.1f}×")
        st.download_button("Download compressed binary",payload,"speech.smidi","application/octet-stream"); st.code(decoded.text)
        if st.button("Synthesize decoded text locally"):
            with st.spinner("Using the installed offline TTS voice..."):
                try:
                    base=synthesize_local(decoded.text); base8=resample_audio(base.samples,base.sample_rate,sr); enhanced=apply_prosody(base8,sr,decoded)
                    st.session_state.tts_pair=(base8,enhanced)
                except Exception as exc: st.error(str(exc))
        if "tts_pair" in st.session_state:
            base,enhanced=st.session_state.tts_pair; st.plotly_chart(waveform({"Original":x,"Text-only TTS":base,"Reconstructed":enhanced},sr,"Original, text-only, and transmitted-prosody reconstruction"),use_container_width=True)
            cols=st.columns(3)
            for col,label,audio in zip(cols,["Original","Text-only TTS","Prosody-enhanced"],[x,base,enhanced]):
                with col: st.caption(label); st.audio(wav_bytes(audio,sr),format="audio/wav")
        st.warning("0.5 kbps is a target, not a guaranteed result. Text length and frame precision determine the measured rate. Pitch application here uses framewise local time scaling plus transmitted RMS energy; it is approximate, not speaker-identity preservation.")

