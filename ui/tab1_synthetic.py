from __future__ import annotations
import streamlit as st
from modules.synthetic import adsr,fm,oscillator
from modules.midi_utils import create_midi,render_notes
from modules.audio_utils import wav_bytes
from modules.visualization import waveform,spectrum

def render():
    st.header("1 · Synthetic Audio & MIDI")
    st.write("Waveform synthesis transmits samples; MIDI transmits symbolic musical events. MIDI is not a general speech codec.")
    sub=st.tabs(["FM + ADSR","Wavetable","MIDI"])
    with sub[0]:
        c1,c2,c3=st.columns(3); fc=c1.slider("Carrier (Hz)",80,1200,440); mod_hz=c2.slider("Modulator (Hz)",1,500,110); idx=c3.slider("Modulation index",0.,12.,2.)
        sr=16000; duration=2.; env=adsr(sr,duration,.08,.2,.65,.3); raw=fm(fc,mod_hz,idx,duration,sr); shaped=raw*env
        st.latex(r"x(t)=A(t)\cos(2\pi f_ct+I\cos(2\pi f_mt))")
        st.plotly_chart(waveform({"Original":raw,"Reconstructed":shaped},sr,"FM waveform and ADSR output"),use_container_width=True)
        st.plotly_chart(spectrum(shaped,sr,"FM spectrum"),use_container_width=True); st.audio(wav_bytes(shaped,sr),format="audio/wav")
    with sub[1]:
        kind=st.selectbox("Waveform",["Sine","Square","Triangle","Sawtooth"]); freq=st.slider("Frequency (Hz)",50,1000,220,key="wavefreq")
        x=oscillator(kind,freq,2,16000); st.plotly_chart(waveform({"Original":x},16000,f"Band-limited {kind}"),use_container_width=True); st.plotly_chart(spectrum(x,16000,"Spectrum"),use_container_width=True); st.audio(wav_bytes(x,16000),format="audio/wav")
    with sub[2]:
        notes=[(60,92,1.),(64,100,1.),(67,106,1.),(72,110,2.)]; midi=create_midi(notes,program=0); audio=render_notes(notes)
        st.dataframe([{"event":"Note On / Note Off","pitch":p,"velocity":v,"duration_beats":d,"channel":0,"program":0} for p,v,d in notes],use_container_width=True)
        wav=wav_bytes(audio,16000); duration=len(audio)/16000
        a,b,c=st.columns(3); a.metric("MIDI size",f"{len(midi)} B"); b.metric("WAV size",f"{len(wav)} B"); c.metric("Size ratio",f"{len(wav)/len(midi):.1f}×")
        st.download_button("Download actual MIDI",midi,"sequence.mid","audio/midi"); st.audio(wav,format="audio/wav")

