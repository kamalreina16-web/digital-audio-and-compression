from __future__ import annotations
import numpy as np
import streamlit as st
from scipy.signal import butter,sosfilt
from modules import pcm
from modules.companding import companded_roundtrip,mu_compress,a_compress
from modules.audio_utils import resample_audio
from modules.metrics import mse,snr_db
from modules.visualization import waveform,spectrum
from .common import audio_pair

def render(original,original_sr:int,x,sr:int):
    st.header("2 · Digitization, PCM & Companding"); st.write("Sampling controls time resolution; quantization controls amplitude resolution. Filter-off aliasing deliberately uses sample selection without an automatic anti-aliasing resampler.")
    sub=st.tabs(["Sampling & aliasing","Uniform PCM","Companding comparison"])
    with sub[0]:
        target=st.select_slider("Sampling frequency",[2000,4000,8000,16000],value=8000); use_filter=st.toggle("Anti-aliasing filter",True)
        source=original
        if use_filter and target<original_sr:
            sos=butter(8,.92*(target/2),btype="low",fs=original_sr,output="sos"); source=sosfilt(sos,source)
        if use_filter: sampled=resample_audio(source,original_sr,target)
        else:
            times=np.arange(0,len(source)/original_sr,1/target); sampled=np.interp(times,np.arange(len(source))/original_sr,source)
        st.metric("Nyquist frequency",f"{target/2:.0f} Hz")
        view = waveform({"Original":original},original_sr,"Sampling view")
        sampled_view = waveform({"Reconstructed":sampled},target,"")
        view.add_trace(sampled_view.data[0])
        st.plotly_chart(view,use_container_width=True)
        st.plotly_chart(spectrum(sampled,target,"Sampled spectrum"),use_container_width=True)
    with sub[1]:
        bits=st.slider("PCM bit depth",2,16,8); encoded=pcm.encode(x,bits); decoded=pcm.decode(encoded.payload)
        a,b,c=st.columns(3); a.metric("Levels",f"{1<<bits}"); b.metric("Payload",f"{len(encoded.payload)} B"); c.metric("Nominal bitrate",f"{sr*bits/1000:.1f} kbps")
        st.caption(f"Theoretical full-scale sine SQNR: {6.02*bits+1.76:.2f} dB; measured speech/demo signals need not match it.")
        st.plotly_chart(waveform({"Original":x,"Reconstructed":decoded,"Error":x-decoded},sr,"PCM encoding and independent decoding"),use_container_width=True); audio_pair(x,decoded,sr)
    with sub[2]:
        rows=[]; signals={}
        for name,bits,law in [("12-bit uniform",12,"uniform"),("8-bit uniform",8,"uniform"),("4-bit uniform",4,"uniform"),("8-bit μ-law",8,"mu"),("8-bit A-law",8,"a")]:
            y=pcm.decode(pcm.encode(x,bits).payload) if law=="uniform" else companded_roundtrip(x,bits,law)[1]
            rows.append({"Codec":name,"MSE":mse(x,y),"SQNR dB":snr_db(x,y),"Bitrate kbps":sr*bits/1000}); signals[name]=y
        st.dataframe(rows,use_container_width=True); choice=st.selectbox("Listen to reconstruction",list(signals)); audio_pair(x,signals[choice],sr)
        grid=np.linspace(-1,1,1000); st.line_chart({"linear":grid,"mu-law":mu_compress(grid),"A-law":a_compress(grid)})

