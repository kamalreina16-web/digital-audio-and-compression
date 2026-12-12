from __future__ import annotations
import time
import numpy as np
import pandas as pd
import streamlit as st
from modules.adpcm import encode as adpcm_encode,decode as adpcm_decode,wiener_hopf_coefficients
from modules.dpcm import encode as dpcm_encode
from modules.delta_modulation import encode_decode as delta
from modules import pcm
from modules.companding import companded_roundtrip
from modules.predictive import compact_huffman_decode,compact_huffman_encode,predictive_decode,predictive_encode
from modules.metrics import mse,snr_db
from modules.visualization import waveform
from modules.audio_utils import wav_bytes
from .common import audio_pair

def render(x,sr:int):
    st.header("4 · ADPCM & Performance Benchmark"); st.write("This is an educational synchronized backward-adaptive codec, not a claim of G.726 compliance. Four residual bits/sample give a nominal 32 kbps at 8 kHz.")
    order=st.slider("Wiener–Hopf analysis order",1,12,4); coeff=wiener_hopf_coefficients(x[:min(len(x),int(.04*sr))],order)
    frame_size = int(.020 * sr)
    start=time.perf_counter(); result=adpcm_encode(x,frame_size=frame_size); enc_ms=(time.perf_counter()-start)*1000; start=time.perf_counter(); decoded=adpcm_decode(result.indices,frame_size=frame_size); dec_ms=(time.perf_counter()-start)*1000
    st.caption("The codec fits an order-one predictor to each previous reconstructed 20 ms frame. The analysis slider below illustrates higher orders separately.")
    a,b,c=st.columns(3); a.metric("Nominal residual rate",f"{sr*4/1000:.1f} kbps"); b.metric("Encode latency",f"{enc_ms:.1f} ms"); c.metric("Decode latency",f"{dec_ms:.1f} ms")
    st.write("Wiener–Hopf coefficients (analysis):",np.round(coeff,4)); st.plotly_chart(waveform({"Original":x,"Reconstructed":decoded,"Error":x-decoded},sr,"ADPCM result"),use_container_width=True); st.line_chart({"Adaptive step":result.steps[:min(3000,len(x))]}); audio_pair(x,decoded,sr)
    st.subheader("Blind listening test"); mapping=st.session_state.setdefault("blind_order",("ADPCM","μ-law") if np.random.default_rng(7).integers(2) else ("μ-law","ADPCM")); mulaw=companded_roundtrip(x,8,"mu")[1]; clips={"ADPCM":decoded,"μ-law":mulaw}
    c1,c2=st.columns(2)
    with c1: st.caption("Clip A"); st.audio(wav_bytes(clips[mapping[0]],sr),format="audio/wav")
    with c2: st.caption("Clip B"); st.audio(wav_bytes(clips[mapping[1]],sr),format="audio/wav")
    if st.button("Reveal codecs"): st.info(f"A = {mapping[0]}; B = {mapping[1]}")
    st.subheader("Master benchmark (computed now)")
    rows=[]
    def add(name,y,kbps,size): rows.append({"Codec":name,"Bitrate kbps":kbps,"Encoded bytes":size,"MSE":mse(x,y),"SQNR dB":snr_db(x,y)})
    for bits in (8,12):
        p=pcm.encode(x,bits); add(f"Uniform PCM {bits}",pcm.decode(p.payload),sr*bits/1000,len(p.payload))
    for law in ("mu","a"): add(f"8-bit {law}",companded_roundtrip(x,8,law)[1],sr*8/1000,len(x))
    init,res=predictive_encode(np.round(x*32767).astype(np.int32))
    duration = len(x)/sr
    raw_size = 2*len(init)+res.nbytes
    add("Lossless predictive (raw residuals)", predictive_decode(init,res)/32767, 8*raw_size/duration/1000, raw_size)
    hp, _, _ = compact_huffman_encode(res)
    packet_size = len(hp)+2*len(init)
    add("Lossless prediction + Huffman", predictive_decode(init,compact_huffman_decode(hp))/32767,
        8*packet_size/duration/1000, packet_size)
    dm=delta(x,.025); add("DM",dm.reconstructed,sr/1000,(len(x)+7)//8); adm=delta(x,.025,True); add("Adaptive DM",adm.reconstructed,sr/1000,(len(x)+7)//8)
    dp=dpcm_encode(x); add("DPCM",dp.reconstructed,sr*4/1000,(len(x)*4+7)//8); add("ADPCM",decoded,sr*4/1000,(len(x)*4+7)//8)
    df=pd.DataFrame(rows); st.dataframe(df,use_container_width=True); st.bar_chart(df.set_index("Codec")["Bitrate kbps"]); st.download_button("Download benchmark CSV",df.to_csv(index=False),"benchmark.csv","text/csv")

