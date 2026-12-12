from __future__ import annotations
import numpy as np
import streamlit as st
from modules.predictive import compact_huffman_decode,compact_huffman_encode,predictive_encode,predictive_decode,shift32_tokens
from modules.delta_modulation import encode_decode as delta,decode as delta_decode
from modules.dpcm import encode as dpcm_encode,decode as dpcm_decode
from modules.metrics import entropy,mse,snr_db
from modules.visualization import waveform
from .common import audio_pair

def render(x,sr:int):
    st.header("3 · Predictive & Differential Coding"); st.write("Prediction concentrates temporally correlated speech into smaller residuals; every decoder below reconstructs from transmitted symbols and shared parameters only.")
    sub=st.tabs(["Redundancy + lossless","DM / Adaptive DM","DPCM"])
    with sub[0]:
        xi=np.round(np.clip(x,-1,1)*32767).astype(np.int16).astype(np.int32); init,res=predictive_encode(xi); restored=predictive_decode(init,res)
        rows=[{"Signal":"Samples","Variance":float(np.var(xi)),"Entropy":entropy(xi)},{"Signal":"Residual","Variance":float(np.var(res)),"Entropy":entropy(res)}]
        st.dataframe(rows,use_container_width=True); st.success(f"Exact reconstruction: {np.array_equal(xi,restored)} · MSE: {mse(xi,restored):.0f}")
        st.caption("Each shift represents 32. Example: 100 → SU, SU, SU, 4. Very long runs are summarized by count.")
        tokens = []
        for value in res[:12]:
            sequence = shift32_tokens(int(value))
            tokens.append(", ".join(map(str, sequence)) if len(sequence) <= 8 else
                          f"{sequence[0]} × {len(sequence)-1}, {sequence[-1]}")
        st.dataframe({"residual":res[:12],"SU/SD token":tokens})
        payload, book_bytes, _ = compact_huffman_encode(res)
        decoded = compact_huffman_decode(payload)
        st.metric("Huffman packet including codebook", f"{len(payload):,} B")
        st.caption(f"Codebook {book_bytes:,} B · Residual round trip exact: {np.array_equal(res,decoded)}")
    with sub[1]:
        step=st.slider("Initial/fixed step Δ",.001,.2,.025,.001); fixed=delta(x,step); adaptive=delta(x,step,True)
        st.plotly_chart(waveform({"Original":x,"Reconstructed":fixed.reconstructed},sr,"Fixed-step DM"),use_container_width=True)
        st.dataframe([{"Codec":"DM","MSE":mse(x,fixed.reconstructed),"SQNR dB":snr_db(x,fixed.reconstructed),"kbps":sr/1000},{"Codec":"Adaptive DM","MSE":mse(x,adaptive.reconstructed),"SQNR dB":snr_db(x,adaptive.reconstructed),"kbps":sr/1000}],use_container_width=True)
        st.line_chart({"Adaptive step":adaptive.steps[:min(2000,len(x))]}); audio_pair(x,adaptive.reconstructed,sr)
    with sub[2]:
        bits=st.slider("Residual bits",2,8,4); coeff=st.slider("Predictor coefficient",0.,.99,.90); result=dpcm_encode(x,bits,(coeff,)); decoded=dpcm_decode(result.indices,bits,(coeff,))
        st.caption(f"Independent decoder consistency: {np.allclose(result.reconstructed,decoded)}")
        st.plotly_chart(waveform({"Original":x,"Reconstructed":decoded,"Error":x-decoded},sr,"Closed-loop DPCM"),use_container_width=True); audio_pair(x,decoded,sr)

