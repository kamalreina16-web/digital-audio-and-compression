from __future__ import annotations
import streamlit as st
from modules.audio_utils import wav_bytes
from modules.metrics import mse,snr_db

def audio_pair(original,reconstructed,sample_rate:int):
    a,b=st.columns(2)
    with a: st.caption("Original"); st.audio(wav_bytes(original,sample_rate),format="audio/wav")
    with b: st.caption("Reconstructed"); st.audio(wav_bytes(reconstructed,sample_rate),format="audio/wav")
    c,d=st.columns(2); c.metric("MSE",f"{mse(original,reconstructed):.3e}"); d.metric("Reconstruction SNR",f"{snr_db(original,reconstructed):.2f} dB")

