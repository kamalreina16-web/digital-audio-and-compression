"""Small Plotly helpers shared by views."""
from __future__ import annotations
import numpy as np
import plotly.graph_objects as go

COLORS={"Original":"#2563eb","Reconstructed":"#16a34a","Error":"#ea580c"}

def waveform(series:dict[str,np.ndarray],sample_rate:int,title:str,max_points:int=5000)->go.Figure:
    fig=go.Figure()
    for name,x in series.items():
        x=np.asarray(x); stride=max(1,len(x)//max_points); t=np.arange(0,len(x),stride)/sample_rate
        fig.add_scatter(x=t,y=x[::stride],mode="lines",name=name,line={"color":COLORS.get(name)})
    fig.update_layout(title=title,xaxis_title="Time (s)",yaxis_title="Amplitude",height=360,margin=dict(l=50,r=20,t=55,b=45))
    return fig

def spectrum(x:np.ndarray,sample_rate:int,title:str)->go.Figure:
    x=np.asarray(x); win=np.hanning(len(x)); mag=20*np.log10(np.abs(np.fft.rfft(x*win))+1e-9); f=np.fft.rfftfreq(len(x),1/sample_rate)
    fig=go.Figure(go.Scatter(x=f,y=mag,mode="lines")); fig.update_layout(title=title,xaxis_title="Frequency (Hz)",yaxis_title="Magnitude (dB)",height=340)
    return fig

