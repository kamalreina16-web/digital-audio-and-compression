import numpy as np
from modules.audio_utils import demo_speech_like,resample_audio,wav_bytes,decode_wav
from modules.metrics import mse,snr_db,actual_bitrate
from modules.semantic_midi import extract_prosody,encode,decode,apply_prosody,HEADER

def test_audio_roundtrip_resample_stereo_safe():
    a=demo_speech_like(16000,.3); y=resample_audio(a.samples,16000,8000)
    assert abs(len(y)-2400)<=1
    decoded=decode_wav(wav_bytes(y,8000)); assert decoded.sample_rate==8000 and len(decoded.samples)==len(y)

def test_metrics_edge_cases():
    x=np.ones(8); assert mse(x,x)==0 and np.isinf(snr_db(x,x)); assert actual_bitrate(100,2)==400

def test_semantic_binary_independent_roundtrip():
    a=demo_speech_like(8000,.5); p,e,v=extract_prosody(a.samples,8000,40)
    payload=encode("verified test",a.duration,40,p,e,v,7,5,True,True); d=decode(payload)
    assert d.text=="verified test" and len(d.pitch_hz)==len(p) and len(payload)==HEADER.size+d.text_bytes+d.prosody_bytes
    out=apply_prosody(np.sin(2*np.pi*150*np.arange(4000)/8000),8000,d)
    assert len(out)==int(d.duration*8000) and np.all(np.isfinite(out))

def test_semantic_silence():
    x=np.zeros(800); p,e,v=extract_prosody(x,8000,40); d=decode(encode("silence",.1,40,p,e,v))
    assert not d.voiced.any() and np.all(d.energy==0)

