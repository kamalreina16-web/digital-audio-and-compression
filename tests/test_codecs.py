import numpy as np
from modules import pcm
from modules.companding import mu_compress,mu_expand,a_compress,a_expand
from modules.predictive import predictive_encode,predictive_decode,huffman_encode,huffman_decode
from modules.delta_modulation import encode_decode,decode
from modules.dpcm import encode as dpcm_encode,decode as dpcm_decode
from modules.adpcm import encode as adpcm_encode,decode as adpcm_decode

def signal(n=1000):
    t=np.arange(n)/8000; return .6*np.sin(2*np.pi*220*t)+.1*np.sin(2*np.pi*440*t)

def test_pcm_roundtrip_and_size():
    x=signal(101); enc=pcm.encode(x,5); y=pcm.decode(enc.payload)
    assert len(y)==len(x) and enc.indices.min()>=0 and enc.indices.max()<32
    assert len(enc.payload)==9+(len(x)*5+7)//8

def test_companding_inverses():
    x=np.linspace(-1,1,1001)
    assert np.allclose(mu_expand(mu_compress(x)),x)
    assert np.allclose(a_expand(a_compress(x)),x)

def test_lossless_predictive_and_huffman():
    x=np.round(signal()*32767).astype(np.int32); init,r=predictive_encode(x)
    assert np.array_equal(predictive_decode(init,r),x)
    assert np.array_equal(huffman_decode(huffman_encode(r)),r)

def test_delta_states_match():
    x=signal(); result=encode_decode(x,.02,True)
    assert set(np.unique(result.bits))<={0,1}
    assert np.allclose(result.reconstructed,decode(result.bits,.02,True))

def test_dpcm_independent_decoder():
    x=signal(); result=dpcm_encode(x,4,(.8,))
    assert np.allclose(result.reconstructed,dpcm_decode(result.indices,4,(.8,)))

def test_adpcm_independent_decoder():
    x=signal(); result=adpcm_encode(x)
    assert np.all(np.isfinite(result.reconstructed))
    assert np.allclose(result.reconstructed,adpcm_decode(result.indices))

