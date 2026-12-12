from pathlib import Path
from dataclasses import replace

import numpy as np
from streamlit.testing.v1 import AppTest

from modules.adpcm import decode as adpcm_decode, encode as adpcm_encode
from modules.predictive import compact_huffman_decode, compact_huffman_encode, decode_shift32, huffman_encode, shift32_tokens
from modules.semantic_midi import apply_prosody, decode, encode
from ui.presentation import alias_demo


def test_alias_example():
    rate, original, unfiltered = alias_demo(False)
    _, _, filtered = alias_demo(True)
    assert len(original) / rate == len(unfiltered) / 8000 == len(filtered) / 8000
    bins = np.fft.rfftfreq(len(unfiltered), 1/8000)
    reference = np.abs(np.fft.rfft(unfiltered))
    assert bins[reference.argmax()] == 3000
    assert np.abs(np.fft.rfft(filtered))[reference.argmax()] < reference.max() * .03


def test_shift32_convention():
    assert shift32_tokens(100) == ("SU", "SU", "SU", 4)
    assert shift32_tokens(17) == ("SU", -15)
    assert shift32_tokens(-16) == ("SD", 16)
    for residual in range(-140, 141):
        assert decode_shift32(shift32_tokens(residual)) == residual


def test_decoded_energy_and_pitch_change_reconstruction():
    x = .2 * np.sin(2*np.pi*156*np.arange(1600)/8000)
    contour = np.linspace(100, 180, 5)
    decoded = decode(encode("Test", .2, 40, contour, np.full(5, .12), np.ones(5, dtype=bool)))
    original = apply_prosody(x, 8000, decoded)
    level = apply_prosody(x, 8000, replace(decoded, energy=decoded.energy * .2))
    pitch = apply_prosody(x, 8000, replace(decoded, pitch_hz=decoded.pitch_hz[::-1]))
    assert np.linalg.norm(level) < np.linalg.norm(original)
    assert not np.allclose(pitch, original)


def test_compact_huffman_codebook_round_trip():
    symbols = np.r_[np.arange(-400, 400), np.zeros(333, dtype=int)]
    packet, book_bytes, data_bits = compact_huffman_encode(symbols)
    assert np.array_equal(compact_huffman_decode(packet), symbols)
    assert len(packet) == 16 + book_bytes + (data_bits+7)//8
    assert len(packet) < len(huffman_encode(symbols))


def test_frame_adpcm_synchronizes_and_changes_prediction():
    t = np.arange(1000) / 8000
    x = .4 * np.sin(2*np.pi*(160 + 800*t)*t)
    fixed = adpcm_encode(x)
    adaptive = adpcm_encode(x, frame_size=160)
    assert np.array_equal(adpcm_decode(adaptive.indices, frame_size=160), adaptive.reconstructed)
    assert np.array_equal(fixed.predictions[:160], adaptive.predictions[:160])
    assert not np.array_equal(fixed.predictions[160:], adaptive.predictions[160:])


def test_presentation_navigation_and_controls():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert not app.toggle(key="engineering").value
    assert not any(radio.key == "main_section" for radio in app.radio)
    assert len(app.get("audio")) == 2
    for option in ["FM & MIDI", "Sampling and aliasing", "Uniform PCM (8-bit)", "μ-law PCM", "A-law PCM",
                   "Lossless prediction + Huffman", "DPCM", "Delta modulation",
                   "Adaptive delta modulation", "ADPCM"]:
        app.selectbox(key="codec_to_hear").set_value(option).run()
        assert not app.exception
        assert len(app.get("plotly_chart")) == 1, option
        assert len(app.get("audio")) >= 2, option
    app.selectbox(key="codec_to_hear").set_value("Uniform PCM (8-bit)").run()
    app.radio(key="demo_pcm_bits").set_value(4).run()
    assert any("32 kbps" in node.value for node in app.markdown)
    app.selectbox(key="codec_to_hear").select("Semantic-MIDI").run()
    assert any("Upload or record speech" in item.value for item in app.info)
    app.toggle(key="extra_demos").set_value(True).run()
    assert app.radio(key="main_section").value == "Compare codecs"
    app.radio(key="main_section").set_value("Synthetic & MIDI").run()
    app.slider[0].set_value(5.0).run()
    assert not app.exception
    for section, options in [
        ("PCM & Companding", ["Aliasing", "Uniform PCM", "Companding"]),
        ("Predictive Coding", ["Temporal redundancy", "DPCM", "Delta modulation"]),
        ("ADPCM", []),
        ("Semantic-MIDI", []),
    ]:
        app.radio(key="main_section").set_value(section).run()
        assert not app.exception
        for option in options:
            app.radio(key="pcm_demo" if section == "PCM & Companding" else "pred_demo").set_value(option).run()
            assert not app.exception
            if option == "Aliasing":
                next(widget for widget in app.toggle if widget.label == "Anti-aliasing filter").set_value(True).run()
            elif option == "Uniform PCM":
                next(widget for widget in app.radio if widget.label == "Bit depth").set_value(4).run()
            elif option == "Delta modulation":
                step = next(widget for widget in app.radio if widget.label == "Step size Δ")
                step.set_value(step.options[0]).run()
            assert not app.exception
    app.radio(key="main_section").set_value("ADPCM").run()
    app.button[0].click().run()
    codecs = app.markdown[-1].value
    assert "Clip A" in codecs and "Clip B" in codecs
    app.button[1].click().run()
    app.button[0].click().run()
    assert app.markdown[-1].value != codecs
