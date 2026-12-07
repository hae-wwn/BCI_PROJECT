import io
import wave

from bci.gui import sound


def test_cue_tones_are_distinct_valid_wavs():
    w = {}
    for k in ("left", "right", "stop"):
        with wave.open(io.BytesIO(sound.wav_bytes(k))) as f:
            assert f.getnchannels() == 1 and f.getsampwidth() == 2 and f.getframerate() == sound.FS_AUDIO
            w[k] = f.getnframes()
    assert w["left"] != w["right"] and w["stop"] < w["left"]
    assert sound.TONES["left"][0][0] < sound.TONES["right"][0][0]       # left low, right high
