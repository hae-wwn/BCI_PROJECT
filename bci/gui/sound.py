"""Distinct cue tones so the task can be done with eyes closed.

    left  : one low tone        "boo—"   (392 Hz, 350 ms)
    right : two high tones      "bi-bi"  (988 Hz, 2 x 110 ms)
    stop  : one short soft tone "tok"    (660 Hz, 80 ms)
    rest  : falling two-tone            (523 -> 392 Hz)

Tones are synthesised (sine + fade in/out, no clicks) and played with the Windows
PlaySound API through ctypes, which every runtime already contains. (winsound is
not bundled in older exe runtimes, which made every cue fall back to the system
error beep.) Non-Windows: system beep fallback.
"""
from __future__ import annotations

import struct
import sys
import threading

import numpy as np

FS_AUDIO = 22050
VOLUME = 0.35

# (frequency Hz or None for silence, duration ms)
TONES = {
    "left": [(392, 350)],
    "right": [(988, 110), (None, 80), (988, 110)],
    "stop": [(660, 80)],
    "rest": [(523, 140), (None, 60), (392, 220)],      # "move nothing" cue (online test, movement/rest)
}

_cache: dict[str, bytes] = {}
_lock = threading.Lock()


def _segment(freq, ms):
    n = int(FS_AUDIO * ms / 1000)
    if freq is None:
        return np.zeros(n)
    t = np.arange(n) / FS_AUDIO
    y = np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(4 * np.pi * freq * t)   # a little warmth
    ramp = min(n // 4, int(FS_AUDIO * 0.012))
    env = np.ones(n)
    env[:ramp] = np.linspace(0, 1, ramp)
    env[-ramp:] = np.linspace(1, 0, ramp)
    return y * env / 1.15


def wav_bytes(kind: str) -> bytes:
    """16-bit mono PCM WAV for a cue (cached)."""
    if kind not in _cache:
        y = np.concatenate([_segment(f, ms) for f, ms in TONES[kind]] + [np.zeros(int(FS_AUDIO * 0.02))])
        pcm = (np.clip(y * VOLUME, -1, 1) * 32767).astype("<i2").tobytes()
        hdr = (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
               + struct.pack("<IHHIIHH", 16, 1, 1, FS_AUDIO, FS_AUDIO * 2, 2, 16)
               + b"data" + struct.pack("<I", len(pcm)))
        _cache[kind] = hdr + pcm
    return _cache[kind]


def _play_windows(data: bytes) -> bool:
    try:
        import ctypes
        SND_MEMORY, SND_NODEFAULT = 0x0004, 0x0002
        buf = ctypes.create_string_buffer(data, len(data))
        with _lock:                                       # synchronous inside this worker thread
            return bool(ctypes.windll.winmm.PlaySoundW(buf, None, SND_MEMORY | SND_NODEFAULT))
    except Exception:  # noqa: BLE001
        return False


def _play(kind: str) -> None:
    data = wav_bytes(kind)
    if sys.platform.startswith("win") and _play_windows(data):
        return
    try:
        from PySide6.QtWidgets import QApplication
        for f, _ in TONES[kind]:
            if f is not None:
                QApplication.beep()
    except Exception:  # noqa: BLE001
        pass


def play(kind: str) -> None:
    """Non-blocking."""
    if kind in TONES:
        threading.Thread(target=_play, args=(kind,), daemon=True).start()
