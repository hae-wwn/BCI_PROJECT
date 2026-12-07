"""Distinct cue tones so the task can be done with eyes closed.

    left  : one low tone   (440 Hz)
    right : two high tones (1000 Hz)
    stop  : one short mid tone (700 Hz) at the end of the cue / baseline

Windows uses winsound (no extra dependency); elsewhere falls back to the system beep.
"""
from __future__ import annotations

import sys
import threading
import time

TONES = {
    "left": [(440, 300)],
    "right": [(1000, 110), (None, 90), (1000, 110)],
    "stop": [(700, 80)],
}


def _play(seq):
    try:
        import winsound
        for f, ms in seq:
            if f is None:
                time.sleep(ms / 1000)
            else:
                winsound.Beep(int(f), int(ms))
    except Exception:  # noqa: BLE001 - non-Windows or no audio device
        try:
            from PySide6.QtWidgets import QApplication
            for f, _ in seq:
                if f is not None:
                    QApplication.beep()
        except Exception:  # noqa: BLE001
            pass


def play(kind: str) -> None:
    """Non-blocking."""
    seq = TONES.get(kind)
    if seq and sys.platform:
        threading.Thread(target=_play, args=(seq,), daemon=True).start()
