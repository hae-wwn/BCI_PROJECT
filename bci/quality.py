"""Per-channel signal quality from the last few seconds of raw EEG.

Rules of thumb (dry/hybrid electrodes, uV):
    8–30 Hz rms   good < 30   warn < 60   bad >= 60
    mains rms     good < 10   warn < 30   bad >= 30    (before notch)
    sample jump   bad if any |Δx| > 500 uV in the window (electrode pop)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter

from .constants import CH_NAMES, FS, N_EEG
from .pipeline import SosFilter, bandpass_sos

GOOD, WARN, BAD = 0, 1, 2
LEVEL_NAME = {GOOD: "좋음", WARN: "주의", BAD: "나쁨"}


@dataclass
class ChannelQuality:
    ch: int
    rms: float          # 8–30 Hz
    line: float         # mains band
    jump: float         # max |Δx| (raw)
    level: int

    @property
    def name(self) -> str:
        return CH_NAMES[self.ch]

    def reason(self) -> str:
        r = []
        if self.jump > 500:
            r.append("튐(전극 접촉)")
        if self.line >= 10:
            r.append("전원 잡음")
        if self.rms >= 30:
            r.append("진폭 큼")
        return ", ".join(r) or "정상"


def _level(rms: float, line: float, jump: float) -> int:
    if jump > 500 or rms >= 60 or line >= 30:
        return BAD
    if rms >= 30 or line >= 10:
        return WARN
    return GOOD


class QualityMonitor:
    """Streaming: feed raw chunks (n, 8); read `metrics()` for the last `seconds`."""

    def __init__(self, fs: float = FS, mains: float = 60.0, seconds: float = 2.0):
        self.fs, self.n = fs, int(seconds * fs)
        self._x0 = None
        self.hp = SosFilter(butter(2, 1.0, btype="highpass", fs=fs, output="sos"), N_EEG)
        self.bp = SosFilter(bandpass_sos(8, 30, fs), N_EEG)
        self.ln = SosFilter(bandpass_sos(mains - 3, mains + 3, fs), N_EEG)
        self.buf_bp = np.zeros((0, N_EEG))
        self.buf_ln = np.zeros((0, N_EEG))
        self.buf_raw = np.zeros((0, N_EEG))
        self.seen = 0

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, float)[:, :N_EEG]
        if not len(x):
            return
        if self._x0 is None:
            self._x0 = x[0].copy()
        h = self.hp(x - self._x0)
        keep = lambda b, new: np.vstack([b, new])[-self.n:]  # noqa: E731
        self.buf_bp = keep(self.buf_bp, self.bp(h))
        self.buf_ln = keep(self.buf_ln, self.ln(h))
        self.buf_raw = keep(self.buf_raw, x)
        self.seen += len(x)

    @property
    def ready(self) -> bool:
        return self.seen >= self.n + self.fs        # skip filter settling

    def metrics(self) -> list[ChannelQuality]:
        if not self.ready:
            return []
        rms = np.sqrt((self.buf_bp ** 2).mean(axis=0))
        line = np.sqrt((self.buf_ln ** 2).mean(axis=0))
        jump = np.abs(np.diff(self.buf_raw, axis=0)).max(axis=0)
        return [ChannelQuality(i, float(rms[i]), float(line[i]), float(jump[i]), _level(rms[i], line[i], jump[i]))
                for i in range(N_EEG)]
