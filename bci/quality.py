"""Per-channel signal quality from the last few seconds of raw EEG.

Unicorn raw data carry a large, partly common-mode mains component (often
100–700 uV), which the notch/CAR remove. So the level is decided by what the
decoder actually sees, and mains is judged *relative* to the other channels
(a channel with much more mains than the rest has a worse contact).

    8–30 Hz rms          good < 30   warn < 60   bad >= 60   (uV)
    artifact (< 40 Hz)   bad if detrended |x| > 300 uV in the window (pop / movement)
    mains                warn if > 2.5 x median of all channels and > 100 uV
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, detrend, iirnotch, tf2sos

from .constants import CH_NAMES, FS, N_EEG
from .pipeline import SosFilter, bandpass_sos

GOOD, WARN, BAD = 0, 1, 2
LEVEL_NAME = {GOOD: "Good", WARN: "Check", BAD: "Bad"}
ART_THR = 300.0


@dataclass
class ChannelQuality:
    ch: int
    rms: float          # 8–30 Hz
    line: float         # mains band (before notch)
    peak: float         # detrended max |x| below 40 Hz
    line_rel: float     # mains relative to the channel median
    level: int

    @property
    def name(self) -> str:
        return CH_NAMES[self.ch]

    @property
    def jump(self) -> float:            # backwards-compatible name
        return self.peak

    def reason(self) -> str:
        r = []
        if self.peak > ART_THR:
            r.append("spike/movement")
        if self.rms >= 30:
            r.append("large 8–30 Hz amplitude")
        if self.line_rel > 2.5 and self.line > 100:
            r.append("more mains noise than other channels (check contact)")
        return ", ".join(r) or "OK"


def _levels(rms, line, peak):
    med = max(float(np.median(line)), 1e-6)
    rel = line / med
    out = []
    for i in range(len(rms)):
        if peak[i] > ART_THR or rms[i] >= 60:
            lv = BAD
        elif rms[i] >= 30 or (rel[i] > 2.5 and line[i] > 100):
            lv = WARN
        else:
            lv = GOOD
        out.append(lv)
    return rel, out


class QualityMonitor:
    """Streaming: feed raw chunks (n, 8); read `metrics()` for the last `seconds`."""

    def __init__(self, fs: float = FS, mains: float = 60.0, seconds: float = 2.0):
        self.fs, self.n = fs, int(seconds * fs)
        self._x0 = None
        self.hp = SosFilter(butter(2, 1.0, btype="highpass", fs=fs, output="sos"), N_EEG)
        self.notch = SosFilter(tf2sos(*iirnotch(mains, 30.0, fs)), N_EEG)
        self.lp = SosFilter(butter(4, 40.0, btype="lowpass", fs=fs, output="sos"), N_EEG)
        self.bp = SosFilter(bandpass_sos(8, 30, fs), N_EEG)
        self.ln = SosFilter(bandpass_sos(mains - 3, mains + 3, fs), N_EEG)
        self.buf_bp = np.zeros((0, N_EEG))
        self.buf_ln = np.zeros((0, N_EEG))
        self.buf_lp = np.zeros((0, N_EEG))
        self.seen = 0

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, float)[:, :N_EEG]
        if not len(x):
            return
        if self._x0 is None:
            self._x0 = x[0].copy()
        h = self.hp(x - self._x0)
        hn = self.notch(h)
        keep = lambda b, new: np.vstack([b, new])[-self.n:]  # noqa: E731
        self.buf_bp = keep(self.buf_bp, self.bp(hn))
        self.buf_ln = keep(self.buf_ln, self.ln(h))
        self.buf_lp = keep(self.buf_lp, self.lp(hn))
        self.seen += len(x)

    @property
    def ready(self) -> bool:
        return self.seen >= self.n + self.fs        # skip filter settling

    def metrics(self) -> list[ChannelQuality]:
        if not self.ready:
            return []
        rms = np.sqrt((self.buf_bp ** 2).mean(axis=0))
        line = np.sqrt((self.buf_ln ** 2).mean(axis=0))
        peak = np.abs(detrend(self.buf_lp, axis=0)).max(axis=0)
        rel, lv = _levels(rms, line, peak)
        return [ChannelQuality(i, float(rms[i]), float(line[i]), float(peak[i]), float(rel[i]), lv[i])
                for i in range(N_EEG)]
