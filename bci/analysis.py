"""ERD/ERS time courses and class-wise PSD (Pfurtscheller-style averaging)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import sosfilt, welch

from .config import PipelineConfig
from .features import art_threshold, channel_peaks, majority
from .pipeline import bandpass_sos, offline_cache


@dataclass
class ChannelERD:
    ch: int
    t: np.ndarray                     # s relative to cue onset
    erd: dict[int, np.ndarray]        # label -> ERD % (negative = desynchronisation)
    freqs: np.ndarray
    psd: dict[int, np.ndarray]        # label -> PSD during cue (uV^2/Hz)
    n: dict[int, int]


def psd(x: np.ndarray, fs: float, nperseg: int = 256):
    f, p = welch(x, fs=fs, nperseg=min(nperseg, len(x)), axis=0)
    return f, p


def erd_analysis(rec, cfg: PipelineConfig, band=(8.0, 13.0), pre: float = 1.0, post: float = 1.0,
                 smooth: float = 0.5) -> tuple[list[ChannelERD], int]:
    """Band power averaged over trials, then expressed relative to the pre-cue baseline [-pre, 0]."""
    cfg_c = cfg.with_(feature="logvar")
    P = offline_cache.get(rec, cfg_c)
    fs, n = rec.fs, rec.n
    dur = min(t.dur for t in rec.task_trials)
    npre, npost, ncue = round(pre * fs), round(post * fs), round(dur * fs)
    L = npre + ncue + npost
    t_axis = (np.arange(L) - npre) / fs
    bp = sosfilt(bandpass_sos(*band, fs=fs), P.clean, axis=0)
    power = uniform_filter1d(bp ** 2, size=max(1, round(smooth * fs)), axis=0)

    cand = [(t, channel_peaks(P.art[t.onset - npre:t.onset - npre + L])) for t in rec.task_trials
            if t.onset - npre >= 0 and t.onset - npre + L <= n]
    thr = art_threshold([pk for _, pk in cand], cfg)
    good = [t for t, pk in cand if not majority(pk > thr)]     # same rule as training
    excluded = len(cand) - len(good)

    out = []
    for k, ch in enumerate(cfg.chans):
        erd, ps, cnt = {}, {}, {}
        freqs = np.array([])
        for lab in (0, 1):
            tr = [t for t in good if t.cls == lab]
            cnt[lab] = len(tr)
            if not tr:
                continue
            ep = np.stack([power[t.onset - npre:t.onset - npre + L, k] for t in tr])
            m = ep.mean(axis=0)
            erd[lab] = (m / m[:npre].mean() - 1.0) * 100.0
            seg_ps = []
            for t in tr:
                a, b = t.onset + round(0.5 * fs), t.onset + round(t.dur * fs)
                freqs, p = psd(P.clean[a:b, k], fs)
                seg_ps.append(p)
            ps[lab] = np.mean(seg_ps, axis=0)
        out.append(ChannelERD(ch, t_axis, erd, freqs, ps, cnt))
    return out, excluded
