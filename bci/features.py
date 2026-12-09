"""Window-level features: log-variance, sub-band log-power, CSP."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.signal import detrend

from .config import PipelineConfig
from .constants import CH_NAMES
from .pipeline import Processed


@dataclass
class Window:
    peak: float                       # max |detrended 1–40 Hz signal| over channels (uV)
    v: np.ndarray | None = None       # feature vector (logvar / bandpower)
    cov: np.ndarray | None = None     # spatial covariance of proc (CSP)
    art: bool = False                 # majority of channels over threshold -> excluded from training
    n_bad: int = 0                    # channels over threshold (clipped if not excluded)


def _logvar(seg: np.ndarray) -> np.ndarray:
    return np.log(seg.var(axis=0) + 1e-9)


def _abs_detrended(seg: np.ndarray) -> np.ndarray:
    """|x| after removing each channel's linear trend in the window.

    Detrending keeps slow drift / filter settling from inflating every window,
    while blinks and electrode pops (fast, large) are still caught.
    """
    if len(seg) < 2:
        return np.zeros_like(seg, dtype=float)
    return np.abs(detrend(seg, axis=0, type="linear"))


def channel_peaks(seg: np.ndarray) -> np.ndarray:
    """Per-channel max |detrended x| (uV)."""
    return _abs_detrended(seg).max(axis=0) if len(seg) else np.zeros(seg.shape[1])


def peak_amp(seg: np.ndarray) -> float:
    return float(channel_peaks(seg).max()) if seg.size else 0.0


def is_artifact(seg: np.ndarray, thr: float) -> bool:
    """Majority of channels exceed thr (single-channel input: that channel)."""
    return majority(channel_peaks(seg) > thr)


def majority(bad: np.ndarray) -> bool:
    return bool(2 * int(np.sum(bad)) > len(bad))


def art_threshold(peaks, cfg: PipelineConfig) -> float:
    """Clip/exclusion threshold (uV) given per-channel window peaks.

    fixed: cfg.art_thr | auto: (100 - art_pct)-th percentile of this data | none: inf
    """
    if cfg.art_mode == "none":
        return float("inf")
    if cfg.art_mode == "fixed":
        return float(cfg.art_thr)
    peaks = [np.ravel(p) for p in peaks]
    peaks = np.concatenate(peaks) if peaks else np.array([])
    if peaks.size == 0 or cfg.art_pct <= 0:
        return float("inf")
    return float(np.percentile(peaks, 100.0 - min(cfg.art_pct, 99.0)))


def window_features(cfg: PipelineConfig, P: Processed, s: int, e: int, thr: float = float("inf")) -> Window:
    """Features of one window.

    Channels whose detrended 1–40 Hz amplitude exceeds thr are clipped: their filtered samples are
    scaled by thr/|x| wherever |x| > thr, so a blink or pop cannot dominate the band power.
    If a majority of channels exceed thr the window is flagged (art) and left out of training.
    """
    src = P.art if P.art is not None else P.clean
    a = _abs_detrended(src[s:e])
    chp = a.max(axis=0) if len(a) else np.zeros(src.shape[1])
    bad = chp > thr
    gain = np.minimum(1.0, thr / np.maximum(a, 1e-12)) if bad.any() else None
    clip = (lambda x: x * gain) if gain is not None else (lambda x: x)  # noqa: E731
    w = Window(float(chp.max()) if chp.size else 0.0, art=majority(bad), n_bad=int(bad.sum()))
    if cfg.feature == "csp":
        seg = clip(P.proc[s:e])
        seg = seg - seg.mean(axis=0)
        w.cov = seg.T @ seg / len(seg)
    elif cfg.feature == "logvar":
        w.v = _logvar(clip(P.proc[s:e]))
    else:
        # bandpower / relpower (relpower: baseline is subtracted by the caller)
        # bandpower: channel-major order  [ch0-b0, ch0-b1, ch1-b0, ...]
        w.v = np.stack([_logvar(clip(f[s:e])) for f in P.fb], axis=1).reshape(-1)
    return w


def csp_pairs(cfg: PipelineConfig) -> int:
    return 2 if len(cfg.chans) >= 4 else 1


def feature_names(cfg: PipelineConfig) -> list[str]:
    if cfg.feature == "csp":
        m = csp_pairs(cfg)
        return [f"CSP{i + 1} (R↑)" for i in range(m)] + [f"CSP{2 * m - i} (L↑)" for i in range(m)]
    if cfg.feature == "logvar":
        return [f"{CH_NAMES[c]} log-var" for c in cfg.chans]
    suf = " Δ" if cfg.feature == "relpower" else ""
    return [f"{CH_NAMES[c]} {lo:g}–{hi:g}{suf}" for c in cfg.chans for lo, hi in cfg.bands]


class CSP:
    """Common Spatial Patterns for two classes (0 = left, 1 = right)."""

    def __init__(self, n_pairs: int = 1, shrink: float = 0.05):
        self.n_pairs = n_pairs
        self.shrink = shrink                  # covariance shrinkage: keeps CSP stable when channels are
        self.W: np.ndarray | None = None      # rank-deficient (e.g. CAR) or data are few. Rows = filters

    def fit(self, covs: list[np.ndarray], y: np.ndarray) -> "CSP":
        covs = np.array([C / np.trace(C) for C in covs])
        y = np.asarray(y)
        C0, C1 = covs[y == 0].mean(axis=0), covs[y == 1].mean(axis=0)
        n = C0.shape[0]
        a = self.shrink
        C0 = (1 - a) * C0 + a * np.trace(C0) / n * np.eye(n)
        C1 = (1 - a) * C1 + a * np.trace(C1) / n * np.eye(n)
        vals, vecs = eigh(C1, C0 + C1)                  # ascending: last = max var for class 1 (right)
        order = np.argsort(vals)[::-1]
        m = self.n_pairs
        pick = np.r_[order[:m], order[-m:]]
        self.W = vecs[:, pick].T
        self.eigvals = vals[pick]
        return self

    def transform(self, C: np.ndarray) -> np.ndarray:
        v = np.maximum(np.einsum("ij,jk,ik->i", self.W, C, self.W), 1e-12)
        return np.log(v / v.sum())
