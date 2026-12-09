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
    peak: float                       # max |detrended 1–40 Hz signal| in the window (uV)
    v: np.ndarray | None = None       # feature vector (logvar / bandpower)
    cov: np.ndarray | None = None     # spatial covariance of proc (CSP)
    art: bool = False                 # excluded as artifact (set by mark_artifacts)


def _logvar(seg: np.ndarray) -> np.ndarray:
    return np.log(seg.var(axis=0) + 1e-9)


def peak_amp(seg: np.ndarray) -> float:
    """max |x| after removing each channel's linear trend in the window.

    Detrending keeps slow drift / filter settling from inflating every window,
    while blinks and electrode pops (fast, large) are still caught.
    """
    if len(seg) < 2:
        return 0.0
    return float(np.abs(detrend(seg, axis=0, type="linear")).max())


def is_artifact(seg: np.ndarray, thr: float) -> bool:
    return peak_amp(seg) > thr


def art_threshold(peaks, cfg: PipelineConfig) -> float:
    """Exclusion threshold (uV) for the given window peaks.

    fixed: cfg.art_thr | auto: (100 - art_pct)-th percentile of this data | none: inf
    """
    if cfg.art_mode == "none":
        return float("inf")
    if cfg.art_mode == "fixed":
        return float(cfg.art_thr)
    peaks = np.asarray(list(peaks), dtype=float)
    if peaks.size == 0 or cfg.art_pct <= 0:
        return float("inf")
    return float(np.percentile(peaks, 100.0 - min(cfg.art_pct, 99.0)))


def window_features(cfg: PipelineConfig, P: Processed, s: int, e: int) -> Window:
    src = P.art if P.art is not None else P.clean
    pk = peak_amp(src[s:e])
    if cfg.feature == "csp":
        seg = P.proc[s:e] - P.proc[s:e].mean(axis=0)
        return Window(pk, cov=seg.T @ seg / len(seg))
    if cfg.feature == "logvar":
        return Window(pk, v=_logvar(P.proc[s:e]))
    # bandpower / relpower (relpower: baseline is subtracted by the caller)
    # bandpower: channel-major order  [ch0-b0, ch0-b1, ch1-b0, ...]
    v = np.stack([_logvar(f[s:e]) for f in P.fb], axis=1).reshape(-1)
    return Window(pk, v=v)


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
