"""Window-level features: log-variance, sub-band log-power, CSP."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .config import PipelineConfig
from .constants import CH_NAMES
from .pipeline import Processed


@dataclass
class Window:
    art: bool                         # contains an artifact (|clean| > threshold)
    v: np.ndarray | None = None       # feature vector (logvar / bandpower)
    cov: np.ndarray | None = None     # spatial covariance of proc (CSP)


def _logvar(seg: np.ndarray) -> np.ndarray:
    return np.log(seg.var(axis=0) + 1e-9)


def window_features(cfg: PipelineConfig, P: Processed, s: int, e: int) -> Window:
    art = bool(cfg.artifact and np.abs(P.clean[s:e]).max() > cfg.art_thr)
    if cfg.feature == "csp":
        seg = P.proc[s:e] - P.proc[s:e].mean(axis=0)
        return Window(art, cov=seg.T @ seg / len(seg))
    if cfg.feature == "logvar":
        return Window(art, v=_logvar(P.proc[s:e]))
    # bandpower: channel-major order  [ch0-b0, ch0-b1, ch1-b0, ...]
    v = np.stack([_logvar(f[s:e]) for f in P.fb], axis=1).reshape(-1)
    return Window(art, v=v)


def csp_pairs(cfg: PipelineConfig) -> int:
    return 2 if len(cfg.chans) >= 4 else 1


def feature_names(cfg: PipelineConfig) -> list[str]:
    if cfg.feature == "csp":
        m = csp_pairs(cfg)
        return [f"CSP{i + 1} (R↑)" for i in range(m)] + [f"CSP{2 * m - i} (L↑)" for i in range(m)]
    if cfg.feature == "logvar":
        return [f"{CH_NAMES[c]} log-var" for c in cfg.chans]
    return [f"{CH_NAMES[c]} {lo:g}–{hi:g}" for c in cfg.chans for lo, hi in cfg.bands]


class CSP:
    """Common Spatial Patterns for two classes (0 = left, 1 = right)."""

    def __init__(self, n_pairs: int = 1):
        self.n_pairs = n_pairs
        self.W: np.ndarray | None = None      # (2m, n_ch), rows are spatial filters

    def fit(self, covs: list[np.ndarray], y: np.ndarray) -> "CSP":
        covs = np.array([C / np.trace(C) for C in covs])
        y = np.asarray(y)
        C0, C1 = covs[y == 0].mean(axis=0), covs[y == 1].mean(axis=0)
        n = C0.shape[0]
        reg = 1e-10 * np.trace(C0 + C1) / n * np.eye(n)
        vals, vecs = eigh(C1, C0 + C1 + reg)            # ascending: last = max var for class 1 (right)
        order = np.argsort(vals)[::-1]
        m = self.n_pairs
        pick = np.r_[order[:m], order[-m:]]
        self.W = vecs[:, pick].T
        self.eigvals = vals[pick]
        return self

    def transform(self, C: np.ndarray) -> np.ndarray:
        v = np.einsum("ij,jk,ik->i", self.W, C, self.W)
        return np.log(v / v.sum() + 1e-12)
