"""Causal preprocessing pipeline.

    raw (n, 8) ─ DC offset removal ─ high-pass ─ notch ─ spatial filter ─► clean (n, nc)
                                                       └ band-pass ─► proc (n, nc)
                                                                     └ sub-band filters ─► fb[b] (n, nc)

All filters are causal IIR with persistent state, so feeding a recording chunk
by chunk (online) gives exactly the same output as processing it at once
(offline/training). That guarantees train/test consistency.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

from .config import PipelineConfig
from .constants import FS, N_EEG


ART_BAND = (1.0, 40.0)   # Hz; artifact detection band: no slow sway (<1 Hz), no residual mains (>40 Hz)


class SosFilter:
    """Stateful multi-channel second-order-sections filter."""

    def __init__(self, sos: np.ndarray, n_ch: int):
        self.sos = sos
        self.zi = np.zeros((sos.shape[0], 2, n_ch))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


def bandpass_sos(lo: float, hi: float, fs: float = FS, order: int = 4) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    lo = max(0.1, min(lo, hi - 0.5))
    return butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


@dataclass
class Processed:
    clean: np.ndarray            # after HP / notch / spatial filter, (n, nc)
    proc: np.ndarray             # after band-pass, (n, nc)
    fb: list[np.ndarray]         # per sub-band (bandpower feature only), each (n, nc)
    art: np.ndarray | None = None  # clean band-passed 1–40 Hz: used for artifact detection


class Pipeline:
    def __init__(self, cfg: PipelineConfig, fs: float = FS):
        self.cfg, self.fs = cfg, fs
        nc = len(cfg.chans)
        self._x0: np.ndarray | None = None
        self.hp = SosFilter(butter(2, cfg.hp_freq, btype="highpass", fs=fs, output="sos"), N_EEG) if cfg.hp else None
        self.notch = SosFilter(tf2sos(*iirnotch(cfg.notch_freq, 30.0, fs)), N_EEG) if cfg.notch else None
        self.bp = SosFilter(bandpass_sos(cfg.bp_lo, cfg.bp_hi, fs), nc) if cfg.bandpass else None
        self.fb = [SosFilter(bandpass_sos(lo, hi, fs), nc) for lo, hi in cfg.bands] if cfg.feature in ("bandpower", "relpower") else []
        self.art_lp = SosFilter(bandpass_sos(*ART_BAND, fs), nc)

    def process(self, x: np.ndarray) -> Processed:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] < N_EEG:
            raise ValueError("expected (n_samples, 8) EEG array")
        x = x[:, :N_EEG]
        if self._x0 is None and len(x):
            self._x0 = x[0].copy()          # remove the large DC offset -> short filter transient
        x = x - self._x0
        if self.hp:
            x = self.hp(x)
        if self.notch:
            x = self.notch(x)
        c = list(self.cfg.chans)
        sp = self.cfg.spatial
        if sp == "car":
            clean = x[:, c] - x.mean(axis=1, keepdims=True)
        elif sp == "lap":                                        # approx.: no true neighbours on Unicorn
            clean = x[:, c] - x[:, [0, 2, 4]].mean(axis=1, keepdims=True)
        elif sp == "cz":
            clean = x[:, c] - np.where(np.array(c) == 2, 0.0, 1.0) * x[:, [2]]
        else:
            clean = x[:, c].copy()
        proc = self.bp(clean) if self.bp else clean
        fb = [f(proc) for f in self.fb]
        return Processed(clean, proc, fb, self.art_lp(clean))


def process_offline(data: np.ndarray, cfg: PipelineConfig, fs: float = FS) -> Processed:
    return Pipeline(cfg, fs).process(data)


class OfflineCache:
    """Caches offline processing per (recording uid, length, config)."""

    def __init__(self, maxsize: int = 12):
        self.maxsize = maxsize
        self._d: dict = {}

    def get(self, rec, cfg: PipelineConfig) -> Processed:
        key = (rec.uid, rec.n, cfg)
        if key not in self._d:
            if len(self._d) >= self.maxsize:
                self._d.pop(next(iter(self._d)))
            self._d[key] = process_offline(rec.data, cfg, rec.fs)
        return self._d[key]

    def clear(self) -> None:
        self._d.clear()


offline_cache = OfflineCache()
