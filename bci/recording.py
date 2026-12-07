"""Recording container + file I/O (JSON compatible with the HTML version, NPZ, CSV)."""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .constants import CH_NAMES, FS, N_EEG

_uid = itertools.count(1)


@dataclass
class Trial:
    onset: int        # sample index of cue onset
    label: int        # 0 = left arm, 1 = right arm
    dur: float        # cue duration (s)


class Recording:
    """Growing (n, 8) EEG buffer in microvolts plus cue-locked trials."""

    def __init__(self, fs: float = FS):
        self.fs = fs
        self.uid = next(_uid)
        self._chunks: list[np.ndarray] = []
        self._data: np.ndarray | None = np.zeros((0, N_EEG))
        self.n = 0
        self.trials: list[Trial] = []
        self.meta: dict = {}

    # ------------------------------------------------------------ data
    def append(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=float).reshape(-1, N_EEG)
        if len(chunk):
            self._chunks.append(chunk)
            self.n += len(chunk)
            self._data = None

    @property
    def data(self) -> np.ndarray:
        if self._data is None:
            self._data = np.concatenate(self._chunks) if self._chunks else np.zeros((0, N_EEG))
            self._chunks = [self._data]
        return self._data

    @property
    def duration(self) -> float:
        return self.n / self.fs

    def add_trial(self, onset: int, label: int, dur: float) -> None:
        self.trials.append(Trial(int(onset), int(label), float(dur)))

    def class_counts(self) -> tuple[int, int]:
        n_left = sum(t.label == 0 for t in self.trials)
        return n_left, len(self.trials) - n_left

    def crop(self, start: int, end: int) -> "Recording":
        """New recording with samples [start, end); trials inside are re-indexed."""
        start, end = max(0, int(start)), min(self.n, int(end))
        out = Recording(self.fs)
        out.append(self.data[start:end])
        for t in self.trials:
            if start <= t.onset and t.onset + round(t.dur * self.fs) <= end:
                out.add_trial(t.onset - start, t.label, t.dur)
        out.meta = dict(self.meta, cropped_from=[start, end])
        return out

    def calibration_segment(self, pre: float = 5.0, post: float = 3.0) -> "Recording":
        """Only the calibration part: first cue - pre  …  last cue end + post (s)."""
        if not self.trials:
            raise ValueError("녹화된 trial이 없습니다")
        first = min(t.onset for t in self.trials)
        last = max(t.onset + round(t.dur * self.fs) for t in self.trials)
        return self.crop(first - round(pre * self.fs), last + round(post * self.fs))

    # ------------------------------------------------------------ I/O
    def save(self, path: str | Path) -> None:
        ext = Path(path).suffix.lower()
        {".npz": self.save_npz, ".csv": self.save_csv}.get(ext, self.save_json)(path)

    def save_json(self, path: str | Path) -> None:
        d = {"format": "unicorn-mi-v2", "fs": self.fs, "channels": CH_NAMES, "unit": "uV",
             "trials": [asdict(t) for t in self.trials], "meta": self.meta,
             "raw": np.round(self.data.T, 2).tolist()}
        Path(path).write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")

    def save_npz(self, path: str | Path) -> None:
        tr = np.array([[t.onset, t.label, t.dur] for t in self.trials]).reshape(-1, 3)
        np.savez_compressed(path, data=self.data.astype(np.float32), fs=self.fs, trials=tr,
                            channels=np.array(CH_NAMES), meta=np.array(json.dumps(self.meta, ensure_ascii=False)))

    def save_csv(self, path: str | Path) -> None:
        marker = np.zeros(self.n, dtype=int)
        for t in self.trials:
            if t.onset < self.n:
                marker[t.onset] = t.label + 1          # 1 = left cue onset, 2 = right cue onset
        t_s = np.arange(self.n) / self.fs
        arr = np.column_stack([np.arange(self.n), t_s, self.data, marker])
        header = "sample,time_s," + ",".join(CH_NAMES) + ",marker"
        np.savetxt(path, arr, delimiter=",", header=header, comments="",
                   fmt=["%d", "%.3f"] + ["%.2f"] * N_EEG + ["%d"])

    @classmethod
    def load(cls, path: str | Path, default_dur: float = 4.0) -> "Recording":
        path = Path(path)
        rec = None
        if path.suffix.lower() == ".npz":
            z = np.load(path)
            rec = cls(float(z["fs"]))
            rec.append(z["data"])
            for onset, label, dur in z["trials"]:
                rec.add_trial(onset, label, dur)
            if "meta" in z.files:
                rec.meta = json.loads(str(z["meta"]))
        else:
            d = json.loads(path.read_text(encoding="utf-8"))
            rec = cls(d.get("fs", FS))
            rec.append(np.asarray(d["raw"], dtype=float).T)
            for t in d.get("trials", []):
                rec.add_trial(t["onset"], t["label"], t.get("dur", default_dur))
            rec.meta = d.get("meta", {})
        return rec
