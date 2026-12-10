"""Recording container + file I/O (JSON compatible with the HTML version, NPZ, CSV)."""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .constants import CH_NAMES, FS, LABEL_SCHEME, LEFT, N_EEG, REST, RIGHT

_uid = itertools.count(1)


@dataclass
class Trial:
    onset: int        # sample index of cue onset
    label: int        # 0 = rest (baseline), 1 = left, 2 = right
    dur: float        # cue duration (s)

    @property
    def cls(self) -> int | None:
        """Binary class for the left/right decoder (0 = left, 1 = right); None for rest."""
        return {LEFT: 0, RIGHT: 1}.get(self.label)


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

    def extend(self, other: "Recording", gap: float = 5.0) -> None:
        """Append another recording (e.g. an earlier session) with its trials.

        The other recording is offset so the junction has no DC step, and a short
        flat gap is inserted so filters settle before its first trial.
        """
        if other.fs != self.fs:
            raise ValueError("Recordings with different sampling rates cannot be merged")
        d = other.data
        if not len(d):
            return
        last = self.data[-1] if self.n else d[0]
        d = d - d[0] + last
        if self.n and gap > 0:
            self.append(np.repeat(last[None, :], round(gap * self.fs), axis=0))
        start = self.n
        self.append(d)
        for t in other.trials:
            self.add_trial(t.onset + start, t.label, t.dur)
        self.meta.setdefault("merged", []).append(other.meta.get("saved_at") or other.meta.get("subject") or "file")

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
        """(left, right) trial counts."""
        return sum(t.label == LEFT for t in self.trials), sum(t.label == RIGHT for t in self.trials)

    @property
    def task_trials(self) -> list[Trial]:
        return [t for t in self.trials if t.cls is not None]

    @property
    def rest_seconds(self) -> float:
        return sum(t.dur for t in self.trials if t.label == REST)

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
            raise ValueError("No trials recorded")
        first = min(t.onset for t in self.trials)
        last = max(t.onset + round(t.dur * self.fs) for t in self.trials)
        return self.crop(first - round(pre * self.fs), last + round(post * self.fs))

    # ------------------------------------------------------------ I/O
    def save(self, path: str | Path) -> None:
        ext = Path(path).suffix.lower()
        {".npz": self.save_npz, ".csv": self.save_csv}.get(ext, self.save_json)(path)

    def save_json(self, path: str | Path) -> None:
        d = {"format": "unicorn-mi-v3", "label_scheme": LABEL_SCHEME, "fs": self.fs, "channels": CH_NAMES, "unit": "uV",
             "trials": [asdict(t) for t in self.trials], "meta": self.meta,
             "raw": np.round(self.data.T, 2).tolist()}
        Path(path).write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")

    def save_npz(self, path: str | Path) -> None:
        tr = np.array([[t.onset, t.label, t.dur] for t in self.trials]).reshape(-1, 3)
        np.savez_compressed(path, data=self.data.astype(np.float32), fs=self.fs, trials=tr,
                            channels=np.array(CH_NAMES), meta=np.array(json.dumps(self.meta, ensure_ascii=False)),
                            label_scheme=np.array(LABEL_SCHEME))

    def save_csv(self, path: str | Path) -> None:
        marker = np.full(self.n, -1, dtype=int)    # -1 = no event; else label at onset (0 rest, 1 left, 2 right)
        for t in self.trials:
            if t.onset < self.n:
                marker[t.onset] = t.label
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
            legacy = "label_scheme" not in z.files          # v2: 0 = left, 1 = right
            for onset, label, dur in z["trials"]:
                rec.add_trial(onset, int(label) + (1 if legacy else 0), dur)
            if "meta" in z.files:
                rec.meta = json.loads(str(z["meta"]))
        else:
            d = json.loads(path.read_text(encoding="utf-8"))
            rec = cls(d.get("fs", FS))
            rec.append(np.asarray(d["raw"], dtype=float).T)
            legacy = "label_scheme" not in d                 # v2 / HTML version: 0 = left, 1 = right
            for t in d.get("trials", []):
                rec.add_trial(t["onset"], int(t["label"]) + (1 if legacy else 0), t.get("dur", default_dur))
            rec.meta = d.get("meta", {})
        return rec
