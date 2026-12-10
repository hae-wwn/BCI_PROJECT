"""Pipeline configuration (immutable, hashable -> usable as a cache key)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from .constants import CH_NAMES

SPATIAL_FILTERS = {"none": "None", "car": "CAR", "lap": "Laplacian (approx.)", "cz": "Cz re-reference"}
TARGETS = {"lr": "Left / Right hand", "move": "Movement / Rest"}
TARGET_CLASSES = {"lr": ("Left", "Right"), "move": ("Rest", "Movement")}
ART_MODES = {"auto": "Auto (top %)", "fixed": "Fixed (μV)", "none": "Off"}
FEATURES = {"bandpower": "Band log-power", "relpower": "Band log-power (vs. baseline)",
            "logvar": "log-variance", "csp": "CSP + log-variance"}


@dataclass(frozen=True)
class PipelineConfig:
    chans: tuple[int, ...] = (1, 3)          # 0-based: 1 = C3 (electrode 2), 3 = C4 (electrode 4)
    hp: bool = True
    hp_freq: float = 0.5
    notch: bool = True
    notch_freq: float = 60.0                 # Korea: 60 Hz mains
    spatial: str = "car"                     # none | car | lap | cz
    bandpass: bool = True
    bp_lo: float = 8.0
    bp_hi: float = 30.0
    art_mode: str = "auto"                   # auto: drop top art_pct % windows | fixed: > art_thr | none
    art_thr: float = 150.0                   # uV, detrended 1–40 Hz signal (fixed mode)
    art_pct: float = 10.0                    # % of windows dropped (auto mode)
    feature: str = "bandpower"               # bandpower | relpower | logvar | csp
    bands: tuple[tuple[float, float], ...] = ((8.0, 13.0), (13.0, 30.0))
    win: float = 1.0                         # s, analysis window
    shrinkage: float = 0.1                   # LDA shrinkage
    target: str = "lr"                       # lr: left vs right | move: movement vs rest

    def validate(self) -> None:
        if not self.chans:
            raise ValueError("Select at least one channel")
        if self.feature == "csp" and len(self.chans) < 2:
            raise ValueError("CSP needs at least 2 channels")
        if self.feature in ("bandpower", "relpower") and not self.bands:
            raise ValueError("Enter at least one sub-band (e.g. 8-13, 13-30)")
        if self.spatial not in SPATIAL_FILTERS:
            raise ValueError(f"unknown spatial filter {self.spatial}")
        if self.feature not in FEATURES:
            raise ValueError(f"unknown feature {self.feature}")
        if self.art_mode not in ART_MODES:
            raise ValueError(f"unknown artifact mode {self.art_mode}")
        if self.target not in TARGETS:
            raise ValueError(f"unknown target {self.target}")

    def effective(self) -> "PipelineConfig":
        """Config actually used for training: baseline-relative features need a cue, so for
        movement-vs-rest decoding 'relpower' falls back to absolute band power."""
        if self.target == "move" and self.feature == "relpower":
            return replace(self, feature="bandpower")
        return self

    @property
    def artifact(self) -> bool:
        return self.art_mode != "none"

    @property
    def classes(self) -> tuple[str, str]:
        return TARGET_CLASSES[self.target]

    def with_(self, **kw) -> "PipelineConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        d = dict(d)
        d["chans"] = tuple(d.get("chans", (1, 3)))
        d["bands"] = tuple(tuple(b) for b in d.get("bands", ((8, 13), (13, 30))))
        if "art_mode" not in d and "artifact" in d:          # pre-0.4.3 settings
            d["art_mode"] = "fixed" if d["artifact"] else "none"
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        s = (["[move/rest]"] if self.target == "move" else []) + ["/".join(CH_NAMES[c] for c in self.chans)]
        if self.hp:
            s.append(f"HP {self.hp_freq:g}Hz")
        if self.notch:
            s.append(f"notch {self.notch_freq:g}")
        if self.spatial != "none":
            s.append(SPATIAL_FILTERS[self.spatial])
        if self.bandpass:
            s.append(f"BP {self.bp_lo:g}–{self.bp_hi:g}")
        if self.art_mode == "fixed":
            s.append(f"art>{self.art_thr:g}μV")
        elif self.art_mode == "auto":
            s.append(f"art top {self.art_pct:g}%")
        if self.feature in ("bandpower", "relpower"):
            s.append(("ERD " if self.feature == "relpower" else "band-power ") + ",".join(f"{a:g}–{b:g}" for a, b in self.bands))
        else:
            s.append({"logvar": "log-var", "csp": "CSP"}[self.feature])
        return " · ".join(s)


def parse_bands(text: str) -> tuple[tuple[float, float], ...]:
    out = []
    for tok in text.replace(";", ",").split(","):
        parts = tok.replace("~", "-").split("-")
        if len(parts) == 2:
            try:
                lo, hi = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if hi > lo:
                out.append((lo, hi))
    return tuple(out)
