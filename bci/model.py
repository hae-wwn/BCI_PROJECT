"""Dataset building, model fitting (CSP? + z-score + shrinkage LDA), cross-validation."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import PipelineConfig
from .features import CSP, Window, art_threshold, csp_pairs, window_features
from .pipeline import offline_cache

STEP_S = 0.25        # sliding-window step inside a trial (s)
START_S = 0.5        # skip reaction time after cue onset (s)
BASE_S = (-1.5, -0.1)  # pre-cue baseline for 'relpower' (ERD-like) features (s)


@dataclass
class TrialWindows:
    label: int
    wins: list[Window]

    @property
    def clean(self) -> list[Window]:
        return [w for w in self.wins if not w.art]


class Dataset(list):
    """list[TrialWindows] + the artifact threshold (uV) that was applied to it."""
    art_thr: float = float("inf")


def mark_artifacts(T: list[TrialWindows], cfg: PipelineConfig) -> Dataset:
    thr = art_threshold((w.peak for t in T for w in t.wins), cfg)
    for t in T:
        for w in t.wins:
            w.art = w.peak > thr
    out = Dataset(T)
    out.art_thr = thr
    return out


def build_dataset(rec, cfg: PipelineConfig) -> Dataset:
    cfg.validate()
    cfg = cfg.effective()
    T = _build_move_dataset(rec, cfg) if cfg.target == "move" else _build_lr_dataset(rec, cfg)
    return mark_artifacts(T, cfg)


def _build_lr_dataset(rec, cfg: PipelineConfig) -> list[TrialWindows]:
    P = offline_cache.get(rec, cfg)
    fs = rec.fs
    W, step, s0 = round(cfg.win * fs), round(STEP_S * fs), round(START_S * fs)
    out = []
    for t in rec.task_trials:                      # left/right only; rest (baseline) is not a decoder class
        end = min(t.onset + round(t.dur * fs), rec.n)
        wins = [window_features(cfg, P, e - W, e) for e in range(t.onset + s0 + W, end + 1, step)]
        if cfg.feature == "relpower":            # log power relative to this trial's pre-cue baseline
            b0, b1 = t.onset + round(BASE_S[0] * fs), t.onset + round(BASE_S[1] * fs)
            if b0 < 0:
                continue
            base = window_features(cfg, P, b0, b1)
            for w in wins:
                w.v = w.v - base.v
                w.peak = max(w.peak, base.peak)
        if wins:
            out.append(TrialWindows(t.cls, wins))
    return out


PRE_S = (-3.0, -0.1)   # pre-cue rest region used as 'rest' class (s), never closer than 1 s to the previous cue end


def _build_move_dataset(rec, cfg: PipelineConfig) -> list[TrialWindows]:
    """Movement (label 1) = cue periods of both hands; rest (label 0) = pre-cue fixation + baseline chunks."""
    P = offline_cache.get(rec, cfg)
    fs = rec.fs
    W, step, s0 = round(cfg.win * fs), round(STEP_S * fs), round(START_S * fs)
    win = lambda a, b: [window_features(cfg, P, e - W, e) for e in range(a + W, b + 1, step)]  # noqa: E731
    out = []
    trials = sorted(rec.trials, key=lambda t: t.onset)
    ends = [(t.onset, t.onset + round(t.dur * fs)) for t in trials]
    task = rec.task_trials
    cue_len = round(float(np.median([t.dur for t in task])) * fs) if task else round(4 * fs)
    for t in task:
        w = win(t.onset + s0, min(t.onset + round(t.dur * fs), rec.n))
        if w:
            out.append(TrialWindows(1, w))
        prev_end = max([e for o, e in ends if o < t.onset], default=0)
        a = max(prev_end + round(1.0 * fs), t.onset + round(PRE_S[0] * fs))
        w = win(max(a, 0), t.onset + round(PRE_S[1] * fs))
        if w:
            out.append(TrialWindows(0, w))
    for t in rec.trials:
        if t.cls is None:                                   # baseline (label 0) -> chunks of cue length
            seg0, seg1 = t.onset + s0, min(t.onset + round(t.dur * fs), rec.n)
            for c0 in range(seg0, seg1 - cue_len + 1, cue_len):
                w = win(c0, c0 + cue_len)
                if w:
                    out.append(TrialWindows(0, w))
    return out


@dataclass
class Model:
    cfg: PipelineConfig
    csp: CSP | None
    clf: object                       # sklearn pipeline (scaler + LDA)
    cv: "CVResult | None" = None
    art_thr: float = float("inf")     # artifact threshold (uV) resolved on the training data

    def is_artifact(self, w: Window) -> bool:
        return w.peak > self.art_thr

    def features(self, w: Window) -> np.ndarray:
        return self.csp.transform(w.cov) if self.csp is not None else w.v

    def decision(self, w: Window) -> float:
        """> 0 -> right arm, < 0 -> left arm (LDA log-odds)."""
        return float(self.clf.decision_function(self.features(w)[None, :])[0])

    def prob_right(self, w: Window) -> float:
        return float(1.0 / (1.0 + np.exp(-self.decision(w))))


def fit_model(cfg: PipelineConfig, trials: list[TrialWindows]) -> Model:
    cfg = cfg.effective()
    wins, y = [], []
    for t in trials:
        for w in t.clean:
            wins.append(w)
            y.append(t.label)
    y = np.array(y)
    if (y == 0).sum() < 2 or (y == 1).sum() < 2:
        raise ValueError("아티팩트 제외 후 클래스별 데이터가 부족합니다")
    csp = CSP(csp_pairs(cfg)).fit([w.cov for w in wins], y) if cfg.feature == "csp" else None
    m = Model(cfg, csp, None)
    X = np.array([m.features(w) for w in wins])
    m.clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage=cfg.shrinkage,
                                                                      priors=[0.5, 0.5]))   # trials differ in window count
    m.clf.fit(X, y)
    return m


@dataclass
class CVResult:
    acc: float                 # trial-level (mean decision over windows)
    win_acc: float             # window-level (closer to real-time behaviour)
    cm: np.ndarray             # rows = true (L, R), cols = predicted
    n_used: int
    n_total: int
    art_frac: float            # fraction of windows excluded
    n_left: int
    n_right: int
    chance: float = 0.5
    art_thr: float = float("inf")   # threshold actually applied (uV)
    trials: list = field(default_factory=list, repr=False)

    @property
    def significant(self) -> bool:
        return self.acc >= self.chance


def chance_level(n: int, alpha: float = 0.05) -> float:
    """Smallest accuracy significantly above 50 % (one-sided binomial test)."""
    if n <= 0:
        return 1.0
    for k in range(n + 1):
        if binom.sf(k - 1, n, 0.5) <= alpha:
            return k / n
    return 1.0


def cross_validate(rec, cfg: PipelineConfig, k: int = 5, seed: int = 7) -> CVResult:
    T = build_dataset(rec, cfg)
    usable = [t for t in T if t.clean]
    n_win = sum(len(t.wins) for t in T)
    n_art = sum(len(t.wins) - len(t.clean) for t in T)
    n_l = sum(t.label == 0 for t in usable)
    n_r = len(usable) - n_l
    if n_l < 3 or n_r < 3:
        raise ValueError(f"사용 가능한 trial이 부족합니다 (L{n_l} / R{n_r}, 클래스당 3 이상 필요)")
    k = min(k, n_l, n_r)
    rng = np.random.default_rng(seed)
    fold = {}
    for lab in (0, 1):
        idx = [i for i, t in enumerate(usable) if t.label == lab]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            fold[i] = j % k
    ok = 0
    ok_w, n_w = [0, 0], [0, 0]
    cm = np.zeros((2, 2), dtype=int)
    for f in range(k):
        model = fit_model(cfg, [t for i, t in enumerate(usable) if fold[i] != f])
        for i, t in enumerate(usable):
            if fold[i] != f:
                continue
            X = np.array([model.features(w) for w in t.clean])
            d = model.clf.decision_function(X)
            pred = int(d.mean() > 0)
            ok += pred == t.label
            cm[t.label, pred] += 1
            ok_w[t.label] += int(((d > 0).astype(int) == t.label).sum())
            n_w[t.label] += len(d)
    win_acc = float(np.mean([ok_w[c] / n_w[c] for c in (0, 1) if n_w[c]]))   # class-balanced
    return CVResult(ok / len(usable), win_acc, cm, len(usable), len(T),
                    n_art / n_win if n_win else 0.0, n_l, n_r, chance_level(len(usable)), T.art_thr, usable)


def train(rec, cfg: PipelineConfig) -> Model:
    cv = cross_validate(rec, cfg)
    model = fit_model(cfg, cv.trials)
    model.cv = cv
    model.art_thr = cv.art_thr
    return model


_MB = ((8.0, 13.0), (13.0, 30.0))
_FB5 = ((8.0, 12.0), (12.0, 16.0), (16.0, 20.0), (20.0, 24.0), (24.0, 30.0))
_ON = dict(hp=True, notch=True, bandpass=True, bp_lo=8.0, bp_hi=30.0, win=2.0)
_C34 = (1, 3)

# Ready-made configurations for left/right decoding (all: HP 0.5 Hz, notch, BP 8–30, 2 s window;
# artifact handling follows the current setting)
COMPARE_PRESETS = [
    ("기준: 전처리 없음 · C3/C4", dict(chans=_C34, hp=False, notch=False, spatial="none", bandpass=False, art_mode="none",
                                   feature="logvar", win=2.0)),
    ("C3/C4 · 대역파워 · 공간필터 없음", dict(_ON, chans=_C34, spatial="none", feature="bandpower", bands=_MB)),
    ("C3/C4 · 대역파워 · CAR", dict(_ON, chans=_C34, spatial="car", feature="bandpower", bands=_MB)),
    ("C3/C4 · 대역파워 · Laplacian", dict(_ON, chans=_C34, spatial="lap", feature="bandpower", bands=_MB)),
    ("C3/C4 · 기준선 대비 · 없음", dict(_ON, chans=_C34, spatial="none", feature="relpower", bands=_MB)),
    ("C3/C4 · 기준선 대비 · CAR", dict(_ON, chans=_C34, spatial="car", feature="relpower", bands=_MB)),
    ("C3/C4 · 기준선 대비 · Laplacian", dict(_ON, chans=_C34, spatial="lap", feature="relpower", bands=_MB)),
    ("C3/C4 · 세부대역 5개 · Laplacian", dict(_ON, chans=_C34, spatial="lap", feature="bandpower", bands=_FB5)),
    ("C3/C4 · 세부대역 5개 · 기준선 대비 · CAR", dict(_ON, chans=_C34, spatial="car", feature="relpower", bands=_FB5)),
    ("C3/Cz/C4/Pz · CSP", dict(_ON, chans=(1, 2, 3, 4), spatial="none", feature="csp")),
    ("8채널 · CSP", dict(_ON, chans=tuple(range(8)), spatial="none", feature="csp")),
    ("8채널 · CSP · CAR", dict(_ON, chans=tuple(range(8)), spatial="car", feature="csp")),
]


ART_VARIANTS = [
    ("아티팩트 제외 안 함", dict(art_mode="none")),
    ("자동 상위 10% 제외", dict(art_mode="auto", art_pct=10.0)),
    ("고정 150 μV 제외", dict(art_mode="fixed", art_thr=150.0)),
]


def compare_pipelines(rec, base: PipelineConfig) -> list[tuple[str, PipelineConfig, CVResult | str]]:
    rows = []
    art = dict(art_mode=base.art_mode, art_thr=base.art_thr, art_pct=base.art_pct)
    presets = [(n, base.with_(**{**art, **kw, "notch_freq": base.notch_freq})) for n, kw in COMPARE_PRESETS
               if not (base.target == "move" and kw.get("feature") == "relpower")]     # needs a cue -> L/R only
    presets.append(("★ 현재 설정", base))
    for name, kw in ART_VARIANTS:                  # same pipeline, different artifact handling
        cfg = base.with_(**kw)
        if cfg != base:
            presets.append((f"현재 설정 · {name}", cfg))
    for name, cfg in presets:
        try:
            rows.append((name, cfg, cross_validate(rec, cfg)))
        except Exception as e:  # noqa: BLE001 - shown to the user
            rows.append((name, cfg, str(e)))
    return rows
