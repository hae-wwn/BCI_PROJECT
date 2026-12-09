"""Offline analysis of a recording saved by the GUI (.json / .npz).

Uses exactly the same pipeline/feature/model code as the real-time GUI.

Examples
    python scripts/analyze_offline.py sample_data/sample_simulated_32trials.json
    python scripts/analyze_offline.py rec.json --compare
    python scripts/analyze_offline.py rec.json --chans C3 Cz C4 --feature csp
    python scripts/analyze_offline.py rec.json --erd --plot out.png        # needs matplotlib
    python scripts/analyze_offline.py --simulate 20 --out sim.json         # make a synthetic session
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from bci import CH_NAMES, PipelineConfig, Recording  # noqa: E402
from bci.analysis import erd_analysis  # noqa: E402
from bci.config import parse_bands  # noqa: E402
from bci.features import feature_names  # noqa: E402
from bci.model import compare_pipelines, train  # noqa: E402


def build_cfg(a) -> PipelineConfig:
    return PipelineConfig(
        chans=tuple(CH_NAMES.index(c) for c in a.chans),
        hp=not a.no_hp, notch=not a.no_notch, notch_freq=a.notch,
        spatial=a.spatial, bandpass=not a.no_bp, bp_lo=a.bp[0], bp_hi=a.bp[1],
        art_mode="none" if a.no_art else a.art_mode, art_thr=a.art_thr, art_pct=a.art_pct,
        feature=a.feature, bands=parse_bands(a.bands), win=a.win, shrinkage=a.shrinkage)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?", help="recording (.json/.npz)")
    p.add_argument("--chans", nargs="+", default=["C3", "C4"], choices=CH_NAMES)
    p.add_argument("--no-hp", action="store_true")
    p.add_argument("--no-notch", action="store_true")
    p.add_argument("--notch", type=float, default=60.0)
    p.add_argument("--spatial", default="car", choices=["none", "car", "lap", "cz"])
    p.add_argument("--no-bp", action="store_true")
    p.add_argument("--bp", type=float, nargs=2, default=[8.0, 30.0])
    p.add_argument("--no-art", action="store_true")
    p.add_argument("--art-mode", choices=["auto", "fixed", "none"], default="auto")
    p.add_argument("--art-thr", type=float, default=150.0, help="uV (fixed mode)")
    p.add_argument("--art-pct", type=float, default=10.0, help="%% of windows dropped (auto mode)")
    p.add_argument("--feature", default="bandpower", choices=["bandpower", "logvar", "csp"])
    p.add_argument("--bands", default="8-13, 13-30")
    p.add_argument("--win", type=float, default=1.0)
    p.add_argument("--shrinkage", type=float, default=0.1)
    p.add_argument("--compare", action="store_true", help="run the preprocessing comparison table")
    p.add_argument("--erd", action="store_true", help="print ERD summary")
    p.add_argument("--erd-band", type=float, nargs=2, default=[8.0, 13.0])
    p.add_argument("--plot", help="save ERD/PSD figure (png) — needs matplotlib")
    p.add_argument("--simulate", type=int, metavar="N_PER_CLASS", help="generate a synthetic session instead of loading")
    p.add_argument("--out", help="where to save the simulated session")
    a = p.parse_args(argv)

    if a.simulate:
        from bci.acquisition import simulate_session
        rec = simulate_session(a.simulate, seed=0)
        if a.out:
            rec.save_json(a.out)
            print(f"saved {a.out}")
    elif a.file:
        rec = Recording.load(a.file)
    else:
        p.error("file or --simulate is required")

    nl, nr = rec.class_counts()
    print(f"recording: {rec.duration:.0f} s @ {rec.fs:g} Hz, trials L{nl} / R{nr}, baseline {rec.rest_seconds:.0f} s")
    cfg = build_cfg(a)
    print("pipeline :", cfg.describe())

    m = train(rec, cfg)
    cv = m.cv
    print(f"\nCV accuracy (trial)  : {cv.acc * 100:.1f}%   (chance level p<.05: {cv.chance * 100:.1f}%, n={cv.n_used})")
    print(f"CV accuracy (window) : {cv.win_acc * 100:.1f}%")
    print(f"artifact windows     : {cv.art_frac * 100:.0f}% excluded, {cv.clip_frac * 100:.0f}% clipped (threshold {cv.art_thr:.0f} uV)")
    print(f"confusion  true L -> L {cv.cm[0, 0]}  R {cv.cm[0, 1]} | true R -> L {cv.cm[1, 0]}  R {cv.cm[1, 1]}")
    print("LDA weights (z-scored features):")
    for n, w in zip(feature_names(cfg), m.clf[-1].coef_[0]):
        print(f"   {n:16s} {w:+.2f}")

    if a.compare:
        print("\npreprocessing comparison (5-fold CV, fixed folds)")
        for name, c, r in compare_pipelines(rec, cfg):
            if isinstance(r, str):
                print(f"   {name:26s}  {r}")
            else:
                star = "*" if r.significant else " "
                print(f"   {name:26s}  {r.acc * 100:5.1f}%{star}  window {r.win_acc * 100:5.1f}%   {c.describe()}")
        print("   (* = above chance level)")

    if a.erd or a.plot:
        res, excl = erd_analysis(rec, cfg, tuple(a.erd_band))
        print(f"\nERD {a.erd_band[0]:g}–{a.erd_band[1]:g} Hz, mean over 0.5 s – cue end (excluded {excl} trials)")
        for r in res:
            dur = min(t.dur for t in rec.task_trials)
            sel = (r.t >= 0.5) & (r.t <= dur)
            vals = {("L" if k == 0 else "R"): f"{float(np.mean(v[sel])):+.1f}%" for k, v in r.erd.items()}
            print(f"   {CH_NAMES[r.ch]:4s} {vals}")
        if a.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(len(res), 2, figsize=(11, 3.2 * len(res)), squeeze=False)
            for i, r in enumerate(res):
                for lab, col, nm in ((0, "tab:blue", "left"), (1, "tab:orange", "right")):
                    if lab in r.psd:
                        s = (r.freqs >= 2) & (r.freqs <= 40)
                        ax[i, 0].plot(r.freqs[s], 10 * np.log10(r.psd[lab][s]), color=col, label=f"{nm} (n={r.n[lab]})")
                    if lab in r.erd:
                        ax[i, 1].plot(r.t, r.erd[lab], color=col, label=nm)
                ax[i, 0].axvspan(*a.erd_band, alpha=0.1)
                ax[i, 0].set(title=f"{CH_NAMES[r.ch]} PSD during cue", xlabel="Hz", ylabel="dB")
                ax[i, 1].axhline(0, ls="--", c="gray")
                ax[i, 1].axvline(0, ls="--", c="gray")
                ax[i, 1].set(title=f"{CH_NAMES[r.ch]} ERD %", xlabel="time from cue (s)")
                ax[i, 0].legend()
                ax[i, 1].legend()
            fig.tight_layout()
            fig.savefig(a.plot, dpi=120)
            print(f"saved figure {a.plot}")


if __name__ == "__main__":
    main()
