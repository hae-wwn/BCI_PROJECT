import numpy as np
import pytest

from bci import PipelineConfig, Recording
from bci.acquisition import EEG_SCALE, START_CMD, UnicornParser, simulate_session
from bci.features import CSP
from bci.model import chance_level, cross_validate, train
from bci.pipeline import Pipeline, bandpass_sos

# example frame from g.tec UnicornBluetoothProtocol
FRAME = bytes([0xC0, 0x00, 0x0F, 0x00, 0x9F, 0xAF, 0x00, 0x9F, 0xD4, 0x00, 0xA0, 0x40, 0x00, 0x9F, 0x43, 0x00, 0x9F,
               0x9A, 0x00, 0x9F, 0xE3, 0x00, 0x9F, 0x85, 0x00, 0x9F, 0xBB, 0x2E, 0xF6, 0xE9, 0x02, 0x8D, 0xF2, 0xF3,
               0xFF, 0xEF, 0xFF, 0x23, 0x00, 0xB0, 0x00, 0x00, 0x00, 0x0D, 0x0A])


def frame(counter: int) -> bytes:
    f = bytearray(FRAME)
    f[39:43] = counter.to_bytes(4, "little")
    return bytes(f)


@pytest.fixture(scope="module")
def rec():
    # seeded -> deterministic; 25 trials/class is enough for stable effects
    return simulate_session(25, fix=1.5, cue_dur=4.0, rest=(1.0, 1.5), seed=0, baseline=0)


def test_unicorn_parser_decodes_example_and_resyncs():
    p = UnicornParser()
    data = b"\x00\x00\x00\x12" + frame(0) + frame(1) + frame(5)       # ack + garbage + gap of 3
    rows = np.vstack([p.feed(data[:20]), p.feed(data[20:])])            # split across reads
    assert rows.shape == (3, 8)
    assert rows[0, 0] == pytest.approx(0x009FAF * EEG_SCALE)            # 3654.87 uV
    assert rows[0, 0] == pytest.approx(3654.87, abs=0.01)
    assert p.battery == 100 and p.lost == 3
    assert START_CMD == bytes([0x61, 0x7C, 0x87])


def test_chunked_equals_offline():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 8)) * 10 + 1000
    cfg = PipelineConfig(chans=(1, 2, 3))
    full = Pipeline(cfg).process(x)
    pl = Pipeline(cfg)
    parts = [pl.process(x[i:i + 37]) for i in range(0, len(x), 37)]
    np.testing.assert_allclose(np.vstack([q.proc for q in parts]), full.proc, atol=1e-9)
    np.testing.assert_allclose(np.vstack([q.fb[0] for q in parts]), full.fb[0], atol=1e-9)


def test_filters():
    from scipy.signal import sosfreqz
    w, h = sosfreqz(bandpass_sos(8, 30), worN=[3, 10, 20, 50], fs=250)
    g = np.abs(h)
    assert g[1] > 0.9 and g[2] > 0.9 and g[0] < 0.05 and g[3] < 0.05
    t = np.arange(5000) / 250
    x = np.tile(np.sin(2 * np.pi * 60 * t)[:, None], (1, 8)) * 50
    out = Pipeline(PipelineConfig(spatial="none", bandpass=False)).process(x).clean
    assert np.abs(out[-1000:]).max() < 1.0                              # 60 Hz notch


def test_csp_separates_classes():
    c0, c1 = np.array([[1, 0.2], [0.2, 4]]), np.array([[4, 0.2], [0.2, 1]])
    csp = CSP(1).fit([c0, c0, c1, c1], np.array([0, 0, 1, 1]))
    f0, f1 = csp.transform(c0), csp.transform(c1)
    assert f1[0] > f0[0] and f0[1] > f1[1]


def test_chance_level():
    assert chance_level(20) == pytest.approx(0.75)
    assert chance_level(40) == pytest.approx(0.65)


@pytest.mark.parametrize("feature", ["bandpower", "logvar", "csp"])
def test_cv_above_chance_on_simulated(rec, feature):
    cv = cross_validate(rec, PipelineConfig(feature=feature))
    assert cv.n_used == 50                 # rest (baseline) is not a decoder class
    assert cv.acc >= cv.chance          # significantly above 50 %


@pytest.mark.parametrize("spatial", ["car", "none", "lap", "cz"])
def test_csp_all_eight_channels(rec, spatial):
    # CAR makes the 8-channel covariance rank-deficient; CSP must still work
    cv = cross_validate(rec, PipelineConfig(chans=tuple(range(8)), spatial=spatial, feature="csp", win=2.0))
    assert np.isfinite(cv.acc) and cv.acc >= cv.chance


def test_unpreprocessed_is_worse(rec):
    raw = cross_validate(rec, PipelineConfig(hp=False, notch=False, spatial="none", bandpass=False, art_mode="none", feature="logvar"))
    good = cross_validate(rec, PipelineConfig())
    assert good.acc > raw.acc + 0.1


def test_model_online_decision_matches_sign(rec):
    m = train(rec, PipelineConfig())
    assert m.cv is not None
    from bci.model import build_dataset
    T = build_dataset(rec, m.cfg)
    d_left = np.mean([m.decision(w) for t in T if t.label == 0 for w in t.clean])
    d_right = np.mean([m.decision(w) for t in T if t.label == 1 for w in t.clean])
    assert d_right > 0 > d_left


def test_save_load_roundtrip(tmp_path, rec):
    for ext in ("json", "npz"):
        p = tmp_path / f"r.{ext}"
        (rec.save_json if ext == "json" else rec.save_npz)(p)
        r2 = Recording.load(p)
        assert r2.n == rec.n and len(r2.trials) == len(rec.trials)
        np.testing.assert_allclose(r2.data, rec.data, atol=0.01)
    rec.save_csv(tmp_path / "r.csv")
    assert (tmp_path / "r.csv").read_text().startswith("sample,time_s,Fz")


def test_calibration_export_roundtrip(tmp_path, rec):
    rec = rec.crop(0, rec.n)                                  # copy: don't mutate the shared fixture
    rec.append(np.zeros((250 * 60, 8)))                       # idle minute after calibration
    seg = rec.calibration_segment(pre=5, post=3)
    assert len(seg.trials) == len(rec.trials) and seg.duration < rec.duration - 55
    first = rec.trials[0]
    np.testing.assert_allclose(seg.data[seg.trials[0].onset], rec.data[first.onset])   # cue still aligned
    seg.meta.update({"subject": "S01", "task": "Motor imagery (MI)"})
    seg.save(tmp_path / "share.npz")
    r2 = Recording.load(tmp_path / "share.npz")
    assert r2.meta["subject"] == "S01" and r2.class_counts() == seg.class_counts()
    a = cross_validate(rec, PipelineConfig())
    b = cross_validate(r2, PipelineConfig())
    assert abs(a.acc - b.acc) < 0.15                          # same data -> similar result


def test_loads_html_version_file():
    from pathlib import Path
    r = Recording.load(Path(__file__).parents[1] / "sample_data" / "sample_simulated_32trials.json")
    assert len(r.trials) == 32 and r.data.shape[1] == 8
    assert {t.label for t in r.trials} == {1, 2}           # legacy 0/1 -> 1 (left) / 2 (right)
    assert r.class_counts() == (16, 16)


def test_label_scheme_with_baseline(tmp_path):
    from bci.constants import LEFT, REST, RIGHT
    rec = simulate_session(4, fix=1.0, cue_dur=2.0, rest=(0.5, 0.5), seed=1, baseline=20)
    assert rec.trials[0].label == REST and rec.rest_seconds == 20
    assert {t.label for t in rec.trials[1:]} == {LEFT, RIGHT}
    for ext in ("npz", "json"):
        rec.save(tmp_path / f"r.{ext}")
        r2 = Recording.load(tmp_path / f"r.{ext}")
        assert [t.label for t in r2.trials] == [t.label for t in rec.trials]   # no legacy shift on v3 files
    rec.save_csv(tmp_path / "r.csv")
    m = np.loadtxt(tmp_path / "r.csv", delimiter=",", skiprows=1)[:, -1]
    assert set(np.unique(m)) == {-1, 0, 1, 2}


def test_relpower_and_presets(rec):
    from bci.model import compare_pipelines
    cv = cross_validate(rec, PipelineConfig(feature="relpower", win=2.0))
    assert cv.n_used > 40 and cv.acc >= cv.chance
    rows = compare_pipelines(rec, PipelineConfig())
    assert len(rows) >= 12 and all(not isinstance(r, str) for _, _, r in rows)


def test_movement_vs_rest_target():
    from bci.model import build_dataset
    rec = simulate_session(15, fix=3.0, cue_dur=4.0, rest=(3.0, 4.0), seed=4, baseline=30)
    cfg = PipelineConfig(target="move", win=2.0)
    T = build_dataset(rec, cfg)
    n_rest, n_move = sum(t.label == 0 for t in T), sum(t.label == 1 for t in T)
    assert n_move == 30 and n_rest >= 30                 # pre-cue rest per trial + baseline chunks
    cv = cross_validate(rec, cfg)
    assert cv.acc >= cv.chance
    m = train(rec, cfg.with_(feature="relpower"))
    assert m.cfg.feature == "bandpower" and m.cfg.classes == ("Rest", "Movement")


def test_extend_merges_sessions():
    a = simulate_session(5, fix=1.0, cue_dur=2.0, rest=(0.5, 0.5), seed=1, baseline=5)
    b = simulate_session(5, fix=1.0, cue_dur=2.0, rest=(0.5, 0.5), seed=2, baseline=5)
    n_a, tr_a = a.n, len(a.trials)
    a.extend(b, gap=5.0)
    assert len(a.trials) == tr_a + len(b.trials) and a.n == n_a + 5 * 250 + b.n
    t0 = a.trials[tr_a]                                    # first trial of b, shifted
    assert t0.onset == n_a + 5 * 250 + b.trials[0].onset
    assert abs(a.data[n_a + 5 * 250] - a.data[n_a - 1]).max() < 1e-9   # no DC step at the junction
    assert a.class_counts() == (10, 10)


@pytest.mark.parametrize("mode", ["auto", "none"])
def test_artifact_modes(rec, mode):
    cv = cross_validate(rec, PipelineConfig(win=2.0, art_mode=mode, art_pct=10.0))
    assert np.isfinite(cv.art_thr) == (mode == "auto")
    if mode == "auto":                    # majority rule keeps most windows, the rest are clipped
        assert 0.0 < cv.art_frac < 0.10 and cv.clip_frac > 0.0
    else:
        assert cv.art_frac == 0.0 and cv.clip_frac == 0.0
    m = train(rec, PipelineConfig(win=2.0, art_mode=mode))
    assert m.art_thr == m.cv.art_thr


def test_artifact_settings_backward_compatible():
    assert PipelineConfig.from_dict({"artifact": True, "art_thr": 120}).art_mode == "fixed"
    assert PipelineConfig.from_dict({"artifact": False}).art_mode == "none"
    assert PipelineConfig().art_mode == "auto"
    with pytest.raises(ValueError):
        PipelineConfig(art_mode="bogus").validate()


def test_clip_one_channel_exclude_majority():
    from bci.features import window_features
    from bci.pipeline import Processed
    rng = np.random.default_rng(0)
    x = rng.normal(0, 5, (500, 2))
    cfg = PipelineConfig(chans=(1, 3), feature="logvar")
    P = lambda a: Processed(a, a, [], a)  # noqa: E731
    ref = window_features(cfg, P(x), 0, 500, 50.0)
    spk = x.copy()
    spk[240:260, 0] += 400
    raw = window_features(cfg, P(spk), 0, 500)
    w = window_features(cfg, P(spk), 0, 500, 50.0)
    assert not w.art and w.n_bad == 1
    assert w.v[0] < raw.v[0] - 1.0 and abs(w.v[1] - ref.v[1]) < 1e-9
    spk[240:260, 1] += 400
    assert window_features(cfg, P(spk), 0, 500, 50.0).art
