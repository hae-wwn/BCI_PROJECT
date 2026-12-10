import numpy as np

from bci.acquisition import SimulatorCore
from bci.features import is_artifact
from bci.quality import BAD, GOOD, WARN, QualityMonitor


def run(x):
    q = QualityMonitor()
    for i in range(0, len(x), 25):
        q.update(x[i:i + 25])
    return q.metrics()


def eeg_like(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 250
    return 5000 + 10 * np.sin(2 * np.pi * 10 * t)[:, None] + rng.normal(0, 3, (n, 8))


def test_clean_signal_is_good():
    m = run(eeg_like(1500))
    assert len(m) == 8 and all(c.level == GOOD for c in m)


def test_mains_relative_and_pops():
    x = eeg_like(1500)
    t = np.arange(1500) / 250
    x += 150 * np.sin(2 * np.pi * 60 * t)[:, None]      # common mains on all channels: not a problem
    x[:, 0] += 600 * np.sin(2 * np.pi * 60 * t)         # much more mains on Fz -> contact warning
    x[1400:, 1] += 3000                                 # electrode pop on C3
    m = run(x)
    assert m[0].level == WARN and "mains" in m[0].reason()
    assert m[1].level == BAD and m[1].peak > 300
    assert m[3].level == GOOD


def test_not_ready_before_settling():
    q = QualityMonitor()
    q.update(eeg_like(300))
    assert q.metrics() == []


def test_simulator_mostly_ok():
    core = SimulatorCore(seed=1)
    x = np.array([core.step("rest") for _ in range(1500)])
    m = run(x)
    assert sum(c.level != BAD for c in m) >= 6


def test_artifact_ignores_slow_drift_but_catches_blink():
    t = np.arange(250) / 250
    drift = (300 * t)[:, None] * np.ones((1, 2))       # 300 uV ramp, no fast event
    assert not is_artifact(drift, 80)
    blink = drift.copy()
    blink[:, 0] += 150 * np.exp(-((t - 0.5) / 0.05) ** 2)
    assert not is_artifact(blink, 80)                  # one of two channels: clipped, not excluded
    blink[:, 1] += 150 * np.exp(-((t - 0.5) / 0.05) ** 2)
    assert is_artifact(blink, 80)                      # majority of channels
