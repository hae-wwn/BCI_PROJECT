"""Data sources: Unicorn over Bluetooth serial, and a realistic simulator.

Each source runs in a background thread and pushes (n, 8) float arrays (uV)
into `source.queue`. The consumer (GUI / script) drains the queue.

Unicorn Hybrid Black Bluetooth protocol (g.tec, UnicornBluetoothProtocol.pdf):
    start acquisition  61 7C 87   -> ack 00 00 00
    stop  acquisition  63 5C C5
    45-byte frame: C0 00 | battery | 8 x EEG int24 big-endian | acc 3 x int16 LE |
                   gyro 3 x int16 LE | counter uint32 LE | 0D 0A
    EEG [uV] = raw * 4500000 / 50331642
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np

from .constants import FS, LEFT, N_EEG, REST, RIGHT

START_CMD = bytes([0x61, 0x7C, 0x87])
STOP_CMD = bytes([0x63, 0x5C, 0xC5])
FRAME_LEN = 45
EEG_SCALE = 4500000 / 50331642


class UnicornParser:
    """Incremental frame parser with resynchronisation and sample-loss counting."""

    def __init__(self):
        self.buf = bytearray()
        self.battery: int | None = None
        self.last_counter: int | None = None
        self.lost = 0
        self.frames = 0

    def feed(self, data: bytes) -> np.ndarray:
        self.buf += data
        b, i, rows = self.buf, 0, []
        while i + FRAME_LEN <= len(b):
            if b[i] == 0xC0 and b[i + 1] == 0x00 and b[i + 43] == 0x0D and b[i + 44] == 0x0A:
                eeg = np.frombuffer(bytes(b[i + 3:i + 27]), dtype=np.uint8).reshape(8, 3).astype(np.int32)
                v = (eeg[:, 0] << 16) | (eeg[:, 1] << 8) | eeg[:, 2]
                v = np.where(v & 0x800000, v - 0x1000000, v)
                rows.append(v * EEG_SCALE)
                self.battery = round(100 * (b[i + 2] & 0x0F) / 15)
                cnt = int.from_bytes(b[i + 39:i + 43], "little")
                if self.last_counter is not None and cnt != self.last_counter + 1:
                    self.lost += max(0, cnt - self.last_counter - 1)
                self.last_counter = cnt
                self.frames += 1
                i += FRAME_LEN
            else:
                i += 1
        del self.buf[:i]
        return np.array(rows).reshape(-1, N_EEG)


class Source(threading.Thread):
    kind = "base"

    def __init__(self):
        super().__init__(daemon=True)
        self.queue: "queue.Queue[np.ndarray]" = queue.Queue()
        self._stop_evt = threading.Event()
        self.error: str | None = None
        self.status: str = ""

    def stop(self) -> None:
        self._stop_evt.set()

    @property
    def stopped(self) -> bool:
        return self._stop_evt.is_set()

    # extra info shown in the UI
    battery: int | None = None
    lost: int = 0
    cue: str = "rest"          # only the simulator uses this


def list_serial_ports() -> list[tuple[str, str]]:
    from serial.tools import list_ports
    return [(p.device, p.description or "") for p in list_ports.comports()]


class UnicornSerial(Source):
    """Unicorn paired over Bluetooth (Windows: outgoing COM port; macOS: /dev/cu.UN-xxxx)."""

    kind = "unicorn"

    def __init__(self, port: str, first_data_timeout: float = 3.0):
        super().__init__()
        self.port = port
        self.timeout = first_data_timeout
        self.parser = UnicornParser()

    @property
    def battery(self):  # type: ignore[override]
        return self.parser.battery

    @property
    def lost(self):  # type: ignore[override]
        return self.parser.lost

    def run(self) -> None:
        import serial
        try:
            ser = serial.Serial(self.port, 115200, timeout=0.1)
        except Exception as e:  # noqa: BLE001
            self.error = f"Cannot open port: {e}"
            return
        try:
            ser.reset_input_buffer()
            ser.write(START_CMD)
            t0 = time.time()
            self.status = "Waiting for data"
            while not self.stopped:
                data = ser.read(4096)
                if data:
                    rows = self.parser.feed(data)
                    if len(rows):
                        self.status = "Receiving"
                        self.queue.put(rows)
                elif self.parser.frames == 0 and time.time() - t0 > self.timeout:
                    self.error = (f"No Unicorn data for {self.timeout:.0f} s. Pick another COM port (on Windows, the 'Outgoing' one), "
                                  "or check that the headset is on and Unicorn Suite is closed.")
                    break
        except Exception as e:  # noqa: BLE001
            self.error = f"Serial error: {e}"
        finally:
            try:
                ser.write(STOP_CMD)
                ser.close()
            except Exception:  # noqa: BLE001
                pass


class SimulatorCore:
    """Sample-by-sample synthetic Unicorn EEG.

    Contains: DC offsets + drift, 1/f-ish background, common-mode noise, 60 Hz mains,
    posterior alpha leaking to all channels, eye blinks (frontal), motion spikes,
    and narrow-band mu (11 Hz) / beta (22 Hz) rhythms over C3/C4 that desynchronise
    contralaterally with trial-to-trial variable depth:
        cue 'L' -> ERD on C4 (ch 3),  cue 'R' -> ERD on C3 (ch 1)
    """

    MU_AMP = np.array([2, 7, 4, 7, 2, 1.5, 1, 1.5])
    ALPHA_W = np.array([0.3, 0.35, 0.35, 0.35, 0.6, 1, 1, 1])
    BLINK_W = np.array([1, 0.3, 0.3, 0.3, 0.08, 0.08, 0.08, 0.08])
    BETA_AMP = np.array([0.8, 2.5, 0.8, 2.5, 0.8, 0.8, 0.8, 0.8])

    def __init__(self, fs: float = FS, seed: int | None = None):
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.dc = (r.random(8) - 0.5) * 4000
        self.drift = np.zeros(8)
        self.ar = np.zeros(8)
        self.env = np.zeros(8)
        self.amp = np.ones(8)
        self.ph_mu = r.random(8) * 2 * np.pi
        self.ph_beta = r.random(8) * 2 * np.pi
        self.ph_alpha = r.random() * 2 * np.pi
        self.a_env = 0.0
        self.common = 0.0
        self.k = 0
        self.last_cue = "rest"
        self.depth = 0.5
        self.blink_t = -9.0
        self.spike_t = -9.0
        self.spike_mask = np.zeros(8, bool)

    def step(self, cue: str) -> np.ndarray:
        r, fs = self.rng, self.fs
        t = self.k / fs
        if cue != self.last_cue:
            self.last_cue = cue
            self.depth = 0.35 + 0.6 * r.random()          # 1 = no ERD
        if r.random() < 0.25 / fs:
            self.blink_t = t
        if r.random() < 0.03 / fs:
            self.spike_t = t
            self.spike_mask = r.random(8) < 0.3
            self.spike_mask[r.integers(8)] = True
        target = np.ones(8)
        if cue == "R":
            target[1], target[3], target[2] = self.depth, 0.92, 0.92
        elif cue == "L":
            target[3], target[1], target[2] = self.depth, 0.92, 0.92
        self.amp += (target - self.amp) * 0.008
        self.common = 0.995 * self.common + r.normal() * 1.5
        self.a_env = 0.998 * self.a_env + r.normal() * 0.02
        self.ph_alpha += 2 * np.pi * 10 / fs + r.normal() * 0.2
        alpha = 14 * max(0.2, 1 + self.a_env) * np.sin(self.ph_alpha)
        self.ar = 0.98 * self.ar + r.normal(size=8) * 1.2
        self.drift += r.normal(size=8) * 0.4
        self.env = 0.997 * self.env + r.normal(size=8) * 0.02
        self.ph_mu += 2 * np.pi * 11 / fs + r.normal(size=8) * 0.22
        self.ph_beta += 2 * np.pi * 22 / fs + r.normal(size=8) * 0.3
        mu = self.MU_AMP * self.amp * np.maximum(0.2, 1 + self.env) * np.sin(self.ph_mu)
        beta = self.BETA_AMP * self.amp * np.sin(self.ph_beta)
        blink = 160 * np.exp(-(((t - self.blink_t) / 0.08) ** 2)) * self.BLINK_W
        spike = np.where(self.spike_mask & (0 <= t - self.spike_t) & (t - self.spike_t < 0.06), 250.0, 0.0)
        line = 12 * np.sin(2 * np.pi * 60 * t)
        self.k += 1
        return (self.dc + self.drift + mu + beta + self.ALPHA_W * alpha + self.common + line
                + self.ar + 2 * r.normal(size=8) + blink + spike)


class Simulator(Source):
    kind = "sim"

    def __init__(self, fs: float = FS, seed: int | None = None):
        super().__init__()
        self.core = SimulatorCore(fs, seed)
        self.fs = fs

    def run(self) -> None:
        t0 = time.perf_counter()
        sent = 0
        self.status = "Simulator running"
        while not self.stopped:
            due = int((time.perf_counter() - t0) * self.fs)
            if due > sent:
                rows = np.array([self.core.step(self.cue) for _ in range(due - sent)])
                sent = due
                self.queue.put(rows)
            time.sleep(0.02)


def simulate_session(n_per_class: int = 20, fix: float = 2.0, cue_dur: float = 4.0, rest=(2.0, 3.0),
                     fs: float = FS, seed: int = 0, baseline: float = 20.0):
    """Generate an offline calibration recording (no real-time wait). Useful for tests/demos."""
    from .recording import Recording
    rng = np.random.default_rng(seed)
    core = SimulatorCore(fs, seed)
    rec = Recording(fs)
    labels = rng.permutation([LEFT] * n_per_class + [RIGHT] * n_per_class)

    def run(cue: str, secs: float):
        rec.append(np.array([core.step(cue) for _ in range(round(secs * fs))]))

    run("rest", 3.0)
    if baseline > 0:
        rec.add_trial(rec.n, REST, baseline)
        run("rest", baseline)
    for lab in labels:
        run("rest", fix)
        rec.add_trial(rec.n, int(lab), cue_dur)
        run("R" if lab == RIGHT else "L", cue_dur)
        run("rest", rng.uniform(*rest))
    rec.meta = {"source": "simulate_session", "seed": seed}
    return rec
