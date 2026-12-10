"""Real-time GUI: acquisition → preprocessing → features → classifier → decoding."""
from __future__ import annotations

import os
import queue
import random
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QProcess, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget,
                               QStackedWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__, updater
from . import sound
from ..acquisition import Simulator, UnicornSerial, list_serial_ports
from ..analysis import erd_analysis, psd
from ..config import ART_MODES, FEATURES, SPATIAL_FILTERS, TARGETS, PipelineConfig, parse_bands
from ..constants import CH_NAMES, FS, LEFT, REST, RIGHT
from .apps import APPS
from .icon import app_icon
from ..features import feature_names
from ..model import compare_pipelines, train
from ..pipeline import Pipeline, Processed, offline_cache
from ..quality import BAD, LEVEL_NAME, WARN, QualityMonitor
from ..recording import Recording, _uid as _rec_uid

C_LEFT, C_RIGHT = "#4f8cff", "#ff7a59"
TRACE_COLORS = ["#9fb4ff", "#ffb59f", "#9fe3c4", "#e6c27a", "#c9a0ff", "#7fd6e6", "#ff9fd0", "#cfcfcf"]

STYLE = """
QWidget { background:#0e1014; color:#e7e9ef; font-size:12.5px;
          font-family:"Segoe UI","Malgun Gothic","맑은 고딕","Dotum","돋움","Apple SD Gothic Neo","Noto Sans CJK KR",sans-serif; }
QGroupBox { border:1px solid #262b36; border-radius:8px; margin-top:14px; padding:8px 8px 6px 8px; font-weight:600; }
QGroupBox::title { subcontrol-origin: margin; left:10px; padding:0 4px; color:#c9cdd8; }
QPushButton { background:#222736; border:1px solid #2f3546; border-radius:6px; padding:6px 10px; }
QPushButton:hover { background:#2a3043; } QPushButton:disabled { color:#5a6070; background:#181b23; }
QPushButton#primary { background:#284a91; border-color:#3a5fb3; }
QPushButton#stop { background:#4a2323; border-color:#6a3030; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background:#161920; border:1px solid #2a2f3a; border-radius:5px; padding:2px 5px; }
QTabWidget::pane { border:1px solid #262b36; border-radius:6px; }
QTabBar::tab { background:#161920; padding:6px 12px; border:1px solid #262b36; border-bottom:none; margin-right:2px; }
QTabBar::tab:selected { background:#232a3c; }
QLabel#help { color:#8b93a7; font-size:11.5px; }
QTableWidget { gridline-color:#262b36; }
QHeaderView::section { background:#161920; color:#8b93a7; border:none; padding:4px; }
"""


class Ring:
    def __init__(self, n: int, nc: int):
        self.a = np.zeros((n, nc))
        self.i = 0
        self.len = 0

    def push(self, x: np.ndarray) -> None:
        n = len(self.a)
        for row in (x if len(x) <= n else x[-n:]):
            self.a[self.i] = row
            self.i = (self.i + 1) % n
        self.len = min(n, self.len + len(x))

    def last(self, k: int) -> np.ndarray:
        k = min(k, self.len)
        idx = (self.i - k + np.arange(k)) % len(self.a)
        return self.a[idx]


class ProbBar(QWidget):
    def __init__(self):
        super().__init__()
        self.p = 0.5
        self.active = False
        self.dim = False
        self.labels = ("← Left", "Right →")
        self.setMinimumHeight(38)

    def set_labels(self, left: str, right: str):
        self.labels = (left, right)
        self.update()

    def set(self, p: float, dim: bool = False):
        self.p, self.dim = p, dim
        self.update()

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        g.fillRect(0, 0, w, h, QColor("#0a0c10"))
        if self.active:
            x = (self.p - 0.5) * w
            col = QColor(C_LEFT if self.p < 0.5 else C_RIGHT)
            if self.dim:
                col.setAlpha(80)
            g.setBrush(col)
            g.setPen(Qt.NoPen)
            g.drawRoundedRect(QRectF(w / 2 + min(0, x), 6, abs(x), h - 12), 4, 4)
        g.setPen(QColor("#3a4050"))
        g.drawLine(w // 2, 0, w // 2, h)
        g.setPen(QColor("#8b93a7"))
        g.drawText(10, h // 2 + 5, self.labels[0])
        g.drawText(w - 80, h // 2 + 5, self.labels[1])


def _help(text: str) -> QLabel:
    lb = QLabel(text)
    lb.setObjectName("help")
    lb.setWordWrap(True)
    return lb


def _dspin(v, lo, hi, step=0.5, dec=1):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(v)
    return s


def _ispin(v, lo, hi):
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(v)
    return s


class _UpdateBridge(QObject):
    """Delivers results of the background update check to the GUI thread."""
    done = Signal(object, bool)          # (UpdateInfo | Exception, manual)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.active_code = os.environ.get("BCI_ACTIVE_CODE", "source")
        self.setWindowTitle("MI_DECODER")
        scr = QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else None
        w, h = (scr.width(), scr.height()) if scr else (1500, 950)
        self.resize(min(1500, int(w * 0.95)), min(950, int(h * 0.92)))
        self.setMinimumSize(980, 620)
        self._upd = _UpdateBridge()
        self._upd.done.connect(self._on_update_result)
        self.rec = Recording()
        self.source = None
        self.model = None
        self.mode = "idle"            # idle | calib | online | test
        self.disp = None
        self.online = None
        self.rate_count = 0
        self.quality = None
        self.prob_ema = 0.5
        self.test_trial = None
        self.test_res: list[bool] = []
        self._para = None
        self._build_ui()
        self._rebuild_disp()

        self.t_data = QTimer(self, interval=30, timeout=self._drain)
        self.t_data.start()
        self.t_plot = QTimer(self, interval=60, timeout=self._draw_signal)
        self.t_plot.start()
        self.t_psd = QTimer(self, interval=500, timeout=self._draw_psd)
        self.t_psd.start()
        self.t_stat = QTimer(self, interval=1000, timeout=self._status_tick)
        self.t_stat.start()
        self.t_dec = QTimer(self, interval=100, timeout=self._decode_tick)
        self.t_dec.start()
        self._update_ui()
        self.log(f"Started (v{__version__}, code: {self.active_code}). Choose an input in ① and connect.")
        if updater.is_frozen():
            QTimer.singleShot(1500, lambda: self._check_update(manual=False))

    # ================================================================= updates
    def _build_menu(self):
        m = self.menuBar().addMenu("Help")
        m.addAction("Check for updates", lambda: self._check_update(manual=True))
        m.addAction("Revert to base version", self._reset_updates)
        m.addAction("Open releases page", lambda: webbrowser.open(f"https://github.com/{updater.REPO}/releases"))
        m.addAction("Open recordings folder", lambda: webbrowser.open(self.data_dir().as_uri()))
        m.addSeparator()
        m.addAction("About", lambda: QMessageBox.information(
            self, "About", f"MI_DECODER v{__version__}\nCode: {self.active_code}\nRuntime: r{updater.runtime_id()}\n"
                        f"Repository: github.com/{updater.REPO}"))

    def _check_update(self, manual: bool):
        if not updater.is_frozen():
            if manual:
                QMessageBox.information(self, "Update", "Running from source. Use 'git pull' to get the latest code.")
            return

        def work():
            try:
                res = updater.check(__version__)
            except Exception as e:  # noqa: BLE001 - offline, private repo, rate limit ...
                res = e
            self._upd.done.emit(res, manual)

        threading.Thread(target=work, daemon=True).start()
        if manual:
            self.log("Checking for updates…")

    def _on_update_result(self, res, manual: bool):
        if isinstance(res, Exception):
            self.log(f"Update check failed: {res}")
            if manual:
                QMessageBox.warning(self, "Update", f"Could not check for updates.\n(Check the internet connection.)\n\n{res}")
            return
        if res.kind == "none":
            self.log(f"Up to date (v{__version__})")
            if manual:
                QMessageBox.information(self, "Update", f"You have the latest version (v{__version__}).")
            return
        notes = (res.notes or "").strip()[:800]
        if res.kind == "full":
            if QMessageBox.question(self, "New version", f"Version v{res.version} is available.\nIt needs a full download of the program "
                                    f"(libraries changed).\n\n{notes}\n\nOpen the releases page?") == QMessageBox.Yes:
                webbrowser.open(res.page_url)
            return
        if self.mode != "idle":
            self.log(f"Version v{res.version} is available — install it via 'Help → Check for updates' when you are done.")
            return
        if QMessageBox.question(self, "Update", f"Version v{res.version} is available (current v{__version__}).\n\n{notes}\n\n"
                                "Download now? (a few hundred KB, applied on restart)") != QMessageBox.Yes:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            updater.install_code_update(res)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            self._err(f"Update failed: {e}")
            return
        QApplication.restoreOverrideCursor()
        self.log(f"v{res.version} installed — restart to apply.")
        if QMessageBox.question(self, "Update", f"v{res.version} downloaded. Restart now?\n"
                                "(Save any recorded data first.)") == QMessageBox.Yes:
            self._restart()

    def _reset_updates(self):
        if not updater.is_frozen():
            QMessageBox.information(self, "Update", "Not applicable when running from source.")
            return
        updater.reset_updates()
        if QMessageBox.question(self, "Revert", "Disable downloaded updates and go back to the code bundled with the exe.\n"
                                "Restart now?") == QMessageBox.Yes:
            self._restart()

    def _restart(self):
        if self.source is not None:
            self.source.stop()
        QProcess.startDetached(sys.executable, [a for a in sys.argv[1:] if a != "--reset-updates"])
        QApplication.quit()

    # ================================================================= applications
    def _build_apps_tab(self):
        w = QWidget()
        al = QVBoxLayout(w)
        r1 = QHBoxLayout()
        self.cb_app = QComboBox()
        for A in APPS:
            self.cb_app.addItem(f"{A.name}  ({'left/right' if A.target == 'lr' else 'movement/rest'} model)")
        self.btn_app = QPushButton("▶ Start")
        self.btn_app.setObjectName("primary")
        self.btn_app.setFixedWidth(100)
        self.ck_kb = QCheckBox("Keyboard test (← → / Space)")
        self.ck_kb.setToolTip("Try the app without a headset or model. ←/→ = left/right, Space = movement")
        self.ck_udp = QCheckBox("UDP output :5005")
        self.ck_udp.setToolTip("Sends each decision as JSON {t, target, classes, p, valid} to 127.0.0.1:5005 — for other programs (e.g. Unity)")
        for x in (QLabel("App"), self.cb_app, self.btn_app, self.ck_kb, self.ck_udp):
            r1.addWidget(x)
        r1.addStretch(1)
        r2 = QHBoxLayout()
        self.sp_gain, self.sp_dead = _dspin(0.6, 0.1, 3.0, 0.1, 1), _dspin(0.10, 0.0, 0.6, 0.05, 2)
        self.sp_th, self.sp_dwell = _dspin(0.65, 0.5, 0.95, 0.05, 2), _dspin(1.5, 0.3, 5.0, 0.1, 1)
        self.cb_lamp = QComboBox()
        self.cb_lamp.addItems(["Toggle on movement", "On while moving"])
        self.sp_gain.setToolTip("Speed at 100% confidence")
        self.sp_dead.setToolTip("No motion while |2p−1| is below this (ignores uncertain decisions)")
        self.sp_th.setToolTip("P(movement) at or above this counts as movement")
        self.sp_dwell.setToolTip("Toggle once above threshold for this long")
        self.app_params = {}
        for lab, wdg, key in (("Speed", self.sp_gain, "lr"), ("Dead zone", self.sp_dead, "lr"),
                              ("Threshold P", self.sp_th, "move"), ("Hold (s)", self.sp_dwell, "move"), ("Mode", self.cb_lamp, "move")):
            lb = QLabel(lab)
            r2.addWidget(lb)
            r2.addWidget(wdg)
            self.app_params.setdefault(key, []).extend([lb, wdg])
        r2.addStretch(1)
        al.addLayout(r1)
        al.addLayout(r2)
        self.app_stack = QStackedWidget()
        self.app_stack.setFocusPolicy(Qt.StrongFocus)
        self.apps = [A() for A in APPS]
        for a in self.apps:
            self.app_stack.addWidget(a)
        al.addWidget(self.app_stack, 1)
        self.lb_app = _help("")
        al.addWidget(self.lb_app)
        self.tabs.addTab(w, "Apps")
        self._keys = set()
        self._udp = None
        self.t_kb = QTimer(self, interval=100, timeout=self._kb_tick)
        self.cb_app.currentIndexChanged.connect(self._app_changed)
        self.btn_app.clicked.connect(self._toggle_app)
        for wdg in (self.sp_gain, self.sp_dead, self.sp_th, self.sp_dwell):
            wdg.valueChanged.connect(self._app_params)
        self.cb_lamp.currentIndexChanged.connect(self._app_params)
        self._app_changed()

    @property
    def app(self):
        return self.apps[self.cb_app.currentIndex()]

    def _app_changed(self, *_):
        for a in self.apps:
            if a.running:
                self._stop_app(a)
        self.app_stack.setCurrentIndex(self.cb_app.currentIndex())
        for key, ws in self.app_params.items():
            for x in ws:
                x.setVisible(key == self.app.target)
        self.lb_app.setText({
            "lr": "Needs a left/right model · moves by the decision probability (errors are fine as long as it adds up). With cue tones on, the target side is announced by its tone.",
            "move": "Needs a movement/rest model · the lamp toggles when P(movement) stays above the threshold for the hold time, then waits 3 s."}[self.app.target])

    def _app_params(self, *_):
        for a in self.apps:
            a.gain, a.dead = self.sp_gain.value(), self.sp_dead.value()
            a.sounds = self.ck_beep.isChecked()
            if hasattr(a, "threshold"):
                a.threshold, a.dwell = self.sp_th.value(), self.sp_dwell.value()
                a.mode = "toggle" if self.cb_lamp.currentIndex() == 0 else "hold"

    def _toggle_app(self):
        app = self.app
        if app.running:
            self._stop_app(app)
            return
        kb = self.ck_kb.isChecked()
        if not kb:
            if not (self.connected() and self.model is not None):
                self._err("Connect the headset and train a model first. (To try without a headset, tick 'Keyboard test'.)")
                return
            if self.mode != "idle":
                self._err("Finish the running task first.")
                return
            if self.model.cfg.target != app.target:
                want = "left/right" if app.target == "lr" else "movement/rest"
                self.log(f"Note: this app expects a '{want}' model; the current model is '{TARGETS[self.model.cfg.target]}'.")
            self.mode = "app"
            self.prob_ema = 0.5
        self._app_params()
        app.start()
        if kb:
            self.prob.set_labels(*(("← Rest", "Movement →") if app.target == "move" else ("← Left", "Right →")))
            self.t_kb.start()
        self.app_stack.setFocus()
        self.btn_app.setText("■ Stop")
        self.btn_app.setObjectName("stop")
        self.btn_app.setStyle(self.btn_app.style())
        self.log(f"{app.name} started ({'keyboard' if kb else 'EEG decoder'})")
        self._update_ui()

    def _stop_app(self, app=None):
        app = app or self.app
        app.stop()
        self.t_kb.stop()
        if self.mode == "app":
            self.mode = "idle"
        self.btn_app.setText("▶ Start")
        self.btn_app.setObjectName("primary")
        self.btn_app.setStyle(self.btn_app.style())
        if app.stats():
            self.log(f"{app.name} stopped — {app.stats()}")
        self._update_ui()

    def _kb_tick(self):
        a = self.app
        if a.target == "move":
            p = 0.9 if Qt.Key_Space in self._keys else 0.2
        else:
            p = 0.1 if Qt.Key_Left in self._keys else 0.9 if Qt.Key_Right in self._keys else 0.5
        a.feed(p)
        self.prob.set(p)

    def keyPressEvent(self, ev):
        if self.ck_kb.isChecked() and self.app.running and ev.key() in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Space):
            self._keys.add(ev.key())
            return
        super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev):
        if ev.key() in self._keys:
            self._keys.discard(ev.key())
            return
        super().keyReleaseEvent(ev)

    def _emit_decision(self, p):
        # decoder output (P(class 1) or None) -> running app and optional UDP
        if self.mode == "app" and self.app.running and not self.ck_kb.isChecked():
            self.app.feed(p)
        if self.ck_udp.isChecked() and self.model is not None:
            import json
            import socket
            if self._udp is None:
                self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            msg = {"t": time.time(), "target": self.model.cfg.target, "classes": list(self.model.cfg.classes),
                   "p": None if p is None else round(float(p), 4), "valid": p is not None}
            try:
                self._udp.sendto(json.dumps(msg, ensure_ascii=False).encode(), ("127.0.0.1", 5005))
            except OSError:
                pass

    # ================================================================= UI building
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background="#0a0c10", foreground="#8b93a7")
        self._build_menu()
        root = QSplitter()
        self.setCentralWidget(root)

        side = QWidget()
        sv = QVBoxLayout(side)
        sv.setSpacing(4)

        # 1. input
        g = QGroupBox("① Input · recording")
        f = QFormLayout(g)
        self.cb_src = QComboBox()
        self.cb_src.addItems(["Unicorn (Bluetooth serial)", "Simulator"])
        f.addRow("Input", self.cb_src)
        h = QHBoxLayout()
        self.cb_port = QComboBox()
        self.btn_refresh = QPushButton("↻")
        self.btn_refresh.setFixedWidth(32)
        h.addWidget(self.cb_port, 1)
        h.addWidget(self.btn_refresh)
        self.row_port = QWidget()
        self.row_port.setLayout(h)
        h.setContentsMargins(0, 0, 0, 0)
        f.addRow("Port", self.row_port)
        self.form_input = f
        self.btn_conn = QPushButton("Connect · start recording")
        self.btn_conn.setObjectName("primary")
        f.addRow(self.btn_conn)
        self.lb_conn_help = _help("")
        f.addRow(self.lb_conn_help)
        h2 = QHBoxLayout()
        self.btn_save, self.btn_load, self.btn_clear = QPushButton("Save all"), QPushButton("Load"), QPushButton("Reset")
        self.btn_load.setToolTip("Open recording file(s) and start over (several files are merged)")
        self.btn_add = QPushButton("Load more (append)")
        self.btn_add.setToolTip("Append other recording(s) to the current data and train on all of it")
        for b in (self.btn_save, self.btn_load, self.btn_clear):
            h2.addWidget(b)
        f.addRow(h2)
        f.addRow(self.btn_add)
        self.btn_export = QPushButton("Export training data (for sharing)")
        self.btn_export.setToolTip("Saves only the calibration part (raw 8 channels + cue labels) as .npz.\n"
                                   "Teammates can open it with 'Load' and run ERD analysis, training and comparison without a headset.\n"
                                   "Each calibration is also auto-saved to Documents\\BCI_MI\\recordings.")
        self.btn_save.setToolTip("Save the whole signal recorded since connecting (npz/json/csv)")
        f.addRow(self.btn_export)
        sv.addWidget(g)

        # 2. channels
        g = QGroupBox("② Channels")
        gl = QGridLayout(g)
        self.ch_boxes = []
        for i, n in enumerate(CH_NAMES):
            cb = QCheckBox(n)
            cb.setChecked(i in (1, 3))
            self.ch_boxes.append(cb)
            gl.addWidget(cb, i // 4, i % 4)
        g.setToolTip("C3 (right hand) and C4 (left hand) matter most. 8 channels + CSP also works (Fz picks up blinks)")
        sv.addWidget(g)

        # 3. preprocessing
        g = QGroupBox("③ Preprocessing (applied in order)")
        f = QFormLayout(g)
        self.ck_hp = QCheckBox("High-pass")
        self.ck_hp.setToolTip("Unicorn is DC-coupled: removes the large offset and slow drift")
        self.ck_hp.setChecked(True)
        self.sp_hp = _dspin(0.5, 0.1, 5, 0.1)
        self.sp_hp.setSuffix(" Hz")
        f.addRow(self.ck_hp, self.sp_hp)
        self.ck_notch = QCheckBox("Mains notch")
        self.ck_notch.setToolTip("Removes power-line noise (60 Hz in Korea)")
        self.ck_notch.setChecked(True)
        self.cb_notch = QComboBox()
        self.cb_notch.addItems(["60 Hz", "50 Hz"])
        f.addRow(self.ck_notch, self.cb_notch)
        self.cb_spatial = QComboBox()
        for k, v in SPATIAL_FILTERS.items():
            self.cb_spatial.addItem(v, k)
        self.cb_spatial.setCurrentIndex(1)
        self.cb_spatial.setToolTip("CAR removes what all channels share (occipital α, common noise).\nWith CSP, 'None' is usually enough.")
        f.addRow("Spatial filter", self.cb_spatial)
        self.ck_bp = QCheckBox("Band-pass")
        self.ck_bp.setToolTip("Keeps the μ (8–13) and β (13–30) bands that drop during movement preparation, execution and imagery")
        self.ck_bp.setChecked(True)
        hb = QHBoxLayout()
        self.sp_lo, self.sp_hi = _dspin(8, 0.5, 100, 1), _dspin(30, 1, 120, 1)
        hb.addWidget(self.sp_lo)
        hb.addWidget(QLabel("–"))
        hb.addWidget(self.sp_hi)
        hb.addWidget(QLabel("Hz"))
        f.addRow(self.ck_bp, hb)
        self.cb_art = QComboBox()
        for k, v in ART_MODES.items():
            self.cb_art.addItem(v, k)
        self.cb_art.setToolTip("Noise (blinks, movement, electrode pops) threshold. Channels above it are clipped there and still used;\n"
                               "a window is left out of training only if most selected channels exceed it.\n"
                               "Auto: threshold at the top N% of this recording's channel amplitudes\n"
                               "Fixed: a detrended amplitude in μV\n"
                               "Off: no clipping, no exclusion")
        self.sp_pct = _dspin(10, 1, 50, 1, 0)
        self.sp_pct.setSuffix(" %")
        self.sp_pct.setToolTip("Top % of channel amplitudes treated as noise")
        self.sp_art = _dspin(150, 10, 1000, 10, 0)
        self.sp_art.setSuffix(" μV")
        hb = QHBoxLayout()
        hb.addWidget(self.cb_art, 1)
        hb.addWidget(self.sp_pct)
        hb.addWidget(self.sp_art)
        f.addRow("Artifacts", hb)
        self.cb_art.currentIndexChanged.connect(self._art_mode_changed)
        self._art_mode_changed()
        self.ck_hold = QCheckBox("Live: withhold decisions in noisy windows")
        self.ck_hold.setChecked(False)
        self.ck_hold.setToolTip("When on, windows with artifacts get no live decision (apps pause, 'no decision').\n"
                                "When off, every window is decided and noisy ones are just dimmed. Independent of artifact handling in training.")
        f.addRow(self.ck_hold)
        sv.addWidget(g)

        # 4-5. features / classifier
        g = QGroupBox("④ Features · ⑤ Classifier")
        f = QFormLayout(g)
        self.cb_feat = QComboBox()
        for k, v in FEATURES.items():
            self.cb_feat.addItem(v, k)
        f.addRow("Feature", self.cb_feat)
        self.le_bands = QLineEdit("8-13, 13-30")
        f.addRow("Sub-bands", self.le_bands)
        self.sp_win = _dspin(2.0, 0.5, 3.0, 0.25, 2)
        f.addRow("Window (s)", self.sp_win)
        self.sp_lam = _dspin(0.1, 0.0, 1.0, 0.05, 2)
        f.addRow("LDA shrinkage λ", self.sp_lam)
        self.cb_target = QComboBox()
        for k, v in TARGETS.items():
            self.cb_target.addItem(v, k)
        self.cb_target.setToolTip("Left/right: which hand · Movement/rest: whether you moved (baseline and pre-cue periods count as rest)")
        f.addRow("Target", self.cb_target)
        sv.addWidget(g)

        # paradigm
        g = QGroupBox("Paradigm")
        f = QFormLayout(g)
        self.le_subject = QLineEdit("S01")
        self.le_subject.setToolTip("Goes into file names and metadata (e.g. initials, S01)")
        f.addRow("Subject ID", self.le_subject)
        self.cb_task = QComboBox()
        self.cb_task.addItems(["Real movement", "Motor imagery (MI)"])
        f.addRow("Task", self.cb_task)
        self.sp_base = _ispin(30, 0, 300)
        self.sp_base.setSuffix(" s")
        self.sp_base.setToolTip("Resting baseline recorded before the trials (label 0). 0 = skip")
        f.addRow("Baseline", self.sp_base)
        self.sp_ntrial = _ispin(10, 4, 100)
        f.addRow("Trials per class", self.sp_ntrial)
        self.sp_fix = _dspin(3.0, 1.0, 10, 0.5)
        f.addRow("Fixation + (s)", self.sp_fix)
        self.sp_cue = _dspin(6.0, 2.0, 10, 0.5)
        f.addRow("Cue (s)", self.sp_cue)
        hr = QHBoxLayout()
        self.sp_r0, self.sp_r1 = _dspin(3.0, 0.0, 10, 0.5), _dspin(4.0, 0.0, 10, 0.5)
        hr.addWidget(self.sp_r0)
        hr.addWidget(QLabel("–"))
        hr.addWidget(self.sp_r1)
        f.addRow("Rest (s)", hr)
        self.ck_beep = QCheckBox("Cue tones (left: low · right: 2× high)")
        self.ck_beep.setChecked(True)
        self.ck_beep.setToolTip("Distinct left/right tones so the task works without watching the screen")
        f.addRow(self.ck_beep)
        hs = QHBoxLayout()
        for txt, kind in (("◀ Left", "left"), ("Right ▶", "right"), ("End", "stop")):
            b = QPushButton(txt)
            b.setToolTip("Preview the tone")
            b.clicked.connect(lambda _=False, k=kind: sound.play(k))
            hs.addWidget(b)
        f.addRow("Preview", hs)
        sv.addWidget(g)

        # 6. run
        g = QGroupBox("⑥ Run")
        v = QVBoxLayout(g)
        self.btn_calib = QPushButton("Record training data (calibration)")
        self.btn_calib.setObjectName("primary")
        self.btn_train = QPushButton("Train + cross-validate")
        self.btn_cmp = QPushButton("Compare preprocessing")
        self.btn_online = QPushButton("Live decoding (free)")
        self.btn_test = QPushButton("Online test (cued + scored)")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("stop")
        for b in (self.btn_calib, self.btn_train, self.btn_cmp, self.btn_online, self.btn_test, self.btn_stop):
            v.addWidget(b)
        sv.addWidget(g)
        sv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side.setMinimumWidth(330)
        scroll.setMinimumWidth(350)
        root.addWidget(scroll)

        # ---------------- right side
        right = QWidget()
        rv = QVBoxLayout(right)
        top = QHBoxLayout()
        self.lb_status = {k: QLabel() for k in ("conn", "rate", "dur", "trials", "model")}
        for lb in self.lb_status.values():
            lb.setStyleSheet("background:#262b36;border-radius:9px;padding:3px 10px;color:#8b93a7;")
            top.addWidget(lb)
        top.addStretch(1)
        rv.addLayout(top)
        self.lb_status["rate"].setText("0 Hz")

        qrow = QHBoxLayout()
        qtitle = QLabel("Signal quality")
        qtitle.setStyleSheet("color:#8b93a7;")
        qrow.addWidget(qtitle)
        self.q_labels = []
        for n in CH_NAMES:
            lb = QLabel(f"{n} –")
            lb.setStyleSheet(self._qstyle(None))
            lb.setToolTip("After connecting: updated every second from the last 2 s")
            self.q_labels.append(lb)
            qrow.addWidget(lb)
        qrow.addStretch(1)
        self.lb_q_hint = QLabel("")
        self.lb_q_hint.setStyleSheet("color:#8b93a7;font-size:11.5px;")
        qrow.addWidget(self.lb_q_hint)
        rv.addLayout(qrow)

        stim_box = QWidget()
        stim_box.setStyleSheet("background:#0a0c10;border-radius:10px;")
        sb = QVBoxLayout(stim_box)
        self.lb_prog = QLabel("")
        self.lb_prog.setAlignment(Qt.AlignRight)
        self.lb_prog.setStyleSheet("color:#8b93a7;background:transparent;")
        self.lb_stim = QLabel("·")
        self.lb_stim.setAlignment(Qt.AlignCenter)
        self.lb_stim.setFont(QFont("Arial", 60, QFont.Bold))
        self.lb_stim.setStyleSheet("background:transparent;")
        self.lb_stim_sub = QLabel("① Connect, then record training data")
        self.lb_stim_sub.setAlignment(Qt.AlignCenter)
        self.lb_stim_sub.setStyleSheet("color:#8b93a7;font-size:14px;background:transparent;")
        sb.addWidget(self.lb_prog)
        sb.addWidget(self.lb_stim, 1)
        sb.addWidget(self.lb_stim_sub)
        stim_box.setMinimumHeight(130)
        stim_box.setMaximumHeight(200)
        rv.addWidget(stim_box)
        self.prob = ProbBar()
        rv.addWidget(self.prob)
        self.lb_prob = QLabel(" ")
        self.lb_prob.setStyleSheet("color:#8b93a7;")
        rv.addWidget(self.lb_prob)

        self.tabs = QTabWidget()
        rv.addWidget(self.tabs, 1)

        # signal tab
        w = QWidget()
        wl = QVBoxLayout(w)
        hh = QHBoxLayout()
        self.cb_stage = QComboBox()
        self.cb_stage.addItem("Raw (window mean removed)", "raw")
        self.cb_stage.addItem("After high-pass · notch · spatial filter", "clean")
        self.cb_stage.addItem("Final (after band-pass)", "proc")
        self.cb_stage.setCurrentIndex(2)
        self.cb_scale = QComboBox()
        for t, d in (("Auto", 0), ("±25 μV", 25), ("±50 μV", 50), ("±100 μV", 100), ("±500 μV", 500)):
            self.cb_scale.addItem(t, d)
        hh.addWidget(QLabel("Stage"))
        hh.addWidget(self.cb_stage)
        hh.addWidget(QLabel("Range"))
        hh.addWidget(self.cb_scale)
        hh.addStretch(1)
        wl.addLayout(hh)
        self.sig_view = pg.GraphicsLayoutWidget()
        wl.addWidget(self.sig_view)
        self.tabs.addTab(w, "Live signal")

        self.psd_plot = pg.PlotWidget(title="PSD (last 2 s, selected stage)")
        self.psd_plot.setLabel("bottom", "Hz")
        self.psd_plot.setLabel("left", "dB (μV²/Hz)")
        self.psd_plot.addLegend()
        self.psd_plot.addItem(pg.LinearRegionItem((8, 13), movable=False, brush=(79, 140, 255, 25)))
        self.tabs.addTab(self.psd_plot, "Spectrum")

        w = QWidget()
        wl = QVBoxLayout(w)
        hh = QHBoxLayout()
        self.sp_erd_lo, self.sp_erd_hi = _dspin(8, 1, 100, 1), _dspin(13, 2, 120, 1)
        self.btn_erd = QPushButton("Analyze")
        hh.addWidget(QLabel("ERD band"))
        hh.addWidget(self.sp_erd_lo)
        hh.addWidget(QLabel("–"))
        hh.addWidget(self.sp_erd_hi)
        hh.addWidget(QLabel("Hz"))
        hh.addWidget(self.btn_erd)
        hh.addStretch(1)
        wl.addLayout(hh)
        self.erd_view = pg.GraphicsLayoutWidget()
        wl.addWidget(self.erd_view, 1)
        self.lb_erd = _help("Left: PSD during the cue · right: power change vs. the 1 s before the cue (ERD%). Expected: left hand → C4↓, right hand → C3↓")
        wl.addWidget(self.lb_erd)
        self.tabs.addTab(w, "ERD · PSD")

        w = QWidget()
        wl = QHBoxLayout(w)
        self.res_text = QTextBrowser()
        self.res_text.setHtml("<span style='color:#8b93a7'>Not trained yet</span>")
        self.sc_plot = pg.PlotWidget(title="Mean features per trial")
        self.sc_plot.addLegend()
        wl.addWidget(self.res_text, 1)
        wl.addWidget(self.sc_plot, 1)
        self.tabs.addTab(w, "Training results")

        w = QWidget()
        wl = QVBoxLayout(w)
        hh = QHBoxLayout()
        hh.addWidget(_help("5-fold cross-validation of preset pipelines. Runs automatically after recording or loading. "
                           "Double-click a row to load its settings into the left panel."))
        self.btn_cmp2 = QPushButton("Recompute")
        self.btn_cmp2.setFixedWidth(90)
        hh.addWidget(self.btn_cmp2)
        wl.addLayout(hh)
        self.cmp_table = QTableWidget(0, 5)
        self.cmp_rows = []
        self.cmp_table.setHorizontalHeaderLabels(["Pipeline", "Accuracy", "Window acc.", "Trials · windows used", "Settings"])
        self.cmp_table.horizontalHeader().setStretchLastSection(True)
        self.cmp_table.verticalHeader().setVisible(False)
        self.cmp_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.cmp_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.cmp_table.cellDoubleClicked.connect(self._apply_cmp_row)
        wl.addWidget(self.cmp_table)
        self.tabs.addTab(w, "Preprocessing comparison")

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet("font-family:Consolas,Menlo,monospace;font-size:11px;color:#8b93a7;")
        self._build_apps_tab()
        self.tabs.addTab(self.log_box, "Log")

        root.addWidget(right)
        root.setSizes([370, 1130])

        # signals
        self.cb_src.currentIndexChanged.connect(self._update_ui)
        self.btn_refresh.clicked.connect(self._refresh_ports)
        self.btn_conn.clicked.connect(self._toggle_connect)
        self.btn_save.clicked.connect(self._save)
        self.btn_export.clicked.connect(lambda: self._export(auto=False))
        self.btn_load.clicked.connect(lambda: self._load(add=False))
        self.btn_add.clicked.connect(lambda: self._load(add=True))
        self.btn_clear.clicked.connect(self._clear)
        self.btn_calib.clicked.connect(lambda: self._start_paradigm("calib"))
        self.btn_test.clicked.connect(lambda: self._start_paradigm("test"))
        self.btn_stop.clicked.connect(self._abort)
        self.btn_train.clicked.connect(self._train)
        self.btn_cmp.clicked.connect(self._compare)
        self.btn_cmp2.clicked.connect(self._compare)
        self.btn_online.clicked.connect(self._toggle_online)
        self.btn_erd.clicked.connect(self._erd)
        for wdg in (*self.ch_boxes, self.ck_hp, self.ck_notch, self.ck_bp):
            wdg.toggled.connect(self._settings_changed)
        for wdg in (self.sp_hp, self.sp_lo, self.sp_hi, self.sp_art, self.sp_pct, self.sp_win, self.sp_lam):
            wdg.valueChanged.connect(self._settings_changed)
        for wdg in (self.cb_notch, self.cb_spatial, self.cb_feat, self.cb_target, self.cb_art):
            wdg.currentIndexChanged.connect(self._settings_changed)
        self.le_bands.editingFinished.connect(self._settings_changed)
        self._refresh_ports()

    # ================================================================= helpers
    def log(self, msg: str) -> None:
        self.log_box.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def cfg(self) -> PipelineConfig:
        return PipelineConfig(
            chans=tuple(i for i, cb in enumerate(self.ch_boxes) if cb.isChecked()),
            hp=self.ck_hp.isChecked(), hp_freq=self.sp_hp.value(),
            notch=self.ck_notch.isChecked(), notch_freq=60.0 if self.cb_notch.currentIndex() == 0 else 50.0,
            spatial=self.cb_spatial.currentData(),
            bandpass=self.ck_bp.isChecked(), bp_lo=self.sp_lo.value(), bp_hi=self.sp_hi.value(),
            art_mode=self.cb_art.currentData(), art_thr=self.sp_art.value(), art_pct=self.sp_pct.value(),
            feature=self.cb_feat.currentData(), bands=parse_bands(self.le_bands.text()),
            win=self.sp_win.value(), shrinkage=self.sp_lam.value(), target=self.cb_target.currentData())

    def _art_mode_changed(self, *_):
        mode = self.cb_art.currentData()
        self.sp_pct.setVisible(mode == "auto")
        self.sp_art.setVisible(mode == "fixed")

    def _art_thr_display(self, cfg: PipelineConfig) -> float | None:
        """Threshold for shading noisy samples in the signal view (auto: the trained model's)."""
        if cfg.art_mode == "fixed":
            return cfg.art_thr
        if cfg.art_mode == "auto" and self.model is not None and np.isfinite(self.model.art_thr):
            return self.model.art_thr
        return None

    def connected(self) -> bool:
        return self.source is not None and self.source.is_alive()

    def _stim(self, main: str, sub: str = "", color: str = "#e7e9ef"):
        self.lb_stim.setText(main)
        self.lb_stim.setStyleSheet(f"color:{color};background:transparent;")
        self.lb_stim_sub.setText(sub)

    def _set_cue(self, cue: str):
        if self.source is not None:
            self.source.cue = cue

    def _err(self, msg: str):
        self.log("Error: " + msg)
        QMessageBox.warning(self, "Notice", msg)

    # ================================================================= acquisition
    def _refresh_ports(self):
        self.cb_port.clear()
        try:
            ports = list_serial_ports()
        except Exception as e:  # noqa: BLE001
            ports = []
            self.log(f"Port list error: {e}")
        for dev, desc in ports:
            self.cb_port.addItem(f"{dev}  {desc}", dev)
        if not ports:
            self.cb_port.addItem("(no serial ports)", None)

    def _toggle_connect(self):
        if self.connected():
            self._disconnect()
            return
        if self.cb_src.currentIndex() == 0:
            port = self.cb_port.currentData()
            if not port:
                self._err("Select the Unicorn port. (Pair over Bluetooth, then press ↻)")
                return
            self.source = UnicornSerial(port)
            self.log(f"Connecting to {port} · start command sent")
        else:
            self.source = Simulator()
            self.log("Simulator started: DC drift, 60 Hz, common noise, occipital α, blinks, spikes · left hand → C4 ERD, right hand → C3 ERD")
        self._rebuild_disp()
        self._rebuild_online()
        self.quality = QualityMonitor(FS, 60.0 if self.cb_notch.currentIndex() == 0 else 50.0)
        self.source.start()
        self._update_ui()

    def _disconnect(self):
        self.quality = None
        if self.mode == "app":
            self._stop_app()
        if self.source is not None:
            self.source.stop()
            self.source.join(timeout=1.0)
        self.source = None
        if self.mode in ("online", "test", "calib"):
            self._abort()
            self.mode = "idle"
        self.log("Disconnected (recorded data kept)")
        self._update_quality()
        self._update_ui()

    def _drain(self):
        src = self.source
        if src is None:
            return
        chunks = []
        while True:
            try:
                chunks.append(src.queue.get_nowait())
            except queue.Empty:
                break
        if chunks:
            x = np.concatenate(chunks)
            self.rec.append(x)
            self.rate_count += len(x)
            if self.quality is not None:
                self.quality.update(x)
            if self.disp:
                c = list(self.disp["cfg"].chans)
                P = self.disp["pl"].process(x)
                self.disp["raw"].push(x[:, c])
                self.disp["clean"].push(P.clean)
                self.disp["art"].push(P.art)
                self.disp["proc"].push(P.proc)
            if self.online:
                P = self.online["pl"].process(x)
                o = self.online
                o["clean"].push(P.clean)
                o["art"].push(P.art)
                o["proc"].push(P.proc)
                for r, fb in zip(o["fb"], P.fb):
                    r.push(fb)
                o["filled"] += len(x)
        if src.error:
            err = src.error
            src.error = None
            self._disconnect()
            self._err(err)
        elif not src.is_alive():
            self._disconnect()

    def _rebuild_disp(self):
        cfg = self.cfg()
        if not cfg.chans:
            self.disp = None
            return
        nc, n = len(cfg.chans), 5 * FS
        self.disp = {"cfg": cfg, "pl": Pipeline(cfg), "raw": Ring(n, nc), "clean": Ring(n, nc), "proc": Ring(n, nc), "art": Ring(n, nc)}
        self.sig_view.clear()
        self.sig_plots, self.sig_curves, self.sig_art = [], [], []
        for k, c in enumerate(cfg.chans):
            p = self.sig_view.addPlot(row=k, col=0)
            p.setMouseEnabled(False, False)
            p.hideAxis("bottom") if k < nc - 1 else p.setLabel("bottom", "s")
            p.setLabel("left", CH_NAMES[c])
            art = pg.BarGraphItem(x=[], height=[], width=1 / FS, brush=(245, 185, 66, 40), pen=None)
            p.addItem(art)
            curve = p.plot(pen=pg.mkPen(TRACE_COLORS[k % 8], width=1))
            self.sig_plots.append(p)
            self.sig_curves.append(curve)
            self.sig_art.append(art)

    def _rebuild_online(self):
        m = self.model
        if m is None:
            self.online = None
            return
        W, nc = round(m.cfg.win * FS), len(m.cfg.chans)
        self.online = {"pl": Pipeline(m.cfg), "W": W, "clean": Ring(W, nc), "proc": Ring(W, nc), "art": Ring(W, nc),
                       "fb": [Ring(W, nc) for _ in m.cfg.bands] if m.cfg.feature in ("bandpower", "relpower") else [], "filled": 0}

    def _settings_changed(self, *_):
        self._rebuild_disp()
        if self.model is not None:
            self.log("Settings changed: live decoding keeps the settings it was trained with. Train again to use the new settings.")
        self._update_ui()

    # ================================================================= drawing
    def _draw_signal(self):
        if self.tabs.currentIndex() != 0 or not self.disp:
            return
        stage = self.cb_stage.currentData()
        lim_sel = self.cb_scale.currentData()
        cfg = self.disp["cfg"]
        N = 5 * FS
        data = self.disp[stage].last(N)
        if len(data) < 2:
            return
        if stage == "raw":
            data = data - data.mean(axis=0)
        cl = self.disp["art"].last(N)
        t = (np.arange(len(data)) - len(data)) / FS
        for k in range(len(cfg.chans)):
            y = data[:, k]
            rms = float(np.sqrt(np.mean(y ** 2)))
            lim = lim_sel or max(4 * rms, 5)
            self.sig_curves[k].setData(t, np.clip(y, -lim, lim))
            self.sig_plots[k].setYRange(-lim, lim, padding=0)
            self.sig_plots[k].setXRange(-5, 0, padding=0)
            self.sig_plots[k].setTitle(f"{CH_NAMES[cfg.chans[k]]}   rms {rms:.1f} μV", size="9pt")
            thr = self._art_thr_display(cfg)
            if thr is not None:
                bad = np.abs(cl[:, k]) > thr
                self.sig_art[k].setOpts(x=t[bad], height=np.full(bad.sum(), 2 * lim), y0=-lim, width=1 / FS)
            else:
                self.sig_art[k].setOpts(x=[], height=[])

    def _draw_psd(self):
        if self.tabs.currentIndex() != 1 or not self.disp:
            return
        stage = self.cb_stage.currentData()
        data = self.disp[stage].last(2 * FS)
        if len(data) < 2 * FS:
            return
        self.psd_plot.clear()
        self.psd_plot.addItem(pg.LinearRegionItem((8, 13), movable=False, brush=(79, 140, 255, 25)))
        f, p = psd(data, FS)
        sel = (f >= 1) & (f <= 45)
        for k, c in enumerate(self.disp["cfg"].chans):
            self.psd_plot.plot(f[sel], 10 * np.log10(p[sel, k] + 1e-12), pen=pg.mkPen(TRACE_COLORS[k % 8], width=1.5), name=CH_NAMES[c])

    def _status_tick(self):
        s = self.source
        txt = f"{self.rate_count} Hz"
        if s is not None and s.battery is not None:
            txt += f" · battery {s.battery}%"
        if s is not None and s.lost:
            txt += f" · lost {s.lost}"
        ok = self.rate_count > 0.8 * FS
        self.lb_status["rate"].setText(txt)
        self.lb_status["rate"].setStyleSheet(
            f"background:{'#12382a' if ok else '#262b36'};border-radius:9px;padding:3px 10px;color:{'#3ecf8e' if ok else '#8b93a7'};")
        self.rate_count = 0
        self.lb_status["dur"].setText(f"recorded {self.rec.duration:.0f} s")
        self._update_quality()

    @staticmethod
    def _qstyle(level):
        bg, fg = {None: ("#1b1f29", "#5a6070"), 0: ("#12382a", "#3ecf8e"), 1: ("#3a2c12", "#f5b942"),
                  2: ("#3d1d1d", "#ff6b6b")}[level]
        return f"background:{bg};color:{fg};border-radius:6px;padding:2px 7px;"

    def _update_quality(self):
        q = self.quality.metrics() if (self.quality is not None and self.connected()) else []
        if not q:
            for lb, n in zip(self.q_labels, CH_NAMES):
                lb.setText(f"{n} –")
                lb.setStyleSheet(self._qstyle(None))
            self.lb_q_hint.setText("")
            return
        for lb, m in zip(self.q_labels, q):
            lb.setText(f"{m.name} {m.rms:.0f}")
            lb.setStyleSheet(self._qstyle(m.level))
            lb.setToolTip(f"{m.name}: {LEVEL_NAME[m.level]} — {m.reason()}\n"
                          f"8–30 Hz rms {m.rms:.1f} μV · mains {m.line:.0f} μV ({m.line_rel:.1f}× channel median) · peak below 40 Hz {m.peak:.0f} μV")
        sel = [m for m in q if m.ch in self.cfg().chans]
        bad = [m.name for m in sel if m.level == BAD]
        warn = [m.name for m in sel if m.level == WARN]
        if bad:
            self.lb_q_hint.setText(f"⚠ {', '.join(bad)}: poor contact")
            self.lb_q_hint.setToolTip("Check the electrode and the reference/ground stickers behind the ears. Recording is not recommended like this.")
            self.lb_q_hint.setStyleSheet("color:#ff6b6b;font-size:11.5px;")
        elif warn:
            self.lb_q_hint.setText(f"{', '.join(warn)}: check")
            self.lb_q_hint.setToolTip("Wait a moment or press the electrode gently")
            self.lb_q_hint.setStyleSheet("color:#f5b942;font-size:11.5px;")
        else:
            self.lb_q_hint.setText("Good — ready to record")
            self.lb_q_hint.setToolTip("")
            self.lb_q_hint.setStyleSheet("color:#3ecf8e;font-size:11.5px;")

    # ================================================================= decoding
    def _decode_tick(self):
        m, o = self.model, self.online
        if m is None or o is None or self.mode not in ("online", "test", "app") or o["filled"] < o["W"] + FS:
            return
        W = o["W"]
        P = Processed(o["clean"].last(W), o["proc"].last(W), [r.last(W) for r in o["fb"]], o["art"].last(W))
        w = m.window(P, 0, W)                  # clipped / flagged with the training-time threshold
        if m.cfg.feature == "relpower":
            in_cue = self.test_trial is not None
            base = o.get("base")
            if base is None:
                base = o["base"] = w.v.copy()
            elif not in_cue and not w.art:      # baseline follows rest periods (free mode: slow running average)
                a = 0.05 if self.mode == "test" else 0.01
                o["base"] = base = (1 - a) * base + a * w.v
            w.v = w.v - base
        if w.art and self.ck_hold.isChecked():         # optional: withhold decisions in noisy windows
            self.lb_prob.setText("⚠ Noisy window — no decision")
            self.prob.set(self.prob_ema, dim=True)
            self._emit_decision(None)
            return
        # otherwise decide anyway and just flag the noisy window
        d = m.decision(w)
        p = 1 / (1 + np.exp(-d))
        self.prob_ema = 0.7 * self.prob_ema + 0.3 * p
        self.prob.set(self.prob_ema, dim=w.art)
        c0, c1 = m.cfg.classes
        self.lb_prob.setText(f"P({c1}) = {self.prob_ema:.2f}  →  {c0 if self.prob_ema < 0.5 else c1}"
                             + ("   · noisy window" if w.art else ""))
        self._emit_decision(self.prob_ema)
        T = self.test_trial
        if T and self.rec.n - T["onset"] >= round((0.5 + m.cfg.win) * FS):
            T["dec"].append(d)

    def _toggle_online(self):
        if self.mode == "online":
            self.mode = "idle"
            self._stim("·")
        else:
            self.mode = "online"
            self.prob_ema = 0.5
            verb = "move" if self.cb_task.currentIndex() == 0 else "imagine moving"
            self._stim("◎", f"Freely {verb} your left or right hand" if self.model.cfg.target == "lr"
                       else f"{verb.capitalize()} or stay still")
        self._update_ui()

    # ================================================================= paradigm (generator + QTimer)
    def _start_paradigm(self, kind: str):
        n_per = self.sp_ntrial.value() if kind == "calib" else max(5, round(self.sp_ntrial.value() / 2))
        seq = [0] * n_per + [1] * n_per
        random.shuffle(seq)
        self.mode = kind
        self.test_res = []
        self._para = self._paradigm(kind, seq)
        self.log(f"{'Calibration' if kind == 'calib' else 'Online test'} started: {len(seq)} trials")
        self._update_ui()
        self._para_next()

    def _para_next(self):
        if self._para is None:
            return
        try:
            ms = next(self._para)
            QTimer.singleShot(int(ms), self._para_next)
        except StopIteration:
            self._para = None

    def _abort(self):
        if self._para is not None:
            self._para.close()
            self._para = None
        self._set_cue("rest")
        self.test_trial = None
        self.lb_prog.setText("")
        self._stim("·", "Stopped")
        self.mode = "idle"
        self._update_ui()

    def _paradigm(self, kind, seq):
        verb = "clench and open your fist, repeatedly" if self.cb_task.currentIndex() == 0 else "imagine the movement"
        dur = self.sp_cue.value()
        base = self.sp_base.value() if kind == "calib" else 0
        if base > 0:                                   # baseline: label 0 (rest)
            self._set_cue("rest")
            onset = self.rec.n
            steps = int(base)
            for k in range(steps):
                self.lb_prog.setText(f"Baseline {steps - k}s")
                self._stim("+", "Baseline — look at the + and stay still")
                yield 1000
            self.rec.add_trial(onset, REST, float(steps))
            if self.ck_beep.isChecked():
                sound.play("stop")
            self.log(f"Baseline {steps}s recorded (label 0)")
        for i, lab in enumerate(seq):
            self.lb_prog.setText(f"{i + 1} / {len(seq)}")
            self._stim("+", "Get ready — look at the + and relax")
            self._set_cue("rest")
            yield self.sp_fix.value() * 1000
            onset = self.rec.n
            move_test = kind == "test" and self.model is not None and self.model.cfg.target == "move"
            hand = random.randint(0, 1) if move_test else lab          # move test: lab = 1 move / 0 rest
            if move_test and lab == 0:
                self._stim("●", "Stay still", "#c9cdd8")
                if self.ck_beep.isChecked():
                    sound.play("rest")
                self._set_cue("rest")
            else:
                self._stim("→" if hand else "←", f"{'Right' if hand else 'Left'} hand: {verb}", C_RIGHT if hand else C_LEFT)
                if self.ck_beep.isChecked():
                    sound.play("right" if hand else "left")
                self._set_cue("R" if hand else "L")
            if kind == "test":
                self.test_trial = {"label": lab, "onset": onset, "dec": []}
                self.prob_ema = 0.5
            yield dur * 1000
            if self.ck_beep.isChecked():
                sound.play("stop")
            sub = "Rest"
            if kind == "calib":
                self.rec.add_trial(onset, RIGHT if lab else LEFT, dur)
            else:
                T, self.test_trial = self.test_trial, None
                if T and T["dec"]:
                    pred = int(np.mean(T["dec"]) > 0)
                    ok = pred == T["label"]
                    self.test_res.append(ok)
                    sub = ("✓ Correct" if ok else "✗ Wrong") + " — rest"
                    c0, c1 = self.model.cfg.classes
                    self.log(f"test {i + 1}: true {c1 if lab else c0} / predicted {c1 if pred else c0} "
                             f"(running {np.mean(self.test_res) * 100:.0f}%)")
                else:                                     # all windows withheld (hold on) or decoder not ready
                    sub = "No decision (noise) — rest" if self.ck_hold.isChecked() else "Rest"
            self._set_cue("rest")
            self._stim("", sub)
            self._update_ui()
            r0, r1 = self.sp_r0.value(), max(self.sp_r0.value(), self.sp_r1.value())
            yield random.uniform(r0, r1) * 1000
        self.lb_prog.setText("")
        if kind == "test" and self.test_res:
            from ..model import chance_level
            acc = float(np.mean(self.test_res))
            self._stim(f"{acc * 100:.0f}%", f"Online accuracy ({len(self.test_res)} trials · chance level {chance_level(len(self.test_res)) * 100:.0f}%)")
            self.log(f"Online test finished: {acc * 100:.1f}%")
        else:
            self._stim("·", "Recording done — run ERD analysis or train" if kind == "calib" else "")
        self.mode = "idle"
        if kind == "calib":
            self._export(auto=True)
            QTimer.singleShot(200, lambda: self._compare(auto=True))
        self._update_ui()

    # ================================================================= training / analysis
    def _train(self):
        cfg = self.cfg()
        try:
            t0 = time.time()
            m = train(self.rec, cfg)
        except Exception as e:  # noqa: BLE001
            self._err(f"Training failed: {e}")
            return
        self.model = m
        self._rebuild_online()
        cv = m.cv
        cfg = m.cfg                                     # effective config actually trained
        c0, c1 = cfg.classes
        self.prob.set_labels(f"← {c0}", f"{c1} →")
        names = feature_names(cfg)
        X = [(t.label, np.mean([m.features(w) for w in t.clean], axis=0)) for t in cv.trials]
        mL = np.mean([x for l, x in X if l == 0], axis=0)
        mR = np.mean([x for l, x in X if l == 1], axis=0)
        lda = m.clf[-1]
        coef = lda.coef_[0]
        col = "#3ecf8e" if cv.significant else "#f5b942"
        art_txt = f", threshold {cv.art_thr:.0f} μV" if np.isfinite(cv.art_thr) else ""
        rows = "".join(f"<tr><td>{n}</td><td style='color:{C_LEFT}'>{a:.2f}</td><td style='color:{C_RIGHT}'>{b:.2f}</td><td>{w:.2f}</td></tr>"
                       for n, a, b, w in zip(names, mL, mR, coef))
        self.res_text.setHtml(f"""
          <p style='color:#8b93a7'>{cfg.describe()}</p>
          <p>Trials used: {c0} {cv.n_left} / {c1} {cv.n_right} <span style='color:#8b93a7'>(of {cv.n_total})</span></p>
          <p>Windows used for training <b style='font-size:18px;color:{"#3ecf8e" if cv.art_frac < 0.25 else "#f5b942"}'>{(1 - cv.art_frac) * 100:.0f}%</b>
             <span style='color:#8b93a7'>(dropped, most channels noisy: {cv.art_frac * 100:.0f}% · used with some channels clipped: {cv.clip_frac * 100:.0f}%{art_txt})</span></p>
          <p>CV accuracy <b style='font-size:24px;color:{col}'>{cv.acc * 100:.1f}%</b> &nbsp; per window {cv.win_acc * 100:.1f}%
             <span style='color:#8b93a7'>(closer to live decoding)</span></p>
          <p>Chance level: {cv.chance * 100:.1f}% or more is significant (p&lt;.05, n={cv.n_used})</p>
          <p>Confusion matrix: true {c0} → {c0} {cv.cm[0, 0]} · {c1} {cv.cm[0, 1]} &nbsp;|&nbsp; true {c1} → {c0} {cv.cm[1, 0]} · {c1} {cv.cm[1, 1]}</p>
          <table cellpadding='4'><tr style='color:#8b93a7'><td>Feature</td><td>{c0} mean</td><td>{c1} mean</td><td>LDA weight (z)</td></tr>{rows}</table>""")
        a, b = (0, len(cfg.bands)) if cfg.feature in ("bandpower", "relpower") and len(cfg.chans) >= 2 else (0, len(names) - 1)
        self.sc_plot.clear()
        self.sc_plot.addLegend()
        for lab, color, nm in ((0, C_LEFT, c0), (1, C_RIGHT, c1)):
            pts = np.array([x for l, x in X if l == lab])
            self.sc_plot.plot(pts[:, a], pts[:, b], pen=None, symbol="o", symbolBrush=color, symbolPen=None, symbolSize=8, name=nm)
        self.sc_plot.setLabel("bottom", names[a])
        self.sc_plot.setLabel("left", names[b])
        self.tabs.setCurrentIndex(3)
        self.log(f"Trained: {cfg.describe()} → CV {cv.acc * 100:.1f}% (window {cv.win_acc * 100:.1f}%), {time.time() - t0:.1f}s")
        self._update_ui()

    def _compare(self, auto: bool = False):
        if len(self.rec.task_trials) < 6:
            if not auto:
                self._err("At least 6 left/right trials are needed")
            return
        try:
            self.cfg().validate()
        except ValueError as e:
            if not auto:
                self._err(str(e))
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rows = compare_pipelines(self.rec, self.cfg())
        finally:
            QApplication.restoreOverrideCursor()
        t = self.cmp_table
        self.cmp_rows = rows
        t.setRowCount(len(rows))
        ok_rows = [r for _, _, r in rows if not isinstance(r, str)]
        best = max((r.acc for r in ok_rows), default=None)
        for i, (name, cfg, r) in enumerate(rows):
            t.setItem(i, 0, QTableWidgetItem(name))
            if isinstance(r, str):
                t.setItem(i, 1, QTableWidgetItem(r))
                for j in (2, 3, 4):
                    t.setItem(i, j, QTableWidgetItem(""))
                continue
            it = QTableWidgetItem(f"{r.acc * 100:.1f}%" + ("  ★" if r.acc == best else ""))
            it.setForeground(QColor("#3ecf8e" if r.significant else "#f5b942"))
            it.setToolTip(f"Green when at or above the {r.chance * 100:.0f}% chance level (p<.05)")
            t.setItem(i, 1, it)
            t.setItem(i, 2, QTableWidgetItem(f"{r.win_acc * 100:.1f}%"))
            it = QTableWidgetItem(f"{r.n_used} · {(1 - r.art_frac) * 100:.0f}%")
            it.setToolTip(f"{r.n_used} trials used, {(1 - r.art_frac) * 100:.0f}% of windows used ({r.clip_frac * 100:.0f}% clipped)"
                          + (f" (threshold {r.art_thr:.0f} μV)" if np.isfinite(r.art_thr) else ""))
            t.setItem(i, 3, it)
            it = QTableWidgetItem(cfg.describe())
            it.setToolTip(cfg.describe())
            t.setItem(i, 4, it)
        t.setWordWrap(True)
        t.resizeColumnsToContents()
        t.resizeRowsToContents()
        self.tabs.setCurrentIndex(4)
        if best is not None:
            bn = next(n for n, _, r in rows if not isinstance(r, str) and r.acc == best)
            self.log(f"Comparison done ({len(rows)} pipelines) — best {best * 100:.1f}%: {bn} (chance level {ok_rows[0].chance * 100:.0f}%)")

    def _apply_cmp_row(self, row: int, _col: int = 0):
        if row >= len(self.cmp_rows):
            return
        name, cfg, _ = self.cmp_rows[row]
        self._apply_cfg(cfg)
        self.log(f"Settings applied: {name} → press 'Train + cross-validate' to build the model")

    def _apply_cfg(self, cfg: PipelineConfig):
        widgets = [*self.ch_boxes, self.ck_hp, self.sp_hp, self.ck_notch, self.cb_notch, self.cb_spatial, self.ck_bp,
                   self.sp_lo, self.sp_hi, self.cb_art, self.sp_art, self.sp_pct, self.cb_feat, self.le_bands, self.sp_win, self.sp_lam,
                   self.cb_target]
        for wdg in widgets:
            wdg.blockSignals(True)
        for i, cb in enumerate(self.ch_boxes):
            cb.setChecked(i in cfg.chans)
        self.ck_hp.setChecked(cfg.hp); self.sp_hp.setValue(cfg.hp_freq)
        self.ck_notch.setChecked(cfg.notch); self.cb_notch.setCurrentIndex(0 if cfg.notch_freq == 60 else 1)
        self.cb_spatial.setCurrentIndex(self.cb_spatial.findData(cfg.spatial))
        self.ck_bp.setChecked(cfg.bandpass); self.sp_lo.setValue(cfg.bp_lo); self.sp_hi.setValue(cfg.bp_hi)
        self.cb_art.setCurrentIndex(self.cb_art.findData(cfg.art_mode))
        self.sp_art.setValue(cfg.art_thr); self.sp_pct.setValue(cfg.art_pct)
        self._art_mode_changed()
        self.cb_feat.setCurrentIndex(self.cb_feat.findData(cfg.feature))
        self.le_bands.setText(", ".join(f"{a:g}-{b:g}" for a, b in cfg.bands))
        self.sp_win.setValue(cfg.win); self.sp_lam.setValue(cfg.shrinkage)
        self.cb_target.setCurrentIndex(self.cb_target.findData(cfg.target))
        for wdg in widgets:
            wdg.blockSignals(False)
        self._settings_changed()

    def _erd(self):
        if len(self.rec.task_trials) < 4:
            self._err("Record training data first")
            return
        cfg = self.cfg()
        try:
            cfg.validate()
            res, excl = erd_analysis(self.rec, cfg, (self.sp_erd_lo.value(), self.sp_erd_hi.value()))
        except Exception as e:  # noqa: BLE001
            self._err(f"ERD analysis failed: {e}")
            return
        v = self.erd_view
        v.clear()
        for k, r in enumerate(res):
            p1 = v.addPlot(row=k, col=0, title=f"{CH_NAMES[r.ch]} · PSD during cue")
            p1.addLegend(offset=(-10, 5))
            p1.addItem(pg.LinearRegionItem((self.sp_erd_lo.value(), self.sp_erd_hi.value()), movable=False, brush=(79, 140, 255, 25)))
            p2 = v.addPlot(row=k, col=1, title=f"{CH_NAMES[r.ch]} · {self.sp_erd_lo.value():g}–{self.sp_erd_hi.value():g} Hz ERD %")
            p2.addLegend(offset=(-10, 5))
            p2.addLine(x=0, pen=pg.mkPen("#3a4252", style=Qt.DashLine))
            p2.addLine(x=min(t.dur for t in self.rec.task_trials), pen=pg.mkPen("#3a4252", style=Qt.DashLine))
            p2.addLine(y=0, pen=pg.mkPen("#3a4252", style=Qt.DashLine))
            for lab, color, nm in ((0, C_LEFT, "Left hand"), (1, C_RIGHT, "Right hand")):
                if lab in r.psd:
                    sel = (r.freqs >= 2) & (r.freqs <= 40)
                    p1.plot(r.freqs[sel], 10 * np.log10(r.psd[lab][sel] + 1e-12), pen=pg.mkPen(color, width=1.5), name=f"{nm} (n={r.n[lab]})")
                if lab in r.erd:
                    p2.plot(r.t, r.erd[lab], pen=pg.mkPen(color, width=1.5), name=nm)
            p1.setLabel("bottom", "Hz")
            p2.setLabel("bottom", "Time from cue (s)")
        self.lb_erd.setText(f"Computed after the current high-pass, notch and spatial filter. Negative = ERD (power drop). "
                            f"Trial-averaged power vs. the 1 s before the cue.{f' {excl} trials excluded as artifacts.' if excl else ''}")
        self.tabs.setCurrentIndex(2)
        self.log(f"ERD analysis: {self.sp_erd_lo.value():g}–{self.sp_erd_hi.value():g} Hz")

    # ================================================================= files
    @staticmethod
    def data_dir() -> Path:
        from PySide6.QtCore import QStandardPaths
        base = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or str(Path.home())
        d = Path(base) / "BCI_MI" / "recordings"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _subject(self) -> str:
        s = "".join(ch for ch in self.le_subject.text().strip() if ch.isalnum() or ch in "-_")
        return s or "S01"

    def _session_meta(self) -> dict:
        q = self.quality.metrics() if self.quality is not None else []
        return {"subject": self._subject(), "task": self.cb_task.currentText(),
                "paradigm": {"n_per_class": self.sp_ntrial.value(), "fix_s": self.sp_fix.value(), "cue_s": self.sp_cue.value(),
                             "rest_s": [self.sp_r0.value(), self.sp_r1.value()]},
                "pipeline": self.cfg().to_dict(), "app_version": __version__,
                "source": getattr(self.source, "kind", None) or self.rec.meta.get("source"),
                "quality_at_save": {m.name: {"rms": round(m.rms, 1), "line": round(m.line, 1), "level": LEVEL_NAME[m.level]}
                                    for m in q},
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    def _save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save whole recording",
                                              str(self.data_dir() / f"full_{self._subject()}_{time.strftime('%Y%m%d_%H%M%S')}.npz"),
                                              "NumPy (*.npz);;JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        self.rec.meta.update(self._session_meta())
        self.rec.save(path)
        self.log(f"Saved: {path} ({self.rec.duration:.0f} s, {len(self.rec.trials)} trials)")

    def _export(self, auto: bool):
        """Calibration segment only (raw 8 ch + cues) -> shareable .npz."""
        if not self.rec.trials:
            if not auto:
                self._err("No training trials to export. Record a calibration first.")
            return
        seg = self.rec.calibration_segment()
        seg.meta.update(self._session_meta())
        nL, nR = seg.class_counts()
        name = f"mi_{self._subject()}_{time.strftime('%Y%m%d_%H%M')}_{nL}L{nR}R.npz"
        if auto:
            path = str(self.data_dir() / name)
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export training data", str(self.data_dir() / name),
                                                  "NumPy (*.npz);;JSON (*.json);;CSV (*.csv)")
            if not path:
                return
        try:
            seg.save(path)
        except Exception as e:  # noqa: BLE001
            self._err(f"Save failed: {e}")
            return
        size = Path(path).stat().st_size / 1e6
        self.log(f"{'Auto-' if auto else ''}exported: {path} ({seg.duration:.0f} s, L{nL}/R{nR}, {size:.1f} MB)")
        if not auto:
            QMessageBox.information(self, "Export done", f"{path}\n\n{seg.duration:.0f} s · L{nL}/R{nR} · {size:.1f} MB\n"
                                    "Share this file; teammates can open it with 'Load'.")

    def _load(self, add: bool = False):
        paths, _ = QFileDialog.getOpenFileNames(self, "Load more recordings" if add else "Load recordings",
                                                str(self.data_dir()), "Recording (*.npz *.json)")
        if not paths:
            return
        if self.connected():
            self._disconnect()
        try:
            recs = [Recording.load(p, default_dur=self.sp_cue.value()) for p in paths]
        except Exception as e:  # noqa: BLE001
            self._err(f"Load failed: {e}")
            return
        if add and self.rec.n:
            for r in recs:
                self.rec.extend(r)
            self.rec.uid = next(_rec_uid)
        else:
            self.rec = recs[0]
            for r in recs[1:]:
                self.rec.extend(r)
        path = paths[0] if len(paths) == 1 else f"{len(paths)} files"
        offline_cache.clear()
        self.model = None
        self.online = None
        self._rebuild_disp()
        meta = self.rec.meta
        who = f" · subject {meta['subject']}" if meta.get("subject") else ""
        task = f" · {meta['task']}" if meta.get("task") else ""
        nL, nR = self.rec.class_counts()
        self.log(f"{'Appended' if add else 'Loaded'}: {Path(path).name} · total {self.rec.duration:.0f} s, L{nL}/R{nR}{who}{task}")
        if len(paths) > 1 or add:
            self.log("Note: merging sessions adds data, but different headset fittings can also lower accuracy.")
        QTimer.singleShot(200, lambda: self._compare(auto=True))
        self._update_ui()

    def _clear(self):
        if QMessageBox.question(self, "Reset", "Delete all recorded signal, trials and the model?") != QMessageBox.Yes:
            return
        self.rec = Recording()
        offline_cache.clear()
        self.model = None
        self.online = None
        self._rebuild_disp()
        self.log("Recording reset")
        self._update_ui()

    # ================================================================= state
    def _update_ui(self, *_):
        conn, busy = self.connected(), self.mode != "idle"
        is_serial = self.cb_src.currentIndex() == 0
        self.form_input.setRowVisible(self.row_port, is_serial)
        self.lb_conn_help.setText(
            "Pick the 'Outgoing' COM port · close Unicorn Suite" if is_serial else "Synthetic signal for practice without a headset")
        self.lb_conn_help.setToolTip("Pairing the Unicorn in Windows Bluetooth settings creates two COM ports.\n"
                                     "If no data arrives within 3 s, pick the other port." if is_serial else "")
        self.cb_src.setEnabled(not conn)
        self.btn_conn.setText("Disconnect" if conn else "Connect · start recording")
        self.btn_conn.setEnabled(not busy or self.mode == "online")
        nL, nR = self.rec.class_counts()
        enough = len(self.rec.task_trials) >= 6
        self.btn_calib.setEnabled(conn and not busy)
        self.btn_train.setEnabled(not busy and enough)
        self.btn_cmp.setEnabled(not busy and enough)
        self.btn_online.setEnabled(conn and self.model is not None and (not busy or self.mode == "online"))
        self.btn_online.setText("Stop live decoding" if self.mode == "online" else "Live decoding (free)")
        self.btn_test.setEnabled(conn and self.model is not None and not busy)
        self.btn_stop.setEnabled(self.mode in ("calib", "test"))
        self.btn_export.setEnabled(not busy and bool(self.rec.trials))
        for b in (self.btn_load, self.btn_clear, self.btn_add):
            b.setEnabled(not busy)
        self.le_bands.setEnabled(self.cb_feat.currentData() in ("bandpower", "relpower"))
        live = self.mode in ("online", "test", "app") or (self.app.running and self.ck_kb.isChecked())
        self.prob.active = live
        self.prob.update()
        if not live:
            self.lb_prob.setText(" ")
        st = self.lb_status
        kind = None if not conn else self.source.kind
        st["conn"].setText({None: "Not connected", "sim": "Simulator", "unicorn": "Unicorn connected"}[kind])
        rest = self.rec.rest_seconds
        st["trials"].setText(f"trials L{nL} / R{nR}" + (f" · baseline {rest:.0f}s" if rest else ""))
        st["model"].setText(f"Model ✓ CV {self.model.cv.acc * 100:.0f}%" if self.model else "No model")
        st["dur"].setText(f"recorded {self.rec.duration:.0f} s")

    def closeEvent(self, ev):
        if self.source is not None:
            self.source.stop()
        super().closeEvent(ev)


UI_FONTS = ["Segoe UI", "Malgun Gothic", "맑은 고딕", "Dotum", "돋움", "Apple SD Gothic Neo", "Noto Sans CJK KR"]


def apply_font(app):
    """UI font: Segoe UI, with Korean fallbacks (Malgun Gothic, Dotum) for Korean text."""
    from PySide6.QtGui import QFontDatabase
    have = set(QFontDatabase.families())
    fams = [f for f in UI_FONTS if f in have] or UI_FONTS
    font = QFont()
    font.setFamilies(fams)
    font.setPointSizeF(9.5)
    app.setFont(font)
    pg.setConfigOptions(antialias=True)


def main():
    import sys
    if sys.platform == "win32":                   # own taskbar entry + icon instead of python's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MI_DECODER")
        except Exception:  # noqa: BLE001
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("MI_DECODER")
    app.setWindowIcon(app_icon())
    apply_font(app)
    app.setStyleSheet(STYLE)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
