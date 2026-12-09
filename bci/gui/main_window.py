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
from ..features import feature_names
from ..model import compare_pipelines, train
from ..pipeline import Pipeline, Processed, offline_cache
from ..quality import BAD, LEVEL_NAME, WARN, QualityMonitor
from ..recording import Recording, _uid as _rec_uid

C_LEFT, C_RIGHT = "#4f8cff", "#ff7a59"
TRACE_COLORS = ["#9fb4ff", "#ffb59f", "#9fe3c4", "#e6c27a", "#c9a0ff", "#7fd6e6", "#ff9fd0", "#cfcfcf"]

STYLE = """
QWidget { background:#0e1014; color:#e7e9ef; font-size:12.5px;
          font-family:"Malgun Gothic","맑은 고딕","Dotum","돋움","Apple SD Gothic Neo","Noto Sans CJK KR",sans-serif; }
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
        self.labels = ("← 왼손", "오른손 →")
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
        self.log(f"시작 (v{__version__}, 코드: {self.active_code}). ① 입력을 고르고 연결하세요.")
        if updater.is_frozen():
            QTimer.singleShot(1500, lambda: self._check_update(manual=False))

    # ================================================================= updates
    def _build_menu(self):
        m = self.menuBar().addMenu("도움말")
        m.addAction("업데이트 확인", lambda: self._check_update(manual=True))
        m.addAction("기본 버전으로 되돌리기", self._reset_updates)
        m.addAction("릴리스 페이지 열기", lambda: webbrowser.open(f"https://github.com/{updater.REPO}/releases"))
        m.addAction("녹화 폴더 열기", lambda: webbrowser.open(self.data_dir().as_uri()))
        m.addSeparator()
        m.addAction("정보", lambda: QMessageBox.information(
            self, "정보", f"BCI_MI v{__version__}\n코드: {self.active_code}\n런타임: r{updater.runtime_id()}\n"
                        f"저장소: github.com/{updater.REPO}"))

    def _check_update(self, manual: bool):
        if not updater.is_frozen():
            if manual:
                QMessageBox.information(self, "업데이트", "소스에서 실행 중입니다. 'git pull'로 최신 코드를 받으세요.")
            return

        def work():
            try:
                res = updater.check(__version__)
            except Exception as e:  # noqa: BLE001 - offline, private repo, rate limit ...
                res = e
            self._upd.done.emit(res, manual)

        threading.Thread(target=work, daemon=True).start()
        if manual:
            self.log("업데이트 확인 중…")

    def _on_update_result(self, res, manual: bool):
        if isinstance(res, Exception):
            self.log(f"업데이트 확인 실패: {res}")
            if manual:
                QMessageBox.warning(self, "업데이트", f"업데이트를 확인할 수 없습니다.\n(인터넷 연결 또는 저장소 공개 여부 확인)\n\n{res}")
            return
        if res.kind == "none":
            self.log(f"최신 버전입니다 (v{__version__})")
            if manual:
                QMessageBox.information(self, "업데이트", f"최신 버전입니다 (v{__version__}).")
            return
        notes = (res.notes or "").strip()[:800]
        if res.kind == "full":
            if QMessageBox.question(self, "새 버전", f"새 버전 v{res.version}이 있습니다.\n이 버전은 프로그램 전체를 다시 받아야 합니다 "
                                    f"(라이브러리 변경).\n\n{notes}\n\n릴리스 페이지를 열까요?") == QMessageBox.Yes:
                webbrowser.open(res.page_url)
            return
        if self.mode != "idle":
            self.log(f"새 버전 v{res.version} 있음 — 진행 중인 작업이 끝난 뒤 '도움말 → 업데이트 확인'으로 설치하세요.")
            return
        if QMessageBox.question(self, "업데이트", f"새 버전 v{res.version}이 있습니다 (현재 v{__version__}).\n\n{notes}\n\n"
                                "지금 받을까요? (수백 KB, 다시 시작하면 적용)") != QMessageBox.Yes:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            updater.install_code_update(res)
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            self._err(f"업데이트 실패: {e}")
            return
        QApplication.restoreOverrideCursor()
        self.log(f"v{res.version} 설치됨 — 다시 시작하면 적용됩니다.")
        if QMessageBox.question(self, "업데이트", f"v{res.version}을 받았습니다. 지금 다시 시작할까요?\n"
                                "(녹화 데이터가 있다면 먼저 저장하세요)") == QMessageBox.Yes:
            self._restart()

    def _reset_updates(self):
        if not updater.is_frozen():
            QMessageBox.information(self, "업데이트", "소스에서 실행 중에는 해당 없습니다.")
            return
        updater.reset_updates()
        if QMessageBox.question(self, "되돌리기", "내려받은 업데이트를 끄고 exe에 들어 있는 기본 코드로 돌아갑니다.\n"
                                "지금 다시 시작할까요?") == QMessageBox.Yes:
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
            self.cb_app.addItem(f"{A.name}  ({'왼손/오른손' if A.target == 'lr' else '움직임/가만히'} 모델)")
        self.btn_app = QPushButton("▶ 시작")
        self.btn_app.setObjectName("primary")
        self.btn_app.setFixedWidth(100)
        self.ck_kb = QCheckBox("키보드로 테스트 (← → / Space)")
        self.ck_kb.setToolTip("헤드셋·모델 없이 앱 동작을 확인합니다. ←/→ = 왼손/오른손, Space = 움직임")
        self.ck_udp = QCheckBox("UDP 출력 :5005")
        self.ck_udp.setToolTip("판정 결과를 127.0.0.1:5005로 JSON 전송 {t, target, classes, p, valid} — 다른 프로그램(Unity 등)에서 사용")
        for x in (QLabel("앱"), self.cb_app, self.btn_app, self.ck_kb, self.ck_udp):
            r1.addWidget(x)
        r1.addStretch(1)
        r2 = QHBoxLayout()
        self.sp_gain, self.sp_dead = _dspin(0.6, 0.1, 3.0, 0.1, 1), _dspin(0.10, 0.0, 0.6, 0.05, 2)
        self.sp_th, self.sp_dwell = _dspin(0.65, 0.5, 0.95, 0.05, 2), _dspin(1.5, 0.3, 5.0, 0.1, 1)
        self.cb_lamp = QComboBox()
        self.cb_lamp.addItems(["움직이면 켜고/끄기", "움직이는 동안 켜짐"])
        self.sp_gain.setToolTip("확신도 100%일 때 이동 속도")
        self.sp_dead.setToolTip("|2p−1|이 이 값보다 작으면 움직이지 않음 (애매한 판정 무시)")
        self.sp_th.setToolTip("P(움직임)이 이 값 이상이면 '움직임'으로 봄")
        self.sp_dwell.setToolTip("기준 이상이 이 시간만큼 유지되면 스위치 전환")
        self.app_params = {}
        for lab, wdg, key in (("속도", self.sp_gain, "lr"), ("데드존", self.sp_dead, "lr"),
                              ("기준 P", self.sp_th, "move"), ("유지(s)", self.sp_dwell, "move"), ("방식", self.cb_lamp, "move")):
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
        self.tabs.addTab(w, "응용")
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
            "lr": "왼손/오른손 모델 필요 · 판정 확률만큼 이동 (틀려도 누적되면 목표에 도달). 큐 소리가 켜져 있으면 목표 방향을 소리로 알려줘요.",
            "move": "움직임/가만히 모델 필요 · P(움직임)이 기준 이상으로 '유지' 시간만큼 계속되면 조명 전환, 이후 3초 대기."}[self.app.target])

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
                self._err("헤드셋 연결과 학습된 모델이 필요합니다. (헤드셋 없이 확인하려면 '키보드로 테스트')")
                return
            if self.mode != "idle":
                self._err("진행 중인 작업을 먼저 끝내세요.")
                return
            if self.model.cfg.target != app.target:
                want = "왼손/오른손" if app.target == "lr" else "움직임/가만히"
                self.log(f"주의: 이 앱은 '{want}' 모델용입니다. 지금 모델은 '{TARGETS[self.model.cfg.target]}'.")
            self.mode = "app"
            self.prob_ema = 0.5
        self._app_params()
        app.start()
        if kb:
            self.prob.set_labels(*(("← 가만히", "움직임 →") if app.target == "move" else ("← 왼손", "오른손 →")))
            self.t_kb.start()
        self.app_stack.setFocus()
        self.btn_app.setText("■ 정지")
        self.btn_app.setObjectName("stop")
        self.btn_app.setStyle(self.btn_app.style())
        self.log(f"{app.name} 시작 ({'키보드' if kb else 'EEG 디코더'})")
        self._update_ui()

    def _stop_app(self, app=None):
        app = app or self.app
        app.stop()
        self.t_kb.stop()
        if self.mode == "app":
            self.mode = "idle"
        self.btn_app.setText("▶ 시작")
        self.btn_app.setObjectName("primary")
        self.btn_app.setStyle(self.btn_app.style())
        if app.stats():
            self.log(f"{app.name} 종료 — {app.stats()}")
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
        g = QGroupBox("① 신호 입력 · 녹화")
        f = QFormLayout(g)
        self.cb_src = QComboBox()
        self.cb_src.addItems(["Unicorn (Bluetooth 시리얼)", "시뮬레이터"])
        f.addRow("입력", self.cb_src)
        h = QHBoxLayout()
        self.cb_port = QComboBox()
        self.btn_refresh = QPushButton("↻")
        self.btn_refresh.setFixedWidth(32)
        h.addWidget(self.cb_port, 1)
        h.addWidget(self.btn_refresh)
        self.row_port = QWidget()
        self.row_port.setLayout(h)
        h.setContentsMargins(0, 0, 0, 0)
        f.addRow("포트", self.row_port)
        self.form_input = f
        self.btn_conn = QPushButton("연결 · 녹화 시작")
        self.btn_conn.setObjectName("primary")
        f.addRow(self.btn_conn)
        self.lb_conn_help = _help("")
        f.addRow(self.lb_conn_help)
        h2 = QHBoxLayout()
        self.btn_save, self.btn_load, self.btn_clear = QPushButton("전체 저장"), QPushButton("불러오기"), QPushButton("초기화")
        self.btn_load.setToolTip("녹화 파일을 열어 새로 시작 (여러 개 선택하면 합쳐서 불러옴)")
        self.btn_add = QPushButton("추가로 불러오기")
        self.btn_add.setToolTip("지금 데이터 뒤에 다른 녹화(들)를 이어 붙여 함께 학습")
        for b in (self.btn_save, self.btn_load, self.btn_clear):
            h2.addWidget(b)
        f.addRow(h2)
        f.addRow(self.btn_add)
        self.btn_export = QPushButton("학습 데이터 내보내기 (공유용)")
        self.btn_export.setToolTip("캘리브레이션 구간의 raw 8채널 + 큐 라벨만 잘라 .npz로 저장합니다.\n"
                                   "조원은 '불러오기'로 열어 헤드셋 없이 ERD 분석·학습·전처리 비교를 할 수 있어요.\n"
                                   "캘리브레이션이 끝나면 문서\\BCI_MI\\recordings에 자동 저장됩니다.")
        self.btn_save.setToolTip("연결 후 녹화된 전체 신호 저장 (npz/json/csv)")
        f.addRow(self.btn_export)
        sv.addWidget(g)

        # 2. channels
        g = QGroupBox("② 채널 선택")
        gl = QGridLayout(g)
        self.ch_boxes = []
        for i, n in enumerate(CH_NAMES):
            cb = QCheckBox(n)
            cb.setChecked(i in (1, 3))
            self.ch_boxes.append(cb)
            gl.addWidget(cb, i // 4, i % 4)
        g.setToolTip("C3(오른팔)·C4(왼팔)가 핵심. 8채널 + CSP도 가능 (Fz는 눈 깜빡임이 많음)")
        sv.addWidget(g)

        # 3. preprocessing
        g = QGroupBox("③ 전처리 (순서대로 적용)")
        f = QFormLayout(g)
        self.ck_hp = QCheckBox("고역통과")
        self.ck_hp.setToolTip("Unicorn은 DC 결합이라 큰 오프셋·느린 드리프트가 있어 제거합니다")
        self.ck_hp.setChecked(True)
        self.sp_hp = _dspin(0.5, 0.1, 5, 0.1)
        self.sp_hp.setSuffix(" Hz")
        f.addRow(self.ck_hp, self.sp_hp)
        self.ck_notch = QCheckBox("전원 노치")
        self.ck_notch.setToolTip("한국 전원 60 Hz 잡음 제거")
        self.ck_notch.setChecked(True)
        self.cb_notch = QComboBox()
        self.cb_notch.addItems(["60 Hz", "50 Hz"])
        f.addRow(self.ck_notch, self.cb_notch)
        self.cb_spatial = QComboBox()
        for k, v in SPATIAL_FILTERS.items():
            self.cb_spatial.addItem(v, k)
        self.cb_spatial.setCurrentIndex(1)
        self.cb_spatial.setToolTip("CAR: 모든 채널 공통 성분(후두엽 α, 공통 잡음) 제거.\nCSP를 쓸 때는 '없음'이 보통 충분합니다.")
        f.addRow("공간 필터", self.cb_spatial)
        self.ck_bp = QCheckBox("대역통과")
        self.ck_bp.setToolTip("움직임 준비·실행·상상 시 감소하는 μ(8–13)/β(13–30) 대역만 남김")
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
        self.cb_art.setToolTip("잡음(깜빡임·움직임·전극 튐) 기준. 기준을 넘는 채널은 그 부분만 잘라내고(clip) 학습에 쓰며,\n"
                               "선택한 채널의 과반이 넘는 창만 학습에서 제외합니다.\n"
                               "자동: 이 데이터의 채널별 진폭 상위 N%를 기준으로\n"
                               "고정: 추세를 뺀 진폭 μV 기준\n"
                               "제외 안 함: 자르지도 빼지도 않음")
        self.sp_pct = _dspin(10, 1, 50, 1, 0)
        self.sp_pct.setSuffix(" %")
        self.sp_pct.setToolTip("채널별 진폭 상위 몇 %를 잡음 기준으로 삼을지")
        self.sp_art = _dspin(150, 10, 1000, 10, 0)
        self.sp_art.setSuffix(" μV")
        hb = QHBoxLayout()
        hb.addWidget(self.cb_art, 1)
        hb.addWidget(self.sp_pct)
        hb.addWidget(self.sp_art)
        f.addRow("아티팩트", hb)
        self.cb_art.currentIndexChanged.connect(self._art_mode_changed)
        self._art_mode_changed()
        self.ck_hold = QCheckBox("실시간: 잡음 구간 판정 보류")
        self.ck_hold.setChecked(False)
        self.ck_hold.setToolTip("켜면 아티팩트가 감지된 창은 실시간 판정을 건너뜁니다 (앱 정지·'판정 불가').\n"
                                "끄면 항상 판정하고 막대만 흐리게 표시합니다. 학습 시 아티팩트 제외와는 별개입니다.")
        f.addRow(self.ck_hold)
        sv.addWidget(g)

        # 4-5. features / classifier
        g = QGroupBox("④ 특징 · ⑤ 분류기")
        f = QFormLayout(g)
        self.cb_feat = QComboBox()
        for k, v in FEATURES.items():
            self.cb_feat.addItem(v, k)
        f.addRow("특징", self.cb_feat)
        self.le_bands = QLineEdit("8-13, 13-30")
        f.addRow("세부 대역", self.le_bands)
        self.sp_win = _dspin(2.0, 0.5, 3.0, 0.25, 2)
        f.addRow("분석 창 (s)", self.sp_win)
        self.sp_lam = _dspin(0.1, 0.0, 1.0, 0.05, 2)
        f.addRow("LDA shrinkage λ", self.sp_lam)
        self.cb_target = QComboBox()
        for k, v in TARGETS.items():
            self.cb_target.addItem(v, k)
        self.cb_target.setToolTip("왼손/오른손: 어느 손인지 · 움직임/가만히: 움직였는지 (기준선과 큐 직전 구간을 '가만히'로 사용)")
        f.addRow("분류 대상", self.cb_target)
        sv.addWidget(g)

        # paradigm
        g = QGroupBox("패러다임")
        f = QFormLayout(g)
        self.le_subject = QLineEdit("S01")
        self.le_subject.setToolTip("파일 이름과 메타데이터에 들어갑니다 (예: 조원 이니셜, S01)")
        f.addRow("피험자 ID", self.le_subject)
        self.cb_task = QComboBox()
        self.cb_task.addItems(["실제 움직임", "움직임 상상 (MI)"])
        f.addRow("과제", self.cb_task)
        self.sp_base = _ispin(30, 0, 300)
        self.sp_base.setSuffix(" s")
        self.sp_base.setToolTip("캘리브레이션 시작 전 가만히 있는 기준선 녹화 (label 0). 0이면 생략")
        f.addRow("기준선", self.sp_base)
        self.sp_ntrial = _ispin(10, 4, 100)
        f.addRow("클래스당 trial", self.sp_ntrial)
        self.sp_fix = _dspin(3.0, 1.0, 10, 0.5)
        f.addRow("준비 + (s)", self.sp_fix)
        self.sp_cue = _dspin(6.0, 2.0, 10, 0.5)
        f.addRow("큐 (s)", self.sp_cue)
        hr = QHBoxLayout()
        self.sp_r0, self.sp_r1 = _dspin(3.0, 0.0, 10, 0.5), _dspin(4.0, 0.0, 10, 0.5)
        hr.addWidget(self.sp_r0)
        hr.addWidget(QLabel("–"))
        hr.addWidget(self.sp_r1)
        f.addRow("휴식 (s)", hr)
        self.ck_beep = QCheckBox("큐 소리 (왼손 낮은 음 1번 · 오른손 높은 음 2번 · 끝 짧은 음)")
        self.ck_beep.setChecked(True)
        self.ck_beep.setToolTip("눈을 감고도 진행할 수 있도록 왼손/오른손 큐 소리를 다르게 냅니다")
        f.addRow(self.ck_beep)
        hs = QHBoxLayout()
        for txt, kind in (("◀ 왼손", "left"), ("오른손 ▶", "right"), ("끝", "stop")):
            b = QPushButton(txt)
            b.setToolTip("소리 미리듣기")
            b.clicked.connect(lambda _=False, k=kind: sound.play(k))
            hs.addWidget(b)
        f.addRow("미리듣기", hs)
        sv.addWidget(g)

        # 6. run
        g = QGroupBox("⑥ 실행")
        v = QVBoxLayout(g)
        self.btn_calib = QPushButton("학습 데이터 녹화 (캘리브레이션)")
        self.btn_calib.setObjectName("primary")
        self.btn_train = QPushButton("학습 + 교차검증")
        self.btn_cmp = QPushButton("전처리 방법 비교")
        self.btn_online = QPushButton("실시간 디코딩 (자유)")
        self.btn_test = QPushButton("온라인 테스트 (큐 + 채점)")
        self.btn_stop = QPushButton("중지")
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
        qtitle = QLabel("신호 품질")
        qtitle.setStyleSheet("color:#8b93a7;")
        qrow.addWidget(qtitle)
        self.q_labels = []
        for n in CH_NAMES:
            lb = QLabel(f"{n} –")
            lb.setStyleSheet(self._qstyle(None))
            lb.setToolTip("연결하면 최근 2초 기준으로 1초마다 갱신")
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
        self.lb_stim_sub = QLabel("① 연결 후 학습 데이터를 녹화하세요")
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
        self.cb_stage.addItem("원신호 (창 평균 제거)", "raw")
        self.cb_stage.addItem("고역통과·노치·공간필터 후", "clean")
        self.cb_stage.addItem("최종 (대역통과 후)", "proc")
        self.cb_stage.setCurrentIndex(2)
        self.cb_scale = QComboBox()
        for t, d in (("자동", 0), ("±25 μV", 25), ("±50 μV", 50), ("±100 μV", 100), ("±500 μV", 500)):
            self.cb_scale.addItem(t, d)
        hh.addWidget(QLabel("표시 단계"))
        hh.addWidget(self.cb_stage)
        hh.addWidget(QLabel("범위"))
        hh.addWidget(self.cb_scale)
        hh.addStretch(1)
        wl.addLayout(hh)
        self.sig_view = pg.GraphicsLayoutWidget()
        wl.addWidget(self.sig_view)
        self.tabs.addTab(w, "실시간 신호")

        self.psd_plot = pg.PlotWidget(title="PSD (최근 2초, 표시 단계 기준)")
        self.psd_plot.setLabel("bottom", "Hz")
        self.psd_plot.setLabel("left", "dB (μV²/Hz)")
        self.psd_plot.addLegend()
        self.psd_plot.addItem(pg.LinearRegionItem((8, 13), movable=False, brush=(79, 140, 255, 25)))
        self.tabs.addTab(self.psd_plot, "스펙트럼")

        w = QWidget()
        wl = QVBoxLayout(w)
        hh = QHBoxLayout()
        self.sp_erd_lo, self.sp_erd_hi = _dspin(8, 1, 100, 1), _dspin(13, 2, 120, 1)
        self.btn_erd = QPushButton("분석")
        hh.addWidget(QLabel("ERD 대역"))
        hh.addWidget(self.sp_erd_lo)
        hh.addWidget(QLabel("–"))
        hh.addWidget(self.sp_erd_hi)
        hh.addWidget(QLabel("Hz"))
        hh.addWidget(self.btn_erd)
        hh.addStretch(1)
        wl.addLayout(hh)
        self.erd_view = pg.GraphicsLayoutWidget()
        wl.addWidget(self.erd_view, 1)
        self.lb_erd = _help("왼쪽: 큐 동안 PSD · 오른쪽: 큐 전 1초 대비 파워 변화(ERD%). 기대: 왼팔 → C4↓, 오른팔 → C3↓")
        wl.addWidget(self.lb_erd)
        self.tabs.addTab(w, "ERD · PSD 분석")

        w = QWidget()
        wl = QHBoxLayout(w)
        self.res_text = QTextBrowser()
        self.res_text.setHtml("<span style='color:#8b93a7'>아직 학습 전</span>")
        self.sc_plot = pg.PlotWidget(title="trial별 평균 특징")
        self.sc_plot.addLegend()
        wl.addWidget(self.res_text, 1)
        wl.addWidget(self.sc_plot, 1)
        self.tabs.addTab(w, "학습 결과")

        w = QWidget()
        wl = QVBoxLayout(w)
        hh = QHBoxLayout()
        hh.addWidget(_help("미리 설정한 전처리 조합별 왼손/오른손 5-fold 교차검증. 녹화가 끝나거나 파일을 불러오면 자동 계산. "
                           "행을 더블클릭하면 그 설정이 왼쪽 패널에 적용됩니다."))
        self.btn_cmp2 = QPushButton("다시 계산")
        self.btn_cmp2.setFixedWidth(90)
        hh.addWidget(self.btn_cmp2)
        wl.addLayout(hh)
        self.cmp_table = QTableWidget(0, 5)
        self.cmp_rows = []
        self.cmp_table.setHorizontalHeaderLabels(["조합", "정확도", "창 단위", "trial · 사용 창", "설정"])
        self.cmp_table.horizontalHeader().setStretchLastSection(True)
        self.cmp_table.verticalHeader().setVisible(False)
        self.cmp_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.cmp_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.cmp_table.cellDoubleClicked.connect(self._apply_cmp_row)
        wl.addWidget(self.cmp_table)
        self.tabs.addTab(w, "전처리 비교")

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setStyleSheet("font-family:Consolas,Menlo,monospace;font-size:11px;color:#8b93a7;")
        self._build_apps_tab()
        self.tabs.addTab(self.log_box, "로그")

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
        self.log("오류: " + msg)
        QMessageBox.warning(self, "알림", msg)

    # ================================================================= acquisition
    def _refresh_ports(self):
        self.cb_port.clear()
        try:
            ports = list_serial_ports()
        except Exception as e:  # noqa: BLE001
            ports = []
            self.log(f"포트 목록 오류: {e}")
        for dev, desc in ports:
            self.cb_port.addItem(f"{dev}  {desc}", dev)
        if not ports:
            self.cb_port.addItem("(시리얼 포트 없음)", None)

    def _toggle_connect(self):
        if self.connected():
            self._disconnect()
            return
        if self.cb_src.currentIndex() == 0:
            port = self.cb_port.currentData()
            if not port:
                self._err("Unicorn 포트를 선택하세요. (Bluetooth 페어링 후 ↻)")
                return
            self.source = UnicornSerial(port)
            self.log(f"{port} 연결 시도 · 수집 시작 명령 전송")
        else:
            self.source = Simulator()
            self.log("시뮬레이터 시작: DC·드리프트, 60 Hz, 공통잡음, 후두엽 α, 깜빡임, 스파이크 · 왼팔 → C4 ERD, 오른팔 → C3 ERD")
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
        self.log("연결 해제 (녹화 데이터는 유지)")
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
            self.log("설정 변경: 실시간 디코딩은 학습 당시 설정으로 계속 동작합니다. 바뀐 설정을 쓰려면 다시 학습하세요.")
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
            txt += f" · 배터리 {s.battery}%"
        if s is not None and s.lost:
            txt += f" · 손실 {s.lost}"
        ok = self.rate_count > 0.8 * FS
        self.lb_status["rate"].setText(txt)
        self.lb_status["rate"].setStyleSheet(
            f"background:{'#12382a' if ok else '#262b36'};border-radius:9px;padding:3px 10px;color:{'#3ecf8e' if ok else '#8b93a7'};")
        self.rate_count = 0
        self.lb_status["dur"].setText(f"녹화 {self.rec.duration:.0f} s")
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
                          f"8–30 Hz rms {m.rms:.1f} μV · 전원 잡음 {m.line:.0f} μV (채널 중앙값의 {m.line_rel:.1f}배) · 40 Hz 이하 최대 진폭 {m.peak:.0f} μV")
        sel = [m for m in q if m.ch in self.cfg().chans]
        bad = [m.name for m in sel if m.level == BAD]
        warn = [m.name for m in sel if m.level == WARN]
        if bad:
            self.lb_q_hint.setText(f"⚠ {', '.join(bad)} 접촉 불량")
            self.lb_q_hint.setToolTip("전극·기준(귀 뒤)·접지 전극 접촉을 확인하세요. 이 상태로는 녹화를 권하지 않습니다.")
            self.lb_q_hint.setStyleSheet("color:#ff6b6b;font-size:11.5px;")
        elif warn:
            self.lb_q_hint.setText(f"{', '.join(warn)} 주의")
            self.lb_q_hint.setToolTip("잠시 기다리거나 전극을 살짝 눌러 보세요")
            self.lb_q_hint.setStyleSheet("color:#f5b942;font-size:11.5px;")
        else:
            self.lb_q_hint.setText("양호 — 녹화 가능")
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
            self.lb_prob.setText("⚠ 잡음 구간 — 판정 보류")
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
                             + ("   · 잡음 구간" if w.art else ""))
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
            verb = "움직여" if self.cb_task.currentIndex() == 0 else "상상해"
            self._stim("◎", f"왼손/오른손을 자유롭게 {verb} 보세요" if self.model.cfg.target == "lr"
                       else f"움직이거나 가만히 있어 보세요 ({verb})")
        self._update_ui()

    # ================================================================= paradigm (generator + QTimer)
    def _start_paradigm(self, kind: str):
        n_per = self.sp_ntrial.value() if kind == "calib" else max(5, round(self.sp_ntrial.value() / 2))
        seq = [0] * n_per + [1] * n_per
        random.shuffle(seq)
        self.mode = kind
        self.test_res = []
        self._para = self._paradigm(kind, seq)
        self.log(f"{'캘리브레이션' if kind == 'calib' else '온라인 테스트'} 시작: {len(seq)} trials")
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
        self._stim("·", "중지됨")
        self.mode = "idle"
        self._update_ui()

    def _paradigm(self, kind, seq):
        verb = "움직이세요 (주먹 쥐었다 펴기 반복)" if self.cb_task.currentIndex() == 0 else "움직임을 상상하세요"
        dur = self.sp_cue.value()
        base = self.sp_base.value() if kind == "calib" else 0
        if base > 0:                                   # baseline: label 0 (rest)
            self._set_cue("rest")
            onset = self.rec.n
            steps = int(base)
            for k in range(steps):
                self.lb_prog.setText(f"기준선 {steps - k}s")
                self._stim("+", "기준선 — 화면 중앙 + 를 보며 편하게 가만히 있으세요")
                yield 1000
            self.rec.add_trial(onset, REST, float(steps))
            if self.ck_beep.isChecked():
                sound.play("stop")
            self.log(f"기준선 {steps}s 녹화 (label 0)")
        for i, lab in enumerate(seq):
            self.lb_prog.setText(f"{i + 1} / {len(seq)}")
            self._stim("+", "준비 — 화면 중앙을 보고 몸을 이완하세요")
            self._set_cue("rest")
            yield self.sp_fix.value() * 1000
            onset = self.rec.n
            move_test = kind == "test" and self.model is not None and self.model.cfg.target == "move"
            hand = random.randint(0, 1) if move_test else lab          # move test: lab = 1 move / 0 rest
            if move_test and lab == 0:
                self._stim("●", "가만히 있으세요", "#c9cdd8")
                if self.ck_beep.isChecked():
                    sound.play("rest")
                self._set_cue("rest")
            else:
                self._stim("→" if hand else "←", f"{'오른손' if hand else '왼손'}을 {verb}", C_RIGHT if hand else C_LEFT)
                if self.ck_beep.isChecked():
                    sound.play("right" if hand else "left")
                self._set_cue("R" if hand else "L")
            if kind == "test":
                self.test_trial = {"label": lab, "onset": onset, "dec": []}
                self.prob_ema = 0.5
            yield dur * 1000
            if self.ck_beep.isChecked():
                sound.play("stop")
            sub = "휴식"
            if kind == "calib":
                self.rec.add_trial(onset, RIGHT if lab else LEFT, dur)
            else:
                T, self.test_trial = self.test_trial, None
                if T and T["dec"]:
                    pred = int(np.mean(T["dec"]) > 0)
                    ok = pred == T["label"]
                    self.test_res.append(ok)
                    sub = ("✓ 맞음" if ok else "✗ 틀림") + " — 휴식"
                    c0, c1 = self.model.cfg.classes
                    self.log(f"test {i + 1}: 정답 {c1 if lab else c0} / 예측 {c1 if pred else c0} "
                             f"(누적 {np.mean(self.test_res) * 100:.0f}%)")
                else:                                     # all windows withheld (hold on) or decoder not ready
                    sub = "판정 불가 (잡음) — 휴식" if self.ck_hold.isChecked() else "휴식"
            self._set_cue("rest")
            self._stim("", sub)
            self._update_ui()
            r0, r1 = self.sp_r0.value(), max(self.sp_r0.value(), self.sp_r1.value())
            yield random.uniform(r0, r1) * 1000
        self.lb_prog.setText("")
        if kind == "test" and self.test_res:
            from ..model import chance_level
            acc = float(np.mean(self.test_res))
            self._stim(f"{acc * 100:.0f}%", f"온라인 정확도 ({len(self.test_res)} trials · 우연 수준 {chance_level(len(self.test_res)) * 100:.0f}%)")
            self.log(f"온라인 테스트 종료: {acc * 100:.1f}%")
        else:
            self._stim("·", "녹화 완료 — ERD 분석 또는 학습을 진행하세요" if kind == "calib" else "")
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
            self._err(f"학습 실패: {e}")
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
        art_txt = f", 기준 {cv.art_thr:.0f} μV" if np.isfinite(cv.art_thr) else ""
        rows = "".join(f"<tr><td>{n}</td><td style='color:{C_LEFT}'>{a:.2f}</td><td style='color:{C_RIGHT}'>{b:.2f}</td><td>{w:.2f}</td></tr>"
                       for n, a, b, w in zip(names, mL, mR, coef))
        self.res_text.setHtml(f"""
          <p style='color:#8b93a7'>{cfg.describe()}</p>
          <p>사용 trial: {c0} {cv.n_left} / {c1} {cv.n_right} <span style='color:#8b93a7'>(전체 {cv.n_total})</span></p>
          <p>학습에 쓴 창 <b style='font-size:18px;color:{"#3ecf8e" if cv.art_frac < 0.25 else "#f5b942"}'>{(1 - cv.art_frac) * 100:.0f}%</b>
             <span style='color:#8b93a7'>(채널 과반 잡음으로 제외 {cv.art_frac * 100:.0f}% · 일부 채널 잘라내고 사용 {cv.clip_frac * 100:.0f}%{art_txt})</span></p>
          <p>CV 정확도 <b style='font-size:24px;color:{col}'>{cv.acc * 100:.1f}%</b> &nbsp; 창 단위 {cv.win_acc * 100:.1f}%
             <span style='color:#8b93a7'>(실시간 판정에 가까운 값)</span></p>
          <p>우연 수준: {cv.chance * 100:.1f}% 이상이어야 유의 (p&lt;.05, n={cv.n_used})</p>
          <p>혼동행렬: 실제 {c0} → {c0} {cv.cm[0, 0]} · {c1} {cv.cm[0, 1]} &nbsp;|&nbsp; 실제 {c1} → {c0} {cv.cm[1, 0]} · {c1} {cv.cm[1, 1]}</p>
          <table cellpadding='4'><tr style='color:#8b93a7'><td>특징</td><td>{c0} 평균</td><td>{c1} 평균</td><td>LDA 가중치(z)</td></tr>{rows}</table>""")
        a, b = (0, len(cfg.bands)) if cfg.feature in ("bandpower", "relpower") and len(cfg.chans) >= 2 else (0, len(names) - 1)
        self.sc_plot.clear()
        self.sc_plot.addLegend()
        for lab, color, nm in ((0, C_LEFT, c0), (1, C_RIGHT, c1)):
            pts = np.array([x for l, x in X if l == lab])
            self.sc_plot.plot(pts[:, a], pts[:, b], pen=None, symbol="o", symbolBrush=color, symbolPen=None, symbolSize=8, name=nm)
        self.sc_plot.setLabel("bottom", names[a])
        self.sc_plot.setLabel("left", names[b])
        self.tabs.setCurrentIndex(3)
        self.log(f"학습: {cfg.describe()} → CV {cv.acc * 100:.1f}% (창 {cv.win_acc * 100:.1f}%), {time.time() - t0:.1f}s")
        self._update_ui()

    def _compare(self, auto: bool = False):
        if len(self.rec.task_trials) < 6:
            if not auto:
                self._err("왼손/오른손 trial이 6개 이상 필요합니다")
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
            it.setToolTip(f"우연 수준 {r.chance * 100:.0f}% 이상이면 초록 (p<.05)")
            t.setItem(i, 1, it)
            t.setItem(i, 2, QTableWidgetItem(f"{r.win_acc * 100:.1f}%"))
            it = QTableWidgetItem(f"{r.n_used} · {(1 - r.art_frac) * 100:.0f}%")
            it.setToolTip(f"사용 trial {r.n_used}개, 학습에 쓴 창 {(1 - r.art_frac) * 100:.0f}% (잘라냄 {r.clip_frac * 100:.0f}%)"
                          + (f" (기준 {r.art_thr:.0f} μV)" if np.isfinite(r.art_thr) else ""))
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
            self.log(f"전처리 비교 완료 ({len(rows)}개) — 최고 {best * 100:.1f}%: {bn} (우연 수준 {ok_rows[0].chance * 100:.0f}%)")

    def _apply_cmp_row(self, row: int, _col: int = 0):
        if row >= len(self.cmp_rows):
            return
        name, cfg, _ = self.cmp_rows[row]
        self._apply_cfg(cfg)
        self.log(f"설정 적용: {name} → '학습 + 교차검증'으로 모델을 만드세요")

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
            self._err("먼저 학습 데이터를 녹화하세요")
            return
        cfg = self.cfg()
        try:
            cfg.validate()
            res, excl = erd_analysis(self.rec, cfg, (self.sp_erd_lo.value(), self.sp_erd_hi.value()))
        except Exception as e:  # noqa: BLE001
            self._err(f"ERD 분석 실패: {e}")
            return
        v = self.erd_view
        v.clear()
        for k, r in enumerate(res):
            p1 = v.addPlot(row=k, col=0, title=f"{CH_NAMES[r.ch]} · 큐 동안 PSD")
            p1.addLegend(offset=(-10, 5))
            p1.addItem(pg.LinearRegionItem((self.sp_erd_lo.value(), self.sp_erd_hi.value()), movable=False, brush=(79, 140, 255, 25)))
            p2 = v.addPlot(row=k, col=1, title=f"{CH_NAMES[r.ch]} · {self.sp_erd_lo.value():g}–{self.sp_erd_hi.value():g} Hz ERD %")
            p2.addLegend(offset=(-10, 5))
            p2.addLine(x=0, pen=pg.mkPen("#3a4252", style=Qt.DashLine))
            p2.addLine(x=min(t.dur for t in self.rec.task_trials), pen=pg.mkPen("#3a4252", style=Qt.DashLine))
            p2.addLine(y=0, pen=pg.mkPen("#3a4252", style=Qt.DashLine))
            for lab, color, nm in ((0, C_LEFT, "왼팔"), (1, C_RIGHT, "오른팔")):
                if lab in r.psd:
                    sel = (r.freqs >= 2) & (r.freqs <= 40)
                    p1.plot(r.freqs[sel], 10 * np.log10(r.psd[lab][sel] + 1e-12), pen=pg.mkPen(color, width=1.5), name=f"{nm} (n={r.n[lab]})")
                if lab in r.erd:
                    p2.plot(r.t, r.erd[lab], pen=pg.mkPen(color, width=1.5), name=nm)
            p1.setLabel("bottom", "Hz")
            p2.setLabel("bottom", "큐 기준 시간 (s)")
        self.lb_erd.setText(f"현재 전처리(고역통과·노치·공간필터) 적용 후 계산. 음수 = ERD(파워 감소). "
                            f"trial 평균 파워를 큐 전 1초 기준선과 비교.{f' 아티팩트로 {excl} trial 제외.' if excl else ''}")
        self.tabs.setCurrentIndex(2)
        self.log(f"ERD 분석: {self.sp_erd_lo.value():g}–{self.sp_erd_hi.value():g} Hz")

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
        path, _ = QFileDialog.getSaveFileName(self, "전체 녹화 저장",
                                              str(self.data_dir() / f"full_{self._subject()}_{time.strftime('%Y%m%d_%H%M%S')}.npz"),
                                              "NumPy (*.npz);;JSON (*.json);;CSV (*.csv)")
        if not path:
            return
        self.rec.meta.update(self._session_meta())
        self.rec.save(path)
        self.log(f"저장: {path} ({self.rec.duration:.0f} s, {len(self.rec.trials)} trials)")

    def _export(self, auto: bool):
        """Calibration segment only (raw 8 ch + cues) -> shareable .npz."""
        if not self.rec.trials:
            if not auto:
                self._err("내보낼 학습 데이터(trial)가 없습니다. 먼저 캘리브레이션을 녹화하세요.")
            return
        seg = self.rec.calibration_segment()
        seg.meta.update(self._session_meta())
        nL, nR = seg.class_counts()
        name = f"mi_{self._subject()}_{time.strftime('%Y%m%d_%H%M')}_{nL}L{nR}R.npz"
        if auto:
            path = str(self.data_dir() / name)
        else:
            path, _ = QFileDialog.getSaveFileName(self, "학습 데이터 내보내기", str(self.data_dir() / name),
                                                  "NumPy (*.npz);;JSON (*.json);;CSV (*.csv)")
            if not path:
                return
        try:
            seg.save(path)
        except Exception as e:  # noqa: BLE001
            self._err(f"저장 실패: {e}")
            return
        size = Path(path).stat().st_size / 1e6
        self.log(f"{'자동 ' if auto else ''}내보내기: {path} ({seg.duration:.0f} s, L{nL}/R{nR}, {size:.1f} MB)")
        if not auto:
            QMessageBox.information(self, "내보내기 완료", f"{path}\n\n{seg.duration:.0f} s · L{nL}/R{nR} · {size:.1f} MB\n"
                                    "이 파일을 조원에게 공유하면 '불러오기'로 열 수 있습니다.")

    def _load(self, add: bool = False):
        paths, _ = QFileDialog.getOpenFileNames(self, "녹화 추가로 불러오기" if add else "녹화 불러오기",
                                                str(self.data_dir()), "Recording (*.npz *.json)")
        if not paths:
            return
        if self.connected():
            self._disconnect()
        try:
            recs = [Recording.load(p, default_dur=self.sp_cue.value()) for p in paths]
        except Exception as e:  # noqa: BLE001
            self._err(f"불러오기 실패: {e}")
            return
        if add and self.rec.n:
            for r in recs:
                self.rec.extend(r)
            self.rec.uid = next(_rec_uid)
        else:
            self.rec = recs[0]
            for r in recs[1:]:
                self.rec.extend(r)
        path = paths[0] if len(paths) == 1 else f"{len(paths)}개 파일"
        offline_cache.clear()
        self.model = None
        self.online = None
        self._rebuild_disp()
        meta = self.rec.meta
        who = f" · 피험자 {meta['subject']}" if meta.get("subject") else ""
        task = f" · {meta['task']}" if meta.get("task") else ""
        nL, nR = self.rec.class_counts()
        self.log(f"{'추가로 ' if add else ''}불러옴: {Path(path).name} · 합계 {self.rec.duration:.0f} s, L{nL}/R{nR}{who}{task}")
        if len(paths) > 1 or add:
            self.log("참고: 다른 세션을 합치면 데이터는 늘지만 헤드셋 착용 상태가 달라 정확도가 오히려 떨어질 수도 있어요.")
        QTimer.singleShot(200, lambda: self._compare(auto=True))
        self._update_ui()

    def _clear(self):
        if QMessageBox.question(self, "초기화", "녹화된 신호·trial·모델을 모두 지울까요?") != QMessageBox.Yes:
            return
        self.rec = Recording()
        offline_cache.clear()
        self.model = None
        self.online = None
        self._rebuild_disp()
        self.log("녹화 초기화")
        self._update_ui()

    # ================================================================= state
    def _update_ui(self, *_):
        conn, busy = self.connected(), self.mode != "idle"
        is_serial = self.cb_src.currentIndex() == 0
        self.form_input.setRowVisible(self.row_port, is_serial)
        self.lb_conn_help.setText(
            "'보내는' COM 포트 선택 · Unicorn Suite는 종료" if is_serial else "헤드셋 없이 연습용 합성 신호")
        self.lb_conn_help.setToolTip("Windows Bluetooth 설정에서 Unicorn을 페어링하면 COM 포트가 2개 생깁니다.\n"
                                     "3초 안에 데이터가 없으면 다른 포트를 고르세요." if is_serial else "")
        self.cb_src.setEnabled(not conn)
        self.btn_conn.setText("연결 해제" if conn else "연결 · 녹화 시작")
        self.btn_conn.setEnabled(not busy or self.mode == "online")
        nL, nR = self.rec.class_counts()
        enough = len(self.rec.task_trials) >= 6
        self.btn_calib.setEnabled(conn and not busy)
        self.btn_train.setEnabled(not busy and enough)
        self.btn_cmp.setEnabled(not busy and enough)
        self.btn_online.setEnabled(conn and self.model is not None and (not busy or self.mode == "online"))
        self.btn_online.setText("실시간 디코딩 끄기" if self.mode == "online" else "실시간 디코딩 (자유)")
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
        st["conn"].setText({None: "연결 안 됨", "sim": "시뮬레이터", "unicorn": "Unicorn 연결됨"}[kind])
        rest = self.rec.rest_seconds
        st["trials"].setText(f"trials L{nL} / R{nR}" + (f" · 기준선 {rest:.0f}s" if rest else ""))
        st["model"].setText(f"모델 ✓ CV {self.model.cv.acc * 100:.0f}%" if self.model else "모델 없음")
        st["dur"].setText(f"녹화 {self.rec.duration:.0f} s")

    def closeEvent(self, ev):
        if self.source is not None:
            self.source.stop()
        super().closeEvent(ev)


UI_FONTS = ["Malgun Gothic", "맑은 고딕", "Dotum", "돋움", "Apple SD Gothic Neo", "Noto Sans CJK KR"]


def apply_font(app):
    """Korean UI font: 맑은 고딕 -> 돋움 -> platform fallbacks (instead of Qt's default 굴림)."""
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
    app = QApplication(sys.argv)
    apply_font(app)
    app.setStyleSheet(STYLE)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
