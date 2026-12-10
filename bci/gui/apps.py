"""BCI applications driven by the decoder output.

Every app gets `feed(p)` about 10 times per second:
    p = P(class 1) in [0, 1]  (left/right: P(right) · move/rest: P(movement)),
    or None when the decision is withheld (artifact / not ready).

Apps
    Cursor1D   : move a cursor left/right into a target (left/right decoder)
    Pong       : keep the ball in play with a paddle (left/right decoder)
    LampSwitch : turn a lamp on/off by moving (movement/rest decoder)
"""
from __future__ import annotations

import math
import random
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

from . import sound

C_LEFT, C_RIGHT, C_OK, C_BAD, C_MUT = "#4f8cff", "#ff7a59", "#3ecf8e", "#ff6b6b", "#8b93a7"


class AppBase(QWidget):
    name = "app"
    target = "lr"                 # which decoder the app expects

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(260)
        self.p = 0.5
        self.valid = False
        self.running = False
        self.gain = 0.6           # units / s at full confidence
        self.dead = 0.1           # |2p-1| below this -> no motion
        self.sounds = True
        self._last = time.perf_counter()
        self.timer = QTimer(self, interval=33, timeout=self._tick)

    # ---- control
    def start(self):
        self.reset()
        self.running = True
        self._last = time.perf_counter()
        self.timer.start()

    def stop(self):
        self.running = False
        self.timer.stop()
        self.update()

    def reset(self):
        pass

    def feed(self, p):
        self.valid = p is not None
        if p is not None:
            self.p = float(p)

    def command(self) -> float:
        """Signed command in [-1, 1] after the dead zone (0 when no valid decision)."""
        if not self.valid:
            return 0.0
        c = 2 * self.p - 1
        if abs(c) < self.dead:
            return 0.0
        return math.copysign((abs(c) - self.dead) / (1 - self.dead), c)

    def _tick(self):
        now = time.perf_counter()
        dt, self._last = min(0.1, now - self._last), now
        self.step(dt)
        self.update()

    def step(self, dt):
        pass

    def stats(self) -> str:
        return ""

    # ---- drawing helpers
    def _bg(self, g):
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor("#0a0c10"))

    def _text(self, g, x, y, s, color=C_MUT, size=11, bold=False):
        f = QFont()
        f.setPointSize(size)
        f.setBold(bold)
        g.setFont(f)
        g.setPen(QColor(color))
        g.drawText(QPointF(x, y), s)

    def _input_bar(self, g, y, left="← Left", right="Right →"):
        w = self.width()
        x0, x1 = 20, w - 20
        g.setPen(Qt.NoPen)
        g.setBrush(QColor("#161920"))
        g.drawRoundedRect(QRectF(x0, y, x1 - x0, 10), 5, 5)
        if self.valid:
            mid = (x0 + x1) / 2
            x = x0 + (x1 - x0) * self.p
            g.setBrush(QColor(C_LEFT if self.p < 0.5 else C_RIGHT))
            g.drawRoundedRect(QRectF(min(mid, x), y, abs(x - mid), 10), 5, 5)
        g.setPen(QColor("#3a4050"))
        g.drawLine(int((x0 + x1) / 2), int(y - 3), int((x0 + x1) / 2), int(y + 13))
        self._text(g, x0, y + 28, left)
        self._text(g, x1 - 70, y + 28, right)
        if not self.valid and self.running:
            self._text(g, (x0 + x1) / 2 - 40, y + 28, "no decision", C_BAD)


class Cursor1D(AppBase):
    name = "1D cursor"
    TIMEOUT = 20.0

    def __init__(self):
        super().__init__()
        self.reset()                 # counters exist before the first paint

    def reset(self):
        self.hits = self.misses = self.timeouts = 0
        self.times = []
        self._new_trial()

    def _new_trial(self):
        self.x = 0.0
        self.goal = random.choice((-1, 1))
        self.t0 = time.perf_counter()
        self.pause_until = time.perf_counter() + 1.0
        self.result = None
        if self.sounds and self.running:
            sound.play("right" if self.goal > 0 else "left")

    def step(self, dt):
        now = time.perf_counter()
        if now < self.pause_until:
            if self.result is not None and now >= self.pause_until - 0.01:
                pass
            return
        if self.result is not None:
            self._new_trial()
            return
        self.x = max(-1.0, min(1.0, self.x + self.gain * self.command() * dt))
        if abs(self.x) >= 0.8:
            if (self.x > 0) == (self.goal > 0):
                self.hits += 1
                self.times.append(now - self.t0)
                self.result = "hit"
            else:
                self.misses += 1
                self.result = "miss"
        elif now - self.t0 > self.TIMEOUT:
            self.timeouts += 1
            self.result = "timeout"
        if self.result:
            self.pause_until = now + 1.5
            if self.sounds:
                sound.play("stop")

    def stats(self):
        n = self.hits + self.misses + self.timeouts
        acc = f"{100 * self.hits / n:.0f}%" if n else "–"
        t = f"{sum(self.times) / len(self.times):.1f}s" if self.times else "–"
        return f"hits {self.hits} · wrong side {self.misses} · timeouts {self.timeouts} · success {acc} · mean time {t}"

    def paintEvent(self, _):
        g = QPainter(self)
        self._bg(g)
        w, h = self.width(), self.height()
        x0, x1, yc = 40, w - 40, h * 0.42
        X = lambda v: x0 + (x1 - x0) * (v + 1) / 2   # noqa: E731
        g.setPen(Qt.NoPen)
        g.setBrush(QColor("#161920"))
        g.drawRoundedRect(QRectF(x0, yc - 22, x1 - x0, 44), 10, 10)
        if self.running:
            gx0, gx1 = (X(0.8), X(1.0)) if self.goal > 0 else (X(-1.0), X(-0.8))
            col = QColor(C_RIGHT if self.goal > 0 else C_LEFT)
            col.setAlpha(110)
            g.setBrush(col)
            g.drawRoundedRect(QRectF(gx0, yc - 22, gx1 - gx0, 44), 10, 10)
            color = {"hit": C_OK, "miss": C_BAD, "timeout": C_MUT}.get(self.result, "#e7e9ef")
            g.setBrush(QColor(color))
            g.drawEllipse(QPointF(X(self.x), yc), 16, 16)
            msg = {"hit": "Hit!", "miss": "Wrong side", "timeout": "Time out"}.get(self.result)
            if msg:
                self._text(g, w / 2 - 30, yc - 40, msg, color, 16, True)
            elif time.perf_counter() < self.pause_until:
                self._text(g, w / 2 - 70, yc - 40, f"Target: {'right →' if self.goal > 0 else '← left'}", C_MUT, 13)
        else:
            self._text(g, w / 2 - 110, yc + 6, "Press ▶ Start", C_MUT, 14)
        self._input_bar(g, h * 0.70)
        self._text(g, 20, h - 12, self.stats() if self.running or self.hits + self.misses else "", "#c9cdd8")


class Pong(AppBase):
    name = "Pong paddle"

    def __init__(self):
        super().__init__()
        self.speed = 0.28        # court heights / s
        self.paddle_w = 0.24
        self.reset()

    def reset(self):
        self.hits = self.misses = 0
        self.px = 0.5
        self._serve()

    def _serve(self):
        self.bx, self.by = random.uniform(0.3, 0.7), 0.1
        ang = random.uniform(-0.6, 0.6)
        self.vx, self.vy = self.speed * math.sin(ang), self.speed * math.cos(ang)
        self.wait = time.perf_counter() + 1.0

    def step(self, dt):
        self.px = max(self.paddle_w / 2, min(1 - self.paddle_w / 2, self.px + 0.5 * self.gain * self.command() * dt))
        if time.perf_counter() < self.wait:
            return
        self.bx += self.vx * dt
        self.by += self.vy * dt
        if self.bx < 0.02 or self.bx > 0.98:
            self.vx = -self.vx
            self.bx = min(max(self.bx, 0.02), 0.98)
        if self.by < 0.04:
            self.vy = abs(self.vy)
        if self.by >= 0.9 and self.vy > 0:
            if abs(self.bx - self.px) <= self.paddle_w / 2 + 0.02:
                self.hits += 1
                off = (self.bx - self.px) / (self.paddle_w / 2)
                ang = max(-1.0, min(1.0, off)) * 0.9
                self.vx, self.vy = self.speed * math.sin(ang), -self.speed * math.cos(ang)
                if self.sounds:
                    sound.play("stop")
            elif self.by > 1.0:
                self.misses += 1
                self._serve()

    def stats(self):
        n = self.hits + self.misses
        return f"returned {self.hits} · missed {self.misses}" + (f" · {100 * self.hits / n:.0f}%" if n else "")

    def paintEvent(self, _):
        g = QPainter(self)
        self._bg(g)
        w, h = self.width(), self.height() - 60
        court = QRectF(20, 10, w - 40, h - 10)
        g.setPen(QPen(QColor("#262b36"), 2))
        g.setBrush(QColor("#0e1118"))
        g.drawRect(court)
        X = lambda v: court.left() + court.width() * v      # noqa: E731
        Y = lambda v: court.top() + court.height() * v      # noqa: E731
        if self.running:
            g.setPen(Qt.NoPen)
            g.setBrush(QColor("#e7e9ef"))
            g.drawEllipse(QPointF(X(self.bx), Y(min(self.by, 1.0))), 8, 8)
            g.setBrush(QColor(C_LEFT if self.command() < 0 else C_RIGHT if self.command() > 0 else "#c9cdd8"))
            g.drawRoundedRect(QRectF(X(self.px - self.paddle_w / 2), Y(0.92), court.width() * self.paddle_w, 10), 4, 4)
        else:
            self._text(g, w / 2 - 110, h / 2, "Press ▶ Start", C_MUT, 14)
        self._input_bar(g, h + 8)
        self._text(g, w - 260, 30, self.stats() if self.running else "", "#c9cdd8", 12)


class LampSwitch(AppBase):
    name = "Lamp switch"
    target = "move"

    def __init__(self):
        super().__init__()
        self.mode = "toggle"     # toggle: sustained movement flips the lamp · hold: lamp on while moving
        self.threshold = 0.65
        self.dwell = 1.5
        self.refractory = 3.0
        self.reset()

    def reset(self):
        self.on = False
        self.acc = 0.0
        self.toggles = 0
        self.block_until = 0.0
        self.history = []

    def step(self, dt):
        now = time.perf_counter()
        active = self.valid and self.p >= self.threshold
        if self.mode == "hold":
            if active != self.on:
                self.on = active
                self.toggles += 1
            return
        if now < self.block_until:
            self.acc = 0.0
            return
        self.acc = min(self.dwell, self.acc + dt) if active else max(0.0, self.acc - 2 * dt)
        if self.acc >= self.dwell:
            self.on = not self.on
            self.toggles += 1
            self.acc = 0.0
            self.block_until = now + self.refractory
            if self.sounds:
                sound.play("right" if self.on else "left")

    def stats(self):
        return f"toggles {self.toggles} · {'on' if self.on else 'off'} · mode {'toggle on movement' if self.mode == 'toggle' else 'on while moving'}"

    def paintEvent(self, _):
        g = QPainter(self)
        self._bg(g)
        w, h = self.width(), self.height()
        c = QPointF(w / 2, h * 0.38)
        r = min(w, h) * 0.17
        if self.running and self.on:
            grad = QRadialGradient(c, r * 2.6)
            grad.setColorAt(0, QColor(255, 220, 120, 200))
            grad.setColorAt(1, QColor(255, 200, 80, 0))
            g.setPen(Qt.NoPen)
            g.setBrush(grad)
            g.drawEllipse(c, r * 2.6, r * 2.6)
        g.setPen(QPen(QColor("#3a4050"), 3))
        g.setBrush(QColor("#ffd66b") if (self.running and self.on) else QColor("#22262f"))
        g.drawEllipse(c, r, r)
        g.setBrush(QColor("#5a6070"))
        g.drawRect(QRectF(c.x() - r * 0.35, c.y() + r * 0.95, r * 0.7, r * 0.45))
        if self.running and self.mode == "toggle":
            g.setPen(QPen(QColor(C_RIGHT), 5))
            g.setBrush(Qt.NoBrush)
            g.drawArc(QRectF(c.x() - r - 14, c.y() - r - 14, 2 * r + 28, 2 * r + 28), 90 * 16,
                      -int(360 * 16 * self.acc / self.dwell))
            if time.perf_counter() < self.block_until:
                self._text(g, w / 2 - 40, c.y() + r * 1.9, "wait", C_MUT)
        if not self.running:
            self._text(g, w / 2 - 110, h * 0.75, "Press ▶ Start", C_MUT, 14)
        self._input_bar(g, h * 0.78, "Rest", "Movement →")
        # threshold marker
        x = 20 + (w - 40) * self.threshold
        g.setPen(QPen(QColor("#ffd66b"), 2))
        g.drawLine(int(x), int(h * 0.78 - 6), int(x), int(h * 0.78 + 16))
        self._text(g, 20, h - 10, self.stats() if self.running else "", "#c9cdd8")


APPS = [Cursor1D, Pong, LampSwitch]
