# -*- coding: utf-8 -*-
"""2 秒片段时间轴（剪映风格）：单游标分界 + 左右半区点击播放。

- 游标把一个 2 秒片段分成左右两段；
- 拖动游标/箭头按 0.1 s 吸附（Shift 逐帧），滚轮 ±0.1 s；
- 点击左/右半区发出 playSideRequested(-1/+1)，由外部播放对应段；
- 本控件只负责显示与交互，不持有播放器。
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

MARGIN = 10
TRACK_Y = 30
TRACK_H = 12
HANDLE_W = 10
HIT = 10          # 手柄命中半径（px）

LEFT_FILL = QColor("#dbeafe")
RIGHT_FILL = QColor("#ffedd5")
TRACK_BORDER = QColor("#cbd5e1")
TICK = QColor("#b6c2d2")
LABEL = QColor("#6b7785")
HANDLE_BORDER = QColor("#2f7cf6")
ACCENT = QColor("#2f7cf6")
WARN = QColor("#f59e0b")


class TimelineBar(QWidget):
    splitChanged = Signal(int)        # 游标帧号
    playSideRequested = Signal(int)   # -1=左半区，+1=右半区
    dragStarted = Signal()
    dragFinished = Signal()
    userEdited = Signal()             # 用户主动改游标（拖/滚轮/步进）

    def __init__(self, parent=None):
        super().__init__(parent)
        self.n_frames = 120
        self.fps = 60.0
        self.split = 60
        self.active_side = 0
        self._drag = False
        self._press_side = 0
        self._hover_side = 0
        self.setMinimumHeight(72)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)

    # ------------------------------------------------------------- API
    def set_clip(self, n_frames, fps):
        self.n_frames = max(1, int(n_frames or 1))
        try:
            self.fps = float(fps) if fps and fps > 1 else 60.0
        except Exception:
            self.fps = 60.0
        self.split = self._clamp(self.split)
        self.update()

    def set_split(self, frame, emit=False):
        f = self._clamp(frame)
        if f == self.split:
            self.update()
            return
        self.split = f
        self.update()
        if emit:
            self.splitChanged.emit(f)

    def split_frame(self):
        return int(self.split)

    def set_active_side(self, side):
        self.active_side = int(side)
        self.update()

    def step(self, delta, fine=False):
        self.userEdited.emit()
        one = max(1, int(round(self.fps * 0.1)))
        sign = 1 if delta >= 0 else -1
        if fine:
            new = self.split + sign
        else:
            base = int(round(float(self.split) / one)) * one
            new = base + sign * one
        self.set_split(new, emit=True)

    # ------------------------------------------------------------- 坐标
    def _clamp(self, f):
        try:
            f = int(f)
        except Exception:
            return 0
        return max(0, min(self.n_frames - 1, f))

    def _track(self):
        w = max(1, self.width())
        return QRectF(MARGIN, TRACK_Y, max(1, w - 2 * MARGIN), TRACK_H)

    def _x_of(self, frame):
        t = self._track()
        span = max(1, self.n_frames - 1)
        return t.left() + (float(frame) / span) * t.width()

    def _handle_x(self):
        return self._x_of(self.split)

    def _frame_from_x(self, x):
        t = self._track()
        ratio = (float(x) - t.left()) / max(1.0, t.width())
        ratio = max(0.0, min(1.0, ratio))
        return int(round(ratio * max(1, self.n_frames - 1)))

    def _step_frames(self):
        return max(1, int(round(self.fps * 0.1)))

    def _snap(self, f, fine=False):
        if fine:
            return self._clamp(f)
        s = self._step_frames()
        return self._clamp(int(round(float(f) / s)) * s)

    def _set_from_x(self, x, fine=False):
        f = self._snap(self._frame_from_x(x), fine)
        self.set_split(f, emit=True)

    # ------------------------------------------------------------- 绘制
    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t = self._track()
        hx = self._handle_x()

        # 轨道左右两半
        path = QPainterPath()
        path.addRoundedRect(t, 6, 6)
        p.save()
        p.setClipPath(path)
        p.fillRect(QRectF(t.left(), t.top(), max(0.0, hx - t.left()), t.height()), LEFT_FILL)
        p.fillRect(QRectF(hx, t.top(), max(0.0, t.right() - hx), t.height()), RIGHT_FILL)
        if self._hover_side:
            p.fillRect(QRectF(t.left() if self._hover_side < 0 else hx, t.top(),
                              (hx - t.left()) if self._hover_side < 0 else (t.right() - hx),
                              t.height()), QColor(0, 0, 0, 12))
        p.restore()
        p.setPen(QPen(TRACK_BORDER, 1))
        p.drawPath(path)

        # 刻度与标签
        p.setFont(QFont(self.font().family(), 8))
        step = self._step_frames()
        major_every = step * 5
        n = self.n_frames
        f = 0
        while f < n:
            x = self._x_of(f)
            major = (f % major_every == 0)
            p.setPen(QPen(TICK, 1))
            p.drawLine(QPointF(x, t.bottom() + 2), QPointF(x, t.bottom() + (6 if major else 4)))
            if major:
                txt = "%.1fs" % (f / self.fps)
                p.setPen(QPen(LABEL, 1))
                p.drawText(QRectF(x - 18, t.bottom() + 7, 36, 14), Qt.AlignHCenter, txt)
            f += step
        # 末端 2.0s 标注
        xe = self._x_of(n - 1)
        p.setPen(QPen(LABEL, 1))
        p.drawText(QRectF(xe - 36, t.bottom() + 7, 36, 14), Qt.AlignRight,
                   "%.1fs" % ((n) / self.fps))

        # 激活半段下划线
        if self.active_side:
            p.setPen(Qt.NoPen)
            p.setBrush(ACCENT if self.active_side < 0 else WARN)
            if self.active_side < 0:
                rect = QRectF(t.left(), t.bottom() + 1, max(2.0, hx - t.left()), 3)
            else:
                rect = QRectF(hx, t.bottom() + 1, max(2.0, t.right() - hx), 3)
            p.drawRoundedRect(rect, 1.5, 1.5)

        # 游标：竖线 + 顶部手柄
        p.setPen(QPen(Qt.white, 2))
        p.drawLine(QPointF(hx, t.top() - 1), QPointF(hx, t.bottom() + 1))
        p.setPen(QPen(HANDLE_BORDER, 1.5))
        p.setBrush(QColor("#ffffff"))
        p.drawRoundedRect(QRectF(hx - HANDLE_W / 2, t.top() - 17, HANDLE_W, 14), 4, 4)

    # ------------------------------------------------------------- 交互
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return super().mousePressEvent(e)
        x = e.position().x()
        hx = self._handle_x()
        if abs(x - hx) <= HIT:
            self._drag = True
            self.dragStarted.emit()
        else:
            self._press_side = -1 if x < hx else 1
        self.update()

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if self._drag:
            fine = bool(e.modifiers() & Qt.ShiftModifier)
            self._set_from_x(x, fine)
            return
        hx = self._handle_x()
        side = 0
        if 0 <= x <= self.width() and not (abs(x - hx) <= HIT):
            side = -1 if x < hx else 1
        if side != self._hover_side:
            self._hover_side = side
            self.update()
        self.setCursor(Qt.SizeHorCursor if abs(x - hx) <= HIT else Qt.PointingHandCursor)

    def mouseReleaseEvent(self, e):
        if e.button() != Qt.LeftButton:
            return super().mouseReleaseEvent(e)
        if self._drag:
            self._drag = False
            self.dragFinished.emit()
            return
        x = e.position().x()
        side = -1 if x < self._handle_x() else 1
        if self._press_side and side == self._press_side:
            self.playSideRequested.emit(side)
        self._press_side = 0

    def wheelEvent(self, e):
        fine = bool(e.modifiers() & Qt.ShiftModifier)
        delta = 1 if e.angleDelta().y() > 0 else -1
        self.step(delta, fine=fine)
        e.accept()

    def leaveEvent(self, e):
        self._hover_side = 0
        self.update()
        super().leaveEvent(e)
