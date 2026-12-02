# -*- coding: utf-8 -*-
"""基于 cv2 的视频播放控件（无 Qt Multimedia 依赖，兼容 HEVC/H.265）。

切片为 HEVC 编码，Qt Multimedia 在多数 Windows 机器上缺少 HEVC 解码器，
因此这里用 cv2 解码 + QTimer 定时刷新实现播放，稳定且无需额外解码包。
"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel


class VideoPlayer(QLabel):
    """播放一个小视频：播放/暂停、单步、跳转、倍速、循环。"""

    positionChanged = Signal(int, int)   # 当前帧, 总帧数
    finished = Signal()
    errorOccurred = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumHeight(320)
        self.setObjectName("videoCanvas")
        self.setText("（未加载小视频）")
        self.setScaledContents(False)

        self.cap = None
        self.path = None
        self.fps = 30.0
        self.n_frames = 0
        self.cur = 0
        self.speed = 1.0
        self.loop = True
        self._playing = False
        self._seg = None          # (起帧, 止帧) 段播放；None=整片
        self._last_pixmap = None
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)

    # ------------------------------------------------------------- 加载
    def load(self, path):
        self.release()
        self.path = path
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.errorOccurred.emit("无法打开小视频：%s" % path)
            self.setText("（无法打开该小视频）")
            return False
        self.cap = cap
        try:
            # 0009 这类带 rotation side data 的竖屏视频，让 cv2 自动转正
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        except Exception:
            pass
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.cur = 0
        self._seek(0)
        self._interval = max(5, int(1000.0 / max(1.0, self.fps) / self.speed))
        self.positionChanged.emit(0, self.n_frames)
        return True

    def release(self):
        self.pause()
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self.n_frames = 0
        self.cur = 0
        self._seg = None

    def show_message(self, text):
        """显示占位文字（清掉上一帧，避免 resizeEvent 把旧画面重绘回来）。"""
        self.release()
        self._last_pixmap = None
        self.clear()
        self.setText(text)

    # ------------------------------------------------------------- 播放
    def play(self):
        if self.cap is None:
            return
        if self._seg is not None:
            a, b = self._seg
            pos = self.cur - 1
            if pos < a or pos > b:
                self._seek_exact(a)
        self._playing = True
        self._timer.start(max(5, int(1000.0 / max(1.0, self.fps) / self.speed)))

    def play_segment(self, a, b=None):
        """只播放 [a, b] 帧（闭区间），到界按 loop 决定回绕或暂停。"""
        if self.cap is None:
            return
        a = max(0, min(int(a), self.n_frames - 1))
        b = self.n_frames - 1 if b is None else max(a, min(int(b), self.n_frames - 1))
        self.pause()
        self._seg = (a, b)
        self._seek_exact(a)
        self.play()

    def clear_segment(self):
        self._seg = None

    def preview_frame(self, k):
        """暂停并精确显示第 k 帧（拖时间轴时用）。"""
        self.pause()
        self._seek_exact(k)

    def pause(self):
        self._playing = False
        self._timer.stop()

    def toggle(self):
        self.pause() if self._playing else self.play()

    @property
    def playing(self):
        return self._playing

    def set_speed(self, speed):
        self.speed = float(speed) if speed else 1.0
        if self._playing:
            self._timer.start(max(5, int(1000.0 / max(1.0, self.fps) / self.speed)))

    def set_loop(self, loop):
        self.loop = bool(loop)

    def _on_tick(self):
        if self.cap is None:
            return
        if self._seg is not None:
            a, b = self._seg
            if self.cur - 1 >= b:
                if self.loop:
                    self._seek_exact(a)
                else:
                    self.pause()
                    self.finished.emit()
                return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            if self.loop:
                self._seek_exact(self._seg[0] if self._seg is not None else 0)
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    self.pause()
                    self.finished.emit()
                    return
            else:
                self.pause()
                self.finished.emit()
                return
        self.cur += 1
        self._show(frame)
        self.positionChanged.emit(self.cur, self.n_frames)

    # ------------------------------------------------------------- 定位
    def seek_frame(self, k):
        if self.cap is None:
            return
        k = max(0, min(int(k), max(0, self.n_frames - 1)))
        self._seek_exact(k)

    def step(self, delta):
        self.pause()
        self.seek_frame(self.cur + int(delta))

    def _seek(self, k):
        self._seek_exact(k)

    def _seek_exact(self, k):
        """精确定位到第 k 帧：cv2 可能只 seek 到关键帧，继续解到 POS_FRAMES>=k+1。"""
        if self.cap is None:
            return
        k = max(0, min(int(k), max(0, self.n_frames - 1)))
        try:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        except Exception:
            pass
        frame = None
        for _ in range(300):
            try:
                ok, fr = self.cap.read()
            except Exception:
                ok, fr = False, None
            if not ok or fr is None:
                break
            frame = fr
            try:
                pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            except Exception:
                pos = k + 1
            if pos >= k + 1:
                break
        if frame is not None:
            self.cur = k + 1
            self._show(frame)
            self.positionChanged.emit(self.cur, self.n_frames)
        else:
            self.cur = k

    # ------------------------------------------------------------- 绘制
    def _show(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self._last_pixmap = QPixmap.fromImage(img)
        self._repaint_scaled()

    def _repaint_scaled(self):
        if self._last_pixmap is None:
            return
        self.setPixmap(self._last_pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._repaint_scaled()
