# -*- coding: utf-8 -*-
"""分段软标签可视化条：一条按概率分段的横条 + 一行说明。

用于标注页时间轴下方，实时显示整窗/左段/右段的软标签分布。
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

import ui_theme

EMPTY_BG = QColor("#eef1f6")
BORDER = QColor("#dfe5ee")
MUTED = QColor("#6b7785")


class SoftStrip(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.caption = ""
        self.dist = {}
        self.labels = []
        self.setFixedHeight(36)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_segment(self, caption, dist):
        self.caption = str(caption or "")
        self.labels = []
        d = {}
        for k, v in (dist or {}).items():
            try:
                v = float(v)
            except Exception:
                continue
            if v >= 0.004:
                d[str(k)] = v
        self.dist = d
        self.update()

    def set_labels(self, caption, labels):
        """只显示硬标签（分帧左右段用），不显示概率。"""
        self.caption = str(caption or "")
        self.dist = {}
        self.labels = [str(x) for x in (labels or []) if str(x)]
        self.update()

    def clear(self):
        self.caption = ""
        self.dist = {}
        self.labels = []
        self.update()

    # ------------------------------------------------------------- 绘制
    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w = max(1, self.width())
        bar = QRectF(0, 2, w, 13)
        path = QPainterPath()
        path.addRoundedRect(bar, 6.5, 6.5)
        p.save()
        p.setClipPath(path)
        if self.labels:
            segw = w / float(len(self.labels))
            for i, name in enumerate(self.labels):
                col = QColor(ui_theme.LABEL_COLORS.get(name, "#9aa4b2"))
                p.fillRect(QRectF(i * segw, bar.top(), segw, bar.height()), col)
        elif self.dist:
            total = sum(self.dist.values()) or 1.0
            x = 0.0
            for name, v in sorted(self.dist.items(), key=lambda kv: -kv[1]):
                seg = w * (v / total)
                col = QColor(ui_theme.LABEL_COLORS.get(name, "#9aa4b2"))
                p.fillRect(QRectF(x, bar.top(), seg, bar.height()), col)
                x += seg
        else:
            p.fillRect(bar, EMPTY_BG)
        p.restore()
        p.setPen(QPen(BORDER, 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

        # 标签/主导标签写在色块里
        p.setFont(QFont(self.font().family(), 8))
        if self.labels:
            segw = w / float(len(self.labels))
            if segw >= 30:
                p.setPen(QPen(Qt.white, 1))
                f = QFont(self.font().family(), 8)
                f.setBold(True)
                p.setFont(f)
                for i, name in enumerate(self.labels):
                    p.drawText(QRectF(i * segw, bar.top(), segw, bar.height()),
                               Qt.AlignCenter, name)
        elif self.dist:
            name, v = max(self.dist.items(), key=lambda kv: kv[1])
            total = sum(self.dist.values()) or 1.0
            segw = w * (v / total)
            if segw >= 56:
                p.setPen(QPen(Qt.white, 1))
                f = QFont(self.font().family(), 8)
                f.setBold(True)
                p.setFont(f)
                p.drawText(QRectF(0, bar.top(), segw, bar.height()), Qt.AlignCenter,
                           "%s %d%%" % (name, int(round(100 * v / total))))

        # 说明行
        p.setFont(QFont(self.font().family(), 8))
        p.setPen(QPen(MUTED, 1))
        if self.labels:
            body = "+".join(self.labels)
            text = (self.caption + " · " + body) if self.caption else body
        elif self.dist:
            parts = ["%s %.2f" % (n, v) for n, v in
                     sorted(self.dist.items(), key=lambda kv: -kv[1])]
            text = (self.caption + " · " + " · ".join(parts)) if self.caption else " · ".join(parts)
        else:
            text = (self.caption + " · 未标注") if self.caption else "未标注"
        fm = QFontMetrics(p.font())
        text = fm.elidedText(text, Qt.ElideRight, w)
        p.drawText(QRectF(0, bar.bottom() + 3, w, 16), Qt.AlignLeft | Qt.AlignVCenter, text)
