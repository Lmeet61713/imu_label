# -*- coding: utf-8 -*-
"""切片进度监视窗口（独立进程，只读 slice_progress.json / slice_last.log）。

由 slice_range.py 用 pythonw 拉起；关掉本窗口不影响切片。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
    QPushButton, QVBoxLayout, QWidget,
)

STYLE = """
QWidget { background: #f7f8fa; color: #1b1f24; }
QLabel#main { font-size: 20px; font-weight: 600; }
QLabel#stats { color: #33415c; font-size: 13px; }
QLabel#gpu { color: #0b6b3a; font-size: 13px; }
QLabel#hint { color: #6b7280; font-size: 12px; }
QProgressBar { border: 1px solid #c9ced6; border-radius: 6px; background: #ffffff;
               height: 22px; text-align: center; font-size: 12px; }
QProgressBar::chunk { background: #2f7cf6; border-radius: 5px; }
QPlainTextEdit { background: #ffffff; border: 1px solid #d7dbe2; border-radius: 4px;
                 font-family: Consolas, "Microsoft YaHei"; font-size: 11px; }
QPushButton { padding: 5px 14px; border: 1px solid #c9ced6; border-radius: 4px;
              background: #ffffff; }
QPushButton:hover { background: #eef3ff; }
"""


def _fmt_sec(s):
    try:
        s = int(max(0, float(s)))
    except Exception:
        return "-"
    if s >= 3600:
        return "%d:%02d:%02d" % (s // 3600, (s % 3600) // 60, s % 60)
    return "%02d:%02d" % (s // 60, s % 60)


class ProgressWindow(QWidget):
    def __init__(self, json_path, log_path=""):
        super().__init__()
        self.json_path = json_path
        self.log_path = log_path
        self.final_at = None
        self.last_state = ""
        self.setWindowTitle("切片进度")
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.setFixedSize(560, 330)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(8)

        head = QHBoxLayout()
        self.lb_main = QLabel("等待切片开始…")
        self.lb_main.setObjectName("main")
        head.addWidget(self.lb_main, 1)
        self.lb_state = QLabel("")
        self.lb_state.setObjectName("hint")
        head.addWidget(self.lb_state)
        root.addLayout(head)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        root.addWidget(self.bar)

        self.lb_stats = QLabel("")
        self.lb_stats.setObjectName("stats")
        root.addWidget(self.lb_stats)

        self.lb_gpu = QLabel("")
        self.lb_gpu.setObjectName("gpu")
        root.addWidget(self.lb_gpu)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(200)
        root.addWidget(self.log, 1)

        row = QHBoxLayout()
        self.lb_hint = QLabel("进度文件：%s" % os.path.basename(json_path))
        self.lb_hint.setObjectName("hint")
        row.addWidget(self.lb_hint, 1)
        b_open = QPushButton("打开输出目录")
        b_open.clicked.connect(self._open_dir)
        row.addWidget(b_open)
        b_close = QPushButton("关闭窗口")
        b_close.clicked.connect(self.close)
        row.addWidget(b_close)
        root.addLayout(row)

        self.setStyleSheet(STYLE)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    # ------------------------------------------------------------- 数据
    def _read_json(self):
        try:
            with open(self.json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _tail_log(self, n=12):
        if not self.log_path or not os.path.isfile(self.log_path):
            return ""
        try:
            size = os.path.getsize(self.log_path)
            with open(self.log_path, "rb") as f:
                f.seek(max(0, size - 6000))
                text = f.read().decode("utf-8", "replace")
            lines = [x.rstrip() for x in text.splitlines() if x.strip()]
            return "\n".join(lines[-n:])
        except Exception:
            return ""

    def _open_dir(self):
        d = (self._read_json().get("out_dir") or os.path.dirname(self.json_path))
        try:
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))
        except Exception:
            pass

    def refresh(self):
        d = self._read_json()
        if not d:
            self.lb_main.setText("等待切片进程写进度…")
            return
        total = int(d.get("total") or 0)
        done = int(d.get("done") or 0)
        skip = int(d.get("skip") or 0)
        fail = int(d.get("fail") or 0)
        state = d.get("state") or ""
        avg = float(d.get("avg") or 0.0)
        elapsed = float(d.get("elapsed") or 0.0)
        eta = d.get("eta")

        self.bar.setMaximum(max(1, total))
        self.bar.setValue(min(done, total))
        self.bar.setFormat("%d / %d  (%d%%)" % (done, total,
                                                int(100.0 * done / max(1, total))))

        win = d.get("win_id")
        if state == "done":
            title = "切片完成：%d / %d" % (done, total)
        elif state == "error":
            title = "切片结束（有失败）：%d / %d" % (done, total)
        elif state == "starting":
            title = "准备中…"
        else:
            title = "正在切片：%d / %d" % (done, total)
        if win is not None and state == "running":
            title += " · 当前 win %s" % win
        self.lb_main.setText(title)

        state_cn = {"starting": "准备", "running": "运行中",
                    "done": "完成", "error": "异常/有失败"}.get(state, state)
        self.lb_state.setText(state_cn)

        eta_s = _fmt_sec(eta) if eta else "-"
        self.lb_stats.setText(
            "平均 %.2f s/片 · 已用 %s · 剩余 %s · 跳过 %d · 失败 %d"
            % (avg, _fmt_sec(elapsed), eta_s, skip, fail))

        g = d.get("gpu") or {}
        dec = d.get("decoder") or "-"
        enc = d.get("encoder") or "-"
        self.lb_gpu.setText(
            "解码 %s · 编码 %s · GPU SM %s / 显存 %s / video %s MHz %s"
            % (dec, enc, g.get("sm", "-"), g.get("mem", "-"),
               g.get("video", "-"), g.get("pstate", "")))

        tail = self._tail_log()
        if tail and tail != self.log.toPlainText():
            self.log.setPlainText(tail)

        # 完成/出错后停留 60 秒自动关闭
        if state in ("done", "error"):
            if self.final_at is None:
                self.final_at = time.time()
                self.last_state = state
                self.lb_hint.setText("已结束，60 秒后自动关闭（也可手动关闭）")
            left = int(60 - (time.time() - self.final_at))
            if left <= 0:
                self.close()
            else:
                self.lb_hint.setText("已结束，%d 秒后自动关闭（也可手动关闭）" % left)
        else:
            self.final_at = None
            self.lb_hint.setText("进度文件：%s · 关掉本窗口不影响切片"
                                 % os.path.basename(self.json_path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--log", default="")
    args = ap.parse_args(argv)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("切片进度")
    w = ProgressWindow(args.json, args.log)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
