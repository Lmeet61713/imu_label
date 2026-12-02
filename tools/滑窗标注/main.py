# -*- coding: utf-8 -*-
"""滑窗标注 v6 GUI：① 数据/视频 → ② 切分报告 → ③ 标注（单层 9 动作）
→ ④ 模型推理（txt 行号 → 原表区间 → checkpoint 推理）→ ⑤ 训练日志（历史结果）。

标签只写 windows_index.csv / labels_txt；数据大表只读。推理在 DL2027 子进程执行，
GUI 进程本身不依赖 torch。页面/产物约定见同目录 README.md。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True          # 不在项目里写 __pycache__（GUI/registry import）

import pandas as pd
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSizePolicy,
    QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton,
    QVBoxLayout, QWidget, QButtonGroup,
)

import build_index
import config
import export_txt
import grid
import loader
import slicer
import soft_strip
import soft_targets
import tab_history
import tab_infer
import timeline_bar
import ui_theme
import video_player

INDEX_NAME = build_index.INDEX_NAME
META_NAME = build_index.META_NAME


# ---------------------------------------------------------------- 线程
class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())


def _pick_file(parent, title, current=""):
    p, _ = QFileDialog.getOpenFileName(parent, title, current or config.DATA_DIR,
                                       "表格 (*.csv *.xlsx *.xlsm);;所有文件 (*)")
    return p


def _pick_dir(parent, title, current=""):
    return QFileDialog.getExistingDirectory(parent, title, current or config.DATA_DIR)


# ---------------------------------------------------------------- ① 数据/视频
class TabBuild(QWidget):
    built = Signal(str)

    def __init__(self, settings):
        super().__init__()
        self.setObjectName("page")
        self.settings = settings
        self.worker = None
        root = QVBoxLayout(self)

        box = QGroupBox("数据文件 + 视频文件夹（分别是文件 / 文件夹）")
        g = QGridLayout(box)
        self.ed_data = QLineEdit(settings.get("data_file", ""))
        self.ed_data.setPlaceholderText("九轴数据表：CSV/XLSX（timestamp_ms 或 sample_time + 9 轴）")
        b = QPushButton("选数据文件…"); b.clicked.connect(self._pick_data)
        g.addWidget(QLabel("九轴数据文件"), 0, 0)
        g.addWidget(self.ed_data, 0, 1)
        g.addWidget(b, 0, 2)

        self.ed_video = QLineEdit(settings.get("video_dir", ""))
        self.ed_video.setPlaceholderText("视频文件夹：文件名含 14 位时间，如 DJI_20261105103457_0021_D.MP4")
        b2 = QPushButton("选视频文件夹…"); b2.clicked.connect(self._pick_video)
        g.addWidget(QLabel("视频文件夹"), 1, 0)
        g.addWidget(self.ed_video, 1, 1)
        g.addWidget(b2, 1, 2)

        self.sp_window = QSpinBox(); self.sp_window.setRange(config.MIN_WINDOW_SEC, config.MAX_WINDOW_SEC)
        self.sp_window.setValue(int(settings.get("window_sec", config.DEFAULT_WINDOW_SEC)))
        self.sp_stride = QSpinBox(); self.sp_stride.setRange(config.MIN_STRIDE_SEC, config.MAX_WINDOW_SEC)
        self.sp_stride.setValue(int(settings.get("stride_sec", config.DEFAULT_STRIDE_SEC)))
        g.addWidget(QLabel("窗口秒数"), 2, 0); g.addWidget(self.sp_window, 2, 1)
        g.addWidget(QLabel("步长秒数"), 3, 0); g.addWidget(self.sp_stride, 3, 1)

        self.ed_out = QLineEdit(settings.get("out_dir", ""))
        self.ed_out.setPlaceholderText("输出目录；留空 = data/annot/<数据文件名>")
        b3 = QPushButton("选输出目录…"); b3.clicked.connect(self._pick_out)
        g.addWidget(QLabel("输出目录"), 4, 0); g.addWidget(self.ed_out, 4, 1); g.addWidget(b3, 4, 2)
        self.ck_test = QCheckBox("连续切（步长=窗口，不重叠）· 全量无标签 txt（可直接推理，也可事后标注）")
        self.ck_test.setChecked(bool(settings.get("test_mode", False)))
        self.ck_test.stateChanged.connect(self._on_test_toggled)
        g.addWidget(self.ck_test, 5, 0, 1, 3)
        root.addWidget(box)

        row = QHBoxLayout()
        self.b_build = QPushButton("生成切分报告")
        self.b_build.setObjectName("primary")
        self.b_build.clicked.connect(self.on_build)
        self.b_load = QPushButton("加载已有索引…")
        self.b_load.clicked.connect(self.on_load)
        row.addWidget(self.b_build)
        row.addWidget(self.b_load)
        row.addStretch(1)
        self.lb_stat = QLabel("")
        self.lb_stat.setObjectName("hint")
        row.addWidget(self.lb_stat)
        root.addLayout(row)

        self.progress = QProgressBar(); self.progress.setRange(0, 0); self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000); self.log.setFont(QFont("Consolas", 9))
        root.addWidget(self.log, 1)

    def _on_test_toggled(self, _state=None):
        """连续切：步长自动锁成窗口长度（2 s 连续窗，无 1 s 重叠）。"""
        test = bool(self.ck_test.isChecked())
        if test:
            self._stride_before_test = int(self.sp_stride.value())
            self.sp_stride.setValue(int(self.sp_window.value()))
            self.sp_stride.setEnabled(False)
            if not self.ed_out.text().strip():
                stem = os.path.splitext(os.path.basename(self.ed_data.text().strip()))[0]
                if stem:
                    self.ed_out.setText(os.path.join(config.ANNOT_ROOT, stem + "_test"))
        else:
            self.sp_stride.setEnabled(True)
            if hasattr(self, "_stride_before_test"):
                self.sp_stride.setValue(int(self._stride_before_test))

    def _pick_data(self):
        p = _pick_file(self, "选择九轴数据文件", self.ed_data.text())
        if p:
            self.ed_data.setText(p)
            if not self.ed_out.text().strip():
                if self.ck_test.isChecked():
                    stem = os.path.splitext(os.path.basename(p))[0]
                    self.ed_out.setText(os.path.join(config.ANNOT_ROOT, stem + "_test"))
                else:
                    self.ed_out.setText(build_index.default_out_dir(p))

    def _pick_video(self):
        p = _pick_dir(self, "选择视频文件夹", self.ed_video.text())
        if p:
            self.ed_video.setText(p)

    def _pick_out(self):
        p = _pick_dir(self, "选择输出目录", self.ed_out.text())
        if p:
            self.ed_out.setText(p)

    def _log(self, s):
        self.log.appendPlainText(str(s))

    def on_load(self):
        d = _pick_dir(self, "选择已有数据集目录（含 windows_index.csv）",
                      self.ed_out.text() or config.ANNOT_ROOT)
        if not d:
            return
        if not os.path.isfile(os.path.join(d, INDEX_NAME)):
            QMessageBox.warning(self, "提示", "该目录没有 %s：\n%s" % (INDEX_NAME, d))
            return
        self.ed_out.setText(d)
        self._log("加载已有索引：%s" % d)
        self.built.emit(d)

    def on_build(self):
        data = self.ed_data.text().strip()
        vdir = self.ed_video.text().strip()
        if not data or not os.path.isfile(data):
            QMessageBox.warning(self, "提示", "请选择存在的数据文件")
            return
        if not vdir or not os.path.isdir(vdir):
            QMessageBox.warning(self, "提示", "请选择存在的视频文件夹")
            return
        test = bool(self.ck_test.isChecked())
        out = self.ed_out.text().strip() or (
            os.path.join(config.ANNOT_ROOT,
                         os.path.splitext(os.path.basename(data))[0] + "_test")
            if test else build_index.default_out_dir(data))
        win = int(self.sp_window.value())
        stride = win if test else int(self.sp_stride.value())
        if os.path.isfile(os.path.join(out, INDEX_NAME)):
            r = QMessageBox.question(self, "覆盖确认",
                                     "该目录已有索引：\n%s\n\n重新生成会覆盖已有标签，继续？" % out,
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                return
        self.b_build.setEnabled(False)
        self.progress.setVisible(True)
        self._log("开始：%s\n视频：%s\n窗口 %ss / 步长 %ss → %s%s"
                  % (data, vdir, win, stride, out,
                     "\n【连续切】2 s 不重叠、生成全量无标签 txt、原始数据只读" if test else ""))

        def job(emit):
            if test:
                import test_mode
                return test_mode.build_test_project(
                    data, vdir, out, window_sec=win, progress=emit, force=True)
            return build_index.build(data, vdir, out, win, stride,
                                     progress=emit, force=True)

        self.worker = Worker(job, self)
        self.worker.progress.connect(self._log)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _done(self, res):
        self.b_build.setEnabled(True)
        self.progress.setVisible(False)
        c = res["counts"]
        self.lb_stat.setText("窗口 %d（ok %d / pad %d / short %d）"
                             % (res["windows"], c["ok"], c["pad"], c["short"]))
        self._log("完成：%s" % res["out_dir"])
        self.built.emit(res["out_dir"])

    def _failed(self, tb):
        self.b_build.setEnabled(True)
        self.progress.setVisible(False)
        self._log("失败：\n" + tb)
        QMessageBox.critical(self, "生成失败", tb[-2000:])


# ---------------------------------------------------------------- ② 报告
class TabReport(QWidget):
    jump = Signal(int)
    slicing = Signal(bool)

    def __init__(self, settings):
        super().__init__()
        self.setObjectName("page")
        self.settings = settings
        self.out_dir = ""
        self.df = pd.DataFrame()
        self.meta = {}
        root = QVBoxLayout(self)

        row = QHBoxLayout()
        self.cb_video = QComboBox(); self.cb_video.addItem("全部视频", "")
        self.cb_quality = QComboBox()
        for k, v in (("全部质量", ""), ("ok（满点）", "ok"), ("pad（缺 1-4）", "pad"), ("short（缺 ≥5）", "short")):
            self.cb_quality.addItem(k, v)
        self.ck_unlabeled = QCheckBox("只看未标")
        b_refresh = QPushButton("刷新")
        row.addWidget(QLabel("视频")); row.addWidget(self.cb_video)
        row.addWidget(QLabel("质量")); row.addWidget(self.cb_quality)
        row.addWidget(self.ck_unlabeled)
        row.addWidget(b_refresh); row.addStretch(1)
        self.lb_stat = QLabel(""); self.lb_stat.setObjectName("hint")
        row.addWidget(self.lb_stat)
        root.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setFixedHeight(12)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.lb_prog_text = QLabel("0.0% · 已标 0 / 0")
        self.lb_prog_text.setObjectName("hint")
        self.prow = QHBoxLayout()
        plab = QLabel("标注进度")
        plab.setObjectName("hint")
        self.prow.addWidget(plab)
        self.prow.addWidget(self.progress, 1)
        self.prow.addWidget(self.lb_prog_text)
        root.addLayout(self.prow)
        self._dirty = False

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["win_id", "开始", "视频", "行数", "缺槽", "质量", "标签", "行号区间"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self._dbl)
        for col, width in ((0, 72), (1, 190), (2, 260), (3, 62), (4, 62), (5, 70), (6, 170)):
            self.table.setColumnWidth(col, width)
        root.addWidget(self.table, 1)

        row2 = QHBoxLayout()
        self.sp_start = QSpinBox(); self.sp_start.setRange(0, 10 ** 9)
        self.sp_count = QSpinBox(); self.sp_count.setRange(1, 100000); self.sp_count.setValue(20)
        self.ck_gpu = QCheckBox("GPU 加速（NVENC）")
        self.ck_gpu.setChecked(bool(settings.get("gpu", True)))
        self.b_slice = QPushButton("切此范围 2 秒片")
        self.b_slice.clicked.connect(self.on_slice)
        row2.addWidget(QLabel("起始 win_id")); row2.addWidget(self.sp_start)
        row2.addWidget(QLabel("数量")); row2.addWidget(self.sp_count)
        row2.addWidget(self.ck_gpu)
        row2.addWidget(self.b_slice); row2.addStretch(1)
        root.addLayout(row2)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500); self.log.setMaximumHeight(90)
        self.log.setFont(QFont("Consolas", 9))
        root.addWidget(self.log)
        b_refresh.clicked.connect(self.refresh)
        self.cb_video.currentIndexChanged.connect(self.refresh)
        self.cb_quality.currentIndexChanged.connect(self.refresh)
        self.ck_unlabeled.stateChanged.connect(self.refresh)

    def load(self, out_dir):
        self.out_dir = os.path.abspath(out_dir)
        ip = os.path.join(self.out_dir, INDEX_NAME)
        if not os.path.isfile(ip):
            return
        self.df = pd.read_csv(ip, encoding="utf-8-sig")
        for c in ("static_label", "dynamic_label", "custom_label", "note"):
            self.df[c] = self.df[c].fillna("").astype(str)
        self.soft = soft_targets.load_soft(self.out_dir)
        self._apply_soft_labels()
        try:
            import json
            with open(os.path.join(self.out_dir, META_NAME), "r", encoding="utf-8") as f:
                self.meta = json.load(f)
        except Exception:
            self.meta = {}
        self.cb_video.blockSignals(True)
        self.cb_video.clear(); self.cb_video.addItem("全部视频", "")
        for name in self.df["video_name"].drop_duplicates().tolist():
            self.cb_video.addItem(name, name)
        self.cb_video.blockSignals(False)
        self.sp_start.setRange(0, max(0, len(self.df) - 1))
        self.refresh()
        self._log("加载索引：%d 窗 / %s" % (len(self.df), ip))

    def _apply_soft_labels(self):
        """索引只有主导标签；过渡窗（索引空）从 soft_labels 补成「过渡：A→B」。"""
        texts = []
        for _, r in self.df.iterrows():
            base = " + ".join([x for x in
                               (r["static_label"], r["dynamic_label"], r["custom_label"]) if x])
            if base:
                texts.append(base)
                continue
            e = (getattr(self, "soft", {}) or {}).get(str(int(r["win_id"]))) or {}
            t = soft_targets.window_label_text(e)
            if not t:
                texts.append("")
            elif soft_targets.entry_mode(e) == "split" and "|" in t:
                a, b = [x.strip() for x in t.split("|", 1)]
                texts.append("过渡：%s→%s" % (a, b))
            else:
                texts.append(t)
        self.df["label_text"] = texts

    def _log(self, s):
        self.log.appendPlainText(str(s))

    def _update_progress(self):
        n = len(self.df)
        if not n:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.lb_prog_text.setText("0.0% · 已标 0 / 0")
            return
        labeled = int((self.df["label_text"].str.len() > 0).sum())
        pct = 100.0 * labeled / n
        self.progress.setRange(0, max(1, n))
        self.progress.setValue(labeled)
        self.lb_prog_text.setText("%.1f%% · 已标 %d / %d" % (pct, labeled, n))

    def reload_labels(self):
        """重新读索引里的标签（打标后切回本页时调用）。"""
        if not self.out_dir:
            return
        ip = os.path.join(self.out_dir, INDEX_NAME)
        if not os.path.isfile(ip):
            return
        try:
            df = pd.read_csv(ip, encoding="utf-8-sig")
        except Exception:
            return
        for c in ("static_label", "dynamic_label", "custom_label", "note"):
            df[c] = df[c].fillna("").astype(str)
        self.df = df
        self.soft = soft_targets.load_soft(self.out_dir)
        self._apply_soft_labels()
        self._dirty = False
        self.refresh()

    def on_labels_changed(self):
        self._dirty = True

    def refresh(self):
        if self.df.empty:
            self.table.setRowCount(0)
            self.lb_stat.setText("")
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.lb_prog_text.setText("0.0% · 已标 0 / 0")
            return
        v = self.cb_video.currentData() or ""
        q = self.cb_quality.currentData() or ""
        only_un = self.ck_unlabeled.isChecked()
        d = self.df
        if v:
            d = d[d["video_name"] == v]
        if q:
            d = d[d["quality"] == q]
        if only_un:
            d = d[d["label_text"].str.len() == 0]
        d = d.reset_index(drop=True)
        self.table.setRowCount(len(d))
        tint = QColor(239, 250, 243)
        for i, r in d.iterrows():
            cells = [r["win_id"], r["t_start"], r["video_name"], r["n_rows"],
                     r["n_missing"], r["quality"], r["label_text"],
                     "%d-%d" % (r["row_start"], r["row_end"])]
            labeled = bool(r["label_text"])
            for j, v2 in enumerate(cells):
                it = QTableWidgetItem(str(v2))
                if j == 0:
                    it.setData(Qt.UserRole, int(r["win_id"]))
                if j == 5:
                    qv = str(v2)
                    it.setForeground(QColor({"ok": "#15803d", "pad": "#b45309"}.get(qv, "#b91c1c")))
                if labeled:
                    it.setBackground(tint)
                self.table.setItem(i, j, it)
        self.lb_stat.setText("显示 %d / %d 窗；已标 %d"
                             % (len(d), len(self.df),
                                int((self.df["label_text"].str.len() > 0).sum())))
        self._update_progress()

    def _dbl(self, row, col):
        it = self.table.item(row, 0)
        if it is not None:
            self.jump.emit(int(it.data(Qt.UserRole)))

    def on_slice(self):
        if self.df.empty:
            return
        start = int(self.sp_start.value())
        count = int(self.sp_count.value())
        if self.df[self.df["win_id"] >= start].head(count).empty:
            return

        # 按钮绑定 批量切片_gui.bat：开一个独立控制台窗口跑 CLI，GUI 只等它结束。
        # 切片期间主窗口最小化，减少远程桌面/GameViewer 对 GUI 画面的捕获和 NVENC 争用。
        bat = config.SLICE_BAT
        if not os.path.isfile(bat):
            self._log("找不到 %s" % os.path.basename(bat))
            return
        mode = "gpu" if self.ck_gpu.isChecked() else "cpu"
        py = os.path.join(os.path.dirname(sys.executable), "python.exe")
        if not os.path.isfile(py):
            py = sys.executable
        env = os.environ.copy()
        env["SLICE_PY"] = py
        env["SLICE_SCRIPT"] = config.SLICE_SCRIPT
        env["SLICE_OUT"] = self.out_dir
        # 用相对项目根的路径，避免项目路径含空格时 cmd /c 的引号解析问题
        cmd = ["cmd.exe", "/c", os.path.relpath(bat, config.WORKSPACE),
               str(start), str(count), mode]

        self.slicing.emit(True)
        self.b_slice.setEnabled(False)
        self._log("启动控制台切片：%s %d %d %s（窗口已最小化，结束后恢复）"
                  % (bat, start, count, mode))
        self.window().showMinimized()

        def job(emit):
            flags = 0x00000010 if os.name == "nt" else 0  # CREATE_NEW_CONSOLE
            p = subprocess.Popen(cmd, cwd=config.WORKSPACE, creationflags=flags, env=env)
            return {"rc": p.wait()}

        def done(st):
            self.b_slice.setEnabled(True)
            self.slicing.emit(False)
            self.window().showNormal()
            self.window().raise_()
            self.window().activateWindow()
            tail = ""
            try:
                logp = os.path.join(self.out_dir, "slice_last.log")
                if os.path.isfile(logp):
                    lines = [x.strip() for x in open(logp, encoding="utf-8", errors="replace")
                             if x.strip()]
                    tail = "；".join(lines[-2:])
            except Exception:
                pass
            self._log("控制台切片结束（exit %s）%s"
                      % (st.get("rc"), ("；" + tail) if tail else ""))

        def failed(tb):
            self.b_slice.setEnabled(True)
            self.slicing.emit(False)
            self.window().showNormal()
            self._log(tb)

        self.worker = Worker(job, self)
        self.worker.progress.connect(self._log)
        self.worker.done.connect(done)
        self.worker.failed.connect(failed)
        self.worker.start()


# ---------------------------------------------------------------- ③ 标注
class TabLabel(QWidget):
    labelsChanged = Signal()

    def __init__(self, settings):
        super().__init__()
        self.setObjectName("page")
        self.settings = settings
        self.out_dir = ""
        self.ds = None
        self.meta = {}
        self.vmap = {}
        self.vmeta = {}
        self.cur = 0
        self.window_sec = config.DEFAULT_WINDOW_SEC
        self.test_mode = False   # 连续切工程标记：仅用于副标题提示 / 清标签时保留无标签 txt
        self.btns = []          # [(layer, name, button)]
        self.active_layer = "static"
        self._splits = {}
        self._soft = {}
        self._cur_win_id = None
        self._pending_preview = None
        self._live_wid = None
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._save_splits)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(60)
        self._preview_timer.timeout.connect(self._do_preview)
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(300)
        self._live_timer.timeout.connect(self._write_live)
        self._build()
        self._shortcuts()

    # ------------------------------------------------------------- 界面
    @staticmethod
    def _card():
        f = QFrame()
        f.setObjectName("card")
        return f

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(1)
        t = QLabel("标注工作台")
        t.setObjectName("h1")
        self.sub_label = QLabel(
            "2 秒窗 / 1 秒步长 · 1–9 打标 · 0 清当前目标 · A/D 翻窗 · 空格播放")
        self.sub_label.setObjectName("hint")
        col.addWidget(t)
        col.addWidget(self.sub_label)
        head.addLayout(col)
        head.addStretch(1)
        self.lb_saved = QLabel("")
        self.lb_saved.setObjectName("hint")
        self.lb_badge = QLabel("已标 0 / 0")
        self.lb_badge.setObjectName("badge")
        head.addWidget(self.lb_saved)
        head.addWidget(self.lb_badge)
        root.addLayout(head)

        loadbar = QHBoxLayout()
        loadbar.setSpacing(8)
        loadbar.addWidget(QLabel("标注目录"))
        self.ed_out_dir = QLineEdit(str(self.settings.get("last_out")
                                        or self.settings.get("out_dir") or ""))
        self.ed_out_dir.setPlaceholderText(
            r"例如 D:\...\data\annot\20261121_095543（含 windows_index.csv 与 video\win_*.mp4）")
        self.b_browse_out = QPushButton("浏览…")
        self.b_browse_out.clicked.connect(self._pick_out_dir)
        self.b_load_out = QPushButton("加载标注目录")
        self.b_load_out.setObjectName("primary")
        self.b_load_out.clicked.connect(self._load_out_dir)
        loadbar.addWidget(self.ed_out_dir, 1)
        loadbar.addWidget(self.b_browse_out)
        loadbar.addWidget(self.b_load_out)
        root.addLayout(loadbar)

        # 进度压成一行，省出视频高度
        prog = QHBoxLayout()
        prog.setSpacing(8)
        self.lb_pct = QLabel("0.0%")
        self.lb_pct.setObjectName("big")
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(10)
        self.lb_counts = QLabel("已标 0 · 未标 0")
        self.lb_counts.setObjectName("hint")
        self.lb_video_progress = QLabel("当前视频：-")
        self.lb_video_progress.setObjectName("hint")
        prog.addWidget(self.lb_pct)
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.lb_counts)
        prog.addWidget(self.lb_video_progress)
        root.addLayout(prog)
        self.chips = {}

        body = QHBoxLayout()
        body.setSpacing(12)

        # ---------------- 左：视频 + 控制 + 进度
        left = QVBoxLayout()
        left.setSpacing(10)

        vc = self._card()
        vl = QVBoxLayout(vc)
        vl.setContentsMargins(12, 10, 12, 12)
        vl.setSpacing(8)
        info = QHBoxLayout()
        info.setSpacing(8)
        self.lb_win = QLabel("win -")
        self.lb_win.setObjectName("pill")
        self.lb_time = QLabel("")
        self.lb_time.setObjectName("hint")
        self.lb_quality = QLabel("")
        self.lb_quality.setObjectName("quality")
        self.lb_quality.setProperty("quality", "ok")
        self.lb_meta = QLabel("")
        self.lb_meta.setObjectName("hint")
        info.addWidget(self.lb_win)
        info.addWidget(self.lb_time)
        info.addWidget(self.lb_quality)
        info.addStretch(1)
        info.addWidget(self.lb_meta)
        vl.addLayout(info)
        self.player = video_player.VideoPlayer()
        self.player.setObjectName("videoCanvas")
        self.player.setMinimumHeight(480)
        vl.addWidget(self.player, 1)
        left.addWidget(vc, 1)

        tc = self._card()
        tl = QHBoxLayout(tc)
        tl.setContentsMargins(12, 8, 12, 8)
        tl.setSpacing(8)
        self.b_prev = QPushButton("◀ 上一窗")
        self.b_prev.clicked.connect(lambda: self.jump(-1))
        self.b_play = QPushButton("▶ 播放")
        self.b_play.setObjectName("primary")
        self.b_play.clicked.connect(self._toggle_play)
        self.b_next = QPushButton("下一窗 ▶")
        self.b_next.clicked.connect(lambda: self.jump(1))
        self.b_unlabeled = QPushButton("跳到未标")
        self.b_unlabeled.clicked.connect(self.jump_unlabeled)
        self.sp_goto = QSpinBox()
        self.sp_goto.setRange(0, 0)
        self.sp_goto.setFixedWidth(86)
        self.b_goto = QPushButton("跳转")
        self.b_goto.clicked.connect(lambda: self.goto(self.sp_goto.value()))
        self.cb_speed = QComboBox()
        for label, val in (("0.5×", 0.5), ("1×", 1.0), ("1.5×", 1.5), ("2×", 2.0)):
            self.cb_speed.addItem(label, val)
        self.cb_speed.setCurrentIndex(1)
        self.cb_speed.currentIndexChanged.connect(self._on_speed)
        self.ck_loop = QCheckBox("循环")
        self.ck_loop.setChecked(True)
        self.ck_loop.stateChanged.connect(lambda s: self.player.set_loop(bool(s)))
        for w in (self.b_prev, self.b_play, self.b_next, self.b_unlabeled):
            tl.addWidget(w)
        tl.addSpacing(6)
        tl.addWidget(QLabel("窗号"))
        tl.addWidget(self.sp_goto)
        tl.addWidget(self.b_goto)
        tl.addStretch(1)
        tl.addWidget(QLabel("速度"))
        tl.addWidget(self.cb_speed)
        tl.addWidget(self.ck_loop)
        left.addWidget(tc)
        body.addLayout(left, 8)

        # ---------------- 右：扁平动作标签（1–9）+ 分左右目标
        right = QVBoxLayout()
        right.setSpacing(10)
        lc = self._card()
        ll = QVBoxLayout(lc)
        ll.setContentsMargins(12, 10, 12, 12)
        ll.setSpacing(8)
        hrow = QHBoxLayout()
        lt = QLabel("动作标签")
        lt.setObjectName("h2")
        hint = QLabel("1–9 或鼠标点击 · 0 清除")
        hint.setObjectName("hint")
        self.ck_split = QCheckBox("分左右")
        self.ck_split.setToolTip("勾选后，标签写到当前目标（左段/右段）；不勾选 = 整窗")
        self.ck_split.setChecked(False)
        self.ck_split.stateChanged.connect(self._on_mode_changed)
        hrow.addWidget(lt)
        hrow.addSpacing(8)
        hrow.addWidget(hint)
        hrow.addStretch(1)
        hrow.addWidget(self.ck_split)
        ll.addLayout(hrow)

        # 分左右时的目标：整窗 / 左段 / 右段（常驻同一页，不跳界面）
        self.tgt_host = QWidget()
        th = QHBoxLayout(self.tgt_host)
        th.setContentsMargins(0, 0, 0, 0)
        th.setSpacing(6)
        self.bg_target = QButtonGroup(self)
        self.bg_target.setExclusive(True)
        self._target_buttons = {}
        self._side_target = 0
        for text, val in (("整窗", 0), ("左段", -1), ("右段", 1)):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("role", "seg")
            b.clicked.connect(lambda _=False, v=val: self._on_target_changed(v))
            self.bg_target.addButton(b)
            self._target_buttons[val] = b
            th.addWidget(b)
        self._target_buttons[0].setChecked(True)
        self.tgt_host.setVisible(False)
        ll.addWidget(self.tgt_host)

        # 9 个动作按钮，3×3 铺满，不再分层
        self.grid_host = QWidget()
        gg = QGridLayout(self.grid_host)
        gg.setContentsMargins(0, 0, 0, 0)
        gg.setSpacing(8)
        for j, name in enumerate(config.LABELS):
            key = config.LABEL_KEYS[j] if j < len(config.LABEL_KEYS) else ""
            b = QPushButton(("%s   %s" % (key, name)) if key else name)
            b.setCheckable(True)
            b.setMinimumHeight(52)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            b.setProperty("role", "label")
            b.setProperty("layer", "static")
            b.clicked.connect(lambda _=False, n=name: self.on_layer_label("static", n))
            gg.addWidget(b, j // 3, j % 3)
            self.btns.append(("static", name, b))
        for r in range(3):
            gg.setRowStretch(r, 1)
        ll.addWidget(self.grid_host)

        self.lb_current = QLabel("当前标签为：未标注")
        self.lb_current.setObjectName("h2")
        self.lb_current.setWordWrap(True)
        ll.addWidget(self.lb_current)
        lc.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right.addWidget(lc, 1)

        # ---------------- 时间轴（替代原日志位置）
        tlc = self._card()
        tlc.setMaximumHeight(200)
        tlv = QVBoxLayout(tlc)
        tlv.setContentsMargins(12, 8, 12, 8)
        tlv.setSpacing(3)
        trow = QHBoxLayout()
        ttitle = QLabel("时间轴")
        ttitle.setObjectName("h2")
        self.lb_timeline = QLabel("分界 1.00 s · 左 1.00 / 右 1.00 · 第 60/120 帧")
        self.lb_timeline.setObjectName("hint")
        trow.addWidget(ttitle)
        trow.addStretch(1)
        trow.addWidget(self.lb_timeline)
        tlv.addLayout(trow)

        self.timeline = timeline_bar.TimelineBar()
        self.timeline.setEnabled(False)
        self.timeline.setFixedHeight(64)
        tlv.addWidget(self.timeline)

        self.strip_win = soft_strip.SoftStrip()
        self.strip_left = soft_strip.SoftStrip()
        self.strip_right = soft_strip.SoftStrip()
        for s in (self.strip_win, self.strip_left, self.strip_right):
            s.setFixedHeight(14)
            s.setVisible(False)

        trow2 = QHBoxLayout()
        trow2.setSpacing(6)
        self.b_split_prev = QToolButton()
        self.b_split_prev.setText("◀ 0.1s")
        self.b_split_prev.setAutoRepeat(True)
        self.b_split_prev.setAutoRepeatInterval(120)
        self.b_split_prev.clicked.connect(lambda: self._step_split(-1))
        self.b_split_next = QToolButton()
        self.b_split_next.setText("0.1s ▶")
        self.b_split_next.setAutoRepeat(True)
        self.b_split_next.setAutoRepeatInterval(120)
        self.b_split_next.clicked.connect(lambda: self._step_split(1))
        self.b_full = QPushButton("整段播放")
        self.b_full.clicked.connect(self._on_full_play)
        trow2.addWidget(self.b_split_prev)
        trow2.addWidget(self.b_split_next)
        trow2.addStretch(1)
        trow2.addWidget(self.b_full)
        tlv.addLayout(trow2)

        self.timeline.splitChanged.connect(self._on_split_changed)
        self.timeline.playSideRequested.connect(self._on_play_side)
        self.timeline.dragStarted.connect(self._on_split_drag)
        self.timeline.userEdited.connect(self._ensure_split_mode)
        body.addLayout(right, 4)
        root.addLayout(body, 1)
        # 时间轴放到底部通栏，视频和标签区更宽
        root.addWidget(tlc)

    def _shortcuts(self):
        def _nav(fn):
            # 快捷键只在标注页生效，避免在①②页输入框打字时误触
            def run():
                tabs = getattr(self.window(), "tabs", None)
                if tabs is not None and tabs.currentWidget() is not self:
                    return
                fn()
            return run

        for i, (layer, name, _b) in enumerate(self.btns):
            if i < len(config.LABEL_KEYS):
                QShortcut(QKeySequence(config.LABEL_KEYS[i]), self,
                          activated=lambda l=layer, n=name: self.on_layer_label(l, n))
        QShortcut(QKeySequence("0"), self, activated=_nav(self.on_clear_target))
        QShortcut(QKeySequence("Left"), self, activated=_nav(lambda: self.jump(-1)))
        QShortcut(QKeySequence("Right"), self, activated=_nav(lambda: self.jump(1)))
        QShortcut(QKeySequence("D"), self, activated=_nav(lambda: self.jump(1)))
        QShortcut(QKeySequence("A"), self, activated=_nav(lambda: self.jump(-1)))
        QShortcut(QKeySequence("Space"), self, activated=_nav(self._toggle_play))
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save_hint)
        QShortcut(QKeySequence("Ctrl+Left"), self, activated=lambda: self._step_split(-1))
        QShortcut(QKeySequence("Ctrl+Right"), self, activated=lambda: self._step_split(1))
        QShortcut(QKeySequence("Ctrl+Shift+Left"), self, activated=lambda: self._step_split(-1))
        QShortcut(QKeySequence("Ctrl+Shift+Right"), self, activated=lambda: self._step_split(1))

    def _pick_out_dir(self):
        cur = self.ed_out_dir.text().strip() or self.out_dir or ""
        d = QFileDialog.getExistingDirectory(self, "选择标注目录（含 windows_index.csv 和 video）", cur)
        if d:
            self.ed_out_dir.setText(os.path.normpath(d))
            self._load_out_dir()

    def _load_out_dir(self):
        p = self.ed_out_dir.text().strip().strip('"')
        if not p:
            QMessageBox.warning(self, "缺少路径",
                                "请填写标注目录（含 windows_index.csv 与 video/win_*.mp4）")
            return
        p = os.path.abspath(p)
        if not os.path.isfile(os.path.join(p, INDEX_NAME)):
            QMessageBox.warning(self, "加载失败",
                                "目录下没有 %s：\n%s" % (INDEX_NAME, p))
            return
        self.set_dataset(p)
        if self.ds is None:
            return
        n_clip = 0
        vdir = os.path.join(p, "video")
        if os.path.isdir(vdir):
            n_clip = sum(1 for n in os.listdir(vdir)
                         if n.lower().startswith("win_") and n.lower().endswith(".mp4"))
        self.settings["last_out"] = p
        try:
            s = config.load_settings()
            s["last_out"] = p
            config.save_settings(s)
        except Exception:
            pass
        self._log("已加载 %s：%d 窗；video/ 下 %d 个 clip；标签写入 %s"
                  % (p, len(self.ds), n_clip, os.path.join(p, "labels_txt")))
        self.update_view(autoplay=True)

    def _log(self, s):
        # 标注页不再保留日志框：统一写主窗口状态栏
        try:
            w = self.window()
            if w is not None and w.statusBar() is not None:
                w.statusBar().showMessage(str(s), 6000)
        except Exception:
            pass

    # ------------------------------------------------------------- 时间轴
    def _splits_path(self):
        return os.path.join(self.out_dir, "timeline_splits.json")

    def _soft_path(self):
        return os.path.join(self.out_dir, "soft_labels.json")

    def _load_splits(self):
        self._splits = {}
        if not self.out_dir:
            return
        try:
            with open(self._splits_path(), "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                self._splits = {str(k): int(v) for k, v in d.items()}
        except Exception:
            pass

    def _migrate_entry(self, e):
        """v1（层→{标签:概率}）迁移成 v2（层→标签字符串）。"""
        if not isinstance(e, dict):
            return None
        out = {}
        try:
            if "split" in e:
                out["split"] = int(e["split"])
        except Exception:
            pass

        def conv(side):
            if not isinstance(side, dict):
                return {}
            res = {}
            for layer, v in side.items():
                if isinstance(v, dict):
                    name = self._argmax(v)
                    names = [name] if name else []
                else:
                    names = self._names(v)
                if names:
                    res[layer] = names
            return res

        whole = conv(e.get("whole"))
        left = conv(e.get("left"))
        right = conv(e.get("right"))
        if whole:
            out["whole"] = whole
        if left:
            out["left"] = left
        if right:
            out["right"] = right
        if not out:
            return None
        if whole:
            out["mode"] = "whole"
        elif left or right:
            out["mode"] = "split"
        return out

    def _flatten_entry(self, entry):
        """把旧的三层标签合并到 static 一层，并丢掉已移除的标签（坐）。"""
        for key in ("whole", "left", "right"):
            d = entry.get(key)
            if not isinstance(d, dict):
                continue
            names = []
            for layer in ("static", "dynamic", "custom"):
                names.extend(self._names(d.get(layer)))
            names = [n for n in dict.fromkeys(names) if n in config.LABELS]
            d.clear()
            if names:
                d["static"] = names

    def _load_soft(self):
        self._soft = {}
        if not self.out_dir:
            return
        try:
            with open(self._soft_path(), "r", encoding="utf-8") as f:
                d = json.load(f)
            if not isinstance(d, dict):
                return
            changed = False
            for k, v in d.items():
                m = self._migrate_entry(v)
                if m is not None:
                    before = json.dumps(m, sort_keys=True, ensure_ascii=False)
                    self._flatten_entry(m)
                    if json.dumps(m, sort_keys=True, ensure_ascii=False) != before:
                        changed = True
                    self._soft[str(k)] = m
            if changed:
                self._save_split_later()
        except Exception:
            pass

    def _save_soft(self):
        if not self.out_dir:
            return
        try:
            tmp = self._soft_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._soft, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self._soft_path())
        except OSError as exc:
            self._log("保存软标签失败：%s" % exc)

    def _save_splits(self):
        if not self.out_dir:
            return
        try:
            tmp = self._splits_path() + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({k: int(v) for k, v in self._splits.items()},
                          f, ensure_ascii=False, indent=1)
            os.replace(tmp, self._splits_path())
        except OSError as exc:
            self._log("保存时间轴失败：%s" % exc)
        self._save_soft()

    def _save_split_later(self):
        self._save_timer.start(400)

    # ------------------------------------------------------------- 实时 txt
    def _schedule_live(self, wid):
        if wid is None or self.ds is None:
            return
        self._live_wid = str(wid)
        self._live_timer.start()

    def _flush_live(self):
        if self._live_wid is None:
            return
        self._live_timer.stop()
        self._write_live()

    def _write_live(self):
        wid = self._live_wid
        self._live_wid = None
        if wid is None or self.ds is None or not self.out_dir:
            return
        try:
            ids = self.ds.df["win_id"].astype(int)
            idx = self.ds.df.index[ids == int(wid)]
            if len(idx) == 0:
                return
            win = self.ds.window(int(idx[0]))
            entry = self._soft.get(str(wid)) or {}
            if not self._has_any(entry):
                # 没标签：普通工程删 txt；连续切工程恢复成无标签 txt（仍可直接推理，不删文件）
                path = os.path.join(self.out_dir, "labels_txt",
                                    "win_%06d.txt" % int(wid))
                if self.test_mode:
                    try:
                        text = export_txt.build_text(win, {}, None, self.ds.slots)
                        tmp = path + ".tmp"
                        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                            fh.write(text)
                        os.replace(tmp, path)
                    except Exception as exc:
                        self._log("恢复无标签 txt 失败：%s" % exc)
                else:
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                return
            split = entry.get("split", self._splits.get(str(wid)))
            export_txt.write_one(self.out_dir, win, entry, split, self.ds.slots)
        except Exception as exc:
            self._log("实时保存失败：%s" % exc)

    # ------------------------------------------------------------- 软标签
    def _whole_mode(self):
        return not bool(self.ck_split.isChecked())

    def _ensure_split_mode(self):
        """用户一碰时间轴/左右段，就自动进入分左右，避免“拖了分界却存成整窗”。"""
        if self._whole_mode():
            self.ck_split.setChecked(True)
            self._side_target = -1
            self._target_buttons[-1].setChecked(True)
            self._log("已切到分左右：先点左段/右段，再点动作标签")

    def _argmax(self, d):
        if not isinstance(d, dict) or not d:
            return ""
        try:
            return max(d, key=lambda k: float(d[k]))
        except Exception:
            return ""

    @staticmethod
    def _names(v):
        """层内标签值 → 列表：支持列表 / "A+B" 字符串 / 空。"""
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v if str(x).strip()]
        return [x.strip() for x in str(v or "").split("+") if x.strip()]

    def _has_any(self, entry):
        if not isinstance(entry, dict):
            return False
        mode = soft_targets.entry_mode(entry)
        keys = ("whole",) if mode == "whole" else ("left", "right")
        for key in keys:
            d = entry.get(key) or {}
            for v in d.values():
                if isinstance(v, (list, tuple)) and v:
                    return True
                if isinstance(v, str) and v.strip():
                    return True
        return False

    def _labels_for_target(self, w):
        entry = self._soft.get(str(w["win_id"])) or {}
        if not self._whole_mode():
            key = "left" if self._side_target < 0 else "right"
            side = entry.get(key) or {}
            return {"static": self._names(side.get("static"))}
        whole = entry.get("whole") or {}
        labels = {"static": self._names(whole.get("static"))}
        if not labels["static"]:
            return {"static": self._names((w["labels"] or {}).get("static"))}
        return labels

    def _on_target_changed(self, val):
        self._side_target = int(val)
        self.timeline.set_active_side(int(val))
        self._refresh_buttons()
        w = self._win()
        if w is not None:
            self._update_strips(self._soft.get(str(w["win_id"])) or {},
                                self._whole_mode())

    def _refresh_buttons(self):
        w = self._win()
        if w is None:
            return
        self._sync_buttons(self._labels_for_target(w))

    def _update_strips(self, entry, whole):
        n = self.player.n_frames or 0
        fps = self.player.fps or 60.0
        sp = self.timeline.split_frame()
        split = None if whole else sp
        view = dict(entry) if entry else {}
        view["mode"] = "whole" if whole else "split"
        dist, has, partial = soft_targets.window_dist(view, split, n or 120)
        cap = ("整窗（按占比）0.00–%.2f s" % (n / fps)) if n else "整窗（按占比）"
        self.strip_win.set_segment(cap, dist if has else {})
        if whole:
            self.strip_left.setVisible(False)
            self.strip_right.setVisible(False)
        else:
            sides = soft_targets.side_labels(entry)
            self.strip_left.set_labels("左段 0.00–%.2f s" % (sp / fps), sides["left"])
            self.strip_right.set_labels("右段 %.2f–%.2f s" % (sp / fps, n / fps),
                                        sides["right"])
            self.strip_left.setVisible(True)
            self.strip_right.setVisible(True)
        label = soft_targets.window_label_text(view, split)
        if partial:
            label = (label + "（部分）") if label else "部分"
        self.lb_current.setText("当前标签为：" + (label or "未标注"))

    def _sync_soft_ui(self):
        w = self._win()
        if w is None:
            return
        whole = self._whole_mode()
        if not whole and self._side_target == 0:
            self._side_target = -1
        b = self._target_buttons.get(self._side_target)
        if b is not None:
            b.setChecked(True)
        self.tgt_host.setVisible(not whole)
        self.grid_host.setVisible(True)
        self._refresh_buttons()
        self._update_strips(self._soft.get(str(w["win_id"])) or {}, whole)

    def _sync_side_rows(self, entry):
        n = self.player.n_frames or 0
        fps = self.player.fps or 60.0
        sp = self.timeline.split_frame()
        self.gb_left.setTitle("左段 0.00–%.2f s" % (sp / fps))
        self.gb_right.setTitle("右段 %.2f–%.2f s" % (sp / fps, n / fps))
        sides = soft_targets.side_labels(entry)
        for cb, names in ((self.cb_left, sides["left"]),
                          (self.cb_right, sides["right"])):
            name = names[0] if names else "（无）"
            cb.blockSignals(True)
            idx = cb.findText(name)
            cb.setCurrentIndex(idx if idx >= 0 else 0)
            cb.blockSignals(False)

    def _on_side_combo(self, side):
        if self._whole_mode() or self.ds is None:
            return
        w = self._win()
        if w is None:
            return
        wid = str(w["win_id"])
        key = "left" if side < 0 else "right"
        cb = self.cb_left if side < 0 else self.cb_right
        name = cb.currentText().strip()
        entry = self._soft.setdefault(wid, {})
        target = entry.setdefault(key, {})
        target.clear()
        if name and name != "（无）":
            layer = next((l for l in config.LAYER_ORDER
                          if name in config.LABEL_GROUPS[l]), "")
            if layer:
                target[layer] = [name]
        entry["mode"] = "split"
        entry["split"] = int(self.timeline.split_frame())
        self._apply_split_index(wid)
        self._save_split_later()
        self._schedule_live(wid)
        self._sync_soft_ui()
        self._flash_saved()
        self.labelsChanged.emit()

    def _apply_split_index(self, wid):
        if self.ds is None:
            return
        entry = self._soft.get(str(wid)) or {}
        left = entry.get("left") or {}
        right = entry.get("right") or {}
        for layer in config.LAYER_ORDER:
            ln = self._names(left.get(layer))
            rn = self._names(right.get(layer))
            self.ds.set_layer_names(
                self.cur, layer, ln if (ln and set(ln) == set(rn)) else [])

    def _backfill_soft(self):
        if self.ds is None:
            return
        df = self.ds.df
        cols = [c for c in ("static_label", "dynamic_label", "custom_label")
                if c in df.columns]
        try:
            mask = df[cols].apply(lambda r: any(str(x).strip() for x in r), axis=1)
        except Exception:
            return
        changed = False
        for _, r in df[mask].iterrows():
            wid = str(int(r["win_id"]))
            if wid in self._soft:
                continue
            names = []
            for c in cols:
                val = r[c]
                if isinstance(val, str):
                    names.extend(self._names(val))
            names = [n for n in dict.fromkeys(names) if n in config.LABELS]
            if names:
                self._soft[wid] = {"mode": "whole", "whole": {"static": names}}
                changed = True
        if changed:
            self._save_split_later()

    def _on_mode_changed(self):
        if self.ck_split.isChecked():
            if self._side_target == 0:
                self._side_target = -1
            self._target_buttons[self._side_target].setChecked(True)
        else:
            self._side_target = 0
            self._target_buttons[0].setChecked(True)
        self._sync_soft_ui()

    def _update_timeline_label(self):
        n = self.player.n_frames or 0
        if n <= 0:
            self.lb_timeline.setText("无切片")
            return
        sp = self.timeline.split_frame()
        fps = self.player.fps or 60.0
        left = sp / fps
        right = max(0, n - sp) / fps
        self.lb_timeline.setText("分界 %.2f s · 左 %.2f / 右 %.2f · 第 %d/%d 帧"
                                 % (sp / fps, left, right, sp, n))

    def _on_split_changed(self, frame):
        self._update_timeline_label()
        if self._cur_win_id is not None:
            self._splits[str(self._cur_win_id)] = int(frame)
            entry = self._soft.get(str(self._cur_win_id))
            if entry is not None:
                entry["split"] = int(frame)
            self._save_split_later()
            if entry is not None and self._has_any(entry):
                self._schedule_live(self._cur_win_id)
        self._update_strips(self._soft.get(str(self._cur_win_id)) or {},
                            self._whole_mode())
        self._pending_preview = int(frame)
        self._preview_timer.start()

    def _do_preview(self):
        if self._pending_preview is None:
            return
        f = self._pending_preview
        self._pending_preview = None
        self.player.pause()
        self.player.preview_frame(f)
        self._sync_play()

    def _on_split_drag(self):
        self._ensure_split_mode()
        self.player.pause()
        self._sync_play()

    def _step_split(self, delta):
        self._ensure_split_mode()
        fine = bool(QApplication.keyboardModifiers() & Qt.ShiftModifier)
        self.timeline.step(delta, fine=fine)

    def _on_play_side(self, side):
        self._ensure_split_mode()
        n = self.player.n_frames or 0
        if n <= 0:
            return
        self._preview_timer.stop()
        self._pending_preview = None
        sp = self.timeline.split_frame()
        if side < 0:
            if sp <= 0:
                self._log("左段为空（游标在 0 s）")
                return
            self.player.play_segment(0, sp - 1)
        else:
            if sp >= n - 1:
                self._log("右段为空（游标在末尾）")
                return
            self.player.play_segment(sp, n - 1)
        self.timeline.set_active_side(side)
        self._side_target = int(side)
        self._target_buttons[self._side_target].setChecked(True)
        self._refresh_buttons()
        self._sync_play()

    def _on_full_play(self):
        self._preview_timer.stop()
        self._pending_preview = None
        self.player.clear_segment()
        self.timeline.set_active_side(0)
        if self.player.cap is not None:
            self.player.play()
        self._sync_play()

    def _flash_saved(self, text="已保存 ✓"):
        self.lb_saved.setText(text)
        QTimer.singleShot(1000, lambda: self.lb_saved.setText(""))

    def _sync_play(self):
        self.b_play.setText("⏸ 暂停" if self.player.playing else "▶ 播放")

    def _toggle_play(self):
        self.player.toggle()
        self._sync_play()

    def _on_speed(self):
        try:
            self.player.set_speed(self.cb_speed.currentData() or 1.0)
        except Exception:
            pass

    def _refresh_progress(self):
        if self.ds is None or not len(self.ds):
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setFormat("0.0%  ·  0 / 0")
            self.lb_pct.setText("0.0%")
            self.lb_counts.setText("已标 0 · 未标 0")
            self.lb_badge.setText("已标 0 / 0")
            return
        try:
            st = self.ds.summary()
        except Exception:
            return
        n = st["n"]
        cols = [config.LAYER_COLUMNS[k] for k in config.LAYER_ORDER]
        try:
            mask = self.ds.df[cols].apply(
                lambda r: any(str(x).strip() for x in r), axis=1)
            idx_ids = set(self.ds.df.loc[mask, "win_id"].astype(int).astype(str))
        except Exception:
            idx_ids = set()
        soft_ids = {k for k, v in self._soft.items() if self._has_any(v)}
        labeled = len(idx_ids | soft_ids)
        trans = 0
        for wid, v in self._soft.items():
            sp = v.get("split", self._splits.get(wid))
            if soft_targets.boundary_info(v, sp)["has"]:
                trans += 1
        pct = (100.0 * labeled / n) if n else 0.0
        self.progress.setRange(0, max(1, n))
        self.progress.setValue(labeled)
        self.progress.setFormat("%.1f%%  ·  %d / %d" % (pct, labeled, n))
        self.lb_pct.setText("%.1f%%" % pct)
        if trans:
            self.lb_counts.setText("已标 %d · 其中过渡 %d · 未标 %d"
                                   % (labeled, trans, n - labeled))
        else:
            self.lb_counts.setText("已标 %d · 未标 %d" % (labeled, n - labeled))
        self.lb_badge.setText("已标 %d / %d" % (labeled, n))
        self.b_unlabeled.setText("跳到未标 (%d)" % (n - labeled))
        layer_wins = {layer: set() for layer in config.LAYER_ORDER}
        for wid, v in self._soft.items():
            if not self._has_any(v):
                continue
            mode = soft_targets.entry_mode(v)
            sides = ([v.get("whole") or {}] if mode == "whole"
                     else [v.get("left") or {}, v.get("right") or {}])
            for side in sides:
                for layer in config.LAYER_ORDER:
                    if self._names(side.get(layer)):
                        layer_wins[layer].add(wid)
        for layer in config.LAYER_ORDER:
            c = self.chips.get(layer)
            if c is not None:
                c.setText("%s %d" % (config.LAYER_LABELS[layer], len(layer_wins[layer])))
        w = self._win()
        if w is not None:
            cols = [config.LAYER_COLUMNS[k] for k in config.LAYER_ORDER]
            sub = self.ds.df[self.ds.df["video_name"] == w["video_name"]]
            try:
                mask = sub[cols].fillna("").astype(str).apply(
                    lambda r: any(x.strip() for x in r), axis=1)
                idx_lab = set(sub.loc[mask, "win_id"].astype(int).astype(str))
            except Exception:
                idx_lab = set()
            vmap = dict(zip(self.ds.df["win_id"].astype(int).astype(str),
                            self.ds.df["video_name"]))
            soft_video = {wid for wid in soft_ids if vmap.get(wid) == w["video_name"]}
            self.lb_video_progress.setText("当前视频 %d / %d"
                                           % (len(idx_lab | soft_video), len(sub)))

    def set_dataset(self, out_dir):
        self.out_dir = os.path.abspath(out_dir)
        if hasattr(self, "ed_out_dir"):
            self.ed_out_dir.setText(self.out_dir)
        ip = os.path.join(self.out_dir, INDEX_NAME)
        if not os.path.isfile(ip):
            self._log("缺少索引：%s" % ip)
            return
        # 连续切工程：标签区照常可用（可标注可不标注），TEST_MODE.json 仅作隔离标记
        self.test_mode = os.path.isfile(os.path.join(self.out_dir, "TEST_MODE.json"))
        if hasattr(self, "grid_host"):
            self.grid_host.setEnabled(True)
        if hasattr(self, "ck_split"):
            self.ck_split.setEnabled(True)
        if hasattr(self, "sub_label"):
            self.sub_label.setText(
                "连续 2 s 窗 · 无标签 txt 可直接推理 · 也可打标后用 ④ 页看一致/不一致"
                if self.test_mode else
                "2 秒窗 / 1 秒步长 · 1–9 打标 · 0 清当前目标 · A/D 翻窗 · 空格播放")
        self._cur_win_id = None
        self._live_timer.stop()
        self._live_wid = None
        self._load_splits()
        self._load_soft()
        self.timeline.setEnabled(False)
        data = ""
        try:
            import json
            with open(os.path.join(self.out_dir, META_NAME), "r", encoding="utf-8") as f:
                self.meta = json.load(f)
            data = self.meta.get("data", {}).get("path", "")
        except Exception:
            self.meta = {}
        self.vmap = {v["name"]: v["path"] for v in self.meta.get("videos") or []}
        self.vmeta = {v["name"]: v for v in self.meta.get("videos") or []}
        self.window_sec = float(self.meta.get("window_sec", config.DEFAULT_WINDOW_SEC))
        try:
            self.ds = loader.WindowIndex(ip, data if data and os.path.isfile(data) else None)
        except Exception as exc:
            QMessageBox.critical(self, "加载失败", "%s" % exc)
            return
        self.cur = 0
        # 从第一个 ok 窗开始，避免一进来就是视频边界的短窗
        try:
            ok = self.ds.df.index[self.ds.df["quality"] == "ok"]
            if len(ok):
                self.cur = int(ok[0])
        except Exception:
            pass
        self._log("加载：%d 窗；数据：%s" % (len(self.ds), data or "（未加载）"))
        self._backfill_soft()
        self.sp_goto.setRange(0, max(0, len(self.ds) - 1))
        self.update_view(autoplay=True)

    def _win(self):
        if self.ds is None or not len(self.ds):
            return None
        return self.ds.window(self.cur)

    def _sync_buttons(self, labels):
        for layer, name, b in self.btns:
            b.setChecked(name in (labels.get(layer) or []))

    def update_view(self, autoplay=False):
        w = self._win()
        if w is None:
            self.lb_win.setText("win -")
            self.lb_time.setText("（未加载索引）")
            return
        if self._cur_win_id is not None and str(w["win_id"]) != str(self._cur_win_id):
            self._flush_live()
        entry = self._soft.get(str(w["win_id"])) or {}
        want_split = soft_targets.entry_mode(entry) == "split"
        if bool(self.ck_split.isChecked()) != want_split:
            self.ck_split.blockSignals(True)
            self.ck_split.setChecked(want_split)
            self.ck_split.blockSignals(False)
        self._refresh_buttons()
        self.sp_goto.blockSignals(True)
        self.sp_goto.setValue(int(self.cur))
        self.sp_goto.blockSignals(False)
        self.b_prev.setEnabled(self.cur > 0)
        self.b_next.setEnabled(self.cur < len(self.ds) - 1)

        t1 = str(w["t_start"]).split(" ")[-1]
        t2 = str(w["t_end"]).split(" ")[-1]
        self.lb_win.setText("win %d" % w["win_id"])
        self.lb_time.setText("%s → %s · %s" % (t1, t2, w["video_name"]))
        q = w["quality"]
        qtext = {"ok": "满点", "pad": "缺 %d" % w["n_missing"],
                 "short": "缺 %d" % w["n_missing"]}.get(q, q)
        self.lb_quality.setText(qtext)
        self.lb_quality.setProperty("quality", q)
        ui_theme.repolish(self.lb_quality)
        self.lb_meta.setText("行 %d–%d · 缺 %d · 标签：%s"
                             % (w["row_start"], w["row_end"], w["n_missing"],
                                w["label_text"] or "未标"))
        self._refresh_progress()

        clip = slicer.clip_path(self.out_dir, w["win_id"])
        if not os.path.isfile(clip):
            self._make_clip(w, clip)
        same = False
        if os.path.isfile(clip):
            # 同一个片不重复 load（打标签时不要打断播放）；换窗才重载
            same = (getattr(self.player, "path", None) == clip
                    and getattr(self.player, "cap", None) is not None)
            self.player.set_loop(self.ck_loop.isChecked())
            if same:
                if autoplay:
                    self.player.play()
            elif self.player.load(clip) and autoplay:
                self.player.play()
        self._cur_win_id = w["win_id"]
        n = self.player.n_frames or 0
        if os.path.isfile(clip) and n > 0:
            self.timeline.setEnabled(True)
            self.timeline.set_clip(n, self.player.fps)
            sp = self._splits.get(str(w["win_id"]))
            if sp is None:
                sp = int(round(n / 2.0))
            self.timeline.set_split(sp)
            if not same:
                self.timeline.set_active_side(0)
            self._update_timeline_label()
        else:
            self.timeline.setEnabled(False)
            self.lb_timeline.setText("无切片")
        self._sync_soft_ui()
        self._sync_play()

    def _make_clip(self, w, clip):
        src = self.vmap.get(w["video_name"], "")
        if not src or not os.path.isfile(src):
            self.player.setText("（缺源视频：%s）" % w["video_name"])
            return
        self.lb_saved.setText("切片中…")
        QApplication.processEvents()
        # 单窗懒切也锁频：空闲显卡在 P5/P8 时一片要 4–9 s，锁 SM+显存后约 1 s
        use_lock = bool(getattr(config, "SLICE_GPU_LOCK", True))
        if use_lock:
            slicer.lock_gpu_clocks(True)
        try:
            slicer.slice_one(src, int(w["video_offset_ms"]), self.window_sec, clip,
                             height=(self.vmeta.get(w["video_name"]) or {}).get("height"))
            self._flash_saved("切片完成 ✓")
        except Exception as exc:
            self._log("切片失败 win %d：%s" % (w["win_id"], exc))
        finally:
            if use_lock:
                slicer.unlock_gpu_clocks()

    def on_layer_label(self, layer, name):
        w = self._win()
        if w is None or self.ds is None:
            return
        wid = str(w["win_id"])
        entry = self._soft.setdefault(wid, {})
        whole = self._whole_mode()
        if whole:
            target = entry.setdefault("whole", {})
        else:
            if self._side_target == 0:
                self._side_target = -1
            key = "left" if self._side_target < 0 else "right"
            target = entry.setdefault(key, {})
        names = self._names(target.get("static"))
        if name in names:
            names.remove(name)
        else:
            names.append(name)
        if names:
            target["static"] = names
        else:
            target.pop("static", None)
        if whole:
            entry["mode"] = "whole"
            try:
                self.ds.set_layer_names(self.cur, "static", names)
            except Exception as exc:
                QMessageBox.critical(self, "保存失败", str(exc))
                return
        else:
            entry["mode"] = "split"
            entry["split"] = int(self.timeline.split_frame())
            self._apply_split_index(wid)
        self._save_split_later()
        self.update_view()
        self._schedule_live(wid)
        self._flash_saved()
        self.labelsChanged.emit()

    def on_clear_all(self):
        w = self._win()
        if self.ds is None or w is None:
            return
        wid = str(w["win_id"])
        entry = self._soft.setdefault(wid, {})
        entry["whole"] = {}
        entry["left"] = {}
        entry["right"] = {}
        entry["mode"] = "whole"
        self.ds.clear_all(self.cur)
        self._save_split_later()
        self.update_view()
        self._schedule_live(wid)
        self._flash_saved("已清空")
        self.labelsChanged.emit()

    def on_clear_layer(self):
        w = self._win()
        if self.ds is None or w is None:
            return
        wid = str(w["win_id"])
        entry = self._soft.setdefault(wid, {})
        if self._whole_mode():
            entry.setdefault("whole", {}).pop("static", None)
            self.ds.set_layer_names(self.cur, "static", [])
        else:
            key = "left" if self._side_target < 0 else "right"
            entry.setdefault(key, {}).pop("static", None)
            self._apply_split_index(wid)
        self._save_split_later()
        self.update_view()
        self._schedule_live(wid)
        self._flash_saved("已清空当前目标")
        self.labelsChanged.emit()

    def on_clear_target(self):
        if self._whole_mode():
            self.on_clear_all()
        else:
            self.on_clear_layer()

    def jump(self, delta):
        if self.ds is None:
            return
        self.cur = max(0, min(len(self.ds) - 1, self.cur + int(delta)))
        self.update_view(autoplay=True)

    def jump_unlabeled(self):
        if self.ds is None:
            return
        n = len(self.ds)
        for k in range(1, n + 1):
            i = (self.cur + k) % n
            win = self.ds.window(i)
            wid = str(win["win_id"])
            if (not any(win["labels"].values())
                    and not self._has_any(self._soft.get(wid))):
                self.cur = i
                self.update_view(autoplay=True)
                return
        self._log("全部已标。")

    def _save_hint(self):
        self._log("标签已自动保存（每次点击即写索引）")
        self._flash_saved()
        self.update_view()

    def goto(self, win_id):
        if self.ds is None:
            return
        self.cur = max(0, min(len(self.ds) - 1, int(win_id)))
        self.update_view(autoplay=True)


# ---------------------------------------------------------------- 主窗口
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = config.load_settings()
        self.setWindowTitle("滑窗标注 v6 · 标注 / 推理 / 训练日志")
        self.resize(1440, 900)
        self.setMinimumSize(1180, 720)
        self.tabs = QTabWidget()
        self.tab_build = TabBuild(self.settings)
        self.tab_report = TabReport(self.settings)
        self.tab_label = TabLabel(self.settings)
        self.tab_infer = tab_infer.TabInfer(self.settings)
        self.tab_history = tab_history.TabHistory(self.settings)
        self.tabs.addTab(self.tab_build, "① 数据 / 视频")
        self.tabs.addTab(self.tab_report, "② 切分报告")
        self.tabs.addTab(self.tab_label, "③ 标注")
        self.tabs.addTab(self.tab_infer, "④ 模型推理")
        self.tabs.addTab(self.tab_history, "⑤ 训练日志")
        self.setCentralWidget(self.tabs)
        self.tab_build.built.connect(self.on_built)
        self.tab_report.jump.connect(self.tab_label.goto)
        self.tab_report.jump.connect(lambda _: self.tabs.setCurrentWidget(self.tab_label))
        self.tab_report.slicing.connect(self._on_slicing)
        self.tab_label.labelsChanged.connect(self.tab_report.on_labels_changed)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.statusBar().showMessage("就绪 · 2s 窗 / 1s 步长 · 单层动作 1–9 · 0 清当前目标")

    def _on_slicing(self, busy):
        # 批量切片前释放标注播放器的解码器，避免它占着 NVDEC/CPU 和切片抢资源
        if busy:
            self.tab_label.player.release()

    def _tab_changed(self, idx):
        if idx == 1 and getattr(self.tab_report, "_dirty", False):
            self.tab_report.reload_labels()
        # 进入标注页时，如果还没数据集，就按“标注目录”输入框自动加载
        if idx == 2 and getattr(self.tab_label, "ds", None) is None:
            p = self.tab_label.ed_out_dir.text().strip().strip('"')
            if p and os.path.isfile(os.path.join(os.path.abspath(p), INDEX_NAME)):
                self.tab_label.set_dataset(os.path.abspath(p))
        # 离开标注页就释放播放器；回来时按需重新加载
        if idx != 2:
            self.tab_label.player.release()
        elif getattr(self.tab_label.player, "cap", None) is None:
            self.tab_label.update_view(autoplay=True)
        # ④/⑤ 页懒激活：每次切到该页刷新只读扫描（模型/日志会随训练更新）
        if idx == 3:
            self.tab_infer.on_activated()
        elif idx == 4:
            self.tab_history.on_activated()

    def on_built(self, out_dir):
        self.tab_report.load(out_dir)
        self.tab_label.set_dataset(out_dir)
        self.tabs.setCurrentWidget(self.tab_report)

    def closeEvent(self, ev):
        try:
            self.tab_label._flush_live()
            self.tab_label._save_splits()
        except Exception:
            pass
        try:
            self.tab_infer.shutdown()
        except Exception:
            pass
        s = dict(self.settings)
        s.update(data_file=self.tab_build.ed_data.text().strip(),
                 video_dir=self.tab_build.ed_video.text().strip(),
                 out_dir=self.tab_build.ed_out.text().strip(),
                 window_sec=int(self.tab_build.sp_window.value()),
                 stride_sec=int(self.tab_build.sp_stride.value()),
                 gpu=bool(self.tab_report.ck_gpu.isChecked()),
                 test_mode=bool(self.tab_build.ck_test.isChecked()),
                 last_out=self.tab_report.out_dir)
        config.save_settings(s)
        super().closeEvent(ev)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="构造窗口后自动关闭（冒烟）")
    ap.add_argument("--out", default="", help="--smoke 时加载的数据集目录")
    ap.add_argument("--tab", type=int, default=None,
                    help="启动后切到指定页索引（0–4，离屏冒烟/截图用）")
    args = ap.parse_args(argv)

    config.ensure_dirs()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(ui_theme.QSS)
    win = MainWindow()
    win.show()
    start = args.out or (win.settings.get("last_out") or "")
    if start and os.path.isfile(os.path.join(start, INDEX_NAME)):
        def _start(s=start):
            win.on_built(s)
            win.tabs.setCurrentWidget(win.tab_label)
        QTimer.singleShot(0, _start)
    if args.tab is not None:
        QTimer.singleShot(0, lambda: win.tabs.setCurrentIndex(max(0, min(4, args.tab))))
    if args.smoke:
        QTimer.singleShot(800, app.quit)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
