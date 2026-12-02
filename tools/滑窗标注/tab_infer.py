# -*- coding: utf-8 -*-
"""④ 模型推理页：labels_txt 单窗 → 原表行号重建 → 子进程推理 → 结果展示。

本 GUI 进程（anaconda base，**没有可用 torch**）只负责选窗与展示：
    labels_txt/win_XXXXXX.txt
        → night_imu.downstream.registry 解析 txt / 定位原表 / 校验行号
        → 组装 argv（config.infer_argv）
        → QThread 里 subprocess 调 DL2027 python（-m night_imu.downstream infer）
        → 读结果 JSON（ok/txt/window/prediction/warnings/env）渲染成页面。

设计口径（见 README「④ 模型推理页」）：
- 只读项目数据：不写回 txt、不写 npy、不落项目内临时文件（临时目录用 %TEMP%）；
- 原表只由 txt 的 row_start/row_end 行号重建，解析失败时允许页面手动改选 CSV；
- 一次只跑一个推理；关闭窗口时 shutdown() 终止在跑的 QThread。
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import tempfile
import time
import traceback

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import config
import slicer
import ui_theme
import video_player

config.ensure_code_on_path()

try:
    from night_imu.downstream import registry
except Exception as _exc:                      # pragma: no cover - 页面降级提示
    registry = None
    _REGISTRY_IMPORT_ERROR = _exc
else:
    _REGISTRY_IMPORT_ERROR = None

try:
    from night_imu.labels import map_labels, split_labels
except Exception:                             # pragma: no cover - 无 numpy 时只显示原始标签
    map_labels = None
    split_labels = None


INFER_TIMEOUT_S = 120
BATCH_TIMEOUT_S = 3600          # 批量推理：整文件夹可能上千窗，给足超时
PROBE_TIMEOUT_S = 40

# 状态徽章：留出折可信（绿）/ 参与训练乐观（橙）/ 域外未见过（灰）/ 未知（灰）
VIDEO_STATUS = {
    "honest": ("留出折·可信", ui_theme.OK),
    "seen": ("参与训练·乐观", ui_theme.WARN),
    "unseen": ("域外·未见过", ui_theme.FAINT),
    "unknown": ("未知", ui_theme.FAINT),
}

_CN_NUM = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五",
           6: "六", 7: "七", 8: "八", 9: "九", 10: "十"}

_VIDEO_ID_RE = re.compile(r"_(\d{4})_D", re.IGNORECASE)


# ------------------------------------------------------------------ 小工具
def _fmt_f1(value):
    try:
        if value is None:
            return "—"
        return "%.4f" % float(value)
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(value):
    try:
        return "%.1f%%" % (float(value) * 100.0)
    except (TypeError, ValueError):
        return "—"


def _fmt_elapsed(value):
    try:
        return "%.2f s" % float(value)
    except (TypeError, ValueError):
        return "—"


def _video_short(name):
    """DJI_20261105144555_0007_D.MP4 → 0007（下拉框显示用）。"""
    m = _VIDEO_ID_RE.search(str(name or ""))
    if m:
        return m.group(1)
    base = os.path.basename(str(name or ""))
    return os.path.splitext(base)[0] or "—"


def _short(text, limit=96):
    text = str(text or "")
    if len(text) <= limit:
        return text
    keep = max(8, (limit - 1) // 2)
    return text[:keep] + "…" + text[-keep:]


def _class_count_text(num_classes):
    try:
        n = int(num_classes)
    except (TypeError, ValueError):
        n = 0
    if n <= 0:
        return "? 类"
    return "%s类" % _CN_NUM.get(n, str(n))


def _tail_lines(text, limit=20):
    """只保留末尾 limit 行（stderr 摘要，避免刷屏）。"""
    lines = [ln for ln in str(text or "").replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""
    return "\n".join(lines[-limit:])


def _chunk_style(color):
    """概率条 chunk 专属颜色（ui_theme.bar_style 只适合纯色块，这里要覆盖 QSS 渐变）。"""
    return ("QProgressBar::chunk { background: %s; border-radius: 6px; }"
            % (color or ui_theme.ACCENT))


def _group_text(group):
    """实验下拉：family_label · ARCH · 9ch · 五类 · v6（11/05）。"""
    if str(group.get("arch") or "") == "random_forest":
        ch = "81 维特征"
    else:
        ch = "%sch" % (group.get("in_ch") or "?")
    parts = [
        str(group.get("family_label") or "?"),
        ui_theme.arch_label(group.get("arch") or ""),
        ch,
        _class_count_text(group.get("num_classes")),
        str(group.get("dataset") or "未知"),
    ]
    text = " · ".join(parts)
    if not group.get("supported"):
        text = "! " + text
    return text


def _entry_text(entry):
    """折下拉：折 0007（test 0007 · 384 窗 · fixed 0.1617）/ 单跑 best.pt。"""
    if entry.get("deployed"):
        bits = [str(entry.get("kind") or "?").upper(),
                "%d 类" % int(entry.get("num_classes") or 0)]
        if entry.get("test_fixed_f1") is not None:
            bits.append("fixed %s" % _fmt_f1(entry["test_fixed_f1"]))
        try:
            support = int(entry.get("test_support") or 0)
        except (TypeError, ValueError):
            support = 0
        if support > 0:
            bits.append("%d 窗" % support)
        return "槽位 %s（%s）" % (entry.get("slot_key") or "?", " · ".join(bits))
    fold = str(entry.get("fold") or "")
    if fold:
        head = "折 %s" % fold
        bits = []
        short = _video_short(entry.get("test_video"))
        if short and short != "—":
            bits.append("test %s" % short)
        try:
            support = int(entry.get("test_support") or 0)
        except (TypeError, ValueError):
            support = 0
        if support > 0:
            bits.append("%d 窗" % support)
        if entry.get("test_fixed_f1") is not None:
            bits.append("fixed %s" % _fmt_f1(entry.get("test_fixed_f1")))
        text = "%s（%s）" % (head, " · ".join(bits)) if bits else head
    else:
        text = "单跑 best.pt"
        extra = []
        if entry.get("test_fixed_f1") is not None:
            extra.append("fixed %s" % _fmt_f1(entry.get("test_fixed_f1")))
        try:
            support = int(entry.get("test_support") or 0)
        except (TypeError, ValueError):
            support = 0
        if support > 0:
            extra.append("%d 窗" % support)
        if extra:
            text += "（%s）" % " · ".join(extra)
    if entry.get("legacy"):
        text = "旧产物 · " + text
    return text


def _value_key(value):
    """settings/条目 id 用：保证是 str。"""
    return value if isinstance(value, str) else ""


# ------------------------------------------------------------------ 线程
class _InferWorker(QThread):
    """在后台线程里跑推理子进程（GUI 线程不阻塞、不 import torch）。"""

    done = Signal(object)

    def __init__(self, argv, cwd, env, timeout=INFER_TIMEOUT_S, parent=None):
        super().__init__(parent)
        self.argv = list(argv)
        self.cwd = cwd
        self.env = dict(env or {})
        self.timeout = int(timeout)
        self.out_json = argv[argv.index("--out") + 1] if "--out" in argv else ""

    @staticmethod
    def _as_text(value):
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
        return str(value)

    def run(self):
        payload = {
            "out_json": self.out_json,
            "returncode": None,
            "timed_out": False,
            "error": "",
            "stdout": "",
            "stderr": "",
            "elapsed": 0.0,
        }
        t0 = time.time()
        try:
            proc = subprocess.run(
                self.argv, cwd=self.cwd, env=self.env,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=self.timeout, creationflags=config.CREATE_NO_WINDOW,
            )
            payload["returncode"] = proc.returncode
            payload["stdout"] = proc.stdout or ""
            payload["stderr"] = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            payload["timed_out"] = True
            payload["stdout"] = self._as_text(getattr(exc, "stdout", ""))
            payload["stderr"] = self._as_text(getattr(exc, "stderr", ""))
            payload["error"] = "推理超时（> %d s 已终止）" % self.timeout
        except Exception as exc:               # 启动失败 / 解释器不存在等
            payload["error"] = "启动推理子进程失败：%s" % exc
            payload["stderr"] = traceback.format_exc(limit=3)
        payload["elapsed"] = round(time.time() - t0, 2)
        self.done.emit(payload)


class _ProbeWorker(QThread):
    """后台探测推理解释器（import torch 约 3–8 s，不卡界面）。"""

    done = Signal(object)

    def __init__(self, python_path, parent=None):
        super().__init__(parent)
        self.python_path = str(python_path or "")

    def run(self):
        try:
            info = config.probe_infer_python(self.python_path, timeout=PROBE_TIMEOUT_S)
        except Exception as exc:               # pragma: no cover - 防御
            info = {"ok": False, "python": self.python_path, "torch": "",
                    "cuda": False, "error": str(exc)}
        self.done.emit(info)


# ------------------------------------------------------------------ 页面
class TabInfer(QWidget):
    """④ 模型推理页（main.py 构造：TabInfer(settings)）。"""

    status = Signal(str)

    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.settings = settings if isinstance(settings, dict) else {}

        self._models = []              # registry.discover_models()
        self._groups = []              # registry.group_models()
        self._entries_by_id = {}
        self._models_loaded = False
        self._model_error = ""

        self._txt_path = ""
        self._txt_meta = None
        self._media_path = ""
        self._media_error = None
        self._data_csv = ""            # 页面手动改选的原始 CSV（覆盖 index_meta）

        self._worker = None
        self._probe_worker = None
        self._running = False
        self._probing = False

        self._last_result = None
        self._last_json_text = ""
        self._pending_model_id = ""

        # ---- 批量推理 / 逐窗浏览状态 ----
        self._infer_mode = "single"        # single / batch
        self._batch_dir = ""               # 批量模式的 txt 文件夹
        self._batch_out_dir = ""           # 本次批量结果目录
        self._batch_progress_path = ""
        self._batch_worker = None
        self._batch_running = False
        self._nav_rows = []                # 逐窗浏览列表（批量=结果行；单窗=目录内 txt）
        self._nav_idx = -1
        self._nav_project = ""             # 小视频所在工程目录
        self._nav_txt_dir = ""             # 单窗模式已扫描过的 txt 目录
        self._batch_label_names = []
        self._batch_summary = {}
        self._batch_timer = QTimer(self)
        self._batch_timer.setInterval(400)
        self._batch_timer.timeout.connect(self._poll_batch_progress)

        self._copy_timer = QTimer(self)
        self._copy_timer.setSingleShot(True)
        self._copy_timer.setInterval(1600)
        self._copy_timer.timeout.connect(self._reset_copy_text)

        self._build_ui()
        self._load_projects()
        self._restore_settings()
        self._reset_result_view()
        self._update_start_enabled()

    # ------------------------------------------------------------- 界面
    @staticmethod
    def _card():
        frame = QFrame()
        frame.setObjectName("card")
        return frame

    @staticmethod
    def _divider():
        line = QFrame()
        line.setObjectName("divider")
        line.setFixedHeight(1)
        return line

    @staticmethod
    def _section_title(text):
        label = QLabel(text)
        label.setObjectName("h2")
        return label

    def _kv_panel(self, title, rows):
        """详情小面板：标题 + key/value 网格；返回 (host, 值 label dict)。"""
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        if title:
            head = QLabel(title)
            head.setObjectName("sectionHint")
            lay.addWidget(head)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        values = {}
        for row, (key, text) in enumerate(rows):
            k = QLabel(text)
            k.setObjectName("faint")
            k.setMinimumWidth(92)
            k.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            v = QLabel("—")
            v.setObjectName("logDetail")
            v.setWordWrap(True)
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(k, row, 0)
            grid.addWidget(v, row, 1)
            values[key] = v
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        return host, values

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(12)

        # ---------------- 左列：选窗 / 数据源 / 模型 / 推理环境（宽约 560）
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setFixedWidth(574)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setObjectName("inferLeftScroll")
        left_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        left_host = QWidget()
        left_host.setObjectName("inferLeft")
        left_host.setStyleSheet("QWidget#inferLeft { background: transparent; }")
        left = QVBoxLayout(left_host)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(10)

        left.addWidget(self._build_txt_card())
        left.addWidget(self._build_data_card())
        left.addWidget(self._build_model_card())
        left.addWidget(self._build_env_card())
        left.addStretch(1)
        left_scroll.setWidget(left_host)
        left_scroll.viewport().setAutoFillBackground(False)
        left_host.setAutoFillBackground(False)
        root.addWidget(left_scroll, 0)

        # ---------------- 右列：上「视频 + 当前窗结果」/ 下「全部结果 + 概率分布」
        root.addWidget(self._build_right_panel(), 1)

    # ---- 左 1：标注 txt
    def _build_txt_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self._section_title("标注 txt"))
        head.addStretch(1)
        self.lb_txt_state = QLabel("未选择")
        self.lb_txt_state.setObjectName("sectionHint")
        head.addWidget(self.lb_txt_state)
        lay.addLayout(head)

        # ---- 推理模式：单独（一个 txt）/ 批量（整个文件夹）----
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)
        mode_label = QLabel("模式")
        mode_label.setObjectName("hint")
        self.rb_single = QRadioButton("单独推理")
        self.rb_batch = QRadioButton("批量推理（整个文件夹）")
        self.rb_single.setChecked(True)
        self.rb_single.toggled.connect(self._on_mode_changed)
        mode_row.addWidget(mode_label)
        mode_row.addWidget(self.rb_single)
        mode_row.addWidget(self.rb_batch)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)

        batch_row = QHBoxLayout()
        batch_row.setSpacing(6)
        self.ed_batch = QLineEdit()
        self.ed_batch.setObjectName("path")
        self.ed_batch.setPlaceholderText("含 win_*.txt 的文件夹（如 <工程>/labels_txt）")
        self.ed_batch.setEnabled(False)
        self.ed_batch.editingFinished.connect(self._on_batch_dir_edited)
        self.b_batch = QPushButton("浏览…")
        self.b_batch.setEnabled(False)
        self.b_batch.setToolTip("选择全是 txt 的文件夹，批量推理会跑完里面所有 win_*.txt")
        self.b_batch.clicked.connect(self._pick_batch_dir)
        batch_row.addWidget(self.ed_batch, 1)
        batch_row.addWidget(self.b_batch)
        lay.addLayout(batch_row)
        self.lb_batch_dir = QLabel("批量模式：选文件夹后点「开始批量推理」")
        self.lb_batch_dir.setObjectName("faint")
        self.lb_batch_dir.setWordWrap(True)
        lay.addWidget(self.lb_batch_dir)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self.ed_txt = QLineEdit()
        self.ed_txt.setObjectName("path")
        self.ed_txt.setPlaceholderText("labels_txt/win_XXXXXX.txt")
        self.ed_txt.editingFinished.connect(
            lambda: self.load_txt(self.ed_txt.text(), user=True))
        self.b_txt = QPushButton("浏览…")
        self.b_txt.setToolTip("选择 labels_txt 下的单窗 txt")
        self.b_txt.clicked.connect(self._pick_txt)
        row1.addWidget(self.ed_txt, 1)
        row1.addWidget(self.b_txt)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        proj_label = QLabel("最近工程")
        proj_label.setObjectName("hint")
        self.cb_project = QComboBox()
        self.cb_project.setObjectName("filter")
        self.cb_project.currentIndexChanged.connect(self._on_project_changed)
        self.b_pick = QPushButton("选择 txt…")
        self.b_pick.setToolTip("从当前标注工程的 labels_txt 里选一个窗")
        self.b_pick.clicked.connect(self._pick_project_txt)
        row2.addWidget(proj_label)
        row2.addWidget(self.cb_project, 1)
        row2.addWidget(self.b_pick)
        lay.addLayout(row2)

        self.lb_txt_info = QLabel("选择 txt 后显示 win / 视频 / 时间 / quality / 真值")
        self.lb_txt_info.setObjectName("logDetail")
        self.lb_txt_info.setWordWrap(True)
        self.lb_txt_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lb_txt_info.setMinimumHeight(58)
        self.lb_txt_info.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        lay.addWidget(self.lb_txt_info)
        return card

    # ---- 左 2：数据源（txt 行号 → 原表）
    def _build_data_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self._section_title("数据源"))
        head.addStretch(1)
        self.lb_data_tag = QLabel("由 txt 行号重建 · 未使用 npy")
        self.lb_data_tag.setObjectName("sectionHint")
        head.addWidget(self.lb_data_tag)
        lay.addLayout(head)

        self.lb_data_path = QLabel("—")
        self.lb_data_path.setObjectName("hint")
        self.lb_data_path.setWordWrap(True)
        self.lb_data_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.lb_data_path)

        self.lb_data_range = QLabel("")
        self.lb_data_range.setObjectName("faint")
        self.lb_data_range.setWordWrap(True)
        lay.addWidget(self.lb_data_range)

        self.lb_data_error = QLabel("")
        self.lb_data_error.setWordWrap(True)
        self.lb_data_error.setStyleSheet("color: %s; font-size: 12px;" % ui_theme.WARN)
        self.lb_data_error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lb_data_error.setVisible(False)
        lay.addWidget(self.lb_data_error)

        self.lb_candidates = QLabel("")
        self.lb_candidates.setWordWrap(True)
        self.lb_candidates.setStyleSheet("color: %s; font-size: 11px;" % ui_theme.FAINT)
        self.lb_candidates.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lb_candidates.setVisible(False)
        lay.addWidget(self.lb_candidates)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.b_csv = QPushButton("改选原始 CSV…")
        self.b_csv.setToolTip("txt 的 index_meta 失效/有歧义时，手动指定原始会话表")
        self.b_csv.clicked.connect(self._pick_csv)
        self.b_auto_csv = QPushButton("恢复自动解析")
        self.b_auto_csv.setObjectName("ghost")
        self.b_auto_csv.clicked.connect(self._clear_csv)
        self.b_auto_csv.setVisible(False)
        row.addWidget(self.b_csv)
        row.addWidget(self.b_auto_csv)
        row.addStretch(1)
        lay.addLayout(row)
        return card

    # ---- 左 3：模型（实验 / 折 / 状态徽章）
    def _build_model_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self._section_title("模型"))
        head.addStretch(1)
        self.lb_model_count = QLabel("未扫描")
        self.lb_model_count.setObjectName("sectionHint")
        head.addWidget(self.lb_model_count)
        lay.addLayout(head)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        lab1 = QLabel("实验")
        lab1.setObjectName("hint")
        lab1.setFixedWidth(32)
        self.cb_group = QComboBox()
        self.cb_group.setObjectName("filter")
        self.cb_group.currentIndexChanged.connect(self._on_group_changed)
        row1.addWidget(lab1)
        row1.addWidget(self.cb_group, 1)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        lab2 = QLabel("折")
        lab2.setObjectName("hint")
        lab2.setFixedWidth(32)
        self.cb_fold = QComboBox()
        self.cb_fold.setObjectName("filter")
        self.cb_fold.currentIndexChanged.connect(self._on_fold_changed)
        row2.addWidget(lab2)
        row2.addWidget(self.cb_fold, 1)
        lay.addLayout(row2)

        row3 = QHBoxLayout()
        row3.setSpacing(6)
        self.lb_status_badge = QLabel("未知")
        self.lb_status_badge.setStyleSheet(ui_theme.chip_style(ui_theme.FAINT))
        self.lb_status_badge.setToolTip("该 txt 视频在这折里的身份：留出 test / 参与训练 / 域外")
        row3.addWidget(self.lb_status_badge)
        row3.addStretch(1)
        lay.addLayout(row3)

        self.lb_entry_warn = QLabel("")
        self.lb_entry_warn.setWordWrap(True)
        self.lb_entry_warn.setStyleSheet("color: %s; font-size: 11px;" % ui_theme.WARN)
        self.lb_entry_warn.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lb_entry_warn.setVisible(False)
        lay.addWidget(self.lb_entry_warn)
        return card

    # ---- 左 4：推理环境 + 开始
    def _build_env_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self._section_title("推理环境"))
        head.addStretch(1)
        self.lb_py_state = QLabel("DL2027 子进程")
        self.lb_py_state.setObjectName("sectionHint")
        head.addWidget(self.lb_py_state)
        lay.addLayout(head)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        lab = QLabel("Python")
        lab.setObjectName("hint")
        self.ed_py = QLineEdit()
        self.ed_py.setObjectName("path")
        self.ed_py.setPlaceholderText("DL2027 的 python.exe（本 GUI 没有 torch）")
        self.ed_py.editingFinished.connect(self._on_python_edited)
        self.b_py = QPushButton("浏览…")
        self.b_py.clicked.connect(self._pick_python)
        self.b_probe = QPushButton("检测")
        self.b_probe.setToolTip("子进程 import torch，确认推理环境可用")
        self.b_probe.clicked.connect(self._probe_python)
        row1.addWidget(lab)
        row1.addWidget(self.ed_py, 1)
        row1.addWidget(self.b_py)
        row1.addWidget(self.b_probe)
        lay.addLayout(row1)

        self.lb_probe = QLabel("未检测（首次推理会自动加载 torch）")
        self.lb_probe.setObjectName("faint")
        self.lb_probe.setWordWrap(True)
        lay.addWidget(self.lb_probe)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        dev_label = QLabel("设备")
        dev_label.setObjectName("hint")
        self.cb_device = QComboBox()
        self.cb_device.addItem("CPU（单窗约 1–8 s）", "cpu")
        self.cb_device.addItem("CUDA（本机 cuda 可用时）", "cuda")
        self.cb_device.currentIndexChanged.connect(self._on_device_changed)
        self.b_run = QPushButton("开始推理")
        self.b_run.setObjectName("primary")
        self.b_run.setMinimumHeight(34)
        self.b_run.clicked.connect(self.start_infer)
        row2.addWidget(dev_label)
        row2.addWidget(self.cb_device, 1)
        row2.addWidget(self.b_run)
        lay.addLayout(row2)

        self.lb_run_status = QLabel("就绪")
        self.lb_run_status.setObjectName("hint")
        self.lb_run_status.setWordWrap(True)
        lay.addWidget(self.lb_run_status)
        return card

    # ---- 右：上「视频 + 当前窗结果」/ 下「全部结果 + 概率分布」
    def _build_right_panel(self):
        split = QSplitter(Qt.Vertical)
        split.setObjectName("inferRightSplit")
        split.setHandleWidth(8)

        # ===== 上块：小视频 + 前后切窗 + 当前窗结果（原结果卡片复用）
        top = self._card()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(14, 12, 14, 12)
        tl.setSpacing(8)
        top_head = QHBoxLayout()
        top_head.setSpacing(8)
        top_head.addWidget(self._section_title("视频片段 · 逐窗浏览"))
        self.lb_nav_info = QLabel("—")
        self.lb_nav_info.setObjectName("hint")
        self.lb_nav_info.setWordWrap(True)
        top_head.addWidget(self.lb_nav_info, 1)
        self.lb_nav_pos = QLabel("0 / 0")
        self.lb_nav_pos.setObjectName("sectionHint")
        top_head.addWidget(self.lb_nav_pos)
        tl.addLayout(top_head)

        body = QHBoxLayout()
        body.setSpacing(10)
        vbox = QVBoxLayout()
        vbox.setSpacing(6)
        self.video = video_player.VideoPlayer()
        self.video.setMinimumHeight(280)
        self.video.setStyleSheet("background: %s; border-radius: 8px;" % ui_theme.VIDEO_BG)
        vbox.addWidget(self.video, 1)
        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        self.b_nav_prev = QPushButton("◀ 上一窗")
        self.b_nav_prev.clicked.connect(self._nav_prev)
        self.b_nav_play = QPushButton("播放 / 暂停")
        self.b_nav_play.clicked.connect(self._nav_toggle_play)
        self.b_nav_next = QPushButton("下一窗 ▶")
        self.b_nav_next.clicked.connect(self._nav_next)
        ctrl.addWidget(self.b_nav_prev)
        ctrl.addWidget(self.b_nav_play)
        ctrl.addWidget(self.b_nav_next)
        ctrl.addStretch(1)
        self.lb_nav_txt = QLabel("—")
        self.lb_nav_txt.setObjectName("faint")
        ctrl.addWidget(self.lb_nav_txt)
        vbox.addLayout(ctrl)
        body.addLayout(vbox, 3)
        body.addWidget(self._build_result_card(), 2)   # 单窗推理结果并入上块
        tl.addLayout(body, 1)
        split.addWidget(top)

        # ===== 下块：全部推理结果 + 概率分布
        split.addWidget(self._build_batch_card())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        return split

    def _build_batch_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self._section_title("全部推理结果 · 概率分布"))
        head.addStretch(1)
        self.lb_batch_summary = QLabel("尚未批量推理")
        self.lb_batch_summary.setObjectName("hint")
        self.lb_batch_summary.setWordWrap(True)
        head.addWidget(self.lb_batch_summary, 1)
        self.b_open_out = QPushButton("打开结果目录")
        self.b_open_out.setObjectName("ghost")
        self.b_open_out.setEnabled(False)
        self.b_open_out.clicked.connect(self._open_batch_out)
        head.addWidget(self.b_open_out)
        lay.addLayout(head)
        lay.addWidget(self._divider())

        # 全局类别分布（预测占比 + 平均概率）
        self.dist_host = QWidget()
        dh = QVBoxLayout(self.dist_host)
        dh.setContentsMargins(0, 0, 0, 0)
        dh.setSpacing(4)
        self.lb_dist_title = QLabel("类别分布（预测占比 / 平均概率）")
        self.lb_dist_title.setObjectName("sectionHint")
        dh.addWidget(self.lb_dist_title)
        self._dist_rows = []
        for _ in range(8):
            row = QWidget()
            rh = QHBoxLayout(row)
            rh.setContentsMargins(0, 0, 0, 0)
            rh.setSpacing(8)
            name = QLabel("—")
            name.setFixedWidth(96)
            bar = QProgressBar()
            bar.setObjectName("prob")
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setMinimumHeight(10)
            bar.setMaximumHeight(12)
            pct = QLabel("")
            pct.setObjectName("faint")
            pct.setFixedWidth(160)
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            rh.addWidget(name)
            rh.addWidget(bar, 1)
            rh.addWidget(pct)
            row.setVisible(False)
            dh.addWidget(row)
            self._dist_rows.append({"row": row, "name": name, "bar": bar, "pct": pct})
        lay.addWidget(self.dist_host)
        lay.addWidget(self._divider())

        self.tbl_batch = QTableWidget(0, 7)
        self.tbl_batch.setHorizontalHeaderLabels(
            ["win", "视频", "时间", "预测", "置信度", "真值", "对错"])
        self.tbl_batch.verticalHeader().setVisible(False)
        self.tbl_batch.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_batch.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_batch.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_batch.setAlternatingRowColors(True)
        hh = self.tbl_batch.horizontalHeader()
        for i, mode in enumerate((QHeaderView.ResizeToContents, QHeaderView.Stretch,
                                  QHeaderView.ResizeToContents, QHeaderView.ResizeToContents,
                                  QHeaderView.ResizeToContents, QHeaderView.Stretch,
                                  QHeaderView.ResizeToContents)):
            hh.setSectionResizeMode(i, mode)
        self.tbl_batch.cellClicked.connect(self._on_table_clicked)
        lay.addWidget(self.tbl_batch, 1)
        return card

    # ---- 右：结果卡片（单窗推理结果，嵌入上块右侧）
    def _build_result_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(self._section_title("推理结果"))
        self.lb_env = QLabel("")
        self.lb_env.setObjectName("hint")
        head.addWidget(self.lb_env)
        head.addStretch(1)
        self.b_copy = QPushButton("复制结果 JSON")
        self.b_copy.setObjectName("ghost")
        self.b_copy.setEnabled(False)
        self.b_copy.clicked.connect(self.copy_result_json)
        head.addWidget(self.b_copy)
        lay.addLayout(head)
        lay.addWidget(self._divider())

        body_scroll = QScrollArea()
        body_scroll.setWidgetResizable(True)
        body_scroll.setFrameShape(QFrame.NoFrame)
        body_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        self._result_body = QVBoxLayout(body)
        bl = self._result_body
        bl.setContentsMargins(0, 0, 4, 0)
        bl.setSpacing(10)

        # 未运行提示
        self.lb_hint = QLabel("选择 txt 与模型，点开始推理（CPU 单窗，约 1–8 s）")
        self.lb_hint.setObjectName("hint")
        self.lb_hint.setAlignment(Qt.AlignCenter)
        self.lb_hint.setWordWrap(True)
        self.lb_hint.setMinimumHeight(220)
        bl.addWidget(self.lb_hint)

        # 预测区
        self.pred_host = QWidget()
        ph = QVBoxLayout(self.pred_host)
        ph.setContentsMargins(0, 0, 0, 0)
        ph.setSpacing(2)
        self.lb_pred = QLabel("—")
        self.lb_pred.setObjectName("predBig")
        self.lb_conf = QLabel("")
        self.lb_conf.setObjectName("predSub")
        self.lb_gt = QLabel("")
        self.lb_gt.setObjectName("predSub")
        self.lb_gt.setWordWrap(True)
        self.lb_split = QLabel("")
        self.lb_split.setObjectName("predSub")
        self.lb_split.setWordWrap(True)
        ph.addWidget(self.lb_pred)
        ph.addWidget(self.lb_conf)
        ph.addWidget(self.lb_gt)
        ph.addWidget(self.lb_split)
        bl.addWidget(self.pred_host)
        bl.addWidget(self._divider())

        # top-k 概率条
        self.topk_host = QWidget()
        th = QVBoxLayout(self.topk_host)
        th.setContentsMargins(0, 0, 0, 0)
        th.setSpacing(5)
        self.lb_topk_title = QLabel("top-k 概率")
        self.lb_topk_title.setObjectName("sectionHint")
        th.addWidget(self.lb_topk_title)
        self._prob_rows = []
        for _ in range(5):
            row = QWidget()
            rh = QHBoxLayout(row)
            rh.setContentsMargins(0, 0, 0, 0)
            rh.setSpacing(8)
            name = QLabel("—")
            name.setFixedWidth(104)
            bar = QProgressBar()
            bar.setObjectName("prob")
            bar.setRange(0, 1000)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setMinimumHeight(12)
            bar.setMaximumHeight(14)
            pct = QLabel("")
            pct.setObjectName("faint")
            pct.setFixedWidth(54)
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            rh.addWidget(name)
            rh.addWidget(bar, 1)
            rh.addWidget(pct)
            row.setVisible(False)
            th.addWidget(row)
            self._prob_rows.append({"row": row, "name": name, "bar": bar, "pct": pct})
        bl.addWidget(self.topk_host)
        bl.addWidget(self._divider())

        # 窗口 / 模型信息
        self.win_panel, self._win_values = self._kv_panel(
            "窗口信息 · 行号重建校验",
            [("win_id", "win_id"), ("video", "视频"), ("t_start", "t_start"),
             ("quality", "quality"), ("rows_ok", "行区间"), ("slots_ok", "有效槽"),
             ("first_offset_ms", "首点偏移"), ("raw_csv", "原表")],
        )
        bl.addWidget(self.win_panel)

        self.model_panel, self._model_values = self._kv_panel(
            "模型信息",
            [("run", "run / fold"), ("arch", "架构"), ("metric", "该折指标"),
             ("best_epoch", "best_epoch"), ("trained_at", "训练时间"),
             ("dataset", "数据集")],
        )
        bl.addWidget(self.model_panel)

        # 警告
        self.lb_warn = QLabel("")
        self.lb_warn.setWordWrap(True)
        self.lb_warn.setStyleSheet("color: %s; font-size: 12px;" % ui_theme.WARN)
        self.lb_warn.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lb_warn.setVisible(False)
        bl.addWidget(self.lb_warn)

        # 错误区（失败 / ok=false 时显示）
        self.err_host = QWidget()
        eh = QVBoxLayout(self.err_host)
        eh.setContentsMargins(0, 0, 0, 0)
        eh.setSpacing(6)
        self.lb_error = QLabel("")
        self.lb_error.setObjectName("h2")
        self.lb_error.setWordWrap(True)
        self.lb_error.setStyleSheet("color: %s;" % ui_theme.BAD)
        self.lb_error.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.ed_stderr = QPlainTextEdit()
        self.ed_stderr.setReadOnly(True)
        self.ed_stderr.setMaximumHeight(190)
        self.ed_stderr.setPlaceholderText("stderr 末尾 20 行（可选中复制）")
        eh.addWidget(self.lb_error)
        eh.addWidget(self.ed_stderr)
        self.err_host.setVisible(False)
        bl.addWidget(self.err_host)

        bl.addStretch(1)
        body_scroll.setWidget(body)
        body_scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        lay.addWidget(body_scroll, 1)

        self._result_content = [
            self.pred_host, self.topk_host, self.win_panel, self.model_panel,
            self.lb_warn,
        ]
        return card

    # ------------------------------------------------------------- 状态切换
    def _reset_result_view(self):
        self.lb_hint.setVisible(True)
        for widget in self._result_content:
            widget.setVisible(False)
        self.err_host.setVisible(False)
        self.b_copy.setEnabled(False)
        self.lb_env.setText("")

    def _show_result_view(self):
        self.lb_hint.setVisible(False)
        for widget in self._result_content:
            widget.setVisible(True)
        self.err_host.setVisible(False)
        self.b_copy.setEnabled(True)

    def _show_error_view(self, message, detail=""):
        self.lb_hint.setVisible(False)
        for widget in self._result_content:
            widget.setVisible(False)
        self.lb_error.setText(message)
        self.ed_stderr.setPlainText(_tail_lines(detail, 20))
        self.ed_stderr.setVisible(bool((detail or "").strip()))
        self.err_host.setVisible(True)
        self.b_copy.setEnabled(bool(self._last_json_text))

    def _set_status(self, text, kind=""):
        color = {"ok": ui_theme.OK, "bad": ui_theme.BAD,
                 "warn": ui_theme.WARN}.get(kind, ui_theme.MUTED)
        self.lb_run_status.setStyleSheet("color: %s; font-size: 12px;" % color)
        self.lb_run_status.setText(text)
        self.status.emit(text)

    def _set_running(self, running, status=""):
        self._running = bool(running)
        for widget in (self.b_run, self.cb_group, self.cb_fold, self.b_txt,
                       self.b_pick, self.b_csv, self.b_auto_csv, self.b_py):
            widget.setEnabled(not running)
        # 批量专属控件：只在「批量模式 + 空闲」时可改，避免运行中换目录
        self.ed_batch.setEnabled(self._infer_mode == "batch" and not running)
        self.b_batch.setEnabled(self._infer_mode == "batch" and not running)
        self.rb_single.setEnabled(not running)
        self.rb_batch.setEnabled(not running)
        if status:
            self._set_status(status)
        self._update_start_enabled()

    def _update_start_enabled(self):
        enabled = (not self._running) and (not self._probing)
        self.b_run.setEnabled(enabled)
        self.b_run.setText("开始批量推理" if self._infer_mode == "batch" else "开始推理")
        self.b_probe.setEnabled(not (self._running or self._probing))
        blocking = ("请选择标注 txt", "请选择 txt 文件夹", "该文件夹没有 win_*.txt",
                    "请选择模型 checkpoint", "该 checkpoint 不支持推理（见模型警告）")
        if not enabled:
            return
        reason = ""
        if self._infer_mode == "batch":
            if not self._batch_dir or not os.path.isdir(self._batch_dir):
                reason = blocking[1]
            elif self._batch_txt_count() == 0:
                reason = blocking[2]
        elif not self._txt_path:
            reason = blocking[0]
        if not reason:
            entry = self._current_entry()
            if entry is None:
                reason = blocking[3]
            elif not entry.get("supported"):
                reason = blocking[4]
        if reason:
            self._set_status(reason, "warn")
        elif self.lb_run_status.text() in blocking:
            self._set_status("就绪")

    # ------------------------------------------------------------- 设置恢复
    def _save_setting(self, key, value):
        try:
            self.settings[key] = value
        except Exception:
            pass

    # 兼容自测脚本字段名（selfcheck_pages.py 里读 tab._meta）：等价于 self._txt_meta
    @property
    def _meta(self):
        return self._txt_meta

    @_meta.setter
    def _meta(self, value):
        self._txt_meta = value

    def _restore_settings(self):
        txt = str(self.settings.get("last_txt") or "").strip()
        if txt:
            self.ed_txt.setText(txt)
            self._select_project_for_txt(txt)
        self.ed_py.setText(config.resolve_infer_python(self.settings))
        device = str(self.settings.get("infer_device") or "cpu").lower()
        index = self.cb_device.findData(device)
        if index >= 0:
            self.cb_device.blockSignals(True)
            self.cb_device.setCurrentIndex(index)
            self.cb_device.blockSignals(False)
        self._pending_model_id = str(self.settings.get("last_model_id") or "")
        bd = str(self.settings.get("last_batch_dir") or "").strip()
        if bd and os.path.isdir(bd):
            self._batch_dir = bd
            self.ed_batch.setText(bd)
        if str(self.settings.get("infer_mode") or "single").lower() == "batch":
            self.rb_batch.setChecked(True)
        self._on_mode_changed()

    # ------------------------------------------------------------- 标注工程
    def _load_projects(self, preserve=True):
        current = self.cb_project.currentData() if preserve else None
        current_name = (current or {}).get("name") if isinstance(current, dict) else None
        self.cb_project.blockSignals(True)
        self.cb_project.clear()
        self.cb_project.addItem("（自动：用上次目录）", None)
        try:
            projects = config.list_annot_projects()
        except Exception:
            projects = []
        target = 0
        for project in projects:
            self.cb_project.addItem(
                "%s（%d 个 txt）" % (project.get("name", "?"), project.get("n_txt", 0)),
                project,
            )
            if current_name and project.get("name") == current_name:
                target = self.cb_project.count() - 1
        self.cb_project.setCurrentIndex(target)
        self.cb_project.blockSignals(False)

    def _select_project_for_txt(self, txt_path):
        if not txt_path:
            return
        labels_dir = os.path.dirname(os.path.abspath(str(txt_path)))
        for i in range(self.cb_project.count()):
            project = self.cb_project.itemData(i)
            if not isinstance(project, dict):
                continue
            if os.path.normcase(project.get("labels_dir", "")) == os.path.normcase(labels_dir):
                self.cb_project.blockSignals(True)
                self.cb_project.setCurrentIndex(i)
                self.cb_project.blockSignals(False)
                return

    def _on_project_changed(self, _index):
        # 只影响文件对话框起始目录；不自动加载 txt
        pass

    def _dialog_start_dir(self):
        txt = self.ed_txt.text().strip().strip('"')
        if txt:
            folder = os.path.dirname(os.path.abspath(txt))
            if os.path.isdir(folder):
                return folder
        project = self.cb_project.currentData()
        if isinstance(project, dict) and os.path.isdir(project.get("labels_dir", "")):
            return project["labels_dir"]
        if os.path.isdir(config.ANNOT_ROOT):
            return config.ANNOT_ROOT
        return config.DATA_DIR

    def _pick_txt(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择标注 txt", self._dialog_start_dir(),
            "标注 txt (win_*.txt *.txt);;所有文件 (*)")
        if path:
            self.load_txt(path, user=True)

    def _pick_project_txt(self):
        project = self.cb_project.currentData()
        start = (project or {}).get("labels_dir") or self._dialog_start_dir()
        path, _ = QFileDialog.getOpenFileName(
            self, "选择标注 txt", start, "标注 txt (win_*.txt *.txt);;所有文件 (*)")
        if path:
            self.load_txt(path, user=True)

    # ------------------------------------------------------------- txt 解析
    def load_txt(self, path, user=False):
        """解析一个 labels_txt 单窗：更新摘要 / 原表 / 自动选折。"""
        path = str(path or "").strip().strip('"')
        if not path:
            self._clear_txt()
            return
        if registry is None:
            self._show_error_view("无法加载 night_imu.downstream.registry：%s"
                                  % (_REGISTRY_IMPORT_ERROR or "未知错误"))
            return
        if not os.path.isfile(path):
            self._set_status("txt 不存在：%s" % path, "bad")
            if self._txt_path:
                self.ed_txt.setText(self._txt_path)
            else:
                self.ed_txt.clear()
            return
        try:
            meta = registry.load_txt_meta(path)
        except Exception as exc:
            self._set_status("解析 txt 失败：%s" % exc, "bad")
            if self._txt_path:
                self.ed_txt.setText(self._txt_path)
            return

        self._txt_path = path
        self._txt_meta = meta
        self.ed_txt.setText(path)
        self._save_setting("last_txt", path)
        self._select_project_for_txt(path)
        self.lb_txt_state.setText("win %s" % (meta.get("win_id") if meta.get("win_id") is not None else "?"))

        self._resolve_media()
        # 换 txt 时按「该视频是 test 的折」自动选模型（README 口径）
        self._apply_auto_entry()
        self._render_txt_info()
        self._update_start_enabled()

    def _clear_txt(self):
        self._txt_path = ""
        self._txt_meta = None
        self._media_path = ""
        self._media_error = None
        self._data_csv = ""
        self.ed_txt.clear()
        self._save_setting("last_txt", "")
        self.lb_txt_state.setText("未选择")
        self.lb_txt_info.setText("选择 txt 后显示 win / 视频 / 时间 / quality / 真值")
        self.lb_data_path.setText("—")
        self.lb_data_range.setText("")
        self._set_data_error(None)
        self._render_txt_info()
        self._update_start_enabled()

    def _current_label_set(self):
        entry = self._current_entry()
        if entry and entry.get("label_set"):
            return str(entry["label_set"])
        return "all10"

    def _map_label_text(self, raw_text, label_set):
        raw = str(raw_text or "").strip()
        if not raw:
            return ""
        if map_labels is None or split_labels is None:
            return raw
        try:
            labels = map_labels(split_labels(raw), label_set)
        except Exception:
            return raw
        return "、".join(labels) if labels else "（不在当前类集）"

    def _render_txt_info(self):
        meta = self._txt_meta
        if not meta:
            return
        fields = meta.get("fields") or {}
        label_set = self._current_label_set()
        lines = []
        lines.append("win %s · %s" % (meta.get("win_id"), meta.get("video_name") or "?"))
        lines.append("t_start %s · quality %s · mode %s · has_label %s" % (
            fields.get("t_start") or "—",
            meta.get("quality") or "—",
            meta.get("mode") or "—",
            "是" if meta.get("has_label") else "否",
        ))
        raw_bits = []
        for key in ("whole", "left", "right"):
            value = str(fields.get(key) or "").strip()
            if value:
                raw_bits.append("%s=%s" % (key, value))
        raw_text = " · ".join(raw_bits) if raw_bits else "无（has_label=0）"
        lines.append("真值原始：%s" % raw_text)
        mapped_bits = []
        for key in ("whole", "left", "right"):
            value = str(fields.get(key) or "").strip()
            if not value:
                continue
            mapped = self._map_label_text(value, label_set)
            mapped_bits.append("%s：%s" % (key, mapped or "空"))
        if mapped_bits:
            lines.append("映射（%s）：%s" % (label_set, " · ".join(mapped_bits)))
        self.lb_txt_info.setText("\n".join(lines))

    # ------------------------------------------------------------- 数据源
    def _set_data_error(self, message, candidates=None):
        if message:
            self.lb_data_error.setText(message)
            self.lb_data_error.setVisible(True)
            self.lb_data_path.setText("未解析到原表")
            self.lb_data_range.setText("")
            self.b_auto_csv.setVisible(bool(self._data_csv))
            if candidates:
                text = "候选原表（用「改选原始 CSV…」指定）：\n" + "\n".join(
                    "  - %s" % c.get("path", "") for c in candidates)
                self.lb_candidates.setText(text)
                self.lb_candidates.setVisible(True)
            else:
                self.lb_candidates.setVisible(False)
        else:
            self.lb_data_error.setVisible(False)
            self.lb_candidates.setVisible(False)
            self.b_auto_csv.setVisible(bool(self._data_csv))

    def _resolve_media(self):
        meta = self._txt_meta
        if meta is None:
            return
        if registry is None:
            return
        self._media_error = None
        self._media_path = ""
        try:
            media = registry.media_path_for_txt(meta, override=self._data_csv or None)
        except registry.MediaResolutionError as exc:
            self._media_error = exc
            self._set_data_error(str(exc), list(getattr(exc, "candidates", []) or []))
            return
        except Exception as exc:
            self._media_error = exc
            self._set_data_error("解析原表失败：%s" % exc)
            return
        self._media_path = str(media)
        self._set_data_error(None)
        self.lb_data_path.setText("原表：%s" % self._media_path)
        self.lb_data_path.setToolTip(self._media_path)
        row_start = meta.get("row_start")
        row_end = meta.get("row_end")
        bits = []
        if row_start is not None and row_end is not None:
            bits.append("行区间 [%s, %s]" % (row_start, row_end))
        if meta.get("n_rows") is not None:
            bits.append("n_rows=%s" % meta.get("n_rows"))
        if meta.get("quality"):
            bits.append("quality=%s" % meta.get("quality"))
        if meta.get("n_index_rows"):
            bits.append("索引 %s 行" % meta.get("n_index_rows"))
        self.lb_data_range.setText(" · ".join(bits) + "（由 txt 行号重建，未使用 npy）")

    def _pick_csv(self):
        start = config.DATA_DIR
        if self._media_path:
            start = os.path.dirname(self._media_path)
        elif self._txt_meta and self._txt_meta.get("raw_csv"):
            start = os.path.dirname(str(self._txt_meta["raw_csv"]))
        path, _ = QFileDialog.getOpenFileName(
            self, "选择原始会话 CSV", start, "会话表 (*.csv);;所有文件 (*)")
        if not path:
            return
        self._data_csv = path
        self._resolve_media()
        self._render_txt_info()
        self._update_start_enabled()
        if self._media_error:
            self._set_status("已选 CSV，但解析仍失败：%s" % self._media_error, "bad")
        else:
            self._set_status("已手动指定原始 CSV", "ok")

    def _clear_csv(self):
        self._data_csv = ""
        self._resolve_media()
        self._update_start_enabled()
        self._set_status("已恢复按 index_meta 自动解析")

    # ------------------------------------------------------------- 模型
    def _current_entry(self):
        entry = self.cb_fold.currentData()
        return entry if isinstance(entry, dict) else None

    def _current_entry_id(self):
        entry = self._current_entry()
        return str(entry.get("id") or "") if entry else ""

    def _find_group_index(self, family_id):
        for i in range(self.cb_group.count()):
            group = self.cb_group.itemData(i)
            if isinstance(group, dict) and group.get("family_id") == family_id:
                return i
        return -1

    def _find_fold_index(self, entry_id):
        for i in range(self.cb_fold.count()):
            entry = self.cb_fold.itemData(i)
            if isinstance(entry, dict) and entry.get("id") == entry_id:
                return i
        return -1

    def refresh_models(self, preserve_id=None):
        """重新扫描 posttrain/ 下 checkpoint（只读），尽量保留当前选择。"""
        if registry is None:
            self._model_error = str(_REGISTRY_IMPORT_ERROR or "registry 不可用")
            self.lb_model_count.setText("扫描失败")
            self._show_error_view("无法加载模型注册表：%s" % self._model_error)
            return
        keep = preserve_id if isinstance(preserve_id, str) else ""
        if not keep:
            keep = self._current_entry_id()
        try:
            models = registry.discover_models()
            groups = registry.group_models(models)
        except Exception as exc:
            self._model_error = str(exc)
            self._models = []
            self._groups = []
            self.lb_model_count.setText("扫描失败")
            self._set_status("扫描模型失败：%s" % exc, "bad")
            return
        self._model_error = ""
        self._models = list(models)
        self._groups = list(groups)
        self._entries_by_id = {e["id"]: e for e in models}
        self._models_loaded = True
        self.lb_model_count.setText("%d 个实验 · %d 个 checkpoint"
                                    % (len(groups), len(models)))
        prefer = keep or self._pending_model_id
        self._rebuild_group_combo(prefer)
        self._update_start_enabled()

    def _rebuild_group_combo(self, prefer_id=""):
        entry = self._entries_by_id.get(prefer_id)
        prefer_group = entry.get("family_id") if entry else None
        self.cb_group.blockSignals(True)
        self.cb_group.clear()
        for group in self._groups:
            self.cb_group.addItem(_group_text(group), group)
        target = 0
        if prefer_group:
            found = self._find_group_index(prefer_group)
            if found >= 0:
                target = found
        if not prefer_group:
            # 有 txt：默认带出「该视频是 test」的折所在实验
            meta = self._txt_meta
            if meta and meta.get("video_name"):
                default = registry.default_entry_for_video(self._models, meta["video_name"])
                if default:
                    found = self._find_group_index(default["family_id"])
                    if found >= 0:
                        target = found
        if self._models:
            self.cb_group.setCurrentIndex(target)
        else:
            self.cb_group.setCurrentIndex(-1)
        self.cb_group.blockSignals(False)
        self._rebuild_fold_combo(prefer_id)

    def _rebuild_fold_combo(self, prefer_id=""):
        group = self.cb_group.currentData()
        entries = list((group or {}).get("entries") or [])
        self.cb_fold.blockSignals(True)
        self.cb_fold.clear()
        for entry in entries:
            self.cb_fold.addItem(_entry_text(entry), entry)
        target = 0
        if prefer_id:
            found = self._find_fold_index(prefer_id)
            if found >= 0:
                target = found
        if self.cb_fold.count() and not (prefer_id and self._find_fold_index(prefer_id) >= 0):
            default = None
            meta = self._txt_meta
            if meta and meta.get("video_name"):
                default = registry.default_entry_for_video(entries, meta["video_name"])
            if default is None:
                supported = [e for e in entries if e.get("supported")]
                default = supported[0] if supported else entries[0]
            found = self._find_fold_index(str(default.get("id") or ""))
            if found >= 0:
                target = found
        if self.cb_fold.count():
            self.cb_fold.setCurrentIndex(target)
        else:
            self.cb_fold.setCurrentIndex(-1)
        self.cb_fold.blockSignals(False)
        self._on_fold_changed()

    def _on_group_changed(self, _index):
        self._rebuild_fold_combo()

    def _on_fold_changed(self, *_args):
        entry = self._current_entry()
        status = "unknown"
        if entry is not None:
            self._save_setting("last_model_id", str(entry.get("id") or ""))
            meta = self._txt_meta
            if meta and meta.get("video_name") and registry is not None:
                try:
                    status = registry.fold_video_status(entry, meta["video_name"])
                except Exception:
                    status = "unknown"
            warnings = list(entry.get("warnings") or [])
            if entry.get("legacy"):
                warnings.append("11/20 早期产物（10 类固定 split 口径，仅供参考）")
            if warnings:
                self.lb_entry_warn.setText("! " + "；".join(str(w) for w in warnings))
                self.lb_entry_warn.setVisible(True)
            else:
                self.lb_entry_warn.setVisible(False)
        else:
            self.lb_entry_warn.setVisible(False)
        self._set_status_badge(status)
        self._render_txt_info()
        self._update_start_enabled()

    def _set_status_badge(self, status):
        text, color = VIDEO_STATUS.get(str(status), VIDEO_STATUS["unknown"])
        if status == "unknown" and not self._txt_meta:
            text = "未知（先选 txt）"
        self.lb_status_badge.setText(text)
        self.lb_status_badge.setStyleSheet(ui_theme.chip_style(color))

    def _select_entry(self, entry_id):
        entry = self._entries_by_id.get(str(entry_id or ""))
        if not entry:
            return False
        self.cb_group.blockSignals(True)
        index = self._find_group_index(entry.get("family_id"))
        if index < 0:
            self.cb_group.blockSignals(False)
            return False
        self.cb_group.setCurrentIndex(index)
        self.cb_group.blockSignals(False)
        self._rebuild_fold_combo(entry["id"])
        return True

    def _apply_auto_entry(self):
        """换 txt 时自动选默认折（该视频是 test 的折优先）。"""
        if not self._models or self._txt_meta is None:
            return
        video = self._txt_meta.get("video_name") or ""
        if not video:
            return
        try:
            entry = registry.default_entry_for_video(self._models, video)
        except Exception:
            entry = None
        if not entry:
            return
        current = self._current_entry()
        if current and current.get("id") == entry.get("id"):
            return
        self._select_entry(str(entry.get("id") or ""))

    # ------------------------------------------------------------- 推理环境
    def _python_path(self):
        return self.ed_py.text().strip().strip('"')

    def _device(self):
        data = self.cb_device.currentData()
        return str(data or "cpu")

    def _on_python_edited(self):
        self._save_setting("infer_python", self._python_path())

    def _pick_python(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择推理解释器 python.exe", self._python_path() or config.WORKSPACE,
            "python (python.exe);;所有文件 (*)")
        if path:
            self.ed_py.setText(path)
            self._save_setting("infer_python", path)
            self.lb_probe.setText("未检测")
            self.lb_probe.setStyleSheet("color: %s; font-size: 12px;" % ui_theme.FAINT)

    def _set_probe_text(self, text, kind=""):
        color = {"ok": ui_theme.OK, "bad": ui_theme.BAD}.get(kind, ui_theme.FAINT)
        self.lb_probe.setStyleSheet("color: %s; font-size: 12px;" % color)
        self.lb_probe.setText(text)

    def _probe_python(self):
        if self._probing:
            return
        python = self._python_path()
        if not python or not os.path.isfile(python):
            self._set_probe_text("解释器不存在：%s" % python, "bad")
            self._set_status("推理解释器不存在", "bad")
            return
        self._save_setting("infer_python", python)
        self._probing = True
        self.b_probe.setEnabled(False)
        self.b_run.setEnabled(False)
        self._set_probe_text("检测中…（import torch 约 3–8 s）")
        self._set_status("检测推理解释器…")
        worker = _ProbeWorker(python, parent=self)
        worker.done.connect(self._on_probe_done)
        self._probe_worker = worker
        worker.start()

    def _on_probe_done(self, info):
        self._probing = False
        self._on_python_edited()
        if not isinstance(info, dict) or not info.get("ok"):
            error = (info or {}).get("error") or "未知错误"
            self._set_probe_text("检测失败：%s" % _short(error, 240), "bad")
            self._set_status("推理解释器不可用", "bad")
        else:
            cuda = "可用" if info.get("cuda") else "不可用"
            self._set_probe_text("torch %s · CUDA %s" % (info.get("torch") or "?", cuda), "ok")
            self._set_status("推理解释器可用（torch %s）" % (info.get("torch") or "?"), "ok")
        self._update_start_enabled()

    def _on_device_changed(self, _index):
        self._save_setting("infer_device", self._device())

    # ------------------------------------------------------------- 批量推理 / 逐窗浏览
    # txt 文件夹名为 labels_txt 时，工程目录取其父目录；否则取文件夹本身
    def _batch_project_dir(self):
        if not self._batch_dir:
            return ""
        d = os.path.abspath(self._batch_dir)
        if os.path.basename(d).lower() == "labels_txt":
            return os.path.dirname(d)
        return d

    def _batch_txt_count(self):
        try:
            return len(glob.glob(os.path.join(self._batch_dir or "", "win_*.txt")))
        except OSError:
            return 0

    def _on_mode_changed(self, _checked=None):
        self._infer_mode = "batch" if self.rb_batch.isChecked() else "single"
        self._save_setting("infer_mode", self._infer_mode)
        self.ed_batch.setEnabled(self._infer_mode == "batch" and not self._running)
        self.b_batch.setEnabled(self._infer_mode == "batch" and not self._running)
        self._refresh_batch_dir_state()
        self._update_start_enabled()

    def _on_batch_dir_edited(self):
        path = self.ed_batch.text().strip().strip('"')
        if path == self._batch_dir:
            return
        self._batch_dir = path
        self._save_setting("last_batch_dir", path)
        self._refresh_batch_dir_state()
        self._update_start_enabled()

    def _pick_batch_dir(self):
        start = self._batch_dir or self._dialog_start_dir()
        path = QFileDialog.getExistingDirectory(
            self, "选择全是 txt 的文件夹（含 win_*.txt）", start)
        if not path:
            return
        self._batch_dir = os.path.abspath(path)
        self.ed_batch.setText(self._batch_dir)
        self._save_setting("last_batch_dir", self._batch_dir)
        self._refresh_batch_dir_state()
        self._update_start_enabled()

    def _refresh_batch_dir_state(self):
        if self._infer_mode != "batch":
            self.lb_batch_dir.setText("单独推理：选一个 txt 后点「开始推理」")
            return
        if not self._batch_dir or not os.path.isdir(self._batch_dir):
            self.lb_batch_dir.setText("批量模式：请先选含 win_*.txt 的文件夹")
            self.lb_txt_state.setText("未选文件夹")
            self.lb_nav_info.setText("—")
            self.lb_nav_pos.setText("0 / 0")
            self._nav_rows = []
            self._nav_idx = -1
            return
        n = self._batch_txt_count()
        proj = self._batch_project_dir()
        out = os.path.join(proj, "batch_infer")
        self.lb_batch_dir.setText("已扫描 %d 个 txt · 结果写入 %s" % (n, out))
        self.lb_txt_state.setText("批量 %d 窗" % n)
        self._scan_nav_dir(self._batch_dir, proj, auto_show=False)

    def _scan_nav_dir(self, txt_dir, proj, auto_show=False):
        """扫描 txt 目录建立逐窗浏览列表（未推理时元素是路径）。"""
        paths = sorted(glob.glob(os.path.join(txt_dir, "win_*.txt")))
        self._nav_rows = [os.path.abspath(p) for p in paths]
        self._nav_txt_dir = os.path.abspath(txt_dir)
        self._nav_project = proj or ""
        self._nav_idx = -1
        self.lb_nav_pos.setText("0 / %d" % len(self._nav_rows))
        if not self._nav_rows:
            self.lb_nav_info.setText("该目录没有 win_*.txt")
            return
        self.lb_nav_info.setText("共 %d 窗 · 推理完成后可逐窗浏览" % len(self._nav_rows))
        if auto_show:
            self._nav_show(0)

    def _ensure_nav_single(self):
        """单独模式：懒扫描当前 txt 所在目录，供「上一窗 / 下一窗」切换。"""
        if self._infer_mode != "single" or not self._txt_path:
            return
        d = os.path.abspath(os.path.dirname(self._txt_path))
        need = (self._nav_txt_dir != d or not self._nav_rows
                or not all(isinstance(x, str) for x in self._nav_rows))
        if need:
            proj = (config.find_annot_project_for_txt(self._txt_path) or {}).get("dir", "")
            self._scan_nav_dir(d, proj, auto_show=False)
        try:
            self._nav_idx = self._nav_rows.index(os.path.abspath(self._txt_path))
        except ValueError:
            self._nav_idx = -1
        self.lb_nav_pos.setText("%d / %d" % (self._nav_idx + 1, len(self._nav_rows)))

    def _start_batch(self):
        """批量：一次加载模型跑完整个 txt 文件夹，结果写 <工程>/batch_infer/。"""
        entry = self._current_entry()
        proj = self._batch_project_dir()
        out_dir = os.path.join(proj, "batch_infer")
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as exc:
            self._set_status("无法创建结果目录：%s" % exc, "bad")
            return
        self._batch_out_dir = out_dir
        self._batch_progress_path = os.path.join(out_dir, "progress.json")
        try:
            if os.path.isfile(self._batch_progress_path):
                os.remove(self._batch_progress_path)
        except OSError:
            pass
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "batch_infer.py")
        if not os.path.isfile(script):
            self._set_status("找不到批量推理脚本：%s" % script, "bad")
            return
        argv = [
            self._python_path(), "-B", script,
            "--txt-dir", os.path.abspath(self._batch_dir),
            "--run-config", os.path.abspath(entry["run_config"]),
            "--checkpoint", os.path.abspath(entry["checkpoint"]),
            "--device", self._device(),
            "--out-dir", out_dir,
            "--progress", self._batch_progress_path,
        ]
        if self._data_csv:
            argv += ["--data-csv", os.path.abspath(self._data_csv)]
        self._last_result = None
        self._last_json_text = ""
        self._reset_result_view()
        self.lb_hint.setText("批量推理中…（首次加载 torch 约 3–8 s，之后每窗几毫秒）")
        self.lb_batch_summary.setText("批量推理中…")
        self._batch_running = True
        self._set_running(True, "批量推理准备中…")
        worker = _InferWorker(
            argv, cwd=config.CODE_DIR, env=config.infer_subprocess_env(),
            timeout=BATCH_TIMEOUT_S, parent=self)
        worker.done.connect(self._on_batch_done)
        self._batch_worker = worker
        self._batch_timer.start()
        worker.start()

    def _poll_batch_progress(self):
        """每 400 ms 读 progress.json；完成判定交给 worker 的 done 信号。"""
        if not self._batch_running:
            self._batch_timer.stop()
            return
        p = self._batch_progress_path
        if not p or not os.path.isfile(p):
            return
        try:
            with open(p, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            return
        done = int(d.get("done") or 0)
        total = int(d.get("total") or 0)
        eta = d.get("eta_s")
        text = "批量推理 %d / %d" % (done, total)
        if eta:
            text += " · 预计还需 %s s" % eta
        self.lb_run_status.setText(text)
        self.lb_batch_summary.setText(text)
        if str(d.get("state")) == "done":
            self._batch_timer.stop()

    def _on_batch_done(self, payload):
        if not self._batch_running:
            return
        self._batch_running = False
        self._batch_timer.stop()
        self._set_running(False)
        payload = payload if isinstance(payload, dict) else {}
        self._batch_worker = None
        pred_path = os.path.join(self._batch_out_dir, "predictions.json")
        if payload.get("timed_out") or payload.get("error"):
            msg = payload.get("error") or "批量推理超时"
            self._show_error_view(msg, self._error_detail(payload))
            self._set_status(msg, "bad")
            return
        if payload.get("returncode") != 0 or not os.path.isfile(pred_path):
            msg = "批量推理失败（退出码 %s）" % payload.get("returncode")
            self._show_error_view(msg, self._error_detail(payload))
            self._set_status(msg, "bad")
            return
        try:
            self._load_batch_results()
        except Exception as exc:
            msg = "读取批量结果失败：%s" % exc
            self._show_error_view(msg, traceback.format_exc(limit=3))
            self._set_status(msg, "bad")

    def _load_batch_results(self):
        pred_path = os.path.join(self._batch_out_dir, "predictions.json")
        with open(pred_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        rows = data.get("rows") or []
        self._batch_label_names = list(data.get("label_names") or [])
        self._batch_summary = data.get("summary") or {}
        fails = data.get("fails") or []
        self._nav_rows = rows
        self._nav_idx = -1
        self._nav_project = self._batch_project_dir()
        self._nav_txt_dir = os.path.abspath(self._batch_dir)
        self._fill_dist()
        self._fill_batch_table()
        s = self._batch_summary
        acc = s.get("accuracy")
        bits = ["%d 窗成功 / %d 失败" % (s.get("n_ok", len(rows)), len(fails)),
                "均置信 %s" % _fmt_pct(s.get("confidence_mean")),
                str(s.get("device") or "?")]
        if acc is not None:
            bits.append("有标签 %d 窗 · 一致率 %s" % (s.get("n_labeled", 0), _fmt_pct(acc)))
        if s.get("elapsed_s") is not None:
            bits.append("耗时 %s" % _fmt_elapsed(s.get("elapsed_s")))
        summary_text = " · ".join(bits)
        self.lb_batch_summary.setText(summary_text)
        self.b_open_out.setEnabled(True)
        self.lb_nav_pos.setText("0 / %d" % len(rows))
        if rows:
            self._nav_show(0)
        self._set_status("批量推理完成 · %s" % summary_text, "ok")
        self.status.emit("④ 批量推理完成：%d 窗" % len(rows))

    def _fill_dist(self):
        names = self._batch_label_names
        ratio = self._batch_summary.get("class_ratio") or {}
        mean = self._batch_summary.get("mean_probs") or {}
        for i, slot in enumerate(self._dist_rows):
            if i >= len(names):
                slot["row"].setVisible(False)
                continue
            name = names[i]
            p = float(ratio.get(name, 0.0) or 0.0)
            m = float(mean.get(name, 0.0) or 0.0)
            color = ui_theme.LABEL_COLORS.get(name, ui_theme.ACCENT)
            slot["name"].setText(name)
            slot["name"].setStyleSheet("color: %s; font-weight: 600;" % color)
            slot["bar"].setStyleSheet(_chunk_style(color))
            slot["bar"].setValue(max(0, min(1000, int(round(p * 1000)))))
            slot["pct"].setText("占比 %s · 均值 %s" % (_fmt_pct(p), _fmt_pct(m)))
            slot["row"].setVisible(True)
        self.lb_dist_title.setVisible(bool(names))

    def _fill_batch_table(self):
        rows = (self._nav_rows if self._nav_rows
                and isinstance(self._nav_rows[0], dict) else [])
        self.tbl_batch.setRowCount(len(rows))
        for i, r in enumerate(rows):
            hit = r.get("hit")
            if r.get("has_label"):
                verdict = "一致" if str(hit) == "1" else "不一致"
            else:
                verdict = "—"
            gt = str(r.get("gt") or "无")
            cells = [
                str(r.get("win_id", "")),
                _video_short(r.get("video_name") or ""),
                str(r.get("t_start") or ""),
                str(r.get("pred") or ""),
                _fmt_pct(r.get("confidence")),
                gt,
                verdict,
            ]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if j == 3:
                    item.setForeground(QColor(ui_theme.LABEL_COLORS.get(
                        str(r.get("pred") or ""), ui_theme.ACCENT)))
                elif j == 6:
                    if verdict == "一致":
                        item.setForeground(QColor(ui_theme.OK))
                    elif verdict == "不一致":
                        item.setForeground(QColor(ui_theme.BAD))
                    else:
                        item.setForeground(QColor(ui_theme.MUTED))
                elif j == 0:
                    item.setTextAlignment(Qt.AlignCenter)
                self.tbl_batch.setItem(i, j, item)
        if rows:
            self.tbl_batch.selectRow(0)

    def _on_table_clicked(self, row, _col):
        if 0 <= row < len(self._nav_rows):
            self._nav_show(row)

    def _open_batch_out(self):
        d = self._batch_out_dir
        if not d or not os.path.isdir(d):
            return
        try:
            if os.name == "nt":
                os.startfile(d)
            else:
                subprocess.Popen(["xdg-open", d])
        except Exception as exc:
            self._set_status("打开结果目录失败：%s" % exc, "bad")

    def _nav_prev(self):
        self._nav_move(-1)

    def _nav_next(self):
        self._nav_move(1)

    def _nav_move(self, delta):
        if self._infer_mode == "single":
            self._ensure_nav_single()
        if not self._nav_rows:
            return
        idx = self._nav_idx if self._nav_idx >= 0 else 0
        idx = max(0, min(len(self._nav_rows) - 1, idx + delta))
        self._nav_show(idx)

    def _nav_toggle_play(self):
        try:
            self.video.toggle()
        except Exception:
            pass

    def _nav_show(self, idx):
        """上块核心：加载对应小视频 + 渲染当前窗结果（批量结果行 / 单窗 txt）。"""
        if not (0 <= idx < len(self._nav_rows)):
            return
        self._nav_idx = idx
        item = self._nav_rows[idx]
        self.lb_nav_pos.setText("%d / %d" % (idx + 1, len(self._nav_rows)))
        if isinstance(item, dict):
            self._render_batch_row(item)
            raw_wid = item.get("win_id")
            win_id = int(raw_wid) if raw_wid is not None else -1   # 0 是合法 win_id，不能用 or -1
            name = str(item.get("txt") or "")
            self.lb_nav_info.setText("win %s · 预测 %s（%s）· %s" % (
                item.get("win_id"), item.get("pred"),
                _fmt_pct(item.get("confidence")),
                _video_short(item.get("video_name") or "")))
        else:
            path = str(item)
            name = os.path.basename(path)
            win_id = -1
            m = re.search(r"win_([0-9]+)[.]txt$", name, re.I)
            if m:
                win_id = int(m.group(1))
            if self._infer_mode == "single":
                self.load_txt(path)
            self._reset_result_view()
            self.lb_hint.setText("该窗尚未推理 · 点「开始批量推理」后会在此显示预测与概率")
            self.lb_nav_info.setText("win %s · 尚未推理" % (win_id if win_id >= 0 else "?"))
            self._set_status("第 %d / %d 窗（未推理）" % (idx + 1, len(self._nav_rows)))
        self.lb_nav_txt.setText(name)
        # 小视频：<工程>/video/win_%06d.mp4，找不到只显示占位、不报错
        vp = slicer.clip_path(self._nav_project, win_id) if win_id >= 0 else ""
        if vp and os.path.isfile(vp):
            try:
                self.video.load(vp)
                self.video.set_loop(True)
                self.video.play()
            except Exception as exc:
                self.video.show_message("（小视频加载失败：%s）" % exc)
        else:
            self.video.show_message(
                "（无对应切片视频 · %s）" % (os.path.basename(vp) if vp else "未知 win_id"))
        if isinstance(item, dict):
            try:
                self.tbl_batch.selectRow(idx)
            except Exception:
                pass

    def _render_batch_row(self, row):
        """复用单窗 _render_result()：把批量结果行拼成同结构 JSON 渲染到上块。"""
        names = self._batch_label_names
        pred = str(row.get("pred") or "—")
        try:
            conf = float(row.get("confidence") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        probs = row.get("probs") or {}
        topk = [{"label": k, "p": float(v)} for k, v in
                sorted(probs.items(), key=lambda kv: -float(kv[1]))][:5]
        gt_text = str(row.get("gt") or "")
        has_label = bool(row.get("has_label"))
        mode = "split" if (" / 右 " in gt_text and gt_text.startswith("左 ")) else "whole"
        gt_whole, gt_left, gt_right = [], [], []
        if mode == "split":
            a, b = gt_text[2:].split(" / 右 ", 1)
            gt_left = [x.strip() for x in a.split("、") if x.strip() and x.strip() != "—"]
            gt_right = [x.strip() for x in b.split("、") if x.strip() and x.strip() != "—"]
        else:
            gt_whole = [x.strip() for x in gt_text.split("、")
                        if x.strip() and x.strip() != "—"]
        txt = {
            "win_id": row.get("win_id"),
            "video_name": row.get("video_name"),
            "t_start": row.get("t_start"),
            "quality": row.get("quality"),
            "mode": mode, "has_label": has_label,
            "gt_whole": gt_whole, "gt_left": gt_left, "gt_right": gt_right,
            "gt_single": "" if mode == "split" else (gt_whole[0] if gt_whole else ""),
            "has_boundary": False, "partial": False,
        }
        prediction = {
            "label": pred, "confidence": conf,
            "index": names.index(pred) if pred in names else None,
            "topk": topk,
        }
        n_rows = row.get("n_rows") or "?"
        window = {
            "checks": {"n_rows_ok": True, "slots_ok": True, "first_offset_ms": None},
            "n_rows": n_rows, "valid_slots": n_rows,
            "row_start": "", "row_end": "",
            "raw_csv": self._batch_summary.get("raw_csv") or "",
        }
        entry = self._current_entry() or {}
        s = self._batch_summary
        run = {
            "run": s.get("run") or entry.get("run") or "?",
            "variant": entry.get("variant") or "—",
            "fold": s.get("fold") or "",
            "arch": s.get("arch") or entry.get("arch") or "",
            "in_ch": entry.get("in_ch"),
            "label_set": s.get("label_set") or "",
            "num_classes": entry.get("num_classes"),
            "test_fixed_f1": entry.get("test_fixed_f1"),
            "test_support": entry.get("test_support"),
            "best_epoch": entry.get("best_epoch"),
            "trained_at": entry.get("trained_at"),
            "dataset": entry.get("dataset"),
        }
        env = {"device": s.get("device"), "elapsed_s": s.get("elapsed_s")}
        data = {"ok": True, "txt": txt, "prediction": prediction,
                "window": window, "run": run, "env": env, "warnings": []}
        self._render_result(data, quiet=True)
        self._set_status("批量浏览 第 %d / %d 窗 · %s（%s）" % (
            self._nav_idx + 1, len(self._nav_rows), pred, _fmt_pct(conf)))

    # ------------------------------------------------------------- 运行推理
    def _validate_run(self):
        if registry is None:
            return "模型注册表不可用：%s" % (_REGISTRY_IMPORT_ERROR or "未知错误")
        if self._infer_mode == "batch":
            if not self._batch_dir or not os.path.isdir(self._batch_dir):
                return "请先选择含 win_*.txt 的文件夹"
            if self._batch_txt_count() == 0:
                return "该文件夹里没有 win_*.txt"
        else:
            if not self._txt_path or not os.path.isfile(self._txt_path):
                return "请先选择存在的标注 txt"
            if self._txt_meta is None:
                return "txt 尚未解析成功"
            if self._media_error is not None:
                return "原表未解析：%s（请用「改选原始 CSV…」指定）" % self._media_error
        entry = self._current_entry()
        if entry is None:
            return "请选择模型 checkpoint"
        if not entry.get("supported"):
            detail = "；".join(str(w) for w in (entry.get("warnings") or [])) or "不支持"
            return "该 checkpoint 不可用：%s" % detail
        if not (entry.get("run_config") and os.path.isfile(entry["run_config"])):
            return "checkpoint 的 config.json 不存在：%s" % entry.get("run_config")
        if not (entry.get("checkpoint") and os.path.isfile(entry["checkpoint"])):
            return "checkpoint 权重不存在：%s" % entry.get("checkpoint")
        python = self._python_path()
        if not python or not os.path.isfile(python):
            return "推理解释器不存在：%s（请浏览选择 DL2027 的 python.exe）" % python
        return ""

    def start_infer(self):
        """主按钮：校验 → 按模式分流（单独 / 批量）；一次只允许一个推理。"""
        if self._running:
            return
        error = self._validate_run()
        if error:
            self._set_status(error, "bad")
            return
        if self._infer_mode == "batch":
            return self._start_batch()
        entry = self._current_entry()
        out_dir = tempfile.mkdtemp(prefix="night_imu_infer_")
        out_json = os.path.join(out_dir, "result.json")
        try:
            argv = config.infer_argv(
                self._python_path(), entry["run_config"], self._txt_path, out_json,
                data_csv=self._data_csv, checkpoint=entry["checkpoint"],
                device=self._device())
        except Exception as exc:
            self._set_status("组装推理命令失败：%s" % exc, "bad")
            return
        self._last_json_text = ""
        self._last_result = None
        self._reset_result_view()
        self.lb_hint.setText("推理中…（首次需加载 torch，约 3–8 s）")
        self._save_setting("infer_python", self._python_path())
        self._set_running(True, "加载模型中…（首次约 3–8 s，单窗约 1–8 s）")
        worker = _InferWorker(
            argv, cwd=config.CODE_DIR, env=config.infer_subprocess_env(),
            timeout=INFER_TIMEOUT_S, parent=self)
        worker.done.connect(self._on_infer_done)
        self._worker = worker
        worker.start()

    def _on_infer_done(self, payload):
        payload = payload if isinstance(payload, dict) else {}
        self._set_running(False)
        out_json = str(payload.get("out_json") or "")
        data = None
        if out_json and os.path.isfile(out_json):
            try:
                with open(out_json, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
            except Exception:
                data = None
        if not isinstance(data, dict):
            data = self._parse_stdout_json(payload.get("stdout"))
        if not isinstance(data, dict):
            if payload.get("timed_out") or payload.get("error"):
                message = payload.get("error") or "推理超时"
            else:
                message = "推理失败（没有结果 JSON，退出码 %s）" % payload.get("returncode")
            self._show_error_view(message, self._error_detail(payload))
            self._set_status(message, "bad")
            self.lb_env.setText("")
            return
        self._last_json_text = json.dumps(data, ensure_ascii=False, indent=2)
        if not data.get("ok"):
            stage = str(data.get("stage") or "?")
            error = str(data.get("error") or "推理失败")
            detail = data.get("detail") or self._error_detail(payload)
            message = "推理失败 · 阶段 %s：%s" % (stage, error)
            self._show_error_view(message, detail)
            self._set_status("推理失败（%s）" % stage, "bad")
            self.b_copy.setEnabled(True)
            self.lb_env.setText("")
            return
        self._render_result(data, payload)

    @staticmethod
    def _parse_stdout_json(stdout):
        for line in reversed(str(stdout or "").replace("\r\n", "\n").split("\n")):
            line = line.strip()
            if not (line.startswith("{") and line.endswith("}")):
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    @staticmethod
    def _error_detail(payload):
        parts = []
        stderr = _tail_lines(payload.get("stderr"), 20)
        if stderr:
            parts.append(stderr)
        stdout = _tail_lines(payload.get("stdout"), 5)
        if stdout and not stderr:
            parts.append(stdout)
        return "\n".join(parts)

    # ------------------------------------------------------------- 结果渲染
    def _render_result(self, data, payload=None, quiet=False):
        txt = data.get("txt") or {}
        pred = data.get("prediction") or {}
        run = data.get("run") or {}
        window = data.get("window") or {}
        env = data.get("env") or {}
        warnings = [str(w) for w in (data.get("warnings") or []) if str(w).strip()]

        # ---- 预测 + 置信度 + 真值对照
        label = str(pred.get("label") or "—")
        color = ui_theme.LABEL_COLORS.get(label, ui_theme.ACCENT)
        self.lb_pred.setText(label)
        self.lb_pred.setStyleSheet("color: %s; font-size: 26px; font-weight: 800;" % color)
        self.lb_conf.setText("置信度 %s · 预测类别 #%s" % (
            _fmt_pct(pred.get("confidence")),
            (pred.get("index") + 1) if isinstance(pred.get("index"), int) else "—"))

        self._render_gt_compare(txt, label)

        # ---- top-k 概率条
        topk = list(pred.get("topk") or [])[:5]
        for row in self._prob_rows:
            row["row"].setVisible(False)
        for i, row in enumerate(self._prob_rows):
            if i >= len(topk):
                continue
            item = topk[i] or {}
            item_label = str(item.get("label") or "—")
            try:
                prob = float(item.get("p"))
            except (TypeError, ValueError):
                prob = 0.0
            item_color = ui_theme.LABEL_COLORS.get(item_label, ui_theme.ACCENT)
            row["name"].setText("%d. %s" % (i + 1, item_label))
            row["name"].setStyleSheet(
                "color: %s; font-weight: 600; font-size: 12px;" % item_color)
            row["bar"].setStyleSheet(_chunk_style(item_color))
            row["bar"].setValue(max(0, min(1000, int(round(prob * 1000)))))
            row["pct"].setText(_fmt_pct(prob))
            row["pct"].setStyleSheet("color: %s; font-size: 12px;" % item_color)
            row["row"].setVisible(True)
        self.lb_topk_title.setVisible(bool(topk))

        # ---- 窗口信息
        checks = window.get("checks") or {}
        n_rows = window.get("n_rows")
        valid_slots = window.get("valid_slots")
        first_offset = checks.get("first_offset_ms")
        rows_ok = checks.get("n_rows_ok")
        slots_ok = checks.get("slots_ok")
        win_values = {
            "win_id": str(txt.get("win_id") if txt.get("win_id") is not None else "—"),
            "video": str(txt.get("video_name") or "—"),
            "t_start": str(txt.get("t_start") or "—"),
            "quality": str(txt.get("quality") or "—"),
            "rows_ok": ("行号区间一致（row_start=%s ~ row_end=%s · n_rows=%s）"
                        % (window.get("row_start"), window.get("row_end"), n_rows))
                       if rows_ok else
                       ("n_rows=%s 与行号区间长度不一致，窗口可能错位" % n_rows),
            "slots_ok": ("有效槽 %s / %s" % (valid_slots, n_rows)) if slots_ok else
                        ("有效槽 %s != n_rows=%s" % (valid_slots, n_rows)),
            "first_offset_ms": ("—" if first_offset is None else
                                "%s ms%s" % (first_offset,
                                             "" if 0 <= first_offset < 1000 else "（不在 0–1000 ms）")),
            "raw_csv": str(window.get("raw_csv") or "—"),
        }
        for key, value in win_values.items():
            widget = self._win_values.get(key)
            if widget is None:
                continue
            widget.setText(value)
            widget.setToolTip(value)
        for key, good in (("rows_ok", rows_ok), ("slots_ok", slots_ok)):
            widget = self._win_values.get(key)
            if widget is not None:
                widget.setStyleSheet("color: %s;" % (ui_theme.MUTED if good else ui_theme.BAD))

        # ---- 模型信息
        fold = str(run.get("fold") or "")
        run_line = "%s / %s" % (run.get("run") or "?", run.get("variant") or "—")
        run_line = run_line.rstrip(" /") + (" · 折 %s" % fold if fold else " · 单跑")
        arch_line = "%s · %sch · %s（%s）" % (
            ui_theme.arch_label(run.get("arch") or ""),
            run.get("in_ch") if run.get("in_ch") is not None else "?",
            run.get("label_set") or "?",
            _class_count_text(run.get("num_classes")),
        )
        metric_line = "fixed F1 %s · support %s" % (
            _fmt_f1(run.get("test_fixed_f1")),
            run.get("test_support") if run.get("test_support") else "—")
        model_values = {
            "run": run_line,
            "arch": arch_line,
            "metric": metric_line,
            "best_epoch": str(run.get("best_epoch") if run.get("best_epoch") is not None else "—"),
            "trained_at": str(run.get("trained_at") or "—"),
            "dataset": str(run.get("dataset") or "—"),
        }
        for key, value in model_values.items():
            widget = self._model_values.get(key)
            if widget is not None:
                widget.setText(value)
                widget.setToolTip(value)

        # ---- 警告
        if warnings:
            self.lb_warn.setText("\n".join("! " + w for w in warnings))
            self.lb_warn.setVisible(True)
        else:
            self.lb_warn.setVisible(False)

        # ---- 运行环境 / 状态
        env_bits = []
        if env.get("device"):
            env_bits.append(str(env["device"]))
        if env.get("torch"):
            env_bits.append("torch %s" % env["torch"])
        if env.get("elapsed_s") is not None:
            env_bits.append(_fmt_elapsed(env.get("elapsed_s")))
        self.lb_env.setText(" · ".join(env_bits))
        self._last_result = data
        self._show_result_view()
        if quiet:                       # 批量逐窗浏览：不重复刷「推理完成」状态
            return
        self._set_status("推理完成 · %s" % " · ".join(env_bits) if env_bits else "推理完成", "ok")
        self.status.emit("④ 推理完成：%s（%s）" % (label, _fmt_pct(pred.get("confidence"))))

    def _render_gt_compare(self, txt, pred_label):
        mode = str(txt.get("mode") or "")
        gt_whole = [str(x) for x in (txt.get("gt_whole") or [])]
        gt_left = [str(x) for x in (txt.get("gt_left") or [])]
        gt_right = [str(x) for x in (txt.get("gt_right") or [])]
        gt_single = str(txt.get("gt_single") or "")
        has_label = bool(txt.get("has_label"))

        def _join(items):
            return "、".join(items) if items else "—"

        if not has_label or (not gt_whole and not gt_left and not gt_right):
            self.lb_gt.setText("真值：无（该窗无人工标签）")
            self.lb_gt.setStyleSheet("color: %s; font-size: 12px;" % ui_theme.MUTED)
            self.lb_split.setVisible(False)
            return

        if mode == "split":
            hit = pred_label in (gt_left + gt_right)
            color = ui_theme.OK if hit else ui_theme.BAD
            mark = "命中一侧" if hit else "不一致"
            self.lb_gt.setText("真值：左 %s / 右 %s　%s" % (_join(gt_left), _join(gt_right), mark))
            self.lb_gt.setStyleSheet("color: %s; font-size: 12px;" % color)
            self._render_split_line(txt)
        else:
            targets = gt_whole or ([gt_single] if gt_single else [])
            hit = pred_label in targets
            gt_text = gt_single if gt_single else _join(targets)
            color = ui_theme.OK if hit else ui_theme.BAD
            mark = "一致" if hit else "不一致"
            self.lb_gt.setText("真值：%s　%s" % (gt_text, mark))
            self.lb_gt.setStyleSheet("color: %s; font-size: 12px;" % color)
            self.lb_split.setVisible(False)

    def _render_split_line(self, txt):
        parts = []
        left = [str(x) for x in (txt.get("gt_left") or [])]
        right = [str(x) for x in (txt.get("gt_right") or [])]
        parts.append("左 %s / 右 %s" % ("、".join(left) or "—", "、".join(right) or "—"))
        boundary_class = txt.get("boundary_class")
        if txt.get("has_boundary"):
            parts.append("boundary=%s/120" % boundary_class)
        else:
            parts.append("无分界")
        if txt.get("partial"):
            parts.append("partial")
        self.lb_split.setText(" · ".join(parts))
        self.lb_split.setVisible(True)

    # ------------------------------------------------------------- 复制 / 关闭
    def _reset_copy_text(self):
        self.b_copy.setText("复制结果 JSON")

    def copy_result_json(self):
        text = self._last_json_text
        if not text:
            return
        app = QApplication.instance()
        if app is not None:
            try:
                app.clipboard().setText(text)
            except Exception:
                pass
        self.b_copy.setText("已复制")
        self._copy_timer.start()

    def on_activated(self):
        """切到本页时调用：懒刷新模型 + 工程列表 + 恢复上次 txt/模型选择。"""
        self._load_projects(preserve=True)
        keep = self._current_entry_id() or self._pending_model_id
        self.refresh_models(preserve_id=keep)
        txt = self.ed_txt.text().strip().strip('"') or str(self.settings.get("last_txt") or "")
        if txt and os.path.isfile(txt):
            if txt != self._txt_path or self._txt_meta is None:
                self.load_txt(txt)
            else:
                self._resolve_media()
                self._render_txt_info()
        elif not txt and self._txt_path:
            self._clear_txt()
        # 恢复上次 checkpoint（在已有 txt 自动选折之后，用户上次的选择优先）
        last_id = str(self.settings.get("last_model_id") or "")
        if last_id and last_id != self._current_entry_id():
            self._select_entry(last_id)

    def shutdown(self):
        """关闭窗口时调用：终止推理 / 批量 / 探测线程，停轮询、释放小视频。"""
        try:
            self._batch_timer.stop()
        except Exception:
            pass
        for attr in ("_worker", "_batch_worker", "_probe_worker"):
            worker = getattr(self, attr, None)
            try:
                if worker is not None and worker.isRunning():
                    worker.terminate()
                    worker.wait(3000)
            except Exception:
                pass
            setattr(self, attr, None)
        try:
            self.video.release()
        except Exception:
            pass
        self._running = False
        self._probing = False
        self._batch_running = False
