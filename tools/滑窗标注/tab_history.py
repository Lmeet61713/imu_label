# -*- coding: utf-8 -*-
"""⑤ 训练日志页：只读扫描训练产物，三种样式展示历史 run 指标。

数据来源
    ``night_imu.downstream.registry.discover_histories()``（只读 JSON，不 import torch）。
本页只读项目数据、不写任何产物；``settings`` 与主窗共享（切换控件时原地改 dict）。

三种样式共用同一份 record 与同一个展开明细 ``_detail_panel(record)``：
    metric_notes / warnings（橙色）/ paths（可选中长路径）/ raw_metrics / 逐折小表。

样式
    A card     卡片条（左侧 training_mode 色带 + 时间/类型/架构/标签集 chips + 指标 chips）
    B timeline 时间轴（左侧 MM-DD HH:MM + 类型色圆点 + 竖线，右侧内容卡片）
    C compact  紧凑表格（QGridLayout 列对齐：时间|类型|架构|标签集|F1 加权|R²|展开）
所有行均可「展开 / 收起」查看明细；筛选 / 搜索 / 样式切换直接重建列表（44 条）。
"""
from __future__ import annotations

import html
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import config
import ui_theme

# ---------------------------------------------------------------- 常量
KIND_LABELS = {
    "pretrain": "预训练",
    "downstream_cv": "CV",
    "downstream_single": "单跑",
    "legacy_downstream": "旧产物",
    "ml": "机器学习",
}
CARD_KINDS = ("downstream_cv", "downstream_single", "legacy_downstream")

MODE_FILTERS = (
    ("all", "全部"),
    ("pretrain_only", "仅预训练"),
    ("pretrain_finetune", "预训练-下游微调"),
    ("pretrain_freeze", "冻结 encoder 微调"),
    ("from_scratch", "从零下游"),
    ("ml", "机器学习"),
)
ARCH_FILTERS = (
    ("all", "全部"),
    ("tcn", "TCN"),
    ("tcn_tf", "TCN+TF"),
    ("cnn", "CNN"),
    ("cnn_tf", "CNN+TF"),
    ("tcn_cbam", "TCN+CBAM"),
    ("unknown", "未知"),
)
KNOWN_ARCH_KEYS = tuple(ui_theme.ARCH_LABELS)

PATH_LABELS = {
    "config": "配置",
    "source_config": "源配置",
    "summary": "汇总",
    "report": "报告",
    "checkpoint": "权重",
    "best": "最佳",
    "test": "测试",
    "encoder": "encoder",
    "model": "model",
    "variant_dir": "变体目录",
    "metrics": "指标文件",
}

_SCAN_HINT = "只读扫描 posttrain/runs + artifacts/pretrain（+ artifacts/ml）"

# 动态配色走「页面级 QSS + 动态属性」，避免每个 chip 单独 setStyleSheet（重建提速）
_DYNAMIC_QSS = "\n".join(
    ['QLabel#metricChip[modechip="{0}"] {{ background:{1}; color:{2}; }}'.format(
        key, ui_theme.tint(color, 0.14), color)
     for key, color in ui_theme.MODE_COLORS.items()]
    + ['QLabel#metricChip[archchip="{0}"] {{ background:{1}; color:{2}; }}'.format(
        key, ui_theme.tint(color, 0.14), color)
       for key, color in ui_theme.ARCH_COLORS.items()]
    + ['QLabel#metricChip[badchip="1"] {{ background:{0}; color:{1}; }}'.format(
        ui_theme.BAD_BG, ui_theme.BAD)]
    + ['QFrame#accentBar[modecolor="{0}"] {{ background:{1}; border-radius:2px; }}'.format(
        key, color) for key, color in ui_theme.MODE_COLORS.items()]
    + ['QFrame#timelineDot[modecolor="{0}"] {{ background:{1}; border-radius:5px; }}'.format(
        key, color) for key, color in ui_theme.MODE_COLORS.items()]
    + ['QLabel#logDetail[modecolor="{0}"] {{ color:{1}; font-weight:600; '
       'font-size:12px; }}'.format(key, color)
       for key, color in ui_theme.MODE_COLORS.items()]
    + ['QLabel#logDetail[archcolor="{0}"] {{ color:{1}; font-weight:600; '
       'font-size:12px; }}'.format(key, color)
       for key, color in ui_theme.ARCH_COLORS.items()]
    + ['QLabel#logDetail[foldstate="empty"] {{ color:%s; font-weight:600; '
       'font-size:12px; }}' % ui_theme.WARN,
       'QLabel#logDetail[foldstate="ok"] {{ color:%s; font-size:12px; }}'
       % ui_theme.MUTED]
)


# ---------------------------------------------------------------- 小工具
def _num(value):
    """转 float；None / bool / 非数字 → None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:      # NaN
        return None
    return out


def _fmt(value, nd=4):
    n = _num(value)
    return "—" if n is None else ("%.*f" % (nd, n))


def _int_text(value):
    n = _num(value)
    if n is None:
        return "—"
    return str(int(round(n))) if abs(n - round(n)) < 1e-9 else ("%.1f" % n)


def _raw_text(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    n = _num(value)
    if n is not None:
        return ("%.6f" % n).rstrip("0").rstrip(".")
    return str(value)


def _short_time(text):
    """'2026-11-26 12:26' → '11-26 12:26'（时间轴左列用）；异常时原样返回。"""
    t = str(text or "").strip()
    if len(t) >= 16 and t[4] == "-" and t[7] == "-":
        return "%s %s" % (t[5:10], t[11:16])
    return t or "未知时间"


def _esc(text):
    return html.escape(str(text or ""))


# ---------------------------------------------------------------- 页面
class TabHistory(QWidget):
    """⑤ 训练日志页。接口：TabHistory(settings, parent)、refresh()、on_activated()。"""

    def __init__(self, settings=None, parent=None):
        super().__init__(parent)
        self.setObjectName("page")
        self.settings = settings if isinstance(settings, dict) else {}
        self.records = []
        self._filtered = []
        self._details = {}          # (style, record_id) -> [divider, panel]（懒创建）
        self._row_cache = {}        # (style, record_id) -> (row_widget, expander)；复用行提速
        self._expanded = set()      # 展开状态按 record id 记忆（重建后恢复）
        self._loaded = False
        self._last_refresh = 0.0
        self._scan_error = ""
        self.last_scan_ms = 0.0
        self.last_build_ms = 0.0
        self.setStyleSheet(_DYNAMIC_QSS)      # 页面级动态配色（只解析一次）
        self._build_ui()
        self._empty_feed("正在扫描训练产物…", "切到本页通常会自动刷新；也可点右上角「刷新」")

    # ------------------------------------------------------------ UI 骨架
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        header = QFrame()
        header.setObjectName("card")
        head = QVBoxLayout(header)
        head.setContentsMargins(16, 12, 16, 12)
        head.setSpacing(8)

        title_row = QHBoxLayout()
        title = QLabel("⑤ 训练日志 · 历史模型结果")
        title.setObjectName("h1")
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.lb_scan = QLabel("尚未加载")
        self.lb_scan.setObjectName("faint")
        title_row.addWidget(self.lb_scan)
        head.addLayout(title_row)

        self.lb_hint = QLabel("%s；共 0 条" % _SCAN_HINT)
        self.lb_hint.setObjectName("hint")
        head.addWidget(self.lb_hint)

        # 筛选行：类型 / 架构 / 搜索 / 冒烟 / 刷新
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self._hint_label("类型"))
        self.cb_mode = QComboBox()
        self.cb_mode.setObjectName("filter")
        for key, text in MODE_FILTERS:
            self.cb_mode.addItem(text, key)
        row.addWidget(self.cb_mode)

        row.addWidget(self._hint_label("架构"))
        self.cb_arch = QComboBox()
        self.cb_arch.setObjectName("filter")
        for key, text in ARCH_FILTERS:
            self.cb_arch.addItem(text, key)
        row.addWidget(self.cb_arch)

        row.addWidget(self._hint_label("搜索"))
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("匹配 run / title，如 cv_five_v6")
        self.ed_search.setClearButtonEnabled(True)
        self.ed_search.setMinimumWidth(230)
        row.addWidget(self.ed_search)

        self.ck_smoke = QCheckBox("包含冒烟 run")
        row.addWidget(self.ck_smoke)
        row.addStretch(1)
        self.b_refresh = QPushButton("刷新")
        row.addWidget(self.b_refresh)
        head.addLayout(row)

        # 样式行：样式下拉 + 当前显示计数
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(self._hint_label("样式"))
        self.cb_style = QComboBox()
        self.cb_style.setObjectName("filter")
        for key, text in ui_theme.HISTORY_STYLES:
            self.cb_style.addItem(text, key)
        row2.addWidget(self.cb_style)
        row2.addStretch(1)
        self.lb_count = QLabel("显示 0 / 共 0 条")
        self.lb_count.setObjectName("hint")
        row2.addWidget(self.lb_count)
        head.addLayout(row2)

        root.addWidget(header)

        # 主体：滚动区 + 纵向日志条
        self.scroll = QScrollArea()
        self.scroll.setObjectName("logScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.feed = QWidget()
        self.feed.setObjectName("logFeed")
        self.feed_layout = QVBoxLayout(self.feed)
        self.feed_layout.setContentsMargins(0, 0, 8, 8)
        self.feed_layout.setSpacing(8)
        self.scroll.setWidget(self.feed)
        root.addWidget(self.scroll, 1)

        # 初值（先设值再连信号，避免构造期反复重建）
        self._set_combo_data(self.cb_style, self.settings.get("history_style", "card"),
                             fallback="card")
        self._set_combo_data(self.cb_mode, self.settings.get("history_filter_mode", "all"),
                             fallback="all")
        self._set_combo_data(self.cb_arch, self.settings.get("history_filter_arch", "all"),
                             fallback="all")
        self.ck_smoke.setChecked(bool(self.settings.get("history_show_smoke", False)))

        self.b_refresh.clicked.connect(self.refresh)
        self.cb_mode.currentIndexChanged.connect(self._on_filter_changed)
        self.cb_arch.currentIndexChanged.connect(self._on_filter_changed)
        self.ed_search.textChanged.connect(self._on_filter_changed)
        self.ck_smoke.stateChanged.connect(self._on_filter_changed)
        self.cb_style.currentIndexChanged.connect(self._on_style_changed)

    @staticmethod
    def _hint_label(text):
        lab = QLabel(text)
        lab.setObjectName("hint")
        return lab

    @staticmethod
    def _set_combo_data(combo, value, fallback):
        idx = combo.findData(str(value or ""))
        if idx < 0:
            idx = combo.findData(fallback)
        combo.setCurrentIndex(max(0, idx))

    # ------------------------------------------------------------ 对外接口
    def refresh(self):
        """重新扫描训练产物并重绘列表。"""
        t0 = time.perf_counter()
        records = []
        err = ""
        try:
            config.ensure_code_on_path()
            from night_imu.downstream import registry
            records = list(registry.discover_histories())
        except Exception as exc:            # 数据目录/代码缺失时页面给出提示，不崩溃
            err = "%s: %s" % (exc.__class__.__name__, exc)
        self.last_scan_ms = (time.perf_counter() - t0) * 1000.0
        self._scan_error = err
        self.records = records
        self._invalidate_rows()
        self._loaded = True
        self._last_refresh = time.monotonic()
        self._rebuild()

    def on_activated(self):
        """主窗切到本页时调用：懒加载，过期（>8s）自动重扫。"""
        if not self._loaded or (time.monotonic() - self._last_refresh) > 8.0:
            self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._loaded:
            self.refresh()

    # ---- 供离屏自测 / 外部脚本使用的便捷接口
    def set_style(self, key):
        """切换到指定样式（card/timeline/compact），等同下拉框选择。"""
        idx = self.cb_style.findData(str(key or ""))
        if idx >= 0:
            self.cb_style.setCurrentIndex(idx)

    def visible_records(self):
        """当前筛选后显示的 record 列表（时间倒序）。"""
        return list(self._filtered)

    # ------------------------------------------------------------ 筛选 / 排序
    def _style(self):
        return str(self.cb_style.currentData() or "card")

    def _matches(self, rec):
        mode = str(self.cb_mode.currentData() or "all")
        if mode != "all" and str(rec.get("training_mode") or "unknown") != mode:
            return False
        arch = str(self.cb_arch.currentData() or "all")
        if arch != "all":
            a = str(rec.get("arch") or "")
            if arch == "unknown":
                if a in KNOWN_ARCH_KEYS:
                    return False
            elif a != arch:
                return False
        if not self.ck_smoke.isChecked() and rec.get("smoke"):
            return False
        query = self.ed_search.text().strip().lower()
        if query:
            hay = ("%s\n%s" % (rec.get("run") or "", rec.get("title") or "")).lower()
            if query not in hay:
                return False
        return True

    def _on_filter_changed(self):
        if not getattr(self, "feed_layout", None):
            return
        self._write_settings(history_filter_mode=str(self.cb_mode.currentData() or "all"),
                             history_filter_arch=str(self.cb_arch.currentData() or "all"),
                             history_show_smoke=bool(self.ck_smoke.isChecked()))
        self._rebuild()

    def _on_style_changed(self):
        if not getattr(self, "feed_layout", None):
            return
        self._write_settings(history_style=self._style())
        self._rebuild()

    def _write_settings(self, **kwargs):
        try:
            self.settings.update(kwargs)
        except Exception:
            pass

    # ------------------------------------------------------------ 列表重建
    def _rebuild(self):
        t0 = time.perf_counter()
        self._clear_feed()
        total = len(self.records)
        self.lb_hint.setText("%s；共 %d 条" % (_SCAN_HINT, total))
        if self._scan_error:
            self.lb_scan.setText("扫描失败：%s" % self._scan_error)
        else:
            self.lb_scan.setText("上次扫描 %s · %.0f ms · %d 条"
                                 % (time.strftime("%H:%M:%S"), self.last_scan_ms, total))

        visible = [rec for rec in self.records if self._matches(rec)]
        visible.sort(key=lambda rec: rec.get("timestamp") or 0.0, reverse=True)
        self._filtered = visible
        self.lb_count.setText("显示 %d / 共 %d 条" % (len(visible), total))

        if not visible:
            if self._scan_error:
                self._empty_feed("扫描训练产物失败", self._scan_error, bad=True)
            else:
                self._empty_feed("没有匹配的训练记录",
                                 "调整训练类型 / 架构 / 搜索条件，或点「刷新」重新扫描")
        else:
            style = self._style()
            if style == "compact":
                self.feed_layout.addWidget(self._compact_header())
            last = len(visible) - 1
            for idx, rec in enumerate(visible):
                self.feed_layout.addWidget(self._get_row(rec, is_last=(idx == last)))
            self.feed_layout.addStretch(1)
        try:
            self.scroll.verticalScrollBar().setValue(0)
        except Exception:
            pass
        self.last_build_ms = (time.perf_counter() - t0) * 1000.0

    def _get_row(self, rec, is_last=False):
        """取（或复用缓存中的）一条记录的行控件，并同步时间轴竖线 / 展开状态。"""
        style = self._style()
        rid = str(rec.get("id") or "")
        key = (style, rid)
        entry = self._row_cache.get(key)
        if entry is None:
            if style == "timeline":
                row, expander = self._timeline_row(rec, is_last=is_last)
            elif style == "compact":
                row, expander = self._compact_row(rec)
            else:
                row, expander = self._card_row(rec)
            row.setProperty("cache_style", style)
            self._row_cache[key] = (row, expander)
        else:
            row, expander = entry
        if style == "timeline":
            rail = getattr(row, "_timeline_rail", None)
            if rail is not None:
                rail.setVisible(not is_last)
        if entry is not None:
            row.show()                       # 缓存行：留在 logFeed 下，复用时不重新 reparent
        want = rid in self._expanded
        if expander.isChecked() != want:
            expander.setChecked(want)
        return row

    def _clear_feed(self):
        """清空列表：行控件隐藏后留在 logFeed 下做缓存（不销毁），其它控件直接销毁。"""
        layout = self.feed_layout
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is None:
                continue
            key = (str(widget.property("cache_style") or ""),
                   str(widget.property("record_id") or ""))
            entry = self._row_cache.get(key)
            if entry is not None and entry[0] is widget:
                widget.hide()
            else:
                self._drop_widget(widget)

    def _invalidate_rows(self):
        """训练产物重扫后行缓存失效（记录可能已增删），统一销毁。"""
        self._clear_feed()                    # 先把已挂载的行收回缓存，避免悬空布局项
        for row, _expander in self._row_cache.values():
            self._drop_widget(row)
        self._row_cache = {}
        self._details = {}

    @staticmethod
    def _drop_widget(widget):
        """立刻销毁旧行（deleteLater 在离屏/循环重建里可能延迟，导致旧控件堆积）。"""
        try:
            import shiboken6
            widget.hide()
            shiboken6.delete(widget)
        except Exception:
            widget.hide()
            widget.deleteLater()

    def _empty_feed(self, title, sub="", bad=False):
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.addStretch(1)
        lab = QLabel(title)
        lab.setObjectName("h2" if not bad else "bad")
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if bad:
            lab.setStyleSheet("color:%s; font-weight:700;" % ui_theme.BAD)
        lay.addWidget(lab)
        if sub:
            sub_lab = QLabel(sub)
            sub_lab.setObjectName("hint")
            sub_lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sub_lab.setWordWrap(True)
            lay.addWidget(sub_lab)
        lay.addStretch(1)
        box.setMinimumHeight(220)
        self.feed_layout.addWidget(box)

    # ------------------------------------------------------------ 行内公共件
    def _chip(self, text, obj="metricChip"):
        lab = QLabel(str(text))
        lab.setObjectName(obj)
        return lab

    @staticmethod
    def _mode_key(rec):
        mode = str(rec.get("training_mode") or "unknown")
        return mode if mode in ui_theme.MODE_COLORS else "unknown"

    @staticmethod
    def _arch_key(rec):
        arch = str(rec.get("arch") or "unknown")
        return arch if arch in ui_theme.ARCH_COLORS else "unknown"

    def _mode_chip(self, rec):
        chip = self._chip(ui_theme.mode_label(rec.get("training_mode")))
        chip.setProperty("modechip", self._mode_key(rec))
        return chip

    def _arch_chip(self, rec):
        chip = self._chip(ui_theme.arch_label(rec.get("arch")))
        chip.setProperty("archchip", self._arch_key(rec))
        return chip

    def _smoke_chip(self):
        chip = self._chip("冒烟")
        chip.setProperty("badchip", "1")
        return chip

    def _expander(self):
        btn = QToolButton()
        btn.setObjectName("expander")
        btn.setText("展开 +")
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip("展开 / 收起：逐折明细、说明、警告、产物路径")
        return btn

    @staticmethod
    def _tag_record(widget, rec):
        widget.setProperty("record_id", str(rec.get("id") or ""))
        widget.setProperty("kind", str(rec.get("kind") or ""))
        return widget

    def _tooltip(self, rec):
        parts = [
            str(rec.get("title") or rec.get("run") or ""),
            "%s · %s" % (ui_theme.mode_label(rec.get("training_mode")),
                         ui_theme.arch_label(rec.get("arch"))),
        ]
        if rec.get("dataset"):
            parts.append("数据集 %s" % rec.get("dataset"))
        if rec.get("label_set"):
            parts.append("标签集 %s" % rec.get("label_set"))
        parts.append("id %s" % (rec.get("id") or ""))
        return "\n".join(p for p in parts if p)

    def _meta_widgets(self, rec):
        """行内次要 chips：标签集·数据集（合并一个 chip）、冒烟。"""
        out = []
        label_set = str(rec.get("label_set") or "")
        dataset = str(rec.get("dataset") or "")
        if label_set and dataset:
            chip = self._chip("%s · %s" % (label_set, dataset))
            chip.setToolTip("标签集：%s（%s 类）\n数据集：%s"
                            % (label_set, rec.get("num_classes") or "?", dataset))
            out.append(chip)
        elif label_set:
            chip = self._chip(label_set)
            chip.setToolTip("标签集：%s（%s 类）" % (label_set, rec.get("num_classes") or "?"))
            out.append(chip)
        elif dataset:
            out.append(self._chip(dataset))
        if rec.get("smoke"):
            out.append(self._smoke_chip())
        return out

    def _title_label(self, rec):
        title = str(rec.get("title") or rec.get("run") or "?")
        kind = str(rec.get("kind") or "")
        if kind in CARD_KINDS:
            title = "%s · %s" % (KIND_LABELS.get(kind, kind), title)
        lab = QLabel(title)
        lab.setObjectName("logTitle")
        lab.setToolTip(self._tooltip(rec))
        return lab

    def _metric_chip_texts(self, rec):
        """按 record schema 生成指标 chip 文案（None 自动跳过）。"""
        kind = str(rec.get("kind") or "")
        metrics = rec.get("metrics") or {}
        out = []
        if kind == "pretrain":
            if _num(metrics.get("r2")) is not None:
                out.append("R² %.4f" % _num(metrics.get("r2")))
            if _num(metrics.get("macro_r2")) is not None:
                out.append("macro R² %.4f" % _num(metrics.get("macro_r2")))
            if _num(metrics.get("masked_mse")) is not None:
                out.append("MSE %.4f" % _num(metrics.get("masked_mse")))
            epochs = _num(rec.get("epochs"))
            if epochs is not None:
                text = "%s ep" % _int_text(epochs)
                if _num(rec.get("best_epoch")) is not None:
                    text += " / best %s" % _int_text(rec.get("best_epoch"))
                out.append(text)
        elif kind == "ml":
            for key, value in metrics.items():
                if _num(value) is not None:
                    out.append("%s %.3f" % (str(key), _num(value)))
        else:
            if _num(metrics.get("fixed_weighted")) is not None:
                out.append("F1 加权 %.4f" % _num(metrics.get("fixed_weighted")))
            if _num(metrics.get("fixed_mean")) is not None:
                if _num(metrics.get("fixed_std")) is not None:
                    out.append("F1 均值 %.4f±%.4f" % (_num(metrics.get("fixed_mean")),
                                                    _num(metrics.get("fixed_std"))))
                else:
                    out.append("F1 均值 %.4f" % _num(metrics.get("fixed_mean")))
            if _num(metrics.get("micro")) is not None:
                out.append("micro %.4f" % _num(metrics.get("micro")))
            if (not out) and _num(metrics.get("present_only_mean")) is not None:
                out.append("F1 present-only %.4f" % _num(metrics.get("present_only_mean")))
        return out

    def _fold_text(self, rec):
        folds = _num(rec.get("folds"))
        if folds is None:
            return ""
        real = _num(rec.get("real_folds"))
        return "%s/%s 折" % (_int_text(real), _int_text(folds))

    def _metric_widgets(self, rec):
        widgets = [self._chip(text) for text in self._metric_chip_texts(rec)]
        fold_text = self._fold_text(rec)
        if fold_text:
            widgets.append(self._chip(fold_text, obj="keyChip"))
        if not widgets:
            widgets.append(self._chip("无指标"))
        return widgets

    def _top_line(self, rec, expander, show_time=True):
        """卡片/时间轴内容第一行：时间 + 训练类型 chip + 架构 chip + 标签集/数据集 + 展开按钮。"""
        row = QHBoxLayout()
        row.setSpacing(6)
        if show_time:
            lab = QLabel(str(rec.get("timestamp_text") or "") or "未知时间")
            lab.setObjectName("logMeta")
            row.addWidget(lab)
        row.addWidget(self._mode_chip(rec))
        row.addWidget(self._arch_chip(rec))
        for widget in self._meta_widgets(rec):
            row.addWidget(widget)
        row.addStretch(1)
        row.addWidget(expander)
        return row

    def _chips_line(self, rec):
        row = QHBoxLayout()
        row.setSpacing(6)
        for widget in self._metric_widgets(rec):
            row.addWidget(widget)
        row.addStretch(1)
        return row

    def _wire_expander(self, rec, expander, attach):
        """展开按钮接线：首次展开时懒创建 divider + detailPanel。"""
        rec_id = str(rec.get("id") or "")
        key = (self._style(), rec_id)
        holder = self._details.get(key)

        def on_toggle(checked):
            nonlocal holder
            if checked:
                if holder is None:
                    divider = QFrame()
                    divider.setObjectName("divider")
                    divider.setFixedHeight(1)
                    panel = self._detail_panel(rec)
                    attach(divider, panel)
                    holder = [divider, panel]
                    self._details[key] = holder
                for widget in holder:
                    widget.setVisible(True)
                expander.setText("收起 -")
                self._expanded.add(rec_id)
                panel = holder[-1]
                QTimer.singleShot(0, lambda w=panel: self._ensure_visible(w))
            else:
                if holder is not None:
                    for widget in holder:
                        widget.setVisible(False)
                expander.setText("展开 +")
                self._expanded.discard(rec_id)

        expander.toggled.connect(on_toggle)
        if rec_id in self._expanded:
            expander.setChecked(True)

    def _ensure_visible(self, widget):
        """展开后在下一轮事件循环把明细滚入视野（不打断已有滚动位置）。"""
        try:
            self.scroll.ensureWidgetVisible(widget, 0, 24)
        except Exception:
            pass

    # ------------------------------------------------------------ 样式 A：卡片条
    def _card_row(self, rec):
        card = self._tag_record(QFrame(), rec)
        card.setObjectName("logCard")
        card.setToolTip(self._tooltip(rec))

        outer = QHBoxLayout(card)
        outer.setContentsMargins(8, 8, 10, 9)
        outer.setSpacing(9)

        bar = QFrame()
        bar.setObjectName("accentBar")
        bar.setFixedWidth(4)
        bar.setProperty("modecolor", self._mode_key(rec))
        bar.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        outer.addWidget(bar)

        body = QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(6)
        outer.addLayout(body, 1)

        expander = self._expander()
        body.addLayout(self._top_line(rec, expander))
        body.addWidget(self._title_label(rec))
        body.addLayout(self._chips_line(rec))

        def attach(divider, panel):
            body.addWidget(divider)
            body.addWidget(panel)

        self._wire_expander(rec, expander, attach)
        return card, expander

    # ------------------------------------------------------------ 样式 B：时间轴
    def _timeline_row(self, rec, is_last=False):
        wrap = QWidget()
        self._tag_record(wrap, rec)
        outer = QHBoxLayout(wrap)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        date = QLabel(_short_time(rec.get("timestamp_text")))
        date.setObjectName("logMeta")
        date.setFixedWidth(88)
        date.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        date.setToolTip(str(rec.get("timestamp_text") or ""))
        outer.addWidget(date)

        rail_col = QVBoxLayout()
        rail_col.setContentsMargins(0, 4, 0, 0)
        rail_col.setSpacing(0)
        dot = QFrame()
        dot.setObjectName("timelineDot")
        dot.setFixedSize(10, 10)
        dot.setProperty("modecolor", self._mode_key(rec))
        rail_col.addWidget(dot, 0, Qt.AlignmentFlag.AlignHCenter)
        rail = QFrame()                      # 始终创建；最后一行由 _get_row 隐藏
        rail.setObjectName("timelineRail")
        rail.setFixedWidth(2)
        rail.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        rail.setVisible(not is_last)
        rail_col.addWidget(rail, 1, Qt.AlignmentFlag.AlignHCenter)
        outer.addLayout(rail_col)
        wrap._timeline_rail = rail

        card = self._tag_record(QFrame(), rec)
        card.setObjectName("logCard")
        card.setToolTip(self._tooltip(rec))
        body = QVBoxLayout(card)
        body.setContentsMargins(10, 7, 10, 8)
        body.setSpacing(5)
        expander = self._expander()
        body.addLayout(self._top_line(rec, expander, show_time=False))
        body.addWidget(self._title_label(rec))
        body.addLayout(self._chips_line(rec))
        outer.addWidget(card, 1)

        def attach(divider, panel):
            body.addWidget(divider)
            body.addWidget(panel)

        self._wire_expander(rec, expander, attach)
        return wrap, expander

    # ------------------------------------------------------------ 样式 C：紧凑表格
    @staticmethod
    def _compact_columns(grid):
        for col, width in ((0, 118), (1, 128), (2, 84), (4, 96), (5, 84),
                           (6, 74), (7, 84)):
            grid.setColumnMinimumWidth(col, width)
        grid.setColumnStretch(3, 1)

    def _compact_header(self):
        header = QWidget()
        grid = QGridLayout(header)
        grid.setContentsMargins(10, 2, 10, 2)
        grid.setHorizontalSpacing(10)
        self._compact_columns(grid)
        for col, text in enumerate(("时间", "训练类型", "架构", "标签集",
                                    "F1 加权", "R²", "折", "明细")):
            lab = QLabel(text)
            lab.setObjectName("sectionHint")
            grid.addWidget(lab, 0, col)
        return header

    def _compact_row(self, rec):
        card = self._tag_record(QFrame(), rec)
        card.setObjectName("logCard")
        card.setToolTip(self._tooltip(rec))
        grid = QGridLayout(card)
        grid.setContentsMargins(10, 7, 10, 7)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self._compact_columns(grid)

        time_lab = QLabel(str(rec.get("timestamp_text") or "") or "—")
        time_lab.setObjectName("logMeta")
        mode_lab = QLabel(ui_theme.mode_label(rec.get("training_mode")))
        mode_lab.setObjectName("logDetail")
        mode_lab.setProperty("modecolor", self._mode_key(rec))
        arch_lab = QLabel(ui_theme.arch_label(rec.get("arch")))
        arch_lab.setObjectName("logDetail")
        arch_lab.setProperty("archcolor", self._arch_key(rec))
        label_set = str(rec.get("label_set") or "") or str(rec.get("run") or "—")
        ls_lab = QLabel(label_set)
        ls_lab.setObjectName("logDetail")
        ls_lab.setToolTip("数据集 %s" % (rec.get("dataset") or "未知"))
        metrics = rec.get("metrics") or {}
        f1_lab = QLabel(_fmt(metrics.get("fixed_weighted")))
        f1_lab.setObjectName("logDetail")
        r2_lab = QLabel(_fmt(metrics.get("r2")))
        r2_lab.setObjectName("logDetail")
        fold_text = self._fold_text(rec)
        if fold_text:
            fold_lab = self._chip(fold_text, obj="keyChip")
        else:
            fold_lab = QLabel("—")
            fold_lab.setObjectName("logDetail")
        expander = self._expander()
        expander.setFixedWidth(84)

        grid.addWidget(time_lab, 0, 0)
        grid.addWidget(mode_lab, 0, 1)
        grid.addWidget(arch_lab, 0, 2)
        grid.addWidget(ls_lab, 0, 3)
        grid.addWidget(f1_lab, 0, 4)
        grid.addWidget(r2_lab, 0, 5)
        grid.addWidget(fold_lab, 0, 6)
        grid.addWidget(expander, 0, 7, Qt.AlignmentFlag.AlignRight)

        def attach(divider, panel):
            grid.addWidget(divider, 1, 0, 1, 8)
            grid.addWidget(panel, 2, 0, 1, 8)

        self._wire_expander(rec, expander, attach)
        return card, expander

    # ------------------------------------------------------------ 展开明细
    def _line(self, text, obj="logDetail", color="", wrap=True, rich=False,
              selectable=False):
        lab = QLabel(text)
        lab.setObjectName(obj)
        lab.setWordWrap(wrap)
        css = []
        if color:
            css.append("color:%s;" % color)
        if css:
            lab.setStyleSheet(" ".join(css))
        if rich:
            lab.setTextFormat(Qt.TextFormat.RichText)
        if selectable:
            lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return lab

    def _add_header(self, lay, text):
        lay.addWidget(self._line(text, obj="sectionHint"))

    def _detail_panel(self, rec):
        panel = QFrame()
        panel.setObjectName("detailPanel")
        panel.setProperty("record_id", str(rec.get("id") or ""))
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        # 1) 基础信息
        bits = []
        kind = str(rec.get("kind") or "")
        if kind:
            bits.append(KIND_LABELS.get(kind, kind))
        for key, text in (("run", "run"), ("variant", "variant"), ("fold", "fold"),
                          ("label_set", "标签集"), ("num_classes", "类别数"),
                          ("in_ch", "通道"), ("dataset", "数据集"),
                          ("epochs", "epochs"), ("timestamp_text", "时间")):
            value = rec.get(key)
            if value not in (None, "", []):
                bits.append("%s %s" % (text, value))
        if bits:
            lay.addWidget(self._line(" · ".join(bits), selectable=True))

        # 2) 折口径
        folds = _num(rec.get("folds"))
        if folds is not None:
            real = _num(rec.get("real_folds"))
            text = "折口径：真实 %s / 总 %s 折" % (_int_text(real), _int_text(folds))
            if real is not None and real != folds:
                text += "（空折已从均值/加权中剔除）"
            lay.addWidget(self._line(text, color=ui_theme.MUTED))

        # 3) metric_notes
        notes = [str(x) for x in (rec.get("metric_notes") or []) if str(x)]
        if notes:
            self._add_header(lay, "说明 metric_notes")
            lay.addWidget(self._line("\n".join("· " + n for n in notes), selectable=True))

        # 4) warnings（橙色）
        warnings = [str(x) for x in (rec.get("warnings") or []) if str(x)]
        if warnings:
            self._add_header(lay, "警告 warnings")
            lay.addWidget(self._line("\n".join("! " + w for w in warnings),
                                     color=ui_theme.WARN, selectable=True))

        # 5) 产物路径（自动换行 + 可选中）
        paths = rec.get("paths") or {}
        if paths:
            self._add_header(lay, "产物路径 paths")
            for key, value in paths.items():
                if not value:
                    continue
                label = PATH_LABELS.get(str(key), str(key))
                rich = '<span style="color:%s;">%s</span>  %s' % (
                    ui_theme.MUTED, _esc(label), _esc(value))
                lay.addWidget(self._line(rich, rich=True, selectable=True))

        # 6) raw_metrics（stored_* vs 修正值）
        raw = rec.get("raw_metrics") or {}
        metrics = rec.get("metrics") or {}
        raw_lines = ["%s = %s" % (str(k), _raw_text(v)) for k, v in raw.items()]
        raw_lines.extend(self._raw_compare_lines(rec, raw, metrics))
        if raw_lines:
            self._add_header(lay, "原始汇总字段 raw_metrics")
            lay.addWidget(self._line("\n".join("· " + line for line in raw_lines),
                                     selectable=True))

        # 7) fold_details 逐折小表
        self._add_header(lay, "逐折明细 fold_details")
        fold_rows = [row for row in (rec.get("fold_details") or []) if isinstance(row, dict)]
        if not fold_rows:
            lay.addWidget(self._line("无逐折记录", color=ui_theme.MUTED))
        else:
            lay.addLayout(self._fold_grid(fold_rows))
        return panel

    @staticmethod
    def _raw_compare_lines(rec, raw, metrics):
        """原始汇总值 vs 页面修正值（空折剔除 / per_class_f1 重算后可能不同）。"""
        lines = []
        fixed_weighted = _num(metrics.get("fixed_weighted"))
        stored_weighted = _num(raw.get("stored_fixed_weighted"))
        if fixed_weighted is not None and stored_weighted is not None:
            lines.append("stored_fixed_weighted %.4f -> 修正 fixed_weighted %.4f（Δ %+.4f）"
                         % (stored_weighted, fixed_weighted, fixed_weighted - stored_weighted))
        fixed_mean = _num(metrics.get("fixed_mean"))
        stored_mean = _num(raw.get("stored_fixed_mean"))
        if fixed_mean is not None and stored_mean is not None:
            lines.append("stored_fixed_mean %.4f -> 修正 fixed_mean %.4f（Δ %+.4f）"
                         % (stored_mean, fixed_mean, fixed_mean - stored_mean))
        stored_present = _num(raw.get("stored_present_only_mean"))
        if (stored_present is not None and _num(metrics.get("present_only_mean")) is None
                and _num(rec.get("folds")) is not None):
            lines.append("present-only 原始均值 stored_present_only_mean %.4f 含空折 -1.0，"
                         "已隐藏" % stored_present)
        return lines

    def _fold_grid(self, fold_rows):
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(3)
        headers = ("折", "测试视频", "support", "fixed", "present-only", "状态")
        for col, text in enumerate(headers):
            lab = QLabel(text)
            lab.setObjectName("sectionHint")
            grid.addWidget(lab, 0, col)
        for col, width in ((0, 36), (2, 70), (3, 84), (4, 104), (5, 88)):
            grid.setColumnMinimumWidth(col, width)
        grid.setColumnStretch(1, 1)
        for row_idx, row in enumerate(fold_rows, start=1):
            support = _num(row.get("support"))
            fixed = _num(row.get("fixed"))
            empty = (support is not None and support <= 0) or fixed is None
            cells = (
                _int_text(row.get("fold")),
                str(row.get("test_video") or "—"),
                _int_text(support) if support is not None else "—",
                _fmt(fixed),
                _fmt(row.get("present_only")),
                "空折·剔除" if empty else "有效",
            )
            for col, text in enumerate(cells):
                lab = QLabel(text)
                lab.setObjectName("logDetail")
                if col == 5:
                    lab.setProperty("foldstate", "empty" if empty else "ok")
                grid.addWidget(lab, row_idx, col)
        return grid
