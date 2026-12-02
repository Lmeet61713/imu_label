# -*- coding: utf-8 -*-
"""滑窗标注 v4 全局主题：配色、字体、QSS。

界面用浅色卡片风格：浅灰蓝背景 + 白色圆角卡片 + 蓝色主色；
三层标签各自一个颜色（静态蓝 / 动态橙 / 定制紫）。
"""
from __future__ import annotations

# ---------------------------------------------------------------- 颜色
BG = "#eef2f7"
CARD = "#ffffff"
CARD_BORDER = "#dfe5ee"
TEXT = "#1b2333"
MUTED = "#6b7785"
FAINT = "#9aa4b2"

ACCENT = "#2f7cf6"
ACCENT_DARK = "#2569d8"
ACCENT_SOFT = "#e8f0ff"

OK = "#15803d"
OK_BG = "#dcfce7"
WARN = "#b45309"
WARN_BG = "#fef3c7"
BAD = "#b91c1c"
BAD_BG = "#fee2e2"

STATIC = "#3b82f6"
DYNAMIC = "#f59e0b"
CUSTOM = "#8b5cf6"
LAYER_COLORS = {"static": STATIC, "dynamic": DYNAMIC, "custom": CUSTOM}
LAYER_SOFT = {"static": "#e8f0fe", "dynamic": "#fef3e2", "custom": "#f1ebfe"}

# 每个标签的专属颜色（软标签条/图例用）
LABEL_COLORS = {
    "站": "#3b82f6", "侧躺": "#60a5fa", "坐": "#93c5fd",
    "走": "#f59e0b", "跑": "#fb923c", "跳": "#fbbf24",
    "嗅/进食": "#8b5cf6", "后退站立": "#a78bfa",
    "趴着": "#c084fc", "摇头晃脑": "#7c3aed",
}

VIDEO_BG = "#0f1218"
FONT = '"Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"'

# ------------------------------------------------- ④推理 / ⑤训练日志配色
# 架构色：TCN 蓝、TCN+TF 紫、CNN 青、CNN+TF 紫红、TCN+CBAM 橙
ARCH_COLORS = {
    "tcn": "#2f7cf6",
    "tcn_tf": "#8b5cf6",
    "cnn": "#0ea5e9",
    "cnn_tf": "#a855f7",
    "tcn_cbam": "#f59e0b",
    "unknown": "#94a3b8",
}
ARCH_LABELS = {
    "tcn": "TCN",
    "tcn_tf": "TCN+TF",
    "cnn": "CNN",
    "cnn_tf": "CNN+TF",
    "tcn_cbam": "TCN+CBAM",
}
# 训练类型色：仅预训练灰、预训练→微调绿、冻结微调青、从零橙、ML 粉
MODE_COLORS = {
    "pretrain_only": "#64748b",
    "pretrain_finetune": "#15803d",
    "pretrain_freeze": "#0d9488",
    "from_scratch": "#b45309",
    "ml": "#db2777",
    "unknown": "#94a3b8",
}
MODE_LABELS = {
    "pretrain_only": "仅预训练",
    "pretrain_finetune": "预训练-下游微调",
    "pretrain_freeze": "冻结 encoder 微调",
    "from_scratch": "从零下游",
    "ml": "机器学习",
    "unknown": "未知",
}
HISTORY_STYLES = (
    ("card", "样式 A · 卡片条"),
    ("timeline", "样式 B · 时间轴"),
    ("compact", "样式 C · 紧凑表格"),
)


def arch_color(arch: str) -> str:
    return ARCH_COLORS.get(str(arch or ""), ARCH_COLORS["unknown"])


def arch_label(arch: str) -> str:
    return ARCH_LABELS.get(str(arch or ""), str(arch or "未知"))


def mode_color(mode: str) -> str:
    return MODE_COLORS.get(str(mode or ""), MODE_COLORS["unknown"])


def mode_label(mode: str) -> str:
    return MODE_LABELS.get(str(mode or ""), str(mode or "未知"))


def tint(color: str, alpha: float = 0.12) -> str:
    """把 #rrggbb 变成 rgba(...)，用于淡色底。"""
    c = str(color or "#94a3b8").lstrip("#")
    if len(c) != 6:
        return "rgba(148,163,184,0.12)"
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    return "rgba(%d,%d,%d,%.2f)" % (r, g, b, float(alpha))


def chip_style(color: str) -> str:
    """返回给 QLabel 用的动态 chip 样式（浅底+同色文字）。"""
    return ("background:%s; color:%s; border-radius:9px; padding:2px 9px;"
            " font-weight:600; font-size:11px;" % (tint(color, 0.14), color))


def bar_style(color: str) -> str:
    """概率条/进度条 chunk 的纯色样式。"""
    return "background:%s; border-radius:6px;" % color


QSS = """
* {{
    font-family: {font};
    font-size: 13px;
    color: {text};
}}
QMainWindow {{ background: {bg}; }}
QWidget#page {{ background: {bg}; }}

QTabWidget::pane {{
    border: 1px solid {border};
    border-radius: 12px;
    background: {card};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {muted};
    padding: 8px 20px;
    margin: 2px 4px 2px 0;
    border-radius: 8px;
    font-size: 13px;
}}
QTabBar::tab:hover {{ background: {accent_soft}; color: {accent}; }}
QTabBar::tab:selected {{ background: {accent}; color: #ffffff; font-weight: 600; }}

QFrame#card {{
    background: {card};
    border: 1px solid {border};
    border-radius: 12px;
}}
QFrame#cardFlat {{
    background: {card};
    border: none;
    border-radius: 12px;
}}

QLabel#h1 {{ font-size: 21px; font-weight: 700; }}
QLabel#h2 {{ font-size: 14px; font-weight: 600; }}
QLabel#hint {{ color: {muted}; font-size: 12px; }}
QLabel#faint {{ color: {faint}; font-size: 12px; }}
QLabel#big {{ font-size: 18px; font-weight: 700; color: {accent}; }}
QLabel#pill {{
    background: {accent_soft};
    color: {accent};
    border-radius: 10px;
    padding: 2px 10px;
    font-weight: 600;
}}
QLabel#badge {{
    background: #f2f5fa;
    border-radius: 11px;
    padding: 5px 14px;
    font-weight: 600;
    color: {muted};
}}
QLabel#quality[quality="ok"] {{
    background: {ok_bg}; color: {ok}; border-radius: 9px; padding: 2px 10px; font-weight: 600;
}}
QLabel#quality[quality="pad"] {{
    background: {warn_bg}; color: {warn}; border-radius: 9px; padding: 2px 10px; font-weight: 600;
}}
QLabel#quality[quality="short"] {{
    background: {bad_bg}; color: {bad}; border-radius: 9px; padding: 2px 10px; font-weight: 600;
}}

QPushButton {{
    background: #ffffff;
    border: 1px solid {border};
    border-radius: 8px;
    padding: 7px 14px;
}}
QPushButton:hover {{ background: {accent_soft}; border-color: {accent}; color: {accent}; }}
QPushButton:pressed {{ background: #dbe7ff; }}
QPushButton:checked {{
    background: {accent_soft}; border-color: {accent}; color: {accent}; font-weight: 600;
}}
QPushButton:disabled {{ color: {faint}; background: #f5f7fa; border-color: #e7ebf1; }}
QPushButton#primary {{
    background: {accent}; color: #ffffff; border: none; font-weight: 600;
}}
QPushButton#primary:hover {{ background: {accent_dark}; color: #ffffff; }}
QToolButton {{
    background: #ffffff;
    border: 1px solid {border};
    border-radius: 8px;
    padding: 6px 12px;
}}
QToolButton:hover {{ background: {accent_soft}; border-color: {accent}; color: {accent}; }}
QToolButton:pressed {{ background: #dbe7ff; }}
QToolButton:disabled {{ color: {faint}; background: #f5f7fa; border-color: #e7ebf1; }}
QPushButton[role="label"] {{
    text-align: left;
    padding: 9px 12px;
    font-weight: 600;
    background: #fbfcfe;
}}
QPushButton[role="label"]:hover {{ background: {accent_soft}; }}
QPushButton[role="label"][layer="static"]:checked {{
    background: {static}; color: #ffffff; border-color: {static};
}}
QPushButton[role="label"][layer="dynamic"]:checked {{
    background: {dynamic}; color: #ffffff; border-color: {dynamic};
}}
QPushButton[role="label"][layer="custom"]:checked {{
    background: {custom}; color: #ffffff; border-color: {custom};
}}

QProgressBar {{
    border: 1px solid #d9e1ec;
    border-radius: 8px;
    background: #e9eef6;
    height: 18px;
    text-align: center;
    color: #3d4a5c;
    font-size: 11px;
}}
QProgressBar::chunk {{
    border-radius: 8px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                stop:0 #5aa0ff, stop:1 {accent});
}}
QProgressBar#thin {{ height: 12px; font-size: 10px; }}

QSpinBox, QComboBox {{
    background: #ffffff;
    border: 1px solid {border};
    border-radius: 7px;
    padding: 4px 8px;
    min-height: 18px;
}}
QSpinBox:focus, QComboBox:focus {{ border-color: {accent}; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px;
                        border: 1px solid #c7cfdb; background: #ffffff; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}

QGroupBox {{
    border: 1px solid {border};
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 8px 8px 8px;
    font-weight: 600;
    color: {muted};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 4px;
}}

QPlainTextEdit {{
    background: #fbfcfe;
    border: 1px solid {border};
    border-radius: 8px;
    padding: 6px;
    selection-background-color: {accent_soft};
}}

QTableWidget {{
    background: #ffffff;
    border: 1px solid {border};
    border-radius: 10px;
    gridline-color: #eef1f6;
    selection-background-color: {accent_soft};
    alternate-background-color: #fafbfe;
}}
QHeaderView::section {{
    background: #f6f8fb;
    color: {muted};
    border: none;
    border-bottom: 1px solid {border};
    padding: 7px 8px;
    font-weight: 600;
}}
QTableWidget::item {{ padding: 3px 6px; }}
QTableWidget::item:selected {{ background: {accent_soft}; color: {text}; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #cbd5e1; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #94a3b8; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

QStatusBar {{ background: transparent; color: {muted}; }}
QLabel#videoCanvas {{
    background: {video_bg};
    border-radius: 10px;
    color: #8a93a3;
}}

/* ---------------- ④ 推理页 / ⑤ 训练日志页 ---------------- */
QScrollArea#logScroll {{ border: none; background: transparent; }}
QWidget#logFeed {{ background: transparent; }}
QFrame#logCard {{
    background: #ffffff;
    border: 1px solid #dfe5ee;
    border-radius: 10px;
}}
QFrame#logCard:hover {{ border-color: #2f7cf6; }}
QFrame#detailPanel {{
    background: #f8fafd;
    border: 1px solid #e7edf6;
    border-radius: 8px;
}}
QFrame#divider {{ background: #eef2f7; border: none; min-height: 1px; max-height: 1px; }}
QFrame#timelineRail {{ background: #e2e8f0; border: none; min-width: 2px; max-width: 2px; }}
QFrame#timelineDot {{ border-radius: 5px; border: none; }}
QFrame#accentBar {{ border: none; border-radius: 2px; min-width: 4px; max-width: 4px; }}
QLabel#logTitle {{ font-size: 14px; font-weight: 700; }}
QLabel#logMeta {{ color: #6b7785; font-size: 12px; }}
QLabel#logDetail {{ color: #3d4a5c; font-size: 12px; }}
QLabel#sectionHint {{ color: #9aa4b2; font-size: 11px; }}
QLabel#metricChip {{
    background: #f2f5fa; border-radius: 9px; padding: 3px 9px;
    font-weight: 600; font-size: 12px;
}}
QLabel#keyChip {{
    background: #e8f0ff; color: #2f7cf6; border-radius: 9px;
    padding: 3px 9px; font-weight: 700; font-size: 12px;
}}
QLabel#predBig {{ font-size: 26px; font-weight: 800; }}
QLabel#predSub {{ font-size: 12px; color: #6b7785; }}
QToolButton#expander {{
    background: transparent; border: none; color: #6b7785; padding: 2px 8px;
}}
QToolButton#expander:hover {{ color: #2f7cf6; background: #e8f0ff; border-radius: 6px; }}
QPushButton#ghost {{
    background: transparent; border: none; color: #2f7cf6; padding: 3px 8px;
}}
QPushButton#ghost:hover {{ background: #e8f0ff; border-radius: 6px; }}
QProgressBar#prob {{
    border: none; border-radius: 6px; background: #eef2f7;
    height: 12px; text-align: left; font-size: 10px;
}}
QProgressBar#prob::chunk {{ border-radius: 6px; }}
QComboBox#filter {{ min-width: 120px; }}
QLineEdit#path {{ background: #fbfcfe; }}
QListWidget#foldList {{ background: #fbfcfe; border: 1px solid #dfe5ee; border-radius: 8px; }}
""".format(font=FONT, text=TEXT, bg=BG, border=CARD_BORDER, card=CARD, muted=MUTED,
           faint=FAINT, accent=ACCENT, accent_dark=ACCENT_DARK, accent_soft=ACCENT_SOFT,
           ok=OK, ok_bg=OK_BG, warn=WARN, warn_bg=WARN_BG, bad=BAD, bad_bg=BAD_BG,
           static=STATIC, dynamic=DYNAMIC, custom=CUSTOM, video_bg=VIDEO_BG)


def repolish(w):
    """改过动态属性（quality/layer/checked）后让 QSS 立刻生效。"""
    try:
        w.style().unpolish(w)
        w.style().polish(w)
    except Exception:
        pass
