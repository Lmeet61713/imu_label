# -*- coding: utf-8 -*-
"""窗口级软标签 / 分界目标（v2，标签只存“是什么”）。

标注存储（soft_labels.json）：
  整窗：{"mode":"whole","whole":{"dynamic":"走"}}
  分帧：{"mode":"split","split":84,
         "left":{"dynamic":"走"},"right":{"dynamic":"跳"}}

窗口分布由「左右时长占比 + 0.9/0.1」推导，不再分别给左右侧 0.9：
  左走 60%、右跳 40% → 走 0.54、跳 0.36、其余 8 个标签各 0.0125。

训练目标（紧凑，不需要 120 帧输出）：
  - window_dist: 10 类窗口分布（辅助 soft CE 或评测）
  - boundary: has_boundary + boundary_class（120 位置 + Null）
  - left/right 标签（顺序 = 左在前、右在后）

旧的逐帧 targets 仅作为可选工具保留，不是训练接口。
"""
from __future__ import annotations

import json
import os

import numpy as np

import config

LABELS = list(config.LABELS)
C = len(LABELS)
IDX = {name: i for i, name in enumerate(LABELS)}
LAYERS = list(config.LAYER_ORDER)
SOFT_MAX = float(getattr(config, "SOFT_MAX", 0.9))


# ---------------------------------------------------------------- 读写
def load_soft(out_dir):
    p = os.path.join(os.path.abspath(out_dir), "soft_labels.json")
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        return {str(k): v for k, v in d.items() if isinstance(v, dict)}
    except Exception:
        return {}


def load_splits(out_dir):
    p = os.path.join(os.path.abspath(out_dir), "timeline_splits.json")
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        return {str(k): int(v) for k, v in d.items()}
    except Exception:
        return {}


# ---------------------------------------------------------------- 标签解析
def _argmax(d):
    if not isinstance(d, dict) or not d:
        return ""
    try:
        return max(d, key=lambda k: float(d[k]))
    except Exception:
        return ""


def _side_labels(side):
    """{layer: 标签列表/字符串} → 标签列表（层内可多标签）。

    兼容：v3 列表、v2 "A+B" 字符串、v1 {标签: 概率}。
    """
    out = []
    for layer in LAYERS:
        v = (side or {}).get(layer)
        names = []
        if isinstance(v, dict):
            name = _argmax(v)
            if name:
                names = [name]
        elif isinstance(v, (list, tuple)):
            names = [str(x).strip() for x in v if str(x).strip()]
        else:
            names = [x.strip() for x in str(v or "").split("+") if x.strip()]
        out.extend(names)
    return out


def side_labels(entry):
    return {
        "whole": _side_labels((entry or {}).get("whole") or {}),
        "left": _side_labels((entry or {}).get("left") or {}),
        "right": _side_labels((entry or {}).get("right") or {}),
    }


def is_split(entry):
    return entry_mode(entry) == "split"


def entry_mode(entry):
    """whole / split / none；优先用 entry 里的 mode，兼容缺字段的旧数据。"""
    if not isinstance(entry, dict) or not entry:
        return "none"
    m = str(entry.get("mode") or "")
    if m in ("whole", "split"):
        return m
    if entry.get("whole"):
        return "whole"
    if entry.get("left") or entry.get("right"):
        return "split"
    return "none"


def _clamp_split(split, slots):
    if split is None:
        return slots // 2
    try:
        return max(0, min(int(slots) - 1, int(split)))
    except Exception:
        return slots // 2


# ---------------------------------------------------------------- 窗口分布
def window_dist(entry, split=None, slots=120):
    """返回 (dist{label: p}, has_label, partial)。

    整窗：选中标签均分 0.9，其余 0.1；
    分帧：左/右按 0.9×时长占比（同段多标签均分），其余 0.1 均分。
    """
    slots = int(slots or 120)
    dist = {name: 0.0 for name in LABELS}
    if not entry:
        return dist, 0, 0
    whole = entry.get("whole") or {}
    left = entry.get("left") or {}
    right = entry.get("right") or {}
    mode = entry_mode(entry)

    selected = []
    partial = 0
    if mode == "whole":
        selected = _side_labels(whole)
        if selected:
            w = SOFT_MAX / len(selected)
            for name in selected:
                dist[name] += w
    elif mode == "split":
        k = _clamp_split(entry.get("split", split), slots)
        sl = _side_labels(left)
        sr = _side_labels(right)
        if sl and k > 0:
            w = SOFT_MAX * (k / float(slots)) / len(sl)
            for name in sl:
                dist[name] += w
            selected += sl
        if sr and k < slots:
            w = SOFT_MAX * ((slots - k) / float(slots)) / len(sr)
            for name in sr:
                dist[name] += w
            selected += sr
        if sl and not sr:
            partial = 1
        elif sr and not sl:
            partial = 1

    if not selected:
        return dist, 0, partial

    rem = max(0.0, 1.0 - sum(dist.values()))
    others = [name for name in LABELS if dist[name] <= 0]
    if rem > 0 and others:
        w = rem / len(others)
        for name in others:
            dist[name] += w

    dist = {k: round(float(v), 4) for k, v in dist.items()}
    total = sum(dist.values())
    if total > 0:
        diff = round(1.0 - total, 4)
        if abs(diff) >= 0.0001:
            small = [k for k in dist if dist[k] > 0]
            if small:
                key = min(small, key=dist.get)
                dist[key] = round(dist[key] + diff, 4)
    return dist, 1, partial


def window_label_text(entry, split=None):
    mode = entry_mode(entry)
    if mode == "none":
        return ""
    if mode == "split":
        sl = _side_labels(entry.get("left") or {})
        sr = _side_labels(entry.get("right") or {})
        left = "+".join(sl) if sl else "未标"
        right = "+".join(sr) if sr else "未标"
        return "%s | %s" % (left, right)
    return "+".join(_side_labels(entry.get("whole") or {}))


def boundary_info(entry, split=None, slots=120):
    """分界目标：左右都标且标签集合不同才算真过渡。"""
    slots = int(slots or 120)
    mode = entry_mode(entry)
    if mode != "split":
        return {
            "has": 0, "class": slots, "null_class": slots, "frame": -1,
            "pos": -1.0, "left": (), "right": (), "split": -1,
        }
    sl = _side_labels((entry or {}).get("left") or {})
    sr = _side_labels((entry or {}).get("right") or {})
    has = 1 if (sl and sr and set(sl) != set(sr)) else 0
    k = _clamp_split((entry or {}).get("split", split), slots)
    return {
        "has": has,
        "class": int(k) if has else slots,       # Null = slots (120)
        "null_class": slots,
        "frame": int(k) if has else -1,
        "pos": round(k / float(max(1, slots - 1)), 4) if has else -1.0,
        "left": tuple(sl),
        "right": tuple(sr),
        "split": int(k),
    }


# ---------------------------------------------------------------- 兼容：逐帧目标（可选）
def flatten(layer_dict):
    """旧接口：{layer:{label:p}} → C 维向量；层间不归一。"""
    v = np.zeros(C, np.float32)
    for layer, d in (layer_dict or {}).items():
        for name, p in (d or {}).items():
            j = IDX.get(name)
            if j is None:
                continue
            try:
                v[j] += float(p)
            except Exception:
                continue
    return v


def _side_dist(labels):
    d = {name: 0.0 for name in LABELS}
    if not labels:
        return d
    w = SOFT_MAX / len(labels)
    for name in labels:
        d[name] += w
    rem = 1.0 - sum(d.values())
    others = [n for n in LABELS if d[n] <= 0]
    if rem > 0 and others:
        for n in others:
            d[n] = rem / len(others)
    return d


def window_targets(entry, split=None, slots=120):
    """可选：展开成 (targets[slots,C], mask[slots], layer_mask[3])。

    分帧窗的每一帧取所在侧的「侧分布」（0.9/0.1）；整窗所有帧同一个窗口分布。
    仅用于需要 dense 输出的实验，**不是本项目的训练接口**。
    """
    slots = int(slots or 120)
    t = np.zeros((slots, C), np.float32)
    m = np.zeros(slots, np.float32)
    lm = np.zeros(len(LAYERS), np.float32)
    if not entry:
        return t, m, lm
    sl = _side_labels(entry.get("left") or {})
    sr = _side_labels(entry.get("right") or {})
    if entry_mode(entry) == "split":
        k = _clamp_split(entry.get("split", split), slots)
        if sl and k > 0:
            v = np.array([_side_dist(sl)[n] for n in LABELS], np.float32)
            t[:k] = v
            m[:k] = 1.0
        if sr and k < slots:
            v = np.array([_side_dist(sr)[n] for n in LABELS], np.float32)
            t[k:] = v
            m[k:] = 1.0
        for layer in LAYERS:
            if (entry.get("left") or {}).get(layer) or (entry.get("right") or {}).get(layer):
                lm[LAYERS.index(layer)] = 1.0
        return t, m, lm
    dist, has, _ = window_dist(entry, split, slots)
    if has:
        t[:] = np.array([dist[n] for n in LABELS], np.float32)
        m[:] = 1.0
        for layer in LAYERS:
            if (entry.get("whole") or {}).get(layer):
                lm[LAYERS.index(layer)] = 1.0
    return t, m, lm


def ordered_pair(entry):
    s = side_labels(entry)
    return tuple(s["left"]), tuple(s["right"])


def boundary_frame(entry, split=None, slots=120):
    return boundary_info(entry, split, slots)["split"]


def _demo():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=int, default=1)
    args = ap.parse_args()
    soft = load_soft(args.out)
    splits = load_splits(args.out)
    wid = str(args.win)
    entry = soft.get(wid) or {}
    split = entry.get("split", splits.get(wid))
    dist, has, partial = window_dist(entry, split)
    b = boundary_info(entry, split)
    print("win", wid, "label", window_label_text(entry, split) or "(未标)")
    print("dist", {k: v for k, v in dist.items() if v > 0}, "has", has, "partial", partial)
    print("boundary", b)


if __name__ == "__main__":
    _demo()
