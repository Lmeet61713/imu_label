# -*- coding: utf-8 -*-
"""每窗 txt：标注即写（labelimg 式），一个窗口一个文件，输出到 <out>/labels_txt/。

字段（key=value，10 个 p_* 固定按 config.LABELS 顺序）：
  win_id, video_name, row_start, row_end, t_start, t_end, quality, n_rows,
  mode(whole/split/none), split, split_sec, left, right, whole,
  window_label, has_label, partial, has_boundary, boundary_class,
  p_站 … p_摇头晃脑, updated

不提供批量导出：只有标注过的窗口才会生成/更新自己的 txt。
"""
from __future__ import annotations

import os
import time

import config
import soft_targets


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def build_text(win, entry, split, slots=None):
    slots = int(slots or (config.DEFAULT_WINDOW_SEC * config.ROWS_PER_SEC))
    dist, has_label, partial = soft_targets.window_dist(entry, split, slots)
    b = soft_targets.boundary_info(entry, split, slots)
    sides = soft_targets.side_labels(entry)
    mode = soft_targets.entry_mode(entry)
    sp = int(b["split"]) if mode == "split" else -1
    left_txt = "+".join(sides["left"]) if mode == "split" else ""
    right_txt = "+".join(sides["right"]) if mode == "split" else ""
    whole_txt = "+".join(sides["whole"]) if mode == "whole" else ""
    sp_sec = round(sp / float(config.ROWS_PER_SEC), 3) if sp >= 0 else -1.0
    label_text = soft_targets.window_label_text(entry, split) or ""

    lines = [
        "win_id=%d" % int(win["win_id"]),
        "video_name=%s" % win.get("video_name", ""),
        "row_start=%d" % int(win.get("row_start", -1)),
        "row_end=%d" % int(win.get("row_end", -1)),
        "t_start=%s" % win.get("t_start", ""),
        "t_end=%s" % win.get("t_end", ""),
        "quality=%s" % win.get("quality", ""),
        "n_rows=%d" % int(win.get("n_rows", 0)),
        "mode=%s" % mode,
        "split=%d" % sp,
        "split_sec=%.3f" % sp_sec,
        "left=%s" % left_txt,
        "right=%s" % right_txt,
        "whole=%s" % whole_txt,
        "window_label=%s" % label_text,
        "has_label=%d" % int(has_label),
        "partial=%d" % int(partial),
        "has_boundary=%d" % int(b["has"]),
        "boundary_class=%d" % int(b["class"]),
    ]
    for name in config.LABELS:
        lines.append("p_%s=%.4f" % (name, float(dist.get(name, 0.0))))
    lines.append("updated=%s" % _now())
    return "\n".join(lines) + "\n"


def write_one(out_dir, win, entry, split, slots=None):
    d = os.path.join(os.path.abspath(out_dir), "labels_txt")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "win_%06d.txt" % int(win["win_id"]))
    text = build_text(win, entry, split, slots)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)
    return path
