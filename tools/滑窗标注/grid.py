# -*- coding: utf-8 -*-
"""整秒时间网格 + 窗口取行 + 缺失诊断。

窗口 = [S, S+N*1000)，S 为整秒；行号区间 [row_start, row_end] 指向大表。
缺失诊断用“相对打包 + 时间差”，只用于报告，不生成 mask 张量（mask 归模型侧）。
"""
from __future__ import annotations

import numpy as np

import config
import timelib

QUALITY_OK = "ok"
QUALITY_PAD = "pad"
QUALITY_SHORT = "short"


def grid_starts(v_start_ms, v_end_ms, window_sec, stride_sec):
    """视频区间内所有整秒窗口起点（按 stride 对齐绝对时间）。"""
    stride_ms = int(stride_sec) * 1000
    win_ms = int(round(float(window_sec) * 1000))
    if stride_ms <= 0 or win_ms <= 0:
        return range(0)
    s0 = int(np.ceil(float(v_start_ms) / stride_ms) * stride_ms)
    s1 = int(v_end_ms) - win_ms
    if s1 < s0:
        return range(0)
    return range(s0, s1 + 1, stride_ms)


def window_bounds(t_ms, s_ms, window_sec):
    """返回 (row_start, row_end 闭区间, n_rows)；空窗 row_end = row_start-1。"""
    win_ms = int(round(float(window_sec) * 1000))
    a = int(np.searchsorted(t_ms, s_ms, side="left"))
    b = int(np.searchsorted(t_ms, s_ms + win_ms, side="left"))
    return a, b - 1, b - a


def fill_slots(times_ms, n_slots, rps=None):
    """把窗口内的采样点按时间差塞进 n_slots 个槽。

    首点进槽 0；后续 d = max(1, round(dt / period))；d>1 表示中间有缺，留掩码。
    超出 n_slots 的尾部样本不塞（归下一个窗）。
    返回 (filled, n_missing, n_overflow)。
    """
    rps = int(rps or config.ROWS_PER_SEC)
    period = 1000.0 / rps
    n = len(times_ms)
    if n == 0:
        return 0, int(n_slots), 0
    slot = 0
    filled = 1
    prev = int(times_ms[0])
    overflow = 0
    for k in range(1, n):
        t = int(times_ms[k])
        d = int(round((t - prev) / period))
        if d < 1:
            d = 1
        slot += d
        if slot >= n_slots:
            overflow = n - k
            break
        filled += 1
        prev = t
    return filled, int(n_slots) - filled, overflow


def quality_of(n_missing):
    if n_missing <= 0:
        return QUALITY_OK
    if n_missing <= 4:
        return QUALITY_PAD
    return QUALITY_SHORT


def build_windows(t_ms, videos, window_sec, stride_sec, progress=None):
    """对所有视频求整秒滑窗；返回 (windows, stats)。windows 已按时间排序、带 win_id。"""
    win_ms = int(round(float(window_sec) * 1000))
    n_slots = int(window_sec) * int(config.ROWS_PER_SEC)
    if int(window_sec) != float(window_sec):
        n_slots = int(round(float(window_sec) * config.ROWS_PER_SEC))
    seen = {}
    per_video = {}
    total = dict(candidates=0, nonempty=0, ok=0, pad=0, short=0,
                 empty=0, overlap=0, dropped_lt100=0)
    for v in sorted(videos, key=lambda x: (x.get("start_ms") or 0, x["name"])):
        name = v["name"]
        st = dict(candidates=0, nonempty=0, ok=0, pad=0, short=0,
                  empty=0, overlap=0, dropped_lt100=0, error=v.get("error") or "")
        per_video[name] = st
        if v.get("error") or v.get("start_ms") is None or not v.get("end_ms"):
            continue
        for S in grid_starts(v["start_ms"], v["end_ms"], window_sec, stride_sec):
            st["candidates"] += 1
            a, b, n = window_bounds(t_ms, S, window_sec)
            if n <= 0:
                st["empty"] += 1
                continue
            if n < config.MIN_SAMPLES_PER_WINDOW:
                st["dropped_lt100"] += 1
                continue
            if S in seen:
                st["overlap"] += 1
                old = seen[S]
                if name not in old["note"]:
                    old["note"] = (old["note"] + ";" if old["note"] else "") + "overlap:" + name
                continue
            filled, missing, overflow = fill_slots(t_ms[a:b + 1], n_slots)
            q = quality_of(missing)
            rec = {
                "t_start_ms": int(S),
                "t_end_ms": int(S + win_ms),
                "t_start": timelib.ms_to_hms(int(S)),
                "t_end": timelib.ms_to_hms(int(S + win_ms)),
                "video_name": name,
                "video_start_ms": int(v["start_ms"]),
                "video_offset_ms": int(S - v["start_ms"]),
                "row_start": int(a),
                "row_end": int(b),
                "n_rows": int(n),
                "n_filled": int(filled),
                "n_missing": int(missing),
                "quality": q,
                "first_offset_ms": int(t_ms[a] - S),
                "last_offset_ms": int(t_ms[b] - S),
                "static_label": "",
                "dynamic_label": "",
                "custom_label": "",
                "note": "overflow=%d" % overflow if overflow else "",
            }
            seen[S] = rec
            st["nonempty"] += 1
            st[q] += 1
        if progress:
            progress("%s：候选 %d / 非空 %d / 剔除(<%d) %d / ok %d / pad %d / short %d"
                     % (name, st["candidates"], st["nonempty"],
                        config.MIN_SAMPLES_PER_WINDOW, st["dropped_lt100"],
                        st["ok"], st["pad"], st["short"]))
    windows = sorted(seen.values(), key=lambda r: r["t_start_ms"])
    for i, w in enumerate(windows):
        w["win_id"] = i
    for st in per_video.values():
        for k in total:
            total[k] += st.get(k, 0)
    total["windows"] = len(windows)
    return windows, {"per_video": per_video, "total": total}
