# -*- coding: utf-8 -*-
"""整秒起点 + 槽位映射的滑窗（v6：缺失槽存 NaN，不再有 valid 数组）。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..schema import FS, SLOTS
from .sessions import segment_slices


@dataclass
class Window:
    t_start_ms: int
    row_start: int
    seg_id: int
    x_raw: np.ndarray   # [slots, 6] float32，缺失槽为 NaN
    n_valid: int


def ceil_second_ms(ms: int) -> int:
    return int(np.ceil(int(ms) / 1000.0) * 1000)


def _max_nan_run(missing: np.ndarray) -> int:
    best = cur = 0
    for v in missing:
        cur = cur + 1 if v else 0
        if cur > best:
            best = cur
    return int(best)


def iter_windows(
    t_ms: np.ndarray,
    x_raw: np.ndarray,
    stride_ms: int = 1000,
    slots: int = SLOTS,
    fs: int = FS,
    min_valid: int = 30,
    max_gap_slots: int = 10,
):
    """逐段生成窗口；缺失槽留 NaN（由 Dataset 线性插值填充）。"""
    if stride_ms <= 0:
        raise ValueError("stride_ms 必须 > 0")
    slots = int(slots)
    fs = int(fs)
    min_valid = max(1, min(int(min_valid), slots))
    step_ms = 1000.0 / fs

    t_ms = np.asarray(t_ms, np.int64)
    x_raw = np.asarray(x_raw)
    for seg_id, (a, b) in enumerate(segment_slices(t_ms, 1000)):
        t = t_ms[a:b]
        x = x_raw[a:b]
        if len(t) == 0:
            continue
        start = int(t[0])          # 相位对齐：从段首采样点起，1 s 步长
        while start <= int(t[-1]):
            i0 = int(np.searchsorted(t, start, side="left"))
            if i0 >= len(t):
                break
            x6 = np.full((slots, 6), np.nan, np.float32)
            x6[0] = x[i0]
            slot = 0
            prev = int(t[i0])
            n = 1
            for k in range(i0 + 1, len(t)):
                d = int(round((int(t[k]) - prev) / step_ms))
                d = max(1, d)
                slot += d
                if slot >= slots:
                    break
                x6[slot] = x[k]
                prev = int(t[k])
                n += 1
            if n >= min_valid and _max_nan_run(np.isnan(x6).any(axis=1)) <= max_gap_slots:
                yield Window(
                    t_start_ms=int(start),
                    row_start=int(a + i0),
                    seg_id=int(seg_id),
                    x_raw=x6,
                    n_valid=n,
                )
            start += int(stride_ms)
