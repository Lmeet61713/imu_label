# -*- coding: utf-8 -*-
"""读九轴数据表：自动识别时间列/九轴列，统一成 (t_ms, x[n,9])。"""
from __future__ import annotations

import hashlib
import os
from datetime import datetime

import numpy as np

import tableio

AXES = ("ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz")
AXIS_ALIASES = {
    "ax": ("ax", "acc_x"), "ay": ("ay", "acc_y"), "az": ("az", "acc_z"),
    "gx": ("gx", "gyro_x"), "gy": ("gy", "gyro_y"), "gz": ("gz", "gyro_z"),
    "mx": ("mx", "mag_x"), "my": ("my", "mag_y"), "mz": ("mz", "mag_z"),
}
TIME_COLUMNS = ("timestamp_ms", "t_ms", "sample_time", "timestamp_iso_cst",
                "sample_time_cst", "time")
TIME_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                "%d/%m/%Y %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S",
                "%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S")


class DataError(Exception):
    pass


def _norm(s):
    return str(s or "").strip().lower().replace("\ufeff", "")


def _find(header, names):
    low = [_norm(h) for h in header]
    for n in names:
        if n in low:
            return low.index(n)
    return None


def _parse_time(value, column):
    """任意时间列 → 真 epoch 毫秒（CST naive − 8h）。"""
    import timelib
    col = _norm(column)
    if col in ("timestamp_ms", "t_ms"):
        return int(float(value))
    if isinstance(value, datetime):
        return timelib.cst_naive_to_epoch_ms(value)
    s = str(value).strip()
    if not s:
        return None
    for fmt in TIME_FORMATS:
        try:
            return timelib.cst_naive_to_epoch_ms(datetime.strptime(s, fmt))
        except ValueError:
            continue
    try:
        return timelib.cst_naive_to_epoch_ms(timelib.parse_datetime(s))
    except Exception:
        return None


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def read_nine_axis(path, progress=None):
    """返回 (t_ms int64[n], x int32[n,9], meta)。按时间排序，重复 t_ms 去重。"""
    if not os.path.isfile(path):
        raise DataError("数据文件不存在：%s" % path)
    header, rows, kind, encoding, sheet = tableio.iter_rows(path, progress=progress)
    i_time = _find(header, TIME_COLUMNS)
    if i_time is None:
        raise DataError("找不到时间列（%s）\n表头：%s" % ("/".join(TIME_COLUMNS), header))
    axis_idx = {}
    for a in AXES:
        i = _find(header, AXIS_ALIASES[a])
        if i is None:
            raise DataError("找不到 %s 列（也试过 %s）\n表头：%s"
                            % (a, "/".join(AXIS_ALIASES[a]), header))
        axis_idx[a] = i

    time_name = header[i_time]
    t_list = []
    x_list = []
    bad_time = 0
    bad_num = 0
    n = 0
    for row in rows:
        n += 1
        if progress and n % 50000 == 0:
            progress("已读 %d 行…" % n)
        try:
            t = _parse_time(row[i_time], time_name)
        except (ValueError, TypeError, IndexError):
            t = None
        if t is None:
            bad_time += 1
            continue
        try:
            vals = [int(round(float(row[axis_idx[a]]))) for a in AXES]
        except (ValueError, TypeError, IndexError):
            bad_num += 1
            continue
        t_list.append(int(t))
        x_list.append(vals)

    if not t_list:
        raise DataError("没有可用数据行：%s（时间坏 %d / 数值坏 %d）" % (path, bad_time, bad_num))

    t = np.asarray(t_list, np.int64)
    x = np.asarray(x_list, np.int32)
    order = np.argsort(t, kind="stable")
    t = t[order]
    x = x[order]
    uniq = np.ones(len(t), bool)
    uniq[1:] = t[1:] != t[:-1]
    dup = int((~uniq).sum())
    if dup:
        t = t[uniq]
        x = x[uniq]

    meta = {
        "path": os.path.abspath(path),
        "size": os.path.getsize(path),
        "sha16": sha16(path),
        "kind": kind,
        "time_column": time_name,
        "rows_read": n,
        "rows_kept": len(t),
        "dup_removed": dup,
        "bad_time": bad_time,
        "bad_num": bad_num,
        "t0_ms": int(t[0]),
        "t1_ms": int(t[-1]),
    }
    if progress:
        progress("读入 %d 行（去重 %d / 坏时间 %d / 坏数值 %d）" % (len(t), dup, bad_time, bad_num))
    return t, x, meta
