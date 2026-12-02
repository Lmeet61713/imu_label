# -*- coding: utf-8 -*-
"""60Hz 时间解析与 1 秒窗口构建（纯逻辑，无 GUI / 无 IO）。

时间口径：
  - 所有内部时间统一为 CST（UTC+8）的 naive datetime；
  - 权威字段是 timestamp_ms（epoch 毫秒），ISO 字段只做毫秒级交叉校验；
  - 1 秒窗口 = 连续段内 60 个采样点，起点 = 第一个点的时间，终点 = 起点 + 1.000s；
  - 相邻点间隔 > max_gap_sec 视为断层，重开连续段；不足 60 点 / 跨断层 / 越界 → 丢弃。
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timedelta

EPOCH = datetime(1970, 1, 1)
CST_OFFSET = timedelta(hours=8)

# 视频文件名里的 14 位时间：20261105103457
_RE14 = re.compile(r"(20\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")
_RE_DATE = re.compile(r"(20\d{2})(\d{2})(\d{2})")
_RE_TIME = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{2})(?!\d)")


class TimeError(Exception):
    """时间解析失败。"""


# --------------------------------------------------------------- 解析
def parse_datetime(text):
    """解析时间文本；支持毫秒、ISO、6/10/2026 10:30:04 等写法。"""
    if isinstance(text, datetime):
        return text
    s = ("" if text is None else str(text)).strip()
    if not s:
        raise TimeError("时间为空")
    s = s.replace("T", " ").replace("Z", "")
    s = re.sub(r"[+-]\d{2}:?\d{2}$", "", s).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
                "%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S",
                "%d/%m/%Y %H:%M:%S.%f", "%d/%m/%Y %H:%M:%S",
                "%d-%m-%Y %H:%M:%S.%f", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    # 日/月/年 或 年/月/日（非零填充）
    s2 = s.replace("-", "/").replace(".", "/")
    parts = s2.split()
    if len(parts) == 1:
        parts = [s2, "00:00:00"]
    date_s, time_s = parts[0], parts[1]
    seg = date_s.split("/")
    if len(seg) != 3:
        raise TimeError("无法识别的日期：%s" % s)
    try:
        a, b, c = (int(x) for x in seg)
    except ValueError:
        raise TimeError("无法识别的日期：%s" % s)
    if c > 99:                          # 6/10/2026 → 日/月/年
        day, month, year = a, b, c
    elif a > 99:                        # 2026/10/06 → 年/月/日
        year, month, day = a, b, c
    else:
        raise TimeError("无法识别的年份：%s" % s)
    tseg = time_s.split(":")
    if len(tseg) < 2:
        raise TimeError("无法识别的时间：%s" % s)
    try:
        hh = int(tseg[0])
        mm = int(tseg[1])
        ss = int(float(tseg[2])) if len(tseg) > 2 else 0
    except ValueError:
        raise TimeError("无法识别的时间：%s" % s)
    try:
        return datetime(year, month, day, hh, mm, ss)
    except ValueError as exc:
        raise TimeError("时间越界：%s（%s）" % (s, exc))


def try_parse_datetime(text):
    try:
        return parse_datetime(text)
    except TimeError:
        return None


def parse_epoch_ms(text):
    """timestamp_ms → int；支持 1793845988066 或 '1793845988066.0'。"""
    if isinstance(text, (int, float)):
        return int(text)
    s = ("" if text is None else str(text)).strip()
    if not s:
        raise TimeError("epoch 毫秒为空")
    try:
        return int(float(s))
    except ValueError:
        raise TimeError("无法识别的 epoch 毫秒：%s" % s)


def epoch_ms_to_cst(ms):
    """epoch 毫秒 → CST naive datetime（固定 +8h，不依赖系统时区）。"""
    return EPOCH + timedelta(milliseconds=int(ms)) + CST_OFFSET


def fmt_dt(dt, with_ms=True):
    if not isinstance(dt, datetime):
        return str(dt or "")
    if with_ms:
        return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:23]
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def fmt_key(dt):
    """窗口键/文件名：20261105103610_066（日期时间 + 毫秒）。"""
    if not isinstance(dt, datetime):
        dt = parse_datetime(dt)
    return dt.strftime("%Y%m%d%H%M%S_%f")[:18]


def fmt_time(dt):
    return fmt_key(dt)


def fmt_hms(dt):
    return dt.strftime("%H:%M:%S")


def fmt_hms_ms(dt):
    return dt.strftime("%H:%M:%S.%f")[:12]


# --------------------------------------------------------------- v2 时间轴
def cst_naive_to_epoch_ms(dt):
    """CST naive datetime → 真正的 epoch 毫秒（固定 +8，不依赖系统时区）。"""
    if not isinstance(dt, datetime):
        return None
    return int((dt - CST_OFFSET - EPOCH).total_seconds() * 1000)


def split_by_gap_ms(times_ms, gap_sec=1.0):
    """按时间轴切连续段：相邻点间隔 > gap_sec 才断开。

    times_ms 里允许 None；None 不参与断点判断（调用方应尽量补时间）。
    返回 [[下标...], ...]。
    """
    runs = []
    cur = []
    prev = None
    for i, t in enumerate(times_ms):
        if t is not None and prev is not None:
            if (int(t) - int(prev)) > float(gap_sec) * 1000.0:
                if cur:
                    runs.append(cur)
                cur = []
        cur.append(i)
        if t is not None:
            prev = t
    if cur:
        runs.append(cur)
    return runs


def ms_to_hms(ms):
    """epoch 毫秒 → 显示用 CST 时间文本。"""
    if ms is None:
        return ""
    try:
        return fmt_dt(epoch_ms_to_cst(int(ms)))
    except Exception:
        return str(ms)


def fmt_hms_cn(dt):
    return dt.strftime("%H时%M分%S秒")


# --------------------------------------------------------------- 视频名解析
def parse_video_start(filename):
    """从视频文件名推断录制开始时间；失败返回 None。

    DJI_20261105103457_0021_D.MP4 → 2026-11-05 10:34:57
    """
    name = os.path.basename(str(filename))
    stem = os.path.splitext(name)[0]
    m = _RE14.search(stem)
    if m:
        y, mo, d, hh, mm, ss = (int(x) for x in m.groups())
        try:
            return datetime(y, mo, d, hh, mm, ss)
        except ValueError:
            pass
    md = _RE_DATE.search(stem)
    if md:
        y, mo, d = (int(x) for x in md.groups())
        rest = stem[md.end():]
        mt = _RE_TIME.search(rest)
        hh = mm = ss = 0
        if mt:
            hh, mm, ss = (int(x) for x in mt.groups())
        if 0 <= hh < 24 and 0 <= mm < 60 and 0 <= ss < 60:
            try:
                return datetime(y, mo, d, hh, mm, ss)
            except ValueError:
                return None
    return None


# --------------------------------------------------------------- 连续段 / 窗口
def split_runs(times, max_gap_sec=0.030):
    """按相邻采样点间隔切连续段，返回 [[下标...], ...]。"""
    runs = []
    cur = []
    prev = None
    for i, t in enumerate(times):
        if prev is not None and (t - prev).total_seconds() > float(max_gap_sec):
            if cur:
                runs.append(cur)
            cur = []
        cur.append(i)
        prev = t
    if cur:
        runs.append(cur)
    return runs


def build_sample_windows(times, rows_per_sec=60, max_gap_sec=0.030,
                         start_row=0, dur_sec=1.0):
    """把连续采样段切成「每窗口 60 点、1.000 秒」的窗口。

    返回 (windows, dropped)：
      windows 每项 {index, start_row, end_row, n_rows, t_start, t_end,
                    dur_sec, run_index}
      dropped 每项 {reason, run_index, t_start?, n_rows?}，供报告展示。
    """
    rows_per_sec = int(rows_per_sec)
    if rows_per_sec <= 0 or not times:
        return [], []
    windows = []
    dropped = []
    runs = split_runs(times, max_gap_sec=max_gap_sec)
    for ri, run in enumerate(runs):
        n_full = len(run) // rows_per_sec
        for k in range(n_full):
            idxs = run[k * rows_per_sec:(k + 1) * rows_per_sec]
            t0 = times[idxs[0]]
            t1 = t0 + timedelta(seconds=float(dur_sec))
            ok = (len(idxs) == rows_per_sec
                  and all(t0 <= times[i] < t1 for i in idxs)
                  and all(times[idxs[j]] < times[idxs[j + 1]]
                          for j in range(len(idxs) - 1)))
            if not ok:
                dropped.append({
                    "reason": "窗口内时间戳不是 60 个严格递增且落在 1 秒内",
                    "run_index": ri,
                    "t_start": t0,
                    "n_rows": len(idxs),
                })
                continue
            windows.append({
                "index": len(windows),
                "start_row": idxs[0] + int(start_row),
                "end_row": idxs[-1] + int(start_row),
                "n_rows": len(idxs),
                "t_start": t0,
                "t_end": t1,
                "dur_sec": float(dur_sec),
                "run_index": ri,
            })
        rem = len(run) - n_full * rows_per_sec
        if rem:
            dropped.append({
                "reason": "连续段尾部不足 %d 点" % rows_per_sec,
                "run_index": ri,
                "t_start": times[run[n_full * rows_per_sec]],
                "n_rows": rem,
            })
    return windows, dropped


def assign_windows_to_video(windows, v_start, v_end, tol_sec=0.001):
    """只保留完整落在 [v_start, v_end] 内的窗口。"""
    tol = timedelta(seconds=float(tol_sec))
    out = []
    for w in windows:
        if w["t_start"] >= v_start - tol and w["t_end"] <= v_end + tol:
            out.append(w)
    return out


# --------------------------------------------------------------- 其他
def human_duration(seconds):
    seconds = float(seconds)
    if seconds < 60:
        return "%.0f 秒" % seconds
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    if h:
        return "%d 小时 %d 分 %d 秒" % (h, m, s)
    return "%d 分 %d 秒" % (m, s)
