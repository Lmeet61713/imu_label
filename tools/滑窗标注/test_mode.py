# -*- coding: utf-8 -*-
"""测试模式：为「仅推理、不标注」的新数据建独立工程。

与常规标注流程的区别：
  1. 窗口 = 2 s，步长 = 2 s（连续、不重叠），不做 1 s 滑动切除；
  2. 全部窗口生成 has_label=0 的无标签 txt，供推理页直接重建窗口；
  3. 原始 CSV 只读，工程内另存一份规范化会话表（t_ms + 9 轴），
     让只认 ``t_ms`` 列的推理链能工作；
  4. 写 TEST_MODE.json 标记，防止被误当训练标注工程。

产物全部落在 out_dir 内，不写回原始 CSV / MP4，不生成 npy，不进 frozen/。
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime

import numpy as np

import config
import build_index
import dataio
import export_txt

TEST_FLAG = "TEST_MODE.json"
NORM_CSV = "session_norm.csv"
INDEX_NAME = build_index.INDEX_NAME
META_NAME = build_index.META_NAME
TXT_DIR = "labels_txt"
AXES = ("ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz")


class TestModeError(Exception):
    pass


def normalize_session(src_csv, out_csv, progress=None):
    """原始新表（sample_time + 9 轴）→ 工程内规范化表（t_ms + 9 轴）。

    行序、去重口径与 dataio.read_nine_axis 完全一致，保证 windows_index.csv
    的 row_start/row_end 与规范化表逐行对应。
    """
    src_csv = os.path.abspath(src_csv)
    out_csv = os.path.abspath(out_csv)
    if not os.path.isfile(src_csv):
        raise TestModeError("原始数据不存在：%s" % src_csv)
    if progress:
        progress("读取原始九轴表（只读）：%s" % src_csv)
    t_ms, x, meta = dataio.read_nine_axis(src_csv, progress=progress)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    tmp = out_csv + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", *AXES])
        for i in range(len(t_ms)):
            w.writerow([int(t_ms[i])] + [int(v) for v in x[i]])
    os.replace(tmp, out_csv)
    info = {
        "source_csv": src_csv,
        "source_sha16": meta["sha16"],
        "source_rows_read": meta["rows_read"],
        "rows_kept": int(len(t_ms)),
        "t0_ms": int(meta["t0_ms"]),
        "t1_ms": int(meta["t1_ms"]),
        "time_column": meta["time_column"],
    }
    if progress:
        progress("规范化表：%s（%d 行）" % (out_csv, len(t_ms)))
    return info


def write_unlabeled_txts(out_dir, progress=None):
    """为索引里每个窗写 has_label=0 的 txt（mode=none，全 0 软标签）。"""
    out_dir = os.path.abspath(out_dir)
    ip = os.path.join(out_dir, INDEX_NAME)
    if not os.path.isfile(ip):
        raise TestModeError("缺索引：%s" % ip)
    with open(os.path.join(out_dir, META_NAME), "r", encoding="utf-8") as f:
        meta = json.load(f)
    slots = int(meta.get("slots") or build_index.config.slot_count(
        meta.get("window_sec", config.DEFAULT_WINDOW_SEC)))
    d = os.path.join(out_dir, TXT_DIR)
    os.makedirs(d, exist_ok=True)
    n = 0
    with open(ip, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            win = {
                "win_id": int(r["win_id"]),
                "video_name": r.get("video_name", ""),
                "row_start": int(r["row_start"]),
                "row_end": int(r["row_end"]),
                "t_start": r.get("t_start", ""),
                "t_end": r.get("t_end", ""),
                "quality": r.get("quality", ""),
                "n_rows": int(r["n_rows"]),
            }
            text = export_txt.build_text(win, {}, None, slots)
            path = os.path.join(d, "win_%06d.txt" % win["win_id"])
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
            os.replace(tmp, path)
            n += 1
            if progress and n % 200 == 0:
                progress("已生成无标签 txt：%d" % n)
    if progress:
        progress("无标签 txt 完成：%d 个 → %s" % (n, d))
    return n


def build_test_project(src_csv, video_dir, out_dir, window_sec=2,
                       progress=None, force=False):
    """一键建测试工程：规范化表 → 2s 连续切索引 → 全量无标签 txt。"""
    src_csv = os.path.abspath(src_csv)
    video_dir = os.path.abspath(video_dir)
    out_dir = os.path.abspath(out_dir)
    window_sec = int(window_sec)
    if window_sec < int(config.MIN_WINDOW_SEC):
        raise TestModeError("窗口至少 %d 秒" % config.MIN_WINDOW_SEC)

    flag = os.path.join(out_dir, TEST_FLAG)
    if os.path.isfile(flag) and not force:
        raise TestModeError("该目录已是测试工程：%s\n要重建请加 force=True" % out_dir)
    os.makedirs(out_dir, exist_ok=True)

    norm_csv = os.path.join(out_dir, NORM_CSV)
    norm_info = normalize_session(src_csv, norm_csv, progress=progress)

    # stride = window：连续 2 秒窗，无 1 秒重叠
    if progress:
        progress("生成连续切窗索引（window=%ss / stride=%ss）…" % (window_sec, window_sec))
    res = build_index.build(norm_csv, video_dir, out_dir,
                            window_sec, window_sec,
                            progress=progress, force=True)
    # index_meta 的 data.path 已指向规范化表；补记原始来源
    mp = os.path.join(out_dir, META_NAME)
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["test_mode"] = True
    meta["source_csv"] = norm_info
    meta["stride_sec"] = window_sec
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    n_txt = write_unlabeled_txts(out_dir, progress=progress)

    flag_doc = {
        "test_mode": True,
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_csv": src_csv,
        "source_video_dir": video_dir,
        "normalized_csv": norm_csv,
        "window_sec": window_sec,
        "stride_sec": window_sec,
        "windows": res["windows"],
        "unlabeled_txt": n_txt,
        "note": "仅用于推理演示，不参与训练；原始 CSV/MP4 只读。txt 默认无标签可直接推理，也可在 ③ 页标注后用 ④ 页对照真值（一致/不一致）；请不要把本目录的 labels_txt 当训练真值。",
    }
    with open(flag, "w", encoding="utf-8") as f:
        json.dump(flag_doc, f, ensure_ascii=False, indent=2)
    return {
        "out_dir": out_dir,
        "normalized_csv": norm_csv,
        "windows": res["windows"],
        "counts": res["counts"],
        "unlabeled_txt": n_txt,
        "index": res["index"],
    }
