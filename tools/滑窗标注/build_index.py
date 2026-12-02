# -*- coding: utf-8 -*-
"""建切分报告（索引）：数据文件 + 视频文件夹 → windows_index.csv / index_meta.json / report.md。

用法：
  python 滑窗标注/build_index.py --data <csv/xlsx> --videos <dir> --out <dir> --window 2 --stride 1
  python 滑窗标注/build_index.py --check-only --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import config
import dataio
import grid
import timelib
import video as videolib

INDEX_NAME = "windows_index.csv"
META_NAME = "index_meta.json"
REPORT_NAME = "report.md"
BY_VIDEO_DIR = "by_video"

INDEX_COLS = [
    "win_id", "t_start_ms", "t_end_ms", "t_start", "t_end",
    "video_name", "video_start_ms", "video_offset_ms",
    "row_start", "row_end", "n_rows", "n_filled", "n_missing", "quality",
    "first_offset_ms", "last_offset_ms",
    "static_label", "dynamic_label", "custom_label", "note",
]


class BuildError(Exception):
    pass


def default_out_dir(data_path):
    stem = os.path.splitext(os.path.basename(data_path))[0]
    return os.path.join(config.ANNOT_ROOT, stem)


def _safe_name(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    return "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem) or "video"


def build(data_path, video_dir, out_dir=None, window_sec=2, stride_sec=1,
          overrides_path=None, progress=None, force=False):
    data_path = os.path.abspath(data_path)
    video_dir = os.path.abspath(video_dir)
    out_dir = os.path.abspath(out_dir or default_out_dir(data_path))
    window_sec = float(window_sec)
    stride_sec = int(stride_sec)
    if window_sec < config.MIN_WINDOW_SEC:
        raise BuildError("窗口至少 %d 秒" % config.MIN_WINDOW_SEC)
    if stride_sec < config.MIN_STRIDE_SEC:
        raise BuildError("步长至少 %d 秒" % config.MIN_STRIDE_SEC)

    if os.path.isdir(out_dir) and os.listdir(out_dir) and not force:
        # 已有索引时只允许覆盖：避免误删标注
        if os.path.isfile(os.path.join(out_dir, INDEX_NAME)):
            raise BuildError("输出目录已有索引：%s\n要覆盖请加 --force（会丢失已有标签）" % out_dir)

    if progress:
        progress("读取数据表：%s" % data_path)
    t_ms, x, dmeta = dataio.read_nine_axis(data_path, progress=progress)

    if progress:
        progress("扫描视频文件夹：%s" % video_dir)
    overrides = videolib.load_overrides(overrides_path)
    videos, verrors = videolib.discover(video_dir, overrides=overrides, progress=progress)
    good = [v for v in videos if not v.get("error")]
    if not good:
        raise BuildError("没有可用视频（%d 个错误）：%s"
                         % (len(verrors), [(v["name"], v["error"]) for v in verrors[:5]]))

    if progress:
        progress("生成整秒滑窗（%ss / 步长 %ss）…" % (window_sec, stride_sec))
    windows, stats = grid.build_windows(t_ms, good, window_sec, stride_sec, progress=progress)
    if not windows:
        raise BuildError("没有生成任何窗口：检查数据时间范围与视频区间是否相交")

    df = pd.DataFrame(windows)
    df = df.reindex(columns=INDEX_COLS)
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, INDEX_NAME)
    df.to_csv(index_path, index=False, encoding="utf-8-sig")

    # 逐视频视图（不复制九轴数据，行号仍指向大表）
    by_dir = os.path.join(out_dir, BY_VIDEO_DIR)
    os.makedirs(by_dir, exist_ok=True)
    for name, sub in df.groupby("video_name", sort=False):
        sub.to_csv(os.path.join(by_dir, _safe_name(name) + ".csv"),
                   index=False, encoding="utf-8-sig")

    counts = dict(stats["total"])
    counts["windows"] = len(df)
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "data": dmeta,
        "video_dir": video_dir,
        "window_sec": window_sec,
        "stride_sec": stride_sec,
        "slots": int(round(window_sec * config.ROWS_PER_SEC)),
        "counts": counts,
        "per_video": stats["per_video"],
        "videos": [{k: v.get(k) for k in ("name", "path", "start_ms", "end_ms",
                                          "duration_ms", "width", "height",
                                          "warnings", "error")}
                   for v in videos],
        "index": index_path,
    }
    with open(os.path.join(out_dir, META_NAME), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    _write_report(out_dir, meta, df)
    if progress:
        progress("完成：%d 窗 → %s" % (len(df), index_path))
    return {"out_dir": out_dir, "index": index_path, "windows": len(df),
            "counts": counts, "meta": meta}


def _write_report(out_dir, meta, df):
    lines = ["# 切分报告", "",
             "- 数据文件：`%s`" % meta["data"]["path"],
             "- 视频文件夹：`%s`" % meta["video_dir"],
             "- 窗口：%ss，步长：%ss，槽数：%d；采样点 < %d 的窗剔除"
             % (meta["window_sec"], meta["stride_sec"], meta["slots"],
                config.MIN_SAMPLES_PER_WINDOW),
             "- 生成时间：%s" % meta["created"],
             "- 窗口数：**%d**（ok %d / pad %d / short %d；剔除<100 %d；空窗 %d；重叠 %d）"
             % (len(df), meta["counts"]["ok"], meta["counts"]["pad"],
                meta["counts"]["short"], meta["counts"].get("dropped_lt100", 0),
                meta["counts"]["empty"], meta["counts"]["overlap"]),
             "", "## 逐视频", "",
             "| 视频 | 候选 | 非空 | 剔除<100 | ok | pad | short | 空 | 重叠 | 备注 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, st in meta["per_video"].items():
        lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | %d | %s |"
                     % (name, st["candidates"], st["nonempty"],
                        st.get("dropped_lt100", 0), st["ok"], st["pad"],
                        st["short"], st["empty"], st["overlap"], st.get("error") or ""))
    lines += ["", "## 缺失说明", "",
              "`n_missing` 是按时间差诊断出的缺失槽数（只报告，不生成 mask）；",
              "`ok`=0、`pad`=1–4、`short`≥5；`n_rows < %d` 的窗已剔除。"
              % config.MIN_SAMPLES_PER_WINDOW,
              "mask/120 槽对齐由模型侧处理。",
              "", "## 标签（v5 起单层动作，1–9）", "",
              "- " + " / ".join(config.LABELS)]
    with open(os.path.join(out_dir, REPORT_NAME), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- 校验
def validate(out_dir, data_path=None):
    out_dir = os.path.abspath(out_dir)
    problems = []
    ip = os.path.join(out_dir, INDEX_NAME)
    mp = os.path.join(out_dir, META_NAME)
    if not os.path.isfile(ip):
        return ["缺索引 " + ip]
    if not os.path.isfile(mp):
        return ["缺 meta " + mp]
    with open(mp, "r", encoding="utf-8") as f:
        meta = json.load(f)
    df = pd.read_csv(ip, encoding="utf-8-sig")
    if list(df.columns) != INDEX_COLS:
        problems.append("索引表头不对：%s" % list(df.columns))
    if len(df) != meta["counts"]["windows"]:
        problems.append("索引行数 %d != meta %d" % (len(df), meta["counts"]["windows"]))
    if df["t_start_ms"].duplicated().any():
        problems.append("t_start_ms 有重复")
    if (df["t_start_ms"] % 1000 != 0).any():
        problems.append("t_start_ms 不是整秒")
    win_ms = int(round(float(meta["window_sec"]) * 1000))
    if ((df["t_end_ms"] - df["t_start_ms"]) != win_ms).any():
        problems.append("t_end - t_start != %d" % win_ms)
    if ((df["row_end"] - df["row_start"] + 1) != df["n_rows"]).any():
        problems.append("row_end-row_start+1 != n_rows")
    if (df["n_rows"] <= 0).any():
        problems.append("存在 n_rows<=0 的索引行")
    if (df["n_rows"] < config.MIN_SAMPLES_PER_WINDOW).any():
        problems.append("存在 n_rows < %d 的窗（应在切分时剔除）"
                        % config.MIN_SAMPLES_PER_WINDOW)
    if (df["n_filled"] + df["n_missing"] != meta["slots"]).any():
        problems.append("n_filled+n_missing != slots")
    if (df["video_offset_ms"] < 0).any():
        problems.append("video_offset_ms 为负")
    if not set(df["quality"]).issubset({"ok", "pad", "short"}):
        problems.append("quality 有未知值：%s" % set(df["quality"]))

    data_file = data_path or meta["data"]["path"]
    if os.path.isfile(data_file):
        if dataio.sha16(data_file) != meta["data"]["sha16"]:
            problems.append("数据文件哈希与 meta 不一致（文件被改过？）")
        t, x, _ = dataio.read_nine_axis(data_file)
        if len(t) != meta["data"]["rows_kept"]:
            problems.append("数据行数 %d != meta %d" % (len(t), meta["data"]["rows_kept"]))
        for i in range(min(20, len(df))):
            r = df.iloc[i]
            a, b = int(r["row_start"]), int(r["row_end"])
            if not (0 <= a <= b < len(t)):
                problems.append("win %d 行号越界" % r["win_id"])
                continue
            if not (int(t[a]) >= int(r["t_start_ms"]) and int(t[b]) < int(r["t_end_ms"])):
                problems.append("win %d 行时间不在窗口内" % r["win_id"])
            if int(t[a]) - int(r["t_start_ms"]) != int(r["first_offset_ms"]):
                problems.append("win %d first_offset_ms 不一致" % r["win_id"])
            if int(t[b]) - int(r["t_start_ms"]) != int(r["last_offset_ms"]):
                problems.append("win %d last_offset_ms 不一致" % r["win_id"])
        # 整表抽查 5 个随机窗
        for i in np.linspace(0, len(df) - 1, min(5, len(df))).astype(int):
            r = df.iloc[i]
            a, b = int(r["row_start"]), int(r["row_end"])
            n = int(r["n_rows"])
            if b - a + 1 != n:
                problems.append("win %d n_rows 不一致" % r["win_id"])
            if a > 0 and int(t[a - 1]) >= int(r["t_start_ms"]):
                problems.append("win %d 起点前一行也在窗口内" % r["win_id"])
            if b + 1 < len(t) and int(t[b + 1]) < int(r["t_end_ms"]):
                problems.append("win %d 终点后一行也在窗口内" % r["win_id"])
    else:
        problems.append("数据文件不存在：" + data_file)
    return problems


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="滑窗索引/切分报告")
    ap.add_argument("--data", help="九轴数据文件（CSV/XLSX）")
    ap.add_argument("--videos", help="视频文件夹")
    ap.add_argument("--out", help="输出目录（默认 data/annot/<数据文件名>）")
    ap.add_argument("--window", type=float, default=config.DEFAULT_WINDOW_SEC)
    ap.add_argument("--stride", type=int, default=config.DEFAULT_STRIDE_SEC)
    ap.add_argument("--overrides", default="", help="video_starts.csv（可选）")
    ap.add_argument("--force", action="store_true", help="覆盖已有索引（会丢标签）")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    if args.check_only:
        if not args.out:
            raise SystemExit("--check-only 需要 --out")
        problems = validate(args.out, args.data)
        if problems:
            print("校验未通过：")
            for p in problems:
                print("  -", p)
            return 1
        print("校验通过：", os.path.abspath(args.out))
        return 0

    if not args.data or not args.videos:
        raise SystemExit("需要 --data 和 --videos")
    try:
        res = build(args.data, args.videos, args.out, args.window, args.stride,
                    overrides_path=args.overrides or None,
                    progress=lambda s: print(s, flush=True), force=args.force)
    except (BuildError, dataio.DataError, videolib.VideoError) as exc:
        raise SystemExit("失败：%s" % exc)
    c = res["counts"]
    print("\n窗口 %d（ok %d / pad %d / short %d；空窗 %d；重叠 %d）→ %s"
          % (res["windows"], c["ok"], c["pad"], c["short"], c["empty"], c["overlap"],
             res["out_dir"]))
    problems = validate(res["out_dir"], args.data)
    if problems:
        print("校验未通过：")
        for p in problems:
            print("  -", p)
        return 1
    print("校验通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
