# -*- coding: utf-8 -*-
"""切片进度导出器：定时读 slice_progress.json，追加 CSV + 刷新 Markdown 快照。

由外部（后台）运行，切片结束或出错后自动退出。

用法：
  python tools\\滑窗标注\\progress_export.py --json data\\annot\\XXX\\slice_progress.json ^
      --out-dir data\\annot\\XXX --interval 10 --log data\\annot\\XXX\\slice_last.log
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime

FIELDS = ["time", "state", "done", "total", "fail", "skip", "avg_s", "eta_s",
          "elapsed_s", "encoder", "decoder", "sm_mhz", "mem_mhz", "pstate",
          "clips", "gb", "message"]


def _read_json(path):
    for _ in range(3):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            time.sleep(0.2)
    return None


def _count_clips(out_dir):
    d = os.path.join(out_dir, "video")
    n = 0
    size = 0
    try:
        for name in os.listdir(d):
            if name.startswith("win_") and name.endswith(".mp4"):
                n += 1
                try:
                    size += os.path.getsize(os.path.join(d, name))
                except OSError:
                    pass
    except OSError:
        pass
    return n, size


def _fmt_sec(s):
    try:
        s = int(max(0, float(s)))
    except (TypeError, ValueError):
        return "-"
    if s >= 3600:
        return "%d:%02d:%02d" % (s // 3600, (s % 3600) // 60, s % 60)
    return "%02d:%02d" % (s // 60, s % 60)


def _tail(path, n=4):
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [x.rstrip("\n") for x in f.readlines()[-n:]]
    except OSError:
        return []


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--log", default="")
    ap.add_argument("--max-hours", type=float, default=6.0)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "progress_watch.csv")
    md_path = os.path.join(args.out_dir, "progress_live.md")

    new_csv = not os.path.isfile(csv_path)
    fh = open(csv_path, "a", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_csv:
        writer.writeheader()
        fh.flush()

    t_end = time.time() + args.max_hours * 3600
    last_sig = None
    while time.time() < t_end:
        p = _read_json(args.json)
        if p is None:
            time.sleep(args.interval)
            continue
        n, size = _count_clips(args.out_dir)
        gpu = p.get("gpu") or {}
        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "state": p.get("state", ""),
            "done": p.get("done", 0),
            "total": p.get("total", 0),
            "fail": p.get("fail", 0),
            "skip": p.get("skip", 0),
            "avg_s": p.get("avg", 0),
            "eta_s": p.get("eta"),
            "elapsed_s": p.get("elapsed", 0),
            "encoder": p.get("encoder", ""),
            "decoder": p.get("decoder", ""),
            "sm_mhz": gpu.get("sm", ""),
            "mem_mhz": gpu.get("mem", ""),
            "pstate": gpu.get("pstate", ""),
            "clips": n,
            "gb": round(size / 1024 ** 3, 3),
            "message": p.get("message", ""),
        }
        if row != last_sig:
            writer.writerow(row)
            fh.flush()
            last_sig = row

        # Markdown 快照（原子写）
        done = int(p.get("done") or 0)
        total = int(p.get("total") or 0)
        pct = (100.0 * done / total) if total else 0.0
        bar_n = int(round(pct / 5))
        lines = [
            "# 切片进度（实时）",
            "",
            "- 更新时间：%s" % row["time"],
            "- 状态：**%s**  `%s`" % (row["state"], p.get("message", "")),
            "- 进度：**%d / %d（%.1f%%）**  %s" % (done, total, pct, "█" * bar_n + "░" * (20 - bar_n)),
            "- 速度：%s s/片；已用 %s；剩余约 %s" % (
                p.get("avg", 0), _fmt_sec(p.get("elapsed")), _fmt_sec(p.get("eta"))),
            "- 失败：%d；跳过：%d" % (int(p.get("fail") or 0), int(p.get("skip") or 0)),
            "- 编码/解码：%s / %s；GPU：%s / %s MHz %s" % (
                p.get("encoder", ""), p.get("decoder", ""),
                gpu.get("sm", "-"), gpu.get("mem", "-"), gpu.get("pstate", "")),
            "- 已落盘：**%d 片 / %.2f GB**" % (n, size / 1024 ** 3),
            "",
            "## 最近日志",
            "",
            "```text",
        ]
        lines += _tail(args.log, 5)
        lines += ["```", ""]
        tmp = md_path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines))
        os.replace(tmp, md_path)

        print("%s  %s  %d/%d (%.1f%%)  %.2f s/片  ETA %s  失败 %d  %.2f GB" % (
            row["time"], row["state"], done, total, pct,
            float(p.get("avg") or 0), _fmt_sec(p.get("eta")),
            int(p.get("fail") or 0), size / 1024 ** 3), flush=True)

        if p.get("state") in ("done", "error"):
            print("切片已结束（state=%s），导出器退出。" % p.get("state"), flush=True)
            break
        time.sleep(args.interval)

    fh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
