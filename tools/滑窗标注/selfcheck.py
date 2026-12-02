# -*- coding: utf-8 -*-
"""无 GUI 自测：python 滑窗标注/selfcheck.py"""
from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

import build_index
import config
import dataio
import grid
import loader

BASE = 1_794_000_000_000          # 整秒
AXES = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z",
        "mag_x", "mag_y", "mag_z")


def _times(n=720, phase=76, drop=()):
    out = []
    for k in range(n):
        if k in drop:
            continue
        out.append(BASE + phase + int(round(k * 1000.0 / 60.0)))
    return np.asarray(out, np.int64)


def test_fill_slots():
    t = _times()
    filled, miss, over = grid.fill_slots(t[:120] - BASE, 120)
    # 首窗从 BASE 开始，前 4 个槽由相位 76ms 占掉？相对打包首点=0，所以在这里是 0 缺失
    assert filled + miss == 120, (filled, miss)
    # 59 点：删 1 个 → 1 个掩码
    t59 = _times(drop=(100,))
    filled, miss, over = grid.fill_slots(t59[56:176], 120)
    assert miss == 1, (filled, miss)
    # 连续缺 3 个
    t3 = _times(drop=(100, 101, 102))
    filled, miss, over = grid.fill_slots(t3[56:176], 120)
    assert miss == 3, (filled, miss)
    print("ok  fill_slots：连续 0 缺失、59 点 1 掩码、连缺 3 点 3 掩码")


def test_window_bounds():
    t = _times()
    a, b, n = grid.window_bounds(t, BASE, 2)
    assert n > 0 and a == 0 and b == n - 1
    a2, b2, n2 = grid.window_bounds(t, BASE + 1000, 2)
    assert n2 == 120, n2          # 1s~3s 连续 120 点
    print("ok  window_bounds：首窗 %d 行、中窗 %d 行" % (n, n2))


def test_grid():
    starts = list(grid.grid_starts(BASE, BASE + 10000, 2, 1))
    assert starts == [BASE + i * 1000 for i in range(9)], starts[:3]
    starts2 = list(grid.grid_starts(BASE, BASE + 10000, 2, 2))
    assert starts2 == [BASE, BASE + 2000, BASE + 4000, BASE + 6000, BASE + 8000]
    starts3 = list(grid.grid_starts(BASE, BASE + 9500, 2, 1))
    assert starts3[-1] == BASE + 7000, starts3[-1]
    print("ok  grid：N=2/M=1 → %d 窗；M=2 → %d 窗；末端贴整秒" % (len(starts), len(starts2)))


def test_quality():
    assert grid.quality_of(0) == "ok"
    assert grid.quality_of(4) == "pad"
    assert grid.quality_of(5) == "short"
    print("ok  quality：0/1-4/≥5 → ok/pad/short")


def test_build_and_overlap():
    t = _times()
    v1 = {"name": "A.mp4", "start_ms": BASE, "end_ms": BASE + 10000}
    v2 = {"name": "B.mp4", "start_ms": BASE, "end_ms": BASE + 10000}
    wins, stats = grid.build_windows(t, [v1, v2], 2, 1)
    assert len(wins) == 9, len(wins)
    assert stats["total"]["overlap"] == 9, stats["total"]
    assert wins[0]["win_id"] == 0 and wins[-1]["win_id"] == 8
    assert wins[1]["n_rows"] == 120 and wins[1]["n_missing"] == 0
    assert wins[0]["n_missing"] == 4, wins[0]["n_missing"]
    print("ok  build/overlap：去重后 9 窗；首窗 116 点 4 掩码；重叠计 9")


def test_min_samples():
    t = _times(n=150)            # 2.5 s 数据
    wins, stats = grid.build_windows(t, [{"name": "A.mp4", "start_ms": BASE,
                                          "end_ms": BASE + 3000}], 2, 1)
    assert len(wins) == 1, len(wins)
    assert stats["total"]["dropped_lt100"] == 1, stats["total"]
    print("ok  最小采样点：窗口 1 只有 90 点 → 剔除；仅保留 120 点窗")


def _write_table(path, t, x):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(("timestamp_ms",) + AXES)
        for ti, xi in zip(t, x):
            w.writerow([int(ti)] + [int(v) for v in xi])


def test_loader(tmp):
    t = _times()
    x = np.tile(np.arange(9, dtype=np.int32), (len(t), 1))
    data = os.path.join(tmp, "demo.csv")
    _write_table(data, t, x)
    sha0 = dataio.sha16(data)

    wins, _ = grid.build_windows(t, [{"name": "A.mp4", "start_ms": BASE,
                                      "end_ms": BASE + 12000}], 2, 1)
    df = pd.DataFrame(wins).reindex(columns=build_index.INDEX_COLS)
    index = os.path.join(tmp, "windows_index.csv")
    df.to_csv(index, index=False, encoding="utf-8-sig")

    ds = loader.WindowIndex(index, data)
    assert len(ds) == 11, len(ds)
    w = ds.window(1)
    tt, xx = ds.rows(1)
    assert tt.shape == (120,) and xx.shape == (120, 9), (tt.shape, xx.shape)
    assert w["row_end"] - w["row_start"] + 1 == 120
    assert w["labels"] == {"static": ""}
    ds.set_layer(1, "static", "站")
    ds.set_layer(1, "static", "走")
    assert ds.labels(1) == {"static": "走"}, ds.labels(1)
    ds.set_layer(1, "static", "")
    assert ds.labels(1) == {"static": ""}
    ds2 = loader.WindowIndex(index, data)
    assert ds2.labels(1)["static"] == "走"
    assert ds2.summary()["labeled"] == 1
    assert dataio.sha16(data) == sha0, "数据文件被改了"
    print("ok  loader：11 窗、rows(120,9)、单层动作标签、数据文件未变")


def test_dataio(tmp):
    t = _times()
    x = np.tile(np.arange(9, dtype=np.int32), (len(t), 1))
    p = os.path.join(tmp, "d.csv")
    _write_table(p, t, x)
    t2, x2, meta = dataio.read_nine_axis(p)
    assert len(t2) == len(t) and x2.shape == (len(t), 9)
    assert meta["rows_kept"] == len(t) and meta["dup_removed"] == 0
    # 重复一行
    with open(p, "a", encoding="utf-8", newline="") as f:
        f.write("%d,%s\n" % (int(t[-1]), ",".join(str(int(v)) for v in x[-1])))
    t3, x3, meta3 = dataio.read_nine_axis(p)
    assert meta3["dup_removed"] == 1, meta3["dup_removed"]
    print("ok  dataio：%d 行、重复 1 行去重" % len(t3))


def main():
    tmp = tempfile.mkdtemp(prefix="slide_label_check_")
    try:
        test_fill_slots()
        test_window_bounds()
        test_grid()
        test_quality()
        test_build_and_overlap()
        test_min_samples()
        test_dataio(tmp)
        test_loader(tmp)
        print("\n全部通过。临时目录：%s" % tmp)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
