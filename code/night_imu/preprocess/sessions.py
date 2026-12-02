# -*- coding: utf-8 -*-
"""读规范会话表；按 >1 s 断层分段。"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

AXES = ("ax", "ay", "az", "gx", "gy", "gz")
GAP_MS = 1000


def list_sessions(sessions_dir: str | os.PathLike, pattern: str = "2026*.csv") -> list[Path]:
    files = sorted(glob.glob(os.path.join(str(sessions_dir), pattern)))
    return [Path(f) for f in files]


def read_session(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray]:
    """返回 (t_ms int64[N], x_raw int32[N,6])，按时间排序并去重。"""
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=["t_ms", *AXES],
        dtype={"t_ms": "int64", **{a: "int32" for a in AXES}},
    )
    df = df.sort_values("t_ms", kind="stable").drop_duplicates("t_ms", keep="first")
    return df["t_ms"].to_numpy(np.int64), df[list(AXES)].to_numpy(np.int32)


def segment_slices(t_ms: np.ndarray, gap_ms: int = GAP_MS) -> list[tuple[int, int]]:
    """按相邻点 > gap_ms 切段，返回 [(start, end))。"""
    t = np.asarray(t_ms, np.int64)
    if len(t) == 0:
        return []
    cuts = np.where(np.diff(t) > int(gap_ms))[0] + 1
    bounds = np.concatenate([[0], cuts, [len(t)]])
    return [(int(bounds[i]), int(bounds[i + 1])) for i in range(len(bounds) - 1)]


def session_name(path: str | os.PathLike) -> str:
    return os.path.splitext(os.path.basename(str(path)))[0]
