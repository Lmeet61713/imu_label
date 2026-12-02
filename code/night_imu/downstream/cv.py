# -*- coding: utf-8 -*-
"""逐视频留一 CV 的辅助函数：选 val 视频、统计每视频 support。"""
from __future__ import annotations

from .dataset import DownstreamDataset


def support_by_video(data_dir, mode: str = "baseline6", label_set: str = "six",
                     dominance: float = 0.7,
                     videos: list[str] | None = None) -> dict[str, int]:
    """把所有视频当作 train，统计每视频可用于当前 label_set 的样本数。"""
    if videos is None:
        ds0 = DownstreamDataset(data_dir, "train", mode, label_set=label_set,
                                dominance=dominance)
        videos = sorted(ds0.meta["video_name"].astype(str).unique())
    split = {str(v): "train" for v in videos}
    ds = DownstreamDataset(data_dir, "train", mode, label_set=label_set,
                           dominance=dominance, video_split=split)
    counts = {str(v): 0 for v in videos}
    for s in ds.samples:
        v = str(ds.meta.iloc[int(s["j"])]["video_name"])
        counts[v] = counts.get(v, 0) + 1
    return counts


def choose_val_video(shorts: list[str], test_idx: int, supports: dict[str, int],
                     min_support: int = 10,
                     used: set[str] | None = None) -> tuple[int, str]:
    """test 之后找第一个 support>=min_support 的视频做 val。

    优先"还没当过 val"的；实在没有就复用；再不行取 support 最大的。
    返回 (index, reason)。
    """
    n = len(shorts)
    if n < 3:
        raise ValueError("视频数不足：%d" % n)
    used = set(used or ())
    for step in range(1, n):
        j = (test_idx + step) % n
        if j == test_idx:
            continue
        if supports.get(shorts[j], 0) >= min_support and shorts[j] not in used:
            return j, "unused_supported"
    for step in range(1, n):
        j = (test_idx + step) % n
        if j == test_idx:
            continue
        if supports.get(shorts[j], 0) >= min_support:
            return j, "reuse_supported"
    rest = [j for j in range(n) if j != test_idx]
    if not rest:
        raise ValueError("没有可用的 val 视频")
    j = max(rest, key=lambda k: supports.get(shorts[k], 0))
    return j, "fallback_max_support"
