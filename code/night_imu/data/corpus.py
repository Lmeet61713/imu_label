# -*- coding: utf-8 -*-
"""从会话 CSV 构建预训练 npy 语料。

支持多来源（`data.sources`）：

    "sources": [
      {"dir": "data/nov/01_pretrain_normal", "glob": "2026*.csv", "tag": "normal"},
      {"file": "data/nov/03_annotate_20261105/20261105_103008.csv",
       "tag": "annot1105", "exclude_labeled": "data/annot/20261105_103008"}
    ]

`exclude_labeled` 指向标注工程目录：读取 `labels_txt/win_*.txt` 的已标 win_id，
再 join `windows_index.csv` 得到区间；与区间相交（含 ±1 s 邻窗）的预训练窗丢弃。

兼容旧配置：`data.sessions_dir` + `data.sessions_glob` + `data.exclude_annot_glob`
+ `data.val_sessions`。
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from ..config import ensure_dir, project_path
from ..preprocess.channels import compute_stats, to_physical
from ..preprocess.sessions import list_sessions, read_session, session_name
from ..preprocess.windows import iter_windows
from ..schema import SLOTS
from .npy import save_corpus


def load_exclude_intervals(pattern: str) -> list[tuple[int, int]]:
    """从 `data/annot/20261117_*` 的 windows_index.csv 读排除区间（旧口径）。"""
    if not pattern:
        return []
    intervals: list[tuple[int, int]] = []
    for p in sorted(glob.glob(pattern)):
        cand = os.path.join(p, "windows_index.csv") if os.path.isdir(p) else p
        if not os.path.isfile(cand):
            continue
        df = pd.read_csv(cand, encoding="utf-8-sig", usecols=["t_start_ms", "t_end_ms"])
        intervals.extend(
            (int(a), int(b)) for a, b in zip(df["t_start_ms"], df["t_end_ms"])
        )
    return intervals


def load_labeled_intervals(annot_dir: str | os.PathLike) -> list[tuple[int, int]]:
    """已标窗区间：labels_txt/win_*.txt ∩ windows_index.csv。"""
    labels_dir = os.path.join(str(annot_dir), "labels_txt")
    index_csv = os.path.join(str(annot_dir), "windows_index.csv")
    if not os.path.isdir(labels_dir) or not os.path.isfile(index_csv):
        raise FileNotFoundError(
            "标注工程缺 labels_txt 或 windows_index.csv：%s" % annot_dir)
    ids: set[int] = set()
    for p in glob.glob(os.path.join(labels_dir, "win_*.txt")):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            ids.add(int(stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    if not ids:
        raise RuntimeError("labels_txt 为空：%s" % labels_dir)
    df = pd.read_csv(index_csv, encoding="utf-8-sig",
                     usecols=["win_id", "t_start_ms", "t_end_ms"])
    sub = df[df["win_id"].isin(ids)]
    return [(int(a), int(b)) for a, b in zip(sub["t_start_ms"], sub["t_end_ms"])]


def _overlaps(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    for a, b in intervals:
        if start < b and a < end:
            return True
    return False


def _resolve_sources(data: dict) -> list[dict]:
    """统一成 [{tag, path, intervals}]；兼容旧 sessions_dir 配置。"""
    out: list[dict] = []
    sources = data.get("sources")
    if sources:
        for i, src in enumerate(sources):
            tag = str(src.get("tag") or "src%d" % i)
            intervals: list[tuple[int, int]] = []
            if src.get("exclude_labeled"):
                intervals = load_labeled_intervals(project_path(src["exclude_labeled"]))
            if src.get("file"):
                paths = [str(project_path(src["file"]))]
            else:
                if not src.get("dir"):
                    raise ValueError("sources[%d] 需要 dir 或 file" % i)
                paths = [str(p) for p in
                         list_sessions(project_path(src["dir"]),
                                       src.get("glob", "2026*.csv"))]
            for p in paths:
                out.append({"tag": tag, "path": p, "intervals": intervals,
                            "exclude_labeled": bool(src.get("exclude_labeled"))})
    else:
        if not data.get("sessions_dir"):
            raise ValueError("缺少 data.sources 或 data.sessions_dir")
        pattern = data.get("exclude_annot_glob", "")
        intervals = load_exclude_intervals(
            str(project_path(pattern)) if pattern else "")
        for p in list_sessions(project_path(data["sessions_dir"]),
                               data.get("sessions_glob", "2026*.csv")):
            out.append({"tag": "normal", "path": str(p), "intervals": intervals,
                        "exclude_labeled": False})
    return out


def _choose_split(meta: pd.DataFrame, spans: dict[str, tuple[int, int]],
                  data: dict) -> np.ndarray:
    """返回 split 数组：val_sessions 优先；否则按会话取尾部/随机比例。"""
    split = np.array(["train"] * len(meta), dtype=object)
    val_sessions = set(data.get("val_sessions") or [])
    if val_sessions:
        names = meta["session"].to_numpy()
        split[[n in val_sessions for n in names]] = "val"
        return split

    ratio = float(data.get("val_ratio", 0.0) or 0.0)
    if ratio <= 0:
        return split
    exclude = set(data.get("val_exclude_sessions") or [])
    mode = str(data.get("val_mode", "tail"))
    seed = int(data.get("seed", 0) or 0)
    rng = np.random.default_rng(seed)
    for name, (a, b) in spans.items():
        if name in exclude or b <= a:
            continue
        n = b - a
        k = int(round(n * ratio))
        k = max(0, min(n, k))
        if k == 0:
            continue
        if mode == "random":
            idx = np.sort(rng.choice(np.arange(a, b), size=k, replace=False))
        else:  # tail
            idx = np.arange(b - k, b)
        split[idx] = "val"
    return split


def build_corpus(cfg: dict, verbose: bool = True) -> dict:
    data = cfg["data"]
    sources = _resolve_sources(data)
    if not sources:
        raise RuntimeError("没有找到任何会话来源")
    step_ms = int(data.get("stride_ms", 1000))
    min_valid = int(data.get("min_valid", 30))
    exclude_sessions = set(str(x) for x in (data.get("exclude_sessions") or []))

    xs: list[np.ndarray] = []
    rows: list[dict] = []
    spans: dict[str, tuple[int, int]] = {}
    excluded_overlap = 0
    excluded_labeled = 0
    per_session: dict[str, int] = {}
    per_source: dict[str, int] = {}
    seen: set[str] = set()

    for src in sources:
        path = src["path"]
        name = session_name(path)
        if name in exclude_sessions:
            if verbose:
                print("  [skip] 排除会话 %s（exclude_sessions）" % name)
            continue
        if name in seen:
            if verbose:
                print("  [skip] 重复会话 %s（%s）" % (name, path))
            continue
        seen.add(name)
        t_ms, x_raw = read_session(path)
        x6 = to_physical(x_raw)
        start_i = len(rows)
        n = 0
        for w in iter_windows(t_ms, x6, stride_ms=step_ms, slots=SLOTS,
                              min_valid=min_valid,
                              max_gap_slots=int(data.get("max_gap_slots", 10))):
            start = w.t_start_ms
            end = start + 2000
            if src["intervals"] and _overlaps(start, end, src["intervals"]):
                excluded_labeled += 1
                continue
            xs.append(w.x_raw.astype(np.float32))
            rows.append({
                "win_id": len(rows),
                "session": name,
                "source": src["tag"],
                "seg_id": w.seg_id,
                "t0_ms": start,
                "row_start": w.row_start,
                "n_valid": w.n_valid,
                "n_missing": int(SLOTS - w.n_valid),
            })
            n += 1
        spans[name] = (start_i, len(rows))
        per_session[name] = n
        per_source[src["tag"]] = per_source.get(src["tag"], 0) + n
        if verbose:
            print("  %-18s %7d 行 -> %6d 窗  [%s]"
                  % (name, len(t_ms), n, src["tag"]))

    if not rows:
        raise RuntimeError("没有生成任何窗口")

    meta = pd.DataFrame(rows)
    meta["split"] = _choose_split(meta, spans, data)
    windows = np.stack(xs).astype(np.float32, copy=False)
    train_idx = np.nonzero(meta["split"].to_numpy() == "train")[0]
    if len(train_idx) == 0:
        raise RuntimeError("train 为空")
    stats = compute_stats(windows[train_idx], win=int(data.get("gravity_win", 61)))
    nan = np.isnan(windows).any(axis=2)
    nan_slots = int(nan.sum())

    has_1105 = "20261105_103008" in set(meta["session"])
    audit = {
        "n_windows": int(len(meta)),
        "n_sessions": int(meta["session"].nunique()),
        "per_session": per_session,
        "per_source": per_source,
        "sources": [{"tag": s["tag"], "path": s["path"],
                     "exclude_labeled": s["exclude_labeled"]} for s in sources],
        "split_counts": {str(k): int(v) for k, v in
                         meta["split"].value_counts().to_dict().items()},
        "n_excluded_overlap": int(excluded_overlap),
        "n_excluded_labeled": int(excluded_labeled),
        "val_sessions": sorted(set(data.get("val_sessions") or [])),
        "val_exclude_sessions": sorted(set(data.get("val_exclude_sessions") or [])),
        "val_ratio": float(data.get("val_ratio", 0.0) or 0.0),
        "val_mode": str(data.get("val_mode", "tail")),
        "stride_ms": step_ms,
        "min_valid": min_valid,
        "windows_shape": list(windows.shape),
        "dtype": [str(windows.dtype)],
        "n_missing_slots": int(nan_slots),
        "n_windows_with_missing": int(nan.any(axis=1).sum()),
        "has_1105_unlabeled": bool(has_1105),
        "n_1105_windows": int((meta["session"] == "20261105_103008").sum()),
        "n_valid_matches": bool((nan.sum(1) ==
                                 (SLOTS - meta["n_valid"].to_numpy())).all()),
        "stats_source_windows": int(len(train_idx)),
    }

    out = data["out_dir"]
    ensure_dir(out)
    save_corpus(out, windows, meta, stats, audit)
    if verbose:
        print("语料：%s" % out)
        print("  窗数 %d；会话 %d；train %d / val %d；排除重叠 %d"
              % (audit["n_windows"], audit["n_sessions"],
                 audit["split_counts"].get("train", 0),
                 audit["split_counts"].get("val", 0), excluded_labeled))
        print("  shape %s；dtype %s；缺失槽 %d"
              % (audit["windows_shape"], audit["dtype"][0], nan_slots))
    return audit
