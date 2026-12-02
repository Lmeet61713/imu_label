# -*- coding: utf-8 -*-
"""下游数据清洗 / npy 语料构建 / 审计。

原始真值：`data/annot/.../labels_txt/win_*.txt`（唯一入口）。
不修改标注文件；所有隔离/统计写入下游输出目录。
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import project_path, read_json, save_json
from ..labels import (
    LABELS,
    LEGACY_LABELS,
    NUM_CLASSES,
    label_names_payload,
    multi_hot,
    split_labels,
    validate_labels,
)
from ..preprocess.channels import to_physical
from ..preprocess.sessions import read_session
from ..schema import FS, GRAVITY_WIN, SLOTS
from .npy import save_corpus

REQUIRED_TXT = (
    "win_id", "video_name", "row_start", "row_end", "t_start", "t_end",
    "quality", "n_rows", "mode", "split", "left", "right", "whole",
    "has_label", "partial", "has_boundary", "boundary_class",
)


def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _read_txt(path: str | os.PathLike) -> dict:
    d: dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "=" in line:
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def _int(d: dict, key: str, default=None):
    try:
        return int(float(str(d.get(key, default)).strip()))
    except Exception:
        return default


def _split_names(path: str | os.PathLike) -> dict:
    raw = read_json(path)
    out: dict[str, str] = {}
    for split in ("train", "val", "test"):
        videos = raw.get(split) or []
        for v in videos:
            name = str(v).strip()
            if not name:
                continue
            if name in out:
                raise ValueError("split 里视频重复：%s" % name)
            out[name] = split
    return out


def _same(a, b) -> bool:
    return str(a).strip() == str(b).strip()


def _soft_side_labels(entry: dict, side: str) -> list[str]:
    """从 soft_labels v1/v2/v3 的 side 字段取标签；不依赖滑窗标注包。"""
    obj = (entry or {}).get(side) or {}
    out: list[str] = []
    if isinstance(obj, str):
        return split_labels(obj)
    if not isinstance(obj, dict):
        return out
    for layer in ("static", "dynamic", "custom"):
        raw = obj.get(layer) or []
        if isinstance(raw, str):
            raw = [raw]
        for name in raw:
            if name and name not in out:
                out.append(str(name))
    return out


def _prefer_split_from_soft(d: dict, entry: dict | None) -> tuple[dict, bool]:
    """同一窗同时有 whole txt 与完整 split sidecar 时，split 优先。

    只在 soft 有左右两侧且集合不同、split 合法时覆盖；只有一侧的 partial
    不覆盖（保留 whole），并在审计中报告。
    """
    if not entry or str(d.get("mode", "")) != "whole":
        return d, False
    left = _soft_side_labels(entry, "left")
    right = _soft_side_labels(entry, "right")
    if not left or not right or set(left) == set(right):
        return d, False
    sp = _int(entry, "split", None)
    if sp is None or sp < 0 or sp >= SLOTS:
        return d, False
    nd = dict(d)
    nd["mode"] = "split"
    nd["split"] = str(sp)
    nd["split_sec"] = "%.3f" % (sp / float(FS))
    nd["left"] = "+".join(left)
    nd["right"] = "+".join(right)
    nd["whole"] = ""
    nd["has_boundary"] = "1"
    nd["boundary_class"] = str(sp)
    nd["partial"] = "0"
    nd["window_label"] = "%s | %s" % ("+".join(left), "+".join(right))
    return nd, True


def _clean_row(d: dict, idx_row: pd.Series | None, quality_keep: set[str],
               min_valid: int, keep_partial: bool = False) -> tuple[str, str, dict | None, dict | None]:
    """返回 (status, reason, whole_record, boundary_record)。"""
    missing = [k for k in REQUIRED_TXT if k not in d]
    if missing:
        return "drop", "missing_fields:" + ",".join(missing), None, None

    wid = _int(d, "win_id")
    if wid is None:
        return "drop", "bad_win_id", None, None
    if idx_row is None:
        return "drop", "win_id_not_in_index", None, None

    mode = str(d.get("mode", "")).strip()
    if mode not in ("whole", "split"):
        return "drop", "bad_mode", None, None
    if _int(d, "has_label", 0) != 1:
        return "drop", "no_label", None, None
    is_partial = _int(d, "partial", 0) == 1
    if is_partial and not keep_partial:
        return "drop", "partial", None, None
    quality = str(d.get("quality", "")).strip()
    if quality not in quality_keep:
        return "drop", "quality:" + quality, None, None
    n_rows = _int(d, "n_rows", None)
    if n_rows is None or n_rows < int(min_valid) or n_rows > SLOTS:
        return "drop", "low_or_bad_n_rows", None, None
    n_filled = _int({"x": idx_row.get("n_filled")}, "x", None)
    if n_filled is None:
        n_filled = n_rows

    # 与索引对齐：video / 行区间 / 起止时间
    for key in ("video_name", "row_start", "row_end", "t_start", "t_end"):
        if key not in idx_row.index:
            return "drop", "index_missing:" + key, None, None
        if not _same(d.get(key), idx_row[key]):
            return "drop", "meta_mismatch:" + key, None, None
    rs = _int(d, "row_start", None)
    re_ = _int(d, "row_end", None)
    if rs is None or re_ is None or rs < 0 or re_ < rs:
        return "drop", "bad_rows", None, None
    t0 = _int({"x": idx_row.get("t_start_ms")}, "x", None)
    if t0 is None:
        return "drop", "bad_t_start_ms", None, None

    if mode == "whole":
        labels = split_labels(d.get("whole"))
        ok, unknown = validate_labels(labels)
        if not ok:
            return "drop", "unknown_label:" + ",".join(unknown), None, None
        if not labels:
            return "drop", "empty_whole", None, None
        rec = {
            "win_id": int(wid),
            "video_name": str(d["video_name"]),
            "t_start_ms": int(t0),
            "t_start": str(d["t_start"]),
            "row_start": int(rs),
            "row_end": int(re_),
            "n_rows": int(n_rows),
            "n_filled": int(n_filled),
            "quality": quality,
            "mode": "whole",
            "is_split": 0,
            "has_boundary": 0,
            "boundary_frame": -1,
            "boundary_bin": 20,
            "whole_labels": labels,
            "left_labels": labels,
            "right_labels": [],
            "whole_text": "+".join(labels),
            "left_text": "+".join(labels),
            "right_text": "",
            "side_mask": np.array([1.0, 0.0], np.float32),
        }
        return "keep", "whole", rec, None

    # split: 完整过渡；partial 在 keep_partial 下保留为单侧 split，供
    # baseline 的“占比 > dominance 临时当 whole”规则使用。
    if is_partial:
        left = split_labels(d.get("left"))
        right = split_labels(d.get("right"))
        if not left and not right:
            return "drop", "partial_empty", None, None
        ok, unknown = validate_labels(left + right)
        if not ok:
            return "drop", "unknown_label:" + ",".join(sorted(set(unknown))), None, None
        frame = _int(d, "split", None)
        if frame is None or frame < 0 or frame >= SLOTS:
            frame = _int(d, "boundary_class", None)
        if frame is None or frame < 0 or frame >= SLOTS:
            return "drop", "partial_bad_split", None, None
        rec = {
            "win_id": int(wid), "video_name": str(d["video_name"]),
            "t_start_ms": int(t0), "t_start": str(d["t_start"]),
            "row_start": int(rs), "row_end": int(re_),
            "n_rows": int(n_rows), "n_filled": int(n_filled), "quality": quality,
            "mode": "split", "is_split": 1, "has_boundary": 0,
            "boundary_frame": int(frame), "boundary_bin": 20,
            "whole_labels": [], "left_labels": left, "right_labels": right,
            "whole_text": "", "left_text": "+".join(left), "right_text": "+".join(right),
            "side_mask": np.array([float(bool(left)), float(bool(right))], np.float32),
        }
        return "keep", "split_partial", rec, None

    if _int(d, "has_boundary", 0) != 1:
        return "drop", "split_not_boundary", None, None
    left = split_labels(d.get("left"))
    right = split_labels(d.get("right"))
    ok, unknown = validate_labels(left + right)
    if not ok:
        return "drop", "unknown_label:" + ",".join(sorted(set(unknown))), None, None
    if not left or not right:
        return "drop", "split_missing_side", None, None
    if set(left) == set(right):
        return "drop", "split_same_labels", None, None
    frame = _int(d, "boundary_class", None)
    if frame is None or frame < 0 or frame >= SLOTS:
        return "drop", "bad_boundary_class", None, None
    rec = {
        "win_id": int(wid),
        "video_name": str(d["video_name"]),
        "t_start_ms": int(t0),
        "t_start": str(d["t_start"]),
        "row_start": int(rs),
        "row_end": int(re_),
        "n_rows": int(n_rows),
        "n_filled": int(n_filled),
        "quality": quality,
        "mode": "split",
        "is_split": 1,
        "has_boundary": 1,
        "boundary_frame": int(frame),
        "boundary_bin": int(min(20, frame // 6)),
        "whole_labels": [],
        "left_labels": left,
        "right_labels": right,
        "whole_text": "",
        "left_text": "+".join(left),
        "right_text": "+".join(right),
        "side_mask": np.array([1.0, 1.0], np.float32),
    }
    bnd = {
        "win_id": int(wid),
        "video_name": str(d["video_name"]),
        "split": int(frame),
        "split_sec": round(frame / float(FS), 3),
        "boundary_bin": int(min(20, frame // 6)),
        "left": "+".join(left),
        "right": "+".join(right),
        "left_ids": [LABELS.index(x) for x in left],
        "right_ids": [LABELS.index(x) for x in right],
    }
    return "keep", "boundary", rec, bnd


def clean_annotations(cfg: dict) -> dict:
    """只读清洗；返回 accepted / boundary / report / audit。"""
    ann = Path(cfg["annot_dir"])
    index_csv = Path(cfg.get("index_csv") or (ann / "windows_index.csv"))
    labels_dir = Path(cfg.get("labels_dir") or (ann / "labels_txt"))
    quality_keep = set(cfg.get("quality_keep") or ["ok", "pad"])
    min_valid = int(cfg.get("min_valid", 30))
    keep_partial = bool(cfg.get("keep_partial", False))

    idx = pd.read_csv(index_csv, encoding="utf-8-sig")
    idx["win_id"] = idx["win_id"].astype(int)
    idx_by_id = {int(r["win_id"]): r for _, r in idx.iterrows()}
    soft = {}
    try:
        soft = read_json(ann / "soft_labels.json")
    except Exception:
        pass

    files = sorted(labels_dir.glob("win_*.txt"))
    accepted, boundary, reports = [], [], []
    n_priority = 0
    for fp in files:
        d = _read_txt(fp)
        wid = _int(d, "win_id")
        d, overridden = _prefer_split_from_soft(
            d, soft.get(str(wid)) if wid is not None else None)
        n_priority += int(overridden)
        status, reason, rec, bnd = _clean_row(
            d, idx_by_id.get(wid) if wid is not None else None,
            quality_keep, min_valid, keep_partial)
        reports.append({
            "win_id": wid,
            "status": status,
            "reason": reason,
            "mode": d.get("mode", ""),
            "partial": d.get("partial", ""),
            "has_boundary": d.get("has_boundary", ""),
            "quality": d.get("quality", ""),
            "split_priority": int(overridden),
        })
        if status == "keep":
            if rec is not None:
                accepted.append(rec)
            if bnd is not None:
                boundary.append(bnd)

    accepted_df = pd.DataFrame(accepted)
    boundary_df = pd.DataFrame(boundary)
    report_df = pd.DataFrame(reports)
    audit = {
        "n_label_files": len(files),
        "n_index_rows": int(len(idx)),
        "n_accepted": int(len(accepted_df)),
        "n_whole": int((accepted_df["mode"] == "whole").sum()) if len(accepted_df) else 0,
        "n_boundary": int(len(boundary_df)),
        "n_dropped": int((report_df["status"] == "drop").sum()) if len(report_df) else 0,
        "n_split_priority": int(n_priority),
        "drop_reasons": dict(Counter(report_df.loc[report_df["status"] == "drop", "reason"])
                             .most_common()) if len(report_df) else {},
        "per_video": {},
        "class_support": {},
        "warnings": [],
    }
    if len(accepted_df):
        for v, g in accepted_df.groupby("video_name"):
            c = Counter()
            for labels in g["whole_labels"]:
                c.update(labels)
            for labels in g["left_labels"]:
                c.update(labels)
            for labels in g["right_labels"]:
                c.update(labels)
            audit["per_video"][str(v)] = {"n": int(len(g)), "classes": dict(c)}
        for name in LABELS:
            audit["class_support"][name] = int(sum(
                1 for labels in accepted_df["whole_labels"] for x in labels if x == name
            ) + sum(1 for labels in accepted_df["left_labels"] for x in labels if x == name)
              + sum(1 for labels in accepted_df["right_labels"] for x in labels if x == name))
        zero = set(idx["video_name"].unique()) - set(accepted_df["video_name"].unique())
        if zero:
            audit["warnings"].append("没有可训练标签的视频：%s" % ", ".join(sorted(zero)))
    return {"accepted": accepted_df, "boundary": boundary_df,
            "report": report_df, "audit": audit}


def audit_annotations(cfg: dict) -> dict:
    """只读审计；额外检查 soft/txt 不一致与 partial/边界分布。"""
    ann = Path(cfg["annot_dir"])
    labels_dir = Path(cfg.get("labels_dir") or (ann / "labels_txt"))
    index_csv = Path(cfg.get("index_csv") or (ann / "windows_index.csv"))
    idx = pd.read_csv(index_csv, encoding="utf-8-sig")
    raw = []
    for fp in sorted(labels_dir.glob("win_*.txt")):
        d = _read_txt(fp)
        d["_file"] = fp.name
        raw.append(d)
    df = pd.DataFrame(raw)
    out = {
        "n_label_files": int(len(df)),
        "n_index_rows": int(len(idx)),
        "modes": dict(Counter(df["mode"]).most_common()) if len(df) else {},
        "partial": int((df["partial"] == "1").sum()) if len(df) else 0,
        "has_boundary": int((df["has_boundary"] == "1").sum()) if len(df) else 0,
        "videos": dict(Counter(df["video_name"]).most_common()) if len(df) else {},
        "quality": dict(Counter(df["quality"]).most_common()) if len(df) else {},
        "unknown": [],
        "soft_txt_mismatch": 0,
        "timeline_keys": 0,
        "boundary_bins": {},
    }
    if len(df):
        unknown = set()
        for col in ("whole", "left", "right"):
            for s in df[col].fillna(""):
                _, bad = validate_labels(split_labels(s))
                unknown.update(bad)
        out["unknown"] = sorted(unknown)
        # soft/timeline 仅审计，不作为真值
        try:
            soft = read_json(ann / "soft_labels.json")
            for _, r in df.iterrows():
                e = soft.get(str(int(r["win_id"]))) or {}
                if e.get("mode") != r.get("mode") or int(e.get("split", -1)) != int(r.get("split", -1)):
                    out["soft_txt_mismatch"] += 1
        except Exception:
            pass
        try:
            out["timeline_keys"] = len(read_json(ann / "timeline_splits.json"))
        except Exception:
            pass
        bins = Counter(int(x) // 6 for x in df.loc[df["has_boundary"] == "1", "boundary_class"]
                       if str(x).strip().lstrip("-").isdigit())
        out["boundary_bins"] = {str(k): int(v) for k, v in sorted(bins.items())}
        out["empty_bins"] = [b for b in range(20) if b not in bins]
    return out


def _extract_window(t_ms: np.ndarray, x6: np.ndarray, row_start: int,
                    row_end: int, t0_ms: int) -> np.ndarray:
    """按标注 fill_slots 口径：首点进槽 0，后续按相邻差 round 递推；缺失槽为 NaN。"""
    if row_start < 0 or row_end >= len(t_ms) or row_end < row_start:
        raise ValueError("row range 越界")
    tt = t_ms[row_start:row_end + 1]
    xx = x6[row_start:row_end + 1]
    if len(tt) == 0:
        raise ValueError("空窗")
    xw = np.full((SLOTS, 6), np.nan, np.float32)
    xw[0] = xx[0]
    slot = 0
    prev = int(tt[0])
    period = 1000.0 / FS
    for k in range(1, len(tt)):
        d = int(round((int(tt[k]) - prev) / period))
        d = max(1, d)
        slot += d
        if slot >= SLOTS:
            break
        xw[slot] = xx[k]
        prev = int(tt[k])
    return xw


# ---------------------------------------------------------------- 公共只读接口
# 供「单窗推理 / 可视化 / 审计脚本」复用；内部实现与训练构建完全一致，
# 只是把私有函数暴露成稳定名字，不做任何行为改变。
def read_label_txt(path: str | os.PathLike) -> dict:
    """读 `labels_txt/win_XXXXXX.txt`，返回 key=value 字典。"""
    return _read_txt(path)


def extract_window(t_ms: np.ndarray, x6: np.ndarray, row_start: int,
                   row_end: int, t0_ms: int = 0) -> np.ndarray:
    """按 txt 的 row_start/row_end 重建 [120,6] 窗口（缺失槽 NaN）。"""
    return _extract_window(t_ms, x6, row_start, row_end, t0_ms)


def build_downstream(cfg: dict, verbose: bool = True) -> dict:
    """清洗 + 构建 `artifacts/downstream_*`。"""
    cleaned = clean_annotations(cfg)
    accepted = cleaned["accepted"]
    boundary = cleaned["boundary"]
    if accepted.empty:
        raise RuntimeError("没有可接受的下游窗；请先跑 audit-annotations")

    split_path = cfg.get("split_json")
    if not split_path:
        raise ValueError("缺少 split_json；必须显式给 video-level split")
    split_map = _split_names(split_path)

    for v in accepted["video_name"].unique():
        if v not in split_map:
            raise ValueError("视频不在 split_json 中：%s" % v)
    split_counts = Counter(split_map[v] for v in accepted["video_name"].unique())
    if any(k not in split_counts for k in ("train", "val", "test")):
        raise ValueError("split_json 必须同时包含 train/val/test")

    raw_csv = cfg.get("raw_csv")
    if not raw_csv:
        raise ValueError("缺少 raw_csv")
    t_ms, x_raw = read_session(raw_csv)
    x6 = to_physical(x_raw)

    xs, whole, left, right, side, bnd_bin, is_split = [], [], [], [], [], [], []
    meta_rows = []
    bad = []
    for _, r in accepted.iterrows():
        try:
            xw = _extract_window(t_ms, x6, int(r["row_start"]), int(r["row_end"]),
                                 int(r["t_start_ms"]))
        except Exception as e:
            bad.append({"win_id": int(r["win_id"]), "reason": "extract:" + str(e)})
            continue
        n_filled = int(np.isfinite(xw).any(axis=1).sum())
        if n_filled != int(r["n_filled"]):
            bad.append({"win_id": int(r["win_id"]),
                        "reason": "n_filled_mismatch:%d!=%d" % (n_filled, int(r["n_filled"]))})
            continue
        xs.append(xw)
        whole.append(multi_hot(r["whole_labels"]))
        left.append(multi_hot(r["left_labels"]))
        right.append(multi_hot(r["right_labels"]))
        side.append(r["side_mask"])
        bnd_bin.append(int(r["boundary_bin"]))
        is_split.append(int(r["is_split"]))
        meta_rows.append({
            "win_id": int(r["win_id"]),
            "video_name": r["video_name"],
            "t_start_ms": int(r["t_start_ms"]),
            "t_start": r["t_start"],
            "row_start": int(r["row_start"]),
            "row_end": int(r["row_end"]),
            "n_valid": n_filled,
            "quality": r["quality"],
            "mode": r["mode"],
            "is_split": int(r["is_split"]),
            "has_boundary": int(r["has_boundary"]),
            "boundary_frame": int(r["boundary_frame"]),
            "boundary_bin": int(r["boundary_bin"]),
            "label_whole": r["whole_text"],
            "label_left": r["left_text"],
            "label_right": r["right_text"],
            "split": split_map[r["video_name"]],
        })
    if not xs:
        raise RuntimeError("所有窗提取失败")

    windows = np.stack(xs).astype(np.float32, copy=False)
    y_whole = np.stack(whole).astype(np.float32, copy=False)
    y_left = np.stack(left).astype(np.float32, copy=False)
    y_right = np.stack(right).astype(np.float32, copy=False)
    side_mask = np.stack(side).astype(np.float32, copy=False)
    boundary_bin = np.asarray(bnd_bin, np.int64)
    is_split_arr = np.asarray(is_split, np.uint8)
    meta = pd.DataFrame(meta_rows)

    stats_path = cfg.get("stats_path")
    if not stats_path:
        raise ValueError("缺少 stats_path（建议复用 artifacts/corpus_v4/stats.json）")
    stats = read_json(stats_path)
    stats = dict(stats)
    stats["stats_source"] = str(project_path(stats_path))
    stats["gravity_win"] = int(cfg.get("gravity_win", GRAVITY_WIN))

    audit = dict(cleaned["audit"])
    audit.update({
        "split_json": str(project_path(split_path)),
        "split_counts": dict(split_counts),
        "n_extract_bad": len(bad),
        "extract_bad": bad[:50],
        "n_windows": int(len(meta)),
        "n_whole": int((meta["mode"] == "whole").sum()),
        "n_boundary": int((meta["mode"] == "split").sum()),
        "class_support_split": {},
        "warnings": list(audit.get("warnings") or []),
    })
    for sp in ("train", "val", "test"):
        g = meta[meta["split"] == sp]
        c = Counter()
        for _, r in g.iterrows():
            for col in ("label_whole", "label_left", "label_right"):
                for x in split_labels(r[col]):
                    c[x] += 1
        audit["class_support_split"][sp] = dict(c)
        for name in LABELS:
            if c.get(name, 0) == 0:
                audit["warnings"].append("%s split 缺少类别：%s" % (sp, name))

    out = project_path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    save_corpus(out, windows, meta, stats, audit)
    _atomic_npy(out / "labels_whole.npy", y_whole)
    _atomic_npy(out / "labels_left.npy", y_left)
    _atomic_npy(out / "labels_right.npy", y_right)
    _atomic_npy(out / "side_mask.npy", side_mask)
    _atomic_npy(out / "boundary_bin.npy", boundary_bin)
    _atomic_npy(out / "is_split.npy", is_split_arr)
    save_json(out / "label_names.json", label_names_payload())
    cleaned["report"].to_csv(out / "clean_report.csv", index=False, encoding="utf-8-sig")
    if not boundary.empty:
        boundary.to_csv(out / "boundary_index.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print("下游语料：%s" % out)
        print("  windows %d（whole %d / split %d），boundary %d"
              % (len(meta), audit["n_whole"], audit["n_boundary"], len(boundary)))
        print("  split：%s" % dict(split_counts))
        print("  警告：%d 条" % len(audit["warnings"]))
    return audit


def load_downstream(out_dir: str | os.PathLike) -> dict:
    d = Path(out_dir)
    return {
        "windows": np.load(d / "windows.npy"),
        "labels_whole": np.load(d / "labels_whole.npy"),
        "labels_left": np.load(d / "labels_left.npy"),
        "labels_right": np.load(d / "labels_right.npy"),
        "side_mask": np.load(d / "side_mask.npy"),
        "boundary_bin": np.load(d / "boundary_bin.npy"),
        "is_split": np.load(d / "is_split.npy"),
        "meta": pd.read_csv(d / "meta.csv", encoding="utf-8-sig"),
        "stats": read_json(d / "stats.json"),
        "label_names": read_json(d / "label_names.json"),
        "dir": str(d),
    }


def audit_downstream(out_dir: str | os.PathLike) -> dict:
    d = load_downstream(out_dir)
    m = d["meta"]
    arr = np.asarray(d["windows"])
    nan = np.isnan(arr).any(axis=2)
    checks = {
        "n_windows": int(len(m)),
        "shape_ok": tuple(d["windows"].shape[1:]) == (SLOTS, 6),
        "dtype_ok": str(d["windows"].dtype) == "float32",
        "missing_matches_meta": bool(
            (nan.sum(1) == (SLOTS - m["n_valid"].to_numpy())).all()),
        "nan_only_missing": bool(np.isfinite(arr[~nan]).all()),
        "labels_shape_ok": tuple(d["labels_whole"].shape) == (len(m), NUM_CLASSES),
        "labels_nonempty": bool((np.asarray(d["labels_whole"]).sum(1) + np.asarray(d["labels_left"]).sum(1) + np.asarray(d["labels_right"]).sum(1) > 0).all()),
        "boundary_range_ok": bool(((d["boundary_bin"] >= 0) & (d["boundary_bin"] <= 20)).all()),
        "split_values": sorted(set(m["split"])),
    }
    leak = []
    for sp, g in m.groupby("split"):
        vids = set(g["video_name"])
        if len(vids) != len(set(g["video_name"])):
            pass
        leak.append((sp, len(vids)))
    # 同一视频出现在多个 split
    dup = m.groupby("video_name")["split"].nunique()
    checks["video_leak"] = bool((dup > 1).any())
    checks["ok"] = all(v for k, v in checks.items()
                       if k not in ("split_values", "n_windows", "video_leak")) and not checks["video_leak"]
    return checks
