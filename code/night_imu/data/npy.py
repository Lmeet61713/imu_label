# -*- coding: utf-8 -*-
"""npy 数据层的原子读写与校验（v6：无 masks，缺失槽为 NaN）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def _atomic_npy(path: Path, arr: np.ndarray) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def save_corpus(out_dir: str | os.PathLike, windows: np.ndarray,
                meta: pd.DataFrame, stats: dict, audit: dict) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _atomic_npy(out / "windows.npy", windows)
    meta.to_csv(out / "meta.csv", index=False, encoding="utf-8-sig")
    for name, obj in (("stats.json", stats), ("audit.json", audit)):
        tmp = out / (name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp, out / name)


def load_corpus(out_dir: str | os.PathLike, mmap: bool = True) -> dict:
    out = Path(out_dir)
    windows = np.load(out / "windows.npy", mmap_mode="r" if mmap else None,
                      allow_pickle=False)
    meta = pd.read_csv(out / "meta.csv", encoding="utf-8-sig")
    with open(out / "stats.json", "r", encoding="utf-8") as f:
        stats = json.load(f)
    return {"windows": windows, "meta": meta, "stats": stats, "dir": str(out)}


def audit_corpus(out_dir: str | os.PathLike, verbose: bool = True) -> dict:
    d = load_corpus(out_dir, mmap=True)
    meta = d["meta"]
    wins = d["windows"]
    per = meta.groupby("session").size().to_dict()
    arr = np.asarray(wins, dtype=np.float32)
    nan = np.isnan(arr).any(axis=2)
    checks = {
        "n_windows": int(len(meta)),
        "n_sessions": int(meta["session"].nunique()),
        "per_session": {str(k): int(v) for k, v in per.items()},
        "split_counts": {str(k): int(v) for k, v in
                         meta["split"].value_counts().to_dict().items()},
        "min_valid": int(meta["n_valid"].min()),
        "max_valid": int(meta["n_valid"].max()),
        "n_missing_slots": int(nan.sum()),
        "n_windows_with_missing": int(nan.any(axis=1).sum()),
        "missing_matches_meta": bool((nan.sum(1) ==
                                      (120 - meta["n_valid"].to_numpy())).all()),
        "no_nan_invalid": bool(np.isfinite(arr[nan == False]).all()),
        "has_1105_unlabeled": bool("20261105_103008" in set(meta["session"].astype(str))),
        "n_1105_windows": int((meta["session"].astype(str) == "20261105_103008").sum()),
        "shape_ok": bool(tuple(wins.shape[1:]) == (120, 6)),
        "dtype_ok": bool(str(wins.dtype) == "float32"),
    }
    if "source" in meta.columns:
        checks["per_source"] = {str(k): int(v) for k, v in
                                meta["source"].value_counts().to_dict().items()}
    if verbose:
        print(json.dumps(checks, ensure_ascii=False, indent=2))
    return checks
