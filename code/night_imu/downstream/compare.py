# -*- coding: utf-8 -*-
"""对比两个下游 mode 的 best/test，作为最小消融汇总。"""
from __future__ import annotations

from pathlib import Path

from ..config import project_path, read_json, save_json


def compare_modes(cfg: dict) -> dict:
    base = project_path(cfg.get("train_dir") or "artifacts/downstream_runs")
    out = {}
    for mode in ("baseline6", "split_lr"):
        d = Path(base) / mode
        out[mode] = {
            "best": read_json(d / "best.json") if (d / "best.json").is_file() else None,
            "test": read_json(d / "test.json") if (d / "test.json").is_file() else None,
        }
    save_json(Path(base) / "ablation.json", out)
    return {"out": str(Path(base) / "ablation.json"), "modes": out}
