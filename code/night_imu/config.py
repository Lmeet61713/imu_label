# -*- coding: utf-8 -*-
"""配置、路径、随机种子、设备。"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

# code/night_imu/config.py -> parents[2] = 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
DEFAULT_CONFIG = CODE_ROOT / "configs" / "pretrain_mae.json"


def project_path(*parts: str | os.PathLike) -> Path:
    """相对项目根解析路径。"""
    p = Path(*parts)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | os.PathLike, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)


def load_config(path: str | os.PathLike | None = None) -> dict:
    """读 JSON 配置，并把 data/out 路径解析成绝对路径。"""
    if path is None:
        path = DEFAULT_CONFIG
    p = Path(path)
    if not p.is_absolute():
        cand = Path.cwd() / p
        p = cand if cand.exists() else (PROJECT_ROOT / p)
    cfg = read_json(p)
    cfg["_config_path"] = str(p)
    data = cfg.setdefault("data", {})
    for key in ("sessions_dir", "out_dir"):
        if key in data:
            data[key] = str(project_path(data[key]))
    if "out_dir" in cfg:
        cfg["out_dir"] = str(project_path(cfg["out_dir"]))
    if "exclude_annot_glob" in data:
        data["exclude_annot_glob"] = str(project_path(data["exclude_annot_glob"]))
    return cfg


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device(name: str = "cuda", require_cuda: bool = False):
    import torch

    if str(name).startswith("cuda") and not torch.cuda.is_available():
        if require_cuda:
            raise RuntimeError(
                "要求 CUDA，但 torch.cuda.is_available()=False。"
                "请用 DL2027 环境并确认驱动正常。"
            )
        print("[warn] CUDA 不可用，退回 CPU（只应用于 smoke/测试）")
        return torch.device("cpu")
    return torch.device(name)
