# -*- coding: utf-8 -*-
"""run manifest：把一次实验的命令、配置、seed、代码/数据指纹写进产物目录。

没有 git 的仓库里，这是判断"这个 run 是什么代码/什么数据跑出来的"的唯一办法。
只读写 manifest.json，不碰训练产物。
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

# code/night_imu/manifest.py -> parents[2] = 项目根
ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = ROOT / "code"
NIGHT_IMU_DIR = CODE_ROOT / "night_imu"
POSTTRAIN_DIR = ROOT / "posttrain"
DATA_EXTS = {".npy", ".csv", ".json", ".txt"}


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _py_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def code_fingerprint() -> dict:
    files = _py_files(NIGHT_IMU_DIR) + _py_files(POSTTRAIN_DIR)
    files += _py_files(ROOT / "scripts")
    out = {}
    for p in files:
        try:
            out[str(p.relative_to(ROOT)).replace("\\", "/")] = sha256_file(p)
        except OSError:
            continue
    return out


def dir_fingerprint(dirs: list[str | Path] | None) -> dict:
    if not dirs:
        return {}
    out: dict[str, dict] = {}
    for d in dirs:
        p = Path(d)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            out[str(p)] = {"missing": True}
            continue
        files = {}
        for f in sorted(p.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in DATA_EXTS:
                continue
            rel = str(f.relative_to(p)).replace("\\", "/")
            files[rel] = sha256_file(f)
        try:
            key = str(p.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            key = str(p)
        out[key] = files
    return out


def env_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except Exception:
        pass
    return info


def git_commit() -> str | None:
    if not (ROOT / ".git").exists():
        return None
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def write_manifest(out_dir: str | Path, command: str, *,
                   config_path: str | Path | None = None,
                   data_dirs: list[str | Path] | None = None,
                   seed: int | None = None,
                   extra: dict | None = None) -> Path:
    out = Path(out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": str(command),
        "config_path": str(config_path) if config_path else None,
        "seed": seed,
        "extra": extra or {},
        "git_commit": git_commit(),
        "env": env_info(),
        "code_sha256": code_fingerprint(),
        "data_sha256": dir_fingerprint(data_dirs),
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":  # pragma: no cover - 手工检查用
    print(json.dumps(env_info(), ensure_ascii=False, indent=2))
