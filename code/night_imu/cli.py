# -*- coding: utf-8 -*-
"""命令行入口：doctor / build-corpus / train-mae / audit。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config, project_path
from .data.corpus import build_corpus
from .data.npy import audit_corpus
from .pretrain.train import train


def _doctor(cfg: dict) -> None:
    import torch

    print("project_root :", project_path("."))
    print("python       :", sys.version.split()[0])
    print("torch        :", torch.__version__, "cuda_build", torch.version.cuda)
    print("cuda_avail   :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device       :", torch.cuda.get_device_name(0))
        print("vram_mb      :", round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 2))
    print("config       :", cfg["_config_path"])
    print("sessions_dir :", cfg["data"]["sessions_dir"])
    print("corpus_dir   :", cfg["data"]["out_dir"])
    print("out_dir      :", cfg["out_dir"])
    print("corpus_exists:", Path(cfg["data"]["out_dir"], "windows.npy").exists())


def _cmd_doctor(args) -> int:
    _doctor(load_config(args.config))
    return 0


def _cmd_build(args) -> int:
    cfg = load_config(args.config)
    audit = build_corpus(cfg)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


def _cmd_train(args) -> int:
    cfg = load_config(args.config)
    if args.cpu:
        cfg["device"] = "cpu"
        cfg["require_cuda"] = False
    if getattr(args, "out", None):
        cfg["out_dir"] = str(project_path(args.out))
    if getattr(args, "out", None) and not getattr(args, "force", False):
        enc = Path(cfg["out_dir"]) / "encoder.pt"
        if enc.exists():
            raise SystemExit("out 已有 encoder.pt，拒绝覆盖：%s（加 --force 允许）" % enc)
    res = train(cfg, smoke=args.smoke)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_audit(args) -> int:
    cfg = load_config(args.config)
    path = args.corpus or cfg["data"]["out_dir"]
    checks = audit_corpus(path)
    return 0 if checks.get("mask_sum_ok") and checks.get("no_1105") else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="night_imu")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="环境/路径自检")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.set_defaults(func=_cmd_doctor)

    p = sub.add_parser("build-corpus", help="构建 npy 语料")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("train-mae", help="训练 MAE")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--smoke", action="store_true", help="32 窗/5 步，CPU 可跑")
    p.add_argument("--cpu", action="store_true", help="强制 CPU（只用于 smoke/测试）")
    p.add_argument("--out", default=None, help="覆盖配置 out_dir（实验产物用）")
    p.add_argument("--force", action="store_true", help="out 已有 encoder.pt 时允许覆盖")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("audit", help="校验语料")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--corpus", default=None)
    p.set_defaults(func=_cmd_audit)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
