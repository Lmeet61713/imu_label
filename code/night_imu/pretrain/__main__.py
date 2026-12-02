# -*- coding: utf-8 -*-
"""预训练独立入口：python -m night_imu.pretrain --config ...

--out 可覆盖配置里的 out_dir（实验/smoke 用）；默认拒绝覆盖已有 encoder.pt。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import load_config, project_path
from .train import train


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="night_imu.pretrain")
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default=None, help="覆盖 cfg['out_dir']（写实验产物用）")
    ap.add_argument("--force", action="store_true",
                    help="out 目录已有 encoder.pt 时允许覆盖（默认拒绝）")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cpu:
        cfg["device"] = "cpu"
        cfg["require_cuda"] = False
    if args.out:
        cfg["out_dir"] = str(project_path(args.out))
    if args.out and not args.force:
        enc = Path(cfg["out_dir"]) / "encoder.pt"
        if enc.exists():
            raise SystemExit("out 已有 encoder.pt，拒绝覆盖：%s（加 --force 允许）" % enc)
    print(json.dumps(train(cfg, smoke=args.smoke), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
