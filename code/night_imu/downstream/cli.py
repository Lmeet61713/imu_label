# -*- coding: utf-8 -*-
"""下游 CLI：审计标注 / 构建语料 / 审计语料 / 训练。"""
from __future__ import annotations

import argparse
import json

from ..config import load_config, project_path
from .train import train_downstream
from .compare import compare_modes
from ..data.downstream import audit_annotations, audit_downstream, build_downstream


def _resolve(cfg: dict) -> dict:
    for key in ("annot_dir", "index_csv", "labels_dir", "raw_csv",
                "split_json", "stats_path", "data_dir"):
        if cfg.get(key):
            cfg[key] = str(project_path(cfg[key]))
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="night_imu.downstream")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("audit-annotations", help="只读审计 labels_txt")
    p.add_argument("--config", default="configs/downstream_v1.json")

    p = sub.add_parser("build", help="清洗 + 构建下游 npy 语料")
    p.add_argument("--config", default="configs/downstream_v1.json")

    p = sub.add_parser("audit", help="审计下游 npy 语料")
    p.add_argument("--config", default="configs/downstream_v1.json")

    p = sub.add_parser("train", help="训练下游模型（baseline6 / split_lr）")
    p.add_argument("--config", default="configs/downstream_v1.json")
    p.add_argument("--mode", choices=("baseline6", "split_lr"), default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")

    p = sub.add_parser("compare", help="汇总 baseline6 / split_lr 的 best/test")
    p.add_argument("--config", default="configs/downstream_v1.json")

    p = sub.add_parser("infer", help="单窗推理：txt 行号 → 原表区间 → 模型 → 概率")
    p.add_argument("--run-config", required=True, help="下游 fold/单跑的 config.json")
    p.add_argument("--txt", required=True, help="labels_txt/win_XXXXXX.txt")
    p.add_argument("--data-csv", default=None, help="手动指定原始会话表（覆盖 index_meta）")
    p.add_argument("--checkpoint", default=None, help="手动指定 best.pt（默认同目录）")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    p.add_argument("--out", default=None, help="结果 JSON 输出路径；同时打印到 stdout")

    args = ap.parse_args(argv)
    if args.cmd == "infer":
        # infer 子命令有自己的一套参数；把 "infer" 之后的原始参数交给它
        import sys
        raw = list(argv) if argv is not None else list(sys.argv[1:])
        from .infer import main as infer_main
        return infer_main(raw[1:])

    cfg = _resolve(load_config(args.config))

    if args.cmd == "audit-annotations":
        print(json.dumps(audit_annotations(cfg), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "build":
        print(json.dumps(build_downstream(cfg), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "audit":
        checks = audit_downstream(cfg["data_dir"])
        print(json.dumps(checks, ensure_ascii=False, indent=2))
        return 0 if checks.get("ok") else 1
    if args.cmd == "train":
        if args.cpu:
            cfg["device"] = "cpu"
            cfg["require_cuda"] = False
        res = train_downstream(cfg, mode=args.mode, smoke=args.smoke)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "compare":
        print(json.dumps(compare_modes(cfg), ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
