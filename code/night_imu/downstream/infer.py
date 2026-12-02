# -*- coding: utf-8 -*-
"""单窗推理：txt 行号 → 原表区间 → 120×6 窗口 → 模型 → 概率。

设计约束（详见 tools/滑窗标注/README.md）：

- **不读取任何 npy**：窗口完全由 ``labels_txt`` 的 ``row_start/row_end`` 在原表
  （同工程 ``index_meta.json`` 的 ``data.path``，或显式 ``--data-csv``）上重建；
- 训练/推理口径一致：槽位递推与 ``data/downstream.py::extract_window`` 完全一致；
- 9 通道（v6）与 10 通道（v4/v5 历史）两条装配分支，后者逐式复刻旧 Dataset；
- 本模块 import torch，只应由 ``python -m night_imu.downstream infer`` 子进程调用，
  GUI 进程（无 torch）不要 import 它。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT
from ..data.downstream import extract_window, read_label_txt
from ..labels import TARGET_LABEL_SETS, map_labels, split_labels
from ..preprocess.channels import (
    build_input_np,
    build_input_np_legacy10,
    fill_missing,
    normalize_np,
    normalize_np_legacy10,
    to_physical,
)
from ..preprocess.sessions import read_session
from ..schema import GRAVITY_WIN
from . import registry
from .model import build_downstream_model


class InferError(Exception):
    """推理失败（stage 标明失败阶段，GUI 直接展示）。"""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


def _load_json(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise InferError("load_config", "配置不是 JSON 对象：%s" % path)
    return obj


def _resolve_device(name: str):
    import torch
    device = str(name or "cpu").lower()
    if device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu"), ["CUDA 不可用，已退回 CPU"]
    return torch.device(device), []


def load_model_input(xw: np.ndarray, *, in_ch: int, mean: np.ndarray, std: np.ndarray,
                     gravity_win: int = GRAVITY_WIN) -> np.ndarray:
    """把 120×6（缺失槽 NaN）装成模型输入：9ch（v6）或 10ch（v4/v5 历史）。"""
    xw = np.asarray(xw, np.float32)
    if xw.shape != (120, 6):
        raise InferError("extract_window", "窗口形状异常：%s（期望 (120,6)）" % (xw.shape,))
    if int(in_ch) == 9:
        if len(mean) < 9 or len(std) < 9:
            raise InferError("load_model", "stats 维度 %d 与 in_ch=9 不匹配" % len(mean))
        x9 = build_input_np(fill_missing(xw))
        return normalize_np(x9, mean, std)
    if int(in_ch) == 10:
        if len(mean) < 10 or len(std) < 10:
            raise InferError("load_model", "stats 维度 %d 与 in_ch=10 不匹配（旧 v4/v5 模型需要 10 维 stats）"
                             % len(mean))
        valid = (~np.isnan(xw).any(axis=1)).astype(np.uint8)
        x6z = np.nan_to_num(xw, nan=0.0).astype(np.float32)
        x10 = build_input_np_legacy10(x6z, valid, gravity_win)
        return normalize_np_legacy10(x10, mean, std, valid)
    raise InferError("load_model", "不支持的输入通道数 in_ch=%s（仅 9/10）" % in_ch)


def _gt_labels(txt_fields: dict, label_set: str) -> dict:
    whole = map_labels(split_labels(txt_fields.get("whole") or ""), label_set)
    left = map_labels(split_labels(txt_fields.get("left") or ""), label_set)
    right = map_labels(split_labels(txt_fields.get("right") or ""), label_set)
    single = None
    if txt_fields.get("mode") == "whole" and len(whole) == 1:
        single = whole[0]
    if txt_fields.get("mode") == "split" and len(left) == 1 and len(right) == 1:
        single = "%s → %s" % (left[0], right[0])
    return {
        "gt_whole": whole,
        "gt_left": left,
        "gt_right": right,
        "gt_single": single,
    }


def _read_window(txt_meta: dict, raw_csv: Path) -> tuple[np.ndarray, dict]:
    row_start = txt_meta.get("row_start")
    row_end = txt_meta.get("row_end")
    if row_start is None or row_end is None:
        raise InferError("read_txt", "txt 缺 row_start/row_end")
    try:
        t_ms, x_raw = read_session(raw_csv)
    except Exception as exc:
        raise InferError("resolve_csv", "读取原表失败：%s（%s）" % (raw_csv, exc))
    if not (0 <= int(row_start) <= int(row_end) < len(t_ms)):
        raise InferError(
            "extract_window",
            "行号越界：row_start=%s row_end=%s，原表只有 %d 行（%s）；"
            "该 txt 可能不属于这张表，请改选原始 CSV" % (row_start, row_end, len(t_ms), raw_csv))
    x6 = to_physical(x_raw)
    try:
        xw = extract_window(t_ms, x6, int(row_start), int(row_end))
    except Exception as exc:
        raise InferError("extract_window", "按行号重建窗口失败：%s" % exc)

    n_rows = txt_meta.get("n_rows")
    valid = int((~np.isnan(xw).any(axis=1)).sum())
    nominal = registry._txt_nominal_ms(txt_meta.get("fields", {}).get("t_start", ""))
    first_off = None
    if nominal is not None:
        first_off = int(int(t_ms[int(row_start)]) - int(nominal))
    checks = {
        "n_rows_ok": (n_rows is None) or (int(n_rows) == int(row_end) - int(row_start) + 1),
        "slots_ok": (n_rows is None) or (valid == int(n_rows)),
        "first_offset_ms": first_off,
    }
    info = {
        "raw_csv": str(raw_csv),
        "raw_rows": int(len(t_ms)),
        "row_start": int(row_start),
        "row_end": int(row_end),
        "n_rows": n_rows,
        "valid_slots": valid,
        "n_missing_slots": int(120 - valid),
        "checks": checks,
    }
    return xw, info


def run_inference(run_config, txt_path, *, data_csv=None, device: str = "cpu",
                  checkpoint=None, root: Path = PROJECT_ROOT) -> dict:
    """执行单窗推理，返回可直接 JSON 序列化的结果字典。"""
    t0 = time.time()
    import torch

    try:
        entry = registry.describe_checkpoint(run_config, root)
    except registry.RegistryError as exc:
        raise InferError("load_model", str(exc))

    if not entry["supported"]:
        raise InferError("load_model", "该 checkpoint 不可用：" + "；".join(entry["warnings"] or ["不支持"]))
    ckpt_path = Path(checkpoint) if checkpoint else Path(entry["checkpoint"])
    if not ckpt_path.is_file():
        raise InferError("load_model", "checkpoint 不存在：%s" % ckpt_path)

    try:
        txt_meta = registry.load_txt_meta(txt_path, root)
    except registry.RegistryError as exc:
        raise InferError("read_txt", str(exc))
    txt_fields = txt_meta["fields"]
    try:
        raw_csv = registry.media_path_for_txt(txt_meta, override=data_csv, root=root)
    except registry.MediaResolutionError as exc:
        detail = ""
        if exc.candidates:
            detail = "\n候选：\n" + "\n".join("  - %s" % c["path"] for c in exc.candidates)
        raise InferError("resolve_csv", str(exc) + detail)
    xw, win_info = _read_window(txt_meta, raw_csv)

    if entry.get("deployed"):
        # 部署包槽位：DL 的 stats.json / ML 的 prep.json['stats'] 由适配器统一读取
        from . import deployed
        try:
            mean, std, gravity_win = deployed.stats_for(entry)
        except Exception as exc:
            raise InferError("load_model", "部署槽位归一化统计量读取失败：%s" % exc)
    else:
        stats = _load_json(entry["stats_path"]) if entry["stats_path"] else {}
        try:
            mean = np.asarray(stats["mean"], np.float32)
            std = np.asarray(stats["std"], np.float32)
        except Exception:
            raise InferError("load_model", "stats.json 缺 mean/std：%s" % entry["stats_path"])
        gravity_win = int(stats.get("gravity_win") or GRAVITY_WIN)
    x = load_model_input(xw, in_ch=int(entry["in_ch"]), mean=mean, std=std,
                         gravity_win=gravity_win)

    num_classes = int(entry["num_classes"])
    label_names = list(entry.get("label_names") or TARGET_LABEL_SETS.get(entry["label_set"], []))
    if len(label_names) != num_classes:
        raise InferError("forward", "label_names(%d) 与 num_classes(%d) 不一致"
                         % (len(label_names), num_classes))

    if entry.get("deployed"):
        from . import deployed
        try:
            predict, dev_warnings, dev = deployed.build_predictor(entry, ckpt_path, device)
        except Exception as exc:
            raise InferError("load_model", "加载部署权重失败（%s）：%s"
                             % (ckpt_path.name, exc))
    else:
        dev, dev_warnings = _resolve_device(device)
        run_cfg = _load_json(entry["run_config"])
        mode_cfg = registry._mode_cfg(run_cfg)
        try:
            model = build_downstream_model(mode_cfg, "baseline6", num_classes=num_classes)
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.to(dev).eval()
        except Exception as exc:
            raise InferError(
                "load_model",
                "加载模型失败（config 与 checkpoint 不匹配？%s）：%s" % (ckpt_path.name, exc))

        def predict(_x):
            with torch.no_grad():
                logits = model(torch.from_numpy(_x[None].astype(np.float32)).to(dev))["logits"]
                return torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

    try:
        probs = predict(x)
    except Exception as exc:
        raise InferError("forward", "前向失败：%s" % exc)

    order = np.argsort(-probs)
    topk = [{"label": label_names[int(i)], "p": float(probs[int(i)])} for i in order]
    pred_index = int(order[0])
    gt = _gt_labels(txt_fields, entry["label_set"])

    warnings = list(entry.get("warnings") or []) + dev_warnings
    checks = win_info["checks"]
    if not checks["n_rows_ok"]:
        warnings.append("txt n_rows=%s 与行号区间长度不一致，窗口可能错位" % win_info["n_rows"])
    if not checks["slots_ok"]:
        warnings.append("重建有效槽 %d ≠ txt n_rows=%s" % (win_info["valid_slots"], win_info["n_rows"]))
    if checks["first_offset_ms"] is not None and not (0 <= checks["first_offset_ms"] < 1000):
        warnings.append("首点相对 t_start 偏移 %d ms（不在 0–1000ms）" % checks["first_offset_ms"])
    status = registry.fold_video_status(entry, txt_meta.get("video_name", ""))
    if status == "unseen":
        warnings.append("该视频未出现在此 checkpoint 的训练/验证划分中（域外，结果仅供参考）")
    elif status == "unknown" and not (entry["legacy"] or entry.get("deployed")):
        warnings.append("checkpoint 未记录视频划分（单跑/旧产物）")
    if entry["in_ch"] == 10:
        warnings.append("v4/v5 历史口径（10 通道含 valid），与 v6 的 9 通道不可直接比较")
    if txt_meta.get("has_label", 1) == 0:
        warnings.append("该窗无人工标签（has_label=0）")

    return {
        "ok": True,
        "run": {
            "run": entry["run"],
            "variant": entry["variant"],
            "fold": entry["fold"],
            "mode": entry["mode"],
            "arch": entry["arch"],
            "in_ch": entry["in_ch"],
            "label_set": entry["label_set"],
            "num_classes": num_classes,
            "label_names": label_names,
            "freeze_encoder": entry["freeze_encoder"],
            "run_config": entry["run_config"],
            "checkpoint": str(ckpt_path),
            "stats_path": entry["stats_path"],
            "data_dir": entry["data_dir"],
            "dataset": entry["dataset"],
            "best_epoch": entry["best_epoch"],
            "test_video": entry["test_video"],
            "test_support": entry["test_support"],
            "test_fixed_f1": entry["test_fixed_f1"],
            "trained_at": entry["trained_at"],
        },
        "txt": {
            "path": txt_meta["path"],
            "win_id": txt_meta["win_id"],
            "video_name": txt_meta["video_name"],
            "t_start": txt_fields.get("t_start", ""),
            "t_end": txt_fields.get("t_end", ""),
            "quality": txt_meta["quality"],
            "mode": txt_meta["mode"],
            "has_label": txt_meta["has_label"],
            "partial": registry._to_int(txt_fields.get("partial"), 0),
            "has_boundary": registry._to_int(txt_fields.get("has_boundary"), 0),
            "boundary_class": registry._to_int(txt_fields.get("boundary_class"), None),
            "project_dir": txt_meta["project_dir"],
            "video_status": status,
            **gt,
        },
        "window": win_info,
        "prediction": {
            "label": label_names[pred_index],
            "index": pred_index,
            "confidence": float(probs[pred_index]),
            "probs": [{"label": label_names[i], "p": float(probs[i])}
                      for i in range(num_classes)],
            "topk": topk[: min(5, num_classes)],
        },
        "warnings": warnings,
        "env": {
            "python": os.sys.executable,
            "torch": torch.__version__,
            "device": str(dev),
            "elapsed_s": round(time.time() - t0, 2),
        },
    }


def main(argv=None) -> int:
    """CLI 入口（由 downstream/cli.py 的 infer 子命令调用）。"""
    import argparse
    ap = argparse.ArgumentParser(prog="night_imu.downstream infer")
    ap.add_argument("--run-config", required=True, help="下游 fold/单跑的 config.json")
    ap.add_argument("--txt", required=True, help="labels_txt/win_XXXXXX.txt")
    ap.add_argument("--data-csv", default=None, help="手动指定原始会话表（可覆盖 index_meta）")
    ap.add_argument("--checkpoint", default=None, help="手动指定 best.pt（默认同目录）")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    ap.add_argument("--out", default=None, help="结果 JSON 输出路径；同时打印到 stdout")
    args = ap.parse_args(argv)
    device = "cpu" if args.device == "auto" else args.device
    try:
        result = run_inference(args.run_config, args.txt, data_csv=args.data_csv,
                               device=device, checkpoint=args.checkpoint)
        code = 0
    except InferError as exc:
        result = {"ok": False, "stage": exc.stage, "error": str(exc)}
        code = 1
    except Exception as exc:                       # 兜底：不吞 traceback 到 stderr
        import traceback
        result = {"ok": False, "stage": "unexpected", "error": str(exc),
                  "detail": traceback.format_exc()}
        code = 2
    text = json.dumps(result, ensure_ascii=False)
    if args.out:
        try:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception as exc:
            print(json.dumps({"ok": False, "stage": "write_out", "error": str(exc)},
                             ensure_ascii=False))
            return 2
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
