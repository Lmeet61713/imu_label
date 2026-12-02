# -*- coding: utf-8 -*-
"""模型产物发现：④ 推理 checkpoint 列表 与 ⑤ 训练日志（只读扫描，不依赖 torch）。

约定（代码只读发现，不复制/不改写任何权重或数据；详见 tools/滑窗标注/README.md）：

- 预训练：``artifacts/pretrain/<run>/{config.json,best.json,encoder.pt,model.pt}``
- 下游折：``posttrain/runs/<run>/<variant>/<fold>/<mode>/{config.json,best.pt,best.json,test.json}``
  以及父级 ``posttrain/runs/<run>/<variant>/<fold>/fold.json``
- 下游单跑：``posttrain/runs/<run>/<variant>/<mode>/{config.json,best.pt,test.json,...}``（无 fold.json）
- CV 汇总：``posttrain/runs/<run>/<variant>/cv_summary.json``
- 旧产物：``artifacts/downstream_runs/<mode>/{config.json,best.pt,test.json}``
- 传统机器学习（未来约定）：``artifacts/ml/<run>/metrics.json``（当前无记录）

本模块只使用标准库（`labels` 惰性 import），GUI 进程（PySide6，无 torch）可以安全 import。
路径规则：JSON 里的绝对路径直接用；相对路径按项目根解析。
"""
from __future__ import annotations

import calendar
import csv
import json
import os
import re
import statistics
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

FOLD_RE = re.compile(r"^\d{4}$")
# 仅用于提示的“内置已知架构”。**不用于过滤**：只要下游 config 里有 checkpoint，
# ④ 页就会列出来——真正的支持性由 DL2027 侧当前代码在推理时判定（架构更新后自动生效）。
KNOWN_ENCODERS = ("tcn", "cnn", "tcn_tf", "cnn_tf", "tcn_cbam", "bigru")
SUPPORTED_MODES = ("baseline6",)
MODEL_KIND = "model"       # ④ 可推理
SMOKE_PREFIXES = ("_smoke",)

# ⑤ 页展示用的训练类型
TRAINING_MODE_LABELS = {
    "pretrain_only": "仅预训练",
    "pretrain_finetune": "预训练→下游微调",
    "pretrain_freeze": "冻结 encoder 微调",
    "from_scratch": "从零训练（scratch）",
    "ml": "机器学习",
    "unknown": "未知",
}


class RegistryError(Exception):
    """发现/解析失败（页面直接展示 message）。"""


class MediaResolutionError(RegistryError):
    """txt 对应原表无法唯一确定；candidates 供页面让用户选择。"""

    def __init__(self, message: str, candidates: list[dict] | None = None):
        super().__init__(message)
        self.candidates = list(candidates or [])


# ------------------------------------------------------------------ 基础工具
def _load_json(path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _mtime(path) -> float:
    try:
        return float(os.path.getmtime(path))
    except OSError:
        return 0.0


def _fmt_ts(ts: float) -> str:
    if not ts:
        return ""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def resolve_path(value, root: Path = PROJECT_ROOT) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else (Path(root) / p)


def _file_mtime(*candidates) -> tuple[float, str]:
    best, best_path = 0.0, ""
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        ts = _mtime(p)
        if ts > best:
            best, best_path = ts, str(p)
    return best, best_path


def label_names_for(label_set: str | None) -> list[str]:
    """label_set → 展示用类名；未知集合回退 all10。"""
    try:
        from ..labels import LABELS, TARGET_LABEL_SETS
        if label_set and label_set in TARGET_LABEL_SETS:
            return list(TARGET_LABEL_SETS[label_set])
        return list(LABELS)
    except Exception:
        return []


def classify_training_mode(cfg: dict, kind: str) -> str:
    """训练类型：仅预训练 / 预训练→微调 / 冻结微调 / 从零 / 机器学习。"""
    if kind == "pretrain":
        return "pretrain_only"
    if kind == "ml":
        return "ml"
    mode_cfg = _mode_cfg(cfg)
    ckpt = mode_cfg.get("encoder_ckpt")
    if ckpt and str(ckpt).strip():
        if bool(mode_cfg.get("freeze_encoder", False)):
            return "pretrain_freeze"
        return "pretrain_finetune"
    return "from_scratch"


# ------------------------------------------------------------------ 配置解析
def _mode_cfg(run_cfg: dict) -> dict:
    m = run_cfg.get("mode_cfg")
    if isinstance(m, dict):
        return m
    mode = str(run_cfg.get("mode") or "baseline6")
    return ((run_cfg.get("config") or {}).get("modes") or {}).get(mode) or {}


def _nested(run_cfg: dict) -> dict:
    nested = run_cfg.get("config")
    return nested if isinstance(nested, dict) else {}


def _label_set(run_cfg: dict) -> str:
    ls = run_cfg.get("label_set")
    if not ls:
        ls = (_nested(run_cfg).get("downstream") or {}).get("label_set")
    return str(ls or "all10")


def _num_classes(run_cfg: dict, label_set: str) -> int:
    nc = run_cfg.get("num_classes")
    if isinstance(nc, (int, float)) and int(nc) > 0:
        return int(nc)
    try:
        from ..labels import TARGET_LABEL_SETS
        if label_set in TARGET_LABEL_SETS:
            return len(TARGET_LABEL_SETS[label_set])
    except Exception:
        pass
    return 10


def resolve_stats_path(run_cfg: dict, root: Path = PROJECT_ROOT) -> Path | None:
    """模型归一化统计量：nested.stats_path → 顶层 → <data_dir>/stats.json。"""
    nested = _nested(run_cfg)
    for cand in (nested.get("stats_path"), run_cfg.get("stats_path")):
        if cand:
            p = resolve_path(cand, root)
            if p.is_file():
                return p
    data_dir = nested.get("data_dir")
    if data_dir:
        p = resolve_path(data_dir, root) / "stats.json"
        if p.is_file():
            return p
    return None


def _dataset_label(run_cfg: dict) -> str:
    nested = _nested(run_cfg)
    dd = str(nested.get("data_dir") or nested.get("annot_dir") or run_cfg.get("data_dir") or "")
    if "downstream_combined" in dd:
        return "11/05+11/21 合并"
    if "downstream_1121" in dd:
        return "11/21"
    if "frozen_v6" in dd:
        return "v6（11/05）"
    if "frozen_v5" in dd:
        return "v5（11/05）"
    if "frozen" in dd:
        return "v4（11/05）"
    if "downstream_v1" in dd:
        return "v1（11/05）"
    return Path(dd).name if dd else "未知"


def _support_from_test(test: dict | None) -> int:
    if not isinstance(test, dict) or not test:
        return 0
    for key in ("n_samples", "n"):
        if test.get(key) is not None:
            try:
                return int(test[key])
            except Exception:
                pass
    sup = test.get("support")
    if isinstance(sup, (list, tuple)):
        try:
            return int(sum(int(x) for x in sup))
        except Exception:
            pass
    prf = test.get("prf") or {}
    sup = prf.get("support") if isinstance(prf, dict) else None
    if isinstance(sup, (list, tuple)):
        try:
            return int(sum(int(x) for x in sup))
        except Exception:
            pass
    return 0


def fixed_f1_from_test(test: dict | None) -> float | None:
    """固定类别集 macro-F1：优先 macro_f1_fixed，旧产物用 per_class_f1 均值。"""
    if not isinstance(test, dict) or not test:
        return None
    v = test.get("macro_f1_fixed")
    if v is not None:
        try:
            return float(v)
        except Exception:
            pass
    pcf = test.get("per_class_f1") or []
    try:
        vals = [float(x) for x in pcf]
    except Exception:
        return None
    return (sum(vals) / len(vals)) if vals else None


def present_f1_from_test(test: dict | None) -> float | None:
    """present-only macro-F1（旧口径）；空折的 -1.0 视为无效。"""
    if not isinstance(test, dict) or not test:
        return None
    for key in ("macro_f1", "score"):
        v = test.get(key)
        if v is not None:
            try:
                f = float(v)
            except Exception:
                continue
            return f if f >= 0 else None
    return None


def _pooled_micro(summary: dict) -> float | None:
    cm = summary.get("pooled_confusion")
    try:
        if not cm:
            return None
        total = sum(sum(int(x) for x in row) for row in cm)
        diag = sum(int(cm[i][i]) for i in range(len(cm)))
        return (diag / total) if total else None
    except Exception:
        return None


# ------------------------------------------------------------- ④ 模型入口
def _entry_from_config(config_path: Path, root: Path, legacy: bool = False) -> dict | None:
    cfg = _load_json(config_path)
    if not cfg:
        return None
    mode_dir = Path(config_path).parent          # .../<mode>
    mode = mode_dir.name
    mode_cfg = _mode_cfg(cfg)
    if not mode_cfg:
        return None
    ckpt = mode_dir / "best.pt"
    if not ckpt.is_file():
        return None

    # 结构解析（从 config 所在目录向上）：
    #   runs/<run>/<variant>/<fold>/<mode>/config.json  → fold
    #   runs/<run>/<mode>/config.json                   → 单跑
    #   runs/<run>/<variant>/<mode>/config.json         → 单跑（带 variant）
    #   artifacts/downstream_runs/<mode>/config.json    → legacy
    if legacy:
        run, variant, fold = "downstream_runs", mode, None
        fold_json = None
    else:
        grand = mode_dir.parent
        if FOLD_RE.match(grand.name):
            fold = grand.name
            fold_json = grand / "fold.json"
            variant_dir = grand.parent
            run = variant_dir.parent.name
            variant = variant_dir.name
        else:
            fold = None
            fold_json = None
            if grand.parent.name == "runs":
                run = grand.name
                variant = ""
            else:
                run = grand.parent.name
                variant = grand.name

    nested = _nested(cfg)
    arch = str(mode_cfg.get("encoder") or "")
    try:
        in_ch = int(mode_cfg.get("in_ch") or 9)
    except Exception:
        in_ch = 9
    label_set = _label_set(cfg)
    num_classes = _num_classes(cfg, label_set)
    stats_path = resolve_stats_path(cfg, root)

    test_video = None
    test_support = 0
    test_fixed = None
    best_epoch = None
    if fold_json is not None and fold_json.is_file():
        fold_info = _load_json(fold_json) or {}
        test = fold_info.get("test") or {}
        test_video = fold_info.get("test_video")
        test_support = int(fold_info.get("test_support") or _support_from_test(test) or 0)
        test_fixed = fixed_f1_from_test(test)
        best_epoch = fold_info.get("best_epoch")
    test_json = mode_dir / "test.json"
    if test_json.is_file():
        test = _load_json(test_json) or {}
        test_support = test_support or _support_from_test(test)
        test_fixed = test_fixed if test_fixed is not None else fixed_f1_from_test(test)
    best_json = mode_dir / "best.json"
    if best_epoch is None and best_json.is_file():
        best_epoch = (_load_json(best_json) or {}).get("epoch")

    ts, _ts_path = _file_mtime(ckpt, best_json, config_path)
    trained_at = _fmt_ts(ts)

    video_split = cfg.get("video_split") or {}
    warnings: list[str] = []
    if arch and arch not in KNOWN_ENCODERS:
        warnings.append("架构 %s 不在内置已知列表（若训练代码已支持可直接推理，否则会报错）" % arch)
    if mode not in SUPPORTED_MODES:
        warnings.append("仅支持 baseline6 推理（当前 mode=%s）" % mode)
    if stats_path is None:
        warnings.append("找不到模型归一化统计量 stats.json")
    if not label_names_for(label_set):
        warnings.append("未知 label_set：%s" % label_set)
    if in_ch not in (9, 10):
        warnings.append("未知输入通道数 in_ch=%s" % in_ch)
    supported = mode in SUPPORTED_MODES and stats_path is not None

    return {
        "id": "|".join([run, variant or "", fold or "", mode, str(ckpt)]),
        "family_id": "|".join([run, variant or "", mode]),
        "family_label": (run + " / " + variant) if variant else run,
        "run": run,
        "variant": variant or "",
        "fold": fold or "",
        "mode": mode,
        "arch": arch,
        "in_ch": in_ch,
        "label_set": label_set,
        "num_classes": num_classes,
        "label_names": label_names_for(label_set),
        "freeze_encoder": bool(mode_cfg.get("freeze_encoder", False)),
        "encoder_ckpt": mode_cfg.get("encoder_ckpt") or "",
        "run_config": str(config_path),
        "checkpoint": str(ckpt),
        "stats_path": str(stats_path) if stats_path else "",
        "data_dir": str(nested.get("data_dir") or ""),
        "dataset": _dataset_label(cfg),
        "test_video": test_video or "",
        "test_support": test_support,
        "test_fixed_f1": test_fixed,
        "best_epoch": best_epoch,
        "video_split": dict(video_split) if isinstance(video_split, dict) else {},
        "trained_at": trained_at,
        "trained_ts": ts,
        "legacy": bool(legacy),
        "supported": supported,
        "warnings": warnings,
    }


def discover_models(root: Path = PROJECT_ROOT) -> list[dict]:
    """扫描所有带 ``best.pt`` 的下游 checkpoint（CV 折 + 单跑 + legacy）。"""
    root = Path(root)
    configs: list[tuple[Path, bool]] = []
    for p in root.glob("posttrain/runs/**/config.json"):
        try:
            rel = p.relative_to(root / "posttrain" / "runs")
        except ValueError:
            continue
        parts = rel.parts
        if len(parts) < 2 or parts[-2] not in ("baseline6", "split_lr"):
            continue
        configs.append((p, False))
    for p in root.glob("artifacts/downstream_runs/*/config.json"):
        configs.append((p, True))

    entries: list[dict] = []
    seen: set[str] = set()
    for config_path, legacy in configs:
        entry = _entry_from_config(config_path, root, legacy=legacy)
        if entry is None:
            continue
        if entry["id"] in seen:
            continue
        seen.add(entry["id"])
        entries.append(entry)
    entries.sort(key=lambda e: (not e["supported"], e["family_label"], e["fold"]))
    # 部署包导出的最终交付权重（dist/*/weights/registry.json）不在上面两条扫描路径里，
    # 这里补进 ④ 页下拉；用 try 包住，部署包缺失/损坏不影响原有 checkpoint。
    try:
        from . import deployed
        seen_ids = {e["id"] for e in entries}
        for dep_entry in deployed.discover(root):
            if dep_entry["id"] not in seen_ids:
                entries.append(dep_entry)
                seen_ids.add(dep_entry["id"])
    except Exception:
        pass
    return entries


def describe_checkpoint(config_path, root: Path = PROJECT_ROOT) -> dict:
    """解析单个下游 config.json → ④ 页可用的 checkpoint 描述（找不到 best.pt 抛错）。"""
    # 部署槽位：DL 传 config.json、ML 传 manifest.json；目录名不是 baseline6，
    # 不能走 _entry_from_config 的「目录名即 mode」推断。
    from . import deployed
    dep_entry = deployed.describe(config_path, root)
    if dep_entry is not None:
        return dep_entry
    entry = _entry_from_config(Path(config_path), Path(root))
    if entry is None:
        raise RegistryError("不是可用的下游 checkpoint 配置（缺 best.pt 或 config）：%s" % config_path)
    return entry


def group_models(entries: list[dict]) -> list[dict]:
    """按 family 聚合，供页面下拉框使用。"""
    groups: dict[str, dict] = {}
    for e in entries:
        g = groups.setdefault(e["family_id"], {
            "family_id": e["family_id"],
            "family_label": e["family_label"],
            "arch": e["arch"],
            "in_ch": e["in_ch"],
            "label_set": e["label_set"],
            "num_classes": e["num_classes"],
            "dataset": e["dataset"],
            "training_mode": "pretrain_finetune" if e.get("encoder_ckpt") else "from_scratch",
            "supported": e["supported"],
            "entries": [],
        })
        g["entries"].append(e)
        g["supported"] = g["supported"] or e["supported"]
    out = list(groups.values())
    out.sort(key=lambda g: (not g["supported"], g["family_label"]))
    return out


def fold_video_status(entry: dict, video_name: str) -> str:
    """该 txt 视频在这折里的身份：honest=留出 test；seen=参与 train/val；unseen=未见过；unknown。"""
    if not video_name:
        return "unknown"
    mapping = entry.get("video_split") or {}
    if not mapping:
        return "unknown"
    split = mapping.get(video_name)
    if split is None:
        return "unseen"
    return "honest" if str(split) == "test" else "seen"


def default_entry_for_video(entries: list[dict], video_name: str) -> dict | None:
    """给某个视频挑默认 checkpoint：优先"该视频是 test"的折，其次同 family 的其它折。"""
    if not entries:
        return None
    honest = [e for e in entries if fold_video_status(e, video_name) == "honest" and e["supported"]]
    if honest:
        return honest[0]
    supported = [e for e in entries if e["supported"]]
    return supported[0] if supported else entries[0]


# ------------------------------------------------------------- ⑤ 训练日志
def _history_base(kind: str, name: str) -> dict:
    return {
        "id": "%s:%s" % (kind, name),
        "kind": kind,
        "run": name,
        "variant": "",
        "fold": "",
        "title": name,
        "arch": "",
        "in_ch": None,
        "label_set": "",
        "num_classes": None,
        "dataset": "",
        "training_mode": "unknown",
        "training_mode_label": TRAINING_MODE_LABELS["unknown"],
        "epochs": None,
        "best_epoch": None,
        "folds": None,
        "real_folds": None,
        "metrics": {},
        "raw_metrics": {},
        "fold_details": [],
        "metric_notes": [],
        "warnings": [],
        "paths": {},
        "timestamp": 0.0,
        "timestamp_text": "",
        "smoke": False,
    }


def _pretrain_history(run_dir: Path, root: Path) -> dict | None:
    cfg_path = run_dir / "config.json"
    best_path = run_dir / "best.json"
    if not (cfg_path.is_file() and best_path.is_file()):
        return None
    cfg = _load_json(cfg_path) or {}
    best = _load_json(best_path) or {}
    model = cfg.get("model") or {}
    pre = cfg.get("pretrain") or {}
    per = [float(x) for x in (best.get("per_channel_r2") or [])]
    hist = _history_base("pretrain", run_dir.name)
    data_out = str((cfg.get("data") or {}).get("out_dir") or "")
    hist.update({
        "title": run_dir.name,
        "arch": str(model.get("encoder") or ""),
        "in_ch": model.get("in_ch"),
        "dataset": Path(data_out).name if data_out else Path(str(cfg.get("out_dir") or "")).name,
        "training_mode": "pretrain_only",
        "training_mode_label": TRAINING_MODE_LABELS["pretrain_only"],
        "epochs": pre.get("epochs"),
        "best_epoch": best.get("epoch"),
        "metrics": {
            "r2": best.get("r2"),
            "macro_r2": (sum(per) / len(per)) if per else None,
            "masked_mse": best.get("masked_mse"),
            "gravity_mse": best.get("gravity_mse"),
            "hf_mse": best.get("hf_mse"),
        },
        "raw_metrics": {k: best.get(k) for k in ("r2", "masked_mse", "gravity_mse", "hf_mse", "n_positions")},
        "paths": {"config": str(cfg_path), "best": str(best_path),
                  "encoder": str(run_dir / "encoder.pt"), "model": str(run_dir / "model.pt"),
                  "report": str(run_dir / "report.html")},
    })
    if not hist["arch"]:
        hist["warnings"].append("旧 config 未记录 encoder")
        hist["metric_notes"].append("该 run 的 config 无 model.encoder 字段")
    ts, ts_path = _file_mtime(best_path, run_dir / "encoder.pt", cfg_path)
    hist["timestamp"], hist["timestamp_text"] = ts, _fmt_ts(ts)
    epochs = hist["epochs"]
    hist["smoke"] = run_dir.name.startswith(SMOKE_PREFIXES) or (isinstance(epochs, (int, float)) and epochs <= 1)
    if hist["smoke"]:
        hist["warnings"].append("冒烟 run（epoch≤1），默认隐藏")
    return hist


def _downstream_history_from_cv(cv_path: Path, root: Path) -> dict | None:
    summary = _load_json(cv_path)
    if not summary:
        return None
    variant_dir = cv_path.parent
    run = variant_dir.parent.name
    variant = variant_dir.name
    folds = summary.get("folds") or []
    fixed_vals: list[float] = []
    sups: list[int] = []
    present_vals: list[float] = []
    fold_rows: list[dict] = []
    empty = 0
    for f in folds:
        test = f.get("test") or {}
        sup = int(f.get("test_support") or _support_from_test(test) or 0)
        fixed = fixed_f1_from_test(test)
        present = present_f1_from_test(test)
        fold_rows.append({
            "fold": f.get("fold"),
            "test_video": f.get("test_video") or f.get("test_short") or "",
            "support": sup,
            "fixed": fixed,
            "present_only": present,
        })
        if sup <= 0 or fixed is None:
            empty += 1
            continue
        fixed_vals.append(fixed)
        sups.append(sup)
        if present is not None:
            present_vals.append(present)
    fixed_mean = (sum(fixed_vals) / len(fixed_vals)) if fixed_vals else None
    fixed_std = (statistics.pstdev(fixed_vals)) if len(fixed_vals) > 1 else (0.0 if fixed_vals else None)
    fixed_weighted = (sum(f * s for f, s in zip(fixed_vals, sups)) / sum(sups)) if sups else None
    present_mean = (sum(present_vals) / len(present_vals)) if present_vals and empty == 0 else None
    has_fixed_field = any(
        isinstance(f.get("test"), dict) and ("macro_f1_fixed" in f["test"]) for f in folds
    )

    first_fold_cfg = next(iter(sorted(variant_dir.glob("*/baseline6/config.json"))), None)
    cfg = _load_json(first_fold_cfg) if first_fold_cfg else None
    cfg = cfg or {}
    mode_cfg = _mode_cfg(cfg)
    hist = _history_base("downstream_cv", run)
    hist.update({
        "title": "%s / %s" % (run, variant),
        "variant": variant,
        "arch": str(mode_cfg.get("encoder") or ""),
        "in_ch": mode_cfg.get("in_ch"),
        "label_set": summary.get("label_set") or _label_set(cfg),
        "num_classes": cfg.get("num_classes"),
        "dataset": _dataset_label(cfg),
        "folds": len(folds),
        "real_folds": len(fixed_vals),
        "metrics": {
            "fixed_mean": fixed_mean,
            "fixed_std": fixed_std,
            "fixed_weighted": fixed_weighted,
            "present_only_mean": present_mean,
            "micro": _pooled_micro(summary),
            "r2": None,
        },
        "raw_metrics": {
            "stored_fixed_weighted": summary.get("fixed_support_weighted_macro_f1"),
            "stored_fixed_mean": summary.get("test_macro_f1_fixed_mean"),
            "stored_present_only_mean": summary.get("test_macro_f1_mean"),
            "stored_total_test_samples": summary.get("total_test_samples"),
        },
        "fold_details": fold_rows,
        "paths": {"summary": str(cv_path), "variant_dir": str(variant_dir),
                  "report": str(variant_dir / "report.html")},
    })
    training_mode = classify_training_mode(cfg, "downstream") if cfg else "unknown"
    hist["training_mode"] = training_mode
    hist["training_mode_label"] = TRAINING_MODE_LABELS.get(training_mode, "未知")
    downstream = ((cfg.get("config") or {}).get("downstream") or {})
    hist["epochs"] = downstream.get("epochs")
    hist["best_epoch"] = median_best_epoch(variant_dir)
    if cfg.get("_config_path"):
        hist["paths"]["source_config"] = str(cfg.get("_config_path"))
    if empty:
        hist["metric_notes"].append("已剔除 %d 个空折（support=0），表中为真实折口径" % empty)
        if present_mean is None:
            hist["metric_notes"].append("present-only 原始均值含空折 -1.0，已隐藏")
    if folds and not has_fixed_field:
        hist["metric_notes"].append("旧 run 无 macro_f1_fixed，已按 per_class_f1 均值重算")
    hist["warnings"].append("单 seed，无置信区间")
    if "combined" in variant:
        hist["warnings"].append("合并 11/05+11/21；11/21 为 11/26 构建快照")
    ts, _ = _file_mtime(*sorted(variant_dir.glob("*/baseline6/best.pt")),
                        cv_path, variant_dir / "report.html")
    hist["timestamp"], hist["timestamp_text"] = ts, _fmt_ts(ts)
    return hist


def median_best_epoch(variant_dir: Path) -> float | None:
    epochs = []
    for fold_json in sorted(variant_dir.glob("*/fold.json")):
        info = _load_json(fold_json) or {}
        ep = info.get("best_epoch")
        if isinstance(ep, (int, float)):
            epochs.append(float(ep))
    if not epochs:
        return None
    return statistics.median(epochs)


def _downstream_history_from_single(config_path: Path, root: Path) -> dict | None:
    cfg = _load_json(config_path)
    if not cfg:
        return None
    mode_dir = config_path.parent
    run_dir = mode_dir.parent
    if run_dir.parent.name != "runs":
        return None                     # CV 折的 config 不在这里处理
    run = run_dir.name
    test = _load_json(mode_dir / "test.json") or {}
    fixed = fixed_f1_from_test(test)
    support = _support_from_test(test)
    mode_cfg = _mode_cfg(cfg)
    hist = _history_base("downstream_single", run)
    training_mode = classify_training_mode(cfg, "downstream")
    hist.update({
        "title": run,
        "arch": str(mode_cfg.get("encoder") or ""),
        "in_ch": mode_cfg.get("in_ch"),
        "label_set": _label_set(cfg),
        "num_classes": _num_classes(cfg, _label_set(cfg)),
        "dataset": _dataset_label(cfg),
        "training_mode": training_mode,
        "training_mode_label": TRAINING_MODE_LABELS.get(training_mode, "未知"),
        "epochs": ((cfg.get("config") or {}).get("downstream") or {}).get("epochs"),
        "metrics": {"fixed_mean": fixed, "fixed_weighted": None, "present_only_mean":
                    present_f1_from_test(test), "micro": test.get("micro_f1"), "r2": None},
        "paths": {"config": str(config_path), "checkpoint": str(mode_dir / "best.pt"),
                  "test": str(mode_dir / "test.json")},
    })
    if fixed is None:
        hist["metric_notes"].append("旧 run 无 fixed 字段，已按 per_class_f1 均值重算")
    hist["warnings"].append("固定 split 单跑（非逐视频 CV）")
    ts, _ = _file_mtime(mode_dir / "best.pt", config_path, mode_dir / "test.json")
    hist["timestamp"], hist["timestamp_text"] = ts, _fmt_ts(ts)
    return hist


def _legacy_history(config_path: Path, root: Path) -> dict | None:
    cfg = _load_json(config_path)
    if not cfg:
        return None
    mode = config_path.parent.name
    test = _load_json(config_path.parent / "test.json") or {}
    fixed = fixed_f1_from_test(test)
    mode_cfg = _mode_cfg(cfg)
    hist = _history_base("legacy_downstream", mode)
    hist.update({
        "title": "downstream_runs / %s" % mode,
        "arch": str(mode_cfg.get("encoder") or ""),
        "in_ch": mode_cfg.get("in_ch"),
        "label_set": _label_set(cfg),
        "num_classes": _num_classes(cfg, _label_set(cfg)),
        "dataset": _dataset_label(cfg),
        "training_mode": classify_training_mode(cfg, "downstream"),
        "metrics": {"fixed_mean": fixed, "fixed_weighted": None,
                    "present_only_mean": present_f1_from_test(test),
                    "micro": test.get("micro_f1"), "r2": None},
        "paths": {"config": str(config_path), "checkpoint": str(config_path.parent / "best.pt")},
    })
    hist["training_mode_label"] = TRAINING_MODE_LABELS.get(hist["training_mode"], "未知")
    hist["warnings"].append("11/20 早期产物（10 类 / 固定 split）")
    ts, _ = _file_mtime(config_path.parent / "best.pt", config_path)
    hist["timestamp"], hist["timestamp_text"] = ts, _fmt_ts(ts)
    return hist


def _ml_history(metrics_path: Path) -> dict | None:
    obj = _load_json(metrics_path)
    if not obj:
        return None
    run = metrics_path.parent.name
    hist = _history_base("ml", run)
    hist.update({
        "title": obj.get("model") or run,
        "arch": str(obj.get("model") or ""),
        "training_mode": "ml",
        "training_mode_label": TRAINING_MODE_LABELS["ml"],
        "metrics": dict(obj.get("metrics") or {}),
        "paths": {"metrics": str(metrics_path)},
        "timestamp_text": str(obj.get("trained_at") or ""),
    })
    ts = _mtime(metrics_path)
    hist["timestamp"] = ts
    hist["timestamp_text"] = hist["timestamp_text"] or _fmt_ts(ts)
    return hist


def discover_histories(root: Path = PROJECT_ROOT) -> list[dict]:
    """扫描全部训练产物，返回归一化日志（按时间倒序）。"""
    root = Path(root)
    records: list[dict] = []
    for run_dir in sorted((root / "artifacts" / "pretrain").glob("*")):
        if run_dir.is_dir():
            rec = _pretrain_history(run_dir, root)
            if rec:
                records.append(rec)
    for cv_path in sorted(root.glob("posttrain/runs/*/*/cv_summary.json")):
        rec = _downstream_history_from_cv(cv_path, root)
        if rec:
            records.append(rec)
    for cfg_path in sorted(root.glob("posttrain/runs/*/baseline6/config.json")):
        rec = _downstream_history_from_single(cfg_path, root)
        if rec:
            records.append(rec)
    for cfg_path in sorted(root.glob("artifacts/downstream_runs/*/config.json")):
        rec = _legacy_history(cfg_path, root)
        if rec:
            records.append(rec)
    for metrics_path in sorted(root.glob("artifacts/ml/*/metrics.json")):
        rec = _ml_history(metrics_path)
        if rec:
            records.append(rec)
    records.sort(key=lambda r: r.get("timestamp") or 0.0, reverse=True)
    return records


# ------------------------------------------------------------- txt 解析/原表
def load_txt_meta(txt_path, root: Path = PROJECT_ROOT) -> dict:
    """解析 labels_txt，并定位它所属的标注工程 / index_meta / 原表候选。"""
    txt_path = Path(txt_path)
    if not txt_path.is_file():
        raise RegistryError("txt 不存在：%s" % txt_path)
    fields: dict[str, str] = {}
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "=" in line:
                k, v = line.split("=", 1)
                fields[k.strip()] = v.strip()

    project_dir = txt_path.parent.parent if txt_path.parent.name == "labels_txt" else txt_path.parent
    index_meta_path = project_dir / "index_meta.json"
    index_meta = _load_json(index_meta_path) or {}
    raw_csv = ""
    data_info = index_meta.get("data") or {}
    if data_info.get("path"):
        p = resolve_path(data_info["path"], root)
        if p.is_file():
            raw_csv = str(p)
    meta = {
        "path": str(txt_path),
        "project_dir": str(project_dir),
        "index_meta": str(index_meta_path) if index_meta_path.is_file() else "",
        "raw_csv": raw_csv,
        "fields": fields,
        "win_id": _to_int(fields.get("win_id")),
        "row_start": _to_int(fields.get("row_start")),
        "row_end": _to_int(fields.get("row_end")),
        "n_rows": _to_int(fields.get("n_rows")),
        "video_name": fields.get("video_name", ""),
        "quality": fields.get("quality", ""),
        "mode": fields.get("mode", ""),
        "has_label": _to_int(fields.get("has_label")) or 0,
        "n_index_rows": _to_int(data_info.get("rows_kept")),
    }
    return meta


def _to_int(value, default=None):
    try:
        return int(float(str(value).strip()))
    except Exception:
        return default


def _txt_nominal_ms(t_start: str) -> int | None:
    """txt 的 CST naive 时间 → epoch ms（会话 CSV 的 t_ms 时基）。"""
    text = str(t_start or "").strip()
    if not text:
        return None
    import datetime as _dt
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            ts = _dt.datetime.strptime(text, fmt)
            break
        except ValueError:
            ts = None
    if ts is None:
        return None
    # 文件里是 CST(UTC+8) 墙钟；t_ms 是 UTC epoch ms
    return int(calendar.timegm(ts.timetuple()) * 1000 + ts.microsecond // 1000 - 8 * 3600 * 1000)


def _scan_csv_t_ms(csv_path: Path, want_row: int) -> tuple[int, int] | None:
    """流式读取原表 t_ms 列：返回 (数据行数, t_ms[want_row])，够用即停。"""
    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
        idx = [h.strip() for h in header].index("t_ms")
    except Exception:
        return None
    count = 0
    t_at = None
    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if count == want_row:
                    t_at = int(float(row[idx]))
                count += 1
                if count > want_row:
                    break
    except Exception:
        return None
    if t_at is None:
        return None
    return count, t_at


def media_candidates_for_txt(txt_meta: dict, root: Path = PROJECT_ROOT) -> list[dict]:
    """txt 所属原表的候选（先同工程 index_meta，再扫描 data/nov 会话表）。"""
    if txt_meta.get("raw_csv"):
        return [{"path": txt_meta["raw_csv"], "source": "index_meta", "offset_ms": None}]
    row_start = txt_meta.get("row_start")
    nominal = _txt_nominal_ms(txt_meta.get("fields", {}).get("t_start", ""))
    if row_start is None or nominal is None:
        return []
    out: list[dict] = []
    for csv_path in sorted(root.glob("data/nov/*/2026*.csv")):
        got = _scan_csv_t_ms(csv_path, int(row_start))
        if not got:
            continue
        rows, t_at = got
        if rows <= int(row_start):
            continue
        off = int(t_at) - int(nominal)
        if abs(off) <= 2000:
            out.append({"path": str(csv_path), "source": "scan", "offset_ms": off})
    return out


def media_path_for_txt(txt_meta: dict, override=None, root: Path = PROJECT_ROOT) -> Path:
    """解析 txt 对应的原表；歧义/缺失时抛 MediaResolutionError（带 candidates）。"""
    if override:
        p = Path(str(override))
        if not p.is_absolute():
            p = Path(root) / p
        if not p.is_file():
            raise MediaResolutionError("指定的原表不存在：%s" % p)
        return p
    candidates = media_candidates_for_txt(txt_meta, root)
    if len(candidates) == 1:
        return Path(candidates[0]["path"])
    if not candidates:
        raise MediaResolutionError(
            "找不到该 txt 对应的原始会话表（同工程无 index_meta / 扫描 data/nov 无匹配）；"
            "请在页面里手动选择原始 CSV。", [])
    raise MediaResolutionError(
        "找到多个可能的原始会话表，请选择：", candidates)
