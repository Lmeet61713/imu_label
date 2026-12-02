# -*- coding: utf-8 -*-
"""部署包权重（``dist/<pkg>/weights/``）接入 ④ 页的发现与推理适配。

背景：④ 页模型下拉由 ``registry.discover_models()`` 提供，它只扫
``posttrain/runs`` 与 ``artifacts/downstream_runs``，所以 ``dist/`` 下导出的
5 个「最终交付」槽位（dl_4class / dl_5class / dl_5class_r0 / ml_4class /
ml_5class）一直不会出现。本模块把它们补成与训练折同结构的 entry，并提供
DL（best.pt）与 ML（random_forest.joblib）两条推理分支。

约束：
- GUI 进程（无 torch）会通过 registry 调用本模块的「发现」部分，
  因此**顶层只依赖标准库**；torch / joblib / numpy 全部在推理函数内导入。
- 不修改 ``dist/`` 下任何文件，全程只读。
- 输入契约与 ④ 页一致：120×6 物理量窗口 → 9 通道归一化输入 (120, 9)。
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DL_WEIGHT = "best.pt"
ML_WEIGHT = "random_forest.joblib"


def _load_json(path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _mtime(path) -> float:
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return 0.0


def _fmt_ts(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else ""


# --------------------------------------------------------------- 发现 / 描述
def make_entry(weights_dir, key: str, slot: dict, reg: dict,
               root=PROJECT_ROOT) -> dict | None:
    """把 registry.json 的一个槽位转成 ④ 页可用的 checkpoint entry。"""
    weights_dir = Path(weights_dir)
    slot_dir = weights_dir / str(slot.get("dir") or key)
    kind = str(slot.get("kind") or "").lower()
    label_names = [str(x) for x in (slot.get("label_names") or [])]
    try:
        num_classes = int(slot.get("num_classes") or len(label_names) or 5)
    except (TypeError, ValueError):
        return None
    label_set = str(slot.get("label_set") or "all10")
    if not label_names or len(label_names) != num_classes:
        return None

    manifest = _load_json(slot_dir / "manifest.json")
    metrics = manifest.get("test_metrics") or {}
    warnings: list[str] = []
    mode_cfg: dict = {}

    if kind == "dl":
        cfg_path = slot_dir / "config.json"
        ckpt = slot_dir / DL_WEIGHT
        stats_path = slot_dir / "stats.json"
        if not (cfg_path.is_file() and ckpt.is_file() and stats_path.is_file()):
            return None
        cfg = _load_json(cfg_path)
        mode_cfg = dict(cfg.get("mode_cfg") or {})
        mode = str(cfg.get("mode") or "baseline6")
        arch = str(mode_cfg.get("encoder") or "")
        try:
            in_ch = int(mode_cfg.get("in_ch") or 9)
        except (TypeError, ValueError):
            in_ch = 9
        nested = cfg.get("config") if isinstance(cfg.get("config"), dict) else {}
        data_dir = str(nested.get("data_dir") or "")
        video_split = cfg.get("video_split") if isinstance(cfg.get("video_split"), dict) else {}
        freeze = bool(mode_cfg.get("freeze_encoder", False))
        encoder_ckpt = str(mode_cfg.get("encoder_ckpt") or "")
        warnings.append("部署包导出权重（源 run：%s）"
                        % (manifest.get("source_run") or key))
        run_config = cfg_path
    elif kind == "ml":
        prep = _load_json(slot_dir / "prep.json")
        cfg_path = slot_dir / "manifest.json"       # ML 没有 config.json
        ckpt = slot_dir / ML_WEIGHT
        stats_path = slot_dir / "prep.json"
        if not (prep and ckpt.is_file() and cfg_path.is_file()):
            return None
        mode = "ml"
        arch = "random_forest"
        in_ch = 9                                   # 先装成 120×9，再提 81 维特征
        data_dir = ""
        video_split = {}
        freeze = False
        encoder_ckpt = ""
        warnings.append("随机森林（81 维统计+频谱特征），CPU 推理；与 DL 模型不同口径")
        run_config = cfg_path
    else:
        return None

    ts = _mtime(ckpt)
    pkg = weights_dir.parent.name
    eid = "deployed|%s|%s" % (pkg, key)
    short_pkg = pkg.replace("night_imu_pose_infer_", "")
    return {
        "id": eid,
        "family_id": eid,
        "family_label": "★ 部署权重 %s · %s" % (short_pkg, key),
        "run": pkg,
        "variant": key,
        "fold": "",
        "mode": mode,
        "arch": arch,
        "in_ch": in_ch,
        "label_set": label_set,
        "num_classes": num_classes,
        "label_names": label_names,
        "freeze_encoder": freeze,
        "encoder_ckpt": encoder_ckpt,
        "run_config": str(run_config),
        "checkpoint": str(ckpt),
        "stats_path": str(stats_path),
        "data_dir": data_dir,
        "dataset": "部署 %s" % str(reg.get("created_at") or "")[:10],
        "test_video": "",
        "test_support": int(metrics.get("n_test") or 0),
        "test_fixed_f1": (float(metrics["macro_f1"])
                          if metrics.get("macro_f1") is not None else None),
        "best_epoch": None,
        "video_split": dict(video_split),
        "trained_at": str(manifest.get("created_at") or _fmt_ts(ts)),
        "trained_ts": ts,
        "legacy": False,
        "supported": True,
        "warnings": warnings,
        # ---- 部署专用字段（推理链据此分流）----
        "deployed": True,
        "kind": kind,
        "slot_key": key,
        "slot_dir": str(slot_dir),
        "weights_dir": str(weights_dir),
        "dist_root": str(weights_dir.parent),
        "description": str(slot.get("description") or ""),
        "mode_cfg": mode_cfg,
    }


def discover(root=PROJECT_ROOT) -> list[dict]:
    """扫描 ``dist/*/weights/registry.json`` 下的全部槽位。"""
    root = Path(root)
    out: list[dict] = []
    for reg_path in sorted(root.glob("dist/*/weights/registry.json")):
        reg = _load_json(reg_path)
        for key, slot in (reg.get("slots") or {}).items():
            if not isinstance(slot, dict):
                continue
            entry = make_entry(reg_path.parent, str(key), slot, reg, root)
            if entry is not None:
                out.append(entry)
    return out


def describe(config_path, root=PROJECT_ROOT) -> dict | None:
    """config 路径属于某个部署槽位目录时，返回该槽位的 entry。

    单窗/批量推理链会把 ``--run-config`` 传进 ``describe_checkpoint()``；
    DL 槽位传 ``config.json``，ML 槽位传 ``manifest.json``。
    """
    p = Path(config_path)
    slot_dir = p.parent
    weights_dir = slot_dir.parent
    reg_path = weights_dir / "registry.json"
    if not reg_path.is_file():
        return None
    reg = _load_json(reg_path)
    for key, slot in (reg.get("slots") or {}).items():
        if not isinstance(slot, dict):
            continue
        if str(slot.get("dir") or key) == slot_dir.name:
            return make_entry(weights_dir, str(key), slot, reg, root)
    return None


# --------------------------------------------------------------- 归一化参数
def stats_for(entry: dict) -> tuple:
    """返回 (mean, std, gravity_win)：DL 读 stats.json，ML 读 prep.json['stats']。"""
    import numpy as np

    slot_dir = Path(entry["slot_dir"])
    if entry.get("kind") == "ml":
        st = (_load_json(slot_dir / "prep.json") or {}).get("stats") or {}
    else:
        st = _load_json(slot_dir / "stats.json")
    if not st or "mean" not in st or "std" not in st:
        raise ValueError("部署槽位缺归一化统计量：%s" % slot_dir)
    mean = np.asarray(st["mean"], np.float32)
    std = np.asarray(st["std"], np.float32)
    try:
        gravity_win = int(st.get("gravity_win") or 61)
    except (TypeError, ValueError):
        gravity_win = 61
    return mean, std, gravity_win


# --------------------------------------------------------------- ML 特征
def _feats_module(dist_root):
    """优先复用部署包自带的 features_ml.py，保证与训练侧逐式一致。"""
    path = Path(dist_root) / "features_ml.py"
    if not path.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location(
            "_night_imu_deployed_features_ml", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "feats_from_x9") and hasattr(mod, "prep_apply"):
            return mod
    except Exception:
        pass
    return None


def _feats_fallback(x9):
    """部署包缺 features_ml.py 时的内置等价实现（81 维）。"""
    import numpy as np
    import torch

    t = torch.from_numpy(np.ascontiguousarray(np.asarray(x9, np.float32))).float()
    if t.dim() == 2:
        t = t[None]
    mu, sd = t.mean(1), t.std(1)
    mn, mx = t.amin(1), t.amax(1)
    mad = (t[:, 1:] - t[:, :-1]).abs().mean(1)
    rms = t.pow(2).mean(1).sqrt()
    spec = torch.fft.rfft(t - mu.unsqueeze(1), dim=1).abs()[:, 1:]
    dom = spec.argmax(1).float()
    total = spec.sum(1).clamp_min(1e-6)
    centroid = (spec * torch.arange(1, spec.shape[1] + 1).view(1, -1, 1)
                ).sum(1) / total
    top5 = spec.topk(min(5, spec.shape[1]), dim=1).values.sum(1) / total
    return torch.cat([mu, sd, mn, mx, mad, rms, dom, centroid, top5], 1)[0] \
        .cpu().numpy().astype(np.float32)


def _prep_apply_fallback(feats, median, scaler_mean, scaler_scale):
    import numpy as np

    f = np.asarray(feats, np.float64)
    out = np.where(np.isfinite(f), f, np.asarray(median, np.float64))
    return (out - np.asarray(scaler_mean, np.float64)) \
        / np.asarray(scaler_scale, np.float64)


# --------------------------------------------------------------- 推理器
def build_predictor(entry: dict, ckpt_path=None, device: str = "cpu"):
    """返回 ``(predict_fn, dev_warnings, dev_label)``。

    ``predict_fn(x9)`` 接收 ④ 页装配好的 (120, 9) 归一化输入，返回
    长度 = num_classes 的概率向量（顺序与 ``label_names`` 一致）。
    """
    import numpy as np

    ckpt = Path(ckpt_path) if ckpt_path else Path(entry["checkpoint"])
    num_classes = int(entry["num_classes"])
    kind = entry.get("kind")

    if kind == "dl":
        import torch
        from .model import build_downstream_model

        requested = str(device or "cpu")
        dev = torch.device(requested)
        warn: list[str] = []
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
            warn.append("CUDA 不可用，已退回 CPU")
        model = build_downstream_model(dict(entry.get("mode_cfg") or {}),
                                       "baseline6", num_classes=num_classes)
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.to(dev).eval()

        def predict(x9):
            xt = torch.from_numpy(
                np.ascontiguousarray(np.asarray(x9, np.float32)))[None].to(dev)
            with torch.no_grad():
                logits = model(xt)["logits"]
                p = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
            return np.asarray(p, np.float64)

        return predict, warn, str(dev)

    if kind == "ml":
        import joblib

        slot_dir = Path(entry["slot_dir"])
        prep = _load_json(slot_dir / "prep.json")
        clf = joblib.load(ckpt)
        classes = np.asarray(getattr(clf, "classes_", []), np.int64)
        median = prep.get("median")
        scaler_mean = prep.get("scaler_mean")
        scaler_scale = prep.get("scaler_scale")
        mod = _feats_module(entry.get("dist_root"))
        warn = ["随机森林在 CPU 上推理"]
        if str(device or "cpu").startswith("cuda"):
            warn.append("ML 槽位忽略 CUDA 设置（sklearn 不支持 GPU）")

        def predict(x9):
            feats = (mod.feats_from_x9(x9) if mod else _feats_fallback(x9))
            z = (mod.prep_apply(feats, median, scaler_mean, scaler_scale) if mod
                 else _prep_apply_fallback(feats, median, scaler_mean,
                                          scaler_scale))
            proba = np.asarray(
                clf.predict_proba(np.asarray(z, np.float64)[None])[0], np.float64)
            probs = np.zeros(num_classes, np.float64)
            for c, p in zip(classes, proba):
                if 0 <= int(c) < num_classes:
                    probs[int(c)] = p
            total = float(probs.sum()) or 1.0
            return probs / total

        return predict, warn, "cpu"

    raise ValueError("未知部署槽位类型：%s" % kind)
