# -*- coding: utf-8 -*-
"""CV 汇总口径 v2。

v2 相对 v1 的修正（不改动训练/单折指标，只改汇总）：

1. **空 test 折**（support=0，例如五类下 0005）不参与均值/加权/计数；
   v1 用 ``max(1, support)`` 把空折当成 1 个窗、present-only 记 -1.0，
   导致 v6/combined 的 present-only 均值失效、fixed 未加权均值被压低。
2. 新增**多数类基线**（每折用该折训练集出现最多的类全预测，按 fixed 类别集算 macro-F1）。
3. 新增**分域拆解**（11/05 vs 11/21，按 test 视频来源）。
4. 保留 v1 的字段名以兼容 ``report.report_cv``，但数值改为修正口径；
   同时写 ``metric_version=2`` 与 ``metric_notes`` 说明变化。

约定：
- ``macro_f1_fixed``：固定类别集（缺失类 F1=0）；无该字段时用 ``per_class_f1`` 均值回退；
- ``macro_f1``：present-only（只平均 support>0 的类）；空折没有该字段；
- 加权一律按**真实 test 窗数**加权。
"""
from __future__ import annotations

from typing import Any

import numpy as np

METRIC_VERSION = 2
METRIC_NOTES = (
    "v2: empty folds (support=0) excluded from mean/weighted/count; "
    "majority-class baseline added; domain breakdown added; "
    "total_test_samples counts real windows only."
)


# ---------------------------------------------------------------- 单折取值
def fold_fixed(test: dict | None) -> float | None:
    """单折 fixed macro-F1；缺字段时用 per_class_f1 均值回退（与旧 report 一致）。"""
    if not isinstance(test, dict):
        return None
    if "macro_f1_fixed" in test:
        return float(test["macro_f1_fixed"])
    pcf = test.get("per_class_f1") or []
    return float(np.mean(pcf)) if len(pcf) else None


def fold_present(test: dict | None) -> float | None:
    """单折 present-only macro-F1；空折的 {"score": -1.0} 返回 None。"""
    if not isinstance(test, dict):
        return None
    if "macro_f1" in test:
        return float(test["macro_f1"])
    score = test.get("score")
    if score is not None and float(score) >= 0.0:
        return float(score)
    return None


# ---------------------------------------------------------------- 混淆矩阵 / micro
def pooled_confusion(rows: list[dict]) -> list[list[int]] | None:
    """把各折 confusion 求和；缺失或形状不一致时返回 None。"""
    cms = []
    for r in rows:
        test = r.get("test")
        cm = (test or {}).get("confusion")
        if isinstance(cm, list) and cm:
            cms.append(cm)
    if not cms:
        return None
    n = len(cms[0])
    out = [[0] * n for _ in range(n)]
    for cm in cms:
        if len(cm) != n or any(len(row) != n for row in cm):
            return None
        for a in range(n):
            for b in range(n):
                out[a][b] += int(cm[a][b])
    return out


def micro_from_confusion(cm: list[list[int]] | None) -> float:
    if not cm:
        return 0.0
    arr = np.asarray(cm, np.float64)
    total = float(arr.sum())
    return float(np.trace(arr) / total) if total > 0 else 0.0


# ---------------------------------------------------------------- 多数类基线
def majority_fixed_macro_f1(class_counts) -> float:
    """全预测训练集最多类时的 fixed 类别集 macro-F1。

    多标签口径下固定预测一类 c：该类 TP=count_c, FP=n-count_c, FN=0
    → F1_c = 2*count_c/(n+count_c)；其余类 F1=0。
    """
    counts = np.asarray(class_counts, np.float64)
    n = float(counts.sum())
    if n <= 0 or len(counts) == 0:
        return 0.0
    c = float(counts.max())
    return float((2.0 * c / (n + c)) / len(counts))


def train_label_counts_from_ds(ds) -> list[int]:
    """baseline6 下游 Dataset → 每个类别的训练窗数（按 y_whole argmax）。

    y_whole 为 one-hot/multi-hot；baseline6 的标签集里每个样本恰好 1 类，
    这里用 argmax 与 ``downstream/_by_class`` 的统计方式保持一致。
    """
    num = int(getattr(ds, "num_classes", 0))
    counts = np.zeros(max(1, num), np.int64)
    for s in getattr(ds, "samples", []):
        y = np.asarray(s["y_whole"], np.float32)
        if float(y.sum()) <= 0:
            continue
        counts[int(np.argmax(y))] += 1
    return counts.tolist()


def video_domain_map(meta) -> dict[str, str]:
    """video_name → 域标签（1105 / 1121 / unknown）。

    优先使用 meta 的 ``source`` 列（combined 数据有 1105/1121）；
    否则按 11/05、11/21 视频文件名前缀推断。
    """
    names = sorted({str(v) for v in np.asarray(meta["video_name"]).tolist()})
    cols = set(getattr(meta, "columns", []))
    source_of: dict[str, str] = {}
    if "source" in cols:
        for name in names:
            row = meta.loc[meta["video_name"].astype(str) == name].iloc[0]
            source_of[name] = str(row.get("source", "")).strip()
    out: dict[str, str] = {}
    for name in names:
        src = source_of.get(name, "")
        if src in ("1105", "1121"):
            out[name] = src
        elif name.startswith("DJI_20261105"):
            out[name] = "1105"
        elif name.startswith("DJI_20261121"):
            out[name] = "1121"
        else:
            out[name] = "unknown"
    return out


# ---------------------------------------------------------------- 汇总
def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, np.float64)
    return float(arr.mean()), float(arr.std())


def _weighted(values: list[float], weights: list[int]) -> float:
    total = int(sum(weights))
    if total <= 0:
        return 0.0
    return float(sum(float(v) * int(w) for v, w in zip(values, weights)) / total)


def aggregate_cv_summary(
    rows: list[dict],
    *,
    train_counts_by_fold: dict[int, list[int]] | None = None,
    domain_of_fold: dict[int, str] | None = None,
    metric_version: int = METRIC_VERSION,
) -> dict[str, Any]:
    """把逐折记录汇总成 cv_summary 核心字段。

    参数：
      rows: 逐折记录，元素至少含 fold / test_support / test（dict）；
      train_counts_by_fold: fold 序号 → 该折训练集逐类样本数（用于多数类基线）；
      domain_of_fold: fold 序号 → 域标签（用于 combined 分域拆解）。
    """
    rows = sorted(rows, key=lambda r: int(r.get("fold", 0)))
    real = [r for r in rows if isinstance(r.get("test"), dict)
            and int(r.get("test_support") or 0) > 0]
    empty = [r for r in rows if int(r.get("test_support") or 0) <= 0]

    fixed_pairs: list[tuple[int, float, int]] = []   # (fold, fixed, support)
    present_pairs: list[tuple[int, float, int]] = []
    for r in real:
        n = int(r.get("test_support") or 0)
        fx = fold_fixed(r.get("test"))
        if fx is not None:
            fixed_pairs.append((int(r.get("fold", 0)), fx, n))
        pr = fold_present(r.get("test"))
        if pr is not None:
            present_pairs.append((int(r.get("fold", 0)), pr, n))

    fixed_vals = [v for _, v, _ in fixed_pairs]
    present_vals = [v for _, v, _ in present_pairs]
    fixed_weights = [n for _, _, n in fixed_pairs]
    present_weights = [n for _, _, n in present_pairs]
    fixed_mean, fixed_std = _mean_std(fixed_vals)
    present_mean, present_std = _mean_std(present_vals)
    total_real = int(sum(int(r.get("test_support") or 0) for r in real))

    summary: dict[str, Any] = {
        "metric_version": int(metric_version),
        "metric_notes": METRIC_NOTES,
        "n_folds": len(rows),
        "n_folds_real": len(real),
        "n_folds_empty": len(empty),
        "empty_folds": [
            {"fold": int(r.get("fold", 0)),
             "test_short": r.get("test_short", ""),
             "test_support": int(r.get("test_support") or 0)}
            for r in empty
        ],
        # 旧字段名（report.py 兼容），数值为修正口径
        "test_macro_f1_mean": present_mean,
        "test_macro_f1_std": present_std,
        "test_macro_f1_fixed_mean": fixed_mean,
        "test_macro_f1_fixed_std": fixed_std,
        "support_weighted_macro_f1": _weighted(
            [v for _, v, _ in present_pairs], present_weights),
        "fixed_support_weighted_macro_f1": _weighted(fixed_vals, fixed_weights),
        "total_test_samples": total_real,
        # 显式 v2 字段
        "present_only_real_mean": present_mean,
        "present_only_real_std": present_std,
        "fixed_macro_f1_real_mean": fixed_mean,
        "fixed_macro_f1_real_std": fixed_std,
        "total_test_samples_real": total_real,
        "pooled_confusion": pooled_confusion(rows),
        "pooled_micro_f1": micro_from_confusion(pooled_confusion(rows)),
        "folds": rows,
    }

    # 多数类基线
    if train_counts_by_fold:
        maj_pairs: list[tuple[float, int]] = []
        for fold, _, n in fixed_pairs:
            counts = train_counts_by_fold.get(fold)
            if not counts:
                continue
            maj_pairs.append((majority_fixed_macro_f1(counts), n))
        if maj_pairs:
            summary["majority_baseline_fixed_mean"] = float(
                np.mean([v for v, _ in maj_pairs]))
            summary["majority_baseline_fixed_weighted"] = _weighted(
                [v for v, _ in maj_pairs], [n for _, n in maj_pairs])

    # 分域拆解
    if domain_of_fold:
        domains: dict[str, dict[str, Any]] = {}
        for dom in sorted(set(domain_of_fold.values())):
            sub = [r for r in real
                   if domain_of_fold.get(int(r.get("fold", 0))) == dom]
            if not sub:
                continue
            vals, weights = [], []
            for r in sub:
                fx = fold_fixed(r.get("test"))
                if fx is None:
                    continue
                vals.append(fx)
                weights.append(int(r.get("test_support") or 0))
            cm = pooled_confusion(sub)
            domains[dom] = {
                "n_folds": len(sub),
                "n_windows": int(sum(int(r.get("test_support") or 0) for r in sub)),
                "fixed_weighted": _weighted(vals, weights),
                "fixed_mean": float(np.mean(vals)) if vals else 0.0,
                "micro_f1": micro_from_confusion(cm),
            }
        if domains:
            summary["domain_breakdown"] = domains
    return summary
