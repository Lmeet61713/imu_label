# -*- coding: utf-8 -*-
"""下游指标：multi-label macro-F1、boundary accuracy。"""
from __future__ import annotations

import numpy as np


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=np.float64),
                     where=denom > 0)


def multilabel_counts(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, bool)
    y_pred = np.asarray(y_pred, bool)
    tp = (y_true & y_pred).sum(0)
    fp = (~y_true & y_pred).sum(0)
    fn = (y_true & ~y_pred).sum(0)
    return tp, fp, fn


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, fp, fn = multilabel_counts(y_true, y_pred)
    support = tp + fn
    f1 = _f1(tp, fp, fn)
    keep = support > 0
    return float(f1[keep].mean()) if keep.any() else 0.0


def macro_f1_fixed(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """固定类别集的 macro-F1：缺失类按 F1=0 计入，跨折可比。"""
    return float(np.mean(_f1(*multilabel_counts(y_true, y_pred))))


def micro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp, fp, fn = multilabel_counts(y_true, y_pred)
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    return float(2 * tp.sum() / denom) if denom > 0 else 0.0


def exact_match(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((np.asarray(y_true, bool) == np.asarray(y_pred, bool)).all(1).mean())


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    tp, fp, fn = multilabel_counts(y_true, y_pred)
    return [float(x) for x in _f1(tp, fp, fn)]


def boundary_accuracy(target: np.ndarray, pred: np.ndarray) -> float:
    target = np.asarray(target, np.int64)
    pred = np.asarray(pred, np.int64)
    return float((target == pred).mean()) if len(target) else 0.0


def boundary_mae(target: np.ndarray, pred: np.ndarray, is_split: np.ndarray) -> float:
    target = np.asarray(target, np.int64)
    pred = np.asarray(pred, np.int64)
    m = np.asarray(is_split, bool) & (target < 20)
    if not m.any():
        return 0.0
    return float(np.abs(target[m] - pred[m]).mean())


def per_class_support(y_true: np.ndarray) -> list[int]:
    """逐类真实样本数（多标签时是出现次数）。"""
    y = np.asarray(y_true)
    return [int(x) for x in y.sum(0)]


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, list[float]]:
    tp, fp, fn = multilabel_counts(y_true, y_pred)
    precision = np.divide(tp, tp + fp, out=np.zeros(len(tp), np.float64),
                          where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros(len(tp), np.float64),
                       where=(tp + fn) > 0)
    return {
        "precision": [float(x) for x in precision],
        "recall": [float(x) for x in recall],
        "f1": [float(x) for x in _f1(tp, fp, fn)],
        "support": [int(x) for x in (tp + fn)],
    }


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int | None = None) -> list[list[int]]:
    """按 argmax 统计 C×C 混淆矩阵（多标签取最大标签）。"""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 2 or yp.ndim != 2:
        raise ValueError("y_true/y_pred 需要二维")
    c = int(num_classes or yt.shape[1])
    cm = np.zeros((c, c), np.int64)
    ti = yt.argmax(1) if yt.shape[1] else np.zeros(len(yt), np.int64)
    pi = yp.argmax(1) if yp.shape[1] else np.zeros(len(yp), np.int64)
    for t, p in zip(ti, pi):
        cm[int(t), int(p)] += 1
    return cm.tolist()
