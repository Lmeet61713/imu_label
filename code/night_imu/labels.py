# -*- coding: utf-8 -*-
"""下游标签 schema（与 滑窗标注/config.py 当前版本对齐）。

v2 相对旧版：定制层用「趴着」替换「转圈圈」。
清洗层不做静默映射：旧「转圈圈」会被当作 unknown 隔离。
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

SCHEMA_VERSION = "v2"

LABEL_GROUPS: dict[str, list[str]] = {
    "static": ["站", "侧躺", "坐"],
    "dynamic": ["走", "跑", "跳"],
    "custom": ["嗅/进食", "后退站立", "趴着", "摇头晃脑"],
}
LAYER_ORDER = ("static", "dynamic", "custom")
LABELS: list[str] = [x for layer in LAYER_ORDER for x in LABEL_GROUPS[layer]]
LABEL_TO_INDEX = {name: i for i, name in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)

# 旧版标签只用于给出明确错误信息，不会被接受。
LEGACY_LABELS = {"转圈圈"}

# 原 txt 不改名；输出/论文展示时用别名映射。
LABEL_ALIASES = {"后退站立": "后腿站立"}


def display_label(name: str) -> str:
    return LABEL_ALIASES.get(name, name)

# 下游 baseline 的标签集。
TARGET_LABEL_SETS: dict[str, list[str]] = {
    "all10": list(LABELS),
    "six": ["站", "侧躺", "坐", "走", "跑", "跳"],
    "five_merge_sit_stand": ["站/坐", "侧躺", "走", "跑", "跳"],
    "four_merge_walk_run": ["站/坐", "侧躺", "走跑", "跳"],
    "three_stand_walk_run": ["站/坐", "走", "跑"],
}


def map_labels(labels: Iterable[str], label_set: str = "all10") -> list[str]:
    """把原始 10 类标签映射到下游标签集；仅按显式目标集合合并。"""
    if label_set not in TARGET_LABEL_SETS:
        raise ValueError("未知 label_set：%s" % label_set)
    if label_set == "all10":
        return list(dict.fromkeys(labels))
    if label_set == "six":
        allowed = set(TARGET_LABEL_SETS["six"])
        return [x for x in dict.fromkeys(labels) if x in allowed]
    if label_set == "five_merge_sit_stand":
        out: list[str] = []
        for x in labels:
            if x in ("站", "坐"):
                y = "站/坐"
            elif x in ("侧躺", "走", "跑", "跳"):
                y = x
            else:
                continue
            if y not in out:
                out.append(y)
        return out
    if label_set in ("four_merge_walk_run", "three_stand_walk_run"):
        out = []
        for x in labels:
            if x in ("站", "坐"):
                y = "站/坐"
            elif label_set == "four_merge_walk_run" and x in ("走", "跑"):
                y = "走跑"
            elif label_set == "four_merge_walk_run" and x in ("侧躺", "跳"):
                y = x
            elif label_set == "three_stand_walk_run" and x in ("走", "跑"):
                y = x
            else:
                continue
            if y not in out:
                out.append(y)
        return out
    raise ValueError(label_set)


def split_labels(text: str | None) -> list[str]:
    """把 `A+B` / 空串解析成去重、保序的标签列表。"""
    if text is None:
        return []
    text = str(text).strip()
    if not text or text.lower() in ("nan", "none"):
        return []
    out: list[str] = []
    for part in text.split("+"):
        name = part.strip()
        if name and name not in out:
            out.append(name)
    return out


def validate_labels(labels: Iterable[str]) -> tuple[bool, list[str]]:
    """返回 (是否全部合法, 未知标签列表)。"""
    unknown = [x for x in labels if x not in LABEL_TO_INDEX]
    return (not unknown), unknown


def multi_hot(labels: Iterable[str]) -> np.ndarray:
    """标签列表 -> [NUM_CLASSES] float32；未知标签抛 ValueError。"""
    y = np.zeros(NUM_CLASSES, np.float32)
    for name in labels:
        idx = LABEL_TO_INDEX.get(name)
        if idx is None:
            raise ValueError("未知标签：%s" % name)
        y[idx] = 1.0
    return y


def layer_of(label: str) -> str | None:
    for layer in LAYER_ORDER:
        if label in LABEL_GROUPS[layer]:
            return layer
    return None


def label_names_payload() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "layer_order": list(LAYER_ORDER),
        "label_groups": {k: list(v) for k, v in LABEL_GROUPS.items()},
        "labels": list(LABELS),
        "num_classes": NUM_CLASSES,
    }


def _self_test() -> None:
    cases = [["走"], ["跑"], ["站"], ["坐"], ["走", "跑"], ["跳"], ["摇头晃脑"]]
    sets = ("five_merge_sit_stand", "four_merge_walk_run", "three_stand_walk_run")
    for labels in cases:
        mapped = ["+".join(map_labels(labels, name)) or "[]" for name in sets]
        print("%-12s five=%-12s four=%-12s three=%s"
              % ("+".join(labels), *mapped))
    assert map_labels(["走", "跑"], "four_merge_walk_run") == ["走跑"]
    assert map_labels(["走", "跑"], "three_stand_walk_run") == ["走", "跑"]
    assert map_labels(["跳"], "three_stand_walk_run") == []


if __name__ == "__main__":
    _self_test()
