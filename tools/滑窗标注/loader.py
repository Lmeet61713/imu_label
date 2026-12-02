# -*- coding: utf-8 -*-
"""数据加载器（预留接口）。

只做三件事：
  1. 按索引里的 row_start/row_end 从大表取原始行；
  2. 读写索引里的动作标签（v5 起只有 static 一层，9 个动作）；
  3. 给模型侧留一个稳定的取数入口。
**120 槽对齐、mask、归一化、batch、训练/验证划分都由模型侧实现**，本模块不生成 npy。
"""
from __future__ import annotations

import json
import os

import pandas as pd

import config
import dataio
import soft_targets

INDEX_NAME = "windows_index.csv"
LABEL_COLS = tuple(config.LAYER_COLUMNS[layer] for layer in config.LAYER_ORDER)


class LoaderError(Exception):
    pass


class WindowIndex:
    """索引 + 大表；`window(i)` 取元数据，`rows(i)` 取原始行。"""

    def __init__(self, index_csv=None, data_csv=None):
        if index_csv and os.path.isdir(index_csv):
            index_csv = os.path.join(index_csv, INDEX_NAME)
        if not index_csv:
            raise LoaderError("需要索引文件路径")
        self.index_path = os.path.abspath(index_csv)
        self.df = pd.read_csv(self.index_path, encoding="utf-8-sig")

        missing = [c for c in LABEL_COLS if c not in self.df.columns]
        if missing:
            if "label" in self.df.columns:
                raise LoaderError(
                    "这是旧版单标签索引（只有 label 列）：%s\n"
                    "请用新版 build_index 重新生成（单层 static 动作标签）。"
                    % self.index_path)
            raise LoaderError("索引缺标签列 %s：%s" % (missing, self.index_path))
        for c in LABEL_COLS + ("note",):
            self.df[c] = self.df[c].fillna("").astype(str)

        # 软标签 / 分帧 / 槽数（供 targets() 展开成按帧目标）
        self.out_dir = os.path.dirname(self.index_path)
        self.slots = 120
        try:
            with open(os.path.join(self.out_dir, "index_meta.json"),
                      "r", encoding="utf-8") as f:
                self.slots = int(json.load(f).get("slots", 120))
        except Exception:
            pass
        self.soft = soft_targets.load_soft(self.out_dir)
        self.splits = soft_targets.load_splits(self.out_dir)

        self.data_path = os.path.abspath(data_csv) if data_csv else None
        self.t_ms = None
        self.x = None
        self.data_meta = None
        if self.data_path:
            self._load_data()

    def _load_data(self):
        self.t_ms, self.x, self.data_meta = dataio.read_nine_axis(self.data_path)

    def __len__(self):
        return len(self.df)

    def window(self, i):
        r = self.df.iloc[int(i)]
        labels = {layer: str(r[config.LAYER_COLUMNS[layer]]) for layer in config.LAYER_ORDER}
        return {
            "win_id": int(r["win_id"]),
            "t_start_ms": int(r["t_start_ms"]),
            "t_end_ms": int(r["t_end_ms"]),
            "t_start": r["t_start"],
            "t_end": r["t_end"],
            "video_name": r["video_name"],
            "video_offset_ms": int(r["video_offset_ms"]),
            "row_start": int(r["row_start"]),
            "row_end": int(r["row_end"]),
            "n_rows": int(r["n_rows"]),
            "n_missing": int(r["n_missing"]),
            "quality": r["quality"],
            "labels": labels,
            "label_text": " + ".join(labels[x] for x in config.LAYER_ORDER if labels[x]),
            "note": str(r["note"]),
        }

    def rows(self, i):
        """返回 (t_ms[n], x[n,9])，不补槽、不做 mask。"""
        if self.t_ms is None:
            raise LoaderError("没有加载数据表（构造时传 data_csv）")
        r = self.window(i)
        a, b = r["row_start"], r["row_end"]
        return self.t_ms[a:b + 1].copy(), self.x[a:b + 1].copy()

    def labels(self, i):
        return self.window(i)["labels"]

    def soft_entry(self, i):
        """该窗的软标签/分帧记录（soft_labels.json）。"""
        return self.soft.get(str(self.window(i)["win_id"])) or {}

    def targets(self, i, slots=None):
        """按帧软目标 (targets[slots,C], mask[slots], layer_mask[3])。

        整窗：每帧相同；分帧：split 前=左段、后=右段。顺序在帧轴上。
        """
        w = self.window(i)
        wid = str(w["win_id"])
        entry = self.soft.get(wid) or {}
        split = entry.get("split", self.splits.get(wid))
        return soft_targets.window_targets(entry, split, slots or self.slots)

    def order(self, i):
        """分帧窗的 (左段标签, 右段标签)，顺序即时间顺序。"""
        return soft_targets.ordered_pair(self.soft_entry(i))

    def window_dist(self, i):
        """窗口级 10 类软标签：左右按 2 秒占比 + 0.9/0.1。"""
        w = self.window(i)
        wid = str(w["win_id"])
        entry = self.soft.get(wid) or {}
        split = entry.get("split", self.splits.get(wid))
        return soft_targets.window_dist(entry, split, self.slots)[0]

    def window_label(self, i):
        w = self.window(i)
        wid = str(w["win_id"])
        entry = self.soft.get(wid) or {}
        split = entry.get("split", self.splits.get(wid))
        return soft_targets.window_label_text(entry, split)

    def boundary(self, i):
        """结构化边界目标：has / class(120=Null) / pos / 左右标签。"""
        w = self.window(i)
        wid = str(w["win_id"])
        entry = self.soft.get(wid) or {}
        split = entry.get("split", self.splits.get(wid))
        return soft_targets.boundary_info(entry, split, self.slots)

    def side_labels(self, i):
        return soft_targets.side_labels(self.soft_entry(i))

    def set_layer(self, i, layer, name):
        """设置一层标签；层内替换，层间保留。name 为空表示清空该层。"""
        if layer not in config.LAYER_ORDER:
            raise LoaderError("未知层：%s（可选 %s）" % (layer, config.LAYER_ORDER))
        name = str(name or "").strip()
        if name and name not in config.LABEL_GROUPS[layer]:
            raise LoaderError("%s 层不允许「%s」；可选：%s"
                              % (config.LAYER_LABELS[layer], name,
                                 "、".join(config.LABEL_GROUPS[layer])))
        i = int(i)
        self.df.at[self.df.index[i], config.LAYER_COLUMNS[layer]] = name
        self._save()
        return self.labels(i)

    # 兼容旧调用名
    def set_label(self, i, layer, name):
        return self.set_layer(i, layer, name)

    def set_layer_names(self, i, layer, names):
        """层内多标签写回索引（用 + 连接）；空列表表示清空该层。"""
        if layer not in config.LAYER_ORDER:
            raise LoaderError("未知层：%s（可选 %s）" % (layer, config.LAYER_ORDER))
        vals = []
        for name in (names or []):
            name = str(name or "").strip()
            if not name:
                continue
            if name not in config.LABEL_GROUPS[layer]:
                raise LoaderError("%s 层不允许「%s」；可选：%s"
                                  % (config.LAYER_LABELS[layer], name,
                                     "、".join(config.LABEL_GROUPS[layer])))
            if name not in vals:
                vals.append(name)
        self.df.at[self.df.index[int(i)], config.LAYER_COLUMNS[layer]] = "+".join(vals)
        self._save()
        return vals

    def clear_all(self, i):
        for layer in config.LAYER_ORDER:
            self.df.at[self.df.index[int(i)], config.LAYER_COLUMNS[layer]] = ""
        self._save()

    def _save(self):
        tmp = self.index_path + ".tmp"
        self.df.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, self.index_path)

    def summary(self):
        n = len(self.df)
        any_label = self.df[list(LABEL_COLS)].apply(lambda s: s.str.len() > 0).any(axis=1)
        by = {}
        for layer in config.LAYER_ORDER:
            col = config.LAYER_COLUMNS[layer]
            vc = self.df.loc[self.df[col].str.len() > 0, col].value_counts().to_dict()
            by[layer] = vc
        return {"n": n, "labeled": int(any_label.sum()),
                "pending": n - int(any_label.sum()), "by_layer": by}

    def video_map(self, meta_json=None):
        import json
        if meta_json and os.path.isfile(meta_json):
            with open(meta_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return {v["name"]: v["path"] for v in meta.get("videos") or []}
        return {}


def _demo():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--i", type=int, default=0)
    args = ap.parse_args()
    ds = WindowIndex(args.index, args.data)
    print("窗口数：%d；摘要：%s" % (len(ds), ds.summary()))
    w = ds.window(args.i)
    t, x = ds.rows(args.i)
    print("window:", w)
    print("rows:", t.shape, x.shape, "first:", t[0], x[0].tolist())


if __name__ == "__main__":
    _demo()
