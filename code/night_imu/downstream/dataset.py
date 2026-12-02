# -*- coding: utf-8 -*-
"""下游 Dataset / DataLoader：读 downstream npy，按 label_set 生成模型目标。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..data.downstream import load_downstream
from ..data.augment import WindowAugmenter
from ..labels import TARGET_LABEL_SETS, map_labels, split_labels
from ..preprocess.channels import build_input_np, fill_missing, normalize_np
from ..schema import GRAVITY_WIN
from .summary import video_domain_map
from .synth import SynthBank


class DownstreamDataset(Dataset):
    """mode:
      - baseline6: 整窗六类；split 窗在某一侧占比 >= dominance 时取该侧；
      - split_lr:  整窗 + 完整 split，boundary + left/right。
    label_set: all10 / six / five_merge_sit_stand。

    可选（默认关闭，向后兼容）：
      - synth_bank: GAN 合成窗注入（只允许 train + baseline6；val/test 传入会报错）；
      - domain_balance: 合并数据（11/05 vs 11/21）的域平衡采样权重；
      - border_filter: 训练集交界样本过滤（gap=时间隔离带 / center=类中心距离）。
    """

    def __init__(self, corpus_dir: str | Path, split: str = "train",
                 mode: str = "baseline6", label_set: str = "all10",
                 dominance: float = 0.7, gravity_win: int = GRAVITY_WIN,
                 video_split: dict[str, str] | None = None,
                 augment: dict | None = None,
                 synth_bank: SynthBank | None = None,
                 domain_balance: dict | None = None,
                 border_filter: dict | None = None):
        if label_set not in TARGET_LABEL_SETS:
            raise ValueError("未知 label_set：%s" % label_set)
        if synth_bank is not None and (split != "train" or mode != "baseline6"):
            raise ValueError("synth_bank 只允许用于 split=train + mode=baseline6"
                             "（当前 split=%s mode=%s）" % (split, mode))
        self.data = load_downstream(corpus_dir)
        self.mode = mode
        self.label_set = label_set
        self.split = split
        self.video_split = dict(video_split or {})
        self.meta = self.data["meta"].reset_index(drop=True)
        self.dominance = float(dominance)
        self.label_names = list(TARGET_LABEL_SETS[label_set])
        self.num_classes = len(self.label_names)
        self.stats = dict(self.data["stats"])
        self.mean = np.asarray(self.stats["mean"], np.float32)
        self.std = np.asarray(self.stats["std"], np.float32)
        self.gravity_win = int(gravity_win)
        self.samples = self._make_samples()
        self.border_summary = None
        self._apply_border_filter(border_filter)
        self.indices = np.asarray([s["j"] for s in self.samples], dtype=np.int64)
        self.synth_bank = synth_bank

        # 同类插值增强：只在 train + baseline6 的整窗单标签样本上启用
        self.augment_cfg = dict(augment or {})
        self.augmenter = None
        self._by_class: dict[int, list[int]] = {}
        if (bool(self.augment_cfg.get("enable", False))
                and self.mode == "baseline6" and self.split == "train"):
            self.augmenter = WindowAugmenter(self.augment_cfg)
            if self.augmenter.cfg.mode != "light":
                for k, s in enumerate(self.samples):
                    if int(s["is_split"]) != 0:
                        continue
                    y = np.asarray(s["y_whole"], np.float32)
                    if float(y.sum()) <= 0:
                        continue
                    self._by_class.setdefault(int(np.argmax(y)), []).append(k)

        # 域平衡（合并数据）：逐样本域标签 + WeightedRandomSampler 权重
        self.domain_cfg = dict(domain_balance or {})
        self.domain_of_video: dict[str, str] = {}
        self.sample_domains: list[str] | None = None
        self.sample_weights: np.ndarray | None = None
        self._build_domain_balance()

    def _targets(self, text) -> list[str]:
        return map_labels(split_labels(text), self.label_set)

    def _onehot(self, name: str) -> np.ndarray:
        y = np.zeros(self.num_classes, np.float32)
        if name and name in self.label_names:
            y[self.label_names.index(name)] = 1.0
        return y

    def _make_samples(self) -> list[dict]:
        out: list[dict] = []
        meta = self.meta
        for j in range(len(meta)):
            r = meta.iloc[j]
            effective_split = self.video_split.get(str(r["video_name"]), str(r["split"]))
            if effective_split != self.split:
                continue
            m = str(r["mode"])
            if self.label_set == "all10":
                if self.mode == "baseline6":
                    if m != "whole":
                        continue
                    yw = np.asarray(self.data["labels_whole"][j], np.float32)
                    if float(yw.sum()) <= 0:
                        continue
                    out.append(dict(j=j, y_whole=yw,
                                    y_left=np.zeros_like(yw), y_right=np.zeros_like(yw),
                                    side_mask=np.array([1.0, 0.0], np.float32),
                                    boundary=np.int64(self.data["boundary_bin"][j]),
                                    is_split=np.int64(0)))
                elif self.mode == "split_lr":
                    if m not in ("whole", "split"):
                        continue
                    yl = np.asarray(self.data["labels_left"][j], np.float32)
                    yr = np.asarray(self.data["labels_right"][j], np.float32)
                    if float(yl.sum() + yr.sum()) <= 0:
                        continue
                    out.append(dict(j=j,
                                    y_whole=np.asarray(self.data["labels_whole"][j], np.float32),
                                    y_left=yl, y_right=yr,
                                    side_mask=np.asarray(self.data["side_mask"][j], np.float32),
                                    boundary=np.int64(self.data["boundary_bin"][j]),
                                    is_split=np.int64(self.data["is_split"][j])))
                else:
                    raise ValueError("未知 mode：%s" % self.mode)
                continue

            # six / five
            if self.mode == "baseline6":
                if m == "whole":
                    t = self._targets(r["label_whole"])
                    if len(t) != 1:
                        continue
                    y = self._onehot(t[0])
                    out.append(dict(j=j, y_whole=y,
                                    y_left=np.zeros_like(y), y_right=np.zeros_like(y),
                                    side_mask=np.array([1.0, 0.0], np.float32),
                                    boundary=np.int64(20), is_split=np.int64(0)))
                elif m == "split":
                    frame = int(r["boundary_frame"])
                    lf, rf = frame / 120.0, (120 - frame) / 120.0
                    left = self._targets(r["label_left"])
                    right = self._targets(r["label_right"])
                    target = None
                    if len(left) == 1 and lf >= self.dominance:
                        target = left[0]
                    elif len(right) == 1 and rf >= self.dominance:
                        target = right[0]
                    if target is None:
                        continue
                    y = self._onehot(target)
                    out.append(dict(j=j, y_whole=y,
                                    y_left=np.zeros_like(y), y_right=np.zeros_like(y),
                                    side_mask=np.array([1.0, 0.0], np.float32),
                                    boundary=np.int64(20), is_split=np.int64(1)))
            elif self.mode == "split_lr":
                if m == "whole":
                    left = self._targets(r["label_whole"])
                    if len(left) != 1:
                        continue
                    yl = self._onehot(left[0]); yr = np.zeros_like(yl)
                    out.append(dict(j=j, y_whole=yl, y_left=yl, y_right=yr,
                                    side_mask=np.array([1.0, 0.0], np.float32),
                                    boundary=np.int64(20), is_split=np.int64(0)))
                elif m == "split":
                    left = self._targets(r["label_left"])
                    right = self._targets(r["label_right"])
                    if len(left) != 1 or len(right) != 1:
                        continue
                    yl = self._onehot(left[0]); yr = self._onehot(right[0])
                    out.append(dict(j=j, y_whole=np.zeros_like(yl), y_left=yl, y_right=yr,
                                    side_mask=np.array([1.0, 1.0], np.float32),
                                    boundary=np.int64(self.data["boundary_bin"][j]),
                                    is_split=np.int64(1)))
            else:
                raise ValueError("未知 mode：%s" % self.mode)
        return out

    def _class_index(self, s: dict) -> int:
        y = np.asarray(s["y_whole"], np.float32)
        if float(y.sum()) <= 0:
            return -1
        return int(np.argmax(y))

    def _class_counts(self, samples: list[dict]) -> dict[str, int]:
        counts = {name: 0 for name in self.label_names}
        unknown = 0
        for s in samples:
            c = self._class_index(s)
            if c < 0:
                unknown += 1
            else:
                counts[self.label_names[c]] += 1
        if unknown:
            counts["未标注"] = unknown
        return counts

    def _manual_features(self, ks: list[int]) -> np.ndarray:
        """16 维手工特征：6 通道 mean/std + |acc| mean/std + |gyro| mean/std。"""
        feats = np.zeros((len(ks), 16), np.float32)
        for row, k in enumerate(ks):
            j = int(self.samples[k]["j"])
            x6 = fill_missing(np.asarray(self.data["windows"][j], np.float32))
            x9 = normalize_np(build_input_np(x6, self.gravity_win),
                              self.mean, self.std).astype(np.float64)
            six = x9[:, :6]
            acc = np.sqrt((x9[:, :3] ** 2).sum(1))
            gyro = np.sqrt((x9[:, 3:6] ** 2).sum(1))
            feats[row, :6] = six.mean(0)
            feats[row, 6:12] = six.std(0)
            feats[row, 12] = acc.mean()
            feats[row, 13] = acc.std()
            feats[row, 14] = gyro.mean()
            feats[row, 15] = gyro.std()
        return feats

    def _apply_border_filter(self, cfg: dict | None) -> None:
        """train 交界样本过滤：gap（时间隔离带）或 center（类中心距离比）。

        过滤后按原顺序重建 self.samples（随后 self.indices / _by_class 基于新
        samples 重建）；稀有类按「离本类中心更近」优先回补到 min_per_class。
        """
        if not isinstance(cfg, dict) or not bool(cfg.get("enable", False)):
            return
        if self.split != "train" or not self.samples:
            return
        mode = str(cfg.get("mode", "gap"))
        gap = max(1, int(cfg.get("gap", 1)))
        ratio = float(cfg.get("ratio", 0.9))
        min_per_class = int(cfg.get("min_per_class", 10))
        n = len(self.samples)
        before = self._class_counts(self.samples)
        cls = np.asarray([self._class_index(s) for s in self.samples], np.int64)
        ks_all = list(range(n))

        j_list = [int(s["j"]) for s in self.samples]
        videos = [str(self.meta.iloc[j]["video_name"]) for j in j_list]
        times = [int(self.meta.iloc[j]["t_start_ms"]) for j in j_list]

        feats = self._manual_features(ks_all)
        center_keys = sorted(int(c) for c in np.unique(cls) if int(c) >= 0)
        d_own = np.full(n, np.inf, np.float64)
        d_other = np.full(n, np.inf, np.float64)
        if center_keys:
            f64 = feats.astype(np.float64)
            centers = {c: f64[cls == c].mean(0) for c in center_keys}
            dist = {c: np.linalg.norm(f64 - centers[c], axis=1) for c in center_keys}
            for k in ks_all:
                c = int(cls[k])
                if c < 0:
                    continue
                d_own[k] = dist[c][k]
                others = [dist[o][k] for o in center_keys if o != c]
                if others:
                    d_other[k] = min(others)

        remove: set[int] = set()
        if mode == "gap":
            order = sorted(ks_all, key=lambda k: (videos[k], times[k], k))
            for p in range(1, len(order)):
                a, b = order[p - 1], order[p]
                if videos[a] != videos[b] or int(cls[a]) == int(cls[b]):
                    continue
                for q in range(max(0, p - gap), p):
                    if videos[order[q]] == videos[a]:
                        remove.add(order[q])
                for q in range(p, min(len(order), p + gap)):
                    if videos[order[q]] == videos[b]:
                        remove.add(order[q])
        elif mode == "center":
            for k in ks_all:
                if int(cls[k]) < 0 or not np.isfinite(d_other[k]):
                    continue
                if float(d_own[k] / max(d_other[k], 1e-12)) > ratio:
                    remove.add(k)
        else:
            raise ValueError("未知 border_filter.mode：%s" % mode)

        keep = {k for k in ks_all if k not in remove}
        totals = {c: int((cls == c).sum()) for c in center_keys}
        kept_counts = {c: 0 for c in center_keys}
        for k in keep:
            c = int(cls[k])
            if c >= 0:
                kept_counts[c] += 1
        for c in center_keys:
            target = min(int(min_per_class), totals[c])
            need = target - kept_counts[c]
            if need <= 0:
                continue
            cand = [k for k in remove if int(cls[k]) == c]
            cand.sort(key=lambda k: (float(d_own[k]), k))
            keep.update(cand[:need])

        kept = sorted(keep)
        self.samples = [self.samples[k] for k in kept]
        self.border_summary = {
            "mode": mode,
            "removed": int(n - len(kept)),
            "before": before,
            "after": self._class_counts(self.samples),
        }

    def _build_domain_balance(self) -> None:
        """合并数据（11/05 + 11/21）的域平衡采样权重。

        权重 = target_share[domain] / count[domain]；只有检测到 ≥2 个域时才启用。
        单域数据（11/05-only）不启用，保持原行为。
        """
        if not bool(self.domain_cfg.get("enable", False)) or not self.samples:
            return
        from collections import Counter

        self.domain_of_video = video_domain_map(self.meta)
        domains = []
        for s in self.samples:
            video = str(self.meta.iloc[int(s["j"])]["video_name"])
            domains.append(self.domain_of_video.get(video, "unknown"))
        counts = Counter(domains)
        ratio = self.domain_cfg.get("ratio") or {"1105": 0.5, "1121": 0.5}
        ratio = {str(k): float(v) for k, v in dict(ratio).items()}
        active = [d for d, c in counts.items() if c > 0]
        if len(active) < 2:
            return
        default_share = 1.0 / float(len(active))
        shares = {d: float(ratio.get(d, default_share)) for d in active}
        total = sum(shares.values()) or 1.0
        weights = np.asarray(
            [shares[d] / total / float(counts[d]) for d in domains], np.float64)
        mean = float(weights.mean())
        if mean > 0:
            weights = weights / mean
        self.sample_domains = domains
        self.sample_weights = weights
        self.domain_summary = {
            "counts": {d: int(counts[d]) for d in active},
            "target_share": {d: shares[d] / total for d in active},
        }

    def __len__(self) -> int:
        return int(len(self.samples))

    def __getitem__(self, i: int) -> dict:
        s = self.samples[int(i)]
        j = int(s["j"])
        x6 = fill_missing(np.asarray(self.data["windows"][j], np.float32))
        if (self.augmenter is not None and int(s["is_split"]) == 0
                and self.augmenter.should_augment()):
            ones = np.ones(len(x6), np.uint8)
            if self.augmenter.cfg.mode == "light":
                # 轻量增强不需要同类伙伴
                x6, _ = self.augmenter.make(x6, ones, [])
            else:
                cls = int(np.argmax(np.asarray(s["y_whole"], np.float32)))
                cand = [k for k in self._by_class.get(cls, []) if k != int(i)]
                if cand:
                    rng = self.augmenter.rng
                    n_pick = min(3, len(cand))
                    picks = rng.choice(len(cand), size=n_pick, replace=False)
                    partners = []
                    for p in np.atleast_1d(picks):
                        sj = int(self.samples[int(cand[int(p)])]["j"])
                        pj = fill_missing(np.asarray(self.data["windows"][sj], np.float32))
                        partners.append((pj, ones))
                    x6, _ = self.augmenter.make(x6, ones, partners)
        # GAN 合成窗注入（只在 train + baseline6 + 整窗单标签样本）
        if self.synth_bank is not None and int(s["is_split"]) == 0 and self.split == "train":
            y = np.asarray(s["y_whole"], np.float32)
            if float(y.sum()) > 0:
                syn = self.synth_bank.maybe_sample(int(np.argmax(y)), x6)
                if syn is not None:
                    x6 = syn
        x9 = build_input_np(x6, self.gravity_win)
        x9 = normalize_np(x9, self.mean, self.std)
        return {
            "x9": torch.from_numpy(x9.astype(np.float32, copy=True)),
            "y_whole": torch.from_numpy(np.asarray(s["y_whole"], np.float32)),
            "y_left": torch.from_numpy(np.asarray(s["y_left"], np.float32)),
            "y_right": torch.from_numpy(np.asarray(s["y_right"], np.float32)),
            "side_mask": torch.from_numpy(np.asarray(s["side_mask"], np.float32)),
            "boundary": torch.tensor(int(s["boundary"]), dtype=torch.long),
            "is_split": torch.tensor(int(s["is_split"]), dtype=torch.long),
            "idx": torch.tensor(j, dtype=torch.long),
        }


def make_loader(ds: Dataset, batch_size: int = 32, shuffle: bool = False,
                num_workers: int = 0, sampler=None) -> DataLoader:
    if sampler is not None:
        shuffle = False
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      sampler=sampler, num_workers=int(num_workers),
                      pin_memory=True, drop_last=False)
