# -*- coding: utf-8 -*-
"""合成窗（GAN 扩充）在训练时的注入：fold-safe 的 SynthBank + 采样策略。

关键约束：
- 只允许挂在 ``split="train"`` 且 ``mode="baseline6"`` 的 ``DownstreamDataset`` 上；
  val/test 传入会直接报错（防止合成窗泄漏到评估）。
- 合成窗是**物理量 [120,6]**（由 cGAN 在 fold-train 上生成），注入后仍走
  ``build_input_np``（现算重力）与 ``normalize_np``（corpus stats），与真实窗同一条装配链。
- 只对 ``mode=whole`` 的整窗样本生效；split 窗（is_split=1）不注入，避免主导侧标签噪声叠加。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SynthPolicy:
    """注入策略。

    p    : 每个（符合条件的）训练样本被合成窗替换/混合的概率；
    mode : "replace" 用合成窗替换真实窗；"mix" 用 0.5*real + 0.5*synth；
    seed : 采样 RNG（同一 run 内可复现）。
    """
    p: float = 0.25
    mode: str = "replace"
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict | None) -> "SynthPolicy":
        d = dict(d or {})
        policy = cls()
        if "p" in d:
            policy.p = float(d["p"])
        if "mode" in d:
            policy.mode = str(d["mode"])
        if "seed" in d:
            policy.seed = int(d["seed"])
        if policy.mode not in ("replace", "mix"):
            raise ValueError("synth mode 必须是 replace/mix：%s" % policy.mode)
        return policy


class SynthBank:
    """按类别索引的合成窗集合 + 采样统计。"""

    def __init__(self, bank: dict[int, np.ndarray],
                 policy: SynthPolicy | dict | None = None):
        self.bank: dict[int, np.ndarray] = {}
        for k, v in (bank or {}).items():
            arr = np.asarray(v, np.float32)
            if arr.size == 0:
                continue
            if arr.ndim != 3 or arr.shape[1:] != (120, 6):
                raise ValueError("合成窗形状应为 [N,120,6]：class %s -> %s"
                                 % (k, arr.shape))
            if not np.isfinite(arr).all():
                raise ValueError("合成窗含 NaN/Inf：class %s" % k)
            self.bank[int(k)] = arr
        self.policy = policy if isinstance(policy, SynthPolicy) else SynthPolicy.from_dict(policy)
        self.rng = np.random.default_rng(int(self.policy.seed))
        self.counts: dict[int, int] = {k: 0 for k in self.bank}
        self.mixed = 0

    # -- 查询
    @property
    def enabled(self) -> bool:
        return bool(self.bank) and float(self.policy.p) > 0.0

    def available_classes(self) -> list[int]:
        return sorted(self.bank)

    def n_per_class(self) -> dict[int, int]:
        return {k: int(len(v)) for k, v in self.bank.items()}

    # -- 采样
    def maybe_sample(self, cls: int, x_real: np.ndarray | None = None) -> np.ndarray | None:
        """按策略决定是否返回合成窗；返回物理量 [120,6]，不修改输入。"""
        if not self.enabled or int(cls) not in self.bank:
            return None
        if float(self.rng.random()) >= float(self.policy.p):
            return None
        arr = self.bank[int(cls)]
        x = np.array(arr[int(self.rng.integers(len(arr)))], np.float32)
        if self.policy.mode == "mix" and x_real is not None:
            x = 0.5 * x + 0.5 * np.asarray(x_real, np.float32)
            self.mixed += 1
        self.counts[int(cls)] = self.counts.get(int(cls), 0) + 1
        return x

    def summary(self) -> dict:
        return {
            "n_per_class": self.n_per_class(),
            "policy": {"p": self.policy.p, "mode": self.policy.mode,
                       "seed": self.policy.seed},
            "used_per_class": dict(self.counts),
            "mixed": int(self.mixed),
        }


def plan_synth_counts(y: np.ndarray, num_classes: int, *,
                      min_target: int = 80, cap: int = 300,
                      max_mult: float = 2.0,
                      only_below: int | None = None) -> dict[int, int]:
    """按类别真实样本数规划每类合成窗数量。

    默认目标：``target = min(cap, max(min_target, max_mult * n_real))``；
    只补 ``n_real < only_below``（默认 None=不设上限，但 target 会自然饱和）；
    返回 ``{class: n_synth>0}``。类别 0 样本不生成。
    """
    counts = np.bincount(np.asarray(y, np.int64), minlength=int(num_classes))
    plans: dict[int, int] = {}
    for c in range(int(num_classes)):
        n_real = int(counts[c])
        if n_real <= 0:
            continue
        if only_below is not None and n_real >= int(only_below):
            continue
        target = min(int(cap), max(int(min_target), int(round(float(max_mult) * n_real))))
        if target > n_real:
            plans[c] = int(target - n_real)
    return plans
