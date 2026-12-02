# -*- coding: utf-8 -*-
"""标注窗的同类插值增强（numpy，物理量 [120,6]）。

四种模式（同一类别内配对，标签保持不变）：
  - linear      : 全窗恒定 λ 的线性混合；
  - nonlinear   : λ(t) 随时间变化（sine / tanh ramp）；
  - local       : 只在随机子区间内做非线性混合，区间外保留主样本；
  - multi       : 3–4 个同类样本按 Dirichlet 权重逐槽加权。

掩码规则：`valid = m1 | m2 | ...`；只有部分样本有效的槽用有效样本的值，
避免 padding 把真实值稀释。只用于 train 的整窗单标签样本。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODES = ("linear", "nonlinear", "local", "multi")

# light 模式下每种操作独立生效的概率
_LIGHT_OP_PROB = 0.5


@dataclass
class AugmentConfig:
    enable: bool = True
    p: float = 0.5
    mode: str = "mixup"
    modes: dict[str, float] = field(default_factory=lambda: {
        "linear": 0.35, "nonlinear": 0.25, "local": 0.25, "multi": 0.15})
    lam: tuple[float, float] = (0.35, 0.65)
    local_span: tuple[int, int] = (24, 60)
    multi_k: tuple[int, int] = (3, 4)
    seed: int = 0
    light: dict = field(default_factory=lambda: {
        "shift": 20, "snr_db": 20.0, "drop_p": 0.0})

    @classmethod
    def from_dict(cls, d: dict | None) -> "AugmentConfig":
        d = dict(d or {})
        cfg = cls()
        if "enable" in d:
            cfg.enable = bool(d["enable"])
        if "p" in d:
            cfg.p = float(d["p"])
        if "mode" in d:
            cfg.mode = str(d["mode"])
        if "light" in d and isinstance(d["light"], dict):
            lc = dict(cfg.light)
            lc.update({k: v for k, v in d["light"].items() if k in lc})
            cfg.light = lc
        if "modes" in d and isinstance(d["modes"], dict):
            cfg.modes = {str(k): float(v) for k, v in d["modes"].items()}
        if "lambda" in d or "lam" in d:
            v = d.get("lambda", d.get("lam"))
            cfg.lam = (float(v[0]), float(v[1]))
        if "local_span" in d:
            cfg.local_span = (int(d["local_span"][0]), int(d["local_span"][1]))
        if "multi_k" in d:
            cfg.multi_k = (int(d["multi_k"][0]), int(d["multi_k"][1]))
        if "seed" in d:
            cfg.seed = int(d["seed"])
        return cfg


def _nonlinear_curve(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    if int(rng.integers(0, 2)) == 0:  # sine
        f = float(rng.choice([1.0, 2.0]))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        lam = 0.5 + 0.35 * np.sin(2.0 * np.pi * f * t / max(1, n) + phase)
    else:  # tanh ramp
        t0 = float(rng.uniform(0.3 * n, 0.7 * n))
        s = float(rng.uniform(8.0, 20.0))
        lam = 0.5 + 0.4 * np.tanh((t - t0) / s)
    return np.clip(lam, 0.1, 0.9).astype(np.float32)


def _mix_two(x1, v1, x2, v2, lam) -> tuple[np.ndarray, np.ndarray]:
    x1 = np.asarray(x1, np.float32)
    x2 = np.asarray(x2, np.float32)
    v1b = np.asarray(v1) > 0
    v2b = np.asarray(v2) > 0
    both = v1b & v2b
    only1 = v1b & ~v2b
    only2 = v2b & ~v1b
    x = np.zeros_like(x1)
    x[only1] = x1[only1]
    x[only2] = x2[only2]
    if both.any():
        l = np.asarray(lam, np.float32)
        if l.ndim == 0:
            l = np.full(len(x1), float(l), np.float32)
        x[both] = l[both, None] * x1[both] + (1.0 - l[both, None]) * x2[both]
    valid = (v1b | v2b).astype(np.uint8)
    return x, valid


def mix_multi(xs, vs, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    k = len(xs)
    if k < 2:
        raise ValueError("multi 至少需要 2 个样本")
    w = rng.dirichlet(np.ones(k)).astype(np.float32)
    n = len(xs[0])
    acc = np.zeros((n, xs[0].shape[1]), np.float32)
    wsum = np.zeros(n, np.float32)
    any_valid = np.zeros(n, bool)
    for xi, vi, wi in zip(xs, vs, w):
        m = np.asarray(vi) > 0
        acc[m] += np.asarray(xi, np.float32)[m] * wi
        wsum[m] += wi
        any_valid |= m
    x = np.zeros_like(acc)
    if any_valid.any():
        x[any_valid] = acc[any_valid] / wsum[any_valid, None]
    return x, any_valid.astype(np.uint8)


def light_augment(x1, v1, cfg: dict, rng: np.random.Generator
                  ) -> tuple[np.ndarray, np.ndarray]:
    """轻量增强：时移 + 加噪 + 可选通道丢弃，不做类间混合。

    时移 / 加噪各以 0.5 概率独立生效；通道丢弃用 drop_p。掩码只随时移滚动，
    噪声与丢弃不改变掩码。
    """
    x = np.array(x1, np.float32, copy=True)
    v = np.array(v1, np.uint8, copy=True)
    n = len(x)
    if n <= 1:
        return x, v
    max_shift = int(cfg.get("shift", 20))
    snr_db = float(cfg.get("snr_db", 20.0))
    drop_p = float(cfg.get("drop_p", 0.0))
    if max_shift > 0 and rng.random() < _LIGHT_OP_PROB:
        s = int(rng.integers(-max_shift, max_shift + 1))
        if s:
            x = np.roll(x, s, axis=0)
            v = np.roll(v, s, axis=0)
    if rng.random() < _LIGHT_OP_PROB:
        sigma = x.std(0) / (10.0 ** (snr_db / 20.0))
        noise = rng.standard_normal(x.shape).astype(np.float32)
        x = x + noise * sigma.astype(np.float32)
    if drop_p > 0.0 and rng.random() < drop_p:
        ch = int(rng.integers(0, x.shape[1]))
        x[:, ch] = x[:, ch].mean()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return x, v


def mix_pair(x1, v1, x2, v2, mode: str, rng: np.random.Generator,
             cfg: AugmentConfig = AugmentConfig()) -> tuple[np.ndarray, np.ndarray]:
    n = len(x1)
    if n <= 1:
        return np.asarray(x1, np.float32), np.asarray(v1, np.uint8)
    if mode == "linear":
        lam = float(rng.uniform(cfg.lam[0], cfg.lam[1]))
        return _mix_two(x1, v1, x2, v2, lam)
    if mode == "nonlinear":
        return _mix_two(x1, v1, x2, v2, _nonlinear_curve(n, rng))
    if mode == "local":
        lo, hi = int(cfg.local_span[0]), int(cfg.local_span[1])
        hi = max(lo, min(hi, n))
        length = int(rng.integers(lo, hi + 1))
        a = int(rng.integers(0, max(1, n - length + 1)))
        b = min(n, a + length)
        lam = np.ones(n, np.float32)
        lam[a:b] = _nonlinear_curve(b - a, rng)
        return _mix_two(x1, v1, x2, v2, lam)
    raise ValueError("未知增强模式：%s" % mode)


class WindowAugmenter:
    """按配置决定是否增强，并执行对应模式。"""

    def __init__(self, cfg: AugmentConfig | dict | None = None):
        self.cfg = cfg if isinstance(cfg, AugmentConfig) else AugmentConfig.from_dict(cfg)
        modes = {k: float(v) for k, v in self.cfg.modes.items()
                 if k in MODES and float(v) > 0}
        if not modes:
            modes = {"linear": 1.0}
        total = sum(modes.values())
        self.modes = {k: v / total for k, v in modes.items()}
        self.names = list(self.modes)
        self.weights = np.asarray([self.modes[k] for k in self.names], np.float64)
        self.rng = np.random.default_rng(int(self.cfg.seed))

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enable and self.cfg.p > 0)

    def should_augment(self) -> bool:
        return bool(self.enabled and self.rng.random() < float(self.cfg.p))

    def choose_mode(self) -> str:
        return str(self.rng.choice(self.names, p=self.weights))

    def make(self, x1, v1, partners: list[tuple[np.ndarray, np.ndarray]]):
        """partners 至少 1 个；multi 时会按 multi_k 截取。

        mode=="light" 时忽略 partners，直接在 x1 上做时移/加噪/丢通道；
        mode=="mixup"（默认）保持原有的同类混合逻辑。
        """
        if self.cfg.mode == "light":
            return light_augment(x1, v1, self.cfg.light, self.rng)
        if not partners:
            return np.asarray(x1, np.float32), np.asarray(v1, np.uint8)
        mode = self.choose_mode()
        if mode == "multi":
            lo, hi = int(self.cfg.multi_k[0]), int(self.cfg.multi_k[1])
            k = int(self.rng.integers(max(2, lo), max(2, hi) + 1))
            k = min(k, len(partners) + 1)
            xs = [np.asarray(x1, np.float32)] + [np.asarray(p[0], np.float32)
                                                 for p in partners[:k - 1]]
            vs = [np.asarray(v1)] + [np.asarray(p[1]) for p in partners[:k - 1]]
            return mix_multi(xs, vs, self.rng)
        x2, v2 = partners[0]
        return mix_pair(x1, v1, x2, v2, mode, self.rng, self.cfg)
