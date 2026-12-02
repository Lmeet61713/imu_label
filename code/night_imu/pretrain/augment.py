# -*- coding: utf-8 -*-
"""预训练数据增强：时间滚动 / 动态缩放 / 高斯噪声 / 通道丢弃。

输入输出均为物理量 [B,T,6]（前 3 列 acc(g)，后 3 列 gyro(dps)）。
- shift：时间轴循环滚动；
- scale：只缩放动态分量（减窗口均值后乘 s 再加回），不改变重力方向与均值；
- noise：按通道加高斯噪声，σ = 通道窗口 std / 10^(snr_db/20)；
- drop：以 drop_p 把某通道整窗置为该窗口均值。

`cfg["enable"]=false` 时完全跳过（返回原张量，不消耗随机数）。
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# 样本被判定需要增强后，每种增强独立生效的概率
_OP_PROB = 0.5


def augment_x6(x6: torch.Tensor, cfg: dict | None = None,
               generator: torch.Generator | None = None) -> torch.Tensor:
    """对物理量窗口做随机组合增强，返回同形状新张量。"""
    cfg = cfg or {}
    if not bool(cfg.get("enable", False)):
        return x6

    p = float(cfg.get("p", 0.5))
    max_shift = int(cfg.get("shift", 20))
    max_scale = float(cfg.get("max_scale", 0.1))
    snr_db = float(cfg.get("snr_db", 20.0))
    drop_p = float(cfg.get("drop_p", 0.1))

    B, T, C = x6.shape
    dev, dt = x6.device, x6.dtype
    if p <= 0.0 or B == 0:
        return x6

    def rand(shape):
        return torch.rand(shape, device=dev, dtype=dt, generator=generator)

    gate = rand((B,)) < p
    if not bool(gate.any()):
        return x6

    out = x6

    # shift：每个样本独立随机滚动
    if max_shift > 0:
        op = gate & (rand((B,)) < _OP_PROB)
        if bool(op.any()):
            shifts = torch.randint(-max_shift, max_shift + 1, (B,),
                                   device=dev, generator=generator)
            idx = (torch.arange(T, device=dev).view(1, -1)
                   - shifts.view(-1, 1)) % T
            rolled = torch.gather(
                out, 1, idx.unsqueeze(-1).expand(-1, -1, C))
            out = torch.where(op.view(-1, 1, 1), rolled, out)

    # scale：只缩放动态分量
    if max_scale > 0:
        op = gate & (rand((B,)) < _OP_PROB)
        if bool(op.any()):
            s = 1.0 + (rand((B, 1, 1)) * 2.0 - 1.0) * max_scale
            mu = out.mean(dim=1, keepdim=True)
            out = torch.where(op.view(-1, 1, 1), (out - mu) * s + mu, out)

    # noise：按通道 std 控制 SNR
    op = gate & (rand((B,)) < _OP_PROB)
    if bool(op.any()):
        sigma = out.std(dim=1, keepdim=True, unbiased=False) / (
            10.0 ** (snr_db / 20.0))
        noisy = out + torch.randn(out.shape, device=dev, dtype=dt,
                                  generator=generator) * sigma
        out = torch.where(op.view(-1, 1, 1), noisy, out)

    # drop：通道整窗置为窗口均值
    if drop_p > 0.0:
        op = gate & (rand((B,)) < drop_p)
        if bool(op.any()):
            ch = torch.randint(0, C, (B,), device=dev, generator=generator)
            mu = out.mean(dim=1, keepdim=True)
            sel = (F.one_hot(ch, C).to(dt).view(B, 1, C)
                   * op.to(dt).view(B, 1, 1))
            out = out * (1.0 - sel) + mu * sel

    # 数值兜底：合法输入下不会触发
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
