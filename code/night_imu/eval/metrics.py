# -*- coding: utf-8 -*-
"""预训练评估：masked MSE / R²。"""
from __future__ import annotations

import torch


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    """mask [B,T] bool；pred/target [B,T,C]。"""
    m = mask.unsqueeze(-1).float()
    denom = (m.sum() * pred.shape[-1]).clamp_min(1.0)
    return float((((pred.float() - target.float()) ** 2) * m).sum() / denom)


def _flat(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    if pred.dim() == mask.dim() + 1:
        m = mask.unsqueeze(-1).expand_as(pred).bool()
    elif pred.shape == mask.shape:
        m = mask.bool()
    else:
        raise ValueError("pred/mask 形状不匹配：%s vs %s"
                         % (tuple(pred.shape), tuple(mask.shape)))
    return pred.float()[m], target.float()[m]


def r2(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    p, t = _flat(pred, target, mask)
    if p.numel() == 0:
        return float("nan")
    ss_res = ((p - t) ** 2).sum()
    ss_tot = ((t - t.mean()) ** 2).sum().clamp_min(1e-8)
    return float(1.0 - ss_res / ss_tot)


def per_channel_r2(pred: torch.Tensor, target: torch.Tensor,
                   mask: torch.Tensor) -> list[float]:
    out = []
    for c in range(pred.shape[-1]):
        out.append(r2(pred[..., c], target[..., c], mask))
    return out
