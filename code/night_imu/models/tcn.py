# -*- coding: utf-8 -*-
"""TCN encoder：dilated Conv1d + 残差，感受野覆盖 2 s。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import INPUT_CHANNELS


def _groups(width: int) -> int:
    for g in (8, 4, 2, 1):
        if width % g == 0:
            return g
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, width: int, kernel: int = 3, dilation: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        g = _groups(width)
        self.conv1 = nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(g, width)
        self.conv2 = nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)
        self.norm2 = nn.GroupNorm(g, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return F.gelu(x + h)


class TCNEncoder(nn.Module):
    def __init__(self, in_ch: int = INPUT_CHANNELS, width: int = 64,
                 blocks: int = 5, kernel: int = 3, dropout: float = 0.1,
                 dilations=None, pool_segments: int = 1):
        super().__init__()
        if blocks < 1:
            raise ValueError("blocks 必须 >= 1")
        self.width = int(width)
        self.blocks = int(blocks)
        self.kernel = int(kernel)
        if dilations is None:
            dilations = tuple(2 ** i for i in range(blocks))
        self.dilations = tuple(int(d) for d in dilations)
        if len(self.dilations) != self.blocks:
            raise ValueError("dilations 长度必须等于 blocks")
        g = _groups(width)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, width, 5, padding=2),
            nn.GroupNorm(g, width),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [ResidualBlock(width, kernel, d, dropout) for d in self.dilations]
        )
        # 多段池化：把 T 切成 pool_segments 段分别取均值再拼接，保留粗略时序结构。
        # 纯无参操作，不增加任何权重，因此可复用已预训练的卷积 encoder.pt。
        self.pool_segments = max(1, int(pool_segments))
        self.out_dim = width * self.pool_segments

    @property
    def receptive_field(self) -> int:
        # stem k=5 + 每块 2 个 k=3 conv
        rf = 5
        for d in self.dilations:
            rf += 2 * (self.kernel - 1) * d
        return rf

    def forward(self, x):
        """x [B,T,C] → (h [B,T,width], pooled [B,width])。"""
        h = x.transpose(1, 2)
        h = self.stem(h)
        for layer in self.layers:
            h = layer(h)
        h = h.transpose(1, 2)
        if self.pool_segments == 1:
            pooled = h.mean(dim=1)
        else:
            # [B,T,width] -> [B,width,T] -> [B,width,K] -> [B,width*K]
            pooled = F.adaptive_avg_pool1d(
                h.transpose(1, 2), self.pool_segments).flatten(1)
        return h, pooled


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
