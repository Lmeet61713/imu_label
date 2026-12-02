# -*- coding: utf-8 -*-
"""1D CBAM：channel attention + spatial attention。

输入/输出均为 [B, C, T]；channel attention 沿时间池化，spatial attention 沿通道池化。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelAttention1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, int(channels) // max(1, int(reduction)))
        self.mlp = nn.Sequential(
            nn.Conv1d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x [B,C,T]
        avg = x.mean(dim=2, keepdim=True)
        mx = x.amax(dim=2, keepdim=True)
        gate = self.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * gate


class SpatialAttention1d(nn.Module):
    def __init__(self, kernel: int = 7):
        super().__init__()
        pad = int(kernel) // 2
        self.conv = nn.Conv1d(2, 1, int(kernel), padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x [B,C,T]
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        gate = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * gate


class CBAM1d(nn.Module):
    """channel attention → spatial attention，顺序与 CBAM 原版一致。"""

    def __init__(self, channels: int, reduction: int = 16, kernel: int = 7):
        super().__init__()
        self.channel = ChannelAttention1d(channels, reduction)
        self.spatial = SpatialAttention1d(kernel)

    def forward(self, x):
        return self.spatial(self.channel(x))
