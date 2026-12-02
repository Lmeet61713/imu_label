# -*- coding: utf-8 -*-
"""纯 TCN + CBAM（channel + spatial 两个注意力）。"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..schema import INPUT_CHANNELS
from .cbam import CBAM1d
from .tcn import TCNEncoder


class TCNCBAMEncoder(nn.Module):
    """TCN 提取多尺度时序特征 → CBAM（channel + spatial）重加权。"""

    def __init__(self, in_ch: int = INPUT_CHANNELS, width: int = 64,
                 blocks: int = 5, kernel: int = 3, dropout: float = 0.1,
                 cbam_reduction: int = 16, cbam_kernel: int = 7):
        super().__init__()
        self.tcn = TCNEncoder(in_ch, width, blocks, kernel, dropout)
        self.cbam = CBAM1d(width, reduction=cbam_reduction, kernel=cbam_kernel)
        self.out_dim = width

    @property
    def receptive_field(self) -> int:
        return self.tcn.receptive_field

    def forward(self, x):
        h, _ = self.tcn(x)                       # [B,T,C]
        h = self.cbam(h.transpose(1, 2)).transpose(1, 2)
        pooled = h.mean(dim=1)
        return h, pooled
