# -*- coding: utf-8 -*-
"""组合模型：TCN 串联 Transformer（B2）。"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..schema import INPUT_CHANNELS, SLOTS
from .tcn import TCNEncoder


class TCNTransformerEncoder(nn.Module):
    """卷积底座（TCN/CNN）提取局部特征 → 2 层 Transformer 做全局交互。

    `base_dilations` 控制底座感受野：
      - None：1/2/4/8/16（TCN，RF 129）
      - (1,1,1,1,1)：无 dilation（CNN，RF 25）
    """

    def __init__(self, in_ch: int = INPUT_CHANNELS, width: int = 64,
                 blocks: int = 5, kernel: int = 3, dropout: float = 0.1,
                 nhead: int = 4, tf_layers: int = 2, ff_mult: int = 4,
                 base_dilations=None):
        super().__init__()
        self.tcn = TCNEncoder(in_ch, width, blocks, kernel, dropout,
                              dilations=base_dilations)
        self.pos = nn.Parameter(torch.zeros(1, SLOTS, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=int(nhead),
            dim_feedforward=int(width * ff_mult),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tf = nn.TransformerEncoder(layer, num_layers=int(tf_layers),
                                        enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out_dim = width

    @property
    def receptive_field(self) -> int:
        # Transformer 是全局的，这里返回 TCN 部分的 RF 作为参考
        return self.tcn.receptive_field

    def forward(self, x):
        h, _ = self.tcn(x)
        h = h + self.pos
        h = self.tf(h)
        h = self.norm(h)
        pooled = h.mean(dim=1)
        return h, pooled

if __name__ == '__main__':
    tcn_tf = TCNTransformerEncoder()
    x = torch.randn(4, SLOTS, INPUT_CHANNELS)
    h, pooled = tcn_tf(x)
    print(f"input:  {x.shape}")
    print(f"h:      {h.shape}")
    print(f"pooled: {pooled.shape}")
    print("-" * 50)
    print(tcn_tf)