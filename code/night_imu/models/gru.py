# -*- coding: utf-8 -*-
"""GRU encoder：Conv1d stem + (双向) GRU，作为 TCN 的 RNN 对照。

设计目标：
- 签名与 ``TCNEncoder`` 对齐（in_ch/width/blocks/kernel/dropout），
  可被 ``models.factory.build_encoder`` 与 MAE 预训练直接复用；
- ``blocks`` 解释为 GRU 层数（预训练/下游配置显式写 2，避免误用 TCN 的 5）；
- 输出与 TCN 一致：``forward(x) -> (h [B,T,out_dim], pooled [B,out_dim])``；
- 可选 ``bidirectional`` 与 ``gru_tf``（GRU 后接 2 层 Transformer）两种变体。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..schema import INPUT_CHANNELS, SLOTS


def _groups(width: int) -> int:
    for g in (8, 4, 2, 1):
        if width % g == 0:
            return g
    return 1


class GRUEncoder(nn.Module):
    """Conv stem + GRU（默认双向）。

    Args:
        in_ch: 输入通道（v6=9）。
        width: GRU hidden size；out_dim = width * (2 if bidirectional else 1)。
        blocks: GRU 层数（建议 2，不应沿用 TCN 的 5）。
        kernel: 预留给 stem 卷积（当前 stem 固定 k=5，与 TCN 对齐）。
        dropout: GRU 层间 dropout 与 stem 后 dropout（blocks=1 时 GRU dropout=0）。
        bidirectional: 是否双向。
    """

    def __init__(self, in_ch: int = INPUT_CHANNELS, width: int = 64,
                 blocks: int = 2, kernel: int = 3, dropout: float = 0.1,
                 bidirectional: bool = True):
        super().__init__()
        if int(blocks) < 1:
            raise ValueError("blocks（GRU 层数）必须 >= 1")
        self.width = int(width)
        self.blocks = int(blocks)
        self.kernel = int(kernel)
        self.bidirectional = bool(bidirectional)
        self.dropout = float(dropout)
        g = _groups(self.width)
        self.stem = nn.Sequential(
            nn.Conv1d(int(in_ch), self.width, 5, padding=2),
            nn.GroupNorm(g, self.width),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.gru = nn.GRU(
            self.width, self.width,
            num_layers=self.blocks,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=(self.dropout if self.blocks > 1 else 0.0),
        )
        self.out_dim = self.width * (2 if self.bidirectional else 1)
        self.norm = nn.LayerNorm(self.out_dim)

    @property
    def receptive_field(self) -> int:
        # RNN 在时间上全连接；返回窗口长度，仅用于日志/报告。
        return int(SLOTS)

    def forward(self, x: torch.Tensor):
        """x [B,T,C] → (h [B,T,out_dim], pooled [B,out_dim])。"""
        h = x.transpose(1, 2)                 # [B,C,T]
        h = self.stem(h)                      # [B,width,T]
        h = h.transpose(1, 2)                 # [B,T,width]
        h, _ = self.gru(h)                    # [B,T,out_dim]
        h = self.norm(h)
        pooled = h.mean(dim=1)
        return h, pooled


class GRUTransformerEncoder(nn.Module):
    """GRU + 位置编码 + 2 层 Transformer（可选变体，工厂名 gru_tf/bigru_tf）。"""

    def __init__(self, in_ch: int = INPUT_CHANNELS, width: int = 64,
                 blocks: int = 2, kernel: int = 3, dropout: float = 0.1,
                 bidirectional: bool = True, nhead: int = 4, tf_layers: int = 2,
                 ff_mult: int = 4):
        super().__init__()
        self.gru = GRUEncoder(in_ch, width, blocks, kernel, dropout,
                              bidirectional=bidirectional)
        d_model = self.gru.out_dim
        if d_model % int(nhead) != 0:
            raise ValueError("out_dim=%d 不能被 nhead=%d 整除" % (d_model, int(nhead)))
        self.pos = nn.Parameter(torch.zeros(1, SLOTS, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=int(nhead),
            dim_feedforward=int(d_model * int(ff_mult)),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tf = nn.TransformerEncoder(layer, num_layers=int(tf_layers),
                                        enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    @property
    def receptive_field(self) -> int:
        return int(SLOTS)

    def forward(self, x: torch.Tensor):
        h, _ = self.gru(x)
        h = self.tf(h + self.pos)
        h = self.norm(h)
        return h, h.mean(dim=1)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
