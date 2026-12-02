# -*- coding: utf-8 -*-
"""encoder 工厂：tcn / cnn / tcn_tf / cnn_tf / tcn_cbam / gru / bigru / gru_tf / bigru_tf。"""
from __future__ import annotations

from .gru import GRUEncoder, GRUTransformerEncoder
from .tcn import TCNEncoder
from .tcn_cbam import TCNCBAMEncoder
from .tcn_tf import TCNTransformerEncoder


def build_encoder(name: str, in_ch: int = 9, width: int = 64, blocks: int = 5,
                  kernel: int = 3, dropout: float = 0.1,
                  nhead: int = 4, tf_layers: int = 2, ff_mult: int = 4,
                  cbam_reduction: int = 16, cbam_kernel: int = 7,
                  pool_segments: int = 1):
    key = str(name or "tcn").lower()
    if key == "tcn":
        return TCNEncoder(in_ch, width, blocks, kernel, dropout,
                          pool_segments=pool_segments)
    if key == "cnn":
        # 只去掉 dilation，其余结构/宽度/块数保持一致，作为受控消融
        return TCNEncoder(in_ch, width, blocks, kernel, dropout,
                          dilations=tuple([1] * int(blocks)),
                          pool_segments=pool_segments)
    if key in ("tcn_tf", "tcn_transformer", "tcntf"):
        return TCNTransformerEncoder(in_ch, width, blocks, kernel, dropout,
                                     nhead=nhead, tf_layers=tf_layers,
                                     ff_mult=ff_mult)
    if key in ("cnn_tf", "cnn_transformer", "cnntf"):
        return TCNTransformerEncoder(in_ch, width, blocks, kernel, dropout,
                                     nhead=nhead, tf_layers=tf_layers,
                                     ff_mult=ff_mult,
                                     base_dilations=tuple([1] * int(blocks)))
    if key in ("tcn_cbam", "tcncbam", "cbam"):
        return TCNCBAMEncoder(in_ch, width, blocks, kernel, dropout,
                              cbam_reduction=cbam_reduction,
                              cbam_kernel=cbam_kernel)
    if key == "gru":
        return GRUEncoder(in_ch, width, blocks, kernel, dropout,
                          bidirectional=False)
    if key in ("bigru", "bi_gru", "bigru_encoder"):
        # blocks 在 GRU 里是层数（建议 2，不要沿用 TCN 的 5）
        return GRUEncoder(in_ch, width, blocks, kernel, dropout,
                          bidirectional=True)
    if key == "gru_tf":
        return GRUTransformerEncoder(in_ch, width, blocks, kernel, dropout,
                                     bidirectional=False, nhead=nhead,
                                     tf_layers=tf_layers, ff_mult=ff_mult)
    if key in ("bigru_tf", "bi_gru_tf"):
        return GRUTransformerEncoder(in_ch, width, blocks, kernel, dropout,
                                     bidirectional=True, nhead=nhead,
                                     tf_layers=tf_layers, ff_mult=ff_mult)
    raise ValueError("未知 encoder：%s（可选 tcn / cnn / tcn_tf / cnn_tf / "
                     "tcn_cbam / gru / bigru / gru_tf / bigru_tf）" % name)
