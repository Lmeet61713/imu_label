# -*- coding: utf-8 -*-
"""下游模型：工业六轴基线 / 左右分段模块。"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..labels import NUM_CLASSES
from ..models.factory import build_encoder

BOUNDARY_BINS = 20
BOUNDARY_CLASSES = BOUNDARY_BINS + 1  # + Null


def _encoder_kwargs(cfg: dict) -> dict:
    return {
        "in_ch": int(cfg.get("in_ch", 10)),
        "width": int(cfg.get("width", 64)),
        "blocks": int(cfg.get("blocks", 5)),
        "kernel": int(cfg.get("kernel", 3)),
        "dropout": float(cfg.get("dropout", 0.1)),
        "nhead": int(cfg.get("nhead", 4)),
        "tf_layers": int(cfg.get("tf_layers", 2)),
        "ff_mult": int(cfg.get("ff_mult", 4)),
        "cbam_reduction": int(cfg.get("cbam_reduction", 16)),
        "cbam_kernel": int(cfg.get("cbam_kernel", 7)),
        "pool_segments": int(cfg.get("pool_segments", 1)),
    }


def build_encoder_for_downstream(cfg: dict) -> nn.Module:
    name = str(cfg.get("encoder", "tcn"))
    return build_encoder(name, **_encoder_kwargs(cfg))


def load_encoder_weights(encoder: nn.Module, path: str | Path | None) -> None:
    if not path:
        return
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError("encoder_ckpt 不存在：%s" % p)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    encoder.load_state_dict(sd, strict=True)


class BaselineClassifier(nn.Module):
    """工业六轴基线：encoder → mean z → 10 类多标签 logits。"""

    def __init__(self, encoder: nn.Module, num_classes: int = NUM_CLASSES,
                 dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        width = int(getattr(encoder, "out_dim", 64))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x9: torch.Tensor) -> dict:
        _, z = self.encoder(x9)
        return {"logits": self.head(self.drop(z)), "z": z}


class SplitLRModel(nn.Module):
    """左右分段：frame boundary (20 bins + Null) + left/right 分类。"""

    def __init__(self, encoder: nn.Module, num_classes: int = NUM_CLASSES,
                 dropout: float = 0.1, boundary_kernel: int = 3):
        super().__init__()
        self.encoder = encoder
        width = int(getattr(encoder, "out_dim", 64))
        self.drop = nn.Dropout(dropout)
        self.boundary_conv = nn.Conv1d(width, 1, int(boundary_kernel),
                                       padding=int(boundary_kernel) // 2)
        self.null_head = nn.Linear(width, 1)
        self.left_head = nn.Linear(width, num_classes)
        self.right_head = nn.Linear(width, num_classes)

    def forward(self, x9: torch.Tensor) -> dict:
        h, z = self.encoder(x9)
        B, T, _ = h.shape
        if T != BOUNDARY_BINS * 6:
            raise ValueError("T=%d 与 boundary bins 不一致" % T)
        frame = self.boundary_conv(h.transpose(1, 2)).squeeze(1)  # B,T
        bins = torch.logsumexp(frame.reshape(B, BOUNDARY_BINS, 6), dim=2)
        null = self.null_head(self.drop(z))
        boundary = torch.cat([bins, null], dim=1)  # B,21
        z = self.drop(z)
        return {
            "boundary": boundary,
            "left": self.left_head(z),
            "right": self.right_head(z),
            "z": z,
        }


def build_downstream_model(cfg: dict, mode: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    encoder = build_encoder_for_downstream(cfg)
    load_encoder_weights(encoder, cfg.get("encoder_ckpt"))
    if bool(cfg.get("freeze_encoder", False)):
        for p in encoder.parameters():
            p.requires_grad = False
    if mode == "baseline6":
        return BaselineClassifier(encoder, int(num_classes), float(cfg.get("dropout", 0.1)))
    if mode == "split_lr":
        return SplitLRModel(encoder, int(num_classes), float(cfg.get("dropout", 0.1)))
    raise ValueError("未知 downstream mode：%s" % mode)
