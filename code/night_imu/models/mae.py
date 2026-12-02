# -*- coding: utf-8 -*-
"""MAE：masked patch 重建 + 重力/高频辅助头。

decoder 与辅助头只在预训练用，训练完丢弃；下游只用 TCNEncoder。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..schema import INPUT_CHANNELS, N_PATCHES, PATCH, SLOTS
from .tcn import TCNEncoder


def make_patch_mask(batch_size: int, n_patches: int = N_PATCHES,
                    ratio: float = 0.4, patch: int = PATCH,
                    device=None, generator=None,
                    block: int | None = None) -> torch.Tensor:
    """返回 [B, T] bool 的 patch 遮挡。

    block=None：旧行为，单个连续块，长度 = round(n_patches*ratio)；
    block=int ：每块长度，块数 = max(1, round(n_patches*ratio/block))，
                各块起点独立随机（尽量不重叠，重叠可接受）。
    """
    B = int(batch_size)
    if block is None:
        n_mask = int(round(n_patches * float(ratio)))
        n_mask = max(1, min(n_patches, n_mask))
        starts = torch.randint(
            0, n_patches - n_mask + 1, (B,),
            device=device, generator=generator,
        )
        ids = torch.arange(n_patches, device=device).view(1, -1)
        m = (ids >= starts.view(-1, 1)) & (ids < (starts + n_mask).view(-1, 1))
        return m.repeat_interleave(int(patch), dim=1).bool()

    block = max(1, min(int(n_patches), int(block)))
    n_blocks = max(1, int(round(n_patches * float(ratio) / block)))
    n_blocks = max(1, min(n_blocks, n_patches // block))
    n_cand = n_patches - block + 1
    n_blocks = min(n_blocks, n_cand)
    # 随机且互不相同的候选起点：先打乱所有起点再取前 n_blocks 个
    perm = torch.argsort(
        torch.rand(B, n_cand, device=device, generator=generator), dim=1)
    ids = torch.arange(n_patches, device=device).view(1, -1)
    m = torch.zeros(B, n_patches, dtype=torch.bool, device=device)
    for k in range(n_blocks):
        s = perm[:, k]
        m |= (ids >= s.view(-1, 1)) & (ids < (s + block).view(-1, 1))
    return m.repeat_interleave(int(patch), dim=1).bool()


def make_partition_masks(batch_size: int, n_patches: int = N_PATCHES,
                         block_patches: int = 4, patch: int = PATCH,
                         device=None, generator=None,
                         phase: str = "fixed") -> list[torch.Tensor]:
    """3-block 全覆盖：每个样本的 n_blocks 个 mask 正好划分全部 patch。

    phase="fixed"：所有样本从 patch 0 开始（0-4 / 5-9 / 10-14）；
    phase="random"：每个样本随机 patch 偏移，仍保证 3 块互补覆盖。
    """
    n_blocks = int(n_patches) // int(block_patches)
    if n_blocks * int(block_patches) != int(n_patches):
        raise ValueError("n_patches 必须能被 block_patches 整除")
    B = int(batch_size)
    if str(phase).lower() == "random":
        offsets = torch.randint(0, n_patches, (B,), device=device, generator=generator)
    else:
        offsets = torch.zeros(B, dtype=torch.long, device=device)
    ids = torch.arange(int(block_patches), device=device)
    out = []
    for k in range(n_blocks):
        idx = (offsets.view(-1, 1) + k * int(block_patches) + ids.view(1, -1)) % int(n_patches)
        m = torch.zeros(B, int(n_patches), dtype=torch.bool, device=device)
        m.scatter_(1, idx, True)
        out.append(m.repeat_interleave(int(patch), dim=1).bool())
    return out


class MAEDecoder(nn.Module):
    def __init__(self, width: int = 64, out_ch: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, out_ch, 1),
        )

    def forward(self, h):
        # h [B,T,width] → [B,T,out_ch]
        return self.net(h.transpose(1, 2)).transpose(1, 2)


class MAE(nn.Module):
    def __init__(self, encoder=None, in_ch: int = INPUT_CHANNELS, width: int = 64,
                 blocks: int = 5, kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        if encoder is None:
            encoder = TCNEncoder(in_ch, width, blocks, kernel, dropout)
        self.encoder = encoder
        width = int(getattr(encoder, "out_dim", width))
        self.decoder = MAEDecoder(width, out_ch=6)
        self.gravity_head = nn.Linear(width, 3)
        self.hf_head = nn.Linear(width, 1)
        self.n_patches = N_PATCHES
        self.patch = PATCH

    def forward(self, x9, mask_slots):
        h, pooled = self.encoder(x9)
        rec = self.decoder(h)
        grav = self.gravity_head(pooled)
        B, T, _ = h.shape
        if T != self.n_patches * self.patch:
            raise ValueError("T=%d 与 patch 切分不一致" % T)
        pf = h.reshape(B, self.n_patches, self.patch, -1).mean(dim=2)
        hf = self.hf_head(pf).squeeze(-1)
        return {"rec": rec, "grav": grav, "hf": hf, "hidden": h}


def patch_any(mask_slots: torch.Tensor, patch: int = PATCH,
              n_patches: int = N_PATCHES) -> torch.Tensor:
    """[B,T] → [B,n_patches]，patch 内任一点被遮即 True。"""
    B, T = mask_slots.shape
    if T != patch * n_patches:
        raise ValueError("T=%d 与 patch 切分不一致" % T)
    return mask_slots.reshape(B, n_patches, patch).any(dim=2)


def masked_loss(pred, target, mask):
    """mask [B,T] bool；pred/target [B,T,C]。"""
    m = mask.unsqueeze(-1).float()
    denom = m.sum().clamp_min(1.0) * pred.shape[-1]
    return (((pred - target) ** 2) * m).sum() / denom
