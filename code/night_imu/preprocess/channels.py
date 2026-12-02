# -*- coding: utf-8 -*-
"""通道：LSB→g/dps、缺失槽线性填充、重力、归一化。

v6 起不再有 valid 通道：
- npy 只存 6 个物理通道，缺失槽为 NaN（精确记录哪些槽没有采样点）；
- Dataset 在送入模型前用 `fill_missing` 按槽位线性插值填满；
- 模型输入 9 通道 = acc3 + gyro3 + gravity3。
"""
from __future__ import annotations

import numpy as np

from ..schema import (
    ACC_LSB_PER_G,
    GYRO_LSB_PER_DPS,
    GRAVITY_WIN,
    N_PATCHES,
    PATCH,
)


def to_physical(x_raw: np.ndarray) -> np.ndarray:
    """int LSB [N,6] → float32：acc g、gyro dps。"""
    x = np.asarray(x_raw, np.float64).copy()
    x[:, :3] /= ACC_LSB_PER_G
    x[:, 3:6] /= GYRO_LSB_PER_DPS
    return x.astype(np.float32)


def fill_missing(x6: np.ndarray) -> np.ndarray:
    """按槽位线性插值填 NaN；首尾缺失用最近值延拓，整列缺失补 0。"""
    x = np.asarray(x6, np.float64).copy()
    n = x.shape[0]
    if n == 0:
        return x.astype(np.float32)
    idx = np.arange(n)
    for c in range(x.shape[1]):
        col = x[:, c]
        ok = ~np.isnan(col)
        if ok.all():
            continue
        if not ok.any():
            x[:, c] = 0.0
            continue
        if int(ok.sum()) == 1:
            x[:, c] = col[ok][0]
            continue
        x[:, c] = np.interp(idx, idx[ok], col[ok])
    return x.astype(np.float32)


def moving_average(x: np.ndarray, win: int = GRAVITY_WIN) -> np.ndarray:
    """居中滑动平均 [T,C]（边缘按可用点平均）。"""
    x = np.asarray(x, np.float64)
    T, C = x.shape
    win = int(win)
    if win < 1:
        raise ValueError("win 必须 >= 1")
    pad = win // 2
    xp = np.zeros((T + 2 * pad, C), np.float64)
    xp[pad:pad + T] = x
    cx = np.concatenate([np.zeros((1, C)), np.cumsum(xp, axis=0)], axis=0)
    num = cx[win:] - cx[:-win]
    if num.shape[0] != T:
        start = max(0, (num.shape[0] - T) // 2)
        num = num[start:start + T]
    # 边缘的有效计数（窗口内实际存在的点数）
    ones = np.ones(T, np.float64)
    op = np.zeros(T + 2 * pad, np.float64)
    op[pad:pad + T] = ones
    co = np.concatenate([[0.0], np.cumsum(op)])
    den = co[win:] - co[:-win]
    if den.shape[0] != T:
        start = max(0, (den.shape[0] - T) // 2)
        den = den[start:start + T]
    return num / np.clip(den, 1e-6, None)[:, None]


def build_input_np(x6: np.ndarray, win: int = GRAVITY_WIN) -> np.ndarray:
    """[T,6] 物理量（已填充）→ [T,9]：acc/gyro + gravity。"""
    x6 = np.asarray(x6, np.float32)
    if np.isnan(x6).any():
        raise ValueError("build_input_np 需要先 fill_missing")
    grav = moving_average(x6[:, :3], win).astype(np.float32)
    return np.concatenate([x6, grav], axis=1).astype(np.float32)


def normalize_np(x9: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    y = np.asarray(x9, np.float32).copy()
    y[..., :9] = (y[..., :9] - np.asarray(mean, np.float32)[:9]) / np.asarray(std, np.float32)[:9]
    return y


# ------------------------------------------------- v4/v5 历史口径（推理兼容）
# v2–v5 的模型输入是 10 通道 = acc3 + gyro3 + gravity3 + valid1；
# 旧 Dataset 的装配顺序为：
#   x10 = build_input_np(x6, valid)      # masked 重力 + valid 通道
#   x10 = normalize_np(x10, mean, std)   # 只归一化前 9 通道
#   x10 = x10 * valid[:, None]           # 无效槽最终置 0
# 这里按旧实现逐式保留，供「旧 checkpoint 推理」使用；新训练/新语料不要用。
def masked_moving_average(x: np.ndarray, valid: np.ndarray,
                          win: int = GRAVITY_WIN) -> np.ndarray:
    """v4/v5 口径：带 mask 的居中滑动平均（只在有效点上平均），[T,C]。

    x 允许包含无效槽的任意占位值（旧代码为 0 填充），这些位置由 valid=0 排除。
    """
    x = np.asarray(x, np.float64)
    valid = np.asarray(valid, np.float64)
    T, C = x.shape
    win = int(win)
    if win < 1:
        raise ValueError("win 必须 >= 1")
    pad = win // 2
    xp = np.zeros((T + 2 * pad, C), np.float64)
    xp[pad:pad + T] = x * valid[:, None]
    vp = np.zeros(T + 2 * pad, np.float64)
    vp[pad:pad + T] = valid
    cx = np.concatenate([np.zeros((1, C)), np.cumsum(xp, axis=0)], axis=0)
    cv = np.concatenate([np.zeros(1), np.cumsum(vp)], axis=0)
    num = cx[win:] - cx[:-win]
    den = cv[win:] - cv[:-win]
    # 奇数 win 时长度正好 T；偶数 win 多 1 个，居中裁掉
    if num.shape[0] != T:
        start = max(0, (num.shape[0] - T) // 2)
        num = num[start:start + T]
        den = den[start:start + T]
    return num / np.clip(den, 1e-6, None)[:, None]


def build_input_np_legacy10(x6: np.ndarray, valid: np.ndarray,
                            win: int = GRAVITY_WIN) -> np.ndarray:
    """v4/v5 口径：[T,6]（缺失槽 0 填充）+ [T] valid(0/1) → [T,10]。"""
    x6 = np.asarray(x6, np.float32)
    valid = np.asarray(valid, np.float32)
    grav = masked_moving_average(x6[:, :3], valid, win).astype(np.float32)
    return np.concatenate([x6, grav, valid[:, None]], axis=1).astype(np.float32)


def normalize_np_legacy10(x10: np.ndarray, mean: np.ndarray, std: np.ndarray,
                          valid: np.ndarray) -> np.ndarray:
    """v4/v5 口径：前 9 通道归一化，随后整行乘以 valid（无效槽置 0）。"""
    y = normalize_np(x10, mean, std)
    return y * np.asarray(valid, np.float32)[:, None]


def compute_stats(windows: np.ndarray, win: int = GRAVITY_WIN) -> dict:
    """在 train 窗上统计 9 通道 mean/std（先把 NaN 线性填好）。"""
    s = np.zeros(9, np.float64)
    ss = np.zeros(9, np.float64)
    n = 0
    for x6 in windows:
        x9 = build_input_np(fill_missing(x6), win).astype(np.float64)
        s += x9.sum(0)
        ss += (x9 ** 2).sum(0)
        n += len(x9)
    if n == 0:
        raise ValueError("没有数据，无法统计")
    mean = s / n
    var = np.maximum(ss / n - mean ** 2, 1e-8)
    std = np.sqrt(var)
    return {
        "channels": [f"ch{i}" for i in range(9)],
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "n_values": int(n),
        "gravity_win": int(win),
    }


# ------------------------------------------------------------------ torch
def build_input_torch(x6, win: int = GRAVITY_WIN):
    """[B,T,6] 已填充 → [B,T,9]。"""
    import torch
    import torch.nn.functional as F

    x6 = x6.float()
    k = torch.ones(3, 1, win, device=x6.device, dtype=x6.dtype) / float(win)
    grav = F.conv1d(x6[..., :3].transpose(1, 2), k, padding=win // 2, groups=3).transpose(1, 2)
    return torch.cat([x6, grav], dim=-1)


def normalize_torch(x9, mean, std):
    import torch
    y = x9.clone()
    y[..., :9] = (y[..., :9] - mean[:9]) / std[:9]
    return y


def normalize_x6_torch(x6, mean, std):
    return (x6 - mean[:6]) / std[:6]


def lowpass_torch(x6, win: int = GRAVITY_WIN):
    """6 通道滑动平均，[B,T,6]。"""
    import torch
    import torch.nn.functional as F

    x6 = x6.float()
    k = torch.ones(6, 1, win, device=x6.device, dtype=x6.dtype) / float(win)
    return F.conv1d(x6.transpose(1, 2), k, padding=win // 2, groups=6).transpose(1, 2)


def gravity_target_torch(x6, win: int = GRAVITY_WIN):
    """窗内重力均值 [B,3]。"""
    x9 = build_input_torch(x6, win)
    return x9[..., 6:9].mean(1)


def hf_target_torch(x6, win: int = GRAVITY_WIN,
                    patch: int = PATCH, n_patches: int = N_PATCHES):
    """每 patch 的 high-pass RMS（log1p），[B,12]。"""
    import torch

    low = lowpass_torch(x6, win)
    hp = x6.float() - low
    B, T, C = hp.shape
    if T != patch * n_patches:
        raise ValueError("T=%d 与 patch*n_patches=%d 不一致" % (T, patch * n_patches))
    p = hp.reshape(B, n_patches, patch, C)
    rms = torch.sqrt((p * p).mean(dim=(2, 3)) + 1e-8)
    return torch.log1p(rms)


def prepare_masked_input(x6, mask, mean, std, win: int = GRAVITY_WIN):
    """预训练输入：被遮槽清零 → 算重力 → 归一化 → 再清零被遮槽。"""
    keep = (~mask).float().unsqueeze(-1)
    x6in = x6.float() * keep
    x9 = build_input_torch(x6in, win)
    x9 = normalize_torch(x9, mean, std)
    return x9 * keep
