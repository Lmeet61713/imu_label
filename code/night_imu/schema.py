# -*- coding: utf-8 -*-
"""预训练常量：窗口、通道、patch。

数据层只存 6 个物理通道（acc g + gyro dps）；重力 3 通道在训练时由
`preprocess.channels.build_input_*` 从 acc 现算，valid 作为第 10 通道。
"""
from __future__ import annotations

SLOTS = 120                 # 2 s @ 60 Hz
FS = 60
SLOT_MS = 1000.0 / FS       # 16.666... ms

RAW_CHANNELS = 6
INPUT_CHANNELS = 9
CHANNEL_NAMES = (
    "acc_x", "acc_y", "acc_z",
    "gyro_x", "gyro_y", "gyro_z",
    "grav_x", "grav_y", "grav_z",
)
ACC_SLICE = slice(0, 3)
GYRO_SLICE = slice(3, 6)
GRAV_SLICE = slice(6, 9)

PATCH = 10                  # 10 点 = 1/6 s
N_PATCHES = SLOTS // PATCH  # 12

ACC_LSB_PER_G = 4096.0      # 11 月设备：±8 g 满量程
GYRO_LSB_PER_DPS = 16.384   # ±2000 dps 满量程
GRAVITY_WIN = 61            # ≈1 s 滑动平均
