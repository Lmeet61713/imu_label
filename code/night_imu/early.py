# -*- coding: utf-8 -*-
"""早停：监控一个标量指标，连续 patience 轮无改善则停止。"""
from __future__ import annotations


class EarlyStopper:
    """mode="max" 越大越好（F1），mode="min" 越小越好（MSE）。"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = "max"):
        if mode not in ("min", "max"):
            raise ValueError("mode 必须是 min 或 max")
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best = None
        self.best_step = -1
        self.bad = 0
        self.stopped = False

    def improved(self, value: float) -> bool:
        value = float(value)
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float, step: int | None = None) -> bool:
        """喂入当前值；返回 True 表示应当停止。"""
        value = float(value)
        if self.improved(value):
            self.best = value
            if step is not None:
                self.best_step = int(step)
            self.bad = 0
            return False
        self.bad += 1
        self.stopped = self.bad >= self.patience
        return self.stopped
