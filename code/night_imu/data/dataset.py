# -*- coding: utf-8 -*-
"""torch Dataset：读 npy 语料，缺失槽在 __getitem__ 里线性填充。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from ..preprocess.channels import fill_missing


class CorpusDataset(Dataset):
    def __init__(self, corpus_dir: str | Path, split: str = "train"):
        d = Path(corpus_dir)
        self.windows = np.load(d / "windows.npy", mmap_mode="r", allow_pickle=False)
        meta = pd.read_csv(d / "meta.csv", encoding="utf-8-sig")
        self.meta = meta.reset_index(drop=True)
        self.indices = np.nonzero(self.meta["split"].to_numpy() == split)[0]
        self.split = split

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        x6 = fill_missing(np.array(self.windows[j], dtype=np.float32, copy=True))
        return torch.from_numpy(x6)


def make_loader(ds: Dataset, batch_size: int, shuffle: bool,
                num_workers: int = 0) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(num_workers),
        pin_memory=True,
        drop_last=False,
    )


def take_subset(ds: Dataset, n: int) -> Subset:
    n = min(int(n), len(ds))
    return Subset(ds, list(range(n)))
