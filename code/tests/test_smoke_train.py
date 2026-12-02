# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from night_imu.data.corpus import build_corpus
from night_imu.pretrain.train import train

AXES = ("ax", "ay", "az", "gx", "gy", "gz")


def _write_session(path: Path, start_ms: int, seconds: int = 20, fs: int = 60):
    t = np.rint(np.arange(0, seconds * 1000, 1000.0 / fs)).astype(np.int64) + start_ms
    rng = np.random.default_rng(0)
    x = rng.integers(-2000, 2000, size=(len(t), 6))
    df = pd.DataFrame({"t_ms": t})
    for i, a in enumerate(AXES):
        df[a] = x[:, i].astype(np.int32)
    df.to_csv(path, index=False, encoding="utf-8-sig")


class TestSmokeTrain(unittest.TestCase):
    def test_smoke(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            root = Path(td)
            sess = root / "sessions"
            sess.mkdir()
            _write_session(sess / "20261101_000000.csv", 1_700_000_000_000)
            _write_session(sess / "20261102_000000.csv", 1_700_000_100_000)
            cfg = {
                "seed": 0,
                "device": "cpu",
                "require_cuda": False,
                "data": {
                    "sessions_dir": str(sess),
                    "sessions_glob": "*.csv",
                    "out_dir": str(root / "corpus"),
                    "val_sessions": ["20261102_000000"],
                    "min_valid": 30,
                    "stride_ms": 1000,
                    "gravity_win": 61,
                    "exclude_annot_glob": "",
                },
                "model": {"in_ch": 9, "width": 16, "blocks": 2,
                          "kernel": 3, "dropout": 0.0},
                "pretrain": {
                    "epochs": 1, "batch_size": 8, "lr": 0.001,
                    "weight_decay": 0.0, "mask_ratio": 0.4,
                    "aux_gravity": 0.0, "aux_hf": 0.0,
                    "amp": False, "grad_clip": 0.0, "num_workers": 0,
                    "val_batches": 1,
                },
                "out_dir": str(root / "run"),
            }
            audit = build_corpus(cfg, verbose=False)
            self.assertGreater(audit["n_windows"], 10)
            res = train(cfg, smoke=True)
            out = Path(res["out_dir"])
            self.assertTrue((out / "encoder.pt").exists())
            self.assertTrue((out / "best.json").exists())
            sd = torch.load(out / "encoder.pt", map_location="cpu", weights_only=True)
            self.assertTrue(any(k.startswith("stem") for k in sd))


if __name__ == "__main__":
    unittest.main()
