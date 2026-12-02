# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from night_imu.data.npy import audit_corpus, load_corpus, save_corpus


class TestNpy(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "corpus"
            n = 8
            windows = np.random.randn(n, 120, 6).astype(np.float32)
            windows[0, -4:, :] = np.nan
            meta = pd.DataFrame({
                "win_id": np.arange(n),
                "session": ["s1"] * n,
                "seg_id": [0] * n,
                "t0_ms": np.arange(n) * 1000,
                "row_start": np.arange(n),
                "n_valid": [116] + [120] * (n - 1),
                "n_missing": [4] + [0] * (n - 1),
                "split": ["train"] * n,
            })
            stats = {"mean": [0.0] * 9, "std": [1.0] * 9}
            audit = {"n_windows": n}
            save_corpus(out, windows, meta, stats, audit)
            d = load_corpus(out, mmap=False)
            self.assertEqual(tuple(d["windows"].shape), (n, 120, 6))
            self.assertEqual(str(d["windows"].dtype), "float32")
            self.assertEqual(len(d["meta"]), n)
            checks = audit_corpus(out, verbose=False)
            self.assertTrue(checks["missing_matches_meta"])
            self.assertEqual(checks["n_missing_slots"], 4)
            self.assertFalse(checks["has_1105_unlabeled"])
            self.assertEqual(checks["n_1105_windows"], 0)
            self.assertTrue(checks["shape_ok"])


if __name__ == "__main__":
    unittest.main()
