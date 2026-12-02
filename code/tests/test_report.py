# -*- coding: utf-8 -*-
"""HTML 报告生成：预训练/下游都能出页面、内嵌图、无外链。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from night_imu.report import render_cv, render_pretrain


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class TestReport(unittest.TestCase):
    def test_pretrain_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = root / "run"
            corpus = root / "corpus"
            run.mkdir(); corpus.mkdir()
            (corpus / "audit.json").write_text(json.dumps({
                "n_windows": 100, "n_sessions": 2, "split_counts": {"train": 90, "val": 10},
                "n_excluded_labeled": 5, "n_1105_windows": 20,
                "per_source": {"normal": 80, "annot1105": 20},
            }), encoding="utf-8")
            (run / "config.json").write_text(json.dumps({
                "data": {"out_dir": str(corpus)},
                "pretrain": {"early_stop": True, "patience": 12, "min_delta": 0.0001},
                "model": {"encoder": "tcn"},
            }), encoding="utf-8")
            rows = []
            for e in range(1, 4):
                rows.append({"epoch": e, "train_loss": 1.0 / e, "lr": 0.001,
                             "sec": 1.0,
                             "val": {"masked_mse": 0.5 / e, "r2": 0.5 + e * 0.05,
                                     "gravity_mse": 0.1 / e, "hf_mse": 0.2 / e,
                                     "per_channel_r2": [0.8, 0.7, 0.6, 0.3, 0.2, 0.1],
                                     "n_positions": 1000}})
            rows.append({"event": "early_stop", "epoch": 4, "best_epoch": 3})
            _write_jsonl(run / "train_log.jsonl", rows)
            (run / "best.json").write_text(json.dumps({
                "epoch": 3, "masked_mse": 0.2, "r2": 0.65, "gravity_mse": 0.03,
                "hf_mse": 0.06, "n_positions": 1000,
                "per_channel_r2": [0.8, 0.7, 0.6, 0.3, 0.2, 0.1],
            }), encoding="utf-8")
            out = render_pretrain(run, root / "p.html", done=True)
            text = Path(out).read_text(encoding="utf-8")
            self.assertIn("预训练报告", text)
            self.assertIn("data:image/png;base64,", text)
            self.assertIn("早停", text)
            self.assertNotIn("http://", text)
            self.assertNotIn("https://", text)

    def test_cv_report(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cv = root / "cv"
            cv.mkdir()
            folds = []
            for i, short in enumerate(("0005", "0006"), start=1):
                fold_dir = cv / short / "baseline6"
                fold_dir.mkdir(parents=True)
                _write_jsonl(fold_dir / "train_log.jsonl", [
                    {"epoch": 1, "train_loss": 1.2,
                     "val": {"macro_f1": 0.2, "micro_f1": 0.3}},
                    {"epoch": 2, "train_loss": 1.0,
                     "val": {"macro_f1": 0.4, "micro_f1": 0.5}},
                ])
                rec = {
                    "fold": i, "test_short": short, "test_support": 10,
                    "val_short": "0007", "val_reason": "unused_supported",
                    "best_epoch": 2, "stopped_epoch": 0,
                    "test": {"macro_f1": 0.3 + i * 0.1, "micro_f1": 0.4,
                             "exact_match": 0.5},
                }
                folds.append(rec)
                (cv / short / "fold.json").write_text(json.dumps(rec), encoding="utf-8")
            summary = {
                "n_folds": 2, "label_set": "six", "epochs_max": 60, "patience": 10,
                "min_val_support": 10, "cv_rule": "test 轮换",
                "augment": {"enable": True, "p": 0.5},
                "test_macro_f1_mean": 0.45, "test_macro_f1_std": 0.05,
                "support_weighted_macro_f1": 0.45, "total_test_samples": 20,
                "pooled_confusion": [[5, 1], [2, 12]],
                "folds": folds,
            }
            (cv / "cv_summary.json").write_text(json.dumps(summary), encoding="utf-8")
            out = render_cv(cv, root / "cv.html", done=True)
            text = Path(out).read_text(encoding="utf-8")
            self.assertIn("下游 CV 报告", text)
            self.assertIn("macro-F1", text)
            self.assertIn("混淆矩阵", text)
            self.assertIn("data:image/png;base64,", text)
            self.assertNotIn("http://", text)

    def test_cv_waiting_when_empty(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cv = root / "cv"; cv.mkdir()
            out = render_cv(cv, root / "cv.html", done=False)
            text = Path(out).read_text(encoding="utf-8")
            self.assertIn("等待第一折", text)
            self.assertIn("refresh", text)


if __name__ == "__main__":
    unittest.main()
