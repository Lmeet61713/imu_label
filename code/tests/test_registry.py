# -*- coding: utf-8 -*-
"""④/⑤ 模型产物发现（registry）单测：合成目录树 + 真实项目 smoke。"""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

from night_imu.downstream import registry

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, bytes):
        path.write_bytes(obj)
    elif isinstance(obj, str):
        path.write_text(obj, encoding="utf-8")
    else:
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _downstream_cfg(label_set="five_merge_sit_stand", encoder="tcn", in_ch=9,
                    num_classes=5, encoder_ckpt="artifacts/pretrain/tcn_v6/encoder.pt",
                    freeze=False) -> dict:
    mode_cfg = {"encoder": encoder, "in_ch": in_ch, "width": 64, "blocks": 5,
                "kernel": 3, "dropout": 0.1,
                "encoder_ckpt": encoder_ckpt, "freeze_encoder": freeze}
    return {
        "config": {
            "data_dir": "posttrain/data/frozen_v6/downstream",
            "downstream": {"label_set": label_set, "epochs": 60, "patience": 15},
            "modes": {"baseline6": mode_cfg},
        },
        "mode": "baseline6",
        "mode_cfg": mode_cfg,
        "label_set": label_set,
        "num_classes": num_classes,
        "loss": "ce",
        "video_split": {"v_train": "train", "v_test": "test"},
    }


def _fold(cfg_dir: Path, cfg: dict, fixed=0.5, support=10, test_video="v_test") -> None:
    _write(cfg_dir / "config.json", cfg)
    (cfg_dir / "best.pt").write_bytes(b"fake")
    _write(cfg_dir / "test.json", {"macro_f1": 0.4, "n_samples": support,
                                   "per_class_f1": [0.5] * 5})
    fold_dir = cfg_dir.parent
    _write(fold_dir / "fold.json", {
        "fold": 1, "test_video": test_video, "test_support": support,
        "best_epoch": 7, "test": {"macro_f1_fixed": fixed, "n_samples": support,
                                  "per_class_f1": [fixed] * 5},
    })


class TestRegistrySynthetic(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        r = self.root

        # 语料 / 下游 stats
        _write(r / "artifacts/corpus_v6/stats.json", {"mean": [0.0] * 9, "std": [1.0] * 9})
        _write(r / "posttrain/data/frozen_v6/downstream/stats.json",
               {"mean": [0.0] * 9, "std": [1.0] * 9})
        _write(r / "artifacts/pretrain/tcn_v6/encoder.pt", b"fake")

        # CV 折 checkpoint + 汇总
        cfg = _downstream_cfg()
        _fold(r / "posttrain/runs/exp_a/variant_a/0007/baseline6", cfg, fixed=0.42, support=10)
        _write(r / "posttrain/runs/exp_a/variant_a/cv_summary.json", {
            "label_set": "five_merge_sit_stand", "n_folds": 3,
            "pooled_confusion": [[5, 0, 0, 0, 0], [0, 4, 1, 0, 0], [0, 0, 9, 1, 0],
                                 [0, 0, 1, 8, 0], [0, 0, 0, 0, 5]],
            "test_macro_f1_mean": 0.9, "total_test_samples": 31,
            "folds": [
                {"test_video": "v0", "test_support": 0, "test": {"score": -1.0}},
                {"test_video": "v1", "test_support": 10,
                 "test": {"macro_f1_fixed": 0.4, "macro_f1": 0.5, "n_samples": 10,
                          "per_class_f1": [0.4] * 5}},
                {"test_video": "v2", "test_support": 20,
                 "test": {"macro_f1_fixed": 0.6, "macro_f1": 0.7, "n_samples": 20,
                          "per_class_f1": [0.6] * 5}},
            ],
        })

        # 单跑（无 fold 目录）
        _write(r / "posttrain/runs/single_exp/baseline6/config.json",
               _downstream_cfg(label_set="six", num_classes=6))
        (r / "posttrain/runs/single_exp/baseline6/best.pt").write_bytes(b"fake")
        _write(r / "posttrain/runs/single_exp/baseline6/test.json",
               {"macro_f1": 0.1, "n_samples": 30, "per_class_f1": [0.1] * 6})

        # 预训练
        _write(r / "artifacts/pretrain/tcn_demo/config.json", {
            "model": {"encoder": "tcn", "in_ch": 9},
            "pretrain": {"epochs": 80},
            "data": {"out_dir": "artifacts/corpus_v6"},
        })
        _write(r / "artifacts/pretrain/tcn_demo/best.json", {
            "epoch": 5, "r2": 0.5, "masked_mse": 0.4,
            "per_channel_r2": [0.4, 0.5, 0.6, 0.4, 0.5, 0.6],
        })

        # 旧下游产物
        _write(r / "artifacts/downstream_runs/baseline6/config.json", {
            "config": {"data_dir": "artifacts/downstream_v1"},
            "mode": "baseline6",
            "mode_cfg": {"encoder": "tcn", "in_ch": 10, "encoder_ckpt": "artifacts/pretrain/tcn_v4/encoder.pt"},
        })
        (r / "artifacts/downstream_runs/baseline6/best.pt").write_bytes(b"fake")
        _write(r / "artifacts/downstream_runs/baseline6/test.json",
               {"macro_f1": 0.02, "n_samples": 200, "per_class_f1": [0.02] * 10})

        # 机器学习（未来约定）
        _write(r / "artifacts/ml/rf_demo/metrics.json", {
            "model": "RandomForest", "trained_at": "2026-11-20 10:00",
            "metrics": {"accuracy": 0.8, "f1": 0.7},
        })

    def tearDown(self):
        self._td.cleanup()

    def test_discover_models(self):
        models = registry.discover_models(self.root)
        kinds = {(m["run"], m["fold"]): m for m in models}
        cv = [m for m in models if m["run"] == "exp_a"]
        self.assertEqual(len(cv), 1)
        m = cv[0]
        self.assertEqual(m["fold"], "0007")
        self.assertEqual(m["variant"], "variant_a")
        self.assertEqual(m["arch"], "tcn")
        self.assertEqual((m["in_ch"], m["num_classes"]), (9, 5))
        self.assertTrue(m["supported"])
        self.assertTrue(m["stats_path"].endswith("stats.json"))
        self.assertAlmostEqual(m["test_fixed_f1"], 0.42)
        self.assertEqual(registry.fold_video_status(m, "v_test"), "honest")
        self.assertEqual(registry.fold_video_status(m, "v_train"), "seen")
        self.assertEqual(registry.fold_video_status(m, "v_other"), "unseen")

        legacy = [x for x in models if x["legacy"]]
        self.assertEqual(len(legacy), 1)
        self.assertEqual((legacy[0]["label_set"], legacy[0]["num_classes"]), ("all10", 10))

        groups = registry.group_models(models)
        self.assertEqual(len(groups), 3)          # CV 折 / 单跑 / legacy 各一组

        entry = registry.describe_checkpoint(
            self.root / "posttrain/runs/exp_a/variant_a/0007/baseline6/config.json",
            self.root)
        self.assertEqual(entry["fold"], "0007")

    def test_discover_histories(self):
        hist = registry.discover_histories(self.root)
        kinds = {h["kind"] for h in hist}
        self.assertEqual(kinds, {"pretrain", "downstream_cv", "downstream_single",
                                 "legacy_downstream", "ml"})
        by_kind = {h["kind"]: h for h in hist}
        pre = by_kind["pretrain"]
        self.assertEqual(pre["training_mode"], "pretrain_only")
        self.assertAlmostEqual(pre["metrics"]["r2"], 0.5)
        self.assertAlmostEqual(pre["metrics"]["macro_r2"], 0.5)

        cv = by_kind["downstream_cv"]
        self.assertEqual((cv["folds"], cv["real_folds"]), (3, 2))
        self.assertAlmostEqual(cv["metrics"]["fixed_mean"], 0.5)
        self.assertAlmostEqual(cv["metrics"]["fixed_weighted"], (0.4 * 10 + 0.6 * 20) / 30.0)
        self.assertIsNone(cv["metrics"]["present_only_mean"])   # 有空折 → 隐藏
        self.assertTrue(any("空折" in n for n in cv["metric_notes"]))
        self.assertEqual(cv["training_mode"], "pretrain_finetune")
        self.assertAlmostEqual(cv["metrics"]["micro"], 31 / 34.0, places=4)

        single = by_kind["downstream_single"]
        self.assertEqual(single["training_mode"], "pretrain_finetune")
        self.assertAlmostEqual(single["metrics"]["fixed_mean"], 0.1)

        ml = by_kind["ml"]
        self.assertEqual(ml["training_mode"], "ml")
        self.assertAlmostEqual(ml["metrics"]["accuracy"], 0.8)

    def test_media_resolution_with_index_meta(self):
        ann = self.root / "data/annot/20261105_103008"
        _write(ann / "labels_txt/win_000001.txt",
               "win_id=1\nvideo_name=v.mp4\nrow_start=2\nrow_end=121\n"
               "t_start=2026-11-05 10:36:10.000\nt_start_ms=0\nn_rows=120\nhas_label=1\nmode=whole\n")
        sess = self.root / "data/nov/03_x/sess.csv"
        _write(sess, "t_ms,ax\n1793865370000,1\n")
        _write(ann / "index_meta.json", {"data": {"path": "data/nov/03_x/sess.csv"}})
        meta = registry.load_txt_meta(ann / "labels_txt/win_000001.txt", self.root)
        self.assertEqual(meta["win_id"], 1)
        self.assertTrue(meta["raw_csv"].endswith("sess.csv"))
        self.assertEqual(registry.media_path_for_txt(meta, root=self.root), sess)

    def test_media_resolution_fallback_scan_and_ambiguity(self):
        # 无 index_meta：按 t_start + 行号在 data/nov 下扫描
        t0 = 1793865370000
        rows = [t0 + round(i * 1000.0 / 60) for i in range(130)]
        stamp = dt.datetime.utcfromtimestamp((rows[2] / 1000.0) + 8 * 3600)
        t_start = stamp.strftime("%Y-%m-%d %H:%M:%S.") + "%03d" % (stamp.microsecond // 1000)

        def write_csv(p, t_list):
            lines = ["t_ms,ax,ay,az,gx,gy,gz"]
            lines += ["%d,1,2,3,4,5,6" % t for t in t_list]
            _write(p, "\n".join(lines) + "\n")

        write_csv(self.root / "data/nov/03_a/20261105_a.csv", rows)
        ann = self.root / "data/annot/other/labels_txt"
        txt = ann / "win_000002.txt"
        _write(txt, "win_id=2\nrow_start=2\nrow_end=121\nn_rows=120\nhas_label=1\n"
                    "mode=whole\nt_start=%s\n" % t_start)
        meta = registry.load_txt_meta(txt, self.root)
        self.assertEqual(meta["raw_csv"], "")
        cand = registry.media_candidates_for_txt(meta, self.root)
        self.assertEqual(len(cand), 1)
        self.assertTrue(cand[0]["path"].endswith("20261105_a.csv"))
        path = registry.media_path_for_txt(meta, root=self.root)
        self.assertTrue(path.is_file())

        # 再加一张同样匹配的表 → 歧义，必须让用户选
        write_csv(self.root / "data/nov/03_b/20261105_b.csv", rows)
        with self.assertRaises(registry.MediaResolutionError) as ctx:
            registry.media_path_for_txt(meta, root=self.root)
        self.assertEqual(len(ctx.exception.candidates), 2)

    def test_txt_nominal_ms(self):
        # 真实 11/05 数据：index_meta 记录的会话首点 10:30:08.066(CST) ↔ t0_ms
        self.assertEqual(registry._txt_nominal_ms("2026-11-05 10:30:08.066"), 1793845808066)
        # windows_index.csv 第 0 行：t_start 10:36:10.000 ↔ t_start_ms 1793846170000
        self.assertEqual(registry._txt_nominal_ms("2026-11-05 10:36:10.000"), 1793846170000)


class TestRegistryRealProject(unittest.TestCase):
    """真实项目 smoke（只读；缺产物时跳过）。"""

    @unittest.skipUnless((PROJECT_ROOT / "artifacts/pretrain").is_dir(), "缺 artifacts")
    def test_real_project_counts(self):
        models = registry.discover_models(PROJECT_ROOT)
        self.assertGreaterEqual(len(models), 100)
        self.assertGreaterEqual(sum(1 for m in models if m["supported"]), 100)
        hist = registry.discover_histories(PROJECT_ROOT)
        self.assertGreaterEqual(len(hist), 40)
        kinds = {h["kind"] for h in hist}
        self.assertIn("pretrain", kinds)
        self.assertIn("downstream_cv", kinds)
        # 空折修正：v6 五类 run 的真实折数 = 折数-1（0005 空折）
        cv = [h for h in hist if h["kind"] == "downstream_cv" and h["title"].startswith("cv_five_v6 /")]
        self.assertTrue(cv)
        self.assertEqual(cv[0]["real_folds"], cv[0]["folds"] - 1)


if __name__ == "__main__":
    unittest.main()
