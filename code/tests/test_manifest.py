# -*- coding: utf-8 -*-
"""run manifest 单测：只写临时目录，不碰项目产物。"""
import json
import tempfile
import unittest
from pathlib import Path

from night_imu.manifest import sha256_file, write_manifest


class TestManifest(unittest.TestCase):
    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.txt"
            p.write_text("hello", encoding="utf-8")
            self.assertEqual(len(sha256_file(p)), 64)

    def test_write_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out = root / "run"
            data = root / "data"
            data.mkdir()
            (data / "windows.npy").write_bytes(b"\x00\x01")
            (data / "meta.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (data / "ignored.bin").write_bytes(b"x")
            path = write_manifest(out, "python -m demo", data_dirs=[data],
                                  seed=42, extra={"arm": "test"})
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["command"], "python -m demo")
            self.assertEqual(payload["seed"], 42)
            self.assertIn("env", payload)
            self.assertTrue(payload["code_sha256"])
            fp = payload["data_sha256"][str(data)]
            self.assertIn("windows.npy", fp)
            self.assertIn("meta.csv", fp)
            self.assertNotIn("ignored.bin", fp)
            self.assertEqual(len(fp["windows.npy"]), 64)

    def test_write_manifest_missing_data_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = write_manifest(root / "run", "cmd",
                                  data_dirs=[root / "nope"])
            payload = json.loads(path.read_text(encoding="utf-8"))
            values = list(payload["data_sha256"].values())
            self.assertTrue(values and values[0].get("missing") is True)


if __name__ == "__main__":
    unittest.main()
