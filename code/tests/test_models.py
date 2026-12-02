# -*- coding: utf-8 -*-
import unittest

import torch

from night_imu.models.factory import build_encoder
from night_imu.models.mae import (MAE, make_patch_mask, make_partition_masks,
                                  masked_loss, patch_any)
from night_imu.schema import N_PATCHES, PATCH


class TestModels(unittest.TestCase):
    def test_tcn_shapes(self):
        m = build_encoder("tcn", in_ch=9, width=32, blocks=5)
        h, pooled = m(torch.randn(2, 120, 9))
        self.assertEqual(tuple(h.shape), (2, 120, 32))
        self.assertEqual(tuple(pooled.shape), (2, 32))
        self.assertGreater(m.receptive_field, 100)

    def test_cnn_receptive_field(self):
        m = build_encoder("cnn", in_ch=9, width=32, blocks=5)
        self.assertEqual(m.receptive_field, 25)  # 5 + 2*2*5
        h, _ = m(torch.randn(2, 120, 9))
        self.assertEqual(tuple(h.shape), (2, 120, 32))

    def test_tcn_tf_forward(self):
        m = build_encoder("tcn_tf", in_ch=9, width=32, blocks=3,
                          nhead=4, tf_layers=2, ff_mult=4)
        h, pooled = m(torch.randn(2, 120, 9))
        self.assertEqual(tuple(h.shape), (2, 120, 32))
        self.assertEqual(tuple(pooled.shape), (2, 32))

    def test_cnn_tf_forward(self):
        cnn = build_encoder("cnn", in_ch=9, width=32, blocks=3)
        m = build_encoder("cnn_tf", in_ch=9, width=32, blocks=3,
                          nhead=4, tf_layers=2, ff_mult=4)
        self.assertEqual(m.receptive_field, 17)  # 5 + 2*2*3
        n_cnn = sum(p.numel() for p in cnn.parameters())
        n_tf = sum(p.numel() for p in m.parameters())
        self.assertGreater(n_tf, n_cnn)
        h, pooled = m(torch.randn(2, 120, 9))
        self.assertEqual(tuple(h.shape), (2, 120, 32))
        self.assertEqual(tuple(pooled.shape), (2, 32))

    def test_cbam_shapes(self):
        from night_imu.models.cbam import CBAM1d
        m = CBAM1d(32, reduction=8, kernel=7)
        x = torch.randn(2, 32, 120)
        y = m(x)
        self.assertEqual(tuple(y.shape), (2, 32, 120))
        self.assertTrue(torch.isfinite(y).all())

    def test_tcn_cbam_forward(self):
        tcn = build_encoder("tcn", in_ch=9, width=32, blocks=5)
        m = build_encoder("tcn_cbam", in_ch=9, width=32, blocks=5)
        self.assertGreater(m.receptive_field, 100)
        n0 = sum(p.numel() for p in tcn.parameters())
        n1 = sum(p.numel() for p in m.parameters())
        self.assertGreater(n1, n0)
        h, pooled = m(torch.randn(2, 120, 9))
        self.assertEqual(tuple(h.shape), (2, 120, 32))
        self.assertEqual(tuple(pooled.shape), (2, 32))

    def test_partition_masks_cover_all(self):
        for phase in ("fixed", "random"):
            ms = make_partition_masks(4, generator=torch.Generator().manual_seed(0),
                                      phase=phase)
            self.assertEqual(len(ms), 3)
            self.assertTrue(all(tuple(m.shape) == (4, 120) for m in ms))
            self.assertTrue(all(int(m[0].sum()) == 40 for m in ms))
            cover = sum(m.long() for m in ms)
            self.assertTrue(bool((cover == 1).all()))

    def test_mae_forward_loss(self):
        m = MAE(in_ch=9, width=32, blocks=3)
        x = torch.randn(2, 120, 9)
        mask = make_patch_mask(2, ratio=0.4)
        self.assertEqual(tuple(mask.shape), (2, 120))
        self.assertTrue(bool((mask.sum(1) == 5 * PATCH).all()))
        out = m(x, mask)
        self.assertEqual(tuple(out["rec"].shape), (2, 120, 6))
        self.assertEqual(tuple(out["grav"].shape), (2, 3))
        self.assertEqual(tuple(out["hf"].shape), (2, N_PATCHES))
        target = torch.randn(2, 120, 6)
        loss = masked_loss(out["rec"], target, mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(m.encoder.stem[0].weight.grad)
        pm = patch_any(mask)
        self.assertEqual(tuple(pm.shape), (2, N_PATCHES))
        self.assertTrue(bool(pm.any()))

    def test_mae_with_other_encoder(self):
        enc = build_encoder("cnn", in_ch=9, width=32, blocks=3)
        m = MAE(encoder=enc)
        out = m(torch.randn(2, 120, 9), make_patch_mask(2, ratio=0.4))
        self.assertEqual(tuple(out["rec"].shape), (2, 120, 6))

    def test_gru_shapes(self):
        for name, bidir in (("gru", False), ("bigru", True)):
            m = build_encoder(name, in_ch=9, width=32, blocks=2)
            h, pooled = m(torch.randn(2, 120, 9))
            expect = 32 * (2 if bidir else 1)
            self.assertEqual(tuple(h.shape), (2, 120, expect))
            self.assertEqual(tuple(pooled.shape), (2, expect))
            self.assertEqual(int(m.out_dim), expect)
            self.assertEqual(int(m.receptive_field), 120)
            self.assertTrue(bool(torch.isfinite(h).all()))

    def test_gru_mae_forward_loss(self):
        enc = build_encoder("bigru", in_ch=9, width=32, blocks=2)
        m = MAE(encoder=enc)
        x = torch.randn(2, 120, 9)
        mask = make_patch_mask(2, ratio=0.4)
        out = m(x, mask)
        self.assertEqual(tuple(out["rec"].shape), (2, 120, 6))
        self.assertEqual(tuple(out["grav"].shape), (2, 3))
        self.assertEqual(tuple(out["hf"].shape), (2, N_PATCHES))
        loss = masked_loss(out["rec"], torch.randn(2, 120, 6), mask)
        loss.backward()
        self.assertIsNotNone(m.encoder.gru.weight_ih_l0.grad)
        n_params = sum(p.numel() for p in m.parameters())
        self.assertGreater(n_params, 20_000)

    def test_gru_tf_forward(self):
        m = build_encoder("bigru_tf", in_ch=9, width=32, blocks=2,
                          nhead=4, tf_layers=2, ff_mult=4)
        h, pooled = m(torch.randn(2, 120, 9))
        self.assertEqual(tuple(h.shape), (2, 120, 64))
        self.assertEqual(tuple(pooled.shape), (2, 64))
        self.assertTrue(bool(torch.isfinite(h).all()))


if __name__ == "__main__":
    unittest.main()
