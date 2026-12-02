# -*- coding: utf-8 -*-
import unittest

from night_imu import schema


class TestSchema(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(schema.SLOTS, 120)
        self.assertEqual(schema.INPUT_CHANNELS, 9)
        self.assertEqual(schema.INPUT_CHANNELS, len(schema.CHANNEL_NAMES))
        self.assertEqual(schema.N_PATCHES * schema.PATCH, schema.SLOTS)
        self.assertEqual(schema.ACC_SLICE, slice(0, 3))
        self.assertEqual(schema.GYRO_SLICE, slice(3, 6))
        self.assertEqual(schema.GRAV_SLICE, slice(6, 9))


if __name__ == "__main__":
    unittest.main()
