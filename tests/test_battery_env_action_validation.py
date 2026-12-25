"""Tests for strict BatteryEnv action type validation."""

import unittest

import numpy as np

from env.battery_env import BatteryEnv


class BatteryEnvActionValidationTests(unittest.TestCase):
    def setUp(self):
        self.env = BatteryEnv()
        self.env.reset(seed=11)

    def test_rejects_python_booleans(self):
        for action in (True, False):
            with self.subTest(action=action):
                with self.assertRaisesRegex(ValueError, "integer action"):
                    self.env.step(action)

    def test_rejects_numpy_booleans(self):
        for action in (np.bool_(True), np.bool_(False)):
            with self.subTest(action=action):
                with self.assertRaisesRegex(ValueError, "integer action"):
                    self.env.step(action)

    def test_accepts_valid_integer_actions(self):
        for action in (0, 1, 2):
            env = BatteryEnv()
            env.reset(seed=11)
            _, _, _, _, info = env.step(action)
            self.assertEqual(info["action"], action)

    def test_rejected_action_does_not_advance_episode(self):
        with self.assertRaises(ValueError):
            self.env.step(True)
        self.assertEqual(self.env.current_step, 0)


if __name__ == "__main__":
    unittest.main()
