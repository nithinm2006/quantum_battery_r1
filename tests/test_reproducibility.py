"""Seed reproducibility tests for battery environment and quantum policy."""

import unittest

import numpy as np

from env.battery_env import BatteryEnv
from agents.quantum_policy import QuantumPolicy


class ReproducibilityTests(unittest.TestCase):
    def test_environment_reset_reproduces_daily_data(self):
        first = BatteryEnv()
        second = BatteryEnv()

        obs_a, _ = first.reset(seed=2026)
        obs_b, _ = second.reset(seed=2026)

        np.testing.assert_array_equal(obs_a, obs_b)
        np.testing.assert_array_equal(first.prices, second.prices)
        np.testing.assert_array_equal(first.demands, second.demands)

    def test_same_seed_and_actions_reproduce_episode(self):
        actions = [0, 2, 1, 2, 0, 1, 2, 2, 0, 1, 2, 0,
                   1, 2, 2, 0, 1, 2, 0, 2, 1, 2, 0, 2]
        env_a = BatteryEnv()
        env_b = BatteryEnv()
        env_a.reset(seed=77)
        env_b.reset(seed=77)

        for action in actions:
            result_a = env_a.step(action)
            result_b = env_b.step(action)

            np.testing.assert_array_equal(result_a[0], result_b[0])
            self.assertEqual(result_a[1], result_b[1])
            self.assertEqual(result_a[2:4], result_b[2:4])
            self.assertEqual(result_a[4], result_b[4])

    def test_quantum_policy_sampling_reproduces_with_external_rng(self):
        policy = QuantumPolicy(seed=9)
        observation = np.array([0.5, 0.4, 0.6, 0.2], dtype=np.float32)

        actions_a = [
            policy.sample_action(observation, rng=np.random.default_rng(123))
            for _ in range(1)
        ]
        rng_a = np.random.default_rng(123)
        rng_b = np.random.default_rng(123)
        sequence_a = [policy.sample_action(observation, rng_a) for _ in range(20)]
        sequence_b = [policy.sample_action(observation, rng_b) for _ in range(20)]

        self.assertEqual(sequence_a, sequence_b)
        self.assertIn(actions_a[0], (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
