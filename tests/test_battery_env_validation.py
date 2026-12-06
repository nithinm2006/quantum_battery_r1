"""Constructor validation tests for BatteryEnv."""

import unittest

from env.battery_env import BatteryEnv


class BatteryEnvValidationTests(unittest.TestCase):
    def test_rejects_non_finite_numeric_parameters(self):
        parameter_names = (
            "capacity",
            "max_power",
            "initial_soc",
            "charge_efficiency",
            "discharge_efficiency",
            "wear_cost",
            "terminal_penalty_rate",
            "price_noise_std",
            "demand_noise_std",
        )

        for name in parameter_names:
            for invalid in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(parameter=name, value=invalid):
                    with self.assertRaisesRegex(ValueError, name):
                        BatteryEnv(**{name: invalid})

    def test_rejects_negative_wear_cost(self):
        with self.assertRaisesRegex(ValueError, "wear_cost"):
            BatteryEnv(wear_cost=-0.01)

    def test_rejects_negative_terminal_penalty_rate(self):
        with self.assertRaisesRegex(ValueError, "terminal_penalty_rate"):
            BatteryEnv(terminal_penalty_rate=-1)

    def test_accepts_zero_noise_and_zero_penalties(self):
        env = BatteryEnv(
            price_noise_std=0,
            demand_noise_std=0,
            wear_cost=0,
            terminal_penalty_rate=0,
        )
        observation, _ = env.reset(seed=7)

        self.assertEqual(observation.shape, (4,))


if __name__ == "__main__":
    unittest.main()
