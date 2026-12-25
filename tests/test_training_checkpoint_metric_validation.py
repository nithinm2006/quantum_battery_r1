"""Tests for numeric metric validation in training checkpoint history."""

import unittest

import numpy as np

from training.train_quantum_policy import validate_training_checkpoint


class TrainingCheckpointMetricValidationTests(unittest.TestCase):
    def make_checkpoint(self, record):
        rng = np.random.default_rng(7)
        return {
            "weights": np.zeros((2, 4, 3)).tolist(),
            "iteration": 1,
            "best_weights": np.zeros((2, 4, 3)).tolist(),
            "best_reward": -10.0,
            "rng_state": rng.bit_generator.state,
            "history": [{"iteration": 1, **record}],
        }

    def validate(self, record):
        return validate_training_checkpoint(
            self.make_checkpoint(record),
            (2, 4, 3),
        )

    def test_accepts_finite_metrics_and_boolean_flags(self):
        checkpoint = self.validate({
            "training_reward": -12.5,
            "validation_reward": -11.0,
            "gradient_estimate_norm": 0.25,
            "is_best_policy": True,
            "terminal_soc_met": False,
        })
        self.assertEqual(len(checkpoint["history"]), 1)

    def test_rejects_non_finite_metric(self):
        with self.assertRaisesRegex(ValueError, "training_reward.*finite number"):
            self.validate({"training_reward": float("nan")})

    def test_rejects_infinite_metric(self):
        with self.assertRaisesRegex(ValueError, "energy_cost.*finite number"):
            self.validate({"energy_cost": float("inf")})

    def test_rejects_non_numeric_metric(self):
        with self.assertRaisesRegex(ValueError, "validation_reward.*finite number"):
            self.validate({"validation_reward": "unknown"})

    def test_rejects_boolean_as_numeric_metric(self):
        with self.assertRaisesRegex(ValueError, "final_soc.*finite number"):
            self.validate({"final_soc": True})

    def test_rejects_non_boolean_status_flags(self):
        with self.assertRaisesRegex(ValueError, "is_best_policy.*boolean"):
            self.validate({"is_best_policy": 1})


if __name__ == "__main__":
    unittest.main()
