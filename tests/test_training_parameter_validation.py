"""Tests for early validation of quantum training parameters."""

import unittest

from training.train_quantum_policy import validate_training_parameters


class TrainingParameterValidationTests(unittest.TestCase):
    def test_accepts_valid_parameters(self):
        validate_training_parameters(100, 5, 42, 0.01, 0.1)

    def test_rejects_non_integer_iteration_count(self):
        with self.assertRaisesRegex(ValueError, "iterations must be an integer"):
            validate_training_parameters(2.5, 5, 42, 0.01, 0.1)

    def test_rejects_boolean_episode_count(self):
        with self.assertRaisesRegex(ValueError, "episodes_per_estimate"):
            validate_training_parameters(10, True, 42, 0.01, 0.1)

    def test_rejects_negative_seed(self):
        with self.assertRaisesRegex(ValueError, "seed must be a non-negative"):
            validate_training_parameters(10, 5, -1, 0.01, 0.1)

    def test_rejects_non_finite_learning_rate(self):
        with self.assertRaisesRegex(ValueError, "learning_rate must be a finite"):
            validate_training_parameters(10, 5, 42, float("nan"), 0.1)

    def test_rejects_zero_perturbation(self):
        with self.assertRaisesRegex(ValueError, "perturbation must be a finite"):
            validate_training_parameters(10, 5, 42, 0.01, 0)

    def test_rejects_zero_iterations(self):
        with self.assertRaisesRegex(ValueError, "iterations must be a positive"):
            validate_training_parameters(0, 5, 42, 0.01, 0.1)


if __name__ == "__main__":
    unittest.main()
