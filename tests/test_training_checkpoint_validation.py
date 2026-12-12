"""Validation tests for resumable quantum training checkpoints."""

import unittest

import numpy as np

from agents.quantum_policy import QuantumPolicy
from training.train_quantum_policy import validate_training_checkpoint


def valid_checkpoint():
    policy = QuantumPolicy(seed=5)
    rng = np.random.default_rng(5)
    return {
        "weights": policy.weights.tolist(),
        "iteration": 4,
        "best_weights": policy.weights.tolist(),
        "best_reward": -123.5,
        "rng_state": rng.bit_generator.state,
        "history": [{"iteration": 1, "training_reward": -150.0}],
    }


class TrainingCheckpointValidationTests(unittest.TestCase):
    def setUp(self):
        self.shape = QuantumPolicy(seed=5).weights.shape
        self.checkpoint = valid_checkpoint()

    def test_accepts_valid_checkpoint(self):
        result = validate_training_checkpoint(self.checkpoint, self.shape)
        self.assertEqual(result["iteration"], 4)

    def test_rejects_missing_fields(self):
        del self.checkpoint["history"]
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            validate_training_checkpoint(self.checkpoint, self.shape)

    def test_rejects_wrong_weight_shape(self):
        self.checkpoint["weights"] = [[1.0, 2.0]]
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_training_checkpoint(self.checkpoint, self.shape)

    def test_rejects_non_finite_weights(self):
        weights = np.asarray(self.checkpoint["weights"], dtype=float)
        weights.flat[0] = np.nan
        self.checkpoint["weights"] = weights.tolist()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_training_checkpoint(self.checkpoint, self.shape)

    def test_rejects_invalid_iteration(self):
        self.checkpoint["iteration"] = -1
        with self.assertRaisesRegex(ValueError, "iteration"):
            validate_training_checkpoint(self.checkpoint, self.shape)

    def test_rejects_non_finite_best_reward(self):
        self.checkpoint["best_reward"] = float("inf")
        with self.assertRaisesRegex(ValueError, "best_reward"):
            validate_training_checkpoint(self.checkpoint, self.shape)

    def test_rejects_invalid_history_type(self):
        self.checkpoint["history"] = {}
        with self.assertRaisesRegex(ValueError, "history"):
            validate_training_checkpoint(self.checkpoint, self.shape)

    def test_rejects_invalid_rng_state(self):
        self.checkpoint["rng_state"] = {"bad": "state"}
        with self.assertRaisesRegex(ValueError, "RNG state"):
            validate_training_checkpoint(self.checkpoint, self.shape)


if __name__ == "__main__":
    unittest.main()
