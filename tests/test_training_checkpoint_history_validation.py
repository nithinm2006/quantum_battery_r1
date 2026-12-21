"""Tests for training checkpoint history integrity validation."""

import unittest

import numpy as np

from training.train_quantum_policy import validate_training_checkpoint


class TrainingCheckpointHistoryValidationTests(unittest.TestCase):
    def make_checkpoint(self, history):
        rng = np.random.default_rng(7)
        return {
            "weights": np.zeros((2, 4, 3)).tolist(),
            "iteration": 2,
            "best_weights": np.zeros((2, 4, 3)).tolist(),
            "best_reward": -10.0,
            "rng_state": rng.bit_generator.state,
            "history": history,
        }

    def test_accepts_ordered_history(self):
        history = [
            {"iteration": 1, "training_reward": -12.0},
            {"iteration": 2, "training_reward": -10.0},
        ]
        result = validate_training_checkpoint(self.make_checkpoint(history), (2, 4, 3))
        self.assertEqual(len(result["history"]), 2)

    def test_rejects_non_object_history_entry(self):
        checkpoint = self.make_checkpoint(["bad record"])
        with self.assertRaisesRegex(ValueError, "must be an object"):
            validate_training_checkpoint(checkpoint, (2, 4, 3))

    def test_rejects_duplicate_or_decreasing_iterations(self):
        history = [{"iteration": 2}, {"iteration": 1}]
        with self.assertRaisesRegex(ValueError, "invalid iteration"):
            validate_training_checkpoint(self.make_checkpoint(history), (2, 4, 3))

    def test_rejects_history_iteration_after_checkpoint(self):
        checkpoint = self.make_checkpoint([{"iteration": 3}])
        with self.assertRaisesRegex(ValueError, "invalid iteration"):
            validate_training_checkpoint(checkpoint, (2, 4, 3))

    def test_rejects_boolean_history_iteration(self):
        checkpoint = self.make_checkpoint([{"iteration": True}])
        with self.assertRaisesRegex(ValueError, "invalid iteration"):
            validate_training_checkpoint(checkpoint, (2, 4, 3))


if __name__ == "__main__":
    unittest.main()
