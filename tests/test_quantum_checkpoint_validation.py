"""Tests for safe quantum checkpoint loading."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from api import simulation


class QuantumCheckpointTests(unittest.TestCase):
    def setUp(self):
        simulation.quantum_policy = None
        self.temp_dir = tempfile.TemporaryDirectory()
        self.checkpoint = Path(self.temp_dir.name) / "weights.npy"

    def tearDown(self):
        simulation.quantum_policy = None
        self.temp_dir.cleanup()

    def test_loads_valid_checkpoint(self):
        from agents.quantum_policy import QuantumPolicy

        expected = QuantumPolicy(seed=3).weights
        np.save(self.checkpoint, expected)

        with patch.object(simulation, "QUANTUM_WEIGHTS_PATH", self.checkpoint):
            policy = simulation.load_quantum_policy()

        np.testing.assert_array_equal(policy.weights, expected)

    def test_missing_checkpoint_raises_file_not_found(self):
        with patch.object(simulation, "QUANTUM_WEIGHTS_PATH", self.checkpoint):
            with self.assertRaises(FileNotFoundError):
                simulation.load_quantum_policy()

    def test_corrupted_checkpoint_raises_clear_value_error(self):
        self.checkpoint.write_bytes(b"not a numpy checkpoint")

        with patch.object(simulation, "QUANTUM_WEIGHTS_PATH", self.checkpoint):
            with self.assertRaisesRegex(ValueError, "corrupted"):
                simulation.load_quantum_policy()

    def test_wrong_shape_checkpoint_is_rejected(self):
        np.save(self.checkpoint, np.zeros((3, 3)))

        with patch.object(simulation, "QUANTUM_WEIGHTS_PATH", self.checkpoint):
            with self.assertRaisesRegex(ValueError, "shape"):
                simulation.load_quantum_policy()

    def test_non_finite_checkpoint_is_rejected(self):
        from agents.quantum_policy import QuantumPolicy

        weights = QuantumPolicy(seed=3).weights
        weights[0, 0, 0] = np.nan
        np.save(self.checkpoint, weights)

        with patch.object(simulation, "QUANTUM_WEIGHTS_PATH", self.checkpoint):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                simulation.load_quantum_policy()


if __name__ == "__main__":
    unittest.main()
