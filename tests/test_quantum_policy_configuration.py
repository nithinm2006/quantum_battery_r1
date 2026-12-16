"""Tests for validating QuantumPolicy architecture and RNG configuration."""

import unittest

import numpy as np

from agents.quantum_policy import QuantumPolicy


class QuantumPolicyConfigurationTests(unittest.TestCase):
    def test_accepts_integer_numpy_dimensions(self):
        policy = QuantumPolicy(n_qubits=np.int64(4), n_layers=np.int64(2))
        self.assertEqual(policy.weights.shape, (2, 4, 3))

    def test_rejects_boolean_dimensions(self):
        with self.assertRaisesRegex(ValueError, "n_qubits must be an integer"):
            QuantumPolicy(n_qubits=True)
        with self.assertRaisesRegex(ValueError, "n_layers must be an integer"):
            QuantumPolicy(n_layers=False)

    def test_rejects_fractional_dimensions(self):
        with self.assertRaisesRegex(ValueError, "n_qubits must be an integer"):
            QuantumPolicy(n_qubits=4.5)
        with self.assertRaisesRegex(ValueError, "n_layers must be an integer"):
            QuantumPolicy(n_layers=2.0)

    def test_rejects_invalid_seed(self):
        with self.assertRaisesRegex(ValueError, "seed must be a non-negative"):
            QuantumPolicy(seed=-1)
        with self.assertRaisesRegex(ValueError, "seed must be a non-negative"):
            QuantumPolicy(seed=True)
        with self.assertRaisesRegex(ValueError, "seed must be a non-negative"):
            QuantumPolicy(seed=3.5)

    def test_none_seed_remains_supported(self):
        policy = QuantumPolicy(seed=None)
        self.assertEqual(policy.weights.shape, (2, 4, 3))


if __name__ == "__main__":
    unittest.main()
