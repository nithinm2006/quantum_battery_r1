"""Tests for validating quantum policy probabilities at the simulation API."""

import unittest
from unittest.mock import patch

import numpy as np

from app import create_app
from api import simulation


class FakePolicy:
    def __init__(self, probabilities):
        self.probabilities = probabilities

    def action_probabilities(self, observation):
        return self.probabilities


class SimulationPolicyOutputValidationTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config.update(TESTING=True)
        self.client = self.app.test_client()
        simulation.env = None
        simulation.current_observation = None
        simulation.episode_reward = 0.0
        simulation.total_energy_cost = 0.0
        simulation.total_charge_energy = 0.0
        simulation.total_discharge_energy = 0.0
        simulation.total_battery_throughput = 0.0
        simulation.total_wear_penalty = 0.0
        simulation.total_terminal_penalty = 0.0
        simulation.episode_steps = 0
        simulation.last_info = None
        simulation.is_finished = False

    def test_accepts_valid_probability_distribution(self):
        result = simulation.validate_action_probabilities([0.2, 0.3, 0.5])
        np.testing.assert_allclose(result, [0.2, 0.3, 0.5])

    def test_rejects_wrong_probability_count(self):
        with self.assertRaisesRegex(ValueError, "3 action probabilities"):
            simulation.validate_action_probabilities([0.5, 0.5])

    def test_rejects_non_finite_probability(self):
        with self.assertRaisesRegex(ValueError, "must be finite"):
            simulation.validate_action_probabilities([0.2, float("nan"), 0.8])

    def test_rejects_negative_probability(self):
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            simulation.validate_action_probabilities([1.1, -0.1, 0.0])

    def test_rejects_distribution_that_does_not_sum_to_one(self):
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            simulation.validate_action_probabilities([0.2, 0.2, 0.2])

    def test_invalid_policy_output_does_not_advance_episode(self):
        self.client.post("/api/simulation/start", json={"seed": 5})
        with patch.object(simulation, "load_quantum_policy", return_value=FakePolicy([0.1, 0.1, 0.1])):
            response = self.client.post("/api/simulation/auto-step")
        self.assertEqual(response.status_code, 500)
        self.assertEqual(simulation.episode_steps, 0)


if __name__ == "__main__":
    unittest.main()
