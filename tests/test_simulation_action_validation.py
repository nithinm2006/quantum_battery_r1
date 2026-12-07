"""Tests for strict action validation in the simulation API."""

import unittest

from app import create_app
from api import simulation


class SimulationActionValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config.update(TESTING=True)
        cls.client = cls.app.test_client()

    def setUp(self):
        simulation.env = None
        simulation.current_observation = None
        simulation.episode_reward = 0.0
        simulation.total_energy_cost = 0.0
        simulation.episode_steps = 0
        simulation.last_info = None
        simulation.is_finished = False
        simulation.quantum_policy = None
        self.client.post("/api/simulation/start", json={"seed": 42})

    def test_rejects_fractional_action(self):
        response = self.client.post(
            "/api/simulation/step",
            json={"action": 1.7},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("integer", response.get_json()["message"])

    def test_rejects_boolean_action(self):
        response = self.client.post(
            "/api/simulation/step",
            json={"action": True},
        )
        self.assertEqual(response.status_code, 400)

    def test_rejects_string_action(self):
        response = self.client.post(
            "/api/simulation/step",
            json={"action": "1"},
        )
        self.assertEqual(response.status_code, 400)

    def test_accepts_integer_action(self):
        response = self.client.post(
            "/api/simulation/step",
            json={"action": 1},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["action"], 1)


if __name__ == "__main__":
    unittest.main()
