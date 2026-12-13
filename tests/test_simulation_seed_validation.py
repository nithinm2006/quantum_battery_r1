"""Tests for simulation seed validation in start and reset endpoints."""

import unittest

from app import create_app
from api import simulation


class SimulationSeedValidationTests(unittest.TestCase):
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

    def test_start_accepts_integer_seed(self):
        response = self.client.post("/api/simulation/start", json={"seed": 17})
        self.assertEqual(response.status_code, 200)

    def test_start_rejects_boolean_seed(self):
        response = self.client.post("/api/simulation/start", json={"seed": True})
        self.assertEqual(response.status_code, 400)
        self.assertIn("non-negative integer", response.get_json()["message"])

    def test_start_rejects_negative_seed(self):
        response = self.client.post("/api/simulation/start", json={"seed": -1})
        self.assertEqual(response.status_code, 400)

    def test_reset_rejects_invalid_seed_without_resetting_episode(self):
        self.client.post("/api/simulation/start", json={"seed": 3})
        self.client.post("/api/simulation/step", json={"action": 2})
        response = self.client.post("/api/simulation/reset", json={"seed": 1.5})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(simulation.episode_steps, 1)

    def test_reset_accepts_non_negative_integer_seed(self):
        self.client.post("/api/simulation/start", json={"seed": 3})
        response = self.client.post("/api/simulation/reset", json={"seed": 9})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["state"]["episode_steps"], 0)


if __name__ == "__main__":
    unittest.main()
