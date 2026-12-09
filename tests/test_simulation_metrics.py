"""Tests for cumulative battery flow metrics in the simulation API."""

import unittest

from app import create_app
from api import simulation


class SimulationMetricsTests(unittest.TestCase):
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
        simulation.total_charge_energy = 0.0
        simulation.total_discharge_energy = 0.0
        simulation.total_battery_throughput = 0.0
        simulation.total_wear_penalty = 0.0
        simulation.total_terminal_penalty = 0.0
        simulation.episode_steps = 0
        simulation.last_info = None
        simulation.is_finished = False
        simulation.quantum_policy = None
        self.client.post("/api/simulation/start", json={"seed": 22})

    def test_state_exposes_cumulative_battery_metrics(self):
        response = self.client.get("/api/simulation/state")
        state = response.get_json()["state"]

        for key in (
            "total_charge_energy",
            "total_discharge_energy",
            "total_battery_throughput",
            "total_wear_penalty",
            "total_terminal_penalty",
        ):
            self.assertIn(key, state)
            self.assertEqual(state[key], 0.0)

    def test_charge_action_updates_charge_and_throughput(self):
        response = self.client.post(
            "/api/simulation/step",
            json={"action": 0},
        )
        state = response.get_json()["state"]

        self.assertGreater(state["total_charge_energy"], 0.0)
        self.assertGreater(state["total_battery_throughput"], 0.0)
        self.assertEqual(state["total_discharge_energy"], 0.0)

    def test_discharge_action_updates_discharge_and_throughput(self):
        response = self.client.post(
            "/api/simulation/step",
            json={"action": 1},
        )
        state = response.get_json()["state"]

        self.assertGreater(state["total_discharge_energy"], 0.0)
        self.assertGreater(state["total_battery_throughput"], 0.0)
        self.assertEqual(state["total_charge_energy"], 0.0)

    def test_reset_clears_all_cumulative_metrics(self):
        self.client.post("/api/simulation/step", json={"action": 0})
        response = self.client.post("/api/simulation/reset", json={"seed": 22})
        state = response.get_json()["state"]

        self.assertEqual(state["total_charge_energy"], 0.0)
        self.assertEqual(state["total_discharge_energy"], 0.0)
        self.assertEqual(state["total_battery_throughput"], 0.0)
        self.assertEqual(state["total_wear_penalty"], 0.0)
        self.assertEqual(state["total_terminal_penalty"], 0.0)


if __name__ == "__main__":
    unittest.main()
