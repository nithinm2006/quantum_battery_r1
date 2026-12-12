"""Tests for the live simulation episode summary endpoint."""

import unittest

from app import create_app
from api import simulation


class SimulationSummaryTests(unittest.TestCase):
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

    def test_summary_requires_active_simulation(self):
        response = self.client.get("/api/simulation/summary")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_summary_reports_zeroed_episode(self):
        self.client.post("/api/simulation/start", json={"seed": 31})
        response = self.client.get("/api/simulation/summary")
        summary = response.get_json()["summary"]

        self.assertEqual(response.status_code, 200)
        self.assertEqual(summary["episode_steps"], 0)
        self.assertEqual(summary["episode_reward"], 0.0)
        self.assertEqual(summary["total_battery_throughput"], 0.0)
        self.assertFalse(summary["episode_complete"])
        self.assertIsNone(summary["terminal_soc_met"])

    def test_summary_tracks_metrics_after_actions(self):
        self.client.post("/api/simulation/start", json={"seed": 31})
        self.client.post("/api/simulation/step", json={"action": 0})
        self.client.post("/api/simulation/step", json={"action": 1})

        response = self.client.get("/api/simulation/summary")
        summary = response.get_json()["summary"]

        self.assertEqual(summary["episode_steps"], 2)
        self.assertGreater(summary["total_charge_energy"], 0.0)
        self.assertGreater(summary["total_discharge_energy"], 0.0)
        self.assertGreater(summary["total_battery_throughput"], 0.0)
        self.assertAlmostEqual(
            summary["average_reward_per_step"],
            summary["episode_reward"] / 2,
        )

    def test_summary_is_reset_with_new_episode(self):
        self.client.post("/api/simulation/start", json={"seed": 31})
        self.client.post("/api/simulation/step", json={"action": 0})
        self.client.post("/api/simulation/reset", json={"seed": 31})

        summary = self.client.get(
            "/api/simulation/summary"
        ).get_json()["summary"]

        self.assertEqual(summary["episode_steps"], 0)
        self.assertEqual(summary["total_charge_energy"], 0.0)
        self.assertEqual(summary["total_battery_throughput"], 0.0)


if __name__ == "__main__":
    unittest.main()
