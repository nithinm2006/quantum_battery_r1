"""Integration tests for the live battery simulation API."""

import unittest

from app import create_app
from api import simulation


class SimulationApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config.update(TESTING=True)
        cls.client = cls.app.test_client()

    def setUp(self):
        # Each test starts without shared simulation state.
        simulation.env = None
        simulation.current_observation = None
        simulation.episode_reward = 0.0
        simulation.total_energy_cost = 0.0
        simulation.episode_steps = 0
        simulation.last_info = None
        simulation.is_finished = False
        simulation.quantum_policy = None

    def test_state_requires_an_active_episode(self):
        response = self.client.get("/api/simulation/state")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_start_creates_a_24_hour_episode(self):
        response = self.client.post(
            "/api/simulation/start",
            json={"seed": 123},
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["state"]["episode_steps"], 0)
        self.assertAlmostEqual(payload["state"]["soc_percentage"], 50.0)
        self.assertEqual(len(payload["observation"]), 4)

    def test_start_rejects_invalid_environment_parameters(self):
        response = self.client.post(
            "/api/simulation/start",
            json={"capacity": -10},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_step_requires_an_action(self):
        self.client.post("/api/simulation/start", json={"seed": 1})
        response = self.client.post("/api/simulation/step", json={})

        self.assertEqual(response.status_code, 400)
        self.assertIn("Missing action", response.get_json()["message"])

    def test_step_rejects_actions_outside_the_action_space(self):
        self.client.post("/api/simulation/start", json={"seed": 1})
        response = self.client.post(
            "/api/simulation/step",
            json={"action": 9},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["status"], "error")

    def test_valid_step_updates_episode_state(self):
        self.client.post("/api/simulation/start", json={"seed": 1})
        response = self.client.post(
            "/api/simulation/step",
            json={"action": 2},
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["action_name"], "Hold")
        self.assertEqual(payload["state"]["episode_steps"], 1)
        self.assertEqual(payload["state"]["hour"], 1)

    def test_reset_restores_episode_counters(self):
        self.client.post("/api/simulation/start", json={"seed": 1})
        self.client.post("/api/simulation/step", json={"action": 2})

        response = self.client.post(
            "/api/simulation/reset",
            json={"seed": 1},
        )
        payload = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["state"]["episode_steps"], 0)
        self.assertEqual(payload["state"]["episode_reward"], 0.0)
        self.assertEqual(payload["state"]["total_energy_cost"], 0.0)

    def test_episode_stops_after_24_steps(self):
        self.client.post("/api/simulation/start", json={"seed": 1})

        for _ in range(24):
            response = self.client.post(
                "/api/simulation/step",
                json={"action": 2},
            )
            self.assertEqual(response.status_code, 200)

        self.assertTrue(response.get_json()["terminated"])
        self.assertTrue(response.get_json()["state"]["is_finished"])

        extra_step = self.client.post(
            "/api/simulation/step",
            json={"action": 2},
        )
        self.assertEqual(extra_step.status_code, 400)


if __name__ == "__main__":
    unittest.main()
