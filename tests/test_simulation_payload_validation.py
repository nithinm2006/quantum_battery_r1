"""Tests for rejecting non-object JSON bodies in simulation endpoints."""

import unittest

from app import create_app
from api import simulation


class SimulationPayloadValidationTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config.update(TESTING=True)
        self.client = self.app.test_client()
        simulation.env = None
        simulation.current_observation = None
        simulation.episode_steps = 0
        simulation.is_finished = False

    def test_start_rejects_json_array(self):
        response = self.client.post("/api/simulation/start", json=[1, 2])
        self.assertEqual(response.status_code, 400)
        self.assertIn("JSON object", response.get_json()["message"])
        self.assertIsNone(simulation.env)

    def test_step_rejects_json_scalar(self):
        self.client.post("/api/simulation/start", json={})
        response = self.client.post("/api/simulation/step", json="charge")
        self.assertEqual(response.status_code, 400)
        self.assertIn("JSON object", response.get_json()["message"])
        self.assertEqual(simulation.episode_steps, 0)

    def test_reset_rejects_json_array_without_resetting_episode(self):
        self.client.post("/api/simulation/start", json={})
        self.client.post("/api/simulation/step", json={"action": 2})
        response = self.client.post("/api/simulation/reset", json=[9])
        self.assertEqual(response.status_code, 400)
        self.assertIn("JSON object", response.get_json()["message"])
        self.assertEqual(simulation.episode_steps, 1)

    def test_empty_body_defaults_to_empty_object(self):
        response = self.client.post("/api/simulation/start")
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
