"""Tests for simulation start configuration numeric validation."""

import unittest

from app import create_app
from api import simulation


class SimulationConfigValidationTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config.update(TESTING=True)
        self.client = self.app.test_client()
        simulation.env = None
        simulation.current_observation = None

    def test_rejects_boolean_numeric_parameters(self):
        for name in ("capacity", "max_power", "initial_soc"):
            with self.subTest(parameter=name):
                response = self.client.post(
                    "/api/simulation/start",
                    json={name: True},
                )
                self.assertEqual(response.status_code, 400)
                self.assertIn(name, response.get_json()["message"])
                self.assertIsNone(simulation.env)

    def test_rejects_string_numeric_parameters(self):
        response = self.client.post(
            "/api/simulation/start",
            json={"capacity": "100"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("capacity", response.get_json()["message"])
        self.assertIsNone(simulation.env)

    def test_rejects_non_finite_numeric_parameters(self):
        response = self.client.post(
            "/api/simulation/start",
            json={"max_power": float("inf")},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("max_power", response.get_json()["message"])
        self.assertIsNone(simulation.env)

    def test_accepts_valid_numeric_configuration(self):
        response = self.client.post(
            "/api/simulation/start",
            json={"capacity": 120, "max_power": 30, "initial_soc": 0.4},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(simulation.env.capacity, 120.0)
        self.assertEqual(simulation.env.max_power, 30.0)
        self.assertEqual(simulation.env.initial_soc, 0.4)


if __name__ == "__main__":
    unittest.main()
