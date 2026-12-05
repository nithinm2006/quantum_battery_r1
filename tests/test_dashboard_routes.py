"""Integration tests for the Flask dashboard pages and experiment APIs."""

import unittest

from app import create_app


class DashboardRouteTests(unittest.TestCase):
    """Verify that all dashboard pages and data endpoints are reachable."""

    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.app.config.update(TESTING=True)
        cls.client = cls.app.test_client()

    def test_all_seven_dashboard_pages_render(self):
        pages = (
            "/",
            "/agent-performance",
            "/experiment-results",
            "/live-battery-monitor",
            "/quantum-rl-analytics",
            "/robustness-analysis",
            "/system-configuration",
        )

        for path in pages:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn("text/html", response.content_type)

    def test_health_endpoint_returns_success_payload(self):
        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "success")
        self.assertIn("message", response.get_json())

    def test_dashboard_summary_has_expected_sections(self):
        response = self.client.get("/api/dashboard/summary")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIsInstance(payload, dict)
        self.assertIn("agents_evaluated", payload)
        self.assertIn("agent_ranking", payload)
        self.assertIn("quantum_policy", payload)
        self.assertIn("training", payload)

    def test_dashboard_data_endpoints_return_json_lists(self):
        endpoints = (
            "/api/dashboard/agents",
            "/api/dashboard/training",
            "/api/dashboard/robustness",
            "/api/dashboard/behavior",
            "/api/dashboard/ablation",
            "/api/dashboard/reward-decomposition",
        )

        for path in endpoints:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIsInstance(response.get_json(), list)

    def test_dashboard_all_endpoint_contains_all_datasets(self):
        response = self.client.get("/api/dashboard/all")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        expected_sections = {
            "summary",
            "agent_ranking",
            "agent_comparison",
            "quantum_training",
            "robustness",
            "policy_behavior",
            "ablation",
            "reward_decomposition",
        }
        self.assertTrue(expected_sections.issubset(payload.keys()))

    def test_simulation_routes_are_registered(self):
        registered_routes = {
            rule.rule for rule in self.app.url_map.iter_rules()
        }
        expected_routes = {
            "/api/simulation/start",
            "/api/simulation/step",
            "/api/simulation/auto-step",
            "/api/simulation/state",
            "/api/simulation/reset",
            "/api/simulation/agent",
        }

        self.assertTrue(expected_routes.issubset(registered_routes))


if __name__ == "__main__":
    unittest.main()
