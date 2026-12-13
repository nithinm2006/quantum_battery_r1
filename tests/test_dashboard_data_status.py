"""Tests for dashboard experiment dataset availability reporting."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from services.experiment_service import ExperimentService
from app import create_app


class DashboardDataStatusTests(unittest.TestCase):
    def test_reports_missing_empty_and_available_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing.csv"
            empty = root / "empty.csv"
            available = root / "available.csv"
            empty.write_text("value\n", encoding="utf-8")
            available.write_text("value\n1\n2\n", encoding="utf-8")
            service = ExperimentService()
            service.FILES = {
                "missing": missing,
                "empty": empty,
                "available": available,
            }
            result = service.get_dataset_status()

        self.assertEqual(result["missing"]["status"], "missing")
        self.assertEqual(result["empty"]["status"], "empty")
        self.assertEqual(result["available"]["status"], "available")
        self.assertEqual(result["available"]["rows"], 2)
        self.assertEqual(result["available"]["columns"], 1)

    def test_reports_unreadable_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.csv"
            path.write_text('"unterminated', encoding="utf-8")
            service = ExperimentService()
            service.FILES = {"broken": path}
            result = service.get_dataset_status()
        self.assertEqual(result["broken"]["status"], "unreadable")

    def test_status_endpoint_returns_dataset_map(self):
        app = create_app()
        app.config.update(TESTING=True)
        response = app.test_client().get("/api/dashboard/data-status")
        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.get_json(), dict)
        self.assertIn("agent_ranking", response.get_json())


if __name__ == "__main__":
    unittest.main()
