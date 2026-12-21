"""Tests for file provenance metadata in dashboard dataset status."""

import tempfile
import unittest
from pathlib import Path

from services.experiment_service import ExperimentService


class DashboardDatasetMetadataTests(unittest.TestCase):
    def test_available_dataset_includes_size_and_utc_modified_time(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.csv"
            path.write_text("score\n1.5\n", encoding="utf-8")
            expected_size = path.stat().st_size
            service = ExperimentService()
            service.FILES = {"metrics": path}

            result = service.get_dataset_status()["metrics"]

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["file_size_bytes"], expected_size)
        self.assertIsInstance(result["modified_at_utc"], str)
        self.assertTrue(result["modified_at_utc"].endswith("+00:00"))

    def test_missing_dataset_has_null_file_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.csv"
            service = ExperimentService()
            service.FILES = {"metrics": path}
            result = service.get_dataset_status()["metrics"]

        self.assertEqual(result["status"], "missing")
        self.assertIsNone(result["file_size_bytes"])
        self.assertIsNone(result["modified_at_utc"])

    def test_empty_dataset_still_reports_file_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.csv"
            path.write_bytes(b"")
            service = ExperimentService()
            service.FILES = {"metrics": path}
            result = service.get_dataset_status()["metrics"]

        self.assertEqual(result["status"], "empty")
        self.assertEqual(result["file_size_bytes"], 0)
        self.assertIsInstance(result["modified_at_utc"], str)


if __name__ == "__main__":
    unittest.main()
