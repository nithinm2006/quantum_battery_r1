"""Tests for dependency-version metadata collection."""

import unittest
from unittest.mock import patch

from reporting.experiment_metadata import get_dependency_versions


class DependencyMetadataTests(unittest.TestCase):
    def test_returns_version_for_installed_distribution(self):
        with patch(
            "reporting.experiment_metadata.version",
            return_value="1.2.3",
        ):
            versions = get_dependency_versions({"flask": "Flask"})
        self.assertEqual(versions, {"flask": "1.2.3"})

    def test_missing_optional_distribution_is_recorded_as_none(self):
        from importlib.metadata import PackageNotFoundError

        with patch(
            "reporting.experiment_metadata.version",
            side_effect=PackageNotFoundError,
        ):
            versions = get_dependency_versions({"qiskit": "qiskit"})
        self.assertIsNone(versions["qiskit"])

    def test_collects_each_requested_dependency(self):
        calls = []

        def fake_version(distribution):
            calls.append(distribution)
            return "0.0.1"

        with patch(
            "reporting.experiment_metadata.version",
            side_effect=fake_version,
        ):
            versions = get_dependency_versions(
                {"numpy": "numpy", "gymnasium": "gymnasium"}
            )

        self.assertEqual(set(versions), {"numpy", "gymnasium"})
        self.assertEqual(calls, ["numpy", "gymnasium"])


if __name__ == "__main__":
    unittest.main()
