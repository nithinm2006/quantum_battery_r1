"""Unit tests for experiment CSV dataframe integrity checks."""

import unittest

import numpy as np
import pandas as pd

from validation.validate_experiment_results import (
    inspect_dataframe_integrity,
)


class ExperimentDataIntegrityTests(unittest.TestCase):
    def test_reports_empty_dataframe(self):
        errors, warnings = inspect_dataframe_integrity(
            pd.DataFrame(),
            "empty.csv",
        )
        self.assertTrue(any("empty" in error.lower() for error in errors))
        self.assertEqual(warnings, [])

    def test_reports_infinite_numeric_values(self):
        frame = pd.DataFrame({"reward": [1.0, np.inf]})
        errors, _ = inspect_dataframe_integrity(frame, "metrics.csv")
        self.assertTrue(any("Infinite" in error for error in errors))

    def test_reports_missing_numeric_values_as_warning(self):
        frame = pd.DataFrame({"reward": [1.0, np.nan]})
        errors, warnings = inspect_dataframe_integrity(frame, "metrics.csv")
        self.assertEqual(errors, [])
        self.assertTrue(any("missing numeric" in warning for warning in warnings))

    def test_reports_duplicate_column_names(self):
        frame = pd.DataFrame([[1, 2]], columns=["reward", "reward"])
        errors, _ = inspect_dataframe_integrity(frame, "duplicate.csv")
        self.assertTrue(any("duplicate columns" in error for error in errors))

    def test_accepts_valid_dataframe(self):
        frame = pd.DataFrame(
            {"agent": ["Quantum"], "reward": [-12.5]}
        )
        errors, warnings = inspect_dataframe_integrity(frame, "valid.csv")
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
