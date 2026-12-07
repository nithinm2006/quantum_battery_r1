"""Unit tests for JSON-safe experiment result conversion."""

import math
import unittest

import pandas as pd

from services.experiment_service import ExperimentService


class ExperimentServiceSerializationTests(unittest.TestCase):
    def test_records_replace_nan_and_infinity_with_none(self):
        frame = pd.DataFrame(
            {
                "metric": [1.25, float("nan"), float("inf"), float("-inf")],
                "agent": ["Quantum", "Quantum", "Rule-Based", "Rule-Based"],
            }
        )

        records = ExperimentService._to_records(frame)

        self.assertEqual(records[0]["metric"], 1.25)
        self.assertIsNone(records[1]["metric"])
        self.assertIsNone(records[2]["metric"])
        self.assertIsNone(records[3]["metric"])

    def test_records_preserve_valid_values_and_column_names(self):
        frame = pd.DataFrame(
            [{"mean_reward": -42.5, "agent": "Quantum Policy"}]
        )

        self.assertEqual(
            ExperimentService._to_records(frame),
            [{"mean_reward": -42.5, "agent": "Quantum Policy"}],
        )

    def test_empty_dataframe_returns_empty_list(self):
        self.assertEqual(
            ExperimentService._to_records(pd.DataFrame()),
            [],
        )


if __name__ == "__main__":
    unittest.main()
