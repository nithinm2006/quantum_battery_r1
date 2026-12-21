
from pathlib import Path

import pandas as pd


# Project root: quantum_battery_r1/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


class ExperimentService:
    """Loads and prepares experiment results for the dashboard."""

    FILES = {
        "agent_ranking": RESULTS_DIR / "analysis" / "agent_performance_ranking.csv",
        "quantum_training": RESULTS_DIR / "quantum_training_history.csv",
        "robustness": RESULTS_DIR / "quantum_robustness_summary.csv",
        "agent_comparison": RESULTS_DIR / "quantum_agent_comparison_summary.csv",
        "policy_behavior": RESULTS_DIR / "policy_behavior_summary.csv",
        "ablation": RESULTS_DIR / "quantum_ablation_summary.csv",
        "reward_decomposition": (
            RESULTS_DIR / "analysis" / "reward_decomposition_summary.csv"
        ),
    }

    @staticmethod
    def _load_csv(path):
        """Load a CSV safely and return an empty DataFrame if unavailable."""
        if not path.exists():
            return pd.DataFrame()

        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            # A zero-byte CSV has no rows or header; treat it as unavailable data.
            return pd.DataFrame()
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
            print(f"Could not read {path.name}: {error}")
            return pd.DataFrame()

    @staticmethod
    def _to_records(dataframe):
        """Convert a DataFrame into JSON-friendly records."""
        if dataframe.empty:
            return []

        # Replace missing and non-finite numeric values with None so Flask
        # never has to serialize NaN or Infinity into dashboard JSON.
        cleaned = dataframe.astype(object).where(pd.notna(dataframe), None)
        cleaned = cleaned.replace(
            [float("inf"), float("-inf")],
            None,
        )
        return cleaned.to_dict(orient="records")

    @staticmethod
    def _to_number(value, default=None):
        """Safely convert a value into a Python number."""
        try:
            number = float(value)

            if pd.isna(number) or number in (float("inf"), float("-inf")):
                return default

            return number
        except (TypeError, ValueError):
            return default

    def get_dataset_status(self):
        """Report availability and basic readability of dashboard datasets."""
        status = {}
        for dataset_name, path in self.FILES.items():
            entry = {
                "status": "missing",
                "rows": 0,
                "columns": 0,
                "file_size_bytes": None,
                "modified_at_utc": None,
                "message": "File does not exist.",
            }
            if path.exists():
                try:
                    file_stat = path.stat()
                    entry.update({
                        "file_size_bytes": int(file_stat.st_size),
                        "modified_at_utc": (
                            pd.Timestamp(file_stat.st_mtime, unit="s", tz="UTC")
                            .isoformat()
                        ),
                    })
                    dataframe = pd.read_csv(path)
                    if dataframe.empty:
                        entry.update({
                            "status": "empty",
                            "message": "CSV contains no data rows.",
                        })
                    else:
                        entry.update({
                            "status": "available",
                            "rows": int(len(dataframe)),
                            "columns": int(len(dataframe.columns)),
                            "message": "CSV loaded successfully.",
                        })
                except pd.errors.EmptyDataError:
                    entry.update({
                        "status": "empty",
                        "message": "CSV file is empty and contains no header or data rows.",
                    })
                except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
                    entry.update({
                        "status": "unreadable",
                        "message": str(error),
                    })
            status[dataset_name] = entry
        return status

    def get_agent_ranking(self):
        """Return performance ranking of all evaluated agents."""
        df = self._load_csv(self.FILES["agent_ranking"])

        if df.empty:
            return []

        return self._to_records(df)

    def get_quantum_training_history(self):
        """Return quantum policy training history."""
        df = self._load_csv(self.FILES["quantum_training"])

        if df.empty:
            return []

        return self._to_records(df)

    def get_robustness_results(self):
        """Return robustness evaluation results."""
        df = self._load_csv(self.FILES["robustness"])

        if df.empty:
            return []

        return self._to_records(df)

    def get_agent_comparison(self):
        """Return detailed agent comparison results."""
        df = self._load_csv(self.FILES["agent_comparison"])

        if df.empty:
            return []

        return self._to_records(df)

    def get_policy_behavior(self):
        """Return agent action distribution and behavior statistics."""
        df = self._load_csv(self.FILES["policy_behavior"])

        if df.empty:
            return []

        return self._to_records(df)

    def get_ablation_results(self):
        """Return quantum circuit architecture ablation results."""
        df = self._load_csv(self.FILES["ablation"])

        if df.empty:
            return []

        return self._to_records(df)

    def get_reward_decomposition(self):
        """Return reward and cost breakdown results."""
        df = self._load_csv(self.FILES["reward_decomposition"])

        if df.empty:
            return []

        return self._to_records(df)

    def get_dashboard_summary(self):
        """Build the overview dashboard summary from actual evaluation data."""

        ranking = self.get_agent_ranking()
        comparison = self.get_agent_comparison()
        training = self.get_quantum_training_history()

        quantum_ranking = next(
            (
                agent for agent in ranking
                if agent.get("agent") == "Quantum Policy"
            ),
            None,
        )

        quantum_comparison = next(
            (
                agent for agent in comparison
                if agent.get("agent") == "Quantum Policy"
            ),
            None,
        )

        latest_training = training[-1] if training else {}

        return {
            "agents_evaluated": len(ranking),
            "agent_ranking": ranking,
            "quantum_policy": {
                "average_reward": (
                    quantum_ranking.get("average_reward")
                    if quantum_ranking else None
                ),
                "terminal_soc_success": (
                    quantum_ranking.get("average_terminal_soc_success")
                    if quantum_ranking else None
                ),
                "average_energy_cost": (
                    quantum_ranking.get("average_energy_cost")
                    if quantum_ranking else None
                ),
                "experiment_mean_reward": (
                    quantum_comparison.get("mean_reward")
                    if quantum_comparison else None
                ),
                "experiment_terminal_soc_success": (
                    quantum_comparison.get("terminal_soc_success_rate")
                    if quantum_comparison else None
                ),
            },
            "training": {
                "iterations_recorded": len(training),
                "latest_training_reward": self._to_number(
                    latest_training.get("training_reward")
                ),
                "latest_validation_reward": self._to_number(
                    latest_training.get("validation_reward")
                ),
                "best_validation_reward": self._to_number(
                    latest_training.get("best_validation_reward")
                ),
            },
        }

    def get_all_dashboard_data(self):
        """Return all experiment datasets required by dashboard screens."""
        return {
            "summary": self.get_dashboard_summary(),
            "agent_ranking": self.get_agent_ranking(),
            "agent_comparison": self.get_agent_comparison(),
            "quantum_training": self.get_quantum_training_history(),
            "robustness": self.get_robustness_results(),
            "policy_behavior": self.get_policy_behavior(),
            "ablation": self.get_ablation_results(),
            "reward_decomposition": self.get_reward_decomposition(),
        }


# Reusable service instance for Flask routes.
experiment_service = ExperimentService()
