
from pathlib import Path

import pandas as pd
import pytest

from evaluation.analyze_agent_performance import (
    create_agent_ranking,
    analyze_paired_comparisons,
)
from evaluation.build_experiment_report import (
    build_scenario_table,
    generate_report,
    load_csv,
)


@pytest.fixture
def sample_summary():
    return pd.DataFrame(
        [
            {
                "scenario": "normal",
                "agent": "Quantum",
                "episodes": 10,
                "mean_reward": -100.0,
                "std_reward": 10.0,
                "mean_energy_cost": 80.0,
                "mean_wear_penalty": 5.0,
                "mean_terminal_penalty": 15.0,
                "mean_final_soc": 0.8,
                "terminal_soc_success_rate": 0.9,
            },
            {
                "scenario": "normal",
                "agent": "Rule-Based",
                "episodes": 10,
                "mean_reward": -80.0,
                "std_reward": 8.0,
                "mean_energy_cost": 60.0,
                "mean_wear_penalty": 4.0,
                "mean_terminal_penalty": 16.0,
                "mean_final_soc": 0.7,
                "terminal_soc_success_rate": 0.8,
            },
            {
                "scenario": "high_demand_volatility",
                "agent": "Quantum",
                "episodes": 10,
                "mean_reward": -120.0,
                "std_reward": 12.0,
                "mean_energy_cost": 90.0,
                "mean_wear_penalty": 6.0,
                "mean_terminal_penalty": 24.0,
                "mean_final_soc": 0.75,
                "terminal_soc_success_rate": 0.8,
            },
            {
                "scenario": "high_demand_volatility",
                "agent": "Rule-Based",
                "episodes": 10,
                "mean_reward": -110.0,
                "std_reward": 9.0,
                "mean_energy_cost": 75.0,
                "mean_wear_penalty": 5.0,
                "mean_terminal_penalty": 30.0,
                "mean_final_soc": 0.65,
                "terminal_soc_success_rate": 0.7,
            },
        ]
    )


@pytest.fixture
def sample_paired():
    return pd.DataFrame(
        [
            {
                "scenario": "normal",
                "comparison_agent": "Rule-Based",
                "comparison_agent_wins": 8,
                "quantum_wins": 2,
                "ties": 0,
                "mean_reward_difference_vs_quantum": 20.0,
                "reward_difference_ci_95_lower": 10.0,
                "reward_difference_ci_95_upper": 30.0,
            },
            {
                "scenario": "high_demand_volatility",
                "comparison_agent": "Rule-Based",
                "comparison_agent_wins": 6,
                "quantum_wins": 4,
                "ties": 0,
                "mean_reward_difference_vs_quantum": 10.0,
                "reward_difference_ci_95_lower": -5.0,
                "reward_difference_ci_95_upper": 25.0,
            },
        ]
    )


def test_agent_ranking_orders_higher_reward_first(sample_summary):
    ranking = create_agent_ranking(sample_summary)

    assert ranking.iloc[0]["agent"] == "Rule-Based"
    assert ranking.iloc[0]["reward_rank"] == 1

    quantum = ranking[ranking["agent"] == "Quantum"].iloc[0]
    assert quantum["reward_rank"] == 2


def test_agent_ranking_calculates_average_reward(sample_summary):
    ranking = create_agent_ranking(sample_summary)

    quantum = ranking[ranking["agent"] == "Quantum"].iloc[0]
    rule_based = ranking[ranking["agent"] == "Rule-Based"].iloc[0]

    assert quantum["average_reward"] == pytest.approx(-110.0)
    assert rule_based["average_reward"] == pytest.approx(-95.0)


def test_paired_comparison_aggregates_win_counts(sample_paired):
    analysis, details = analyze_paired_comparisons(sample_paired)

    rule_based = analysis[
        analysis["comparison_agent"] == "Rule-Based"
    ].iloc[0]

    assert rule_based["total_comparison_wins"] == 14
    assert rule_based["total_quantum_wins"] == 6
    assert rule_based["total_ties"] == 0
    assert rule_based["scenarios_compared"] == 2


def test_confidence_interval_interpretation(sample_paired):
    _, details = analyze_paired_comparisons(sample_paired)

    normal = details[details["scenario"] == "normal"].iloc[0]
    high_demand = details[
        details["scenario"] == "high_demand_volatility"
    ].iloc[0]

    assert (
        normal["confidence_interval_interpretation"]
        == "Favours comparison agent"
    )

    assert (
        high_demand["confidence_interval_interpretation"]
        == "Inconclusive"
    )


def test_scenario_table_contains_all_agents(sample_summary):
    table = build_scenario_table(sample_summary)

    rendered_table = "\n".join(table)

    assert "Quantum" in rendered_table
    assert "Rule-Based" in rendered_table
    assert "high_demand_volatility" in rendered_table


def test_load_csv_rejects_missing_columns(tmp_path):
    csv_file = tmp_path / "invalid.csv"
    pd.DataFrame({"agent": ["Quantum"]}).to_csv(
        csv_file,
        index=False,
    )

    with pytest.raises(ValueError, match="missing columns"):
        load_csv(csv_file, ["agent", "mean_reward"])


def test_comprehensive_report_generation(
    sample_summary,
    sample_paired,
    tmp_path,
    monkeypatch,
):
    import evaluation.build_experiment_report as report_module

    analysis_dir = tmp_path / "analysis"
    figures_dir = tmp_path / "figures"
    figures_dir.mkdir()

    audit_file = tmp_path / "reproducibility_audit.md"
    audit_file.write_text("Reproducibility checks passed.")

    output_file = analysis_dir / "comprehensive_experiment_report.md"

    monkeypatch.setattr(report_module, "ANALYSIS", analysis_dir)
    monkeypatch.setattr(report_module, "FIGURES", figures_dir)
    monkeypatch.setattr(report_module, "AUDIT_FILE", audit_file)
    monkeypatch.setattr(report_module, "OUTPUT_FILE", output_file)

    ranking = create_agent_ranking(sample_summary)

    generated_path = generate_report(
        sample_summary,
        sample_paired,
        ranking,
    )

    assert generated_path.exists()

    content = generated_path.read_text(encoding="utf-8")

    assert "Comprehensive Quantum Battery RL Experiment Report" in content
    assert "Overall agent performance ranking" in content
    assert "Scenario-wise robustness results" in content
    assert "Paired statistical comparisons" in content
    assert "Reproducibility" in content
    assert "Quantum" in content
    assert "Rule-Based" in content
