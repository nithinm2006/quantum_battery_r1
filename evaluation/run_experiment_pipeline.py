
import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "evaluation"
RESULTS = ROOT / "results"
ANALYSIS = RESULTS / "analysis"
FIGURES = RESULTS / "figures"


STEPS = [
    {
        "name": "Robustness evaluation",
        "script": "evaluate_quantum_robustness.py",
        "outputs": [
            RESULTS / "quantum_robustness_summary.csv",
            RESULTS / "quantum_robustness_paired_comparison.csv",
        ],
    },
    {
        "name": "Robustness visualization",
        "script": "visualize_quantum_robustness.py",
        "outputs": [
            FIGURES / "robustness_mean_reward.png",
            FIGURES / "robustness_terminal_soc_success.png",
            FIGURES / "robustness_energy_cost.png",
            FIGURES / "robustness_reward_change.png",
            FIGURES / "robustness_paired_confidence_intervals.png",
        ],
    },
    {
        "name": "Agent performance analysis",
        "script": "analyze_agent_performance.py",
        "outputs": [
            ANALYSIS / "agent_performance_ranking.csv",
            ANALYSIS / "agent_paired_statistical_analysis.csv",
            ANALYSIS / "agent_performance_report.md",
        ],
    },
    {
        "name": "Comprehensive report generation",
        "script": "build_experiment_report.py",
        "outputs": [
            ANALYSIS / "comprehensive_experiment_report.md",
        ],
    },
]


def run_step(step, index, total):
    script_path = EVALUATION / step["script"]

    print("\n" + "=" * 65)
    print(f"STEP {index}/{total}: {step['name']}")
    print("=" * 65)

    if not script_path.exists():
        raise FileNotFoundError(
            f"Pipeline script not found: {script_path}"
        )

    start = time.perf_counter()

    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=ROOT,
        check=True,
    )

    elapsed = time.perf_counter() - start

    missing_outputs = [
        path for path in step["outputs"]
        if not path.exists()
    ]

    if missing_outputs:
        missing = "\n".join(str(path) for path in missing_outputs)
        raise RuntimeError(
            f"{step['name']} completed but expected outputs are missing:\n"
            f"{missing}"
        )

    print(f"\nCompleted: {step['name']}")
    print(f"Execution time: {elapsed:.2f} seconds")
    print("Output validation: PASSED")

    return elapsed


def main():
    parser = argparse.ArgumentParser(
        description="Run the Quantum Battery RL evaluation pipeline."
    )

    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help=(
            "Skip robustness evaluation and use existing robustness "
            "CSV files to regenerate analysis and reports."
        ),
    )

    args = parser.parse_args()

    print("=" * 65)
    print("QUANTUM BATTERY RL - EXPERIMENT EVALUATION PIPELINE")
    print("=" * 65)
    print(f"Project directory: {ROOT}")

    if args.analysis_only:
        print("\nMode: Analysis only")
        print("Existing robustness results will be reused.")
        steps = STEPS[1:]
    else:
        print("\nMode: Full evaluation")
        print("Robustness evaluation will run again.")
        steps = STEPS

    total_start = time.perf_counter()
    completed = 0

    try:
        for index, step in enumerate(steps, start=1):
            run_step(step, index, len(steps))
            completed += 1

    except (subprocess.CalledProcessError, FileNotFoundError, RuntimeError) as error:
        print("\n" + "!" * 65)
        print("PIPELINE FAILED")
        print("!" * 65)
        print(f"Completed steps: {completed}/{len(steps)}")
        print(f"Reason: {error}")
        sys.exit(1)

    total_elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 65)
    print("EXPERIMENT EVALUATION PIPELINE COMPLETED")
    print("=" * 65)
    print(f"Successful steps: {completed}/{len(steps)}")
    print(f"Total execution time: {total_elapsed:.2f} seconds")

    print("\nFinal report:")
    print(ANALYSIS / "comprehensive_experiment_report.md")


if __name__ == "__main__":
    main()
