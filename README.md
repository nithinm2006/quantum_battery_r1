# Quantum Battery RL

A hybrid quantum-classical reinforcement learning project that investigates battery energy dispatch using a parameterized quantum policy and classical baselines.

The agent observes battery state of charge (SOC), normalized electricity price, normalized demand, and time of day. It chooses one of three actions:

- **Charge** — store energy in the battery.
- **Discharge** — supply energy from the battery.
- **Hold** — keep the current battery state unchanged.

## Project objectives

- Build a custom 24-hour battery energy management environment with Gymnasium.
- Implement a Variational Quantum Circuit (VQC) policy using Qiskit.
- Compare the quantum policy with rule-based and classical Q-learning baselines.
- Evaluate policy performance, robustness, action behaviour, and reward components.
- Expose experiment results and a live battery simulation through a Flask API and dashboard.

## Architecture

```text
Battery Environment (Gymnasium)
          |
          v
  RL Agents and Training
  |       |        |
Rule   Q-learning  Quantum Policy (Qiskit)
          |
          v
  Evaluation and Analysis
          |
          v
   Experiment CSV Results
          |
          v
 Flask Dashboard and Simulation API
          |
          v
      Web Dashboard
```

## Technology stack

- Python 3.11
- Gymnasium and NumPy
- Qiskit
- Pandas, Matplotlib and scikit-learn
- Flask
- HTML, CSS and JavaScript

## Repository structure

| Directory or file | Purpose |
|---|---|
| `agents/` | Quantum, Q-learning and rule-based agents |
| `env/` | Custom battery environment |
| `training/` | Agent training scripts |
| `evaluation/` | Benchmarking, robustness and analysis workflows |
| `analysis/` | Reward decomposition and related analysis |
| `api/` | Flask dashboard and live simulation endpoints |
| `services/` | Experiment-result loading and dashboard data services |
| `frontend/` | Dashboard templates, styles, scripts and assets |
| `config/` | Shared experiment configuration and random seeds |
| `validation/` | Experiment-result and reproducibility checks |
| `reporting/` | Experiment metadata and report generation |
| `tests/` | Automated tests |
| `models/` | Saved policy weights and training checkpoints |
| `results/` | Generated experiment results and reports |
| `docs/` | Design, workflow and QA documentation |

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/nithinm2006/quantum_battery_rl.git
cd quantum_battery_rl
```

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If dependency installation reports a platform-specific package error, use a supported Python 3.11 environment and install the package versions listed in `requirements.txt`.

## Run the dashboard

From the repository root, with the virtual environment activated:

```powershell
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Health check:

```text
http://127.0.0.1:5000/api/health
```

The dashboard reads generated experiment artifacts from `results/`. The live simulation uses the trained quantum policy checkpoint in `models/quantum_policy_best_weights.npy`.

## Main API routes

### Dashboard data

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/dashboard/summary` | Dashboard summary |
| GET | `/api/dashboard/all` | Combined dashboard datasets |
| GET | `/api/dashboard/agents` | Agent ranking |
| GET | `/api/dashboard/training` | Quantum training history |
| GET | `/api/dashboard/robustness` | Robustness results |
| GET | `/api/dashboard/behavior` | Policy behaviour |
| GET | `/api/dashboard/ablation` | Ablation results |
| GET | `/api/dashboard/reward-decomposition` | Reward component analysis |

### Live simulation

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/simulation/start` | Start a new battery episode |
| POST | `/api/simulation/step` | Execute action `0`, `1` or `2` |
| POST | `/api/simulation/auto-step` | Let the trained quantum policy choose an action |
| GET | `/api/simulation/state` | Read current simulation state |
| POST | `/api/simulation/reset` | Reset the active episode |
| GET | `/api/simulation/agent` | Check quantum checkpoint availability |

Example start request:

```json
{
  "capacity": 100,
  "max_power": 25,
  "initial_soc": 0.5,
  "seed": 42
}
```

Example manual step request:

```json
{
  "action": 2
}
```

Action mapping: `0 = Charge`, `1 = Discharge`, `2 = Hold`.

## Training and evaluation

Run scripts from the repository root after installing dependencies. The main entry points are:

- `training/train_quantum_policy.py` — train the quantum policy.
- `training/train_q_learning.py` — train the Q-learning baseline.
- `evaluation/run_experiment_pipeline.py` — run the experiment evaluation pipeline.
- `evaluation/classical_quantum_benchmark.py` — compare classical and quantum agents.
- `evaluation/evaluate_quantum_robustness.py` — evaluate quantum policy robustness.
- `evaluation/quantum_ablation_study.py` — run ablation experiments.
- `evaluation/policy_behavior_diagnostics.py` — inspect policy action behaviour.
- `validation/validate_experiment_results.py` — validate generated result artifacts.
- `validation/reproducibility_audit.py` — audit experiment metadata and reproducibility.

Check each script's configuration and expected input artifacts before running it. Training and evaluation can regenerate files under `models/` and `results/`.

## Run automated tests

```powershell
python -m unittest discover -s tests -v
```

Run the dashboard smoke test:

```powershell
python scripts/dashboard_smoke_test.py
```

Some evaluation tests require the development dependencies in `requirements.txt`. Dashboard endpoints that load experiment data also require their corresponding CSV files under `results/`.

## Experiment reproducibility

Shared random seeds and training/evaluation settings are defined in `config/experiment_config.py`. Experiment metadata and model checkpoints are used by the reproducibility audit. For a reproducible comparison, keep the configuration, checkpoint files, software versions, and evaluation inputs together with the generated results.

## Interpreting results

Compare agents across more than one metric. Reward, energy cost, terminal SOC success, and robustness describe different aspects of battery operation. A policy that performs better on terminal SOC success does not necessarily minimize energy cost or maximize average reward. Report the measured trade-offs rather than claiming that one agent is best on every metric.

## Dashboard design and QA

- `docs/dashboard_design_system.md` describes the dashboard visual design system.
- `docs/dashboard_live_data.md` describes the live data integration.
- `docs/dashboard_qa_checklist.md` contains manual dashboard QA checks.
- `docs/EVALUATION_WORKFLOW.md` describes the evaluation workflow.

## Project status

This repository contains the environment, agents, experiment workflows, Flask APIs, dashboard pages, and validation utilities. Final results depend on the experiment artifacts generated and available in the local `results/` directory.

## Author

Nithin
