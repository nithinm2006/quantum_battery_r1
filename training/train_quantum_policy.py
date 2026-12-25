import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.experiment_config import (
    TRAINING_SEED,
    TRAINING_ITERATIONS,
    EPISODES_PER_ESTIMATE,
    SPSA_LEARNING_RATE,
    SPSA_PERTURBATION,
    VALIDATION_SEED_OFFSET,
    VALIDATION_EPISODES,
    EXPERIMENT_NAME,
)    

from env.battery_env import BatteryEnv
from agents.quantum_policy import QuantumPolicy


MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

FINAL_WEIGHTS_PATH = MODELS_DIR / "quantum_policy_weights.npy"
BEST_WEIGHTS_PATH = MODELS_DIR / "quantum_policy_best_weights.npy"
CHECKPOINT_PATH = MODELS_DIR / "quantum_training_checkpoint.npz"
HISTORY_PATH = RESULTS_DIR / "quantum_training_history.csv"


def run_episode(
    env,
    policy,
    seed,
    deterministic=False,
    action_seed=None,
):
    observation, _ = env.reset(seed=int(seed))

    # Independent RNG for reproducible stochastic actions.
    action_rng = (
        np.random.default_rng(int(action_seed))
        if action_seed is not None
        else None
    )

    total_reward = 0.0
    total_energy_cost = 0.0
    total_wear_penalty = 0.0
    total_terminal_penalty = 0.0

    terminated = False
    truncated = False
    info = {}

    while not (terminated or truncated):
        if deterministic:
            action = policy.select_action(observation)
        else:
            action = policy.sample_action(
                observation,
                rng=action_rng,
            )

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        total_energy_cost += info["energy_cost"]
        total_wear_penalty += info["wear_penalty"]
        total_terminal_penalty += info["terminal_penalty"]

    return {
        "reward": float(total_reward),
        "energy_cost": float(total_energy_cost),
        "wear_penalty": float(total_wear_penalty),
        "terminal_penalty": float(total_terminal_penalty),
        "final_soc": float(info["soc"]),
        "terminal_soc_met": bool(info["terminal_soc_met"]),
    }


def evaluate_weights(env, policy, weights, seeds):
    """
    Evaluate policy weights using stochastic action selection.

    Each environment seed gets a matching action RNG seed.
    This reduces randomness when comparing SPSA perturbations.
    """
    policy.set_weights(weights)

    returns = []

    for seed in seeds:
        action_seed = (
            int(seed) + 104729
        ) % (2**32)

        result = run_episode(
            env,
            policy,
            seed,
            deterministic=False,
            action_seed=action_seed,
        )

        returns.append(result["reward"])

    return float(np.mean(returns))


def save_checkpoint(
    weights,
    iteration,
    best_weights,
    best_reward,
    rng,
    history,
):
    """Atomically save enough state to resume training."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_data = {
        "weights": weights.tolist(),
        "iteration": int(iteration),
        "best_weights": best_weights.tolist(),
        "best_reward": float(best_reward),
        "rng_state": rng.bit_generator.state,
        "history": history,
         "experiment_name": EXPERIMENT_NAME,
         "experiment_config": {
                 "seed": TRAINING_SEED,
    "iterations": TRAINING_ITERATIONS,
    "episodes_per_estimate": EPISODES_PER_ESTIMATE,
    "learning_rate": SPSA_LEARNING_RATE,
    "perturbation": SPSA_PERTURBATION,
    "validation_seed_offset": VALIDATION_SEED_OFFSET,
    "validation_episodes": VALIDATION_EPISODES,
      },
    }

    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")

    with temporary_path.open("wb") as file:
        np.savez(
            file,
            checkpoint_json=np.array(json.dumps(checkpoint_data)),
        )

    temporary_path.replace(CHECKPOINT_PATH)


def validate_training_checkpoint(checkpoint, expected_shape):
    """Validate checkpoint structure and numeric state before resuming."""

    required = {
        "weights",
        "iteration",
        "best_weights",
        "best_reward",
        "rng_state",
        "history",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(
            f"Training checkpoint is missing required fields: {missing}"
        )

    weights = np.asarray(checkpoint["weights"], dtype=float)
    best_weights = np.asarray(checkpoint["best_weights"], dtype=float)

    if weights.shape != tuple(expected_shape):
        raise ValueError(
            f"Training checkpoint weights have shape {weights.shape}; "
            f"expected {tuple(expected_shape)}."
        )
    if best_weights.shape != tuple(expected_shape):
        raise ValueError(
            f"Training checkpoint best_weights have shape "
            f"{best_weights.shape}; expected {tuple(expected_shape)}."
        )
    if not np.all(np.isfinite(weights)):
        raise ValueError("Training checkpoint weights contain non-finite values.")
    if not np.all(np.isfinite(best_weights)):
        raise ValueError(
            "Training checkpoint best_weights contain non-finite values."
        )

    iteration = checkpoint["iteration"]
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Training checkpoint iteration must be a non-negative integer.")

    try:
        best_reward = float(checkpoint["best_reward"])
    except (TypeError, ValueError) as error:
        raise ValueError("Training checkpoint best_reward must be numeric.") from error
    if not np.isfinite(best_reward):
        raise ValueError("Training checkpoint best_reward must be finite.")

    history = checkpoint["history"]
    if not isinstance(history, list):
        raise ValueError("Training checkpoint history must be a list.")

    previous_iteration = 0
    for index, record in enumerate(history):
        if not isinstance(record, dict):
            raise ValueError(
                f"Training checkpoint history entry {index} must be an object."
            )
        record_iteration = record.get("iteration")
        if (
            isinstance(record_iteration, bool)
            or not isinstance(record_iteration, int)
            or record_iteration <= previous_iteration
            or record_iteration > iteration
        ):
            raise ValueError(
                f"Training checkpoint history entry {index} has an invalid iteration."
            )
        previous_iteration = record_iteration

        numeric_history_fields = (
            "reward_plus",
            "reward_minus",
            "gradient_estimate_norm",
            "training_reward",
            "validation_reward",
            "best_validation_reward",
            "energy_cost",
            "wear_penalty",
            "terminal_penalty",
            "final_soc",
        )
        for field in numeric_history_fields:
            if field not in record:
                continue
            value = record[field]
            if isinstance(value, bool):
                raise ValueError(
                    f"Training checkpoint history entry {index} field "
                    f"'{field}' must be a finite number."
                )
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Training checkpoint history entry {index} field "
                    f"'{field}' must be a finite number."
                ) from error
            if not np.isfinite(numeric_value):
                raise ValueError(
                    f"Training checkpoint history entry {index} field "
                    f"'{field}' must be a finite number."
                )

        for field in ("is_best_policy", "terminal_soc_met"):
            if field in record and not isinstance(record[field], bool):
                raise ValueError(
                    f"Training checkpoint history entry {index} field "
                    f"'{field}' must be a boolean."
                )

    if not isinstance(checkpoint["rng_state"], dict):
        raise ValueError("Training checkpoint rng_state must be an object.")

    try:
        probe_rng = np.random.default_rng()
        probe_rng.bit_generator.state = checkpoint["rng_state"]
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(
            f"Training checkpoint RNG state is invalid: {error}"
        ) from error

    return checkpoint


def load_checkpoint():
    """Load saved training state."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"No checkpoint found at: {CHECKPOINT_PATH}"
        )

    try:
        with np.load(CHECKPOINT_PATH, allow_pickle=False) as data:
            checkpoint_data = json.loads(
                str(data["checkpoint_json"].item())
            )
    except (OSError, EOFError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Training checkpoint is corrupted or unreadable: {error}"
        ) from error

    expected_shape = QuantumPolicy().weights.shape
    return validate_training_checkpoint(
        checkpoint_data,
        expected_shape,
    )


def validate_training_parameters(
    iterations,
    episodes_per_estimate,
    seed,
    learning_rate,
    perturbation,
):
    """Reject invalid training settings before starting a training run."""
    integer_parameters = {
        "iterations": iterations,
        "episodes_per_estimate": episodes_per_estimate,
        "seed": seed,
    }
    for name, value in integer_parameters.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer.")
        if value < (0 if name == "seed" else 1):
            qualifier = "non-negative" if name == "seed" else "positive"
            raise ValueError(f"{name} must be a {qualifier} integer.")

    for name, value in {
        "learning_rate": learning_rate,
        "perturbation": perturbation,
    }.items():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be a finite positive number.") from error
        if not np.isfinite(numeric_value) or numeric_value <= 0:
            raise ValueError(f"{name} must be a finite positive number.")


def train_quantum_policy(
    iterations=TRAINING_ITERATIONS,
    episodes_per_estimate=EPISODES_PER_ESTIMATE,
    seed=TRAINING_SEED,
    learning_rate=SPSA_LEARNING_RATE,
    perturbation=SPSA_PERTURBATION,
    resume=False,
):
    """
    SPSA policy optimization with checkpointing.

    When resume=True, training continues from the saved checkpoint.
    The iterations argument is the total target iteration count.
    """
    validate_training_parameters(
        iterations,
        episodes_per_estimate,
        seed,
        learning_rate,
        perturbation,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    env = BatteryEnv()
    policy = QuantumPolicy(seed=seed)
    rng = np.random.default_rng(seed)

    # Fixed validation scenarios used to select the best policy.
    validation_seeds = [
    int(value)
    for value in np.random.default_rng(
        seed + VALIDATION_SEED_OFFSET
    ).integers(
        0,
        1_000_000,
        size=VALIDATION_EPISODES,
    )
]

    if resume:
        checkpoint = load_checkpoint()

        weights = np.asarray(checkpoint["weights"], dtype=float)
        best_weights = np.asarray(
            checkpoint["best_weights"], dtype=float
        )
        start_iteration = int(checkpoint["iteration"]) + 1
        best_reward = float(checkpoint["best_reward"])
        history = checkpoint["history"]

        rng.bit_generator.state = checkpoint["rng_state"]
        policy.set_weights(weights)

        print(
            f"Resuming from iteration {start_iteration - 1}. "
            f"Best validation reward: {best_reward:.2f}"
        )
    else:
        weights = policy.weights.copy()
        best_weights = weights.copy()
        start_iteration = 1
        best_reward = evaluate_weights(
            env, policy, best_weights, validation_seeds
        )
        history = []

        print(
            f"Starting fresh training. Initial validation reward: "
            f"{best_reward:.2f}"
        )

    try:
        for iteration in range(start_iteration, iterations + 1):
            # Rademacher perturbation: each parameter is +1 or -1.
            delta = rng.choice([-1.0, 1.0], size=weights.shape)

            plus_weights = weights + perturbation * delta
            minus_weights = weights - perturbation * delta

            # Matching daily scenarios for both SPSA perturbations.
            episode_seeds = [
                int(value)
                for value in rng.integers(
                    0, 1_000_000, size=episodes_per_estimate
                )
            ]

            reward_plus = evaluate_weights(
                env, policy, plus_weights, episode_seeds
            )
            reward_minus = evaluate_weights(
                env, policy, minus_weights, episode_seeds
            )

            gradient_estimate = (
                (reward_plus - reward_minus)
                / (2.0 * perturbation * 1000.0)
            ) * delta

            weights = weights + learning_rate * gradient_estimate
            policy.set_weights(weights)

            # Evaluate the updated policy on fixed validation scenarios.
            validation_reward = evaluate_weights(
                env, policy, weights, validation_seeds
            )

            is_best = validation_reward > best_reward
            if is_best:
                best_reward = validation_reward
                best_weights = weights.copy()
                np.save(BEST_WEIGHTS_PATH, best_weights)

            # Separate stochastic rollout for training progress metrics.
            report_seed = int(rng.integers(0, 1_000_000))
            report = run_episode(
                  env,
                 policy,
                 report_seed,
                 deterministic=False,
                 action_seed=(report_seed + 104729) % (2**32),
            )

            history.append({
                "iteration": iteration,
                "reward_plus": reward_plus,
                "reward_minus": reward_minus,
                "gradient_estimate_norm": float(
                    np.linalg.norm(gradient_estimate)
                ),
                "training_reward": report["reward"],
                "validation_reward": validation_reward,
                "best_validation_reward": best_reward,
                "is_best_policy": is_best,
                "energy_cost": report["energy_cost"],
                "wear_penalty": report["wear_penalty"],
                "terminal_penalty": report["terminal_penalty"],
                "final_soc": report["final_soc"],
                "terminal_soc_met": report["terminal_soc_met"],
            })

            # Save progress after every iteration.
            save_checkpoint(
                weights=weights,
                iteration=iteration,
                best_weights=best_weights,
                best_reward=best_reward,
                rng=rng,
                history=history,
            )

            if iteration % 10 == 0 or iteration == start_iteration:
                print(
                    f"Iteration {iteration}/{iterations} | "
                    f"Reward: {report['reward']:.2f} | "
                    f"Validation: {validation_reward:.2f} | "
                    f"Best: {best_reward:.2f} | "
                    f"SOC: {report['final_soc']:.1f}"
                )

    finally:
        env.close()

    # Save final policy and complete training history.
    np.save(FINAL_WEIGHTS_PATH, weights)
    np.save(BEST_WEIGHTS_PATH, best_weights)

    history_df = pd.DataFrame(history)
    history_df.to_csv(HISTORY_PATH, index=False)

    print("\nTraining completed.")
    print(f"Final weights: {FINAL_WEIGHTS_PATH}")
    print(f"Best weights: {BEST_WEIGHTS_PATH}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Training history: {HISTORY_PATH}")
    print(f"Best validation reward: {best_reward:.2f}")

    return history_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the hybrid quantum battery policy."
    )
    parser.add_argument(
    "--iterations",
    type=int,
    default=TRAINING_ITERATIONS,
    help="Total target number of SPSA iterations.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the saved checkpoint.",
    )
    args = parser.parse_args()

    train_quantum_policy(
        iterations=args.iterations,
        resume=args.resume,
    )