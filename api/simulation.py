
from pathlib import Path

import numpy as np
from flask import Blueprint, jsonify, request

from env.battery_env import BatteryEnv
from agents.quantum_policy import QuantumPolicy


simulation_bp = Blueprint("simulation", __name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUANTUM_WEIGHTS_PATH = (
    PROJECT_ROOT / "models" / "quantum_policy_best_weights.npy"
)

# Simulation state
env = None
current_observation = None

episode_reward = 0.0
total_energy_cost = 0.0
total_charge_energy = 0.0
total_discharge_energy = 0.0
total_battery_throughput = 0.0
total_wear_penalty = 0.0
total_terminal_penalty = 0.0
episode_steps = 0
last_info = None
is_finished = False

# Quantum agent
quantum_policy = None


def validate_simulation_seed(seed):
    """Accept only non-negative integer seeds (or None for random seeding)."""
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a non-negative integer or null.")
    return seed


def get_json_object():
    """Return the request JSON body as an object, rejecting arrays/scalars."""
    data = request.get_json(silent=True)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


def validate_simulation_config(data):
    """Validate numeric simulation settings before constructing the environment."""
    defaults = {
        "capacity": 100.0,
        "max_power": 25.0,
        "initial_soc": 0.5,
    }
    validated = {}
    for name, default in defaults.items():
        value = data.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number.")
        numeric_value = float(value)
        if not np.isfinite(numeric_value):
            raise ValueError(f"{name} must be a finite number.")
        validated[name] = numeric_value
    return validated


def load_quantum_policy():
    """Load the best trained Quantum Policy checkpoint."""
    global quantum_policy

    if quantum_policy is not None:
        return quantum_policy

    if not QUANTUM_WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Quantum weights not found: {QUANTUM_WEIGHTS_PATH}"
        )

    policy = QuantumPolicy()

    try:
        weights = np.load(QUANTUM_WEIGHTS_PATH, allow_pickle=False)
    except (OSError, EOFError, ValueError) as error:
        raise ValueError(
            f"Quantum checkpoint is unreadable or corrupted: {error}"
        ) from error

    expected_shape = policy.weights.shape
    if weights.shape != expected_shape:
        raise ValueError(
            f"Quantum checkpoint has shape {weights.shape}; "
            f"expected {expected_shape}."
        )

    if not np.all(np.isfinite(weights)):
        raise ValueError(
            "Quantum checkpoint contains non-finite weights."
        )

    policy.set_weights(weights)

    quantum_policy = policy

    return quantum_policy


def observation_to_dict(observation):
    return {
        "soc_normalized": float(observation[0]),
        "price_normalized": float(observation[1]),
        "demand_normalized": float(observation[2]),
        "hour_normalized": float(observation[3])
    }


def get_state():
    if env is None:
        return None

    hour = min(env.current_step, 23)

    return {
        "hour": hour,
        "soc": float(env.soc),
        "soc_percentage": float(env.soc / env.capacity * 100),
        "capacity": float(env.capacity),
        "price": float(env.prices[hour]),
        "demand": float(env.demands[hour]),
        "max_power": float(env.max_power),
        "episode_reward": float(episode_reward),
        "total_energy_cost": float(total_energy_cost),
        "total_charge_energy": float(total_charge_energy),
        "total_discharge_energy": float(total_discharge_energy),
        "total_battery_throughput": float(total_battery_throughput),
        "total_wear_penalty": float(total_wear_penalty),
        "total_terminal_penalty": float(total_terminal_penalty),
        "episode_steps": episode_steps,
        "is_finished": is_finished,
        "last_action": last_info["action"] if last_info else None,
        "last_info": last_info
    }


def execute_action(action):
    """Execute an action and update the shared simulation state."""
    global current_observation
    global episode_reward, total_energy_cost
    global total_charge_energy, total_discharge_energy
    global total_battery_throughput, total_wear_penalty
    global total_terminal_penalty
    global episode_steps, last_info, is_finished

    observation, reward, terminated, truncated, info = env.step(action)

    current_observation = observation
    episode_reward += float(reward)
    total_energy_cost += float(info["energy_cost"])
    total_charge_energy += float(info["charge_energy"])
    total_discharge_energy += float(info["discharge_energy"])
    total_battery_throughput += float(info["throughput"])
    total_wear_penalty += float(info["wear_penalty"])
    total_terminal_penalty += float(info["terminal_penalty"])
    episode_steps += 1
    is_finished = bool(terminated or truncated)

    last_info = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in info.items()
    }

    return {
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "observation": observation_to_dict(observation),
        "state": get_state()
    }


def validate_action_probabilities(probabilities):
    """Validate the quantum policy output before selecting an action."""
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (3,):
        raise ValueError(
            f"Quantum policy must return 3 action probabilities; got {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Quantum policy probabilities must be finite.")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("Quantum policy probabilities must be between 0 and 1.")
    if not np.isclose(float(values.sum()), 1.0, rtol=1e-6, atol=1e-8):
        raise ValueError("Quantum policy probabilities must sum to 1.")
    return values


def action_name(action):
    return {
        0: "Charge",
        1: "Discharge",
        2: "Hold"
    }[action]


@simulation_bp.route("/api/simulation/start", methods=["POST"])
def start_simulation():
    global env, current_observation
    global episode_reward, total_energy_cost
    global total_charge_energy, total_discharge_energy
    global total_battery_throughput, total_wear_penalty
    global total_terminal_penalty
    global episode_steps, last_info, is_finished

    try:
        data = get_json_object()
        config = validate_simulation_config(data)

        env = BatteryEnv(**config)

        current_observation, info = env.reset(
            seed=validate_simulation_seed(data.get("seed"))
        )

        episode_reward = 0.0
        total_energy_cost = 0.0
        total_charge_energy = 0.0
        total_discharge_energy = 0.0
        total_battery_throughput = 0.0
        total_wear_penalty = 0.0
        total_terminal_penalty = 0.0
        episode_steps = 0
        last_info = None
        is_finished = False

        return jsonify({
            "status": "success",
            "message": "Simulation started",
            "observation": observation_to_dict(current_observation),
            "state": get_state()
        })

    except (TypeError, ValueError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


@simulation_bp.route("/api/simulation/step", methods=["POST"])
def simulation_step():
    if env is None:
        return jsonify({
            "status": "error",
            "message": "Start a simulation first."
        }), 400

    if is_finished:
        return jsonify({
            "status": "error",
            "message": "Episode finished. Reset or start a new simulation."
        }), 400

    try:
        data = get_json_object()
    except ValueError as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    if "action" not in data:
        return jsonify({
            "status": "error",
            "message": "Missing action. Use 0, 1 or 2."
        }), 400

    try:
        raw_action = data["action"]

        # JSON booleans are Python integers, so reject them explicitly.
        if isinstance(raw_action, bool) or not isinstance(raw_action, int):
            raise ValueError("Action must be an integer: 0, 1 or 2.")

        action = raw_action

        if action not in (0, 1, 2):
            raise ValueError("Action must be 0, 1 or 2.")

        result = execute_action(action)

        return jsonify({
            "status": "success",
            "action": action,
            "action_name": action_name(action),
            **result
        })

    except (TypeError, ValueError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


@simulation_bp.route("/api/simulation/auto-step", methods=["POST"])
def quantum_auto_step():
    """Let the trained Quantum Policy select and execute an action."""

    if env is None:
        return jsonify({
            "status": "error",
            "message": "Start a simulation first."
        }), 400

    if is_finished:
        return jsonify({
            "status": "error",
            "message": "Episode finished. Reset or start a new simulation."
        }), 400

    try:
        policy = load_quantum_policy()

        # Get probabilities from the trained quantum circuit.
        probabilities = validate_action_probabilities(
            policy.action_probabilities(current_observation)
        )

        # Deterministic action selection.
        action = int(np.argmax(probabilities))

        result = execute_action(action)

        return jsonify({
            "status": "success",
            "agent": "Quantum Policy",
            "model": "Best validation checkpoint",
            "action": action,
            "action_name": action_name(action),
            "action_probabilities": {
                "charge": float(probabilities[0]),
                "discharge": float(probabilities[1]),
                "hold": float(probabilities[2])
            },
            **result
        })

    except (FileNotFoundError, ValueError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 500


@simulation_bp.route("/api/simulation/summary", methods=["GET"])
def simulation_summary():
    """Return cumulative metrics for the active battery episode."""
    if env is None:
        return jsonify({
            "status": "error",
            "message": "No active simulation. Start one first."
        }), 400

    summary = {
        "episode_steps": int(episode_steps),
        "episode_complete": bool(is_finished),
        "episode_reward": float(episode_reward),
        "total_energy_cost": float(total_energy_cost),
        "total_charge_energy": float(total_charge_energy),
        "total_discharge_energy": float(total_discharge_energy),
        "total_battery_throughput": float(total_battery_throughput),
        "total_wear_penalty": float(total_wear_penalty),
        "total_terminal_penalty": float(total_terminal_penalty),
        "final_soc": float(env.soc),
        "final_soc_percentage": float(env.soc / env.capacity * 100),
        "terminal_soc_met": (
            bool(last_info["terminal_soc_met"])
            if is_finished and last_info is not None
            else None
        ),
        "average_reward_per_step": (
            float(episode_reward / episode_steps)
            if episode_steps else 0.0
        ),
    }

    return jsonify({
        "status": "success",
        "summary": summary
    })


@simulation_bp.route("/api/simulation/state", methods=["GET"])
def simulation_state():
    if env is None:
        return jsonify({
            "status": "error",
            "message": "No active simulation. Start one first."
        }), 400

    return jsonify({
        "status": "success",
        "state": get_state()
    })


@simulation_bp.route("/api/simulation/reset", methods=["POST"])
def reset_simulation():
    global current_observation
    global episode_reward, total_energy_cost
    global total_charge_energy, total_discharge_energy
    global total_battery_throughput, total_wear_penalty
    global total_terminal_penalty
    global episode_steps, last_info, is_finished

    if env is None:
        return jsonify({
            "status": "error",
            "message": "Start a simulation first."
        }), 400

    try:
        data = get_json_object()
        seed = validate_simulation_seed(data.get("seed"))
        current_observation, info = env.reset(seed=seed)
    except (TypeError, ValueError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400


    episode_reward = 0.0
    total_energy_cost = 0.0
    total_charge_energy = 0.0
    total_discharge_energy = 0.0
    total_battery_throughput = 0.0
    total_wear_penalty = 0.0
    total_terminal_penalty = 0.0
    episode_steps = 0
    last_info = None
    is_finished = False

    return jsonify({
        "status": "success",
        "message": "Simulation reset",
        "observation": observation_to_dict(current_observation),
        "state": get_state()
    })


@simulation_bp.route("/api/simulation/agent", methods=["GET"])
def quantum_agent_status():
    try:
        policy = load_quantum_policy()

        return jsonify({
            "status": "success",
            "agent": "Quantum Policy",
            "weights_loaded": True,
            "weights_path": str(QUANTUM_WEIGHTS_PATH),
            "weight_shape": list(policy.weights.shape),
            "trainable_parameters": int(policy.weights.size)
        })

    except (FileNotFoundError, ValueError) as error:
        return jsonify({
            "status": "error",
            "weights_loaded": False,
            "message": str(error)
        }), 500
