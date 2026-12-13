
from flask import Blueprint, jsonify

from services.experiment_service import experiment_service


dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/api/dashboard/summary", methods=["GET"])
def dashboard_summary():
    return jsonify(experiment_service.get_dashboard_summary())


@dashboard_bp.route("/api/dashboard/all", methods=["GET"])
def dashboard_all():
    return jsonify(experiment_service.get_all_dashboard_data())


@dashboard_bp.route("/api/dashboard/agents", methods=["GET"])
def dashboard_agents():
    return jsonify(experiment_service.get_agent_ranking())


@dashboard_bp.route("/api/dashboard/training", methods=["GET"])
def dashboard_training():
    return jsonify(experiment_service.get_quantum_training_history())


@dashboard_bp.route("/api/dashboard/robustness", methods=["GET"])
def dashboard_robustness():
    return jsonify(experiment_service.get_robustness_results())


@dashboard_bp.route("/api/dashboard/behavior", methods=["GET"])
def dashboard_behavior():
    return jsonify(experiment_service.get_policy_behavior())


@dashboard_bp.route("/api/dashboard/ablation", methods=["GET"])
def dashboard_ablation():
    return jsonify(experiment_service.get_ablation_results())


@dashboard_bp.route("/api/dashboard/reward-decomposition", methods=["GET"])
def dashboard_reward_decomposition():
    return jsonify(experiment_service.get_reward_decomposition())


@dashboard_bp.route("/api/dashboard/data-status", methods=["GET"])
def dashboard_data_status():
    return jsonify(experiment_service.get_dataset_status())
