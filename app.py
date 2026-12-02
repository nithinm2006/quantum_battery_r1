
from flask import Flask, jsonify

from api.dashboard import dashboard_bp


def create_app():
    app = Flask(__name__)

    app.register_blueprint(dashboard_bp)

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "success",
            "message": "Quantum Battery RL API is running"
        })

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
