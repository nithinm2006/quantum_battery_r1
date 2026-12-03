
from flask import Flask, jsonify, render_template

from api.dashboard import dashboard_bp
from api.simulation import simulation_bp

def create_app():
    app = Flask(
        __name__,
        template_folder="frontend/templates"
    )

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(simulation_bp)

    @app.route("/")
    def overview():
        return render_template("overview.html")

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
