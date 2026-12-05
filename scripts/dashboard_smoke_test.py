"""End-to-end smoke checks for the Quantum Battery RL Flask dashboard.

Run from the repository root:
    python scripts/dashboard_smoke_test.py

This uses Flask's in-process test client; it does not start a server, train an
agent, modify model weights, or write experiment results.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution as `python scripts/dashboard_smoke_test.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app  # noqa: E402


DASHBOARD_PAGES = {
    "/": None,
    "/agent-performance": "agent-performance",
    "/experiment-results": "experiment-results",
    "/live-battery-monitor": "live-battery-monitor",
    "/quantum-rl-analytics": "quantum-rl-analytics",
    "/robustness-analysis": "robustness-analysis",
    "/system-configuration": "system-configuration",
}

REQUIRED_API_ENDPOINTS = (
    "/api/health",
    "/api/dashboard/summary",
    "/api/dashboard/all",
    "/api/dashboard/agents",
    "/api/dashboard/training",
    "/api/dashboard/robustness",
    "/api/dashboard/behavior",
    "/api/dashboard/ablation",
    "/api/dashboard/reward-decomposition",
    "/api/simulation/state",
    "/api/simulation/agent",
)


def check(condition: bool, message: str) -> bool:
    marker = "PASS" if condition else "FAIL"
    print(f"[{marker}] {message}")
    return condition


def main() -> int:
    app = create_app()
    app.config.update(TESTING=True)
    client = app.test_client()
    failures = 0

    print("\nQuantum Battery RL — dashboard smoke test\n")

    for route, page_key in DASHBOARD_PAGES.items():
        response = client.get(route)
        ok = response.status_code == 200 and "text/html" in response.content_type
        failures += not check(ok, f"Page {route} returns HTML (HTTP {response.status_code})")

        if page_key:
            html = response.get_data(as_text=True)
            marker_ok = f'data-page="{page_key}"' in html
            failures += not check(marker_ok, f"{route} declares page key '{page_key}'")

    js_response = client.get("/static/js/telemetry-pages.js")
    js_ok = js_response.status_code == 200 and "javascript" in js_response.content_type
    failures += not check(js_ok, f"Shared telemetry JavaScript is served (HTTP {js_response.status_code})")

    for route in REQUIRED_API_ENDPOINTS:
        response = client.get(route)
        # Simulation state may legitimately return 4xx before an episode starts.
        # The endpoint is considered available if it responds with JSON.
        is_json = response.is_json
        acceptable_status = response.status_code < 500
        ok = is_json and acceptable_status
        failures += not check(
            ok,
            f"API {route} responds with JSON (HTTP {response.status_code})",
        )

    print("\n" + ("All dashboard smoke checks passed." if failures == 0
                  else f"{failures} smoke check(s) failed."))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
