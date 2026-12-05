# Dashboard end-to-end QA checklist

Use this checklist after integrating the seven-page Stitch dashboard.

## 1. Automated smoke test

From the project root, activate the existing virtual environment and run:

```powershell
.venv\Scripts\activate
python scripts/dashboard_smoke_test.py
```

The script uses Flask's in-process test client. It checks:
- all seven page routes return HTML;
- each secondary page declares its expected `data-page` key;
- the shared telemetry JavaScript is served by Flask;
- the dashboard, health, and simulation read endpoints respond with JSON.

The simulation state endpoint may return a client error when no simulation is active;
that is expected before starting an episode. A server error (HTTP 5xx) is not expected.

## 2. Browser checks

Start the application:

```powershell
python app.py
```

Visit each page:

| Page | Route |
|---|---|
| Overview | `/` |
| Agent Performance | `/agent-performance` |
| Experiment Results | `/experiment-results` |
| Live Battery Monitor | `/live-battery-monitor` |
| Quantum RL Analytics | `/quantum-rl-analytics` |
| Robustness Analysis | `/robustness-analysis` |
| System Configuration | `/system-configuration` |

For each page:
- confirm the page loads without a blank screen;
- confirm the sidebar navigation points to the other dashboard pages;
- open browser DevTools → Console and check for JavaScript errors;
- open DevTools → Network and confirm API calls do not return HTTP 5xx;
- use the Refresh data control and confirm the page recovers.

## 3. Live simulation checks

On Live Battery Monitor:
1. Start a new episode.
2. Run one Quantum Policy step.
3. Confirm the step count, state of charge, reward, price, and demand refresh.
4. Reset the episode and confirm the state returns to its initial state.

Do not judge policy quality from a single interactive step. Use the evaluation reports for performance comparisons.

## 4. Data interpretation checks

- Compare dashboard values with the corresponding CSV files under `results/`.
- Keep terminal SOC success, reward, and energy cost as separate metrics.
- Do not label the Quantum Policy as best overall when its metric is not the best in the underlying comparison.
- Treat missing result files as unavailable data, not as zero.

## 5. Before committing

Run the automated smoke test and review the browser console. Do not commit generated CSVs, model checkpoints, `.venv`, `.git`, caches, or unrelated screenshots as part of dashboard QA.
