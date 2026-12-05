# Dashboard live-data integration

The six secondary dashboard pages keep their original Stitch HTML/CSS and use
`frontend/static/js/telemetry-pages.js` to populate the dedicated
`#live-project-data` section from the Flask API.

## Data sources

| Page | API sources |
|---|---|
| Agent Performance | `/api/dashboard/agents` |
| Experiment Results | `/api/dashboard/all` |
| Live Battery Monitor | `/api/simulation/state`, `/api/simulation/start`, `/api/simulation/reset`, `/api/simulation/auto-step` |
| Quantum RL Analytics | `/api/dashboard/training`, `/api/dashboard/behavior`, `/api/dashboard/ablation`, `/api/dashboard/reward-decomposition` |
| Robustness Analysis | `/api/dashboard/robustness` |
| System Configuration | `/api/health`, `/api/simulation/agent` |

## Runtime behavior

- API responses are checked for HTTP errors and parsed as JSON before rendering.
- API-provided text is HTML-escaped before insertion into the page.
- Empty datasets display an explicit empty-state message rather than fabricated values.
- Quantum analytics sections load independently, so one unavailable dataset does not hide the others.
- System configuration reports backend and model status independently.
- The live battery page starts a seeded episode only when no active simulation exists.
- Simulation controls disable while a request is in flight and display backend error messages.
- A refresh control reloads the live data without changing the original Stitch page layout.

## Manual verification

Start Flask with `python app.py`, then visit each of the six page routes. Confirm the live-data status changes from “Loading live data…” to a timestamped success state. On the Live Battery Monitor page, test Start, Reset, and Quantum Policy Step. If a result CSV is missing, its relevant table should show an empty state; no result values are invented by this integration layer.
