# EnergyIQ frontend

The client side: a Streamlit dashboard with four pages (Overview, Anomaly Log, Model Performance, Replay). It gets all of its data from the API, so set up the venv, build the database and load the events first (see the [root README](../README.md)), then start the API (see [backend/README.md](../backend/README.md#api)) and leave it running.

## Run it

In a second terminal, from `backend/` with the venv active:

```bash
streamlit run ../frontend/dashboard.py
```

This launches the app in your default browser at http://localhost:8501. To run it in Docker instead, see "Running in Docker" in the root README.

- It calls the API at `http://127.0.0.1:8000`. To use another address, set `ENERGYIQ_API_URL` before starting it (PowerShell: `$env:ENERGYIQ_API_URL = "http://host:port"`).
- If the API isn't running, the page says so instead of showing a chart.
- API responses are cached until Streamlit restarts. After rebuilding the database, restart the dashboard too, or use **Clear cache** in its menu.
- Every time and period is UTC, including where years, months and days start.
- Every package in `requirements.txt` is pinned to the versions the dashboard was tested with. The pages use recent Streamlit features and pandas 3 behaviour.

## Layout

```
dashboard.py              # entry point: page setup and navigation between the four pages
common.py                 # colours, widget defaults and helpers shared by the pages
api_client.py             # calls the API and caches responses (base URL from ENERGYIQ_API_URL)
views/
├── overview.py           # building overview: usage, predictions and alerts from the API
├── anomaly_log.py        # events and flagged readings, filterable and paged
├── model_performance.py  # MAE/RMSE/R² per replay model, utility and building
└── replay.py             # press-play replay of actual vs. predicted
assets/                   # logo
Dockerfile                # dashboard image (see "Running in Docker" in the root README)
requirements.txt
```
