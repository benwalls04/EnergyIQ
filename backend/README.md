# EnergyIQ backend

The server side: the database pipeline (`scripts/`), the model and threshold code (`energyiq/ml/`) and the FastAPI service the dashboard reads from (`energyiq/api/`). Set up the virtual environment and build the database first, as described in the [root README](../README.md). Run every command here from `backend/` with the venv active, always as `python -m` with dotted module names.

## Layout

```
energyiq/
├── config.py           # settings
├── models.py           # database tables
├── ingest.py           # CSV loading, database writes
├── api/                # FastAPI service (see "API")
└── ml/
    ├── preprocess.py   # DB rows -> features, groups, training-data cleaning
    ├── train.py        # experiment training (train) and replay training (train_replay)
    ├── thresholds.py   # per-group bounds and flagging
    ├── evaluation.py   # metrics and the -v breakdown
    └── models/replay/  # models saved by build_db
tests/                  # API tests (pytest) against a small temp database
scripts/
├── build_db.py         # builds the database and replays it (flags, thresholds, models)
└── generate_emails.py  # groups candidates into events with Claude, loads them into the database
Dockerfile              # API image (see "Running in Docker" in the root README)
requirements.txt
```

`duckdb` and `scikit-learn` are pinned in `requirements.txt`. A different DuckDB version can upgrade the database file so other versions can't open it, and the committed models only load reliably with the scikit-learn version they were saved with. Change the pins only on purpose, and everyone has to reinstall when you do.

## How the bounds are calculated

The bounds are on the model's **residuals** (`residual = actual - predicted`), not on the raw readings. For each group, using only the training residuals from before the training cutoff:

```
median       = median residual
lower_spread = median distance below the median   (residuals below it only)
upper_spread = median distance above the median   (residuals above it only)

lower_bound  = k * lower_spread
upper_bound  = k * upper_spread
```

A reading is flagged when `residual - median > upper_bound` or `residual - median < -lower_bound`.

- `k` is `ANOMALY_K` in `config.py`.
- The two sides are measured separately because energy spikes are usually bigger than drops. A single symmetric width would hide drops.
- `group_thresholds.lower_bound` / `upper_bound` store these k-scaled spreads, not absolute reading values.
- A flagged reading also gets a **severity**: `(residual - median) / (the bound on the side it crossed)`. Above **+1** is a spike, below **−1** is a drop. +3 means three times as far out as the bound.
- A bound of 0 (a group whose residuals never moved to that side) gives a severity of ±inf. The API returns these as `null`.
- A group that never appeared in the training data has no bounds, so its readings are never flagged.

## API

A FastAPI service in `energyiq/api/` that serves the database to the dashboard. It reads the data that `build_db` creates and computes predictions on request. It doesn't train models or flag anomalies.

```bash
uvicorn energyiq.api.main:app --reload
```

Open http://127.0.0.1:8000/docs to see every endpoint and try them out.

- **One process at a time:** DuckDB lets only one process use the database file. Stop the API before rebuilding, and close the VS Code DuckDB extension before starting it.
- **Times are UTC:** times without an offset are read as UTC, and every response is in UTC.

### Settings

These environment variables are optional:

- `ENERGYIQ_DB_PATH`: the database file (default `data/db/energyiq.duckdb`)
- `ENERGYIQ_MODELS_DIR`: the folder of replay models (default `energyiq/ml/models/replay`)
- `ENERGYIQ_CORS_ORIGINS`: comma-separated list of frontend URLs allowed to call the API (default `localhost:3000` and `localhost:5173`)

### Files

| File | Purpose |
|---|---|
| `main.py` | Creates the app: opens the DB, loads models, adds routers and CORS |
| `db.py` | DuckDB connection, startup checks, the `anomaly_reviews` table, `fetch_dicts` |
| `deps.py` | Shared helpers: DB cursor, time range checks, building lookup, readings filter |
| `schemas.py` | Request/response shapes and allowed values (utility, interval, status) |
| `predictions.py` | `ModelStore`: loads replay models, predicts usage, scores accuracy |
| `routers/` | One file per group of endpoints below |

### Endpoints

| Endpoint | Returns |
|---|---|
| `GET /health` | Reading and flagged counts, models loaded |
| `GET /api/buildings` | Buildings and their meters |
| `GET /api/buildings/{id}` | One building and its meters |
| `GET /api/buildings/{id}/consumption` | Metered usage per interval (needs `start`, `end`) |
| `GET /api/buildings/{id}/predictions` | Actual vs. predicted usage (from 2025-09-01 on) |
| `GET /api/consumption` | Usage per year, month, day or hour for any buildings, utilities and meters, with a summary |
| `GET /api/predictions` | Actual vs. predicted per period, over the hours that have a prediction, with `coverage` |
| `GET /api/flagged-readings` | Flagged readings with bounds and their event, filterable and paged |
| `GET /api/events` | LLM events, filterable by time range, building, utility, meter and severity, and paged |
| `GET /api/events/{id}` | One LLM event and its linked meters |
| `GET /api/anomalies` | Flagged readings, filterable and paged |
| `GET /api/anomalies/summary` | Anomaly counts by building, utility and status |
| `GET /api/anomalies/{meter_id}/{reading_time}` | One flagged reading with its bounds |
| `PATCH /api/anomalies/{meter_id}/{reading_time}` | Update its review `status` and/or `notes` |
| `GET /api/weather` | Campus weather per hour, day or month |
| `GET /api/models` | Replay models and the period each predicts |
| `GET /api/models/performance` | Accuracy of each model (slow on the first call, then cached) |
| `GET /api/replay` | One day of stored raw readings for one building and utility, for replay playback |

`interval=15min` is limited to 93 days and `interval=hour` to 2 years.

#### Usage series for charts

`/api/consumption` and `/api/predictions` take `start` and `end`, plus optional `building_id`, `utility` and `meter_id` (leave one out to include all of them), `interval=year|month|day|hour`, `agg=sum|mean|max|min` and `exclude_flagged` (default false). A few meters report glitches of around 1e9 kWh, all flagged, which swamp any combined total unless `exclude_flagged=true`.

- Each meter's readings are **averaged** within an hour, so 15-minute and hourly data are on the same scale. Those hourly values are then **summed** across the selected meters.
- `agg` combines the hourly totals within each period: `max` with `interval=month` is the busiest hour of each month.
- `n_flagged` counts the flagged readings in each period (0 with `exclude_flagged=true`).
- Hours with no readings are left out, not filled. `n_hours` says how many hours each point is based on.
- Periods start at UTC midnight.
- `/api/predictions` uses the stored `predictedvalue`. Actual and predicted are both taken over only the hours that have a prediction. `coverage` is the share of the period's hours that do, and `covered_from` is the first of them.
- With `meter_id` set, `/api/predictions` points also have `lower` and `upper`: the values a reading has to leave to be flagged (its prediction plus its group's median residual, minus `lower_bound` or plus `upper_bound`). Each reading uses the thresholds in effect when it was flagged (an `ASOF` join on `train_end`). They are averaged within the hour and combined by `agg` like `predicted`, and are null for a period with a predicted hour that has no thresholds. Without `meter_id` they are left out, since bounds can't be added across meters.

The per-building `consumption` and `predictions` endpoints **sum** raw readings in each bucket, so hours with 15-minute data come out about 4× too high. Use the endpoints above for charts.

#### Events, flagged readings and replay

`/api/flagged-readings` takes optional `start` and `end`, `building_id`, `utility`, `meter_id`, `event_id`, `severity` (the event's: `low`, `medium` or `high`), `sort=time_asc` (default) or `time_desc`, `limit` (up to 500) and `offset`, and returns `{total, limit, offset, items}`. Each item has the meter, building id and name, utility, time, actual, predicted, `lower`/`upper` (as for `/api/predictions`), `severity` (null for a zero-spread group) and its event's id, title and severity.

`/api/events` returns a page (`total`, `limit`, `offset`, `items`) of events that overlap `start`–`end`; either bound can be left out. `meter_id` matches events that any of that meter's readings are linked to, through `meter_readings.event_id`. `severity` is `low`, `medium` or `high`. `sort=time_asc` (default) or `time_desc` orders by start time, then id. Event ids change whenever events are reloaded, so don't store them.

`/api/replay` takes `building_id`, `utility` and `start` (all required) and returns the raw readings from `start` to one day later (`time`, `meterid`, `actual`, `predicted`, `is_anomalous`), 15-minute where the data is. It only reads what the replay build stored; nothing is predicted or flagged on request. `next_start` is the start of the following day, or null when no later readings exist.

## Tests

The tests call the API against a small database they build in a temp folder, so they don't need your real database.

```bash
python -m pytest
```

## Training experiments

`train.py` is for checking the model on its own. It trains on data before `TRAIN_END`, tests on everything after, and prints the results. It doesn't write to the database. Build the database first, since it reads from it.

```bash
python -m energyiq.ml.train -v       # train, test, print metrics + breakdown
python -m energyiq.ml.train --save   # also save to energyiq/ml/models/experiments/ (not committed)
```

- **Cleaning (training rows only):** short runs of zero readings are filled in, long ones (outages) are dropped, extreme outliers are dropped, and readings are averaged to one per meter per hour. Test rows are left raw.
- **Metrics:** MAE, RMSE and R² on the test period, after dropping the largest 2% of errors (`TRIM_PCT` in `evaluation.py`).
- **`-v` breakdown:** a tree of MAE/RMSE, utility → building → meter → month. Each level is the plain average of the groups below it. Errors are in each meter's own units, so only compare within a utility.
