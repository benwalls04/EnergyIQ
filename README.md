# Campus EnergyIQ

Flags unusual energy use for three campus buildings (Ohio Stadium, Thompson Memorial Library, Scott House). The system replays three years of historical meter data (Sep 2023 – Sep 2026) in time order, never using data from the future, and marks readings that fall outside what's normal for that meter at that time.

## The approach

The pipeline has three steps, and all three are built.

1. **Expected usage (model).** One gradient-boosted tree model (`HistGradientBoostingRegressor`) covers every building and utility. It predicts each meter's usage from calendar and ID features only: season, weekday vs. weekend, hour bucket, utility, meter, building, and hour/month as sine/cosine. It doesn't use weather or occupancy. The model gives the dashboard its "expected" line. The goal is a reasonable baseline, **not** the lowest possible error. A model fitted too closely would learn game days and cold snaps as normal, and then couldn't flag them.
2. **Candidate anomalies (thresholds).** Readings are split into **groups**: meter × month × weekday/weekend × hour bucket. Each group gets a fixed lower and upper bound from its training readings. A reading outside its group's bounds is flagged as a *candidate* anomaly. See [backend/README.md](backend/README.md#how-the-bounds-are-calculated).
3. **Events (LLM).** Claude merges the candidates into events (e.g. "Scott House heat ran high all weekend"), gives each a low/medium/high severity, and writes the alert text. Candidates that don't end up in an event are unflagged. See [Loading the LLM events](#loading-the-llm-events).

## Repo layout

```
backend/      # server: the API, the model code and the pipeline scripts (see backend/README.md)
frontend/     # client: the Streamlit dashboard (see frontend/README.md)
compose.yaml  # starts the API and the dashboard (see "Running in Docker")
Setup.cmd     # Windows: venv, requirements, database and events in one step (see "Quick start on Windows")
Dashboard.cmd # Windows: starts the API and the dashboard
data/
├── raw/      # source CSVs: one folder per 6-month segment + weather_data/
├── db/       # energyiq.duckdb (not committed)
└── logs/     # event logs from generate_emails (the committed one is loaded with --resume)
```

## Quick start on Windows

Two scripts at the repo root run the whole setup for you. You need **Python 3.10+** on your `PATH`. Double-click them in Explorer or run them from a terminal:

1. **`Setup.cmd`** (once, and again after the data or model code changes): creates `backend/.venv` if it's missing, installs the backend and frontend requirements, builds the database, and loads the LLM events. It takes several minutes.
2. **`Dashboard.cmd`** (each time you want to use the app): starts the API, waits for it, then starts the dashboard and opens http://localhost:8501. Press any key in its window to stop both.

If `Dashboard.cmd` says the API did not start, the database is probably missing or locked by another program. Run `Setup.cmd`, or close the other program. On macOS or Linux, follow the manual steps below.

## Setup

You need **Python 3.10+**. Run every command from inside `backend/`.

```bash
cd EnergyIQ/backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell (every new terminal)
source .venv/bin/activate         # macOS/Linux
pip install -r requirements.txt
pip install -r ../frontend/requirements.txt   # for the dashboard
```

If PowerShell says scripts are disabled, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once. In VS Code, pick `backend/.venv` with **Python: Select Interpreter**.

Then build the database and load the events (below), start the API (see [backend/README.md](backend/README.md#api)) and start the dashboard (see [frontend/README.md](frontend/README.md)).

## Building the database

The database (`data/db/energyiq.duckdb`) isn't committed, so everyone builds their own from `data/raw/`. It takes several minutes:

```bash
python -m scripts.build_db
```

It drops and rebuilds everything, so it's safe to rerun. **Close the database in other tools first** (the API, or the VS Code DuckDB extension). Otherwise the build fails with "file is being used by another process".

### What the build does

It feeds the data in one 6-month segment at a time (`TIME_SEGMENTS` in `config.py`), the way the system would have seen it live:

1. **Starting state.** Loads everything before `TRAIN_END` (`2025-09-01`, i.e. Sep 2023 – Aug 2025). Trains the model, computes thresholds, and saves both. Nothing in this period is flagged; it's the starting history.
2. **For each later segment** (`sept2025-feb2026`, then `march2026-sept2026`):
   1. Inserts the segment's readings and weather.
   2. Flags them using the thresholds trained **before** the segment, which guarantees no lookahead. Every row gets that model's `predictedvalue`, and flagged rows also get `is_anomalous = true` and a `severity`.
   3. Retrains on everything so far, flagged readings included, and writes a new set of thresholds keyed by the segment's end date.

Each training run also saves its model to `backend/energyiq/ml/models/replay/<train_end>.joblib`.

To browse the database, install the **DuckDB** VS Code extension, then run **DuckDB: Select Database → Attach** on `data/db/energyiq.duckdb`. Detach it before rebuilding.

## Loading the LLM events

`scripts/generate_emails.py` sends each building's flagged readings to Claude in headless mode (`claude -p`), one utility and one calendar month at a time. Claude groups them into events, and the results are saved to a JSON log in `data/logs/`. Making the log needs Claude Code installed and signed in, so only one person runs that part. The finished log is committed, and everyone else loads it into their own database.

After building the database, run:

```bash
python -m scripts.generate_emails --resume ../data/logs/emails.json
```

Every batch is already in the log, so this makes no Claude calls. It goes straight to the database step, which:

1. Creates the `events` table and the `meter_readings.event_id` column if they're missing.
2. Replaces any events from an earlier load with the ones in the log.
3. Sets `event_id` on every reading that belongs to an event.
4. Sets `is_anomalous = false` and `severity = null` on every flagged reading that isn't in an event.

You should see `resuming ...: N batches already done`, then three lines: events inserted, readings linked/skipped, and readings unflagged. A few skipped readings are normal.

## Database tables

| Table | Contents |
|---|---|
| `buildings` | `id`, `sitename`, `simscode` |
| `meter_readings` | One row per meter per reading: `meterid`, `readingtime`, `building_id`, `utility` (`ELECTRICITY`, `HEAT`, ...), `readingvalue`, `readingunits`, **`is_anomalous`**, **`severity`** (null unless flagged), **`predictedvalue`** (the model's expected `readingvalue`, set by the build for readings from `TRAIN_END` on, null otherwise), **`event_id`** (the event the reading belongs to, null otherwise) |
| `events` | One row per LLM event: `id`, `title`, `description`, `likely_causes`, `severity` (`low`/`medium`/`high`), `severity_reason`, `utility`, `building_id`, `start_time`, `end_time`, `email_sent` |
| `weather` | Hourly campus weather. Loaded, but not used by the model right now |
| `group_thresholds` | One row per group per training run: `train_end`, `meterid`, `month`, `is_weekend`, `hour_bucket`, `n_train`, `k`, `median`, `lower_bound`, `upper_bound` |

`meter_readings.event_id` points at `events.id`, but it has no foreign key constraint, because DuckDB can't delete events that rows still point to, even after `event_id` has been cleared in the same transaction. Join on it as usual.

The `group_thresholds` rows for `train_end = X` are the bounds used to flag the segment that starts at `X`. The last `train_end` (`2026-09-01`) is the "current" set, trained on all the data.

## Running in Docker

You need **[Docker Desktop](https://www.docker.com/products/docker-desktop/)** installed and running; otherwise `docker compose` fails with an error about `dockerDesktopLinuxEngine`.

`compose.yaml` at the repo root starts the API and the dashboard together. The database isn't in either image, so build it on your machine first (`build_db`, then `generate_emails --resume`). It's mounted into the API container. From the repo root:

```bash
docker compose up --build
```

Then open the dashboard at http://localhost:8501, or the API docs at http://127.0.0.1:8000/docs. Stop both with `Ctrl+C`, or `docker compose down` if you started them with `-d`.

- **The backend image** holds only `backend/requirements.txt` and `energyiq/` (the API, `ml/` and the replay models).
- **The frontend image** holds `frontend/`. It reaches the API at `http://backend:8000` inside the compose network.
- **The API container locks the database** just like a local `uvicorn` does. Stop it before rebuilding or attaching the DB in VS Code. Restart the dashboard after a rebuild too, since it caches API responses.

## Adding a dependency

1. `pip install <package>` with the venv active.
2. Add it to `backend/requirements.txt` (or `frontend/requirements.txt` if only the dashboard uses it) and commit.
3. Teammates run `pip install -r requirements.txt` after pulling.
