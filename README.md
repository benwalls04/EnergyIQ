# Campus EnergyIQ

Flags unusual energy use for three campus buildings (Ohio Stadium, Thompson Memorial Library, Scott House). The system replays three years of historical meter data (Sep 2023 – Sep 2026) in time order, never using data from the future, and marks readings that fall outside what's normal for that meter at that time.

## The approach

The pipeline has three steps, and all three are built.

1. **Expected usage (model).** One gradient-boosted tree model (`HistGradientBoostingRegressor`) covers every building and utility. It predicts each meter's usage from calendar and ID features only: season, weekday vs. weekend, hour bucket, utility, meter, building, and hour/month as sine/cosine. It doesn't use weather or occupancy. The model gives the dashboard its "expected" line. The goal is a reasonable baseline, **not** the lowest possible error. A model fitted too closely would learn game days and cold snaps as normal, and then couldn't flag them.
2. **Candidate anomalies (thresholds).** Readings are split into **groups**: meter × month × weekday/weekend × hour bucket. Each group gets a fixed lower and upper bound from its training readings. A reading outside its group's bounds is flagged as a *candidate* anomaly.
3. **Events (LLM).** Claude merges the candidates into events (e.g. "Scott House heat ran high all weekend"), gives each a low/medium/high severity, and writes the alert text. Candidates that don't end up in an event are unflagged. See [Loading the LLM events](#loading-the-llm-events).

### How the bounds are calculated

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
- A flagged reading also gets a **severity**: `(residual - median) / (the bound on the side it crossed)`.
- A bound of 0 (a group whose residuals never moved to that side) gives a severity of ±inf. The API returns these as `null`.
  - Above **+1** is a spike, below **−1** is a drop. +3 means three times as far out as the bound.
- A group that never appeared in the training data has no bounds, so its readings are never flagged.

Hour buckets are 4-hour blocks:

| `hour_bucket` | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| hours | 12–3am | 4–7am | 8–11am | 12–3pm | 4–7pm | 8–11pm |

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

## Building the database

The database (`data/db/energyiq.duckdb`) isn't committed, so everyone builds their own from `data/raw/`. There are two ways to build it, and both create the **same tables**:

| Command | What you get | Time |
|---|---|---|
| `python -m scripts.build_db` | All readings and weather. **No anomalies:** `is_anomalous` is false everywhere and `group_thresholds` is empty. | ~1 min |
| `python -m scripts.build_db --replay` | Same data, plus flagged readings and per-group thresholds. **Use this for the dashboard and anything anomaly-related.** | several min |

Both drop and rebuild everything, so they're safe to rerun.

### What `--replay` does

It feeds the data in one 6-month segment at a time (`TIME_SEGMENTS` in `config.py`), the way the system would have seen it live:

1. **Starting state.** Loads everything before `TRAIN_END` (`2025-09-01`, i.e. Sep 2023 – Aug 2025). Trains the model, computes thresholds, and saves both. Nothing in this period is flagged; it's the starting history.
2. **For each later segment** (`sept2025-feb2026`, then `march2026-sept2026`):
   1. Inserts the segment's readings and weather.
   2. Flags them using the thresholds trained **before** the segment, which guarantees no lookahead. Every row gets that model's `predictedvalue`, and flagged rows also get `is_anomalous = true` and a `severity`.
   3. Retrains on everything so far, flagged readings included, and writes a new set of thresholds keyed by the segment's end date.

The output looks like this:

```
INITIAL STATE: data before 2025-09-01
-- training on data before 2025-09-01 --
thresholds: <g> groups, smallest n_train ..., ...
wrote <g> group thresholds (train_end 2025-09-01)
BATCH sept2025-feb2026: 2025-09-01 to 2026-03-01
sept2025-feb2026: <n> of <N> readings flagged (x.xx%)
...
DONE: wrote .../data/db/energyiq.duckdb
```

Each training run also saves its model to `energyiq/ml/models/replay/<train_end>.joblib`.

### Gotchas

- **Always use `python -m` with dotted names** (`python -m scripts.build_db`, not `python scripts/build_db.py`). Otherwise you'll get `No module named 'energyiq'`.
- **Close the database in other tools first** (e.g. the VS Code DuckDB extension). Otherwise the build fails with "file is being used by another process".
- **If the build fails while dropping tables** (left over from the old `anomalies` table), delete `data/db/energyiq.duckdb` and rebuild.
- **`--replay` rewrites the committed models** in `energyiq/ml/models/replay/`. If you only wanted the database, discard them with `git checkout -- energyiq/ml/models/replay`.

To browse the database, install the **DuckDB** VS Code extension, then run **DuckDB: Select Database → Attach** on `data/db/energyiq.duckdb`. Detach it before rebuilding.

## Loading the LLM events

`scripts/generate_emails.py` sends each building's flagged readings to Claude in headless mode (`claude -p`), one utility and one calendar month at a time. Claude groups them into events, and the results are saved to a JSON log in `data/logs/`. Making the log needs Claude Code installed and signed in, so only one person runs that part. The finished log is committed, and everyone else loads it into their own database.

After a `--replay` build, run:

```bash
python -m scripts.generate_emails --resume ../data/logs/emails.json
```

Every batch is already in the log, so this makes no Claude calls. It goes straight to the database step, which:

1. Creates the `events` table and the `meter_readings.event_id` column if they're missing.
2. Replaces any events from an earlier load with the ones in the log.
3. Sets `event_id` on every reading that belongs to an event.
4. Sets `is_anomalous = false` and `severity = null` on every flagged reading that isn't in an event.

You should see `resuming ...: N batches already done`, then three lines: events inserted, readings linked/skipped, and readings unflagged. A few skipped readings are normal.

Gotchas:

- **Do a fresh `--replay` build first, with the committed `config.py`.** The log only matches the anomalies that build flags. If yours flags anomalies the log has no batch for, the script tries to call Claude for them and fails.
- **Step 4 can't be undone.** To get the original candidates back, rerun `python -m scripts.build_db --replay`.
- **Rerunning is safe.** It reloads the same events, but they get new `id`s, so don't hard-code event ids anywhere.

## Running in Docker

`compose.yaml` at the repo root starts the API and the dashboard together. The database isn't in either image, so build it on your machine first (`build_db --replay`, then `generate_emails --resume`). It's mounted into the API container. From the repo root:

```bash
docker compose up --build
```

Then open the dashboard at http://localhost:8501, or the API docs at http://127.0.0.1:8000/docs. Stop both with `Ctrl+C`, or `docker compose down` if you started them with `-d`.

- **The backend image** holds only `backend/requirements.txt` and `energyiq/` (the API, `ml/` and the replay models).
- **The frontend image** holds `frontend/`. It reaches the API at `http://backend:8000` inside the compose network.
- **The API container locks the database** just like a local `uvicorn` does. Stop it before rebuilding or attaching the DB in VS Code. Restart the dashboard after a rebuild too, since it caches API responses.
- **`duckdb` and `scikit-learn` are pinned** in `backend/requirements.txt`. A different DuckDB version can upgrade the database file so other versions can't open it, and the committed models only load reliably with the scikit-learn version they were saved with. Change the pins only on purpose, and everyone has to reinstall when you do.
- **Every package in `frontend/requirements.txt` is pinned** to the versions the dashboard was tested with. The pages use recent Streamlit features and pandas 3 behaviour.

## Dashboard

The dashboard gets all of its data from the API, so build the database and load the events first, then start the API (`uvicorn energyiq.api.main:app`) and leave it running. In a second terminal:

```bash
streamlit run ../frontend/dashboard.py
```
This will launch the app in your default browser at `http://localhost:8501`. To run both in Docker instead, see "Running in Docker".

Notes:

- It calls the API at `http://127.0.0.1:8000`. To use another address, set `ENERGYIQ_API_URL` before starting it (PowerShell: `$env:ENERGYIQ_API_URL = "http://host:port"`).
- If the API isn't running, the page says so instead of showing a chart.
- API responses are cached until Streamlit restarts. After rebuilding the database, restart the dashboard too, or use **Clear cache** in its menu.
- Every time and period is UTC, including where years, months and days start.
- **Exclude Flagged Readings** leaves flagged readings out of the chart and summary figures. Use it when a few meters' glitch readings (around a billion kWh) swamp a combined view. Alerts are still listed.
- **Exclude Extreme Outliers** drops the top 0.1% of building-hours in the selected year (or all years).
- The Overview shows every year from 2023. Before 2025-09-01 (the starting training history) there are no predictions or alerts, only actual usage.

## Tests

The tests call the API against a small database they build in a temp folder, so they don't need your real database. From `backend/`:

```bash
python -m pytest
```

## Database tables

| Table | Contents |
|---|---|
| `buildings` | `id`, `sitename`, `simscode` |
| `meter_readings` | One row per meter per reading: `meterid`, `readingtime`, `building_id`, `utility` (`ELECTRICITY`, `HEAT`, ...), `readingvalue`, `readingunits`, **`is_anomalous`**, **`severity`** (null unless flagged), **`predictedvalue`** (the model's expected `readingvalue`, set by `--replay` for readings from `TRAIN_END` on, null otherwise), **`event_id`** (the event the reading belongs to, null otherwise) |
| `events` | One row per LLM event: `id`, `title`, `description`, `likely_causes`, `severity` (`low`/`medium`/`high`), `severity_reason`, `utility`, `building_id`, `start_time`, `end_time`, `email_sent` |
| `weather` | Hourly campus weather. Loaded, but not used by the model right now |
| `group_thresholds` | One row per group per training run: `train_end`, `meterid`, `month`, `is_weekend`, `hour_bucket`, `n_train`, `k`, `median`, `lower_bound`, `upper_bound` |

`meter_readings.event_id` points at `events.id`, but it has no foreign key constraint, because DuckDB can't delete events that rows still point to, even after `event_id` has been cleared in the same transaction. Join on it as usual.

The `group_thresholds` rows for `train_end = X` are the bounds used to flag the segment that starts at `X`. The last `train_end` (`2026-09-01`) is the "current" set, trained on all the data.

Useful queries:

```sql
-- how much was flagged, per building and utility
SELECT b.sitename, m.utility, count(*) FILTER (WHERE m.is_anomalous) AS flagged, count(*) AS total
FROM meter_readings m JOIN buildings b ON b.id = m.building_id
WHERE m.readingtime >= '2025-09-01'
GROUP BY ALL ORDER BY ALL;

-- the most extreme candidates
SELECT * FROM meter_readings WHERE is_anomalous ORDER BY abs(severity) DESC LIMIT 20;

-- the bounds a reading was judged against
SELECT * FROM group_thresholds
WHERE train_end = '2025-09-01' AND meterid = <id>
ORDER BY month, is_weekend, hour_bucket;
```

## Training experiments

`train.py` is for checking the model on its own. It trains on data before `TRAIN_END`, tests on everything after, and prints the results. It doesn't write to the database. Run a plain or replay build first, since it reads from the database.

```bash
python -m energyiq.ml.train -v       # train, test, print metrics + breakdown
python -m energyiq.ml.train --save   # also save to energyiq/ml/models/experiments/ (not committed)
```

- **Cleaning (training rows only):** short runs of zero readings are filled in, long ones (outages) are dropped, extreme outliers are dropped, and readings are averaged to one per meter per hour. Test rows are left raw.
- **Metrics:** MAE, RMSE and R² on the test period, after dropping the largest 2% of errors (`TRIM_PCT` in `evaluation.py`).
- **`-v` breakdown:** a tree of MAE/RMSE, utility → building → meter → month. Each level is the plain average of the groups below it. Errors are in each meter's own units, so only compare within a utility.

## Where to change things

| Setting | File | What it does |
|---|---|---|
| `ANOMALY_K` | `config.py` | Width of the bounds. Higher means fewer flags |
| `TRAIN_END` | `config.py` | Where the starting history ends and replay/testing begins |
| `TIME_SEGMENTS` | `config.py` | The data folders and their date ranges. To add data, add a folder to `data/raw/` and an entry here |
| `HGB_DEFAULTS` | `config.py` | Model settings |
| `HOUR_BUCKET_HOURS`, `GROUP_COLS`, `FEATURE_COLS` | `ml/preprocess.py` | Hour bucket size, threshold groups, model features |
| `OUTLIER_K`, `ZERO_RUN_MAX_SPAN` | `ml/preprocess.py` | How aggressively training data is cleaned |
| `BREAKS`, `STADIUM_EVENTS` | `config.py` | Academic breaks and stadium events. Not used yet; kept as context for the LLM step |

If you change anything that affects flagging, rerun `--replay` and mention it in your PR, since everyone's anomalies will change.

## Repo layout

```
backend/
├── energyiq/
│   ├── config.py           # settings (see table above)
│   ├── models.py           # database tables
│   ├── ingest.py           # CSV loading, database writes
│   ├── api/                # FastAPI service (see api/README.md)
│   └── ml/
│       ├── preprocess.py   # DB rows -> features, groups, training-data cleaning
│       ├── train.py        # experiment training (train) and replay training (train_replay)
│       ├── thresholds.py   # per-group bounds and flagging
│       ├── evaluation.py   # metrics and the -v breakdown
│       ├── sweep.py        # W&B hyperparameter sweeps (out of date, being reworked)
│       └── models/replay/  # models saved by --replay
├── tests/                  # API tests (pytest) against a small temp database
├── scripts/
│   ├── build_db.py         # builds the database (plain or --replay)
│   └── generate_emails.py  # groups candidates into events with Claude, loads them into the database
├── Dockerfile              # API image (see "Running in Docker")
└── requirements.txt
compose.yaml                # starts the API and the dashboard (see "Running in Docker")
frontend/
├── dashboard.py            # entry point: page setup and navigation between the four pages
├── common.py               # colours, widget defaults and helpers shared by the pages
├── api_client.py           # calls the API and caches responses (base URL from ENERGYIQ_API_URL, default http://127.0.0.1:8000)
├── views/
│   ├── overview.py         # building overview: usage, predictions and alerts from the API
│   ├── anomaly_log.py      # events and flagged readings, filterable and paged
│   ├── model_performance.py  # MAE/RMSE/R² per replay model, utility and building
│   └── replay.py           # press-play replay of actual vs. predicted
├── Dockerfile              # dashboard image (see "Running in Docker")
└── requirements.txt
data/
├── raw/                    # source CSVs: one folder per 6-month segment + weather_data/
├── db/                     # energyiq.duckdb (not committed)
└── logs/                   # event logs from generate_emails (the committed one is loaded with --resume)
```

## Not done yet

- Simulated alert emails (the events table has the text; nothing sends it yet).
- Replay page: clicking a flagged reading doesn't pause playback or show its event yet.
- `sweep.py` still targets the old training setup.

## Adding a dependency

1. `pip install <package>` with the venv active.
2. Add it to `backend/requirements.txt` (or `frontend/requirements.txt` if only the dashboard uses it) and commit.
3. Teammates run `pip install -r requirements.txt` after pulling.
