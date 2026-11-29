from datetime import datetime, timedelta

import duckdb
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from energyiq.api.main import create_app
from energyiq.models import Base

STADIUM, LIBRARY = 1, 2
STADIUM_POWER, STADIUM_HEAT, LIBRARY_POWER = 100010, 100020, 100030


def quarter_hours(meterid, building_id, utility, hour, values, predicted=None, event_id=None):
    start = datetime.fromisoformat(hour)
    return [
        (meterid, start + timedelta(minutes=15 * i), building_id, utility, value, predicted, event_id, False)
        for i, value in enumerate(values)
    ]


def one_hour(meterid, building_id, utility, hour, value, predicted=None, event_id=None, flagged=False):
    return [(meterid, datetime.fromisoformat(hour), building_id, utility, value, predicted, event_id, flagged)]


READINGS = [
    *one_hour(STADIUM_POWER, STADIUM, "ELECTRICITY", "2025-08-31 22:00", 100),
    *quarter_hours(STADIUM_POWER, STADIUM, "ELECTRICITY", "2025-09-01 00:00", [10, 20, 30, 40], predicted=20, event_id=1),
    *quarter_hours(STADIUM_POWER, STADIUM, "ELECTRICITY", "2025-09-01 02:00", [50, 50, 50, 50], predicted=40),
    *one_hour(STADIUM_HEAT, STADIUM, "HEAT", "2025-09-01 00:00", 5, predicted=4, event_id=2, flagged=True),
    *one_hour(LIBRARY_POWER, LIBRARY, "ELECTRICITY", "2025-09-01 00:00", 1000, predicted=900),
    *one_hour(STADIUM_HEAT, STADIUM, "HEAT", "2025-10-02 00:00", 9, predicted=4, event_id=2, flagged=True),
]

EVENTS = [
    (1, "Overnight spike", f"Meter {STADIUM_POWER} rose sharply.", "HVAC", "high", "Far above range.", "ELECTRICITY", STADIUM,
     "2025-09-01 00:00", "2025-09-01 02:00"),
    (2, "Heat drop", f"Unrelated to meter {STADIUM_POWER}.", "Valve", "low", "Brief and small.", "HEAT", STADIUM,
     "2025-09-01 00:00", "2025-09-05 00:00"),
    (3, "Library outage", "No readings.", "Outage", "medium", "A full day of missing data.", "ELECTRICITY", LIBRARY,
     "2025-08-01 00:00", "2025-08-02 00:00"),
]


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("api")
    db_path = folder / "test.duckdb"
    engine = create_engine(f"duckdb:///{db_path}")
    Base.metadata.create_all(engine)
    engine.dispose()

    conn = duckdb.connect(str(db_path))
    conn.execute("INSERT INTO buildings VALUES (1, 'Ohio Stadium', '082'), (2, 'Thompson Library', '050')")
    conn.executemany("""
        INSERT INTO meter_readings (meterid, readingtime, building_id, utility, readingvalue, readingunits,
                                    predictedvalue, event_id, is_anomalous)
        VALUES (?, ?, ?, ?, ?, 'kWh', ?, ?, ?)
    """, [list(row) for row in READINGS])
    conn.executemany("""
        INSERT INTO events (id, title, description, likely_causes, severity, severity_reason, utility,
                            building_id, start_time, end_time)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, [list(row) for row in EVENTS])
    conn.execute("INSERT INTO group_thresholds VALUES ('2025-09-01', ?, 9, 0, 0, 10, 3.0, 0, 1, 1)", [STADIUM_POWER])
    conn.execute("INSERT INTO group_thresholds VALUES ('2026-03-01', ?, 9, 0, 0, 10, 3.0, 0, 100, 100)", [STADIUM_POWER])
    conn.close()

    models_dir = folder / "models"
    models_dir.mkdir()
    with TestClient(create_app(db_path=db_path, models_dir=models_dir)) as test_client:
        yield test_client
