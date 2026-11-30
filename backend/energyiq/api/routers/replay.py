from datetime import datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Query

from energyiq.api.db import fetch_dicts
from energyiq.api.deps import DB, to_naive_utc
from energyiq.api.schemas import ReplayDay, Utility

router = APIRouter(prefix="/api/replay", tags=["replay"])


@router.get("", response_model=ReplayDay)
def read_replay_day(
    db: DB,
    building_id: int,
    utility: Utility,
    start: Annotated[datetime, Query(description="UTC unless an offset is given")],
):
    """
    One day of stored raw readings for one building and utility, as the replay build left them.
    Nothing is predicted or flagged here.
    """
    start = to_naive_utc(start)
    end = start + timedelta(days=1)
    readings = fetch_dicts(db, """
        SELECT readingtime AS time, meterid, readingvalue AS actual, predictedvalue AS predicted, is_anomalous
        FROM meter_readings
        WHERE building_id = ? AND utility = ? AND readingtime >= ? AND readingtime < ?
        ORDER BY readingtime, meterid
    """, [building_id, utility, start, end])
    has_more = db.execute(
        "SELECT EXISTS (SELECT 1 FROM meter_readings WHERE building_id = ? AND utility = ? AND readingtime >= ?)",
        [building_id, utility, end],
    ).fetchone()[0]
    return {"start": start, "end": end, "next_start": end if has_more else None, "readings": readings}
