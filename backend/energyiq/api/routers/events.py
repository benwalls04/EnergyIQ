from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from energyiq.api.db import fetch_dicts
from energyiq.api.deps import DB, to_naive_utc
from energyiq.api.schemas import Event, EventPage, EventSeverity, EventSort, Utility

router = APIRouter(prefix="/api/events", tags=["events"])

SELECT_EVENT = """
    SELECT e.id, e.title, e.description, e.likely_causes, e.severity, e.severity_reason, e.building_id,
           b.sitename, e.utility, e.start_time, e.end_time,
           coalesce(list_sort(list(DISTINCT r.meterid) FILTER (WHERE r.meterid IS NOT NULL)), []) AS meterids
    FROM events e
    JOIN buildings b ON b.id = e.building_id
    LEFT JOIN meter_readings r ON r.event_id = e.id
"""
SORTS = {"time_asc": "e.start_time, e.id", "time_desc": "e.start_time DESC, e.id"}


@router.get("", response_model=EventPage)
def list_events(
    db: DB,
    start: Annotated[datetime | None, Query(description="Inclusive, UTC unless an offset is given")] = None,
    end: Annotated[datetime | None, Query(description="Exclusive, UTC unless an offset is given")] = None,
    building_id: int | None = None,
    utility: Utility | None = None,
    meter_id: int | None = None,
    severity: EventSeverity | None = None,
    sort: EventSort = "time_asc",
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """
    LLM events that overlap the range, oldest first by default. An event belongs to a meter when any
    of that meter's readings are linked to it.
    """
    conditions, params = ["TRUE"], []
    for condition, value in (
        ("e.start_time < ?", to_naive_utc(end) if end else None),
        ("e.end_time >= ?", to_naive_utc(start) if start else None),
        ("e.building_id = ?", building_id),
        ("e.utility = ?", utility),
        ("e.severity = ?", severity),
        ("EXISTS (SELECT 1 FROM meter_readings x WHERE x.event_id = e.id AND x.meterid = ?)", meter_id),
    ):
        if value is not None:
            conditions.append(condition)
            params.append(value)
    where = " AND ".join(conditions)
    total = db.execute(f"SELECT count(*) FROM events e WHERE {where}", params).fetchone()[0]
    items = fetch_dicts(
        db,
        f"{SELECT_EVENT} WHERE {where} GROUP BY ALL ORDER BY {SORTS[sort]} LIMIT ? OFFSET ?",
        [*params, limit, offset],
    )
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@router.get("/{event_id}", response_model=Event)
def read_event(event_id: int, db: DB):
    rows = fetch_dicts(db, f"{SELECT_EVENT} WHERE e.id = ? GROUP BY ALL", [event_id])
    if not rows:
        raise HTTPException(404, f"No event with id {event_id}")
    return rows[0]
