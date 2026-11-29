from typing import Annotated

from fastapi import APIRouter, Depends, Query

from energyiq.api.db import fetch_dicts
from energyiq.api.deps import DB, TimeRange, check_range_size, required_range
from energyiq.api.schemas import Agg, Comparison, FlaggedReadingPage, SeriesInterval, Usage, Utility

router = APIRouter(prefix="/api", tags=["usage"])

AGG_SQL = {"sum": "sum", "mean": "avg", "max": "max", "min": "min"}


def selection(
    time_range: Annotated[TimeRange, Depends(required_range)],
    building_id: int | None = None,
    utility: Utility | None = None,
    meter_id: int | None = None,
    exclude_flagged: bool = False,
) -> tuple[str, list]:
    conditions = ["m.readingtime >= ?", "m.readingtime < ?"]
    params = [time_range.start, time_range.end]
    for condition, value in (
        ("m.building_id = ?", building_id),
        ("m.utility = ?", utility),
        ("m.meterid = ?", meter_id),
    ):
        if value is not None:
            conditions.append(condition)
            params.append(value)
    if exclude_flagged:
        conditions.append("NOT m.is_anomalous")
    return " AND ".join(conditions), params


Selection = Annotated[tuple[str, list], Depends(selection)]


def _summary(db, hours_sql: str, params: list, column: str) -> dict:
    return fetch_dicts(db, f"""
        {hours_sql}
        SELECT sum({column}) AS total, avg({column}) AS mean, max({column}) AS max, count({column}) AS n_hours
        FROM hours
    """, params)[0]


@router.get("/consumption", response_model=Usage)
def read_consumption(
    db: DB,
    selected: Selection,
    time_range: Annotated[TimeRange, Depends(required_range)],
    interval: SeriesInterval = "month",
    agg: Agg = "sum",
):
    """Metered usage per period, with a summary over every hour in the range."""
    check_range_size(time_range, interval)
    where, params = selected
    hours_sql = f"""
        WITH meter_hours AS (
            SELECT m.meterid, date_trunc('hour', m.readingtime) AS hour, avg(m.readingvalue) AS value,
                   count(*) FILTER (WHERE m.is_anomalous) AS n_flagged
            FROM meter_readings m
            WHERE {where}
            GROUP BY ALL
        ), hours AS (
            SELECT hour, sum(value) AS value, sum(n_flagged) AS n_flagged FROM meter_hours GROUP BY hour
        )
    """
    points = fetch_dicts(db, f"""
        {hours_sql}
        SELECT date_trunc('{interval}', hour) AS time, {AGG_SQL[agg]}(value) AS value, count(*) AS n_hours,
               CAST(sum(n_flagged) AS BIGINT) AS n_flagged
        FROM hours
        GROUP BY time ORDER BY time
    """, params)
    return {"interval": interval, "agg": agg, "points": points, "summary": _summary(db, hours_sql, params, "value")}


CUTOFFS = "cutoffs AS (SELECT DISTINCT train_end, CAST(train_end AS TIMESTAMP) AS cutoff FROM group_thresholds)"
# a reading's bounds come from the newest thresholds trained before it, as when it was flagged
BOUNDS_JOIN = """
    ASOF LEFT JOIN cutoffs c ON m.readingtime >= c.cutoff
    LEFT JOIN group_thresholds t
        ON t.train_end = c.train_end AND t.meterid = m.meterid
        AND t.month = month(m.readingtime)
        AND t.is_weekend = CAST(isodow(m.readingtime) >= 6 AS INTEGER)
        AND t.hour_bucket = hour(m.readingtime) // 4
"""


@router.get("/predictions", response_model=Comparison, response_model_exclude_unset=True)
def read_predictions(
    db: DB,
    selected: Selection,
    time_range: Annotated[TimeRange, Depends(required_range)],
    interval: SeriesInterval = "month",
    agg: Agg = "sum",
    meter_id: int | None = None,
):
    """
    Actual against predicted usage per period. Both are taken over only the hours that have a
    prediction (from 2025-09-01 on), so a partly covered period compares like with like.
    With a single meter selected, each point also has the lower and upper bounds a reading has to
    leave to be flagged, combined like predicted.
    """
    check_range_size(time_range, interval)
    where, params = selected
    bounds = meter_id is not None
    hours_sql = f"""
        WITH {CUTOFFS + "," if bounds else ""}
        meter_hours AS (
            SELECT m.meterid, date_trunc('hour', m.readingtime) AS hour,
                   avg(m.readingvalue) FILTER (WHERE m.predictedvalue IS NOT NULL) AS actual,
                   avg(m.predictedvalue) AS predicted,
                   count(*) FILTER (WHERE m.is_anomalous) AS n_flagged
                   {", avg(m.predictedvalue + t.median - t.lower_bound) AS lower, "
                    "avg(m.predictedvalue + t.median + t.upper_bound) AS upper" if bounds else ""}
            FROM meter_readings m
            {BOUNDS_JOIN if bounds else ""}
            WHERE {where}
            GROUP BY m.meterid, hour
        ), hours AS (
            SELECT hour, sum(actual) AS actual, sum(predicted) AS predicted, sum(n_flagged) AS n_flagged
                   {", sum(lower) AS lower, sum(upper) AS upper" if bounds else ""}
            FROM meter_hours GROUP BY hour
        )
    """
    # a period with any predicted hour that has no thresholds gets no bounds, rather than partial ones
    bounds_sql = "".join(
        f", CASE WHEN count({side}) = count(predicted) THEN {AGG_SQL[agg]}({side}) END AS {side}"
        for side in ("lower", "upper")
    ) if bounds else ""
    points = fetch_dicts(db, f"""
        {hours_sql}
        SELECT date_trunc('{interval}', hour) AS time,
               {AGG_SQL[agg]}(actual) AS actual, {AGG_SQL[agg]}(predicted) AS predicted,
               count(predicted) / count(*) AS coverage,
               min(hour) FILTER (WHERE predicted IS NOT NULL) AS covered_from,
               count(*) AS n_hours,
               CAST(sum(n_flagged) AS BIGINT) AS n_flagged
               {bounds_sql}
        FROM hours
        GROUP BY time ORDER BY time
    """, params)
    return {"interval": interval, "agg": agg, "points": points, "summary": _summary(db, hours_sql, params, "actual")}


@router.get("/flagged-readings", response_model=FlaggedReadingPage)
def list_flagged_readings(
    db: DB,
    selected: Selection,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """
    The flagged readings behind one chart point: the same filters as /api/consumption, with start and
    end set to the point's period. Each has its bounds and the event it belongs to, oldest first.
    """
    where, params = selected
    where += " AND m.is_anomalous"
    total = db.execute(f"SELECT count(*) FROM meter_readings m WHERE {where}", params).fetchone()[0]
    items = fetch_dicts(db, f"""
        WITH {CUTOFFS}
        SELECT m.meterid, b.sitename, m.utility, m.readingtime AS time, m.readingvalue AS actual,
               m.predictedvalue AS predicted,
               m.predictedvalue + t.median - t.lower_bound AS lower,
               m.predictedvalue + t.median + t.upper_bound AS upper,
               m.severity, m.event_id, e.title AS event_title, e.severity AS event_severity
        FROM meter_readings m
        {BOUNDS_JOIN}
        JOIN buildings b ON b.id = m.building_id
        LEFT JOIN events e ON e.id = m.event_id
        WHERE {where}
        ORDER BY m.readingtime, m.meterid
        LIMIT ? OFFSET ?
    """, [*params, limit, offset])
    return {"total": total, "limit": limit, "offset": offset, "items": items}
