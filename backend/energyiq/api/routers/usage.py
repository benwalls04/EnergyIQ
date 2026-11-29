from typing import Annotated

from fastapi import APIRouter, Depends

from energyiq.api.db import fetch_dicts
from energyiq.api.deps import DB, TimeRange, check_range_size, required_range
from energyiq.api.schemas import Agg, Comparison, SeriesInterval, Usage, Utility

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
            SELECT m.meterid, date_trunc('hour', m.readingtime) AS hour, avg(m.readingvalue) AS value
            FROM meter_readings m
            WHERE {where}
            GROUP BY ALL
        ), hours AS (
            SELECT hour, sum(value) AS value FROM meter_hours GROUP BY hour
        )
    """
    points = fetch_dicts(db, f"""
        {hours_sql}
        SELECT date_trunc('{interval}', hour) AS time, {AGG_SQL[agg]}(value) AS value, count(*) AS n_hours
        FROM hours
        GROUP BY time ORDER BY time
    """, params)
    return {"interval": interval, "agg": agg, "points": points, "summary": _summary(db, hours_sql, params, "value")}


@router.get("/predictions", response_model=Comparison)
def read_predictions(
    db: DB,
    selected: Selection,
    time_range: Annotated[TimeRange, Depends(required_range)],
    interval: SeriesInterval = "month",
    agg: Agg = "sum",
):
    """
    Actual against predicted usage per period. Both are taken over only the hours that have a
    prediction (from 2025-09-01 on), so a partly covered period compares like with like.
    """
    check_range_size(time_range, interval)
    where, params = selected
    hours_sql = f"""
        WITH meter_hours AS (
            SELECT m.meterid, date_trunc('hour', m.readingtime) AS hour,
                   avg(m.readingvalue) FILTER (WHERE m.predictedvalue IS NOT NULL) AS actual,
                   avg(m.predictedvalue) AS predicted
            FROM meter_readings m
            WHERE {where}
            GROUP BY ALL
        ), hours AS (
            SELECT hour, sum(actual) AS actual, sum(predicted) AS predicted FROM meter_hours GROUP BY hour
        )
    """
    points = fetch_dicts(db, f"""
        {hours_sql}
        SELECT date_trunc('{interval}', hour) AS time,
               {AGG_SQL[agg]}(actual) AS actual, {AGG_SQL[agg]}(predicted) AS predicted,
               count(predicted) / count(*) AS coverage,
               min(hour) FILTER (WHERE predicted IS NOT NULL) AS covered_from,
               count(*) AS n_hours
        FROM hours
        GROUP BY time ORDER BY time
    """, params)
    return {"interval": interval, "agg": agg, "points": points, "summary": _summary(db, hours_sql, params, "actual")}
