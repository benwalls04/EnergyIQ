import pytest

from tests.conftest import LIBRARY, STADIUM, STADIUM_HEAT

RANGE = {"start": "2025-08-01T00:00:00", "end": "2025-10-01T00:00:00"}


def consumption(client, **params):
    response = client.get("/api/consumption", params={**RANGE, **params})
    assert response.status_code == 200, response.text
    return response.json()


def predictions(client, **params):
    response = client.get("/api/predictions", params={**RANGE, **params})
    assert response.status_code == 200, response.text
    return response.json()


def values(body, key="value"):
    return {point["time"]: point[key] for point in body["points"]}


def test_quarter_hours_are_averaged_and_meters_summed_with_missing_hours_left_out(client):
    body = consumption(client, building_id=STADIUM, interval="hour")
    assert values(body) == {
        "2025-08-31T22:00:00": 100,
        "2025-09-01T00:00:00": 30,
        "2025-09-01T02:00:00": 50,
    }


def test_days_are_cut_at_utc_midnight_and_count_their_hours(client):
    body = consumption(client, building_id=STADIUM, interval="day")
    assert values(body) == {"2025-08-31T00:00:00": 100, "2025-09-01T00:00:00": 80}
    assert values(body, "n_hours") == {"2025-08-31T00:00:00": 1, "2025-09-01T00:00:00": 2}


@pytest.mark.parametrize("agg, expected", [("sum", 80), ("mean", 40), ("max", 50), ("min", 30)])
def test_agg_combines_hourly_totals_within_a_period(client, agg, expected):
    body = consumption(client, building_id=STADIUM, interval="month", agg=agg)
    assert values(body)["2025-09-01T00:00:00"] == expected


def test_summary_covers_every_hour_in_the_range(client):
    body = consumption(client, building_id=STADIUM, interval="year", agg="min")
    assert body["summary"] == {"total": 180, "mean": 60, "max": 100, "n_hours": 3}


@pytest.mark.parametrize("params, expected", [
    ({}, 1030),
    ({"building_id": LIBRARY}, 1000),
    ({"building_id": STADIUM, "utility": "electricity"}, 25),
    ({"meter_id": STADIUM_HEAT}, 5),
    ({"building_id": STADIUM, "exclude_flagged": True}, 25),
])
def test_filters_left_out_mean_all(client, params, expected):
    body = consumption(client, interval="hour", **params)
    assert values(body)["2025-09-01T00:00:00"] == expected


def test_predictions_compare_only_covered_hours(client):
    body = predictions(client, building_id=STADIUM, interval="year")
    assert body["points"] == [{
        "time": "2025-01-01T00:00:00",
        "actual": 80,
        "predicted": 64,
        "coverage": pytest.approx(2 / 3),
        "covered_from": "2025-09-01T00:00:00",
        "n_hours": 3,
    }]


def test_period_without_predictions_has_zero_coverage(client):
    body = predictions(client, building_id=STADIUM, interval="month")
    assert body["points"][0] == {
        "time": "2025-08-01T00:00:00",
        "actual": None,
        "predicted": None,
        "coverage": 0,
        "covered_from": None,
        "n_hours": 1,
    }


def test_predictions_agg_applies_to_actual_and_predicted_separately(client):
    body = predictions(client, building_id=STADIUM, interval="month", agg="max")
    september = body["points"][1]
    assert (september["actual"], september["predicted"]) == (50, 40)


def test_predictions_summary_covers_only_covered_hours(client):
    body = predictions(client, building_id=STADIUM, interval="year")
    assert body["summary"] == {"total": 80, "mean": 40, "max": 50, "n_hours": 2}
