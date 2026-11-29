import pytest

from tests.conftest import LIBRARY, STADIUM, STADIUM_HEAT, STADIUM_POWER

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
        "n_flagged": 1,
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
        "n_flagged": 0,
    }


def test_predictions_agg_applies_to_actual_and_predicted_separately(client):
    body = predictions(client, building_id=STADIUM, interval="month", agg="max")
    september = body["points"][1]
    assert (september["actual"], september["predicted"]) == (50, 40)


def test_predictions_summary_covers_only_covered_hours(client):
    body = predictions(client, building_id=STADIUM, interval="year")
    assert body["summary"] == {"total": 80, "mean": 40, "max": 50, "n_hours": 2}


def test_one_meter_gets_bounds_from_the_thresholds_in_effect_at_each_reading(client):
    body = predictions(client, meter_id=STADIUM_POWER, interval="hour")
    assert values(body, "lower") == {"2025-08-31T22:00:00": None, "2025-09-01T00:00:00": 19, "2025-09-01T02:00:00": 39}
    assert values(body, "upper") == {"2025-08-31T22:00:00": None, "2025-09-01T00:00:00": 21, "2025-09-01T02:00:00": 41}


def test_bounds_combine_like_predicted(client):
    body = predictions(client, meter_id=STADIUM_POWER, interval="day", agg="sum")
    point = next(point for point in body["points"] if point["time"] == "2025-09-01T00:00:00")
    assert (point["lower"], point["predicted"], point["upper"]) == (58, 60, 62)


def test_meter_without_thresholds_gets_null_bounds(client):
    point = predictions(client, meter_id=STADIUM_HEAT, interval="hour")["points"][0]
    assert point["predicted"] == 4
    assert point["lower"] is None and point["upper"] is None


def test_bounds_are_left_out_without_a_single_meter(client):
    for point in predictions(client, building_id=STADIUM, interval="hour")["points"]:
        assert "lower" not in point and "upper" not in point


def test_points_count_their_flagged_readings(client):
    assert values(consumption(client, building_id=STADIUM, interval="day"), "n_flagged") == {
        "2025-08-31T00:00:00": 0, "2025-09-01T00:00:00": 1,
    }
    assert values(predictions(client, utility="HEAT", interval="hour"), "n_flagged") == {"2025-09-01T00:00:00": 1}


def flagged_readings(client, **params):
    response = client.get("/api/flagged-readings", params={**RANGE, **params})
    assert response.status_code == 200, response.text
    return response.json()


def test_flagged_readings_in_a_point_come_with_bounds_and_event(client):
    body = flagged_readings(client, building_id=STADIUM, start="2025-09-01T00:00:00", end="2025-09-02T00:00:00")
    assert body["total"] == 1
    assert body["items"] == [{
        "meterid": STADIUM_HEAT, "building_id": STADIUM, "sitename": "Ohio Stadium", "utility": "HEAT", "time": "2025-09-01T00:00:00",
        "actual": 5, "predicted": 4, "lower": None, "upper": None, "severity": None,
        "event_id": 2, "event_title": "Heat drop", "event_severity": "low",
    }]


def test_flagged_readings_follow_the_selection_and_period(client):
    assert flagged_readings(client, utility="ELECTRICITY")["total"] == 0
    assert flagged_readings(client, building_id=STADIUM, start="2025-09-01T01:00:00", end="2025-09-02T00:00:00")["total"] == 0


def all_flagged(client, **params):
    response = client.get("/api/flagged-readings", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_flagged_readings_need_no_time_range(client):
    body = all_flagged(client)
    assert body["total"] == 2
    assert [item["time"] for item in body["items"]] == ["2025-09-01T00:00:00", "2025-10-02T00:00:00"]


def test_flagged_readings_can_be_listed_newest_first(client):
    items = all_flagged(client, sort="time_desc")["items"]
    assert [item["time"] for item in items] == ["2025-10-02T00:00:00", "2025-09-01T00:00:00"]


@pytest.mark.parametrize("params, expected", [
    ({"event_id": 2}, 2),
    ({"event_id": 1}, 0),
    ({"severity": "low"}, 2),
    ({"severity": "high"}, 0),
    ({"event_id": 2, "start": "2025-10-01T00:00:00"}, 1),
])
def test_flagged_readings_filter_by_event_and_its_severity(client, params, expected):
    assert all_flagged(client, **params)["total"] == expected


def test_flagged_readings_reject_an_empty_range(client):
    response = client.get("/api/flagged-readings", params={"start": "2025-09-02T00:00:00", "end": "2025-09-01T00:00:00"})
    assert response.status_code == 422
