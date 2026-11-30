import pytest

from tests.conftest import LIBRARY, STADIUM, STADIUM_POWER

RANGE = {"start": "2025-08-01T00:00:00", "end": "2025-10-01T00:00:00"}


def event_page(client, **params):
    response = client.get("/api/events", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def event_ids(client, **params):
    return [event["id"] for event in event_page(client, **params)["items"]]


@pytest.mark.parametrize("start, expected", [("2025-09-01T02:00:00", [1, 2]), ("2025-09-01T03:00:00", [2])])
def test_events_overlapping_the_range_are_listed(client, start, expected):
    assert event_ids(client, start=start, end="2025-09-02T00:00:00", building_id=STADIUM) == expected


@pytest.mark.parametrize("params, expected", [
    ({}, [3, 1, 2]),
    ({"start": "2025-09-02T00:00:00"}, [2]),
    ({"end": "2025-09-01T00:00:00"}, [3]),
])
def test_start_and_end_are_optional(client, params, expected):
    assert event_ids(client, **params) == expected


@pytest.mark.parametrize("params, expected", [
    ({}, [3, 1, 2]),
    ({"building_id": LIBRARY}, [3]),
    ({"building_id": STADIUM, "utility": "HEAT"}, [2]),
])
def test_building_and_utility_filters(client, params, expected):
    assert event_ids(client, **RANGE, **params) == expected


@pytest.mark.parametrize("params, expected", [
    ({"severity": "high"}, [1]),
    ({"severity": "medium"}, [3]),
    ({"severity": "low", "building_id": STADIUM}, [2]),
    ({"severity": "low", "building_id": LIBRARY}, []),
])
def test_severity_filter(client, params, expected):
    assert event_ids(client, **params) == expected


def test_meter_filter_uses_linked_readings_not_the_description(client):
    assert event_ids(client, **RANGE, meter_id=STADIUM_POWER) == [1]


def test_events_list_their_linked_meters(client):
    items = event_page(client, **RANGE)["items"]
    assert {event["id"]: event["meterids"] for event in items} == {1: [STADIUM_POWER], 2: [100020], 3: []}


def test_events_include_their_severity_reason(client):
    items = event_page(client)["items"]
    assert {event["id"]: event["severity_reason"] for event in items} == {
        1: "Far above range.", 2: "Brief and small.", 3: "A full day of missing data.",
    }


def test_newest_first_breaks_ties_by_id(client):
    assert event_ids(client, sort="time_desc") == [1, 2, 3]


@pytest.mark.parametrize("limit, offset, expected", [(2, 0, [3, 1]), (2, 2, [2]), (1, 1, [1]), (5, 3, [])])
def test_paging_slices_and_reports_the_total(client, limit, offset, expected):
    page = event_page(client, limit=limit, offset=offset)
    assert [event["id"] for event in page["items"]] == expected
    assert (page["total"], page["limit"], page["offset"]) == (3, limit, offset)


def test_total_counts_filtered_matches(client):
    assert event_page(client, building_id=STADIUM, limit=1)["total"] == 2


def test_single_event_by_id(client):
    response = client.get("/api/events/1")
    assert response.status_code == 200, response.text
    event = response.json()
    assert (event["title"], event["severity"], event["meterids"]) == ("Overnight spike", "high", [STADIUM_POWER])


def test_unknown_event_id_is_not_found(client):
    assert client.get("/api/events/999").status_code == 404
