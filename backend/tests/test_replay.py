from tests.conftest import LIBRARY, STADIUM, STADIUM_POWER


def replay_day(client, start, building_id=STADIUM, utility="ELECTRICITY"):
    response = client.get("/api/replay", params={"building_id": building_id, "utility": utility, "start": start})
    assert response.status_code == 200, response.text
    return response.json()


def test_returns_one_utc_day_of_raw_readings(client):
    body = replay_day(client, "2025-09-01T00:00:00")
    assert body["start"] == "2025-09-01T00:00:00"
    assert body["end"] == "2025-09-02T00:00:00"
    assert [reading["time"] for reading in body["readings"]] == [
        "2025-09-01T00:00:00", "2025-09-01T00:15:00", "2025-09-01T00:30:00", "2025-09-01T00:45:00",
        "2025-09-01T02:00:00", "2025-09-01T02:15:00", "2025-09-01T02:30:00", "2025-09-01T02:45:00",
    ]
    assert body["readings"][0] == {
        "time": "2025-09-01T00:00:00", "meterid": STADIUM_POWER, "actual": 10, "predicted": 20, "is_anomalous": False,
    }


def test_next_start_steps_one_day_until_the_last_day(client):
    assert replay_day(client, "2025-08-31T00:00:00")["next_start"] == "2025-09-01T00:00:00"
    assert replay_day(client, "2025-09-01T00:00:00")["next_start"] is None


def test_filters_by_building_and_utility(client):
    heat = replay_day(client, "2025-09-01T00:00:00", utility="HEAT")["readings"]
    assert [(reading["actual"], reading["is_anomalous"]) for reading in heat] == [(5, True)]
    library = replay_day(client, "2025-09-01T00:00:00", building_id=LIBRARY)["readings"]
    assert [reading["actual"] for reading in library] == [1000]


def test_building_and_utility_are_required(client):
    assert client.get("/api/replay", params={"start": "2025-09-01T00:00:00", "utility": "HEAT"}).status_code == 422
    assert client.get("/api/replay", params={"start": "2025-09-01T00:00:00", "building_id": STADIUM}).status_code == 422
