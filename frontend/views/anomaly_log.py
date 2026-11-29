from datetime import datetime, time, timedelta

import pandas as pd
import streamlit as st

import api_client
from common import keep_valid

PAGE_SIZE = 10
SEVERITIES = ["All", "high", "medium", "low"]
SEVERITY_BADGES = {"high": ":red-badge[High]", "medium": ":orange-badge[Medium]", "low": ":blue-badge[Low]"}


def first_page():
    st.session_state.events_page = 0


def format_time(value):
    value = pd.Timestamp(value)
    return f"{value:%b} {value.day}, {value:%Y %H:%M} UTC"


def show_event(event):
    with st.container(border=True):
        st.markdown(f"{SEVERITY_BADGES[event['severity']]} **{event['title']}**")
        meters = ", ".join(str(meterid) for meterid in event["meterids"]) or "None linked"
        st.caption(
            f"{format_time(event['start_time'])} to {format_time(event['end_time'])} · "
            f"{event['sitename']} · {event['utility'].title()} · Meters: {meters}"
        )
        st.write(event["description"])
        st.markdown(f"**Likely causes:** {event['likely_causes']}")
        st.markdown(f"**Why this severity:** {event['severity_reason']}")


def close_selected_event():
    st.session_state.selected_event_id = None


def show_selected_event():
    event = api_client.get(f"/api/events/{st.session_state.selected_event_id}")
    title_col, close_col = st.columns([6, 1])
    title_col.subheader("Linked Event")
    close_col.button("Close", on_click=close_selected_event, width="stretch")
    show_event(event)
    st.divider()


def show_events_tab(buildings):
    building_ids = {building["sitename"]: building["id"] for building in buildings}
    filter_cols = st.columns(6)

    building_options = ["All Buildings"] + sorted(building_ids)
    keep_valid("events_building", building_options)
    selected_building = filter_cols[0].selectbox(
        "Building", building_options, key="events_building", on_change=first_page
    )
    building_id = building_ids.get(selected_building)

    meters = [
        meter
        for building in buildings
        if building_id in (None, building["id"])
        for meter in building["meters"]
    ]

    utility_options = ["All Utilities"] + sorted({meter["utility"] for meter in meters})
    keep_valid("events_utility", utility_options)
    selected_utility = filter_cols[1].selectbox(
        "Utility", utility_options, key="events_utility", on_change=first_page
    )
    utility = None if selected_utility == "All Utilities" else selected_utility

    meter_options = {"All Meters": None}
    for meter in sorted(meters, key=lambda meter: (meter["utility"], meter["meterid"])):
        if utility in (None, meter["utility"]):
            meter_options[f"{meter['utility']} - {meter['meterid']}"] = meter["meterid"]
    keep_valid("events_meter", list(meter_options))
    selected_meter = filter_cols[2].selectbox(
        "Meter", list(meter_options), key="events_meter", on_change=first_page
    )

    severity = filter_cols[3].selectbox(
        "Severity", SEVERITIES, key="events_severity", on_change=first_page,
        format_func=lambda value: value.title(),
    )
    date_from = filter_cols[4].date_input(
        "From (UTC)", key="events_from", on_change=first_page, format="YYYY-MM-DD"
    )
    date_to = filter_cols[5].date_input(
        "To (UTC, inclusive)", key="events_to", on_change=first_page, format="YYYY-MM-DD"
    )

    params = {
        "building_id": building_id,
        "utility": utility,
        "meter_id": meter_options[selected_meter],
        "severity": None if severity == "All" else severity,
        "start": datetime.combine(date_from, time()).isoformat() if date_from else None,
        "end": datetime.combine(date_to + timedelta(days=1), time()).isoformat() if date_to else None,
        "sort": "time_desc",
        "limit": PAGE_SIZE,
        "offset": st.session_state.events_page * PAGE_SIZE,
    }
    page = api_client.get("/api/events", **params)
    total = page["total"]

    if total == 0:
        st.info("No events match these filters.")
        return

    last_page = (total - 1) // PAGE_SIZE
    shown_from = page["offset"] + 1
    shown_to = page["offset"] + len(page["items"])
    st.write(f"Showing {shown_from}–{shown_to} of {total} events, newest first")

    for event in page["items"]:
        show_event(event)

    previous_col, next_col, _ = st.columns([1, 1, 6])
    if previous_col.button("← Previous", disabled=st.session_state.events_page == 0, width="stretch"):
        st.session_state.events_page -= 1
        st.rerun()
    if next_col.button("Next →", disabled=st.session_state.events_page >= last_page, width="stretch"):
        st.session_state.events_page += 1
        st.rerun()


st.title("Anomaly Log")

events_tab, flags_tab = st.tabs(["Events", "Flags"])

with events_tab:
    if st.session_state.get("selected_event_id") is not None:
        show_selected_event()
    show_events_tab(api_client.get("/api/buildings"))

with flags_tab:
    st.info("Coming soon: ticket 04.")
