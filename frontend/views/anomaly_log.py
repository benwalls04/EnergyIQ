from datetime import datetime, time, timedelta

import pandas as pd
import streamlit as st

import api_client
from common import WIDGET_DEFAULTS, flag_table, keep_valid

PAGE_SIZE = 10
FLAG_PAGE_SIZE = 50
SEVERITIES = ["All", "high", "medium", "low"]
SEVERITY_BADGES = {"high": ":red-badge[High]", "medium": ":orange-badge[Medium]", "low": ":blue-badge[Low]"}
FILTERS = ["building", "utility", "meter", "severity", "from", "to"]


def format_time(value):
    value = pd.Timestamp(value)
    return f"{value:%b} {value.day}, {value:%Y %H:%M} UTC"


def first_page(prefix):
    st.session_state[f"{prefix}_page"] = 0


def show_event_flags(event_id):
    for name in FILTERS:
        st.session_state[f"flags_{name}"] = WIDGET_DEFAULTS[f"flags_{name}"]
    st.session_state.flags_event_id = event_id
    st.session_state.flags_page = 0
    st.session_state.anomaly_log_tab = "Flags"


def open_event(event_id):
    st.session_state.selected_event_id = event_id
    st.session_state.anomaly_log_tab = "Events"


def clear_event_filter():
    st.session_state.flags_event_id = None
    st.session_state.flags_page = 0


def show_event(event, key):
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
        st.button("Show flagged readings", key=key, on_click=show_event_flags, args=(event["id"],))


def close_selected_event():
    st.session_state.selected_event_id = None


def show_selected_event():
    event = api_client.get(f"/api/events/{st.session_state.selected_event_id}")
    title_col, close_col = st.columns([6, 1])
    title_col.subheader("Linked Event")
    close_col.button("Close", on_click=close_selected_event, width="stretch")
    show_event(event, key="linked_event_flags")
    st.divider()


def filter_params(prefix, buildings):
    building_ids = {building["sitename"]: building["id"] for building in buildings}
    filter_cols = st.columns(6)

    building_options = ["All Buildings"] + sorted(building_ids)
    keep_valid(f"{prefix}_building", building_options)
    selected_building = filter_cols[0].selectbox(
        "Building", building_options, key=f"{prefix}_building", on_change=first_page, args=(prefix,)
    )
    building_id = building_ids.get(selected_building)

    meters = [
        meter
        for building in buildings
        if building_id in (None, building["id"])
        for meter in building["meters"]
    ]

    utility_options = ["All Utilities"] + sorted({meter["utility"] for meter in meters})
    keep_valid(f"{prefix}_utility", utility_options)
    selected_utility = filter_cols[1].selectbox(
        "Utility", utility_options, key=f"{prefix}_utility", on_change=first_page, args=(prefix,)
    )
    utility = None if selected_utility == "All Utilities" else selected_utility

    meter_options = {"All Meters": None}
    for meter in sorted(meters, key=lambda meter: (meter["utility"], meter["meterid"])):
        if utility in (None, meter["utility"]):
            meter_options[f"{meter['utility']} - {meter['meterid']}"] = meter["meterid"]
    keep_valid(f"{prefix}_meter", list(meter_options))
    selected_meter = filter_cols[2].selectbox(
        "Meter", list(meter_options), key=f"{prefix}_meter", on_change=first_page, args=(prefix,)
    )

    severity = filter_cols[3].selectbox(
        "Severity", SEVERITIES, key=f"{prefix}_severity", on_change=first_page, args=(prefix,),
        format_func=lambda value: value.title(),
    )
    date_from = filter_cols[4].date_input(
        "From (UTC)", key=f"{prefix}_from", on_change=first_page, args=(prefix,), format="YYYY-MM-DD"
    )
    date_to = filter_cols[5].date_input(
        "To (UTC, inclusive)", key=f"{prefix}_to", on_change=first_page, args=(prefix,), format="YYYY-MM-DD"
    )

    return {
        "building_id": building_id,
        "utility": utility,
        "meter_id": meter_options[selected_meter],
        "severity": None if severity == "All" else severity,
        "start": datetime.combine(date_from, time()).isoformat() if date_from else None,
        "end": datetime.combine(date_to + timedelta(days=1), time()).isoformat() if date_to else None,
        "sort": "time_desc",
    }


def pager(prefix, total, page_size):
    page_key = f"{prefix}_page"
    last_page = (total - 1) // page_size
    previous_col, next_col, _ = st.columns([1, 1, 6])
    if previous_col.button(
        "← Previous", key=f"{prefix}_previous", disabled=st.session_state[page_key] == 0, width="stretch"
    ):
        st.session_state[page_key] -= 1
        st.rerun()
    if next_col.button(
        "Next →", key=f"{prefix}_next", disabled=st.session_state[page_key] >= last_page, width="stretch"
    ):
        st.session_state[page_key] += 1
        st.rerun()


def show_events_tab(buildings):
    params = filter_params("events", buildings)
    page = api_client.get(
        "/api/events", **params, limit=PAGE_SIZE, offset=st.session_state.events_page * PAGE_SIZE
    )
    total = page["total"]

    if total == 0:
        st.info("No events match these filters.")
        return

    shown_to = page["offset"] + len(page["items"])
    st.write(f"Showing {page['offset'] + 1}–{shown_to} of {total} events, newest first")

    for event in page["items"]:
        show_event(event, key=f"event_flags_{event['id']}")

    pager("events", total, PAGE_SIZE)


def show_on_overview(reading):
    when = pd.Timestamp(reading["time"])
    st.session_state.overview_building = reading["sitename"]
    st.session_state.overview_utility = reading["utility"]
    st.session_state.overview_meter = f"{reading['utility']} - {reading['meterid']}"
    st.session_state.overview_exclude_flagged = False
    st.session_state.nav_target_year = str(when.year)
    st.session_state.nav_target_month = when.strftime("%b %Y")
    st.session_state.nav_target_day = str(when.day)
    st.session_state.scroll_to_top = True
    st.switch_page("views/overview.py")


def show_flags_tab(buildings):
    event_id = st.session_state.flags_event_id
    if event_id is not None:
        event = api_client.get(f"/api/events/{event_id}")
        title_col, clear_col = st.columns([6, 1])
        title_col.markdown(f"Readings from the event **{event['title']}**")
        clear_col.button("Clear", on_click=clear_event_filter, width="stretch")

    params = filter_params("flags", buildings)
    page = api_client.get(
        "/api/flagged-readings", **params, event_id=event_id,
        limit=FLAG_PAGE_SIZE, offset=st.session_state.flags_page * FLAG_PAGE_SIZE,
    )
    total = page["total"]

    if total == 0:
        st.info("No flagged readings match these filters.")
        return

    shown_to = page["offset"] + len(page["items"])
    st.write(f"Showing {page['offset'] + 1:,}–{shown_to:,} of {total:,} flagged readings, newest first")

    table_key = "flags_table_" + "_".join(str(value) for value in [*params.values(), event_id, page["offset"]])
    reading = flag_table(page["items"], key=table_key)
    pager("flags", total, FLAG_PAGE_SIZE)

    if reading is None:
        st.caption("Select a row to open its event or see it on the Overview.")
        return
    event_col, overview_col, _ = st.columns([3, 2, 3])
    event_col.button(
        f"Open event: {reading['event_title']}", on_click=open_event, args=(reading["event_id"],),
        width="stretch",
    )
    if overview_col.button("Show on Overview", width="stretch"):
        show_on_overview(reading)


st.title("Anomaly Log")

buildings = api_client.get("/api/buildings")
events_tab, flags_tab = st.tabs(["Events", "Flags"], key="anomaly_log_tab", on_change="rerun")

with events_tab:
    if st.session_state.get("selected_event_id") is not None:
        show_selected_event()
    show_events_tab(buildings)

with flags_tab:
    show_flags_tab(buildings)
