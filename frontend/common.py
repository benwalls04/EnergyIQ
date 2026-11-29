import streamlit as st
import pandas as pd

# ----------------------------------------------------
# FORMATTING
# ----------------------------------------------------

EVENT_MARKER_COLOR = "#FFD700"
ACTUAL_COLOR = "#BA0C2F"
PREDICTION_COLOR = "#A7B1B7"
BACKGROUND_COLOR = "#BFC6CB"
CHART_AREA_COLOR = "#F7F7F7"


# Streamlit drops a widget's state on any run where it isn't drawn, such as while another page
# is open. Writing each value back on every run keeps it.
WIDGET_DEFAULTS = {
    "selected_year": "All Years",
    "selected_month_label": "Monthly Summary",
    "selected_day": "Daily Summary",
    "overview_building": "All Buildings",
    "overview_utility": "All Utilities",
    "overview_meter": "All Meters",
    "overview_aggregation": "Average (Hourly)",
    "overview_exclude_flagged": False,
    "overview_show_predictions": True,
    "events_building": "All Buildings",
    "events_utility": "All Utilities",
    "events_meter": "All Meters",
    "events_severity": "All",
    "events_from": None,
    "events_to": None,
    "flags_building": "All Buildings",
    "flags_utility": "All Utilities",
    "flags_meter": "All Meters",
    "flags_severity": "All",
    "flags_from": None,
    "flags_to": None,
    "anomaly_log_tab": "Events",
}


def init_session_state():
    for key, default in WIDGET_DEFAULTS.items():
        st.session_state[key] = st.session_state.get(key, default)

    if "nav_target_year" not in st.session_state:
        st.session_state.nav_target_year = None

    if "nav_target_month" not in st.session_state:
        st.session_state.nav_target_month = None

    if "nav_target_day" not in st.session_state:
        st.session_state.nav_target_day = None

    if "events_page" not in st.session_state:
        st.session_state.events_page = 0

    if "flags_page" not in st.session_state:
        st.session_state.flags_page = 0

    if "flags_event_id" not in st.session_state:
        st.session_state.flags_event_id = None

    if "last_zoomed_view" not in st.session_state:
        st.session_state.last_zoomed_view = None

    if "scroll_to_top" not in st.session_state:
        st.session_state.scroll_to_top = False


def keep_valid(key, options):
    if st.session_state[key] not in options:
        st.session_state[key] = options[0]


def flag_table(readings, key):
    table = pd.DataFrame({
        "Time (UTC)": [pd.Timestamp(reading["time"]) for reading in readings],
        "Building": [reading["sitename"] for reading in readings],
        "Utility": [reading["utility"].title() for reading in readings],
        "Meter": [str(reading["meterid"]) for reading in readings],
        "Actual (kWh)": [reading["actual"] for reading in readings],
        "Predicted (kWh)": [reading["predicted"] for reading in readings],
        "Lower (kWh)": [reading["lower"] for reading in readings],
        "Upper (kWh)": [reading["upper"] for reading in readings],
        "Event": [reading["event_title"] for reading in readings],
        "Severity": [(reading["event_severity"] or "").title() for reading in readings],
    })
    number = st.column_config.NumberColumn(format="%.2f")
    selected = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=key,
        column_config={
            "Time (UTC)": st.column_config.DatetimeColumn(format="MMM D, YYYY HH:mm"),
            "Actual (kWh)": number,
            "Predicted (kWh)": number,
            "Lower (kWh)": number,
            "Upper (kWh)": number,
        },
    )
    st.caption(
        "A reading is flagged when it is below Lower or above Upper. Severity is the severity of the "
        "reading's event."
    )
    rows = selected.selection.rows
    return readings[rows[0]] if rows else None


def format_short(value):
    if value >= 1_000_000:
        return f"{value/1_000_000:.1f}M"
    elif value >= 1_000:
        return f"{value/1_000:.1f}k"
    else:
        return f"{value:.0f}"


def display_event_table(events, allow_zoom=True):
    if not events:
        return

    st.subheader("Alerts in Current View")

    header_cols = st.columns([2, 2, 4, 1, 1])

    header_cols[0].markdown("**Start Time (UTC)**")
    header_cols[1].markdown("**Alert**")
    header_cols[2].markdown("**Details**")
    header_cols[3].markdown("**Meter**")

    if allow_zoom:
        header_cols[4].markdown("**Zoom**")

    for event in sorted(events, key=lambda event: event["start_time"]):

        event_date = pd.Timestamp(event["start_time"])

        cols = st.columns([2, 2, 4, 1, 1])

        cols[0].write(f"{event_date:%b} {event_date.day}, {event_date:%Y %H:%M}")
        cols[1].write(event["title"])
        cols[2].write(event["description"])
        cols[3].write(", ".join(str(meterid) for meterid in event["meterids"]))

        if allow_zoom:

            with cols[4]:

                if st.button("🔍", key=f"zoom_{event['id']}"):

                    st.session_state.last_zoomed_view = {
                        "selected_year": str(event_date.year),
                        "selected_month_label": event_date.strftime("%b %Y"),
                        "selected_day": str(event_date.day),
                    }

                    st.session_state.nav_target_year = str(event_date.year)
                    st.session_state.nav_target_month = event_date.strftime("%b %Y")
                    st.session_state.nav_target_day = str(event_date.day)
                    st.session_state.scroll_to_top = True

                    st.rerun()


def display_kpis(summary):
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi1.metric("Total Usage (kWh)", f"{summary['total'] or 0:,.0f}")
    kpi2.metric("Average Hourly Usage (kWh)", f"{summary['mean'] or 0:,.2f}")
    kpi3.metric("Peak Hour (kWh)", f"{summary['max'] or 0:,.2f}")
    kpi4.metric("Hours", f"{summary['n_hours']:,}")
