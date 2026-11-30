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
    "overview_exclude_outliers": False,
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
