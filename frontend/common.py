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


def init_session_state():
    if "nav_target_year" not in st.session_state:
        st.session_state.nav_target_year = None

    if "selected_year" not in st.session_state:
        st.session_state.selected_year = "All Years"

    if "nav_target_month" not in st.session_state:
        st.session_state.nav_target_month = None

    if "selected_month_label" not in st.session_state:
        st.session_state.selected_month_label = "Monthly Summary"

    if "nav_target_day" not in st.session_state:
        st.session_state.nav_target_day = None

    if "selected_day" not in st.session_state:
        st.session_state.selected_day = "Daily Summary"

    if "last_zoomed_view" not in st.session_state:
        st.session_state.last_zoomed_view = None

    if "scroll_to_top" not in st.session_state:
        st.session_state.scroll_to_top = False


def format_short(value):
    if value >= 1_000_000:
        return f"{value/1_000_000:.1f}M"
    elif value >= 1_000:
        return f"{value/1_000:.1f}k"
    else:
        return f"{value:.0f}"


def display_event_table(visible_events, allow_zoom=True):
    if visible_events.empty:
        return

    visible_events = visible_events.groupby(
        ["start_time", "title", "description"], as_index=False
    ).agg({"meterid": lambda x: ", ".join(sorted(set(x.astype(str))))})

    event_table = (
        visible_events[["start_time", "title", "description", "meterid"]]
        .sort_values("start_time")
        .copy()
    )

    event_table["start_time"] = (
        event_table["start_time"]
        .dt.strftime("%b %d, %Y %H:%M")
        .str.replace(" 0", " ", regex=False)
    )

    event_table = event_table.rename(
        columns={
            "start_time": "Start Time",
            "title": "Short Description",
            "description": "Details",
            "meterid": "Meter ID",
        }
    )

    st.subheader("Alerts in Current View")

    event_table["Meter ID"] = event_table["Meter ID"].astype(str)

    header_cols = st.columns([2, 2, 4, 1, 1])

    header_cols[0].markdown("**Start Time**")
    header_cols[1].markdown("**Alert**")
    header_cols[2].markdown("**Details**")
    header_cols[3].markdown("**Meter**")

    if allow_zoom:
        header_cols[4].markdown("**Zoom**")

    for row_num, (_, row) in enumerate(event_table.iterrows()):

        cols = st.columns([2, 2, 4, 1, 1])

        cols[0].write(row["Start Time"])
        cols[1].write(row["Short Description"])
        cols[2].write(row["Details"])
        cols[3].write(row["Meter ID"])

        if allow_zoom:

            with cols[4]:

                if st.button("🔍", key=f"zoom_{row_num}"):
                    event_date = pd.to_datetime(
                        visible_events.sort_values("start_time")
                        .reset_index(drop=True)
                        .loc[row_num, "start_time"]
                    )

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


def display_kpis(df, usage_col):
    total_usage = df[usage_col].sum()
    avg_usage = df[usage_col].mean()
    max_usage = df[usage_col].max()
    reading_count = len(df)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    kpi1.metric("Total Usage (kWh)", f"{total_usage:,.0f}")
    kpi2.metric("Average Hourly Usage (kWh)", f"{avg_usage:,.2f}")
    kpi3.metric("Peak Reading (kWh)", f"{max_usage:,.2f}")
    kpi4.metric("Readings", f"{reading_count:,}")
