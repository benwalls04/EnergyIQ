from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import api_client
from common import (
    ACTUAL_COLOR,
    BACKGROUND_COLOR,
    CHART_AREA_COLOR,
    EVENT_MARKER_COLOR,
    PREDICTION_COLOR,
    display_event_table,
    display_kpis,
    format_short,
    keep_valid,
)

AGGREGATIONS = {
    "Average (Hourly)": "mean",
    "Total": "sum",
    "Maximum": "max",
    "Minimum": "min",
}

AXIS_TITLES = {
    "year": "Year (UTC)",
    "month": "Month (UTC)",
    "day": "Day (UTC)",
    "hour": "Hour (UTC)",
}

HOVER_FORMATS = {"day": "%b %d, %Y", "hour": "%b %d, %Y %H:%M"}

LINE_FREQUENCIES = {"day": "D", "hour": "h"}

BAND_COLOR = "rgba(167, 177, 183, 0.35)"

FLAG_COLOR = "#1F1F1F"

FLAG_PAGE_LIMIT = 500


def short_date(time):
    return f"{time:%b} {time.day}"


def period_end(time, interval):
    if interval == "year":
        return time + pd.DateOffset(years=1)
    if interval == "month":
        return time + pd.offsets.MonthBegin(1)
    if interval == "day":
        return time + pd.Timedelta(days=1)
    return time + pd.Timedelta(hours=1)


def period_label(time, interval):
    if interval == "year":
        return str(time.year)
    if interval == "month":
        return f"{time:%B %Y}"
    if interval == "day":
        return f"{time:%B} {time.day}, {time.year} (UTC)"
    return f"{time:%B} {time.day}, {time:%Y %H:%M} UTC"


def period_start(time, interval):
    if interval == "year":
        return pd.Timestamp(year=time.year, month=1, day=1)
    if interval == "month":
        return pd.Timestamp(year=time.year, month=time.month, day=1)
    if interval == "day":
        return time.normalize()
    return time.floor("h")


def fetch_points(start, end, interval):
    params = {
        **selection,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "interval": interval,
        "agg": agg,
        "exclude_flagged": exclude_flagged,
    }
    usage = api_client.get("/api/consumption", **params)
    points = pd.DataFrame(usage["points"], columns=["time", "value", "n_hours", "n_flagged"])
    points["time"] = pd.to_datetime(points["time"])

    if show_predictions:
        comparison = api_client.get("/api/predictions", **params)
        predicted = pd.DataFrame(comparison["points"], columns=["time", "actual", "predicted", "lower", "upper"])
        predicted["time"] = pd.to_datetime(predicted["time"])
        points = points.merge(predicted, on="time", how="left")
    else:
        points = points.assign(actual=None, predicted=None, lower=None, upper=None)

    points[["predicted", "lower", "upper"]] = points[["predicted", "lower", "upper"]].astype(float)
    points["shown"] = points["actual"].where(points["predicted"].notna(), points["value"]).astype(float)
    return points, usage["summary"]


def add_event_markers(fig, points, x_values, events, interval):
    titles = {}
    for event in events:
        start = pd.Timestamp(event["start_time"])
        label = f"{event['title']}<br>Starts {short_date(start)}, {start:%Y %H:%M} UTC"
        titles.setdefault(period_start(start, interval), []).append(label)

    marker_x, marker_y, marker_text, marker_periods = [], [], [], []
    for x, row in zip(x_values, points.itertuples()):
        if row.time in titles and pd.notna(row.shown):
            marker_x.append(x)
            marker_periods.append(row.time.isoformat())
            marker_y.append(max(row.shown, row.predicted if pd.notna(row.predicted) else 0) * 1.08)
            marker_text.append("<br><br>".join(titles[row.time]))

    if marker_x:
        fig.add_scatter(
            x=marker_x,
            y=marker_y,
            mode="markers",
            name="Alert",
            marker=dict(
                symbol="triangle-up",
                size=16,
                color=EVENT_MARKER_COLOR,
                line=dict(color="black", width=1),
            ),
            customdata=marker_periods,
            hovertext=marker_text,
            hovertemplate="Alert: %{hovertext}<extra></extra>",
        )


def periods(points):
    return points["time"].map(pd.Timestamp.isoformat)


def add_flag_markers(fig, points, x_values):
    flagged = points["n_flagged"].fillna(0) > 0
    if not flagged.any():
        return
    fig.add_scatter(
        x=[x for x, keep in zip(x_values, flagged) if keep],
        y=points.loc[flagged, "shown"],
        mode="markers",
        name="Flagged",
        marker=dict(symbol="x", size=11, color=FLAG_COLOR, line=dict(color="white", width=1)),
        customdata=periods(points)[flagged],
        hovertext=points.loc[flagged, "n_flagged"].astype(int),
        hovertemplate="Flagged readings: %{hovertext} (click to list)<extra></extra>",
    )


def bar_chart(points, interval, events):
    fig = go.Figure()

    labels = [
        str(time.year) if interval == "year" else time.strftime("%b %Y")
        for time in points["time"]
    ]

    fig.add_bar(
        x=labels,
        y=points["shown"],
        name="Actual",
        marker_color=ACTUAL_COLOR,
        customdata=periods(points),
        text=[format_short(value) for value in points["shown"]],
        textposition="outside",
        hovertemplate="Actual: %{y:,.0f} kWh<extra></extra>",
    )

    if points["predicted"].notna().any():
        fig.add_bar(
            x=labels,
            y=points["predicted"],
            name="Predicted",
            marker_color=PREDICTION_COLOR,
            customdata=periods(points),
            text=[format_short(value) if pd.notna(value) else "" for value in points["predicted"]],
            textposition="outside",
            hovertemplate="Predicted: %{y:,.0f} kWh<extra></extra>",
        )

    add_event_markers(fig, points, labels, events, interval)
    add_flag_markers(fig, points, labels)
    fig.update_xaxes(type="category")
    return fig


def line_chart(points, interval, events, start, end):
    full_range = pd.DataFrame(
        {"time": pd.date_range(start, end, freq=LINE_FREQUENCIES[interval], inclusive="left")}
    )
    points = full_range.merge(points, on="time", how="left")

    fig = go.Figure()

    if interval == "hour" and points["lower"].notna().any():
        fig.add_scatter(
            x=points["time"],
            y=points["upper"],
            customdata=periods(points),
            mode="lines",
            name="Upper Bound",
            line=dict(width=0),
            showlegend=False,
            hovertemplate="Upper bound: %{y:,.2f} kWh<extra></extra>",
        )
        fig.add_scatter(
            x=points["time"],
            y=points["lower"],
            customdata=periods(points),
            mode="lines",
            name="Expected Range",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=BAND_COLOR,
            hovertemplate="Lower bound: %{y:,.2f} kWh<extra></extra>",
        )

    fig.add_scatter(
        x=points["time"],
        y=points["shown"],
        customdata=periods(points),
        mode="lines+markers",
        name="Actual",
        line=dict(color=ACTUAL_COLOR, width=3),
        hovertemplate="Actual: %{y:,.2f} kWh<extra></extra>",
    )

    if points["predicted"].notna().any():
        fig.add_scatter(
            x=points["time"],
            y=points["predicted"],
            customdata=periods(points),
            mode="lines+markers",
            name="Predicted",
            line=dict(color=PREDICTION_COLOR, width=3),
            hovertemplate="Predicted: %{y:,.2f} kWh<extra></extra>",
        )

    add_event_markers(fig, points, points["time"], events, interval)
    add_flag_markers(fig, points, points["time"])
    fig.update_xaxes(
        tickformat="%b %d" if interval == "day" else "%H:%M",
        hoverformat=f"{HOVER_FORMATS[interval]} UTC",
    )
    return fig


def show_chart(points, interval, events, start, end, title):
    if interval in LINE_FREQUENCIES:
        fig = line_chart(points, interval, events, start, end)
    else:
        fig = bar_chart(points, interval, events)

    fig.update_layout(
        title=title,
        barmode="group",
        hovermode="x unified",
        height=500,
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=CHART_AREA_COLOR,
        xaxis_title=AXIS_TITLES[interval],
        yaxis_title=display_column,
        yaxis=dict(tickformat=",.0f", gridcolor="rgba(0, 0, 0, 0.15)", griddash="dash"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    chart_key = f"overview_chart_{interval}_{start:%Y%m%d}_{selection}_{agg}_{exclude_flagged}"
    chart = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points", key=chart_key)

    clicked = [point["customdata"] for point in chart.selection.points if point.get("customdata")]
    if clicked:
        show_flagged_readings(pd.Timestamp(clicked[0]), interval)
    elif points["n_flagged"].fillna(0).any():
        st.caption("Click a point marked ✕ to list its flagged readings.")


def format_severity(value):
    return "Zero spread" if value is None else f"{value:+.2f}"


def show_flagged_readings(start, interval):
    page = api_client.get(
        "/api/flagged-readings",
        **selection,
        start=start.isoformat(),
        end=period_end(start, interval).isoformat(),
        limit=FLAG_PAGE_LIMIT,
    )
    st.subheader(f"Flagged Readings in {period_label(start, interval)}")
    if page["total"] == 0:
        st.info("No flagged readings in this point.")
        return
    if page["total"] > FLAG_PAGE_LIMIT:
        st.caption(f"Showing the first {FLAG_PAGE_LIMIT} of {page['total']:,}. Zoom in to see the rest.")

    readings = page["items"]
    table = pd.DataFrame({
        "Time (UTC)": [pd.Timestamp(reading["time"]) for reading in readings],
        "Building": [reading["sitename"] for reading in readings],
        "Utility": [reading["utility"].title() for reading in readings],
        "Meter": [str(reading["meterid"]) for reading in readings],
        "Actual (kWh)": [reading["actual"] for reading in readings],
        "Predicted (kWh)": [reading["predicted"] for reading in readings],
        "Lower (kWh)": [reading["lower"] for reading in readings],
        "Upper (kWh)": [reading["upper"] for reading in readings],
        "Severity": [format_severity(reading["severity"]) for reading in readings],
        "Event": [reading["event_title"] for reading in readings],
        "Event Severity": [(reading["event_severity"] or "").title() for reading in readings],
    })
    number = st.column_config.NumberColumn(format="%.2f")
    selected = st.dataframe(
        table,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"flag_table_{start:%Y%m%d%H}_{interval}",
        column_config={
            "Time (UTC)": st.column_config.DatetimeColumn(format="MMM D, YYYY HH:mm"),
            "Actual (kWh)": number,
            "Predicted (kWh)": number,
            "Lower (kWh)": number,
            "Upper (kWh)": number,
        },
    )
    st.caption(
        "A reading is flagged when it is below Lower or above Upper. Severity is how far outside, in "
        "multiples of that side's range; \"Zero spread\" means training saw no variation there, so any "
        "difference is flagged."
    )

    rows = selected.selection.rows
    if not rows:
        st.caption("Select a row to open its event in the Anomaly Log.")
    elif st.button(f"Open event: {readings[rows[0]]['event_title']}"):
        st.session_state.selected_event_id = readings[rows[0]]["event_id"]
        st.switch_page("views/anomaly_log.py")


def fetch_events(start, end):
    return api_client.get(
        "/api/events", start=start.isoformat(), end=end.isoformat(), limit=500, **selection
    )["items"]


buildings = api_client.get("/api/buildings")
display_start = pd.Timestamp(api_client.get("/api/models")[0]["predicts_from"])

# ------------------------------------------------
# SIDEBAR FILTERS
# ------------------------------------------------

st.sidebar.header("Filters")

building_ids = {building["sitename"]: building["id"] for building in buildings}
building_options = ["All Buildings"] + sorted(building_ids)
keep_valid("overview_building", building_options)
selected_building = st.sidebar.selectbox("Building", building_options, key="overview_building")
building_id = building_ids.get(selected_building)

meters = [
    meter
    for building in buildings
    if building_id in (None, building["id"])
    for meter in building["meters"]
    if pd.Timestamp(meter["last_reading"]) >= display_start
]

first_year = display_start.year
last_year = max(pd.Timestamp(meter["last_reading"]).year for meter in meters)
year_options = ["All Years"] + [str(year) for year in range(first_year, last_year + 1)]

if st.session_state.nav_target_year is not None:
    if st.session_state.nav_target_year in year_options:
        st.session_state.selected_year = st.session_state.nav_target_year
    st.session_state.nav_target_year = None

if st.session_state.selected_year not in year_options:
    st.session_state.selected_year = "All Years"

selected_year = st.sidebar.selectbox(
    "Year", year_options, key="selected_year"
)

utility_options = ["All Utilities"] + sorted({meter["utility"] for meter in meters})
keep_valid("overview_utility", utility_options)
selected_utility = st.sidebar.selectbox("Utility Type", utility_options, key="overview_utility")
utility = None if selected_utility == "All Utilities" else selected_utility

meter_options = {"All Meters": None}

for meter in sorted(meters, key=lambda meter: (meter["utility"], meter["meterid"])):
    if utility in (None, meter["utility"]):
        meter_options[f"{meter['utility']} - {meter['meterid']}"] = meter["meterid"]

keep_valid("overview_meter", list(meter_options))
selected_label = st.sidebar.selectbox("Meter", list(meter_options), key="overview_meter")
meter_id = meter_options[selected_label]

selection = {"building_id": building_id, "utility": utility, "meter_id": meter_id}

aggregation_label = st.sidebar.selectbox(
    "Aggregation", list(AGGREGATIONS.keys()), key="overview_aggregation"
)

agg = AGGREGATIONS[aggregation_label]

exclude_flagged = st.sidebar.checkbox(
    "Exclude Flagged Readings",
    key="overview_exclude_flagged",
    help="Leaves flagged readings out of the chart and summary figures. Some meters report glitches "
    "around a billion kWh that swamp combined totals. Alerts are still listed.",
)

show_predictions = st.sidebar.checkbox(
    "Display Prediction Overlay",
    key="overview_show_predictions",
    help="Display predicted usage values alongside actual readings.",
)

# Add title and building

display_column = f"{aggregation_label} Usage (kWh)"

header_col1, header_col2 = st.columns([1, 5])

with header_col1:
    st.markdown(
        '<div id="building-subheader-anchor" style="scroll-margin-top: 3.5rem;"></div>',
        unsafe_allow_html=True,
    )
    st.subheader(selected_building)

with header_col2:
    st.title("Energy Usage Dashboard")

# ------------------------------------------------
# MONTHLY / YEARLY DATA
# ------------------------------------------------

if selected_year == "All Years":
    period_range = (display_start, pd.Timestamp(year=last_year + 1, month=1, day=1))
    period_interval = "year"
else:
    year = int(selected_year)
    period_range = (
        max(display_start, pd.Timestamp(year=year, month=1, day=1)),
        pd.Timestamp(year=year + 1, month=1, day=1),
    )
    period_interval = "month"

period_points, period_summary = fetch_points(*period_range, period_interval)

if period_points.empty:
    st.error("No data available.")
    st.stop()

# ------------------------------------------------
# NAVIGATION
# ------------------------------------------------
st.sidebar.header("Navigation")

if st.sidebar.button(
    "← Previous Zoom",
    disabled=st.session_state.last_zoomed_view is None,
    help="Returns to the last day selected using a zoom button.",
):
    if st.session_state.last_zoomed_view:

        st.session_state.nav_target_year = st.session_state.last_zoomed_view[
            "selected_year"
        ]

        st.session_state.nav_target_month = st.session_state.last_zoomed_view[
            "selected_month_label"
        ]

        st.session_state.nav_target_day = st.session_state.last_zoomed_view[
            "selected_day"
        ]

        st.session_state.scroll_to_top = True

        st.rerun()

month_labels = [] if selected_year == "All Years" else period_points["time"].dt.strftime("%b %Y").tolist()
month_options = ["Monthly Summary"] + month_labels

if st.session_state.nav_target_month is not None:
    if st.session_state.nav_target_month in month_labels:
        st.session_state.selected_month_label = st.session_state.nav_target_month
    st.session_state.nav_target_month = None

if (
    selected_year == "All Years"
    or st.session_state.selected_month_label not in month_options
):
    st.session_state.selected_month_label = "Monthly Summary"

selected_month_label = st.sidebar.selectbox(
    "Month",
    month_options,
    key="selected_month_label",
    disabled=(selected_year == "All Years"),
)

# =================================================
# MONTHLY VIEW
# =================================================

if selected_month_label == "Monthly Summary":

    display_kpis(period_summary)

    st.subheader(f"{aggregation_label} Energy Usage" f" ({selected_utility})")

    unit = "Year" if selected_year == "All Years" else "Month"

    period_events = fetch_events(*period_range)

    show_chart(
        period_points,
        period_interval,
        period_events,
        *period_range,
        f"{aggregation_label} Usage by {unit} (kWh)",
    )

    display_event_table(period_events, allow_zoom=True)

# =================================================
# DAILY / HOURLY DRILLDOWN
# =================================================

else:

    month_start = pd.Timestamp(datetime.strptime(selected_month_label, "%b %Y"))
    month_range = (max(display_start, month_start), month_start + pd.offsets.MonthBegin(1))

    daily_points, month_summary = fetch_points(*month_range, "day")

    available_days = daily_points["time"].dt.day.tolist()
    day_options = ["Daily Summary"] + [str(day) for day in available_days]

    if st.session_state.nav_target_day is not None:
        if st.session_state.nav_target_day in day_options:
            st.session_state.selected_day = st.session_state.nav_target_day
        st.session_state.nav_target_day = None

    if st.session_state.selected_day not in day_options:
        st.session_state.selected_day = "Daily Summary"

    selected_day = st.sidebar.selectbox(
        "Day",
        day_options,
        key="selected_day",
    )

    # =============================================
    # DAILY VIEW
    # =============================================

    if selected_day == "Daily Summary":

        display_kpis(month_summary)

        st.subheader(
            f"{aggregation_label} Usage by Day - "
            f"{selected_month_label} "
            f"({selected_utility})"
        )

        month_events = fetch_events(*month_range)

        show_chart(
            daily_points,
            "day",
            month_events,
            *month_range,
            f"{aggregation_label} Usage by Day (kWh)",
        )

        display_event_table(month_events)

    # =============================================
    # HOURLY VIEW
    # =============================================

    else:

        day_start = month_start.replace(day=int(selected_day))
        day_range = (day_start, day_start + pd.Timedelta(days=1))

        hourly_points, day_summary = fetch_points(*day_range, "hour")

        display_kpis(day_summary)

        st.subheader(
            f"{aggregation_label} Usage - "
            f"{day_start:%B} {day_start.day}, {day_start.year} UTC "
            f"({selected_utility})"
        )

        day_events = fetch_events(*day_range)

        show_chart(
            hourly_points,
            "hour",
            day_events,
            *day_range,
            f"{aggregation_label} Usage (kWh)",
        )

        display_event_table(day_events)

if st.session_state.scroll_to_top:
    st.session_state.scroll_to_top = False
    st.iframe(
        """
        <script>
            const anchor = window.parent.document.getElementById('building-subheader-anchor');
            if (anchor) {
                anchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        </script>
        """,
    )
