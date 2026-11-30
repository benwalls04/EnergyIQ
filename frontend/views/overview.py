import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from pathlib import Path

import api_client
from common import (
    ACTUAL_COLOR,
    BACKGROUND_COLOR,
    CHART_AREA_COLOR,
    EVENT_MARKER_COLOR,
    PREDICTION_COLOR,
    WIDGET_DEFAULTS,
    keep_valid,
)

# DATA PROCESSING FLOW
# --------------------
# Hourly usage & predictions per building from the API
# ↓
# Events from the API
# ↓
# Filter by building, utility and meter (in the API)
# ↓
# Filter by year
# ↓
# Aggregate by Month / Day / Hour
# ↓
# Display charts and summary tables

# ----------------------------------------------------
# UTILITY FUNCTIONS
# ----------------------------------------------------

def trigger_scroll():
    st.session_state.scroll_to_top = True


def reset_all_filters():
    st.session_state.overview_building = "All Buildings"
    st.session_state.selected_year = "All Years"
    st.session_state.overview_utility = "All Utilities"
    st.session_state.overview_meter = "All Meters"
    st.session_state.overview_aggregation = "Average (Hourly)"
    st.session_state.overview_exclude_outliers = True
    st.session_state.overview_exclude_flagged = WIDGET_DEFAULTS["overview_exclude_flagged"]
    st.session_state.overview_show_predictions = False
    st.session_state.selected_month_label = "Monthly Summary"
    st.session_state.selected_day = "Daily Summary"
    st.session_state.nav_target_year = None
    st.session_state.nav_target_month = None
    st.session_state.nav_target_day = None
    st.session_state.scroll_to_top = False


def format_short(value):
    if value >= 1_000_000:
        return f"{value/1_000_000:.1f}M"
    elif value >= 1_000:
        return f"{value/1_000:.1f}k"
    else:
        return f"{value:.0f}"


def get_dynamic_bar_width(n_bars, has_predictions=False):
    if n_bars <= 2:
        base_width = 0.35
    elif n_bars <= 4:
        base_width = 0.55
    elif n_bars <= 8:
        base_width = 0.70
    else:
        base_width = 0.80

    return base_width / 2 if has_predictions else base_width


def plot_event_markers(ax, x, data, event_mask):
    label_y = data["Usage"].copy().astype(float)

    if not event_mask.any():
        return label_y

    y_max = ax.get_ylim()[1]
    heights = data.loc[event_mask, "Usage"]

    is_tall = heights >= (y_max * 0.12)

    marker_y = np.where(
        is_tall,
        heights - (y_max * 0.045),
        heights + (y_max * 0.045),
    )

    ax.scatter(
        x[event_mask],
        marker_y,
        marker="^",
        color=EVENT_MARKER_COLOR,
        edgecolor="black",
        s=200,
        zorder=10,
    )

    for xi, yi in zip(x[event_mask], marker_y):
        ax.text(
            xi,
            yi - (y_max * 0.008),
            "!",
            ha="center",
            va="center",
            color="black",
            fontsize=11,
            fontweight="bold",
            zorder=11,
        )

    short_alert_idx = data.index[event_mask][~is_tall]
    label_y.loc[short_alert_idx] = (
        data.loc[short_alert_idx, "Usage"] + (y_max * 0.085)
    )

    return label_y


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


def format_axis(value, pos):
    return f"{value:,.0f}"


formatter = FuncFormatter(format_axis)


def display_kpis(df, usage_col, visible_events):
    total_usage = df[usage_col].sum()
    avg_usage = df[usage_col].mean()
    max_usage = df[usage_col].max()
    reading_count = len(df)
    alert_count = len(
        visible_events.drop_duplicates(subset=["start_time", "title", "description"])
    )

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

    kpi1.metric("Total Usage (kWh)", f"{total_usage:,.0f}")
    kpi2.metric("Average Hourly Usage (kWh)", f"{avg_usage:,.2f}")
    kpi3.metric("Peak Reading (kWh)", f"{max_usage:,.2f}")
    kpi4.metric("Readings", f"{reading_count:,}")
    kpi5.metric("Alerts", f"{alert_count:,}")


def style_chart(ax, fig):
    fig.patch.set_facecolor(BACKGROUND_COLOR)
    ax.set_facecolor(CHART_AREA_COLOR)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.margins(y=0.15)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ----------------------------------------------------
# COLUMN DEFINITIONS
# ----------------------------------------------------

usage_col = "Total_Usage"
date_col = "readingtime"
pred_col = "Predicted_Usage"

# ----------------------------------------------------
# LOAD DATA FROM THE API
# ----------------------------------------------------

MAX_HOURLY_RANGE = pd.Timedelta(days=732)


def load_building_hours(building, utility, meter_id, exclude_flagged):
    meters = [
        meter
        for meter in building["meters"]
        if utility in (None, meter["utility"]) and meter_id in (None, meter["meterid"])
    ]

    if not meters:
        return None

    start = min(pd.Timestamp(meter["first_reading"]) for meter in meters).floor("h")
    end = max(pd.Timestamp(meter["last_reading"]) for meter in meters).floor("h") + pd.Timedelta(hours=1)

    usage_points = []
    predicted_points = []

    chunk_start = start

    while chunk_start < end:
        chunk_end = min(chunk_start + MAX_HOURLY_RANGE, end)
        params = {
            "building_id": building["id"],
            "utility": utility,
            "meter_id": meter_id,
            "exclude_flagged": exclude_flagged,
            "start": chunk_start.isoformat(),
            "end": chunk_end.isoformat(),
            "interval": "hour",
            "agg": "sum",
        }
        usage_points += api_client.get("/api/consumption", **params)["points"]
        predicted_points += api_client.get("/api/predictions", **params)["points"]
        chunk_start = chunk_end

    usage = pd.DataFrame(usage_points, columns=["time", "value"])
    predicted = pd.DataFrame(predicted_points, columns=["time", "predicted"])

    building_df = usage.merge(predicted, on="time", how="left").rename(
        columns={"time": date_col, "value": usage_col, "predicted": pred_col}
    )

    building_df[date_col] = pd.to_datetime(building_df[date_col])
    building_df[[usage_col, pred_col]] = building_df[[usage_col, pred_col]].astype(float)

    # Treat negative readings as zero
    building_df[usage_col] = building_df[usage_col].fillna(0).clip(lower=0)

    building_df.insert(0, "sitename", building["sitename"])

    return building_df


def load_data(selected_buildings, utility, meter_id, exclude_flagged):
    dataframes = [
        load_building_hours(building, utility, meter_id, exclude_flagged)
        for building in selected_buildings
    ]
    dataframes = [frame for frame in dataframes if frame is not None]

    if not dataframes:
        return pd.DataFrame(columns=["sitename", date_col, usage_col, pred_col])

    return pd.concat(dataframes, ignore_index=True)


def load_events(building_id, utility, meter_id):
    events = []

    while True:
        page = api_client.get(
            "/api/events",
            building_id=building_id,
            utility=utility,
            meter_id=meter_id,
            limit=500,
            offset=len(events),
        )
        events += page["items"]

        if len(events) >= page["total"]:
            break

    events_df = pd.DataFrame(events, columns=["title", "description", "start_time", "meterids"])
    events_df["start_time"] = pd.to_datetime(events_df["start_time"], errors="coerce")

    return events_df


buildings = api_client.get("/api/buildings")

# ------------------------------------------------
# SIDEBAR FILTERS
# ------------------------------------------------

st.sidebar.button(
    "🔄 Reset Filters",
    on_click=reset_all_filters,
    width="stretch",
    help="Resets all filters and navigation views back to their defaults",
)

st.sidebar.header("Filters")
site_name = "Multiple Buildings"

building_options = ["All Buildings"] + sorted(building["sitename"] for building in buildings)
keep_valid("overview_building", building_options)
selected_building = st.sidebar.selectbox(
    "Building", building_options, key="overview_building"
)

selected_buildings = [
    building
    for building in buildings
    if selected_building in ("All Buildings", building["sitename"])
]

building_id = None if selected_building == "All Buildings" else selected_buildings[0]["id"]

meters = [meter for building in selected_buildings for meter in building["meters"]]

years = sorted(
    {
        year
        for meter in meters
        for year in range(
            pd.Timestamp(meter["first_reading"]).year,
            pd.Timestamp(meter["last_reading"]).year + 1,
        )
    }
)
year_options = ["All Years"] + [str(y) for y in years]

if st.session_state.nav_target_year is not None:
    if st.session_state.nav_target_year in year_options:
        st.session_state.selected_year = st.session_state.nav_target_year
    st.session_state.nav_target_year = None

if st.session_state.selected_year not in year_options:
    st.session_state.selected_year = "All Years"

selected_year = st.sidebar.selectbox(
    "Year", year_options, key="selected_year"
)

if selected_year != "All Years":
    meters = [
        meter
        for meter in meters
        if pd.Timestamp(meter["first_reading"]).year <= int(selected_year)
        <= pd.Timestamp(meter["last_reading"]).year
    ]

utility_options = ["All Utilities"] + sorted({meter["utility"] for meter in meters})
keep_valid("overview_utility", utility_options)
selected_utility = st.sidebar.selectbox(
    "Utility Type", utility_options, key="overview_utility"
)

utility = None if selected_utility == "All Utilities" else selected_utility

if utility is not None:
    meters = [meter for meter in meters if meter["utility"] == utility]

meter_options = {"All Meters": None}

for meter in sorted(meters, key=lambda meter: meter["meterid"]):
    label = f"{meter['utility']} - {meter['meterid']}"
    meter_options[label] = meter["meterid"]

keep_valid("overview_meter", list(meter_options))

selected_label = st.sidebar.selectbox(
    "Meter", list(meter_options.keys()), key="overview_meter"
)

selected_meter = meter_options[selected_label]

# Map user-friendly names for sidebar

aggregation_options = {
    "Average (Hourly)": "mean",
    "Total": "sum",
    "Maximum": "max",
    "Minimum": "min",
}

aggregation_label = st.sidebar.selectbox(
    "Aggregation", list(aggregation_options.keys()), key="overview_aggregation"
)

agg_function = aggregation_options[aggregation_label]

exclude_outliers = st.sidebar.checkbox(
    "Exclude Extreme Outliers",
    key="overview_exclude_outliers",
    help="Removes unusually large readings that may be caused by bad meter data",
    on_change=trigger_scroll,
)

exclude_flagged = st.sidebar.checkbox(
    "Exclude Flagged Readings",
    key="overview_exclude_flagged",
    help="Leaves flagged readings out of the chart and summary figures. Some meters report glitches "
    "around a billion kWh that swamp combined totals. Alerts are still listed.",
    on_change=trigger_scroll,
)

show_predictions = st.sidebar.checkbox(
    "Display Prediction Overlay",
    key="overview_show_predictions",
    help="Display predicted usage values alongside actual readings",
    on_change=trigger_scroll,
)

df = load_data(selected_buildings, utility, selected_meter, exclude_flagged)

if selected_year != "All Years":
    df = df[df[date_col].dt.year == int(selected_year)]

events_df = load_events(building_id, utility, selected_meter)

meter_events = (
    events_df.explode("meterids")
    .rename(columns={"meterids": "meterid"})
    .fillna({"meterid": ""})
)

meter_events["event_date"] = meter_events["start_time"].dt.normalize()

# Add logo, title, and building

display_column = f"{aggregation_label} Usage (kWh)"

header_col1, header_col2 = st.columns([1, 5])

with header_col1:
    st.image(Path(__file__).resolve().parents[1] / "assets" / "Logo.png", width=120)
    st.markdown(
        '<div id="building-subheader-anchor" style="scroll-margin-top: 3.5rem;"></div>',
        unsafe_allow_html=True,
    )
    st.subheader(selected_building)

with header_col2:
    st.title("Energy Usage Dashboard")

outlier_count = 0

if exclude_outliers:

    upper_bound = df[usage_col].quantile(0.999)

    outlier_count = (df[usage_col] > upper_bound).sum()

    df = df[df[usage_col] <= upper_bound]

if outlier_count > 0:
    st.warning(
        f"⚠ {outlier_count:,} reading(s) above "
        f"{upper_bound:,.2f} kWh were excluded."
    )

if df.empty:
    st.error("No data available.")
    st.stop()

# ------------------------------------------------
# MONTHLY / YEARLY DATA
# ------------------------------------------------

if selected_year == "All Years":
    # Show data by year

    monthly_data = (
        df.assign(Year=df[date_col].dt.year)
        .groupby("Year", as_index=False)
        .agg(Usage=(usage_col, agg_function), Predicted=(pred_col, agg_function))
    )

    monthly_data["MonthLabel"] = monthly_data["Year"].astype(str)
    monthly_data["MonthDate"] = pd.to_datetime(
        monthly_data["Year"].astype(str) + "-01-01"
    )

else:
    # Show by month for selected year

    monthly_data = (
        df.assign(Month=df[date_col].dt.to_period("M"))
        .groupby("Month", as_index=False)
        .agg(Usage=(usage_col, agg_function), Predicted=(pred_col, agg_function))
    )

    monthly_data["MonthDate"] = monthly_data["Month"].dt.to_timestamp()

    monthly_data = monthly_data.sort_values("MonthDate").reset_index(drop=True)

    monthly_data["MonthLabel"] = monthly_data["MonthDate"].dt.strftime("%b %Y")

# ------------------------------------------------
# NAVIGATION
# ------------------------------------------------
st.sidebar.header("Navigation")

if st.sidebar.button(
    "← Previous Zoom",
    disabled=st.session_state.last_zoomed_view is None,
    help="Returns to the last day selected using a zoom button",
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

month_labels = monthly_data["MonthLabel"].tolist()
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

if selected_year == "All Years":
    event_periods = set(meter_events["start_time"].dt.year)

    event_mask = monthly_data["Year"].isin(event_periods)

else:
    event_periods = set(meter_events["start_time"].dt.to_period("M"))

    event_mask = monthly_data["Month"].isin(event_periods)

# =================================================
# MONTHLY VIEW
# =================================================

if selected_month_label == "Monthly Summary":

    if selected_year == "All Years":
        visible_events = meter_events[
            meter_events["start_time"].dt.year.isin(monthly_data["Year"])
        ]
    else:
        visible_months = set(monthly_data["Month"])
        visible_events = meter_events[
            meter_events["start_time"].dt.to_period("M").isin(visible_months)
        ]

    kpi_df = df.copy()
    kpi_label = "Current Selection"

    display_kpis(kpi_df, usage_col, visible_events)

    # ------------------------------------------------
    # Format Chart
    # ------------------------------------------------

    st.subheader(f"{aggregation_label} Energy Usage" f" ({selected_utility})")

    fig, ax = plt.subplots(figsize=(12, 5))
    style_chart(ax, fig)

    x = np.arange(len(monthly_data))

    # Determine if prediction data is visible in this view

    pred_mask = (
        monthly_data["Predicted"].notna()
        & (monthly_data["Predicted"] != 0)
        & (monthly_data["Predicted"] != monthly_data["Usage"])
    )

    has_preds = show_predictions and pred_mask.any()
    width = get_dynamic_bar_width(len(monthly_data), has_predictions=has_preds)

    actual_positions = np.where(show_predictions & pred_mask, x - width / 2, x)

    actual_bars = ax.bar(
        actual_positions,
        monthly_data["Usage"],
        width,
        color=ACTUAL_COLOR,
        label="Actual",
    )

    label_y = plot_event_markers(ax, actual_positions, monthly_data, event_mask)

    if show_predictions and pred_mask.any():
        predicted_bars = ax.bar(
            x[pred_mask] + width / 2,
            monthly_data.loc[pred_mask, "Predicted"],
            width,
            color=PREDICTION_COLOR,
            label="Predicted",
        )

        for bar in predicted_bars:
            height = bar.get_height()
            ax.annotate(
                format_short(height),
                (bar.get_x() + bar.get_width() / 2, height),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(monthly_data["MonthLabel"], rotation=45, ha="right")

    if len(x) <= 3:
        ax.set_xlim(-0.6, len(x) - 0.4)

    handles, labels = ax.get_legend_handles_labels()

    if event_mask.any():
        handles.append(
            Line2D(
                [],
                [],
                marker="^",
                markersize=10,
                markerfacecolor=EVENT_MARKER_COLOR,
                markeredgecolor="black",
                linestyle="None",
                label="Alert",
            )
        )
        labels.append("Alert")

    if handles:
        ax.legend(handles, labels)

    if selected_year == "All Years":
        ax.set_title(f"{aggregation_label} Usage by Year (kWh)")
    else:
        ax.set_title(f"{aggregation_label} Usage by Month (kWh)")

    if selected_year == "All Years":
        ax.set_xlabel("Year")
    else:
        ax.set_xlabel("Month")

    ax.set_ylabel(display_column)

    ax.yaxis.set_major_formatter(formatter)

    plt.xticks(rotation=45, ha="right")

    for i, bar in enumerate(actual_bars):
        height = bar.get_height()

        ax.annotate(
            format_short(height),
            (bar.get_x() + bar.get_width() / 2, label_y.iloc[i]),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()

    st.pyplot(fig)

    display_event_table(visible_events, allow_zoom=True)

# =================================================
# DAILY / HOURLY DRILLDOWN
# =================================================

else:

    selected_month_date = monthly_data.loc[
        monthly_data["MonthLabel"] == selected_month_label, "MonthDate"
    ].iloc[0]

    month_data = df[
        (df[date_col].dt.year == selected_month_date.year)
        & (df[date_col].dt.month == selected_month_date.month)
    ]

    daily_data = (
        month_data.assign(Day=month_data[date_col].dt.day)
        .groupby("Day", as_index=False)
        .agg(Usage=(usage_col, agg_function), Predicted=(pred_col, agg_function))
    )

    daily_data["EventDate"] = pd.to_datetime(
        {
            "year": selected_month_date.year,
            "month": selected_month_date.month,
            "day": daily_data["Day"],
        }
    )

    available_days = daily_data["Day"].sort_values().tolist()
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

    visible_dates = set(daily_data["EventDate"])

    visible_events = meter_events[meter_events["event_date"].isin(visible_dates)]

    # =============================================
    # DAILY VIEW
    # =============================================

    if selected_day == "Daily Summary":

        kpi_df = month_data.copy()
        kpi_label = selected_month_label

        display_kpis(kpi_df, usage_col, visible_events)

        # ------------------------------------------------
        # Format Chart
        # ------------------------------------------------

        st.subheader(
            f"{aggregation_label} Usage by Day - "
            f"{selected_month_label} "
            f"({selected_utility})"
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        style_chart(ax, fig)

        event_dates = set(meter_events["event_date"].dt.normalize())
        daily_data["EventDate"] = pd.to_datetime(daily_data["EventDate"]).dt.normalize()

        event_mask = daily_data["EventDate"].isin(event_dates)

        x = np.arange(len(daily_data))

        actual_bars = ax.bar(
            x,
            daily_data["Usage"],
            width=0.8,
            color=ACTUAL_COLOR,
            label="Actual",
        )

        label_y = plot_event_markers(ax, x, daily_data, event_mask)

        # Determine if prediction data is visible in this view

        pred_mask = (
            daily_data["Predicted"].notna()
            & (daily_data["Predicted"] != 0)
            & (daily_data["Predicted"] != daily_data["Usage"])
        )

        if show_predictions and pred_mask.any():
            ax.plot(
                x[pred_mask],
                daily_data.loc[pred_mask, "Predicted"],
                color=PREDICTION_COLOR,
                linewidth=3,
                marker="o",
                markersize=6,
                label="Predicted",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(daily_data["Day"])

        handles, labels = ax.get_legend_handles_labels()

        if event_mask.any():
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="^",
                    markersize=10,
                    markerfacecolor=EVENT_MARKER_COLOR,
                    markeredgecolor="black",
                    linestyle="None",
                    label="Alert",
                )
            )
            labels.append("Alert")

        if handles:
            ax.legend(handles, labels)

        ax.set_title(f"{aggregation_label} Usage by Day (kWh)")

        ax.set_xlabel("Day of Month")

        ax.set_ylabel(display_column)

        ax.yaxis.set_major_formatter(formatter)

        for i, bar in enumerate(actual_bars):
            height = bar.get_height()

            ax.annotate(
                format_short(height),
                (bar.get_x() + bar.get_width() / 2, label_y.iloc[i]),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        plt.tight_layout()

        st.pyplot(fig)

        display_event_table(visible_events)

    # =============================================
    # HOURLY VIEW
    # =============================================

    else:

        selected_day = int(selected_day)

        day_data = month_data[month_data[date_col].dt.day == selected_day]

        selected_date = pd.Timestamp(
            year=selected_month_date.year,
            month=selected_month_date.month,
            day=selected_day,
        )

        day_events = meter_events[
            meter_events["event_date"] == selected_date.normalize()
        ]

        # ------------------------------------------------
        # KPI Calculations (stats along the top)
        # ------------------------------------------------

        kpi_df = day_data.copy()

        display_kpis(kpi_df, usage_col, day_events)


        kpi_label = (
            f"{selected_month_date.strftime('%b')} "
            f"{selected_day}, "
            f"{selected_month_date.year}"
        )

        hourly_data = (
            day_data.assign(Hour=day_data[date_col].dt.hour)
            .groupby("Hour", as_index=False)
            .agg(Usage=(usage_col, agg_function), Predicted=(pred_col, agg_function))
        )

        # Ensure all 24 hours are displayed even if readings are missing

        all_hours = pd.DataFrame({"Hour": list(range(24))})

        hourly_data = all_hours.merge(hourly_data, on="Hour", how="left").fillna(0)

        event_hours = set(day_events["start_time"].dt.hour)
        event_mask = hourly_data["Hour"].isin(event_hours)

        # ------------------------------------------------
        # Format Chart
        # ------------------------------------------------

        st.subheader(
            f"{aggregation_label} Usage - "
            f"{selected_month_date.strftime('%B')} "
            f"{selected_day}, "
            f"{selected_month_date.year} "
            f" ({selected_utility})"
        )

        fig, ax = plt.subplots(figsize=(12, 5))
        style_chart(ax, fig)

        x = np.arange(len(hourly_data))

        actual_bars = ax.bar(
            x,
            hourly_data["Usage"],
            width=0.8,
            color=ACTUAL_COLOR,
            label="Actual",
        )

        label_y = plot_event_markers(ax, x, hourly_data, event_mask)

        # Determine if prediction data is visible in this view

        pred_mask = (
            hourly_data["Predicted"].notna()
            & (hourly_data["Predicted"] != 0)
            & (hourly_data["Predicted"] != hourly_data["Usage"])
        )

        if show_predictions and pred_mask.any():
            ax.plot(
                x[pred_mask],
                hourly_data.loc[pred_mask, "Predicted"],
                color=PREDICTION_COLOR,
                linewidth=3,
                marker="o",
                markersize=6,
                label="Predicted",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(hourly_data["Hour"])

        handles, labels = ax.get_legend_handles_labels()

        if event_mask.any():
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="^",
                    markersize=10,
                    markerfacecolor=EVENT_MARKER_COLOR,
                    markeredgecolor="black",
                    linestyle="None",
                    label="Alert",
                )
            )
            labels.append("Alert")

        if handles:
            ax.legend(handles, labels)

        ax.set_title(f"{aggregation_label} Usage (kWh)")

        ax.set_xlabel("Hour of Day")

        ax.set_ylabel(display_column)

        ax.yaxis.set_major_formatter(formatter)

        for i, bar in enumerate(actual_bars):
            height = bar.get_height()

            ax.annotate(
                format_short(height),
                (bar.get_x() + bar.get_width() / 2, label_y.iloc[i]),
                ha="center",
                va="bottom",
                fontsize=8,
            )

        plt.tight_layout()

        st.pyplot(fig)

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
