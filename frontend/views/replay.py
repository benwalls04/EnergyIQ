from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import api_client
from common import CHART_AREA_COLOR

WINDOW_DAYS = 14
SPEEDS = {"Slow": 2.0, "Normal": 1.0, "Fast": 0.5}
FLAG_COLOR = "#D62728"
METER_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]


def format_day(day):
    return f"{day:%b} {day.day}, {day:%Y}"


def fetch_day(building_id, utility, day):
    return api_client.get("/api/replay", building_id=building_id, utility=utility, start=f"{day}T00:00:00")


def reset():
    st.session_state.replay_position = st.session_state.replay_first_day
    st.session_state.replay_playing = False
    st.session_state.replay_jump = st.session_state.replay_first_day


def toggle_play():
    playing = not st.session_state.replay_playing
    if playing and st.session_state.get("replay_at_end"):
        st.session_state.replay_position = st.session_state.replay_first_day
    st.session_state.replay_playing = playing


def keep_option(key, options):
    if st.session_state.get(key, options[0]) not in options:
        st.session_state[key] = options[0]


def jump():
    st.session_state.replay_position = st.session_state.replay_jump


def build_chart(readings, window_start, window_end):
    figure = go.Figure()
    for i, (meterid, meter) in enumerate(readings.groupby("meterid")):
        color = METER_COLORS[i % len(METER_COLORS)]
        hover = (
            f"Meter {meterid}<br>%{{x|%b %d, %Y %H:%M}} UTC<br>"
            "Actual %{y:,.2f} kWh<br>Predicted %{customdata:,.2f} kWh"
        )
        figure.add_trace(go.Scattergl(
            x=meter["time"], y=meter["actual"], customdata=meter["predicted"], mode="lines",
            name=f"{meterid} actual", legendgroup=str(meterid), line={"color": color},
            hovertemplate=hover + "<extra></extra>",
        ))
        figure.add_trace(go.Scattergl(
            x=meter["time"], y=meter["predicted"], mode="lines",
            name=f"{meterid} predicted", legendgroup=str(meterid), line={"color": color, "dash": "dash"},
            hovertemplate=f"Meter {meterid}<br>%{{x|%b %d, %Y %H:%M}} UTC<br>Predicted %{{y:,.2f}} kWh<extra></extra>",
        ))
        flagged = meter[meter["is_anomalous"]]
        if len(flagged):
            figure.add_trace(go.Scattergl(
                x=flagged["time"], y=flagged["actual"], customdata=flagged["predicted"], mode="markers",
                name=f"{meterid} flagged", legendgroup=str(meterid),
                marker={"color": FLAG_COLOR, "symbol": "x", "size": 9},
                hovertemplate=hover + "<br><b>Flagged</b><extra></extra>",
            ))
    figure.update_layout(
        height=500, plot_bgcolor=CHART_AREA_COLOR, margin={"t": 20},
        xaxis={"title": "Time (UTC)", "range": [window_start, window_end]},
        yaxis={"title": "kWh"},
    )
    return figure


def draw_replay(building_id, utility, meterid):
    if st.session_state.replay_playing and not st.session_state.replay_full_run:
        current = fetch_day(building_id, utility, st.session_state.replay_position)
        if current["next_start"] is None:
            st.session_state.replay_playing = False
            st.rerun()
        st.session_state.replay_position = pd.Timestamp(current["next_start"]).date()
    st.session_state.replay_full_run = False

    position = st.session_state.replay_position
    first_day = st.session_state.replay_first_day
    days = [position - timedelta(days=offset) for offset in range(WINDOW_DAYS - 1, -1, -1)]
    fetched = [fetch_day(building_id, utility, day) for day in days if day >= first_day]
    st.session_state.replay_at_end = fetched[-1]["next_start"] is None

    readings = pd.DataFrame(
        [reading for day in fetched for reading in day["readings"]],
        columns=["time", "meterid", "actual", "predicted", "is_anomalous"],
    )
    readings["time"] = pd.to_datetime(readings["time"])
    if meterid is not None:
        readings = readings[readings["meterid"] == meterid]

    window_end = position + timedelta(days=1)
    st.plotly_chart(build_chart(readings, days[0], window_end), width="stretch")
    st.caption(f"{format_day(position)} (UTC) · {int(readings['is_anomalous'].sum())} flagged readings in view")
    if st.session_state.replay_at_end and not st.session_state.replay_playing:
        st.info(f"Replay finished at {position} (UTC).")


st.title("Replay")

first_day = pd.Timestamp(api_client.get("/api/models")[0]["predicts_from"]).date()
if "replay_position" not in st.session_state:
    st.session_state.replay_first_day = first_day
    reset()

buildings = {building["sitename"]: building for building in api_client.get("/api/buildings")}
picker_cols = st.columns(3)
building = buildings[picker_cols[0].selectbox("Building", sorted(buildings), key="replay_building", on_change=reset)]
utilities = sorted({meter["utility"] for meter in building["meters"]})
keep_option("replay_utility", utilities)
utility = picker_cols[1].selectbox(
    "Utility", utilities, key="replay_utility",
    format_func=str.title, on_change=reset,
)
meters = ["All meters"] + sorted(meter["meterid"] for meter in building["meters"] if meter["utility"] == utility)
keep_option("replay_meter", meters)
selected_meter = picker_cols[2].selectbox("Meter", meters, key="replay_meter", on_change=reset)
meterid = None if selected_meter == "All meters" else selected_meter

last_day = max(
    pd.Timestamp(meter["last_reading"]).date() for meter in building["meters"] if meter["utility"] == utility
)

control_cols = st.columns([1, 3, 2])
control_cols[0].button(
    "⏸ Pause" if st.session_state.replay_playing else "▶ Play", on_click=toggle_play, width="stretch",
)
speed = control_cols[1].select_slider("Speed", list(SPEEDS), value="Normal", key="replay_speed")
control_cols[2].date_input(
    "Jump to date (UTC)", key="replay_jump", min_value=first_day, max_value=last_day,
    on_change=jump, format="YYYY-MM-DD",
)

st.session_state.replay_full_run = True
run_every = SPEEDS[speed] if st.session_state.replay_playing else None
st.fragment(run_every=run_every)(draw_replay)(building["id"], utility, meterid)
