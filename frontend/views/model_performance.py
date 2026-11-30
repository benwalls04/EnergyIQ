import pandas as pd
import streamlit as st

import api_client


def format_r2(value):
    return "n/a" if value is None else f"{value:.3f}"


def period_text(model):
    start = pd.Timestamp(model["evaluated_from"])
    if model["evaluated_until"] is None:
        return f"Evaluated from {start:%Y-%m-%d} (UTC), no end yet"
    last_day = pd.Timestamp(model["evaluated_until"]) - pd.Timedelta(days=1)
    return f"Evaluated on {start:%Y-%m-%d} to {last_day:%Y-%m-%d} (UTC)"


def metrics_table(groups, by_building):
    rows = []
    for group in groups:
        row = {"Building": group["sitename"]} if by_building else {}
        row.update({
            "Utility": group["utility"].title(),
            "MAE (kWh)": group["mae"],
            "RMSE (kWh)": group["rmse"],
            "R²": format_r2(group["r2"]),
            "Readings": group["n_readings"],
            "Flagged": group["n_flagged"],
        })
        rows.append(row)
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "MAE (kWh)": st.column_config.NumberColumn(format="%.2f"),
            "RMSE (kWh)": st.column_config.NumberColumn(format="%.2f"),
            "Readings": st.column_config.NumberColumn(format="localized"),
            "Flagged": st.column_config.NumberColumn(format="localized"),
        },
    )


def show_model(model):
    st.subheader(f"Model trained on data before {model['train_end']}")
    st.caption(period_text(model))

    if not model["groups"]:
        st.info("No readings in this model's period yet.")
        return

    overall = next(group for group in model["groups"] if group["utility"] is None)
    mae_col, rmse_col, r2_col = st.columns(3)
    mae_col.metric("MAE (kWh)", f"{overall['mae']:,.2f}")
    rmse_col.metric("RMSE (kWh)", f"{overall['rmse']:,.2f}")
    r2_col.metric("R²", format_r2(overall["r2"]))

    st.markdown("**Per utility**")
    metrics_table([g for g in model["groups"] if g["utility"] is not None and g["building_id"] is None], False)
    st.markdown("**Per building and utility**")
    metrics_table([g for g in model["groups"] if g["building_id"] is not None], True)


st.title("Model Performance")

with st.spinner("Scoring every model. The first load takes a few seconds..."):
    report = api_client.get("/api/models/performance")

st.caption(
    f"Each model is scored only on the period after its training data, which it never saw. "
    f"MAE, RMSE and R² leave out the largest {report['trim_pct']:g}% of errors in each group. "
    "Errors are in kWh but only comparable within a utility, because utilities differ greatly in scale."
)

for model in report["models"]:
    show_model(model)
