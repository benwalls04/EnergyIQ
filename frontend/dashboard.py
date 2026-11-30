from pathlib import Path

import streamlit as st

from common import init_session_state

st.set_page_config(page_title="Campus EnergyIQ", layout="wide")

init_session_state()

st.logo(Path(__file__).parent / "assets" / "Logo.png")

page = st.navigation(
    [
        st.Page("views/overview.py", title="Overview", default=True),
        st.Page("views/anomaly_log.py", title="Anomaly Log"),
        st.Page("views/model_performance.py", title="Model Performance"),
        st.Page("views/replay.py", title="Replay"),
    ]
)
if page.title != "Replay":
    for key in [key for key in st.session_state if key.startswith("replay_")]:
        del st.session_state[key]
page.run()
