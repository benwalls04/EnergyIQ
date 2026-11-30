import os

import requests
import streamlit as st

BASE_URL = os.environ.get("ENERGYIQ_API_URL", "http://127.0.0.1:8000")


@st.cache_data(show_spinner=False)
def fetch(path, params):
    response = requests.get(f"{BASE_URL}{path}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def get(path, **params):
    try:
        return fetch(path, params)
    except requests.ConnectionError:
        st.error(
            f"Can't reach the EnergyIQ API at {BASE_URL}. Start it from `backend/` with "
            "`uvicorn energyiq.api.main:app`, or set `ENERGYIQ_API_URL` to the address it runs on."
        )
        st.stop()
