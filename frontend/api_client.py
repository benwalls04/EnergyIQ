import os

import requests

BASE_URL = os.environ.get("ENERGYIQ_API_URL", "http://127.0.0.1:8000")


def get(path, **params):
    response = requests.get(f"{BASE_URL}{path}", params=params, timeout=60)
    response.raise_for_status()
    return response.json()
