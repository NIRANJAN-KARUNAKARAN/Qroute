"""HTTP client for the Q-Route backend. Returns (data, error); never raises."""
import os

import requests

BACKEND = os.getenv("QROUTE_BACKEND_URL", "http://127.0.0.1:8000")


def api(method: str, path: str, timeout: int = 300, **kw):
    try:
        r = requests.request(method, BACKEND + path, timeout=timeout, **kw)
    except requests.RequestException as exc:
        return None, f"Backend unreachable at {BACKEND} ({type(exc).__name__}). Start it first (see README)."
    if r.status_code == 204:
        return {}, None
    try:
        body = r.json()
    except ValueError:
        body = {"detail": r.text[:300]}
    if r.ok:
        return body, None
    return None, f"{r.status_code}: {body.get('detail', body)}"
