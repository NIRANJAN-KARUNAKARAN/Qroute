"""Pages must render without exceptions when the backend is unreachable (shows an error, not fake data)."""
import pathlib

import pytest
from streamlit.testing.v1 import AppTest

FRONT = pathlib.Path(__file__).resolve().parents[2] / "frontend"
PAGES = ["streamlit_app.py"] + [f"pages/{p.name}" for p in sorted((FRONT / "pages").glob("*.py"))]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_offline(page, monkeypatch):
    monkeypatch.setenv("QROUTE_BACKEND_URL", "http://127.0.0.1:9")
    import components.api_client as c
    monkeypatch.setattr(c, "BACKEND", "http://127.0.0.1:9")
    at = AppTest.from_file(str(FRONT / page), default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
