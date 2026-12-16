"""Code-mechanics tests.

The tiny frames and graphs below are TEST FIXTURES, not traffic or map data.
They are written only to temporary directories.
"""
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import exceptions as exc
from app.config import Settings
from app.data.preprocessing import clean_frame, preprocess_traffic_data
from app.main import app
from app.prediction.evaluation import chronological_split
from app.prediction.features import make_features, to_grid
from app.road_network.geocoding import validate_india
from app.road_network.graph_builder import build_graph, parse_maxspeed
from app.road_network.osm_loader import get_road_graph
from app.routing.route_generator import generate_candidate_routes
from app.schemas.common import Coordinate, ImportConfig
from app.services import predict_traffic, train_traffic_model

CFG = ImportConfig(data_source="unit-test fixture", speed_unit="mph")


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for name in ("RAW", "PROCESSED", "MODEL", "CACHE"):
        monkeypatch.setenv(f"QROUTE_{name}_DIR", str(tmp_path / name.lower()))
    return Settings()


def test_cleaning():
    df = pd.DataFrame({"road_id": ["a", "a", "a", " ", "a"],
                       "timestamp": ["2024-01-01 05:30", "2024-01-01 05:30", "bad", "2024-01-01", "2024-01-01 06:00"],
                       "average_speed": ["10", "10", "5", "5", "-3"]})
    out, report = clean_frame(df, CFG)
    assert len(out) == 1
    assert out.timestamp.iloc[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert out.average_speed.iloc[0] == pytest.approx(16.09344)
    assert report["exact_duplicates_removed"] == 1
    assert "vehicle_count" in report["unavailable_fields"]


def test_missing_columns():
    with pytest.raises(exc.DataValidationError):
        clean_frame(pd.DataFrame({"road_id": ["a"]}), CFG)


def test_no_leakage():
    times = pd.date_range("2024-01-01", periods=100, freq="30min", tz="UTC")
    df = pd.DataFrame({"road_id": "a", "timestamp": times, "average_speed": np.arange(100.0)})
    rows = make_features(to_grid(df, "average_speed", 30), "average_speed", 30, 120, [])
    assert rows.y.iloc[10] - rows.current.iloc[10] == 4
    assert rows.lag_1.iloc[10] < rows.current.iloc[10]
    train, val, test = chronological_split(rows, times[60], times[80])
    assert train.target_time.max() < val.origin.min()
    assert val.target_time.max() < test.origin.min()


def _write(tmp_path, days):
    n = days * 48
    path = tmp_path / "fixture.csv"
    pd.DataFrame({"road_id": "a", "timestamp": pd.date_range("2024-01-01", periods=n, freq="30min"),
                  "average_speed": 20 + 5 * np.sin(np.arange(n) * 2 * np.pi / 48)}).to_csv(path, index=False)
    return path


def test_train_predict(tmp_path, settings):
    cfg = ImportConfig(data_source="unit-test fixture")
    report = preprocess_traffic_data(_write(tmp_path, 14), cfg, settings)
    meta = train_traffic_model(report["processed_path"], settings=settings, n_estimators=10)
    assert meta["horizons_minutes"] == [30, 60, 90, 120]
    assert {"mae", "rmse"} <= set(meta["metrics"]["120"]["test"])
    preds = predict_traffic(report["processed_path"], settings=settings)
    assert [p.horizon_minutes for p in preds] == [30, 60, 90, 120]


def test_short_history(tmp_path, settings):
    report = preprocess_traffic_data(_write(tmp_path, 2), ImportConfig(data_source="fixture"), settings)
    with pytest.raises(exc.InsufficientDataError):
        train_traffic_model(report["processed_path"], settings=settings)


def _graph():
    g = nx.MultiDiGraph(crs="epsg:4326")
    for n, x, y in [(1, 77.0, 28.0), (2, 77.001, 28.001), (3, 77.001, 27.999), (4, 77.002, 28.0)]:
        g.add_node(n, x=x, y=y)
    for u, v in [(1, 2), (2, 4), (1, 3), (3, 4)]:
        g.add_edge(u, v, highway="residential", length=150.0)
    g.add_edge(1, 4, highway="primary", length=200.0, access="private")
    return build_graph(g)


A, B = Coordinate(lat=28.0, lon=77.0), Coordinate(lat=28.0, lon=77.002)


def test_routes_restrictions_and_oneway():
    routes = generate_candidate_routes(_graph(), A, B, k=3)
    assert len(routes) == 2
    assert all(1 in r.node_ids and len(r.road_ids) == 2 for r in routes)
    assert routes[0].distance_km == pytest.approx(0.3)
    assert routes[0].risk_score is None
    assert routes[0].geometry.coordinates[0] == [77.0, 28.0]
    with pytest.raises(exc.NoRouteError):
        generate_candidate_routes(_graph(), B, A)


def test_coordinates():
    with pytest.raises(exc.InvalidCoordinateError):
        validate_india(Coordinate(lat=77.0, lon=28.0))
    with pytest.raises(exc.InvalidCoordinateError):
        generate_candidate_routes(_graph(), Coordinate(lat=29.0, lon=77.0), B)


def test_maxspeed():
    assert parse_maxspeed(["40", "30"]) == 30
    assert parse_maxspeed("20 mph") == pytest.approx(32.19, abs=0.01)
    assert parse_maxspeed("signals") is None


def test_osm_xml_loading(tmp_path, settings):
    path = tmp_path / "fixture.osm"
    path.write_text("""<?xml version="1.0" encoding="UTF-8"?><osm version="0.6">
<node id="1" lat="28.0" lon="77.0"/><node id="2" lat="28.0" lon="77.001"/><node id="3" lat="28.0" lon="77.002"/>
<way id="9"><nd ref="1"/><nd ref="2"/><nd ref="3"/><tag k="highway" v="residential"/><tag k="oneway" v="yes"/></way>
</osm>""")
    g = get_road_graph(osm_file=path, settings=settings)
    assert generate_candidate_routes(g, A, B)[0].node_ids == [1, 3]
    with pytest.raises(exc.NoRouteError):
        generate_candidate_routes(g, B, A)


def test_api_unavailable_states(settings):
    client = TestClient(app)
    assert client.get("/health").json()["model_available"] is False
    assert client.get("/predictions", params={"history_file": "../x"}).status_code == 404
    assert client.post("/routes", json={}).status_code == 422


def test_download_is_cached_and_failures_are_graceful(settings, monkeypatch):
    import osmnx as ox

    raw = nx.MultiDiGraph(crs="epsg:4326")
    raw.add_node(1, x=77.0, y=28.0)
    raw.add_node(2, x=77.002, y=28.0)
    raw.add_edge(1, 2, highway="residential", length=200.0, oneway=True)
    monkeypatch.setattr(ox, "graph_from_bbox", lambda *a, **k: raw.copy())
    get_road_graph(points=[A, B], settings=settings)

    def offline(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(ox, "graph_from_bbox", offline)
    assert get_road_graph(points=[A, B], settings=settings).number_of_edges() == 1
    with pytest.raises(exc.NetworkUnavailableError):
        get_road_graph(points=[A, B], refresh=True, settings=settings)
