"""Part 2 tests. Graphs and cost matrices are TEST FIXTURES (code mechanics), not traffic or map data."""
import json
from datetime import datetime, timedelta, timezone

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import exceptions as exc
from app.api import state
from app.main import app
from app.monitoring import IncidentService, Session, apply_incidents, monitor_route, process_incident
from app.monitoring.providers import get_provider
from app.optimizer import ObjectiveData, evaluate_route_objectives, optimize_routes
from app.optimizer.baselines import run_nsga2, run_weighted_sum
from app.optimizer.benchmark import run_benchmark
from app.optimizer.engine import fitness_inputs, make_key_fn
from app.optimizer.pareto import crowding_distance, dominates, non_dominated_sort, pareto_ranks, tchebycheff
from app.optimizer.qiea import QIEAConfig, init_population, measure, rotate, run_qiea
from app.recommendation import recommend_route
from app.road_network.graph_builder import build_graph
from app.routing.route_generator import generate_candidate_routes
from app.schemas.common import Coordinate
from app.schemas.monitoring import IncidentInput, RerouteConfig
from app.schemas.optimization import OptimizeOptions

A, B = Coordinate(lat=28.600, lon=77.200), Coordinate(lat=28.600, lon=77.210)


def make_graph():
    """Three disjoint A->B paths: short/slow residential, long/fast primary, middle secondary."""
    g = nx.MultiDiGraph(crs="epsg:4326")
    nodes = {1: (77.200, 28.600), 6: (77.210, 28.600), 2: (77.205, 28.604), 3: (77.205, 28.600), 4: (77.203, 28.596),
             5: (77.207, 28.596)}
    for n, (x, y) in nodes.items():
        g.add_node(n, x=x, y=y)
    spec = [((1, 2), "residential", 300), ((2, 6), "residential", 300), ((1, 3), "primary", 500),
            ((3, 6), "primary", 500), ((1, 4), "secondary", 350), ((4, 5), "secondary", 350), ((5, 6), "secondary", 350)]
    for (u, v), hw, length in spec:
        g.add_edge(u, v, highway=hw, length=float(length), oneway=True)
    return build_graph(g)


@pytest.fixture
def routes_graph():
    g = make_graph()
    return generate_candidate_routes(g, A, B, k=3), g


# ---------- Pareto / fitness ----------
def test_pareto():
    c = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
    assert dominates(c[2], c[3]) and not dominates(c[0], c[1])
    assert non_dominated_sort(c)[0] == [0, 1, 2]
    assert pareto_ranks(c) == [0, 0, 0, 1]
    assert crowding_distance(c, [0, 1, 2])[2] < float("inf")
    t = tchebycheff(c, np.array([0.5, 0.5]))
    assert t[2] < t[0] and t[2] < t[1]


# ---------- Objectives ----------
def test_objective_normalisation_and_missing(routes_graph):
    routes, g = routes_graph
    assert len(routes) == 3
    ev = evaluate_route_objectives(routes, g)
    assert ev.active == ["time", "distance"]
    assert set(ev.excluded) == {"risk", "reliability", "emissions"}
    for n in ev.active:
        costs = [r.normalized_cost[n] for r in ev.routes]
        assert min(costs) == 0 and max(costs) == 1
    assert ev.routes[0].values["time"].kind == "estimated"
    assert ev.routes[0].values["risk"].kind == "unavailable"
    assert sum(ev.weights.values()) == pytest.approx(1)
    ev2 = evaluate_route_objectives(routes, g, weights={"time": 3, "distance": 1})
    assert ev2.weights["time"] == pytest.approx(0.75)


def test_objective_errors(routes_graph):
    routes, g = routes_graph
    with pytest.raises(exc.DataValidationError):
        evaluate_route_objectives(routes, g, objectives=["risk"])
    with pytest.raises(exc.DataValidationError):
        evaluate_route_objectives(routes, g, objectives=["bogus"])
    with pytest.raises(exc.DataValidationError):
        evaluate_route_objectives(routes, g, weights={"time": 0, "distance": 0})
    with pytest.raises(exc.DataValidationError):
        evaluate_route_objectives([], g)


def test_real_data_tables(routes_graph, tmp_path, monkeypatch):
    routes, g = routes_graph
    ids = {rid for r in routes for rid in r.road_ids}
    scores = tmp_path / "scores.json"
    scores.write_text(json.dumps({"risk": {i: 1.0 for i in ids}, "risk_source": "test table"}))
    curve = tmp_path / "curve.json"
    curve.write_text(json.dumps({"source": "test curve", "points": [[10, 300], [60, 150]]}))
    monkeypatch.setenv("QROUTE_ROAD_SCORES_FILE", str(scores))
    monkeypatch.setenv("QROUTE_EMISSION_CURVE_FILE", str(curve))
    data = ObjectiveData.from_settings()
    ev = evaluate_route_objectives(routes, g, data=data)
    assert set(ev.active) == {"time", "distance", "risk", "emissions"}
    assert "risk" in ev.non_discriminating  # identical values -> flagged, not hidden
    assert ev.routes[0].values["emissions"].kind == "estimated"
    scores.write_text(json.dumps({"risk": {"x": 1}}))  # missing provenance
    with pytest.raises(exc.DataValidationError):
        ObjectiveData.from_settings()


# ---------- QIEA ----------
def test_qiea_population_and_rotation():
    theta = init_population(5, 3)
    assert theta.shape == (5, 3)
    assert np.allclose(np.cos(theta) ** 2 + np.sin(theta) ** 2, 1)
    assert np.allclose(np.sin(theta) ** 2, 0.5)  # equal superposition
    bits = measure(theta[0], np.random.default_rng(0))
    assert set(bits) <= {0, 1}
    up = rotate(theta[0], np.array([0, 0, 0]), np.array([1, 1, 0]), 0.1)
    assert up[0] > theta[0][0] and up[2] < theta[0][2]            # toward best bits
    assert np.all(up > 0) and np.all(up < np.pi / 2)


def _costs(n=8, m=3, seed=7):
    return np.random.default_rng(seed).random((n, m))  # synthetic fixture only


def test_qiea_finds_optimum_and_is_reproducible():
    costs = _costs()
    w = np.full(3, 1 / 3)
    key_fn, ranks, tch = make_key_fn(costs, w)
    ids = [f"r{i}" for i in range(8)]
    opt = min(range(8), key=lambda i: key_fn(i))
    hits = 0
    for seed in range(20):
        res = run_qiea(ids, key_fn, costs, QIEAConfig(seed=seed))
        hits += res.best_route_id == ids[opt]
    assert hits >= 18
    a = run_qiea(ids, key_fn, costs, QIEAConfig(seed=5))
    b = run_qiea(ids, key_fn, costs, QIEAConfig(seed=5))
    assert a.model_dump(exclude={"elapsed_ms"}) == b.model_dump(exclude={"elapsed_ms"})
    assert a.stop_reason in {"max_generations", "amplitudes_converged", "no_improvement"}
    assert sum(a.final_probabilities.values()) == pytest.approx(1, abs=1e-4)
    best_keys = [h["best_pareto_rank"] * 10 + h["best_tchebycheff"] for h in a.history]
    assert best_keys == sorted(best_keys, reverse=True)  # elitism: never worse


def test_qiea_single_and_non_power_of_two():
    ids = ["only"]
    c = np.zeros((1, 2))
    r = run_qiea(ids, lambda i: (0.0, 0.0), c, QIEAConfig())
    assert r.best_route_id == "only" and r.stop_reason == "single_candidate"
    c3 = _costs(3, 2)
    k, _, _ = make_key_fn(c3, np.array([.5, .5]))
    r3 = run_qiea(["a", "b", "c"], k, c3, QIEAConfig(seed=1))
    assert r3.best_route_id in "abc"


def test_baselines_and_benchmark(routes_graph):
    routes, g = routes_graph
    ev = evaluate_route_objectives(routes, g)
    costs, w = fitness_inputs(ev)
    ids = [r.route_id for r in routes]
    ws = run_weighted_sum(ids, costs, w)
    assert set(ws.ranking) == set(ids)
    key_fn, _, _ = make_key_fn(costs, w)
    n1 = run_nsga2(ids, key_fn, costs, 10, 20, 3)
    n2 = run_nsga2(ids, key_fn, costs, 10, 20, 3)
    assert n1.ranking == n2.ranking and n1.evaluations == 200
    bench = run_benchmark(ev, list(range(5)), 10, 20)
    assert {a.name for a in bench.algorithms} == {"qiea", "nsga2", "weighted_sum"}
    assert bench.exhaustive_optimum_route_id in ids


# ---------- Recommendation ----------
def test_recommendation(routes_graph):
    routes, g = routes_graph
    opt = optimize_routes(routes, g, OptimizeOptions(seed=1))
    rec = recommend_route(routes, opt)
    assert rec.route_id == opt.qiea.best_route_id
    assert len(rec.tradeoffs) == 2 and len(rec.ranking) == 3
    assert all("time" in r.values and r.values["time"].kind == "estimated" for r in rec.ranking)
    assert any("not live" in c.lower() or "no live traffic" in c.lower() for c in rec.caveats)
    assert any("NOT used" in line for line in rec.explanation)  # excluded objectives disclosed
    fast = recommend_route(routes, optimize_routes(routes, g, OptimizeOptions(weights={"time": 1, "distance": 0})))
    assert fast.route_id == min(routes, key=lambda r: r.estimated_travel_time_minutes).route_id
    short = recommend_route(routes, optimize_routes(routes, g, OptimizeOptions(weights={"time": 0, "distance": 1})))
    assert short.route_id == min(routes, key=lambda r: r.distance_km).route_id


# ---------- Incidents and monitoring ----------
def mk_session(cfg=None):
    g = make_graph()
    routes = generate_candidate_routes(g, A, B, k=3)
    opt = optimize_routes(routes, g, OptimizeOptions(weights={"time": 1, "distance": 0}))
    return Session("s1", g, A, B, 3, 0.8, OptimizeOptions(weights={"time": 1, "distance": 0}),
                   cfg or RerouteConfig(min_improvement_pct=10, min_interval_s=0), routes, opt,
                   recommend_route(routes, opt))


def closure_on(session):
    return IncidentInput(kind="closure", road_ids=[session.current.road_ids[0]])


def test_incident_validation_and_labelling():
    with pytest.raises(ValueError):
        IncidentInput(kind="closure")
    with pytest.raises(ValueError):
        IncidentInput(kind="congestion", road_ids=["osm:1-2-0"])
    svc = IncidentService()
    s = mk_session()
    inc = process_incident(svc, closure_on(s), s.graph)
    assert inc.origin == "manual_test" and "MANUAL TEST" in inc.source
    with pytest.raises(exc.DataValidationError):
        process_incident(svc, IncidentInput(kind="closure", road_ids=["osm:99-98-0"]), s.graph)
    assert not get_provider().status().available


def test_apply_incidents_geographic():
    s = mk_session()
    inc = process_incident(IncidentService(), IncidentInput(
        kind="congestion", location=Coordinate(lat=28.600, lon=77.205), radius_m=30, speed_kmh=5), s.graph)
    g2, touched = apply_incidents(s.graph, [inc])
    assert touched[inc.incident_id] >= 1
    slowed = [d for *_, d in g2.edges(keys=True, data=True) if d.get("incident_speed")]
    assert slowed and all(d["travel_time_s"] > 0 for d in slowed)
    assert g2.number_of_edges() == s.graph.number_of_edges()


def test_unaffected_incident_no_change():
    s = mk_session()
    other = next(r for r in s.routes if r.route_id != s.current.route_id)
    svc = IncidentService()
    svc.add(process_incident(IncidentService(), IncidentInput(kind="closure", road_ids=[other.road_ids[0]]), s.graph))
    d = monitor_route(s, svc.active())
    assert d.action in ("no_change", "kept_below_threshold") and not d.current_route_blocked
    assert not s.log


def test_closure_reroutes_even_with_interval():
    s = mk_session(RerouteConfig(min_improvement_pct=50, min_interval_s=10_000))
    old = s.current.route_id, list(s.current.road_ids)
    svc = IncidentService()
    process_incident(svc, closure_on(s), s.graph)
    d = monitor_route(s, svc.active())
    assert d.action == "rerouted" and d.current_route_blocked and d.event.trigger == "closure"
    assert d.event.incident_origins == ["manual_test"] and d.response_time_ms >= 0
    assert s.current.road_ids != old[1] and len(s.log) == 1


def test_improvement_threshold_and_interval():
    # heavy congestion on the current (fastest) route -> a clear improvement exists
    s = mk_session(RerouteConfig(min_improvement_pct=10, min_interval_s=0))
    svc = IncidentService()
    process_incident(svc, IncidentInput(kind="congestion", road_ids=s.current.road_ids, speed_kmh=3), s.graph)
    d = monitor_route(s, svc.active())
    assert d.action == "rerouted" and d.event.trigger == "improvement" and d.improvement_pct >= 10
    # throttled by min interval
    s = mk_session(RerouteConfig(min_improvement_pct=10, min_interval_s=10_000))
    svc = IncidentService()
    process_incident(svc, IncidentInput(kind="congestion", road_ids=s.current.road_ids, speed_kmh=3), s.graph)
    assert monitor_route(s, svc.active()).action == "throttled" and not s.log
    # below threshold: mild slow-down, huge threshold
    s = mk_session(RerouteConfig(min_improvement_pct=99, min_interval_s=0))
    svc = IncidentService()
    process_incident(svc, IncidentInput(kind="congestion", road_ids=s.current.road_ids, speed_kmh=15), s.graph)
    assert monitor_route(s, svc.active()).action == "kept_below_threshold"


def test_expired_incident_ignored():
    svc = IncidentService()
    s = mk_session()
    process_incident(svc, IncidentInput(kind="closure", road_ids=s.current.road_ids[:1],
                                        expires_at=datetime.now(timezone.utc) - timedelta(minutes=1)), s.graph)
    assert svc.active() == []


def test_no_route_when_everything_closed():
    s = mk_session()
    svc = IncidentService()
    process_incident(svc, IncidentInput(kind="closure", road_ids=[r for rt in s.routes for r in rt.road_ids[:1]]),
                     s.graph)
    assert monitor_route(s, svc.active()).action == "no_route"


# ---------- API ----------
@pytest.fixture
def client(tmp_path, monkeypatch):
    for n in ("RAW", "PROCESSED", "MODEL", "CACHE", "EVAL"):
        monkeypatch.setenv(f"QROUTE_{n}_DIR", str(tmp_path / n.lower()))
    for v in ("QROUTE_ROAD_SCORES_FILE", "QROUTE_EMISSION_CURVE_FILE", "QROUTE_TRAFFIC_PROVIDER"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr("app.api.routes.get_road_graph", lambda **kw: make_graph())
    state.reset()
    return TestClient(app)


BODY = {"source": {"lat": 28.6, "lon": 77.2}, "destination": {"lat": 28.6, "lon": 77.21}, "k": 3}


def test_api_flow(client):
    st = client.get("/system/status").json()
    assert st["live_traffic"] is False and st["provider"]["available"] is False
    assert client.get("/analytics").json()["benchmark"] is None          # "Not evaluated yet"
    r = client.post("/routes/optimize", json=BODY)
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(data["routes"]) == 3 and data["recommendation"]["route_id"] == data["optimization"]["qiea"]["best_route_id"]
    assert data["routes"][0]["geometry"]["type"] == "LineString"
    sid = data["session_id"]
    rec = client.post("/routes/recommend", json={"session_id": sid, "weights": {"time": 1, "distance": 0}})
    assert rec.status_code == 200 and rec.json()["weights"]["time"] == 1
    cur = client.get(f"/monitoring/{sid}").json()["current_route_id"]
    road = next(x for x in client.post("/routes/optimize", json=BODY).json()["routes"] if x)["road_ids"][0]  # new session
    inc = client.post("/incidents", json={"kind": "closure", "road_ids": [road], "session_id": sid})
    assert inc.status_code == 201 and inc.json()["origin"] == "manual_test"
    assert client.post(f"/monitoring/{sid}/check").json()["live_data"] is False
    assert client.post(f"/reroute/{sid}").status_code == 200
    assert cur
    b = client.post("/optimizer/benchmark", json={"session_id": sid, "n_seeds": 5})
    assert b.status_code == 200
    an = client.get("/analytics").json()
    assert an["benchmark"]["algorithms"] and an["optimization_runs"] and an["reroute_response_ms"]["count"] >= 2
    assert client.delete(f"/incidents/{inc.json()['incident_id']}").status_code == 204


def test_api_validation(client):
    assert client.post("/routes/optimize", json={}).status_code == 422
    assert client.post("/routes/optimize", json={**BODY, "options": {"weights": {"time": -1}}}).status_code == 422
    assert client.post("/routes/optimize", json={**BODY, "options": {"objectives": ["nope"]}}).status_code == 422
    assert client.post("/routes/optimize", json={**BODY, "source": {"lat": 28.0, "lon": 150}}).status_code == 422
    assert client.post("/routes/recommend", json={"session_id": "nope"}).status_code == 404
    assert client.post("/incidents", json={"kind": "closure"}).status_code == 422
    assert client.post("/incidents", json={"kind": "closure", "road_ids": ["osm:1-2-0"], "session_id": "x"}).status_code == 404
    assert client.post("/monitoring/nope/check").status_code == 404
    assert client.get("/predictions/info").json() == {"model": None, "datasets": [], "available": False}
    far = {**BODY, "source": {"lat": 20.0, "lon": 75.0}}
    assert client.post("/routes/optimize", json=far).status_code == 422   # too far from any road (Part 1 snapping)


# ---------- Map inputs ----------
def test_map_geometry(routes_graph):
    from components.map.route_map import build_route_map, latlon
    routes, _ = routes_graph
    dumped = [r.model_dump() for r in routes]
    pts = latlon(dumped[0]["geometry"])
    assert pts[0] == [28.6, 77.2]                       # [lat, lon], swapped from GeoJSON [lon, lat]
    m = build_route_map(dumped, routes[0].route_id, {"lat": 28.6, "lon": 77.2}, {"lat": 28.6, "lon": 77.21})
    html = m.get_root().render()
    assert html.count("L.polyline") == 3 and "openstreetmap.org/copyright" in html and "tile.openstreetmap.org" in html
    assert "fitBounds" in html
