"""Route optimisation, recommendation, geocoding and prediction-info endpoints."""
import json
import logging
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..config import Settings
from ..exceptions import InvalidCoordinateError
from ..monitoring import Session
from ..optimizer import ObjectiveData, optimize_routes
from ..recommendation import recommend_route
from ..road_network.geocoding import geocode, validate_india
from ..road_network.osm_loader import get_road_graph
from ..routing.route_generator import generate_candidate_routes
from ..schemas.common import Coordinate
from ..schemas.monitoring import OptimizeRequest, OptimizeResponse
from ..schemas.optimization import OptimizeOptions, Recommendation, utc_now
from . import state

log = logging.getLogger(__name__)
router = APIRouter(tags=["routes"])
NOTICE = ("Travel times are static estimates from OpenStreetMap speed tags and assumed road-class speeds. "
          "They are not measured or live traffic.")


@router.post("/routes/optimize", response_model=OptimizeResponse)
def optimize_endpoint(req: OptimizeRequest) -> OptimizeResponse:
    """Geocode, load the OSM graph, generate candidates (Part 1), optimise (QIEA) and recommend."""
    settings = Settings()
    source = req.source or geocode(req.source_place)
    destination = req.destination or geocode(req.destination_place)
    graph = get_road_graph(points=[source, destination], settings=settings)
    routes = generate_candidate_routes(graph, source, destination, req.k, req.max_overlap, settings)
    opt = optimize_routes(routes, graph, req.options, ObjectiveData.from_settings(settings))
    rec = recommend_route(routes, opt)
    session = Session(session_id=state.new_session_id(), graph=graph, source=source, destination=destination,
                      k=req.k, max_overlap=req.max_overlap, options=req.options, config=req.rerouting,
                      routes=routes, optimization=opt, recommendation=rec)
    state.put_session(session, settings.max_sessions)
    state.runs.append({"at": utc_now(), "session_id": session.session_id, "requested_routes": req.k,
                       "returned_routes": len(routes), "optimization_ms": opt.elapsed_ms,
                       "qiea_ms": opt.qiea.elapsed_ms, "route_times_min": {r.route_id: r.estimated_travel_time_minutes
                                                                           for r in routes},
                       "route_distances_km": {r.route_id: r.distance_km for r in routes}})
    return OptimizeResponse(session_id=session.session_id, source=source, destination=destination, routes=routes,
                            optimization=opt, recommendation=rec, data_notice=NOTICE, generated_at=utc_now())


class RecommendRequest(BaseModel):
    session_id: str
    weights: dict[str, float] | None = Field(None, description="new preferences; None keeps the current ones")
    objectives: list[str] | None = None
    seed: int | None = None


@router.post("/routes/recommend", response_model=Recommendation)
def recommend_endpoint(req: RecommendRequest) -> Recommendation:
    """Re-run the optimizer on a session's stored candidates with new preferences."""
    session = state.get_session(req.session_id)
    if session is None:
        raise HTTPException(404, "unknown session_id")
    o = session.options
    options = OptimizeOptions(objectives=req.objectives or o.objectives, weights=req.weights,
                              seed=o.seed if req.seed is None else req.seed, population=o.population,
                              generations=o.generations)
    opt = optimize_routes(session.routes, session.graph, options,
                          ObjectiveData.from_settings())
    rec = recommend_route(session.routes, opt)
    session.options, session.optimization, session.recommendation = options, opt, rec
    return rec


@router.get("/geocode", response_model=Coordinate)
def geocode_endpoint(q: str = Query(min_length=2, max_length=200)) -> Coordinate:
    """Resolve an Indian place name (Nominatim via OSMnx)."""
    return geocode(q)


@router.get("/geocode/validate", response_model=Coordinate)
def validate_endpoint(lat: float, lon: float) -> Coordinate:
    try:
        return validate_india(Coordinate(lat=lat, lon=lon))
    except ValueError as exc:
        raise InvalidCoordinateError(str(exc)) from exc


@router.get("/predictions/info")
def prediction_info(version: str | None = None) -> dict:
    """Model metadata (from metadata.json, no pickle loading) and processed datasets available."""
    s = Settings()
    meta = None
    latest = s.model_dir / "LATEST"
    if latest.is_file() or version:
        v = Path(version).name if version else latest.read_text(encoding="utf-8").strip()
        f = s.model_dir / v / "metadata.json"
        if f.is_file():
            meta = json.loads(f.read_text(encoding="utf-8"))
    datasets = []
    if s.processed_dir.is_dir():
        for csv in sorted(s.processed_dir.glob("*.csv")):
            rep = csv.with_suffix(".report.json")
            r = json.loads(rep.read_text(encoding="utf-8")) if rep.is_file() else {}
            datasets.append({"file": csv.name, "rows": r.get("rows_out"), "roads": r.get("roads"),
                             "time_range_utc": r.get("time_range_utc"), "data_source": r.get("data_source"),
                             "unavailable_fields": r.get("unavailable_fields")})
    return {"model": meta, "datasets": datasets, "available": meta is not None}
