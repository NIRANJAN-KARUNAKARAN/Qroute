"""Module 7: monitoring decisions and re-routing."""
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import networkx as nx

from ..config import Settings
from ..exceptions import NoRouteError
from ..optimizer import ObjectiveData, optimize_routes
from ..optimizer.objectives import parse_road_id
from ..recommendation import recommend_route
from ..routing.route_generator import generate_candidate_routes
from ..routing.route_metrics import calculate_route_metrics
from ..schemas.common import Coordinate
from ..schemas.monitoring import Incident, MonitorDecision, RerouteConfig, RerouteEvent
from ..schemas.optimization import OptimizeOptions, OptimizationResult, Recommendation
from ..schemas.route import CandidateRoute
from .incident_service import apply_incidents

log = logging.getLogger(__name__)


@dataclass
class Session:
    """State of one planned trip (kept in memory by the API)."""

    session_id: str
    graph: nx.MultiDiGraph
    source: Coordinate
    destination: Coordinate
    k: int
    max_overlap: float
    options: OptimizeOptions
    config: RerouteConfig
    routes: list[CandidateRoute]
    optimization: OptimizationResult
    recommendation: Recommendation
    last_change_ts: float = field(default_factory=time.monotonic)
    fingerprint: tuple = ()
    log: list[RerouteEvent] = field(default_factory=list)
    response_times_ms: list[float] = field(default_factory=list)

    @property
    def current(self) -> CandidateRoute:
        return next(r for r in self.routes if r.route_id == self.recommendation.route_id)


def recalculate_route(session: Session, incidents: list[Incident], settings: Settings | None = None):
    """Apply incidents to a copy of the base graph, regenerate candidates, re-optimise, re-recommend."""
    g, _ = apply_incidents(session.graph, incidents)
    routes = generate_candidate_routes(g, session.source, session.destination, session.k, session.max_overlap,
                                       settings)
    opt = optimize_routes(routes, g, session.options, ObjectiveData.from_settings(settings))
    return g, routes, opt, recommend_route(routes, opt)


def _current_time(session: Session, g: nx.MultiDiGraph) -> tuple[float | None, bool]:
    """Re-evaluate the current route on the modified graph; (None, True) if a road is closed."""
    edges = [parse_road_id(r) for r in session.current.road_ids]
    if any(not g.has_edge(*e) for e in edges):
        return None, True
    return calculate_route_metrics(g, edges).estimated_travel_time_minutes, False


def monitor_route(session: Session, incidents: list[Incident], now: datetime | None = None,
                  force: bool = False, settings: Settings | None = None) -> MonitorDecision:
    """Decide whether the current route should change. Closures bypass the minimum interval."""
    t0 = time.perf_counter()
    now = now or datetime.now(timezone.utc)
    ids = sorted(i.incident_id for i in incidents)
    g, touched = apply_incidents(session.graph, incidents)
    current_edges = {parse_road_id(r) for r in session.current.road_ids}
    affected = [i.incident_id for i in incidents
                if any(e in current_edges for e in _edges_of(session.graph, i))]

    def done(action, reason, **kw) -> MonitorDecision:
        ms = (time.perf_counter() - t0) * 1000
        session.response_times_ms.append(ms)
        return MonitorDecision(session_id=session.session_id, checked_at=now.isoformat(), action=action,
                               reason=reason, affected_incident_ids=affected, response_time_ms=ms,
                               **{"current_route_blocked": False, "current_time_min": None, "best_time_min": None,
                                  "improvement_pct": None, **kw})

    if not force and not affected and tuple(ids) == session.fingerprint:
        return done("no_change", "No active incident affects the current route and nothing changed.")
    cur_time, blocked = _current_time(session, g)
    try:
        g2, routes, opt, rec = recalculate_route(session, incidents, settings)
    except NoRouteError as exc:
        session.fingerprint = tuple(ids)
        return done("no_route", f"No feasible route under current incidents: {exc}",
                    current_route_blocked=blocked, current_time_min=cur_time)
    new = next(r for r in routes if r.route_id == rec.route_id)
    new_time = new.estimated_travel_time_minutes
    improvement = None if cur_time is None else (cur_time - new_time) / cur_time * 100
    same_path = new.road_ids == session.current.road_ids
    interval_ok = (time.monotonic() - session.last_change_ts) >= session.config.min_interval_s
    common = dict(current_route_blocked=blocked, current_time_min=cur_time, best_time_min=new_time,
                  improvement_pct=improvement)

    if same_path and not force:
        session.fingerprint = tuple(ids)
        session.routes, session.optimization, session.recommendation = routes, opt, rec
        return done("no_change", "The recommended route is still the current route.", **common)
    if blocked:
        trigger, reason = "closure", "The current route uses a closed road."
    elif force:
        trigger, reason = "manual_request", "Re-routing was requested explicitly."
    elif improvement is not None and improvement >= session.config.min_improvement_pct:
        if not interval_ok:
            return done("throttled", f"Improvement {improvement:.1f}% qualifies but the minimum interval of "
                        f"{session.config.min_interval_s:.0f}s since the last route change has not passed.", **common)
        trigger = "improvement"
        reason = f"Estimated time improves {improvement:.1f}% (threshold {session.config.min_improvement_pct:.1f}%)."
    else:
        session.fingerprint = tuple(ids)
        shown = "n/a" if improvement is None else f"{improvement:.1f}%"
        return done("kept_below_threshold", f"Improvement {shown} is below the {session.config.min_improvement_pct:.1f}% "
                    "threshold; keeping the current route.", **common)

    ms = (time.perf_counter() - t0) * 1000
    event = RerouteEvent(at=now.isoformat(), trigger=trigger, reason=reason,
                         from_route_id=session.current.route_id, to_route_id=rec.route_id, old_time_min=cur_time,
                         new_time_min=new_time, improvement_pct=improvement, incident_ids=ids or [],
                         incident_origins=sorted({i.origin for i in incidents}), response_time_ms=ms)
    session.log.append(event)
    session.routes, session.optimization, session.recommendation = routes, opt, rec
    session.last_change_ts = time.monotonic()
    session.fingerprint = tuple(ids)
    log.info("re-routed session %s: %s", session.session_id, reason)
    return done("rerouted", reason, event=event, routes=routes, optimization=opt, recommendation=rec, **common)


def _edges_of(graph: nx.MultiDiGraph, inc: Incident):
    from .incident_service import affected_edges
    return affected_edges(graph, inc)
