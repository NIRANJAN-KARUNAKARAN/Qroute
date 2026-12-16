"""Objective extraction (with provenance), missing-value handling and normalisation.

Defaults (configurable, NOT specified by the project presentation): time, distance, risk,
reliability, emissions. An objective is used only if EVERY candidate has a value for it.
Nothing is invented: risk/reliability need Part 1 values or a user-supplied road table;
emissions need a user-supplied speed->g CO2/km curve.
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

from ..config import Settings
from ..exceptions import DataValidationError
from ..schemas.optimization import (DIRECTIONS, OBJECTIVE_NAMES, UNITS, ObjectiveEvaluation, ObjectiveValue,
                                    RouteObjectives)
from ..schemas.route import CandidateRoute

log = logging.getLogger(__name__)


@dataclass
class ObjectiveData:
    """Optional real data sources for objectives Part 1 cannot supply."""

    emission_speeds: np.ndarray | None = None
    emission_g_per_km: np.ndarray | None = None
    emission_source: str = ""
    risk: dict[str, float] = field(default_factory=dict)
    risk_source: str = ""
    reliability: dict[str, float] = field(default_factory=dict)
    reliability_source: str = ""

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "ObjectiveData":
        s = settings or Settings()
        data = cls()
        try:
            if s.emission_curve_file:
                raw = json.loads(Path(s.emission_curve_file).read_text(encoding="utf-8"))
                pts = sorted((float(a), float(b)) for a, b in raw["points"])
                if len(pts) < 2 or any(sp <= 0 or g <= 0 for sp, g in pts) or not raw.get("source"):
                    raise ValueError("need >=2 positive points and a 'source' description")
                data.emission_speeds, data.emission_g_per_km = (np.array(c) for c in zip(*pts))
                data.emission_source = f"user-supplied emission curve: {raw['source']}"
            if s.road_scores_file:
                raw = json.loads(Path(s.road_scores_file).read_text(encoding="utf-8"))
                for name in ("risk", "reliability"):
                    table = {str(k): float(v) for k, v in raw.get(name, {}).items()}
                    if table and (min(table.values()) < 0 or not raw.get(f"{name}_source")):
                        raise ValueError(f"{name}: values must be >= 0 and '{name}_source' is required")
                    setattr(data, name, table)
                    setattr(data, f"{name}_source", f"user-supplied road table: {raw.get(f'{name}_source', '')}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DataValidationError(f"invalid objective data file: {exc}") from exc
        return data


def parse_road_id(road_id: str) -> tuple[int, int, int]:
    """'osm:u-v-key' -> (u, v, key)."""
    try:
        u, v, k = road_id.split(":", 1)[1].split("-")
        return int(u), int(v), int(k)
    except (IndexError, ValueError) as exc:
        raise DataValidationError(f"unrecognised road_id: {road_id!r}") from exc


def _table_mean(graph: nx.MultiDiGraph, route: CandidateRoute, table: dict[str, float]) -> float | None:
    """Length-weighted mean of a per-road table; None unless every edge is covered."""
    total = acc = 0.0
    for rid in route.road_ids:
        u, v, k = parse_road_id(rid)
        length = graph[u][v][k]["length"]
        if rid not in table:
            return None
        total += length
        acc += length * table[rid]
    return acc / total if total else None


def _emissions(graph: nx.MultiDiGraph, route: CandidateRoute, data: ObjectiveData) -> float:
    total = 0.0
    for rid in route.road_ids:
        u, v, k = parse_road_id(rid)
        d = graph[u][v][k]
        total += d["length"] / 1000 * float(np.interp(d["speed_kmh"], data.emission_speeds, data.emission_g_per_km))
    return total


def _raw_values(route: CandidateRoute, graph: nx.MultiDiGraph, data: ObjectiveData) -> dict[str, ObjectiveValue]:
    def val(name, value, kind, source):
        return ObjectiveValue(value=None if value is None else float(value), unit=UNITS[name], kind=kind, source=source)

    static = route.time_source.startswith("static_estimate")
    out = {
        "time": val("time", route.estimated_travel_time_minutes, "estimated" if static else "predicted",
                    route.time_source),
        "distance": val("distance", route.distance_km, "measured", "OpenStreetMap edge lengths"),
    }
    risk = route.risk_score
    if risk is not None:
        out["risk"] = val("risk", risk, "user_supplied", "risk_score provided with the route")
    elif data.risk:
        r = _table_mean(graph, route, data.risk)
        out["risk"] = val("risk", r, "user_supplied" if r is not None else "unavailable",
                          data.risk_source if r is not None else "risk table does not cover every road of this route")
    else:
        out["risk"] = val("risk", None, "unavailable", "no real risk data provided")
    rel = (route.reliability or {}).get("score")
    if rel is not None:
        out["reliability"] = val("reliability", rel, "user_supplied", "reliability provided with the route")
    elif data.reliability:
        r = _table_mean(graph, route, data.reliability)
        out["reliability"] = val("reliability", r, "user_supplied" if r is not None else "unavailable",
                                 data.reliability_source if r is not None else "reliability table does not cover every road")
    else:
        out["reliability"] = val("reliability", None, "unavailable", "no real reliability data provided")
    if data.emission_speeds is not None:
        out["emissions"] = val("emissions", _emissions(graph, route, data), "estimated", data.emission_source)
    else:
        out["emissions"] = val("emissions", None, "unavailable", "no emission curve configured")
    return out


def evaluate_route_objectives(routes: list[CandidateRoute], graph: nx.MultiDiGraph,
                              objectives: list[str] | None = None, weights: dict[str, float] | None = None,
                              data: ObjectiveData | None = None) -> ObjectiveEvaluation:
    """Raw values with provenance, then min-max normalised costs (0 best, 1 worst) per objective."""
    if not routes:
        raise DataValidationError("no routes to evaluate")
    data = data or ObjectiveData()
    requested = list(dict.fromkeys(objectives or OBJECTIVE_NAMES))
    bad = [n for n in requested if n not in OBJECTIVE_NAMES]
    if bad:
        raise DataValidationError(f"unknown objectives: {bad}")
    raw = [_raw_values(r, graph, data) for r in routes]
    active, excluded = [], {}
    for name in requested:
        missing = [rv[name] for rv in raw if rv[name].value is None]
        if missing:
            excluded[name] = missing[0].source
        else:
            active.append(name)
    if not active:
        raise DataValidationError(f"no requested objective has complete data: {excluded}")
    w = {n: float((weights or {}).get(n, 0.0 if weights else 1.0)) for n in active}
    if weights and not any(n in weights for n in active):
        raise DataValidationError("weights given for none of the active objectives")
    if any(v < 0 for v in w.values()) or sum(w.values()) <= 0:
        raise DataValidationError("weights must be non-negative with a positive sum over active objectives")
    total = sum(w.values())
    w = {n: v / total for n, v in w.items()}

    cost = {r.route_id: {} for r in routes}
    flat = []
    for name in active:
        arr = np.array([rv[name].value for rv in raw])
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo <= 1e-9 * max(1.0, abs(hi)):
            flat.append(name)
            norm = np.zeros(len(arr))
        else:
            norm = (arr - lo) / (hi - lo) if DIRECTIONS[name] == "min" else (hi - arr) / (hi - lo)
        for r, c in zip(routes, norm):
            cost[r.route_id][name] = float(c)
    return ObjectiveEvaluation(
        routes=[RouteObjectives(route_id=r.route_id, values=rv, normalized_cost=cost[r.route_id])
                for r, rv in zip(routes, raw)],
        active=active, excluded=excluded, non_discriminating=flat, weights=w,
        directions={n: DIRECTIONS[n] for n in active})
