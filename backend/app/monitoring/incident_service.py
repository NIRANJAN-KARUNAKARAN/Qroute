"""Incident storage, edge matching and graph modification."""
import logging
import threading
from datetime import datetime, timezone

import networkx as nx
import numpy as np

from ..exceptions import DataValidationError
from ..schemas.monitoring import Incident, IncidentInput
from .providers import TrafficProvider
from ..optimizer.objectives import parse_road_id

log = logging.getLogger(__name__)


def _haversine(lat1, lon1, lat2, lon2):
    a = (np.sin(np.radians(lat2 - lat1) / 2) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 12_742_000 * np.arcsin(np.sqrt(a))


def affected_edges(graph: nx.MultiDiGraph, inc: Incident) -> set[tuple[int, int, int]]:
    """Edges named by road_ids, or having a geometry vertex within radius_m of the location."""
    out = set()
    for rid in inc.road_ids:
        u, v, k = parse_road_id(rid)
        if graph.has_edge(u, v, k):
            out.add((u, v, k))
    if inc.location and inc.radius_m:
        lat, lon = inc.location.lat, inc.location.lon
        node_d = {n: float(_haversine(lat, lon, d["y"], d["x"])) for n, d in graph.nodes(data=True)}
        for u, v, k, d in graph.edges(keys=True, data=True):
            if min(node_d[u], node_d[v]) > inc.radius_m + d["length"]:
                continue
            pts = list(d["geometry"].coords) if "geometry" in d else [
                (graph.nodes[u]["x"], graph.nodes[u]["y"]), (graph.nodes[v]["x"], graph.nodes[v]["y"])]
            if any(_haversine(lat, lon, y, x) <= inc.radius_m for x, y in pts):
                out.add((u, v, k))
    return out


def apply_incidents(graph: nx.MultiDiGraph, incidents: list[Incident]) -> tuple[nx.MultiDiGraph, dict[str, int]]:
    """Copy of the graph with closures removed and reported speeds applied. Returns (graph, edges per incident)."""
    g = graph.copy()
    touched = {}
    for inc in incidents:
        edges = affected_edges(g, inc)
        touched[inc.incident_id] = len(edges)
        for u, v, k in edges:
            if inc.kind == "closure":
                g.remove_edge(u, v, k)
                continue
            d = g[u][v][k]
            if inc.speed_kmh < d.get("incident_speed", float("inf")):
                d["incident_speed"] = inc.speed_kmh
                d["speed_kmh"] = inc.speed_kmh
                d["travel_time_s"] = d["length"] / (inc.speed_kmh / 3.6)
                d["speed_source"] = f"incident:{inc.origin}:{inc.incident_id}"
    return g, touched


class IncidentService:
    """Thread-safe in-memory incident store (process lifetime)."""

    def __init__(self) -> None:
        self._items: dict[str, Incident] = {}
        self._lock = threading.Lock()
        self.last_update: str | None = None

    def add(self, inc: Incident) -> Incident:
        with self._lock:
            self._items[inc.incident_id] = inc
            self.last_update = datetime.now(timezone.utc).isoformat()
        return inc

    def remove(self, incident_id: str) -> bool:
        with self._lock:
            found = self._items.pop(incident_id, None) is not None
            if found:
                self.last_update = datetime.now(timezone.utc).isoformat()
            return found

    def active(self, now: datetime | None = None) -> list[Incident]:
        now = now or datetime.now(timezone.utc)
        with self._lock:
            return [i for i in self._items.values() if i.active_at(now)]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


def process_incident(service: IncidentService, data: IncidentInput, graph: nx.MultiDiGraph | None = None) -> Incident:
    """Validate and register a MANUAL TEST incident (always labelled as such)."""
    inc = Incident(**data.model_dump())
    if graph is not None and not affected_edges(graph, inc):
        raise DataValidationError("incident matches no road in the session's road graph")
    if inc.expires_at is not None and inc.expires_at.tzinfo is None:
        inc.expires_at = inc.expires_at.replace(tzinfo=timezone.utc)
    return service.add(inc)


def poll_provider(service: IncidentService, provider: TrafficProvider) -> int:
    """Pull genuine incidents from a configured provider; returns the number added."""
    status = provider.status()
    if not status.available:
        return 0
    added = 0
    for inc in provider.fetch_incidents():
        if inc.origin != "live_provider":
            log.warning("provider %s returned a non-live incident; ignored", provider.name)
            continue
        service.add(inc)
        added += 1
    return added
