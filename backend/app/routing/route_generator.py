"""Snapping and alternative routes (Yen on small graphs, edge penalty on large ones)."""
from itertools import islice

import networkx as nx
import numpy as np

from ..config import Settings
from ..exceptions import DataValidationError, InvalidCoordinateError, NoRouteError
from ..schemas.common import Coordinate
from ..schemas.route import CandidateRoute
from .route_metrics import calculate_route_metrics

YEN_MAX_NODES = 2000


def snap(graph: nx.MultiDiGraph, point: Coordinate, max_m: float) -> int:
    """Nearest graph node by haversine distance, within max_m."""
    if graph.number_of_nodes() == 0:
        raise NoRouteError("road graph is empty")
    nodes = list(graph.nodes)
    lat = np.radians([graph.nodes[n]["y"] for n in nodes])
    lon = np.radians([graph.nodes[n]["x"] for n in nodes])
    p_lat, p_lon = np.radians(point.lat), np.radians(point.lon)
    a = np.sin((lat - p_lat) / 2) ** 2 + np.cos(lat) * np.cos(p_lat) * np.sin((lon - p_lon) / 2) ** 2
    dist = 12_742_000 * np.arcsin(np.sqrt(a))
    i = int(dist.argmin())
    if dist[i] > max_m:
        raise InvalidCoordinateError(f"nearest road node is {dist[i]:.0f} m away (limit {max_m:.0f} m)")
    return nodes[i]


def _fastest_edges(graph: nx.MultiDiGraph) -> nx.DiGraph:
    simple = nx.DiGraph()
    for u, v, k, d in graph.edges(keys=True, data=True):
        if u != v and (not simple.has_edge(u, v) or d["travel_time_s"] < simple[u][v]["weight"]):
            simple.add_edge(u, v, weight=d["travel_time_s"], key=k, length=d["length"])
    return simple


def _overlap(a: list, b: list, g: nx.DiGraph) -> float:
    shared = set(a) & set(b)
    total = sum(g[u][v]["length"] for u, v in a)
    return sum(g[u][v]["length"] for u, v in shared) / total if total else 1.0


def _yen(g: nx.DiGraph, s: int, t: int, limit: int):
    yield from islice(nx.shortest_simple_paths(g, s, t, weight="weight"), limit)


def _penalty(g: nx.DiGraph, s: int, t: int, limit: int):
    g = g.copy()
    for _ in range(limit):
        path = nx.dijkstra_path(g, s, t, weight="weight")
        yield path
        for u, v in zip(path, path[1:]):
            g[u][v]["weight"] *= 1.4


def generate_candidate_routes(graph: nx.MultiDiGraph, source: Coordinate, destination: Coordinate,
                              k: int = 3, max_overlap: float = 0.8,
                              settings: Settings | None = None) -> list[CandidateRoute]:
    """Up to k distinct routes, fastest first. May return fewer than k."""
    if not 1 <= k <= 10 or not 0 <= max_overlap <= 1:
        raise DataValidationError("k must be 1-10 and max_overlap 0-1")
    max_m = (settings or Settings()).max_snap_m
    s, t = snap(graph, source, max_m), snap(graph, destination, max_m)
    if s == t:
        raise NoRouteError("source and destination snap to the same road node")
    g = _fastest_edges(graph)
    search = _yen if g.number_of_nodes() <= YEN_MAX_NODES else _penalty
    chosen: list[list[tuple]] = []
    try:
        for path in search(g, s, t, k * 15):
            pairs = list(zip(path, path[1:]))
            if all(_overlap(pairs, other, g) <= max_overlap and pairs != other for other in chosen):
                chosen.append(pairs)
            if len(chosen) == k:
                break
    except (nx.NetworkXNoPath, nx.NodeNotFound) as exc:
        raise NoRouteError("no directed route between the points (one-way or disconnected roads)") from exc
    if not chosen:
        raise NoRouteError("no feasible route found")
    routes = [calculate_route_metrics(graph, [(u, v, g[u][v]["key"]) for u, v in pairs]) for pairs in chosen]
    routes.sort(key=lambda r: r.estimated_travel_time_minutes)
    for i, route in enumerate(routes, 1):
        route.route_id = f"route-{i}"
    return routes
