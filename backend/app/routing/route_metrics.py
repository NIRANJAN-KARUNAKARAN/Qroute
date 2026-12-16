"""Distance, time and geometry for a path."""
from datetime import datetime, timezone

import networkx as nx

from ..exceptions import DataValidationError
from ..schemas.route import CandidateRoute, Geometry


def calculate_route_metrics(graph: nx.MultiDiGraph, edges: list[tuple], route_id: str = "route-1",
                            road_speeds_kmh: dict[str, float] | None = None,
                            speeds_source: str | None = None) -> CandidateRoute:
    """Metrics for consecutive (u, v, key) edges.

    road_speeds_kmh optionally overrides speeds per OSM road_id (e.g. predictions
    mapped by the caller) and requires speeds_source for provenance.
    """
    if not edges or any(a[1] != b[0] for a, b in zip(edges, edges[1:])):
        raise DataValidationError("edges must form a non-empty connected path")
    if road_speeds_kmh and not speeds_source:
        raise DataValidationError("speeds_source is required with road_speeds_kmh")
    length = seconds = assumed = covered = 0.0
    coords: list[list[float]] = []
    road_ids = []
    for u, v, k in edges:
        if not graph.has_edge(u, v, k):
            raise DataValidationError(f"edge not in graph: {(u, v, k)}")
        d = graph[u][v][k]
        road_ids.append(d["road_id"])
        length += d["length"]
        override = (road_speeds_kmh or {}).get(d["road_id"])
        if override is not None and override > 0:
            seconds += d["length"] / (override / 3.6)
            covered += d["length"]
        else:
            seconds += d["travel_time_s"]
            assumed += d["length"] if d["speed_source"] == "assumed_default" else 0
        ends = [(graph.nodes[u]["x"], graph.nodes[u]["y"]), (graph.nodes[v]["x"], graph.nodes[v]["y"])]
        line = list(d["geometry"].coords) if "geometry" in d else ends
        for x, y in line:
            if not coords or coords[-1] != [x, y]:
                coords.append([x, y])
    share = covered / length if length else 0.0
    source = "static_estimate_osm_speed_limits_and_defaults"
    if covered:
        source = f"{speeds_source} ({share:.0%} of distance), static estimate elsewhere"
    return CandidateRoute(
        route_id=route_id, node_ids=[edges[0][0]] + [e[1] for e in edges], road_ids=road_ids,
        geometry=Geometry(coordinates=coords), distance_km=length / 1000,
        estimated_travel_time_minutes=seconds / 60,
        estimated_average_speed_kmh=(length / seconds) * 3.6 if seconds else None,
        time_source=source, assumed_speed_distance_share=assumed / length if length else 0.0,
        data_source=graph.graph.get("data_source", "OpenStreetMap"),
        generated_at=datetime.now(timezone.utc).isoformat())
