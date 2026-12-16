"""Restriction filtering and edge attributes."""
import re

import networkx as nx

# Assumed free-flow speeds (km/h) used only when OSM has no maxspeed. NOT measurements.
DEFAULT_SPEEDS = {"motorway": 80, "trunk": 60, "primary": 45, "secondary": 40, "tertiary": 35,
                  "unclassified": 25, "residential": 20, "living_street": 10, "service": 15}
BLOCKED = {"no", "private"}


def _first(value):
    return value[0] if isinstance(value, list) else value


def parse_maxspeed(value) -> float | None:
    """Parse an OSM maxspeed tag into km/h; lists use the lowest value."""
    values = value if isinstance(value, list) else [value]
    speeds = []
    for item in values:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(km/h|kmh|kph|mph)?\s*", str(item))
        if match and float(match[1]) > 0:
            speeds.append(float(match[1]) * (1.609344 if match[2] == "mph" else 1))
    return min(speeds) if speeds else None


def _allowed(data: dict) -> bool:
    highway = str(_first(data.get("highway", ""))).removesuffix("_link")
    if highway not in DEFAULT_SPEEDS:
        return False
    # The most specific access tag present wins.
    for key in ("motorcar", "motor_vehicle", "vehicle", "access"):
        if key in data:
            values = data[key] if isinstance(data[key], list) else [data[key]]
            return not all(v in BLOCKED for v in values)
    return True


def build_graph(graph: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Return a drivable copy with road_id, speed and travel-time attributes."""
    g = graph.copy()
    g.remove_edges_from([(u, v, k) for u, v, k, d in g.edges(keys=True, data=True) if not _allowed(d)])
    g.remove_nodes_from(list(nx.isolates(g)))
    for u, v, k, d in g.edges(keys=True, data=True):
        road_type = str(_first(d.get("highway")))
        speed = parse_maxspeed(d.get("maxspeed"))
        d["speed_source"] = "osm_maxspeed" if speed else "assumed_default"
        d["speed_kmh"] = speed or float(DEFAULT_SPEEDS[road_type.removesuffix("_link")])
        d["road_type"] = road_type
        d["length"] = float(d["length"])
        d["travel_time_s"] = d["length"] / (d["speed_kmh"] / 3.6)
        d["road_id"] = f"osm:{u}-{v}-{k}"
    return g
