"""Download (or read a local .osm extract of) real OpenStreetMap roads, with caching."""
import hashlib
import json
import logging
from pathlib import Path

import networkx as nx
import osmnx as ox

from ..config import Settings
from ..exceptions import DataValidationError, NetworkUnavailableError
from ..schemas.common import Coordinate
from .geocoding import validate_india
from .graph_builder import build_graph

log = logging.getLogger(__name__)
EXTRA_TAGS = ["maxspeed", "access", "motor_vehicle", "motorcar", "vehicle"]


def _bbox(points: list[Coordinate], margin_deg: float) -> tuple[float, float, float, float]:
    lats, lons = [p.lat for p in points], [p.lon for p in points]
    return (min(lons) - margin_deg, min(lats) - margin_deg, max(lons) + margin_deg, max(lats) + margin_deg)


def get_road_graph(place: str | None = None, points: list[Coordinate] | None = None,
                   osm_file: str | Path | None = None, margin_deg: float = 0.02,
                   refresh: bool = False, settings: Settings | None = None) -> nx.MultiDiGraph:
    """Return a routable directed graph from exactly one of place, points or osm_file."""
    if sum(x is not None for x in (place, points, osm_file)) != 1:
        raise DataValidationError("give exactly one of place, points or osm_file")
    settings = settings or Settings()
    ox.settings.useful_tags_way = list(dict.fromkeys(ox.settings.useful_tags_way + EXTRA_TAGS))
    ox.settings.cache_folder = settings.cache_dir / "http"

    if osm_file is not None:
        if not Path(osm_file).is_file():
            raise DataValidationError(f"OSM file not found: {osm_file}")
        graph = ox.graph_from_xml(osm_file, retain_all=True, simplify=True)
        source, fetched = f"OpenStreetMap extract {Path(osm_file).name}", None
    else:
        if points is not None:
            for p in points:
                validate_india(p)
        query = place if place is not None else _bbox(points, margin_deg)
        cached = settings.cache_dir / f"{hashlib.sha256(json.dumps(query).encode()).hexdigest()[:16]}.graphml"
        if cached.exists() and not refresh:
            return build_graph(ox.load_graphml(cached))
        try:
            if place is not None:
                graph = ox.graph_from_place(place, network_type="drive", retain_all=True)
            else:
                graph = ox.graph_from_bbox(query, network_type="drive", retain_all=True)
        except Exception as exc:  # network, rate limit or empty-area errors
            raise NetworkUnavailableError(f"could not obtain OSM data: {exc}") from exc
        source, fetched = "OpenStreetMap via Overpass API", ox.utils.ts()

    graph.graph["data_source"] = source
    graph.graph["fetched_at"] = fetched or ""
    if osm_file is None:
        settings.cache_dir.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(graph, cached)
    return build_graph(graph)
