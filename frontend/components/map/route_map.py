"""Leaflet maps (Folium) on OpenStreetMap tiles. Geometry comes only from Part 1 routes."""
import folium

OSM_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_ATTR = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
PALETTE = ["#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#17becf", "#7f7f7f", "#bcbd22", "#e377c2"]
RECOMMENDED = "#d62728"
INDIA_CENTER, INDIA_ZOOM = (22.5, 79.0), 5


def base_map(center=INDIA_CENTER, zoom=INDIA_ZOOM) -> folium.Map:
    """Interactive OSM map (pan/zoom)."""
    m = folium.Map(location=list(center), zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer(tiles=OSM_TILES, attr=OSM_ATTR, name="OpenStreetMap", max_zoom=19).add_to(m)
    return m


def latlon(geometry: dict) -> list[list[float]]:
    """GeoJSON [lon, lat] -> Leaflet [lat, lon]."""
    return [[lat, lon] for lon, lat in geometry["coordinates"]]


def add_point(m: folium.Map, point: dict, label: str, color: str) -> None:
    folium.Marker([point["lat"], point["lon"]], tooltip=label, icon=folium.Icon(color=color)).add_to(m)


def build_route_map(routes: list[dict], recommended_id: str | None, source: dict | None, destination: dict | None,
                    incidents: list[dict] | None = None) -> folium.Map:
    """One polyline per route (recommended highlighted), endpoint markers, incident circles; fitted to routes."""
    m = base_map()
    pts = []
    ordered = sorted(routes, key=lambda r: r["route_id"] == recommended_id)  # draw recommended last (on top)
    for i, r in enumerate(ordered):
        line = latlon(r["geometry"])
        pts += line
        rec = r["route_id"] == recommended_id
        tip = (f'{r["route_id"]}{" (recommended)" if rec else ""}: {r["distance_km"]:.2f} km, '
               f'{r["estimated_travel_time_minutes"]:.1f} min (estimate)')
        folium.PolyLine(line, color=RECOMMENDED if rec else PALETTE[i % len(PALETTE)], weight=8 if rec else 4,
                        opacity=0.95 if rec else 0.7, dash_array=None if rec else "8 6", tooltip=tip).add_to(m)
    if source:
        add_point(m, source, "Source", "green")
    if destination:
        add_point(m, destination, "Destination", "red")
    for inc in incidents or []:
        if inc.get("location") and inc.get("radius_m"):
            folium.Circle([inc["location"]["lat"], inc["location"]["lon"]], radius=inc["radius_m"], color="black",
                          fill=True, fill_opacity=0.15,
                          tooltip=f'{inc["kind"]} - {inc["source"]}').add_to(m)
    if pts:
        m.fit_bounds([[min(p[0] for p in pts), min(p[1] for p in pts)], [max(p[0] for p in pts), max(p[1] for p in pts)]])
    return m
