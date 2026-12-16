# Integration contract: Part 1 → Part 2

Put `backend/` on `PYTHONPATH`, then `from app import services`. Dependencies: `backend/requirements.txt`.

## Functions (`app.services`)
| Call | Returns |
|---|---|
| `preprocess_traffic_data(path, ImportConfig, settings=None)` | quality report `dict` (`processed_path`, `rows_out`, `unavailable_fields`, ...) |
| `train_traffic_model(processed_path, target=None, settings=None, n_estimators=100)` | metadata `dict` (`version`, `target`, `horizons_minutes`, `metrics`) |
| `predict_traffic(history_path, road_ids=None, version=None, settings=None)` | `list[Prediction]` |
| `get_road_graph(place=None, points=None, osm_file=None, margin_deg=0.02, refresh=False, settings=None)` | `networkx.MultiDiGraph` (give exactly one of the first three) |
| `generate_candidate_routes(graph, source, destination, k=3, max_overlap=0.8, settings=None)` | `list[CandidateRoute]`, fastest first, possibly fewer than `k` |
| `calculate_route_metrics(graph, edges, route_id="route-1", road_speeds_kmh=None, speeds_source=None)` | `CandidateRoute`; `edges` is `[(u, v, key), ...]` |
| `find_routes(RouteRequest, settings=None)` | geocode + graph + routes |

`source` and `destination` are `app.schemas.common.Coordinate(lat, lon)`.

## Edge attributes (optimizer input)
`road_id` (`osm:u-v-key`), `length` (m), `travel_time_s`, `speed_kmh`, `speed_source`
(`osm_maxspeed` | `assumed_default`), `road_type`, `osmid`, `geometry` (when curved).
Nodes: `x` = lon, `y` = lat.

## CandidateRoute
`route_id` (unique within one response only), `node_ids`, `road_ids`, `geometry` (GeoJSON LineString, `[lon, lat]`),
`distance_km`, `estimated_travel_time_minutes`, `estimated_average_speed_kmh`, `risk_score` (null),
`reliability` (null), `time_source`, `assumed_speed_distance_share`, `data_source`,
`generated_at` (UTC), `attribution`.

## Prediction
`road_id`, `forecast_origin`, `target_time`, `horizon_minutes`, `target`, `value`.
Units: `average_speed` km/h, `travel_time` seconds, `congestion_level` the dataset's own labels.

## Applying predictions to routes
You must supply a **real** mapping from dataset road ids to OSM `road_id`s; Part 1 does no map matching.
Only speed predictions fit `road_speeds_kmh`:
```python
speeds = {osm_id: p.value for p in predictions if p.horizon_minutes == H
          and p.target == "average_speed" for osm_id in mapping.get(p.road_id, [])}
edges = [(u, v, int(rid.rsplit("-", 1)[1]))
         for u, v, rid in zip(route.node_ids, route.node_ids[1:], route.road_ids)]
updated = services.calculate_route_metrics(graph, edges, route.route_id, speeds, "<model version and horizon>")
```
Check `forecast_origin` against the current time before presenting a forecast as current.

## HTTP
| Endpoint | Input |
|---|---|
| `GET /health` | none; returns `status`, `model_available`, `live_traffic: false` |
| `POST /routes` | `RouteRequest` |
| `GET /predictions` | `history_file` (name inside `datasets/processed`), optional repeated `road_id` |

Request (placeholders):
```json
{"source": {"lat": "<float>", "lon": "<float>"}, "destination_place": "<place, city, India>", "k": 3, "max_overlap": 0.8}
```
Response:
```json
[{"route_id": "<str>", "node_ids": ["<int>"], "road_ids": ["osm:<u>-<v>-<key>"],
  "geometry": {"type": "LineString", "coordinates": [["<lon>", "<lat>"]]},
  "distance_km": "<float>", "estimated_travel_time_minutes": "<float>",
  "estimated_average_speed_kmh": "<float>", "risk_score": null, "reliability": null,
  "time_source": "<str>", "assumed_speed_distance_share": "<0..1>",
  "data_source": "<str>", "generated_at": "<ISO 8601>", "attribution": "<str>"}]
```

## Exceptions (`app.exceptions`, base `QRouteError`)
Error body: `{"error": "<class>", "detail": "<message>"}`. Schema errors use FastAPI's standard 422.

| Exception | HTTP | Meaning |
|---|---|---|
| `DataValidationError` | 422 | bad dataset or arguments |
| `InvalidCoordinateError` | 422 | outside India, or too far from a road |
| `NoRouteError` | 404 | disconnected, one-way, or same node |
| `ModelNotFoundError` | 503 | nothing trained: show "data unavailable" |
| `InsufficientDataError` | 503 | history too short or sparse |
| `NetworkUnavailableError` | 503 | Overpass/Nominatim failed |
