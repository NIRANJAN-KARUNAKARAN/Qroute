# Q-Route Part 2: integration guide

Part 2 sits on Part 1 (`INTEGRATION_CONTRACT.md`) without changing its functions. Part 1 edits: `config.py` gained
settings fields; `main.py` now includes the Part 2 routers. Single backend entry point: `backend/app/main.py`.

## Data flow
`RouteRequest` -> Part 1 `geocode` / `get_road_graph` / `generate_candidate_routes` -> `optimize_routes` (objectives ->
QIEA + baselines) -> `recommend_route` -> `OptimizeResponse`. Route IDs, geometry, metric names, `time_source`,
`data_source` are passed through unchanged.

## Python interfaces
| Call | Module |
|---|---|
| `optimize_routes(routes, graph, options=None, data=None) -> OptimizationResult` | `app.optimizer` |
| `evaluate_route_objectives(routes, graph, objectives=None, weights=None, data=None) -> ObjectiveEvaluation` | `app.optimizer` |
| `recommend_route(routes, optimization) -> Recommendation` | `app.recommendation` |
| `monitor_route(session, incidents, now=None, force=False) -> MonitorDecision` | `app.monitoring` |
| `process_incident(service, IncidentInput, graph=None) -> Incident` | `app.monitoring` |
| `recalculate_route(session, incidents) -> (graph, routes, optimization, recommendation)` | `app.monitoring` |

## HTTP (docs at `/docs`)
`GET /system/status` | `POST /routes/optimize` | `POST /routes/recommend` | `GET /geocode?q=` | `GET /predictions/info` |
`GET /predictions` (Part 1) | `POST/GET /incidents`, `DELETE /incidents/{id}` | `POST /monitoring/{sid}/check` |
`POST /reroute/{sid}` | `GET /monitoring/{sid}` | `POST /optimizer/benchmark` | `GET /analytics`.
Part 1 endpoints (`/health`, `/routes`, `/predictions`) are unchanged. Errors: `{"error","detail"}` as in Part 1.
Sessions and incidents live in memory (lost on restart; at most `QROUTE_MAX_SESSIONS` sessions).

## Objectives (defaults are configurable; the project presentation does not name them)
| name | direction | source |
|---|---|---|
| time | min | Part 1 `estimated_travel_time_minutes` (kind `estimated`, or `predicted` if Part 1 `time_source` is not a static estimate) |
| distance | min | Part 1 `distance_km` (`measured`: OSM edge lengths) |
| risk | min | Part 1 `risk_score`, or `risk` table below. Otherwise **unavailable** |
| reliability | max | Part 1 `reliability["score"]`, or `reliability` table. Otherwise **unavailable** |
| emissions | min | user-supplied speed->g CO2/km curve. Otherwise **unavailable** |

An objective is used only if every candidate has a value; excluded objectives and the reason are returned and shown.
No default risk, reliability or emission numbers are shipped, because none can be sourced legitimately here.

Optional data files (env vars in `.env.example`):
```json
// QROUTE_EMISSION_CURVE_FILE
{"source": "<publication/dataset>", "points": [[<speed_kmh>, <g_co2_per_km>], ...]}
// QROUTE_ROAD_SCORES_FILE  (keys are Part 1 road_ids "osm:u-v-key"; every edge of a route must be covered)
{"risk": {"<road_id>": <value>}, "risk_source": "<source>", "reliability": {...}, "reliability_source": "<source>"}
```
Emissions use each edge's `speed_kmh` (OSM limit, assumed default, or incident speed), not per-edge predictions.

## QIEA
Representation: a route index is a binary string of n = ceil(log2 N) Q-bits; Q-bit j is (alpha_j, beta_j) =
(cos t_j, sin t_j), alpha^2 + beta^2 = 1. A population of M Q-individuals starts at t = pi/4 (equal superposition).
Each generation:
1. **Measure**: bit j = 1 with probability beta_j^2 = sin^2 t_j. Index >= N is infeasible: re-measure (up to 10 tries, then repair by modulo).
2. **Evaluate** fitness key F(i) = (R(i), T(i)), lexicographic, lower is better.
   R = Pareto front number over normalised costs. T(i) = max_j(w_j c_ij) + 0.05 sum_j(w_j c_ij)
   (augmented Tchebycheff). c_ij in [0,1] is the min-max normalised cost (reliability inverted, 0 = best); w sums to 1.
   This is not a weighted sum: the Pareto rank dominates and Tchebycheff weighs the worst objective.
3. **Preserve**: each individual keeps its best measured bits b; the global best is never replaced by a worse one (elitism).
   Every `migration_period`=5 generations the global best replaces all local bests.
4. **Rotate**: t_j += s * d_j * delta, d_j = +1 if b_j = 1 else -1, delta = 0.05 pi, s = 1 where the measured bit differs from b_j and 1/4 where it agrees. Clipped to [0.02, pi/2 - 0.02].
5. **Stop** when max(population generations), all bit probabilities are within 0.05 of 0/1 (`amplitudes_converged`), or the global best has not improved for 12 generations (`no_improvement`).
Seeded with `numpy.random.default_rng(seed)`. Ranking = routes the QIEA measured, best key first; unmeasured routes are reported separately.

Baselines on identical costs and fitness: `weighted_sum` (exhaustive, minimises sum_j w_j c_ij) and `nsga2`
(same binary encoding, population and evaluation budget; fast non-dominated sorting + crowding).
`POST /optimizer/benchmark` runs all three over many seeds and reports time, evaluations, optimum hit rate, Pareto recall and
Tchebycheff regret. With only a handful of candidates, exhaustive search is exact, so no superiority claim is made unless the numbers show it.

## Monitoring
`TrafficProvider` (`monitoring/providers/base.py`) is the adapter interface; none is bundled, so status is "unavailable"
unless you implement one for a documented API and register it in `ADAPTERS`. Manual incidents are always
`origin="manual_test"`, `source="MANUAL TEST INPUT (user-entered, not live traffic)"`, with `reported_at`.
Closures remove edges; congestion/accident set the reported speed on matched edges (road_ids, or any edge geometry
vertex within `radius_m`). `monitor_route` re-routes if the current route is closed (ignores the interval), or the
recommended route's estimated time is at least `min_improvement_pct` better and `min_interval_s` has passed since the last change.
Every re-route is logged with time, trigger, reason, incident ids/origins and response time.
