# Q-Route

Part 1 (core engineering) + Part 2 (QIEA optimizer, recommendation, monitoring, dashboard). See also `INTEGRATION_CONTRACT.md` and `INTEGRATION_GUIDE.md`.

## Launch the full application (Windows)
After the setup below (venv + `pip install -r backend\requirements.txt`):
```powershell
# terminal 1
cd backend
uvicorn app.main:app --port 8000
# terminal 2 (from the qroute folder)
streamlit run frontend\streamlit_app.py
```
Or run `scripts\run_all.bat`. Dashboard: http://localhost:8501, API docs: http://127.0.0.1:8000/docs.
Internet is needed on first use of an area (OSM download and place-name search). Map tiles come from tile.openstreetmap.org: keep usage light ([policy](https://operations.osmfoundation.org/policies/tiles/)).
Tests: `python -m pytest`.

Limits: no live traffic provider is bundled (monitoring shows "unavailable"; manual test incidents are labelled). Risk, reliability and emissions objectives stay excluded until real data is supplied (INTEGRATION_GUIDE.md). Travel times are static estimates.

Data pipeline, 2-hour traffic forecasting, OpenStreetMap road graphs and candidate routes.
The quantum-inspired optimizer and dashboard belong to Part 2.

## Windows setup (PowerShell, Python 3.11+, from the `qroute` folder)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m pytest
```

If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## 1. Import real traffic data
No dataset is bundled. Use a dataset you are licensed to use (CSV, TSV, JSON, JSONL, Parquet with `pyarrow`).

Required: `road_id`, `timestamp`, and at least one of `average_speed`, `travel_time`, `congestion_level`.
Optional: `latitude`, `longitude`, `vehicle_count`, `road_type`, `weather`.

```powershell
copy datasets\import_config.example.json datasets\import_config.json
notepad datasets\import_config.json
python scripts\qroute_cli.py preprocess C:\path\traffic.csv --config datasets\import_config.json
```
Output: hashed raw copy, processed CSV and `.report.json` quality report.

Cleaning rules: timestamps go to UTC, speed to km/h, travel time to seconds. Impossible values become missing.
Rows without an id, timestamp or any target are dropped. For a repeated road+time the last row wins.
Outliers (3×IQR per road) are only flagged. Nothing is filled or synthesised in processed files; the model
pipeline imputes missing *features* with training-set medians.

## 2. Train and predict
```powershell
python scripts\qroute_cli.py train datasets\processed\<file>.csv
python scripts\qroute_cli.py predict datasets\processed\<file>.csv
```
Needs at least 7 days of history, a sampling interval of 120 minutes or less, and 200 training rows.
These are minimums, not a guarantee of accuracy; weeks or months are better.
Split is chronological 70/15/15 with boundary purging. Compare each `test` score with
`test_persistence_baseline`: if the model is not better, do not claim predictive value.
Forecasts start at the last observation in the file (`forecast_origin`); they are not live.
Each model version is stored in `models\<version>\` with `metadata.json`.

## 3. Road graph and routes
```powershell
python scripts\qroute_cli.py graph --place "Connaught Place, New Delhi, India"
python scripts\qroute_cli.py routes --source "28.6315,77.2167" --dest "28.6129,77.2295" -k 3 --out routes.json
```
Needs internet (Overpass, Nominatim). Offline: add `--osm-file area.osm` (uncompressed OSM XML extract).
Downloads are cached in `datasets\osm_cache`; delete it to refresh.

## 4. API
```powershell
cd backend
uvicorn app.main:app --reload
```
Docs at http://127.0.0.1:8000/docs.

## Data sources and limitations
- Map: © OpenStreetMap contributors, ODbL (https://www.openstreetmap.org/copyright). Show this attribution in any UI.
  Follow the usage policies of the public Overpass and Nominatim servers.
- OSM has no live traffic. Travel times are estimates from `maxspeed` tags or assumed class speeds
  (`graph_builder.DEFAULT_SPEEDS`); `assumed_speed_distance_share` says how much of a route uses assumptions.
  They ignore signals, turns and congestion.
- Turn restrictions are **not** enforced. One-way and `no`/`private` access tags are.
- India validation is a bounding box, so it also admits parts of neighbouring countries.
- Traffic `road_id`s do not match OSM ids automatically. A real mapping is needed (see the contract).
- No risk or reliability score: there is no supporting data, so both are `null`.
- `models\*.joblib` can execute code when loaded. Load only models you trained.
