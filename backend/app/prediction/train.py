"""Random Forest training: one direct model per forecast horizon up to 120 minutes."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from ..config import Settings
from ..data.preprocessing import read_processed
from ..exceptions import DataValidationError, InsufficientDataError
from .evaluation import chronological_split, score
from .features import infer_step_minutes, make_features, to_grid

log = logging.getLogger(__name__)
MIN_DAYS, MIN_ROWS, HORIZON = 7, 200, 120
META = ["road_id", "origin", "target_time", "y"]


def _design(rows: pd.DataFrame, roads: list[str]) -> pd.DataFrame:
    x = rows.drop(columns=META)
    x["road_code"] = pd.Categorical(rows["road_id"], categories=roads).codes
    return x


def train_traffic_model(processed_path: str | Path, target: str | None = None,
                        settings: Settings | None = None, n_estimators: int = 100) -> dict:
    """Train, evaluate and save a versioned model; return its metadata."""
    settings = settings or Settings()
    df = read_processed(processed_path)
    if target is None:
        target = next((c for c in ["average_speed", "travel_time", "congestion_level"]
                       if c in df.columns and df[c].notna().any()), None)
    if target not in df.columns:
        raise DataValidationError(f"target not available: {target}")
    df = df.dropna(subset=[target])
    span = (df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 86400
    if span < MIN_DAYS:
        raise InsufficientDataError(f"{span:.2f} days of data; at least {MIN_DAYS} needed for a 2-hour forecast")
    step = infer_step_minutes(df)
    if step > HORIZON:
        raise InsufficientDataError(f"sampling interval {step} min cannot support a 2-hour forecast")
    # Horizons must be multiples of the sampling step; prefer 30-minute spacing.
    stride = max(1, round(30 / step)) * step
    horizons = sorted({h for h in range(stride, HORIZON + 1, stride)} | {HORIZON // step * step})

    classification = target == "congestion_level"
    classes = sorted(df[target].astype(str).unique()) if classification else []
    if classification:
        df[target] = df[target].astype(str)
    grid = to_grid(df, target, step)
    roads = sorted(grid["road_id"].astype(str).unique())
    times = grid["timestamp"].sort_values()
    start, end = times.iloc[0], times.iloc[-1]
    t_val, t_test = start + (end - start) * 0.70, start + (end - start) * 0.85

    models, metrics = {}, {}
    for h in horizons:
        rows = make_features(grid, target, step, h, classes).dropna(subset=["current", "y"])
        train, val, test = chronological_split(rows, t_val, t_test)
        if len(train) < MIN_ROWS or val.empty or test.empty:
            raise InsufficientDataError(f"horizon {h}: train/val/test rows {len(train)}/{len(val)}/{len(test)}")
        label = (lambda r: r["y"].astype(str)) if classification else (lambda r: r["y"].astype(float))
        forest = RandomForestClassifier if classification else RandomForestRegressor
        best = None
        for leaf in (2, 10):
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  forest(n_estimators=n_estimators, min_samples_leaf=leaf,
                                         random_state=42, n_jobs=-1))
            model.fit(_design(train, roads), label(train))
            result = score(label(val), model.predict(_design(val, roads)), classification)
            key = -result["f1_macro"] if classification else result["mae"]
            if best is None or key < best[0]:
                best = (key, model, result, leaf)
        _, model, val_score, leaf = best
        naive = test["current"].astype(int).map(dict(enumerate(classes))) if classification else test["current"]
        metrics[str(h)] = {
            "validation": val_score,
            "test": score(label(test), model.predict(_design(test, roads)), classification),
            "test_persistence_baseline": score(label(test), naive, classification),
            "rows": [len(train), len(val), len(test)],
            "min_samples_leaf": leaf,
        }
        models[h] = model

    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = settings.model_dir / version
    out.mkdir(parents=True)
    meta = {"version": version, "target": target, "step_minutes": step, "horizons_minutes": horizons,
            "roads": roads, "classes": classes, "training_data": str(processed_path),
            "data_range_utc": [start.isoformat(), end.isoformat()], "sklearn": sklearn.__version__,
            "split_boundaries_utc": [t_val.isoformat(), t_test.isoformat()], "metrics": metrics}
    joblib.dump({"models": models, "meta": meta}, out / "model.joblib")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (settings.model_dir / "LATEST").write_text(version, encoding="utf-8")
    log.info("saved model %s", version)
    return meta
