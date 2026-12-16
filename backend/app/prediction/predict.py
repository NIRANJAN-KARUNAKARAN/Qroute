"""Inference from the latest real observations."""
from pathlib import Path

import joblib
import pandas as pd

from ..config import Settings
from ..data.preprocessing import read_processed
from ..exceptions import InsufficientDataError, ModelNotFoundError
from ..schemas.common import Prediction
from .features import make_features, to_grid
from .train import _design


def load_model(version: str | None = None, settings: Settings | None = None) -> dict:
    """Load a saved bundle. joblib can execute code: load only your own models."""
    model_dir = (settings or Settings()).model_dir
    latest = model_dir / "LATEST"
    if version is None:
        if not latest.exists():
            raise ModelNotFoundError("no trained model; import real data and train first")
        version = latest.read_text(encoding="utf-8").strip()
    path = model_dir / Path(version).name / "model.joblib"
    if not path.exists():
        raise ModelNotFoundError(f"model version not found: {version}")
    return joblib.load(path)


def predict_traffic(history_path: str | Path, road_ids: list[str] | None = None,
                    version: str | None = None, settings: Settings | None = None) -> list[Prediction]:
    """Forecast from each road's last observation. Check forecast_origin for staleness."""
    bundle = load_model(version, settings)
    meta = bundle["meta"]
    target, step = meta["target"], meta["step_minutes"]
    df = read_processed(history_path).dropna(subset=[target])
    wanted = set(road_ids or meta["roads"]) & set(meta["roads"])
    df = df[df["road_id"].isin(wanted)]
    if df.empty:
        raise InsufficientDataError("no history for the requested roads known to the model")
    if target == "congestion_level":
        df[target] = df[target].astype(str)
    grid = to_grid(df, target, step)
    results = []
    for horizon, model in bundle["models"].items():
        rows = make_features(grid, target, step, horizon, meta["classes"]).dropna(subset=["current"])
        last = rows.groupby("road_id").tail(1)
        if last.empty:
            raise InsufficientDataError("history has no usable observations")
        for row, value in zip(last.itertuples(), model.predict(_design(last, meta["roads"]))):
            results.append(Prediction(
                road_id=str(row.road_id), forecast_origin=row.origin.isoformat(),
                target_time=row.target_time.isoformat(), horizon_minutes=horizon, target=target,
                value=str(value) if meta["classes"] else float(value)))
    return sorted(results, key=lambda p: (p.road_id, p.horizon_minutes))
