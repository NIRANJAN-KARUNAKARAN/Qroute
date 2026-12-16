"""Leakage-free temporal features on a regular per-road grid."""
import numpy as np
import pandas as pd

from ..exceptions import InsufficientDataError

LAGS = [1, 2, 3]
IST = "Asia/Kolkata"


def infer_step_minutes(df: pd.DataFrame) -> int:
    """Median sampling interval across roads."""
    gaps = df.sort_values("timestamp").groupby("road_id")["timestamp"].diff().dt.total_seconds() / 60
    step = gaps[gaps > 0].median()
    if pd.isna(step):
        raise InsufficientDataError("need repeated observations per road")
    return max(1, int(round(step)))


def to_grid(df: pd.DataFrame, target: str, step: int) -> pd.DataFrame:
    """Bin each road to `step` minutes, labelled by bin END so no future leaks in.

    Gaps stay NaN.
    """
    frames = []
    aggregate = {target: "last" if target == "congestion_level" else "mean"}
    if "vehicle_count" in df.columns:
        aggregate["vehicle_count"] = "mean"
    for road, group in df.sort_values("timestamp").groupby("road_id"):
        grid = group.set_index("timestamp").resample(f"{step}min", label="right", closed="right").agg(aggregate)
        grid["road_id"] = road
        frames.append(grid.reset_index())
    return pd.concat(frames, ignore_index=True)


def make_features(grid: pd.DataFrame, target: str, step: int, horizon: int, classes: list[str]) -> pd.DataFrame:
    """Features known at time t; column `y` is the observation at t+horizon."""
    frames = []
    for _, group in grid.groupby("road_id"):
        series = group[target]
        if target == "congestion_level":
            series = series.map({c: i for i, c in enumerate(classes)})
        series = series.astype(float)
        out = pd.DataFrame({"road_id": group["road_id"], "origin": group["timestamp"]})
        out["current"] = series
        for lag in LAGS:
            out[f"lag_{lag}"] = series.shift(lag)
        out["rolling_mean"] = series.rolling(len(LAGS) + 1, min_periods=1).mean()
        day = max(1, round(1440 / step))
        out["same_time_prev_day"] = series.shift(day - horizon // step) if day > horizon // step else np.nan
        if "vehicle_count" in group.columns:
            out["vehicle_count"] = group["vehicle_count"]
        out["target_time"] = out["origin"] + pd.Timedelta(minutes=horizon)
        local = out["target_time"].dt.tz_convert(IST)
        out["hour"] = local.dt.hour + local.dt.minute / 60
        out["day_of_week"] = local.dt.dayofweek
        y = group[target].shift(-horizon // step)
        out["y"] = y
        frames.append(out)
    return pd.concat(frames, ignore_index=True)
