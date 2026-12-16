"""Cleaning pipeline. Missing measurements are never imputed or synthesised here."""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..exceptions import DataValidationError
from ..schemas.common import ImportConfig
from .ingestion import load_dataset, preserve_raw
from .validation import NUMERIC, TARGETS, check_columns, invalid_values

log = logging.getLogger(__name__)
SPEED_TO_KMH = {"kmh": 1.0, "mph": 1.609344, "ms": 3.6}


def _timestamps(series: pd.Series, config: ImportConfig) -> pd.Series:
    """Parse to UTC. Naive values are read in config.timezone."""
    def one(value: object) -> pd.Timestamp:
        try:
            ts = pd.to_datetime(value, dayfirst=config.dayfirst)
            if pd.isna(ts):
                return pd.NaT
            if ts.tzinfo is None:
                ts = ts.tz_localize(config.timezone)
            return ts.tz_convert("UTC")
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    unique = {v: one(v) for v in series.dropna().unique()}
    return pd.to_datetime(series.map(unique), utc=True)


def _outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Flag (never drop) per-road values beyond 3*IQR; these may be real events."""
    for col in ["average_speed", "vehicle_count", "travel_time"]:
        if col in df.columns:
            groups = df.groupby("road_id")[col]
            q1, q3 = groups.transform("quantile", 0.25), groups.transform("quantile", 0.75)
            iqr = q3 - q1
            df[f"{col}_outlier"] = (iqr > 0) & ((df[col] < q1 - 3 * iqr) | (df[col] > q3 + 3 * iqr))
    return df


def clean_frame(df: pd.DataFrame, config: ImportConfig) -> tuple[pd.DataFrame, dict]:
    """Return (clean frame, quality report). The input is not modified."""
    df = df.copy()
    unavailable = check_columns(df)
    report: dict = {"data_source": config.data_source, "rows_in": len(df), "unavailable_fields": unavailable}

    ids = df["road_id"].astype("string").str.strip()
    df["road_id"] = ids.mask(ids == "")
    df["timestamp"] = _timestamps(df["timestamp"], config)

    coerced = {}
    for col in [c for c in NUMERIC if c in df.columns]:
        number = pd.to_numeric(df[col], errors="coerce")
        coerced[col] = int((number.isna() & df[col].notna()).sum())
        df[col] = number
    report["non_numeric_set_missing"] = coerced

    if "average_speed" in df.columns:
        df["average_speed"] *= SPEED_TO_KMH[config.speed_unit]
    if "travel_time" in df.columns and config.travel_time_unit == "min":
        df["travel_time"] *= 60

    masks = invalid_values(df)
    report["out_of_range_set_missing"] = {c: int(m.sum()) for c, m in masks.items()}
    for col, mask in masks.items():
        df.loc[mask, col] = float("nan")

    keyless = df["road_id"].isna() | df["timestamp"].isna()
    no_target = df[[c for c in TARGETS if c in df.columns]].isna().all(axis=1)
    report["dropped_missing_id_or_timestamp"] = int(keyless.sum())
    report["dropped_without_any_target"] = int((no_target & ~keyless).sum())
    df = df[~keyless & ~no_target]

    before = len(df)
    df = df.drop_duplicates()
    report["exact_duplicates_removed"] = before - len(df)
    before = len(df)
    df = df.drop_duplicates(["road_id", "timestamp"], keep="last")
    report["conflicting_duplicates_removed"] = before - len(df)
    if df.empty:
        raise DataValidationError(f"no valid rows remain: {report}")

    df = _outliers(df.sort_values(["road_id", "timestamp"]).reset_index(drop=True))
    report["rows_out"] = len(df)
    report["roads"] = int(df["road_id"].nunique())
    report["time_range_utc"] = [df["timestamp"].min().isoformat(), df["timestamp"].max().isoformat()]
    report["missing_values_remaining"] = {c: int(n) for c, n in df.isna().sum().items() if n}
    report["outliers_flagged"] = {c: int(df[c].sum()) for c in df.columns if c.endswith("_outlier")}
    return df, report


def preprocess_traffic_data(path: str | Path, config: ImportConfig, settings: Settings | None = None) -> dict:
    """Run the full import and write processed CSV plus JSON quality report."""
    settings = settings or Settings()
    path = Path(path)
    df, report = clean_frame(load_dataset(path, config), config)
    raw = preserve_raw(path, settings.raw_dir)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out = settings.processed_dir / f"{raw.stem}.csv"
    df.to_csv(out, index=False)
    report.update(raw_copy=str(raw), processed_path=str(out),
                  processed_at=datetime.now(timezone.utc).isoformat(), import_config=config.model_dump())
    report_path = out.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    log.info("processed %s rows into %s", report["rows_out"], out)
    return report


def read_processed(path: str | Path) -> pd.DataFrame:
    """Load a processed CSV with correct types."""
    df = pd.read_csv(path, dtype={"road_id": "string"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    return df
