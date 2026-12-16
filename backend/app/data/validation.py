"""Column, type and range validation."""
import pandas as pd

from ..exceptions import DataValidationError

REQUIRED = ["road_id", "timestamp"]
TARGETS = ["average_speed", "travel_time", "congestion_level"]
NUMERIC = ["latitude", "longitude", "average_speed", "vehicle_count", "travel_time"]
OPTIONAL = ["latitude", "longitude", "vehicle_count", "road_type", "weather"]
RANGES = {
    "latitude": (-90, 90),
    "longitude": (-180, 180),
    "average_speed": (0, 200),  # km/h, after unit conversion
    "vehicle_count": (0, 1e7),
    "travel_time": (0, 86400),  # seconds; zero is rejected separately
}


def check_columns(df: pd.DataFrame) -> list[str]:
    """Raise if mandatory columns are absent; return absent optional fields."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing required columns: {missing}")
    if not any(c in df.columns for c in TARGETS):
        raise DataValidationError(f"need at least one of {TARGETS}")
    return [c for c in TARGETS + OPTIONAL if c not in df.columns]


def invalid_values(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean mask per numeric column of physically impossible values."""
    masks = {}
    for col, (low, high) in RANGES.items():
        if col in df.columns:
            bad = (df[col] < low) | (df[col] > high)
            if col == "travel_time":
                bad |= df[col] == 0
            masks[col] = bad.fillna(False)
    return masks
