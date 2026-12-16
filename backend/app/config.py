"""Environment-driven settings (no credentials are required for Part 1)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _path(name: str, default: str) -> Path:
    return Path(os.getenv(name, str(ROOT / default)))


@dataclass
class Settings:
    """Runtime configuration, read when instantiated."""

    raw_dir: Path = field(default_factory=lambda: _path("QROUTE_RAW_DIR", "datasets/raw"))
    processed_dir: Path = field(default_factory=lambda: _path("QROUTE_PROCESSED_DIR", "datasets/processed"))
    model_dir: Path = field(default_factory=lambda: _path("QROUTE_MODEL_DIR", "models"))
    cache_dir: Path = field(default_factory=lambda: _path("QROUTE_CACHE_DIR", "datasets/osm_cache"))
    eval_dir: Path = field(default_factory=lambda: _path("QROUTE_EVAL_DIR", "datasets/evaluations"))
    traffic_provider: str = field(default_factory=lambda: os.getenv("QROUTE_TRAFFIC_PROVIDER", "none").strip().lower())
    emission_curve_file: str = field(default_factory=lambda: os.getenv("QROUTE_EMISSION_CURVE_FILE", ""))
    road_scores_file: str = field(default_factory=lambda: os.getenv("QROUTE_ROAD_SCORES_FILE", ""))
    max_sessions: int = field(default_factory=lambda: int(os.getenv("QROUTE_MAX_SESSIONS", "20")))
    max_snap_m: float = field(default_factory=lambda: float(os.getenv("QROUTE_MAX_SNAP_M", "500")))
    log_level: str = field(default_factory=lambda: os.getenv("QROUTE_LOG_LEVEL", "INFO"))
