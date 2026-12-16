"""Dataset import: CSV, TSV, JSON, JSON Lines, Parquet (needs pyarrow)."""
import hashlib
import shutil
from pathlib import Path

import pandas as pd

from ..exceptions import DataValidationError
from ..schemas.common import ImportConfig

READERS = {
    ".csv": lambda p: pd.read_csv(p, dtype=str),
    ".tsv": lambda p: pd.read_csv(p, sep="\t", dtype=str),
    ".json": lambda p: pd.read_json(p, dtype=False, convert_dates=False),
    ".jsonl": lambda p: pd.read_json(p, lines=True, dtype=False, convert_dates=False),
    ".parquet": pd.read_parquet,
}


def preserve_raw(path: Path, raw_dir: Path) -> Path:
    """Copy the original into raw_dir under a content hash; never overwrite."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"{path.stem}-{digest}{path.suffix}"
    if not target.exists():
        shutil.copy2(path, target)
    return target


def load_dataset(path: str | Path, config: ImportConfig) -> pd.DataFrame:
    """Read a dataset and apply the configured column mapping."""
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if not path.is_file() or reader is None:
        raise DataValidationError(f"file not found or unsupported type: {path}")
    try:
        df = reader(path)
    except (ValueError, ImportError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"could not parse {path.name}: {exc}") from exc
    df = df.rename(columns=config.column_map)
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise DataValidationError("column mapping produced duplicate columns")
    return df
