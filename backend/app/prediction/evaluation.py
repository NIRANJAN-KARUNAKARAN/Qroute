"""Metrics and chronological splitting."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error


def chronological_split(rows: pd.DataFrame, t_val: pd.Timestamp, t_test: pd.Timestamp):
    """Split by time; rows whose label reaches into the next period are purged."""
    train = rows[rows["target_time"] < t_val]
    val = rows[(rows["origin"] >= t_val) & (rows["target_time"] < t_test)]
    test = rows[rows["origin"] >= t_test]
    return train, val, test


def score(y_true, y_pred, classification: bool) -> dict:
    """MAE/RMSE for regression; accuracy/macro-F1 for categories."""
    if classification:
        return {"accuracy": float(accuracy_score(y_true, y_pred)),
                "f1_macro": float(f1_score(y_true, y_pred, average="macro"))}
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred)))}
