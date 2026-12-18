from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN_REQUIRED_COLS = [
    "load_id", "pickup", "delivery",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "equipment", "weight", "date",
    "market_index", "quote_signal", "posted_rate",
]

VAL_REQUIRED_COLS = [c for c in TRAIN_REQUIRED_COLS if c != "posted_rate"]

DEC_REQUIRED_COLS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]

VALID_EQUIPMENT = {"Dry Van", "Reefer", "Flatbed"}


def validate_input_frame(df: pd.DataFrame, mode: str) -> None:
    """Validate required columns, basic types, and domain invariants."""
    if mode == "train":
        required = TRAIN_REQUIRED_COLS
    elif mode == "validation":
        required = VAL_REQUIRED_COLS
    elif mode == "december":
        required = DEC_REQUIRED_COLS
    else:
        raise ValueError(f"Unknown validation mode: {mode}")

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for {mode}: {missing_cols}")

    if df.empty:
        raise ValueError(f"{mode} dataframe is empty")

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError(f"{mode} contains unparseable dates")

    dist = pd.to_numeric(df["distance"], errors="coerce")
    if dist.isna().any() or not np.isfinite(dist).all() or (dist <= 0).any():
        raise ValueError(f"{mode} contains invalid or non-positive distance values")

    unknown_eq = set(df["equipment"].dropna()) - VALID_EQUIPMENT
    if unknown_eq:
        raise ValueError(f"{mode} contains unknown equipment categories: {sorted(unknown_eq)}")

    if "load_id" in df.columns and (df["load_id"].isna().any() or df["load_id"].duplicated().any()):
        raise ValueError(f"{mode} contains missing or duplicate load_id values")

    if mode == "train":
        rate = pd.to_numeric(df["posted_rate"], errors="coerce")
        if rate.isna().any() or not np.isfinite(rate).all() or (rate <= 0).any():
            raise ValueError("train contains invalid or non-positive posted_rate values")


def validate_predictions_output(
    predictions_df: pd.DataFrame,
    expected_ids: pd.Series | None = None,
    expected_rows: int = 12_000,
) -> None:
    """Validate final validation_predictions.csv schema and numerical integrity."""
    if list(predictions_df.columns) != ["load_id", "predicted_rate"]:
        raise ValueError(f"Unexpected columns: {list(predictions_df.columns)}")
    if len(predictions_df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(predictions_df)}")
    if predictions_df["load_id"].isna().any() or predictions_df["load_id"].duplicated().any():
        raise ValueError("Predictions contain missing or duplicate load_id values")
    if expected_ids is not None and not (predictions_df["load_id"].values == expected_ids.values).all():
        raise ValueError("Prediction load_id ordering does not match validation template")

    rates = pd.to_numeric(predictions_df["predicted_rate"], errors="coerce")
    if rates.isna().any() or not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("Predictions contain missing, non-finite, or non-positive predicted_rate values")


def validate_december_output(dec_df: pd.DataFrame) -> None:
    """Validate completed December 2025 chart inputs structure and predictions."""
    if list(dec_df.columns) != DEC_REQUIRED_COLS:
        raise ValueError(f"Unexpected December columns: {list(dec_df.columns)}")
    if len(dec_df) != 31:
        raise ValueError(f"Expected 31 December rows, got {len(dec_df)}")
    dates = pd.to_datetime(dec_df["date"], errors="coerce")
    expected_dates = set(pd.date_range("2025-12-01", "2025-12-31", freq="D"))
    if dates.isna().any() or dates.duplicated().any() or set(dates) != expected_dates:
        raise ValueError("December dates do not cover 2025-12-01..2025-12-31 uniquely")

    rates = pd.to_numeric(dec_df["predicted_rate"], errors="coerce")
    if rates.isna().any() or not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError("December predictions contain invalid or non-positive predicted_rate values")
