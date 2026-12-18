from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_validation import (
    validate_december_output,
    validate_input_frame,
    validate_predictions_output,
)
from src.model import HybridFreightRateModel
from src.utils import get_logger, load_config, resolve_path

logger = get_logger("predict")


def load_model(artifact_path: Path) -> HybridFreightRateModel:
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    with artifact_path.open("rb") as fh:
        model = pickle.load(fh)
    return model


def generate_all_predictions(config: dict[str, Any] | None = None) -> tuple[Path, Path]:
    cfg = config or load_config()
    model = load_model(resolve_path(cfg["paths"]["model_artifact"]))

    # 1. Validation predictions (12,000 rows aligned with template)
    val_path = resolve_path(cfg["paths"]["validation_data"])
    tmpl_path = resolve_path(cfg["paths"]["validation_template"])
    val_out_path = resolve_path(cfg["paths"]["validation_predictions_out"])

    val_df = pd.read_csv(val_path)
    validate_input_frame(val_df, "validation")
    tmpl_df = pd.read_csv(tmpl_path)

    if list(tmpl_df.columns) != ["load_id", "predicted_rate"]:
        raise ValueError(f"Unexpected template columns: {list(tmpl_df.columns)}")
    if set(val_df["load_id"]) != set(tmpl_df["load_id"]):
        raise ValueError("Mismatch between validation.csv and template load_id sets")

    logger.info("Generating predictions for %d validation loads...", len(val_df))
    val_preds = model.predict(val_df)
    pred_map = pd.Series(np.round(val_preds, 2), index=val_df["load_id"].values)

    out_val = tmpl_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].map(pred_map)
    validate_predictions_output(out_val, expected_ids=tmpl_df["load_id"], expected_rows=len(tmpl_df))
    out_val.to_csv(val_out_path, index=False)
    logger.info(
        "Saved validation predictions to %s (min=$%.2f, median=$%.2f, max=$%.2f)",
        val_out_path,
        out_val["predicted_rate"].min(),
        out_val["predicted_rate"].median(),
        out_val["predicted_rate"].max(),
    )

    # 2. December chart predictions (31 days, Lexington -> Fort Wayne)
    dec_path = resolve_path(cfg["paths"]["december_inputs"])
    dec_copy_path = resolve_path(cfg["paths"]["december_predictions_copy"])
    dec_df = pd.read_csv(dec_path)
    validate_input_frame(dec_df, "december")

    logger.info("Generating predictions for %d December chart dates...", len(dec_df))
    dec_preds = model.predict(dec_df)
    out_dec = dec_df.copy()
    out_dec["predicted_rate"] = np.round(dec_preds, 2)
    validate_december_output(out_dec)

    out_dec.to_csv(dec_path, index=False)
    dec_copy_path.parent.mkdir(parents=True, exist_ok=True)
    out_dec.to_csv(dec_copy_path, index=False)
    logger.info(
        "Saved December predictions to %s and %s (min=$%.2f, max=$%.2f)",
        dec_path,
        dec_copy_path,
        out_dec["predicted_rate"].min(),
        out_dec["predicted_rate"].max(),
    )
    return val_out_path, dec_path


if __name__ == "__main__":
    generate_all_predictions()
