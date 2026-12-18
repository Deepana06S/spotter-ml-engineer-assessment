from __future__ import annotations

import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_validation import validate_input_frame
from src.model import HybridFreightRateModel
from src.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger("train")


def train_final_model(config: dict[str, Any] | None = None) -> Path:
    cfg = config or load_config()
    seed = int(cfg["random_seed"])
    set_seed(seed)

    train_path = resolve_path(cfg["paths"]["train_data"])
    logger.info("Loading full training data from %s", train_path)
    df = pd.read_csv(train_path)
    validate_input_frame(df, "train")

    mcfg = cfg["model"]
    model = HybridFreightRateModel(
        huber_alpha=mcfg["huber_alpha"],
        huber_epsilon=mcfg["huber_epsilon"],
        huber_max_iter=mcfg["huber_max_iter"],
        huber_tol=mcfg["huber_tol"],
        lgbm_params=mcfg["lgbm_params"],
        min_predicted_rpm=mcfg["min_predicted_rpm"],
        random_seed=seed,
    )
    logger.info("Training HybridFreightRateModel on %d rows...", len(df))
    model.fit(df)

    artifact_path = resolve_path(cfg["paths"]["model_artifact"])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("wb") as fh:
        pickle.dump(model, fh)

    metadata = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "train_rows": int(len(df)),
        "date_min": str(pd.to_datetime(df["date"]).min().date()),
        "date_max": str(pd.to_datetime(df["date"]).max().date()),
        "cities_known": int(len(model.preprocessor.city_coords_)),
        "random_seed": seed,
        "model_config": mcfg,
    }
    meta_path = resolve_path(cfg["paths"]["model_metadata"])
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info("Saved trained model to %s and metadata to %s", artifact_path, meta_path)
    return artifact_path


if __name__ == "__main__":
    train_final_model()
