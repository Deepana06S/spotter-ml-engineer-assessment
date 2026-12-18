from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    validate_december_output,
    validate_input_frame,
    validate_predictions_output,
)
from src.feature_engineering import build_features, haversine_miles
from src.model import HybridFreightRateModel
from src.preprocessing import FreightPreprocessor
from src.utils import load_config, resolve_path


def _synthetic_train_df(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cities = ["Lexington", "Fort Wayne", "Atlanta", "Dallas", "Reno", "New York"]
    coords = {
        "Lexington": (36.99, -85.00),
        "Fort Wayne": (41.08, -85.14),
        "Atlanta": (34.85, -86.29),
        "Dallas": (31.83, -94.38),
        "Reno": (39.55, -118.65),
        "New York": (40.01, -73.80),
    }
    p_idx = rng.integers(0, len(cities), size=n)
    d_idx = (p_idx + rng.integers(1, len(cities), size=n)) % len(cities)
    pickups = [cities[i] for i in p_idx]
    deliveries = [cities[i] for i in d_idx]
    plat = np.array([coords[c][0] for c in pickups])
    plon = np.array([coords[c][1] for c in pickups])
    dlat = np.array([coords[c][0] for c in deliveries])
    dlon = np.array([coords[c][1] for c in deliveries])
    hav = haversine_miles(plat, plon, dlat, dlon)
    dist = np.maximum(70.0, hav * 1.18)
    equip = rng.choice(["Dry Van", "Reefer", "Flatbed"], size=n)
    weight = rng.uniform(15000.0, 45000.0, size=n)
    # Inject sign-flip and missing anomalies
    weight[0] = -32000.0
    weight[1] = np.nan
    dates = pd.date_range("2025-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    mi = 1.0 + 0.1 * np.sin(np.arange(n) / 10.0)
    mi[2] = np.nan
    eq_bump = np.where(equip == "Reefer", 0.25, np.where(equip == "Flatbed", 0.15, 0.0))
    rate = dist * (2.0 + eq_bump + 0.15 * np.nan_to_num(mi, nan=1.0) + 50.0 / dist)
    return pd.DataFrame(
        {
            "load_id": [f"TR-{i + 1:06d}" for i in range(n)],
            "pickup": pickups,
            "delivery": deliveries,
            "pickup_lat": plat,
            "pickup_lon": plon,
            "delivery_lat": dlat,
            "delivery_lon": dlon,
            "distance": dist,
            "equipment": equip,
            "weight": weight,
            "date": dates,
            "market_index": mi,
            "quote_signal": rng.normal(2.05, 0.22, size=n),
            "posted_rate": np.round(rate, 2),
        }
    )


def test_schema_validation_catches_invalid_inputs() -> None:
    df = _synthetic_train_df(30)
    validate_input_frame(df, "train")

    bad_dist = df.copy()
    bad_dist.loc[0, "distance"] = 0.0
    with pytest.raises(ValueError, match="distance"):
        validate_input_frame(bad_dist, "train")

    bad_eq = df.copy()
    bad_eq.loc[0, "equipment"] = "Tanker"
    with pytest.raises(ValueError, match="equipment"):
        validate_input_frame(bad_eq, "train")


def test_preprocessing_fixes_negative_weights_and_missing_values() -> None:
    df = _synthetic_train_df(80)
    prep = FreightPreprocessor().fit(df)
    cleaned = prep.transform(df)

    assert (cleaned["weight_clean"] > 0).all()
    assert np.isclose(cleaned.loc[0, "weight_clean"], 32000.0)
    assert cleaned.loc[1, "weight_missing"] == 1.0
    assert cleaned["market_index_clean"].isna().sum() == 0

    # Also test December-style frame missing lat/lon and market_index
    dec_like = pd.DataFrame(
        {
            "pickup": ["Lexington", "Lexington"],
            "delivery": ["Fort Wayne", "Fort Wayne"],
            "distance": [360.0, 360.0],
            "equipment": ["Dry Van", "Dry Van"],
            "weight": [32000.0, 32000.0],
            "date": ["2025-12-01", "2025-12-02"],
            "predicted_rate": [np.nan, np.nan],
        }
    )
    cleaned_dec = prep.transform(dec_like)
    assert cleaned_dec["pickup_lat"].notna().all()
    assert cleaned_dec["market_index_clean"].notna().all()


def test_feature_engineering_bounds_circuity() -> None:
    df = _synthetic_train_df(20)
    # Simulate nearly identical coordinates with 70 mile floor
    df.loc[0, "pickup_lat"] = 40.00
    df.loc[0, "pickup_lon"] = -73.80
    df.loc[0, "delivery_lat"] = 40.01
    df.loc[0, "delivery_lon"] = -73.81
    df.loc[0, "distance"] = 70.0
    prep = FreightPreprocessor().fit(df)
    feats = build_features(prep.transform(df))
    assert (feats["circuity"] >= 1.0).all()
    assert (feats["circuity"] <= 3.0).all()
    assert np.isfinite(feats.to_numpy()).all()


def test_model_training_serialization_and_reproducibility(tmp_path) -> None:
    df = _synthetic_train_df(200, seed=42)
    m1 = HybridFreightRateModel(
        lgbm_params={"n_estimators": 30, "min_child_samples": 10},
        random_seed=42,
    ).fit(df)
    m2 = HybridFreightRateModel(
        lgbm_params={"n_estimators": 30, "min_child_samples": 10},
        random_seed=42,
    ).fit(df)

    val_like = df.drop(columns=["posted_rate"]).iloc[:25].copy()
    p1 = m1.predict(val_like)
    p2 = m2.predict(val_like)
    assert np.allclose(p1, p2)
    assert np.isfinite(p1).all() and (p1 > 0).all()

    pkl_path = tmp_path / "model.pkl"
    with pkl_path.open("wb") as fh:
        pickle.dump(m1, fh)
    with pkl_path.open("rb") as fh:
        m_loaded = pickle.load(fh)
    assert np.allclose(p1, m_loaded.predict(val_like))


def test_end_to_end_outputs_and_scorer_contract() -> None:
    cfg = load_config()
    val_df = pd.read_csv(resolve_path(cfg["paths"]["validation_data"]))
    tmpl_df = pd.read_csv(resolve_path(cfg["paths"]["validation_template"]))
    pred_df = pd.read_csv(resolve_path(cfg["paths"]["validation_predictions_out"]))
    dec_df = pd.read_csv(resolve_path(cfg["paths"]["december_inputs"]))

    validate_input_frame(val_df, "validation")
    validate_predictions_output(pred_df, expected_ids=tmpl_df["load_id"], expected_rows=12_000)
    validate_december_output(dec_df)

    # Check realistic rate-per-mile bounds across all 12,000 validation predictions
    merged = val_df.merge(pred_df, on="load_id")
    pred_rpm = merged["predicted_rate"] / merged["distance"]
    assert (pred_rpm >= 1.2).all(), f"Unexpectedly low pred_rpm: {pred_rpm.min()}"
    assert (pred_rpm <= 5.0).all(), f"Unexpectedly high pred_rpm: {pred_rpm.max()}"

    # Verify December fixed inputs remained untouched
    assert (dec_df["pickup"] == "Lexington").all()
    assert (dec_df["delivery"] == "Fort Wayne").all()
    assert np.allclose(dec_df["distance"], 360.0)
    assert (dec_df["equipment"] == "Dry Van").all()
    assert np.allclose(dec_df["weight"], 32000.0)
    assert resolve_path("scorer_results/candidate_december.png").is_file()
