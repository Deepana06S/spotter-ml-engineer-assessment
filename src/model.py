from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import (
    RESIDUAL_TREE_COLS,
    build_features,
    build_linear_design_matrix,
)
from src.preprocessing import FreightPreprocessor


class HybridFreightRateModel:
    """Two-stage hybrid freight-rate predictor:
    Stage 1: Weighted Rich-Huber parametric model on rate-per-mile (RPM), capturing
             smooth linehaul distance curves, 2D geo quadratics, equipment interactions,
             secular linear trend, and quarter-end proximity surges.
    Stage 2: Regularized LightGBM Huber residual booster on RPM residuals (without
             linear time trend), capturing local geospatial/corridor nonlinearities
             while preserving linear trend extrapolation into Nov-Dec 2025.
    """

    def __init__(
        self,
        huber_alpha: float = 15.0,
        huber_epsilon: float = 1.25,
        huber_max_iter: int = 1500,
        huber_tol: float = 1e-4,
        lgbm_params: dict[str, Any] | None = None,
        min_predicted_rpm: float = 0.25,
        random_seed: int = 42,
    ) -> None:
        self.huber_alpha = huber_alpha
        self.huber_epsilon = huber_epsilon
        self.huber_max_iter = huber_max_iter
        self.huber_tol = huber_tol
        self.min_predicted_rpm = min_predicted_rpm
        self.random_seed = random_seed

        default_lgb = {
            "objective": "huber",
            "alpha": 0.08,
            "n_estimators": 600,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 60,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_alpha": 1.0,
            "reg_lambda": 15.0,
        }
        if lgbm_params:
            default_lgb.update(lgbm_params)
        self.lgbm_params = default_lgb

        self.preprocessor = FreightPreprocessor()
        self.stage1 = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "huber",
                    HuberRegressor(
                        alpha=self.huber_alpha,
                        epsilon=self.huber_epsilon,
                        max_iter=self.huber_max_iter,
                        tol=self.huber_tol,
                    ),
                ),
            ]
        )
        self.stage2 = lgb.LGBMRegressor(
            **self.lgbm_params,
            random_state=self.random_seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.is_fitted_ = False

    def fit(self, df: pd.DataFrame) -> HybridFreightRateModel:
        cleaned = self.preprocessor.fit(df).transform(df)
        feat_df = build_features(cleaned)

        dist = feat_df["distance"].to_numpy(dtype=float)
        y_rate = pd.to_numeric(df["posted_rate"], errors="raise").to_numpy(dtype=float)
        y_rpm = y_rate / dist

        Z = build_linear_design_matrix(feat_df)
        self.stage1.fit(Z, y_rpm, huber__sample_weight=dist)
        base_rpm = self.stage1.predict(Z)

        residuals = y_rpm - base_rpm
        self.stage2.fit(feat_df[RESIDUAL_TREE_COLS], residuals, sample_weight=dist)
        self.is_fitted_ = True
        return self

    def predict_components(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted_:
            raise RuntimeError("Model must be fitted before prediction.")
        cleaned = self.preprocessor.transform(df)
        feat_df = build_features(cleaned)
        dist = feat_df["distance"].to_numpy(dtype=float)

        Z = build_linear_design_matrix(feat_df)
        base_rpm = self.stage1.predict(Z)
        res_rpm = self.stage2.predict(feat_df[RESIDUAL_TREE_COLS])
        total_rpm = np.clip(base_rpm + res_rpm, self.min_predicted_rpm, None)
        pred_rate = total_rpm * dist
        return pred_rate, base_rpm * dist, res_rpm * dist

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred_rate, _, _ = self.predict_components(df)
        if not np.isfinite(pred_rate).all() or (pred_rate <= 0).any():
            raise ValueError("Model generated non-finite or non-positive predictions.")
        return pred_rate
