from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from experiment_models import FoldPreprocessor, eval_metrics
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def add_time_features(df_raw: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    dt = pd.to_datetime(df_raw["date"])
    out = X.copy()
    # Linear trend (days since 2025-01-01)
    t_days = (dt - pd.Timestamp("2025-01-01")).dt.days.to_numpy(dtype=float)
    out["t_years"] = t_days / 365.0

    # Quarter-end proximity features (works identically for Q1, Q2, Q3, and Q4 Dec!)
    q_start = dt.dt.to_period("Q").dt.start_time
    q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
    days_in_q = (q_end - q_start).dt.days.to_numpy(dtype=float) + 1.0
    doq = (dt - q_start).dt.days.to_numpy(dtype=float) + 1.0
    days_to_qend = (q_end - dt).dt.days.to_numpy(dtype=float)
    out["qtr_progress"] = doq / days_in_q
    out["days_to_qend"] = days_to_qend
    out["qend_exp_7"] = np.exp(-days_to_qend / 7.0)
    out["qend_exp_14"] = np.exp(-days_to_qend / 14.0)

    # Month progress
    dim = dt.dt.days_in_month.to_numpy(dtype=float)
    out["month_progress"] = dt.dt.day.to_numpy(dtype=float) / dim
    out["days_to_mend"] = (dim - dt.dt.day.to_numpy(dtype=float))
    return out


def build_clean_linear_matrix(X: pd.DataFrame) -> np.ndarray:
    cols = [
        "distance", "log_distance", "inv_distance", "sqrt_distance",
        "weight_tons", "market_index",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "delta_lat", "delta_lon", "abs_delta_lat", "abs_delta_lon",
        "haversine_miles", "circuity",
        "bearing_sin", "bearing_cos",
        "is_weekend", "dow_sin", "dow_cos",
        "eq_flatbed", "eq_reefer",
        "t_years", "qtr_progress", "qend_exp_7", "qend_exp_14", "month_progress",
        "doy_sin1", "doy_cos1",
    ]
    B = X[cols].to_numpy(dtype=float)

    plat = (X["pickup_lat"].to_numpy() - 35.6) / 4.3
    plon = (X["pickup_lon"].to_numpy() + 90.9) / 13.5
    dlat = (X["delivery_lat"].to_numpy() - 35.6) / 4.3
    dlon = (X["delivery_lon"].to_numpy() + 90.9) / 13.5
    geo_quad = np.column_stack([
        plat**2, plon**2, plat * plon,
        dlat**2, dlon**2, dlat * dlon,
        plat * dlat, plon * dlon,
    ])

    eq = X[["eq_flatbed", "eq_reefer"]].to_numpy(dtype=float)
    inter_vars = np.column_stack([
        X["inv_distance"].to_numpy(),
        X["log_distance"].to_numpy(),
        X["market_index"].to_numpy(),
        X["weight_tons"].to_numpy(),
    ])
    eq_inter = np.hstack([eq[:, [i]] * inter_vars for i in range(eq.shape[1])])
    return np.hstack([B, geo_quad, eq_inter])


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    rng = np.random.default_rng(SEED)
    heldout_cities = set(rng.choice(sorted(df["pickup"].unique()), size=8, replace=False))
    tr_oct = df[df["date_dt"] < "2025-10-01"]
    va_oct = df[df["date_dt"] >= "2025-10-01"]

    folds = [
        ("Fold1_Aug", df[df["date_dt"] < "2025-08-01"], df[(df["date_dt"] >= "2025-08-01") & (df["date_dt"] < "2025-09-01")]),
        ("Fold2_Sep", df[df["date_dt"] < "2025-09-01"], df[(df["date_dt"] >= "2025-09-01") & (df["date_dt"] < "2025-10-01")]),
        ("Fold3_Oct", tr_oct, va_oct),
        ("Horizon_2M_SepOct", df[df["date_dt"] < "2025-09-01"], df[df["date_dt"] >= "2025-09-01"]),
        ("Unseen_City_Oct", tr_oct[~tr_oct["pickup"].isin(heldout_cities) & ~tr_oct["delivery"].isin(heldout_cities)], va_oct[va_oct["pickup"].isin(heldout_cities) | va_oct["delivery"].isin(heldout_cities)]),
    ]

    for fname, tr, va in folds:
        prep = FoldPreprocessor(include_quote_signal=False, include_te=False).fit(tr)
        X_tr = add_time_features(tr, prep.transform(tr))
        X_va = add_time_features(va, prep.transform(va))
        d_tr = tr["distance"].to_numpy()
        rpm_tr = tr["posted_rate"].to_numpy() / d_tr
        y_va = va["posted_rate"].to_numpy()
        d_va = va["distance"].to_numpy()

        # 1. Clean Linear Huber (with trend + quarter-end)
        Z_tr = build_clean_linear_matrix(X_tr)
        Z_va = build_clean_linear_matrix(X_va)
        hub = Pipeline([
            ("sc", StandardScaler()),
            ("m", HuberRegressor(alpha=10.0, epsilon=1.25, max_iter=1000, tol=1e-4)),
        ]).fit(Z_tr, rpm_tr, m__sample_weight=d_tr)
        p_hub = hub.predict(Z_va) * d_va

        # 2. Hybrid: Clean Huber base (handles smooth trend + distance + eq + quarter) + LGBM on residual
        # Notice LGBM does NOT need t_years (so it never fails to extrapolate linear trend!)
        lgb_cols = [c for c in X_tr.columns if not c.startswith("doy_") and c != "t_years"]
        res_tr = rpm_tr - hub.predict(Z_tr)
        gbm_res = lgb.LGBMRegressor(
            objective="huber", alpha=0.08, n_estimators=400, learning_rate=0.03,
            num_leaves=23, max_depth=5, min_child_samples=80,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
            reg_alpha=2.0, reg_lambda=20.0, random_state=SEED, n_jobs=-1, verbose=-1,
        ).fit(X_tr[lgb_cols], res_tr, sample_weight=d_tr)
        p_hyb = (hub.predict(Z_va) + gbm_res.predict(X_va[lgb_cols])) * d_va

        # 3. Standalone LGBM with quarter features (no t_years)
        gbm_solo = lgb.LGBMRegressor(
            objective="huber", alpha=0.15, n_estimators=500, learning_rate=0.03,
            num_leaves=31, max_depth=6, min_child_samples=80,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
            reg_alpha=1.0, reg_lambda=10.0, random_state=SEED, n_jobs=-1, verbose=-1,
        ).fit(X_tr[lgb_cols], rpm_tr, sample_weight=d_tr)
        p_solo = gbm_solo.predict(X_va[lgb_cols]) * d_va

        print(f"\n=== {fname} ===")
        for label, pred in [("RichHuber+Qtr", p_hub), ("Hybrid_Huber+LGB", p_hyb), ("LGB_Qtr_noTrend", p_solo)]:
            m = eval_metrics(y_va, pred)
            print(f"  {label:18s} MAE={m['mae']:7.2f}  MedAE={m['medae']:6.2f}  RMSE={m['rmse']:7.2f}  R2={m['r2']:.4f}  MAPE={m['mape']*100:5.2f}%")


if __name__ == "__main__":
    main()
