from __future__ import annotations

import json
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


def build_matrix(X: pd.DataFrame, doy_mode: str = "none") -> np.ndarray:
    cols = [
        "distance", "log_distance", "inv_distance", "sqrt_distance",
        "weight_tons", "weight_per_mile", "market_index",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "delta_lat", "delta_lon", "abs_delta_lat", "abs_delta_lon",
        "haversine_miles", "circuity",
        "bearing_sin", "bearing_cos",
        "is_weekend", "dow_sin", "dow_cos",
        "eq_flatbed", "eq_reefer",
    ]
    if doy_mode == "doy1":
        cols = cols + ["doy_sin1", "doy_cos1"]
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
        X["is_weekend"].to_numpy(),
    ])
    eq_inter = np.hstack([eq[:, [i]] * inter_vars for i in range(eq.shape[1])])
    return np.hstack([B, geo_quad, eq_inter])


def run_fold(tr: pd.DataFrame, va: pd.DataFrame, doy_mode: str) -> dict:
    prep = FoldPreprocessor(include_quote_signal=False, include_te=False).fit(tr)
    X_tr = prep.transform(tr)
    X_va = prep.transform(va)
    y_tr = tr["posted_rate"].to_numpy()
    d_tr = tr["distance"].to_numpy()
    rpm_tr = y_tr / d_tr
    y_va = va["posted_rate"].to_numpy()
    d_va = va["distance"].to_numpy()

    Z_tr = build_matrix(X_tr, doy_mode=doy_mode)
    Z_va = build_matrix(X_va, doy_mode=doy_mode)

    hub = Pipeline([
        ("sc", StandardScaler()),
        ("m", HuberRegressor(alpha=10.0, epsilon=1.25, max_iter=1000, tol=1e-4)),
    ]).fit(Z_tr, rpm_tr, m__sample_weight=d_tr)
    p_hub = hub.predict(Z_va) * d_va

    # LightGBM without doy leakage (select cols matching doy_mode)
    lgb_cols = [c for c in X_tr.columns if doy_mode == "doy1" or not c.startswith("doy_")]
    if doy_mode == "doy1":
        lgb_cols = [c for c in lgb_cols if not c.endswith("2")]
    gbm = lgb.LGBMRegressor(
        objective="huber", alpha=0.15, n_estimators=500, learning_rate=0.03,
        num_leaves=31, max_depth=6, min_child_samples=80,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_alpha=1.0, reg_lambda=10.0, random_state=SEED, n_jobs=-1, verbose=-1,
    ).fit(X_tr[lgb_cols], rpm_tr, sample_weight=d_tr)
    p_gbm = gbm.predict(X_va[lgb_cols]) * d_va

    # Hybrid: RichHuber + LGBM residual on geo/route/equipment residuals
    res_tr = rpm_tr - hub.predict(Z_tr)
    hyb_gbm = lgb.LGBMRegressor(
        objective="huber", alpha=0.10, n_estimators=300, learning_rate=0.03,
        num_leaves=23, max_depth=5, min_child_samples=100,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_alpha=2.0, reg_lambda=20.0, random_state=SEED, n_jobs=-1, verbose=-1,
    ).fit(X_tr[lgb_cols], res_tr, sample_weight=d_tr)
    p_hyb = (hub.predict(Z_va) + hyb_gbm.predict(X_va[lgb_cols])) * d_va

    return {
        "RichHuber": eval_metrics(y_va, p_hub),
        "LGB_Huber": eval_metrics(y_va, p_gbm),
        "Hybrid_Huber_LGB": eval_metrics(y_va, p_hyb),
        "Blend_50_50": eval_metrics(y_va, 0.5 * p_hub + 0.5 * p_gbm),
        "Blend_70_30": eval_metrics(y_va, 0.7 * p_hub + 0.3 * p_gbm),
    }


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

    out = {}
    for doy_mode in ["none", "doy1"]:
        print(f"\n================ DOY MODE: {doy_mode} ================", flush=True)
        out[doy_mode] = {}
        for fname, tr, va in folds:
            res = run_fold(tr, va, doy_mode=doy_mode)
            out[doy_mode][fname] = res
            print(f"  {fname}:", flush=True)
            for mname, m in res.items():
                print(f"    {mname:18s} MAE={m['mae']:7.2f}  MedAE={m['medae']:6.2f}  RMSE={m['rmse']:7.2f}  R2={m['r2']:.4f}  MAPE={m['mape']*100:5.2f}%", flush=True)

    (ROOT / "reports" / "seasonal_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
