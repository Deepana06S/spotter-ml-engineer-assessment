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
from verify_quarter_physics import add_time_features

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def build_orthogonal_linear_matrix(X: pd.DataFrame, include_doy: bool = True) -> np.ndarray:
    """Linear design matrix without exact collinearities so HuberRegressor converges fast."""
    cols = [
        "distance", "log_distance", "inv_distance", "sqrt_distance",
        "weight_tons", "market_index",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "abs_delta_lat", "abs_delta_lon",
        "haversine_miles", "circuity",
        "bearing_sin", "bearing_cos",
        "is_weekend", "dow_sin", "dow_cos",
        "eq_flatbed", "eq_reefer",
        "t_years", "qtr_progress", "qend_exp_7", "qend_exp_14", "month_progress",
    ]
    if include_doy:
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
    ])
    eq_inter = np.hstack([eq[:, [i]] * inter_vars for i in range(eq.shape[1])])
    return np.hstack([B, geo_quad, eq_inter])


def eval_config(folds, include_doy: bool, hub_alpha: float, hub_eps: float, lgb_cfg: dict) -> dict:
    fold_metrics = {}
    for fname, tr, va in folds:
        prep = FoldPreprocessor(include_quote_signal=False, include_te=False).fit(tr)
        X_tr = add_time_features(tr, prep.transform(tr))
        X_va = add_time_features(va, prep.transform(va))
        d_tr = tr["distance"].to_numpy()
        rpm_tr = tr["posted_rate"].to_numpy() / d_tr
        y_va = va["posted_rate"].to_numpy()
        d_va = va["distance"].to_numpy()

        Z_tr = build_orthogonal_linear_matrix(X_tr, include_doy=include_doy)
        Z_va = build_orthogonal_linear_matrix(X_va, include_doy=include_doy)

        hub = Pipeline([
            ("sc", StandardScaler()),
            ("m", HuberRegressor(alpha=hub_alpha, epsilon=hub_eps, max_iter=1500, tol=1e-4)),
        ]).fit(Z_tr, rpm_tr, m__sample_weight=d_tr)
        base_tr = hub.predict(Z_tr)
        base_va = hub.predict(Z_va)

        lgb_cols = [c for c in X_tr.columns if not c.startswith("doy_") and c != "t_years"]
        res_tr = rpm_tr - base_tr
        gbm = lgb.LGBMRegressor(**lgb_cfg, random_state=SEED, n_jobs=-1, verbose=-1)
        gbm.fit(X_tr[lgb_cols], res_tr, sample_weight=d_tr)
        pred = (base_va + gbm.predict(X_va[lgb_cols])) * d_va
        fold_metrics[fname] = eval_metrics(y_va, pred)

    mean_mae = float(np.mean([m["mae"] for m in fold_metrics.values()]))
    mean_medae = float(np.mean([m["medae"] for m in fold_metrics.values()]))
    mean_rmse = float(np.mean([m["rmse"] for m in fold_metrics.values()]))
    return {"folds": fold_metrics, "mean_mae": mean_mae, "mean_medae": mean_medae, "mean_rmse": mean_rmse}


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

    configs = [
        ("doyTrue_L23_n400", True, 15.0, 1.25, dict(objective="huber", alpha=0.08, n_estimators=400, learning_rate=0.03, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=20.0)),
        ("doyFalse_L23_n400", False, 15.0, 1.25, dict(objective="huber", alpha=0.08, n_estimators=400, learning_rate=0.03, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=20.0)),
        ("doyFalse_L31_n600", False, 15.0, 1.25, dict(objective="huber", alpha=0.08, n_estimators=600, learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=60, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_alpha=1.0, reg_lambda=15.0)),
        ("doyFalse_L47_n800_L1", False, 15.0, 1.25, dict(objective="regression_l1", n_estimators=800, learning_rate=0.025, num_leaves=47, max_depth=7, min_child_samples=60, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_alpha=1.0, reg_lambda=15.0)),
        ("doyTrue_L47_n800_Huber", True, 15.0, 1.25, dict(objective="huber", alpha=0.06, n_estimators=800, learning_rate=0.025, num_leaves=47, max_depth=7, min_child_samples=60, subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_alpha=1.0, reg_lambda=15.0)),
    ]

    results = {}
    for name, inc_doy, ha, he, lcfg in configs:
        print(f"\nRunning {name} ...", flush=True)
        r = eval_config(folds, inc_doy, ha, he, lcfg)
        results[name] = r
        print(f"  => MEAN MAE={r['mean_mae']:.2f}, MEAN MedAE={r['mean_medae']:.2f}, MEAN RMSE={r['mean_rmse']:.2f}", flush=True)
        for fn, fm in r["folds"].items():
            print(f"     {fn:18s} MAE={fm['mae']:7.2f}  MedAE={fm['medae']:6.2f}  RMSE={fm['rmse']:7.2f}  R2={fm['r2']:.4f}", flush=True)

    (ROOT / "reports" / "tuning_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
