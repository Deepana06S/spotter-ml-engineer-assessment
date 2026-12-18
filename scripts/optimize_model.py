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


def build_rich_linear_matrix(X: pd.DataFrame) -> np.ndarray:
    """Create smooth spline + equipment-interaction design matrix for linear/Huber models."""
    base_cols = [
        "distance", "log_distance", "inv_distance", "sqrt_distance",
        "weight_tons", "weight_per_mile", "market_index",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
        "delta_lat", "delta_lon", "abs_delta_lat", "abs_delta_lon",
        "haversine_miles", "circuity",
        "bearing_sin", "bearing_cos",
        "is_weekend", "doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2",
        "dow_sin", "dow_cos",
        "eq_flatbed", "eq_reefer",
    ]
    B = X[base_cols].to_numpy(dtype=float)

    # Smooth 2D geographic quadratics (pickup and delivery surfaces)
    plat = (X["pickup_lat"].to_numpy() - 35.6) / 4.3
    plon = (X["pickup_lon"].to_numpy() + 90.9) / 13.5
    dlat = (X["delivery_lat"].to_numpy() - 35.6) / 4.3
    dlon = (X["delivery_lon"].to_numpy() + 90.9) / 13.5
    geo_quad = np.column_stack([
        plat**2, plon**2, plat * plon,
        dlat**2, dlon**2, dlat * dlon,
        plat * dlat, plon * dlon,
    ])

    # Equipment multiplicative interactions with distance shape, weight, market_index
    eq = X[["eq_flatbed", "eq_reefer"]].to_numpy(dtype=float)
    inter_vars = np.column_stack([
        X["inv_distance"].to_numpy(),
        X["log_distance"].to_numpy(),
        X["market_index"].to_numpy(),
        X["weight_tons"].to_numpy(),
        X["doy_sin1"].to_numpy(),
        X["doy_cos1"].to_numpy(),
        X["is_weekend"].to_numpy(),
    ])
    eq_inter = np.hstack([eq[:, [i]] * inter_vars for i in range(eq.shape[1])])

    return np.hstack([B, geo_quad, eq_inter])


class RichHuberModel:
    def __init__(self, alpha: float = 5.0, epsilon: float = 1.25):
        self.alpha = alpha
        self.epsilon = epsilon
        self.pipe = Pipeline([
            ("sc", StandardScaler()),
            ("m", HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=350, tol=1e-4)),
        ])

    def fit(self, X: pd.DataFrame, y_rpm: np.ndarray, dist: np.ndarray):
        Z = build_rich_linear_matrix(X)
        self.pipe.fit(Z, y_rpm, m__sample_weight=dist)
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(build_rich_linear_matrix(X))


class HybridHuberLGBM:
    """Smooth RichHuber base + heavily regularized LightGBM Huber residual booster."""

    def __init__(self, alpha: float = 5.0, epsilon: float = 1.25, lgb_params: dict | None = None):
        self.base = RichHuberModel(alpha=alpha, epsilon=epsilon)
        default_lgb = dict(
            objective="huber",
            alpha=0.12,
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=23,
            max_depth=6,
            min_child_samples=80,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
        if lgb_params:
            default_lgb.update(lgb_params)
        self.lgb = lgb.LGBMRegressor(**default_lgb)

    def fit(self, X: pd.DataFrame, y_rpm: np.ndarray, dist: np.ndarray, X_es=None, y_rpm_es=None, dist_es=None):
        self.base.fit(X, y_rpm, dist)
        res = y_rpm - self.base.predict_rpm(X)
        if X_es is not None:
            res_es = y_rpm_es - self.base.predict_rpm(X_es)
            self.lgb.fit(
                X, res, sample_weight=dist,
                eval_set=[(X_es, res_es)],
                eval_sample_weight=[dist_es],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        else:
            self.lgb.fit(X, res, sample_weight=dist)
        return self

    def predict_rpm(self, X: pd.DataFrame) -> np.ndarray:
        return self.base.predict_rpm(X) + self.lgb.predict(X)


def evaluate_on_fold(tr: pd.DataFrame, va: pd.DataFrame, include_te: bool = False) -> dict:
    prep = FoldPreprocessor(include_quote_signal=False, include_te=include_te).fit(tr)
    X_tr = prep.transform(tr)
    X_va = prep.transform(va)
    y_tr = tr["posted_rate"].to_numpy()
    d_tr = tr["distance"].to_numpy()
    rpm_tr = y_tr / d_tr
    y_va = va["posted_rate"].to_numpy()
    d_va = va["distance"].to_numpy()

    # Chronological last 10% of tr for early stopping
    n_es = max(1000, int(0.12 * len(tr)))
    tr_sorted_idx = np.argsort(pd.to_datetime(tr["date"]).to_numpy())
    inner_tr_idx = tr_sorted_idx[:-n_es]
    inner_es_idx = tr_sorted_idx[-n_es:]

    out = {}

    # 1. Baseline RichHuber
    for alp, eps in [(5.0, 1.25), (20.0, 1.35)]:
        m = RichHuberModel(alpha=alp, epsilon=eps).fit(X_tr, rpm_tr, d_tr)
        p = m.predict_rpm(X_va) * d_va
        out[f"RichHuber_a{alp}_e{eps}"] = eval_metrics(y_va, p)

    # 2. Regularized standalone LightGBM Huber & L1 (with early stopping)
    for obj, obj_name, extra in [
        ("huber", "LGB_Huber_reg", {"alpha": 0.15}),
        ("regression_l1", "LGB_L1_reg", {}),
    ]:
        gbm = lgb.LGBMRegressor(
            objective=obj,
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            min_child_samples=80,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=10.0,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
            **extra,
        )
        gbm.fit(
            X_tr.iloc[inner_tr_idx], rpm_tr[inner_tr_idx], sample_weight=d_tr[inner_tr_idx],
            eval_set=[(X_tr.iloc[inner_es_idx], rpm_tr[inner_es_idx])],
            eval_sample_weight=[d_tr[inner_es_idx]],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        out[obj_name] = eval_metrics(y_va, gbm.predict(X_va) * d_va)
        out[obj_name]["best_iter"] = int(gbm.best_iteration_)

    # 3. Hybrid RichHuber + LGBM residual booster (with early stopping)
    for leaves, mcs in [(15, 100), (23, 80), (31, 60)]:
        hyb = HybridHuberLGBM(
            alpha=5.0,
            epsilon=1.25,
            lgb_params={"num_leaves": leaves, "min_child_samples": mcs, "n_estimators": 1000},
        )
        hyb.fit(
            X_tr.iloc[inner_tr_idx], rpm_tr[inner_tr_idx], d_tr[inner_tr_idx],
            X_es=X_tr.iloc[inner_es_idx], y_rpm_es=rpm_tr[inner_es_idx], dist_es=d_tr[inner_es_idx],
        )
        # Refit on full tr using best_iteration from early stopping
        best_n = max(20, int(hyb.lgb.best_iteration_ or 200))
        hyb_full = HybridHuberLGBM(
            alpha=5.0,
            epsilon=1.25,
            lgb_params={"num_leaves": leaves, "min_child_samples": mcs, "n_estimators": best_n},
        ).fit(X_tr, rpm_tr, d_tr)
        p_hyb = hyb_full.predict_rpm(X_va) * d_va
        out[f"Hybrid_L{leaves}_M{mcs}"] = eval_metrics(y_va, p_hyb)
        out[f"Hybrid_L{leaves}_M{mcs}"]["best_iter"] = best_n

    # 4. Blend: 0.5 * RichHuber(a=5,e=1.25) + 0.5 * LGB_Huber_reg
    m_hub = RichHuberModel(alpha=5.0, epsilon=1.25).fit(X_tr, rpm_tr, d_tr)
    p_hub = m_hub.predict_rpm(X_va) * d_va
    gbm_best = lgb.LGBMRegressor(
        objective="huber", alpha=0.15, n_estimators=out["LGB_Huber_reg"]["best_iter"],
        learning_rate=0.03, num_leaves=31, max_depth=6, min_child_samples=80,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_alpha=1.0, reg_lambda=10.0, random_state=SEED, n_jobs=-1, verbose=-1,
    ).fit(X_tr, rpm_tr, sample_weight=d_tr)
    p_gbm = gbm_best.predict(X_va) * d_va
    for w in [0.3, 0.5, 0.7]:
        out[f"Blend_Huber{w:.1f}_LGB{1-w:.1f}"] = eval_metrics(y_va, w * p_hub + (1 - w) * p_gbm)

    return out


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])

    folds = [
        ("Fold1_Aug", df[df["date_dt"] < "2025-08-01"], df[(df["date_dt"] >= "2025-08-01") & (df["date_dt"] < "2025-09-01")]),
        ("Fold2_Sep", df[df["date_dt"] < "2025-09-01"], df[(df["date_dt"] >= "2025-09-01") & (df["date_dt"] < "2025-10-01")]),
        ("Fold3_Oct_Primary", df[df["date_dt"] < "2025-10-01"], df[df["date_dt"] >= "2025-10-01"]),
        ("Horizon_2M_SepOct", df[df["date_dt"] < "2025-09-01"], df[df["date_dt"] >= "2025-09-01"]),
    ]

    summary: dict = {}
    for fname, tr, va in folds:
        print(f"\n=== {fname} (train={len(tr)}, val={len(va)}) ===")
        res = evaluate_on_fold(tr, va, include_te=False)
        summary[fname] = res
        for k, m in sorted(res.items(), key=lambda kv: kv[1]["mae"]):
            print(f"  {k:28s} MAE={m['mae']:7.2f}  MedAE={m['medae']:6.2f}  RMSE={m['rmse']:7.2f}  R2={m['r2']:.4f}  MAPE={m['mape']*100:5.2f}%")

    # Also evaluate Unseen-City Stress Test on best models!
    rng = np.random.default_rng(SEED)
    heldout_cities = set(rng.choice(sorted(df["pickup"].unique()), size=8, replace=False))
    tr_oct = df[df["date_dt"] < "2025-10-01"]
    va_oct = df[df["date_dt"] >= "2025-10-01"]
    tr_u = tr_oct[~tr_oct["pickup"].isin(heldout_cities) & ~tr_oct["delivery"].isin(heldout_cities)]
    va_u = va_oct[va_oct["pickup"].isin(heldout_cities) | va_oct["delivery"].isin(heldout_cities)]
    print(f"\n=== Unseen_City_Stress (train={len(tr_u)}, val={len(va_u)}) ===")
    res_u = evaluate_on_fold(tr_u, va_u, include_te=False)
    summary["Unseen_City_Stress"] = res_u
    for k, m in sorted(res_u.items(), key=lambda kv: kv[1]["mae"]):
        print(f"  {k:28s} MAE={m['mae']:7.2f}  MedAE={m['medae']:6.2f}  RMSE={m['rmse']:7.2f}  R2={m['r2']:.4f}  MAPE={m['mape']*100:5.2f}%")

    out_path = ROOT / "reports" / "optimization_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved optimization results to", out_path)


if __name__ == "__main__":
    main()
