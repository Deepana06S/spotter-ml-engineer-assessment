from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    ang = np.arctan2(x, y)
    return np.sin(ang), np.cos(ang)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.clip(y_pred, 1.0, None)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


class FoldPreprocessor:
    """Leakage-free preprocessor fitted strictly on a training fold."""

    def __init__(self, include_quote_signal: bool = False, include_te: bool = False):
        self.include_quote_signal = include_quote_signal
        self.include_te = include_te
        self.weight_medians_: dict[str, float] = {}
        self.global_weight_median_: float = 31400.0
        self.mi_imputer_: Pipeline | None = None
        self.global_mi_median_: float = 1.0
        self.city_coords_: dict[str, tuple[float, float]] = {}
        self.pickup_te_: dict[str, float] = {}
        self.delivery_te_: dict[str, float] = {}
        self.global_rpm_mean_: float = 2.2

    @staticmethod
    def _calendar_df(dt: pd.Series) -> pd.DataFrame:
        doy = dt.dt.day_of_year.to_numpy(dtype=float)
        dow = dt.dt.day_of_week.to_numpy(dtype=float)
        return pd.DataFrame({
            "doy_sin1": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos1": np.cos(2 * np.pi * doy / 365.25),
            "doy_sin2": np.sin(4 * np.pi * doy / 365.25),
            "doy_cos2": np.cos(4 * np.pi * doy / 365.25),
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
            "dow": dow,
        })

    def fit(self, df: pd.DataFrame) -> FoldPreprocessor:
        work = df.copy()
        work["weight_clean"] = work["weight"].abs()
        self.global_weight_median_ = float(work["weight_clean"].median())
        self.weight_medians_ = (
            work.groupby("equipment")["weight_clean"].median().to_dict()
        )

        # City coordinates lookup from training fold
        for col_city, col_lat, col_lon in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            if col_lat in work.columns and col_lon in work.columns:
                grouped = work.groupby(col_city)[[col_lat, col_lon]].median()
                for city, row in grouped.iterrows():
                    self.city_coords_[str(city)] = (float(row[col_lat]), float(row[col_lon]))

        # Market index calendar imputer fitted strictly on non-null training rows
        dt = pd.to_datetime(work["date"])
        mi_valid = work["market_index"].notna()
        self.global_mi_median_ = float(work["market_index"].median())
        if mi_valid.sum() > 50:
            cal_X = self._calendar_df(dt[mi_valid])
            ct = ColumnTransformer([
                ("dow_ohe", OneHotEncoder(handle_unknown="ignore"), ["dow"]),
                ("num", "passthrough", ["doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2"]),
            ])
            self.mi_imputer_ = Pipeline([("ct", ct), ("ridge", Ridge(alpha=10.0))])
            self.mi_imputer_.fit(cal_X, work.loc[mi_valid, "market_index"].to_numpy())

        if self.include_te and "posted_rate" in work.columns:
            rpm = work["posted_rate"] / work["distance"]
            # Trim extreme outliers for TE stability
            rpm_trim = rpm.clip(1.0, 3.8)
            self.global_rpm_mean_ = float(rpm_trim.mean())
            smooth = 30.0
            for col_name, target_dict in [("pickup", self.pickup_te_), ("delivery", self.delivery_te_)]:
                stats = rpm_trim.groupby(work[col_name]).agg(["count", "mean"])
                for city, r in stats.iterrows():
                    target_dict[str(city)] = float(
                        (r["count"] * r["mean"] + smooth * self.global_rpm_mean_) / (r["count"] + smooth)
                    )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        dt = pd.to_datetime(work["date"])

        # Coordinates fallback if absent
        if "pickup_lat" not in work.columns:
            work["pickup_lat"] = work["pickup"].map(lambda c: self.city_coords_[c][0])
            work["pickup_lon"] = work["pickup"].map(lambda c: self.city_coords_[c][1])
        if "delivery_lat" not in work.columns:
            work["delivery_lat"] = work["delivery"].map(lambda c: self.city_coords_[c][0])
            work["delivery_lon"] = work["delivery"].map(lambda c: self.city_coords_[c][1])

        # Clean weight
        w_abs = work["weight"].abs()
        w_missing = w_abs.isna().astype(float)
        equip_med = work["equipment"].map(self.weight_medians_).fillna(self.global_weight_median_)
        w_clean = w_abs.fillna(equip_med)

        # Clean market_index
        cal_df = self._calendar_df(dt)
        if "market_index" in work.columns:
            mi = work["market_index"].copy()
        else:
            mi = pd.Series(np.nan, index=work.index, dtype=float)
        if mi.isna().any():
            if self.mi_imputer_ is not None:
                pred_mi = pd.Series(self.mi_imputer_.predict(cal_df), index=work.index)
                mi = mi.fillna(pred_mi)
            else:
                mi = mi.fillna(self.global_mi_median_)

        dist = work["distance"].to_numpy(dtype=float)
        plat = work["pickup_lat"].to_numpy(dtype=float)
        plon = work["pickup_lon"].to_numpy(dtype=float)
        dlat = work["delivery_lat"].to_numpy(dtype=float)
        dlon = work["delivery_lon"].to_numpy(dtype=float)

        hav = haversine_miles(plat, plon, dlat, dlon)
        b_sin, b_cos = bearing_sin_cos(plat, plon, dlat, dlon)

        feats = pd.DataFrame({
            "distance": dist,
            "log_distance": np.log1p(dist),
            "inv_distance": 1.0 / np.maximum(dist, 1.0),
            "sqrt_distance": np.sqrt(dist),
            "weight": w_clean.to_numpy(dtype=float),
            "weight_missing": w_missing.to_numpy(dtype=float),
            "weight_tons": w_clean.to_numpy(dtype=float) / 2000.0,
            "weight_per_mile": w_clean.to_numpy(dtype=float) / np.maximum(dist, 1.0),
            "market_index": mi.to_numpy(dtype=float),
            "pickup_lat": plat,
            "pickup_lon": plon,
            "delivery_lat": dlat,
            "delivery_lon": dlon,
            "delta_lat": dlat - plat,
            "delta_lon": dlon - plon,
            "abs_delta_lat": np.abs(dlat - plat),
            "abs_delta_lon": np.abs(dlon - plon),
            "mid_lat": 0.5 * (plat + dlat),
            "mid_lon": 0.5 * (plon + dlon),
            "haversine_miles": hav,
            "circuity": dist / np.maximum(hav, 1.0),
            "bearing_sin": b_sin,
            "bearing_cos": b_cos,
            "dow": dt.dt.day_of_week.to_numpy(dtype=float),
            "dom": dt.dt.day.to_numpy(dtype=float),
            "is_weekend": (dt.dt.day_of_week >= 5).astype(float).to_numpy(),
            "doy_sin1": cal_df["doy_sin1"].to_numpy(),
            "doy_cos1": cal_df["doy_cos1"].to_numpy(),
            "doy_sin2": cal_df["doy_sin2"].to_numpy(),
            "doy_cos2": cal_df["doy_cos2"].to_numpy(),
            "dow_sin": cal_df["dow_sin"].to_numpy(),
            "dow_cos": cal_df["dow_cos"].to_numpy(),
            "eq_dry_van": (work["equipment"] == "Dry Van").astype(float).to_numpy(),
            "eq_flatbed": (work["equipment"] == "Flatbed").astype(float).to_numpy(),
            "eq_reefer": (work["equipment"] == "Reefer").astype(float).to_numpy(),
        }, index=work.index)

        if self.include_te:
            feats["pickup_te"] = work["pickup"].map(self.pickup_te_).fillna(self.global_rpm_mean_).to_numpy()
            feats["delivery_te"] = work["delivery"].map(self.delivery_te_).fillna(self.global_rpm_mean_).to_numpy()

        if self.include_quote_signal and "quote_signal" in work.columns:
            feats["quote_signal"] = work["quote_signal"].to_numpy(dtype=float)
            feats["qs_x_dist"] = feats["quote_signal"] * feats["distance"]

        return feats


def run_model_suite(train_df: pd.DataFrame, val_df: pd.DataFrame, include_qs: bool = False, include_te: bool = False) -> list[dict]:
    prep = FoldPreprocessor(include_quote_signal=include_qs, include_te=include_te).fit(train_df)
    X_tr = prep.transform(train_df)
    X_va = prep.transform(val_df)
    y_tr = train_df["posted_rate"].to_numpy(dtype=float)
    y_va = val_df["posted_rate"].to_numpy(dtype=float)
    d_tr = train_df["distance"].to_numpy(dtype=float)
    d_va = val_df["distance"].to_numpy(dtype=float)
    rpm_tr = y_tr / d_tr

    results = []

    def record(name: str, target_mode: str, pred: np.ndarray, elapsed: float):
        m = eval_metrics(y_va, pred)
        m["model"] = name
        m["target_mode"] = target_mode
        m["include_qs"] = include_qs
        m["include_te"] = include_te
        m["seconds"] = round(elapsed, 2)
        results.append(m)
        print(f"  [{name:32s} | {target_mode:10s}] MAE={m['mae']:7.2f}  MedAE={m['medae']:6.2f}  RMSE={m['rmse']:7.2f}  R2={m['r2']:.4f}  MAPE={m['mape']*100:5.2f}%  ({elapsed:.1f}s)")

    # 0. Baseline: Equipment median RPM * distance
    t0 = time.time()
    eq_med_rpm = (train_df["posted_rate"] / train_df["distance"]).groupby(train_df["equipment"]).median().to_dict()
    pred_base = val_df["equipment"].map(eq_med_rpm).to_numpy() * d_va
    record("Baseline_EquipMedianRPM", "rpm", pred_base, time.time() - t0)

    # 1. Ridge on raw rate and on rpm
    t0 = time.time()
    ridge_rate = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))]).fit(X_tr, y_tr)
    record("Ridge", "rate", ridge_rate.predict(X_va), time.time() - t0)

    t0 = time.time()
    ridge_rpm = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))]).fit(X_tr, rpm_tr)
    record("Ridge", "rpm", ridge_rpm.predict(X_va) * d_va, time.time() - t0)

    # 2. HuberRegressor on rpm (robust to outliers!)
    t0 = time.time()
    huber_rpm = Pipeline([("sc", StandardScaler()), ("m", HuberRegressor(max_iter=500, alpha=1.0))]).fit(X_tr, rpm_tr)
    record("HuberRegressor", "rpm", huber_rpm.predict(X_va) * d_va, time.time() - t0)

    # 3. RandomForest & ExtraTrees (lightweight for benchmarking)
    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=120, max_depth=16, min_samples_leaf=8, n_jobs=-1, random_state=SEED)
    rf.fit(X_tr, rpm_tr)
    record("RandomForest", "rpm", rf.predict(X_va) * d_va, time.time() - t0)

    t0 = time.time()
    et = ExtraTreesRegressor(n_estimators=120, max_depth=18, min_samples_leaf=8, n_jobs=-1, random_state=SEED)
    et.fit(X_tr, rpm_tr)
    record("ExtraTrees", "rpm", et.predict(X_va) * d_va, time.time() - t0)

    # 4. HistGradientBoostingRegressor (L2 vs L1 on rpm and rate)
    t0 = time.time()
    hgb_l2_rate = HistGradientBoostingRegressor(loss="squared_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=25, random_state=SEED)
    hgb_l2_rate.fit(X_tr, y_tr)
    record("HistGB_L2", "rate", hgb_l2_rate.predict(X_va), time.time() - t0)

    t0 = time.time()
    hgb_l1_rpm = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=25, random_state=SEED)
    hgb_l1_rpm.fit(X_tr, rpm_tr, sample_weight=d_tr)
    record("HistGB_L1_DistWt", "rpm", hgb_l1_rpm.predict(X_va) * d_va, time.time() - t0)

    # 5. LightGBM variants
    t0 = time.time()
    lgb_l2_rate = lgb.LGBMRegressor(objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=63, subsample_for_bin=50000, colsample_bytree=0.85, subsample=0.85, subsample_freq=1, min_child_samples=25, random_state=SEED, n_jobs=-1, verbose=-1)
    lgb_l2_rate.fit(X_tr, y_tr)
    record("LightGBM_L2", "rate", lgb_l2_rate.predict(X_va), time.time() - t0)

    t0 = time.time()
    lgb_l2_rpm = lgb.LGBMRegressor(objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1, min_child_samples=25, random_state=SEED, n_jobs=-1, verbose=-1)
    lgb_l2_rpm.fit(X_tr, rpm_tr)
    record("LightGBM_L2", "rpm", lgb_l2_rpm.predict(X_va) * d_va, time.time() - t0)

    t0 = time.time()
    lgb_l1_rpm = lgb.LGBMRegressor(objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1, min_child_samples=25, random_state=SEED, n_jobs=-1, verbose=-1)
    lgb_l1_rpm.fit(X_tr, rpm_tr, sample_weight=d_tr)
    record("LightGBM_L1_DistWt", "rpm", lgb_l1_rpm.predict(X_va) * d_va, time.time() - t0)

    t0 = time.time()
    lgb_huber_rpm = lgb.LGBMRegressor(objective="huber", alpha=0.25, n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1, min_child_samples=25, random_state=SEED, n_jobs=-1, verbose=-1)
    lgb_huber_rpm.fit(X_tr, rpm_tr, sample_weight=d_tr)
    record("LightGBM_Huber_DistWt", "rpm", lgb_huber_rpm.predict(X_va) * d_va, time.time() - t0)

    t0 = time.time()
    lgb_log = lgb.LGBMRegressor(objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1, min_child_samples=25, random_state=SEED, n_jobs=-1, verbose=-1)
    lgb_log.fit(X_tr, np.log(y_tr))
    record("LightGBM_L1", "log_rate", np.exp(lgb_log.predict(X_va)), time.time() - t0)

    # 6. XGBoost variants
    t0 = time.time()
    xgb_l2_rpm = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=500, learning_rate=0.05, max_depth=7, colsample_bytree=0.85, subsample=0.85, min_child_weight=20, random_state=SEED, n_jobs=-1, tree_method="hist")
    xgb_l2_rpm.fit(X_tr, rpm_tr)
    record("XGBoost_L2", "rpm", xgb_l2_rpm.predict(X_va) * d_va, time.time() - t0)

    t0 = time.time()
    xgb_huber_rpm = xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=0.25, n_estimators=500, learning_rate=0.05, max_depth=7, colsample_bytree=0.85, subsample=0.85, min_child_weight=20, random_state=SEED, n_jobs=-1, tree_method="hist")
    xgb_huber_rpm.fit(X_tr, rpm_tr, sample_weight=d_tr)
    record("XGBoost_Huber_DistWt", "rpm", xgb_huber_rpm.predict(X_va) * d_va, time.time() - t0)

    t0 = time.time()
    xgb_l1_rpm = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=500, learning_rate=0.05, max_depth=7, colsample_bytree=0.85, subsample=0.85, min_child_weight=20, random_state=SEED, n_jobs=-1, tree_method="hist")
    xgb_l1_rpm.fit(X_tr, rpm_tr, sample_weight=d_tr)
    record("XGBoost_L1_DistWt", "rpm", xgb_l1_rpm.predict(X_va) * d_va, time.time() - t0)

    return results


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])

    all_results: dict = {}

    # Experiment 1: Quote-signal trap ablation on Jan-Sep -> Oct and Jan-Jul -> Aug
    print("=== EXP 1: QUOTE_SIGNAL ABLATION (Jan-Sep -> Oct) ===")
    tr_oct = df[df["date_dt"] < "2025-10-01"]
    va_oct = df[df["date_dt"] >= "2025-10-01"]

    prep_qs = FoldPreprocessor(include_quote_signal=True).fit(tr_oct)
    m_qs = lgb.LGBMRegressor(objective="regression_l1", n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=SEED, n_jobs=-1, verbose=-1)
    m_qs.fit(prep_qs.transform(tr_oct), tr_oct["posted_rate"] / tr_oct["distance"], sample_weight=tr_oct["distance"])
    p_qs_oct = m_qs.predict(prep_qs.transform(va_oct)) * va_oct["distance"].to_numpy()
    res_qs_oct = eval_metrics(va_oct["posted_rate"].to_numpy(), p_qs_oct)
    print("  With quote_signal (Oct):", res_qs_oct)

    # Also test on Aug (noise regime just like Nov-Dec!)
    tr_aug = df[df["date_dt"] < "2025-08-01"]
    va_aug = df[(df["date_dt"] >= "2025-08-01") & (df["date_dt"] < "2025-09-01")]
    prep_qs_aug = FoldPreprocessor(include_quote_signal=True).fit(tr_aug)
    m_qs_aug = lgb.LGBMRegressor(objective="regression_l1", n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=SEED, n_jobs=-1, verbose=-1)
    m_qs_aug.fit(prep_qs_aug.transform(tr_aug), tr_aug["posted_rate"] / tr_aug["distance"], sample_weight=tr_aug["distance"])
    p_qs_aug = m_qs_aug.predict(prep_qs_aug.transform(va_aug)) * va_aug["distance"].to_numpy()
    res_qs_aug = eval_metrics(va_aug["posted_rate"].to_numpy(), p_qs_aug)
    print("  With quote_signal (Aug):", res_qs_aug)
    all_results["quote_signal_trap"] = {"oct": res_qs_oct, "aug": res_qs_aug}

    # Experiment 2: Full model benchmark on Primary 1-Month Holdout (Jan-Sep -> Oct)
    print("\n=== EXP 2: PRIMARY HOLDOUT BENCHMARK (Jan-Sep -> Oct, NO quote_signal) ===")
    all_results["primary_oct_no_te"] = run_model_suite(tr_oct, va_oct, include_qs=False, include_te=False)

    # Experiment 3: Check if Target Encoding helps or hurts (both normal Oct & Unseen-City Oct)
    print("\n=== EXP 3: TARGET ENCODING & UNSEEN-CITY STRESS TEST ===")
    prep_te = FoldPreprocessor(include_quote_signal=False, include_te=True).fit(tr_oct)
    m_te = lgb.LGBMRegressor(objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1, min_child_samples=25, random_state=SEED, n_jobs=-1, verbose=-1)
    m_te.fit(prep_te.transform(tr_oct), tr_oct["posted_rate"] / tr_oct["distance"], sample_weight=tr_oct["distance"])
    res_te_oct = eval_metrics(va_oct["posted_rate"].to_numpy(), m_te.predict(prep_te.transform(va_oct)) * va_oct["distance"].to_numpy())
    print("  LightGBM_L1_DistWt + CityTE (All Oct):", res_te_oct)

    # Unseen-city stress test: drop 8 cities from Jan-Sep training, eval on Oct rows involving those 8 cities
    rng = np.random.default_rng(SEED)
    heldout_cities = set(rng.choice(sorted(df["pickup"].unique()), size=8, replace=False))
    tr_unseen = tr_oct[~tr_oct["pickup"].isin(heldout_cities) & ~tr_oct["delivery"].isin(heldout_cities)]
    va_unseen = va_oct[va_oct["pickup"].isin(heldout_cities) | va_oct["delivery"].isin(heldout_cities)]

    for use_te_flag in [False, True]:
        p_u = FoldPreprocessor(include_quote_signal=False, include_te=use_te_flag).fit(tr_unseen)
        m_u = lgb.LGBMRegressor(objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.85, subsample=0.85, subsample_freq=1, min_child_samples=25, random_state=SEED, n_jobs=-1, verbose=-1)
        m_u.fit(p_u.transform(tr_unseen), tr_unseen["posted_rate"] / tr_unseen["distance"], sample_weight=tr_unseen["distance"])
        res_u = eval_metrics(va_unseen["posted_rate"].to_numpy(), m_u.predict(p_u.transform(va_unseen)) * va_unseen["distance"].to_numpy())
        print(f"  Unseen-City Stress Test (use_te={use_te_flag}, n_val={len(va_unseen)}):", res_u)
        all_results[f"unseen_city_te_{use_te_flag}"] = res_u

    all_results["oct_with_te"] = res_te_oct
    all_results["heldout_stress_cities"] = sorted(heldout_cities)

    out_path = ROOT / "reports" / "model_experiments.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print("\nSaved experiment results to", out_path)


if __name__ == "__main__":
    main()
