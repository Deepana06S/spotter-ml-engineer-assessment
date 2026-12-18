from __future__ import annotations

from pathlib import Path

import pandas as pd
from experiment_models import FoldPreprocessor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    tr = df[df["date_dt"] < "2025-10-01"].copy()
    va = df[df["date_dt"] >= "2025-10-01"].copy()

    prep = FoldPreprocessor(include_quote_signal=False, include_te=False).fit(tr)
    X_tr = prep.transform(tr)
    X_va = prep.transform(va)
    y_tr = tr["posted_rate"].to_numpy()
    d_tr = tr["distance"].to_numpy()
    y_va = va["posted_rate"].to_numpy()
    d_va = va["distance"].to_numpy()

    model = Pipeline([
        ("sc", StandardScaler()),
        ("m", HuberRegressor(max_iter=1000, alpha=1.0, epsilon=1.35)),
    ])
    model.fit(X_tr, y_tr / d_tr, m__sample_weight=d_tr)
    pred_rpm = model.predict(X_va)
    pred_rate = pred_rpm * d_va

    va["pred_rate"] = pred_rate
    va["pred_rpm"] = pred_rpm
    va["true_rpm"] = y_va / d_va
    va["err_rate"] = va["posted_rate"] - va["pred_rate"]
    va["err_rpm"] = va["true_rpm"] - va["pred_rpm"]
    va["abs_err_rate"] = va["err_rate"].abs()

    norm = va[(va["true_rpm"] >= 1.0) & (va["true_rpm"] <= 3.8)]
    print(f"All Oct (n={len(va)}): MAE={mean_absolute_error(y_va, pred_rate):.2f}, MedAE={median_absolute_error(y_va, pred_rate):.2f}, RMSE={root_mean_squared_error(y_va, pred_rate):.2f}, R2={r2_score(y_va, pred_rate):.4f}")
    print(f"Normal Oct (n={len(norm)}): MAE={mean_absolute_error(norm['posted_rate'], norm['pred_rate']):.2f}, MedAE={median_absolute_error(norm['posted_rate'], norm['pred_rate']):.2f}, RMSE={root_mean_squared_error(norm['posted_rate'], norm['pred_rate']):.2f}, R2={r2_score(norm['posted_rate'], norm['pred_rate']):.4f}")

    print("\n=== RESIDUALS BY EQUIPMENT (normal rows) ===")
    print(norm.groupby("equipment")[["err_rpm", "err_rate", "abs_err_rate"]].agg(["mean", "median"]))

    print("\n=== RESIDUALS BY DISTANCE BIN x EQUIPMENT (mean err_rpm, normal rows) ===")
    norm = norm.copy()
    norm["dist_bin"] = pd.cut(norm["distance"], bins=[0, 250, 500, 900, 1500, 2500, 4000])
    print(norm.pivot_table(index="dist_bin", columns="equipment", values="err_rpm", aggfunc="median", observed=False).round(4))

    print("\n=== RESIDUALS BY DAY OF WEEK (normal rows) ===")
    norm["dow"] = norm["date_dt"].dt.day_of_week
    print(norm.groupby("dow")[["err_rpm", "abs_err_rate"]].agg(["mean", "median"]).round(4))

    print("\n=== TOP 10 CITY RESIDUAL BIAS (pickup, normal rows) ===")
    p_res = norm.groupby("pickup")["err_rpm"].agg(["count", "median", "mean"]).sort_values("median")
    print("Most negative pickup bias:\n", p_res.head(5))
    print("Most positive pickup bias:\n", p_res.tail(5))

    print("\n=== CORRELATION OF err_rpm WITH FEATURES (normal rows) ===")
    num_feats = ["distance", "inv_distance", "log_distance", "weight", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "haversine_miles", "circuity", "bearing_sin", "bearing_cos"]
    corrs = X_va.loc[norm.index, num_feats].corrwith(norm["err_rpm"])
    print(corrs.sort_values().round(4))

    # Print top coefficients of HuberRegressor
    coefs = pd.Series(model.named_steps["m"].coef_, index=X_tr.columns).sort_values(key=abs, ascending=False)
    print("\n=== TOP 15 HUBER COEFFICIENTS (standardized) ===")
    print(coefs.head(15).round(5))


if __name__ == "__main__":
    main()
