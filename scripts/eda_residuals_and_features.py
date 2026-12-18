from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train = pd.read_csv(ROOT / "train-test.csv")
    train["date_dt"] = pd.to_datetime(train["date"])
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["is_outlier"] = (train["rpm"] < 1.0) | (train["rpm"] > 3.8)

    print("=== DO OUTLIERS CORRELATE WITH ANY FEATURE? ===")
    print("Outlier rate overall:", train["is_outlier"].mean())
    print("Outlier rate when weight is NaN:", train[train["weight"].isna()]["is_outlier"].mean())
    print("Outlier rate when weight < 0:", train[train["weight"] < 0]["is_outlier"].mean())
    print("Outlier rate when market_index is NaN:", train[train["market_index"].isna()]["is_outlier"].mean())
    print("Outlier rate by equipment:", train.groupby("equipment")["is_outlier"].mean().to_dict())
    print("Mean distance outlier vs normal:", train.groupby("is_outlier")["distance"].mean().to_dict())

    # Check daily mean RPM & market_index around holidays and across months
    gn = train[~train["is_outlier"]].copy()
    daily = gn.groupby("date_dt")[["rpm", "market_index"]].mean()
    print("\n=== TOP 10 HIGHEST RPM DAYS (normal rows) ===")
    print(daily.nlargest(10, "rpm"))
    print("\n=== TOP 10 LOWEST RPM DAYS (normal rows) ===")
    print(daily.nsmallest(10, "rpm"))

    # Check market_index partial correlation with rpm after removing month + dow effects
    gn["dow"] = gn["date_dt"].dt.day_of_week
    gn["month"] = gn["date_dt"].dt.month
    gn["doy"] = gn["date_dt"].dt.dayofyear
    gn["abs_weight"] = gn["weight"].abs()

    # Check Lexington -> Fort Wayne and nearby Midwest lanes by date/dow
    midwest_p = gn[gn["pickup"] == "Lexington"]
    print("\n=== LEXINGTON PICKUP NORMAL RPM BY EQUIPMENT ===")
    print(midwest_p.groupby("equipment")["rpm"].agg(["count", "mean", "std"]))
    print("\n=== FORT WAYNE DELIVERY NORMAL RPM BY EQUIPMENT ===")
    print(gn[gn["delivery"] == "Fort Wayne"].groupby("equipment")["rpm"].agg(["count", "mean", "std"]))

    # Check if market_index is predictable from date features (for Dec missingness)
    mi_df = train.dropna(subset=["market_index"]).copy()
    mi_df["dow"] = mi_df["date_dt"].dt.day_of_week
    mi_df["doy"] = mi_df["date_dt"].dt.dayofyear
    print("\n=== MARKET INDEX BY MONTH & DOW ===")
    print(mi_df.pivot_table(index=mi_df["date_dt"].dt.month, columns="dow", values="market_index", aggfunc="mean").round(3))

    # Check correlation of within-day (market_index - day_mean_mi) with within-day (rpm - day_mean_rpm)
    gn_mi = gn.dropna(subset=["market_index"]).copy()
    gn_mi["mi_day_mean"] = gn_mi.groupby("date")["market_index"].transform("mean")
    gn_mi["mi_dev"] = gn_mi["market_index"] - gn_mi["mi_day_mean"]
    # Also remove distance & equipment effects roughly
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats = ["distance", "abs_weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dow", "doy"]
    X = pd.get_dummies(gn_mi[feats + ["equipment"]], drop_first=False)
    m_no_mi = HistGradientBoostingRegressor(max_iter=100, random_state=42).fit(X, gn_mi["rpm"])
    res_no_mi = gn_mi["rpm"] - m_no_mi.predict(X)
    print("\n=== RESIDUAL CORRELATION WITH MARKET_INDEX ===")
    print("Corr(res_without_mi, market_index):", float(np.corrcoef(res_no_mi, gn_mi["market_index"])[0, 1]))
    print("Corr(res_without_mi, mi_day_mean):", float(np.corrcoef(res_no_mi, gn_mi["mi_day_mean"])[0, 1]))
    print("Corr(res_without_mi, mi_dev):", float(np.corrcoef(res_no_mi, gn_mi["mi_dev"])[0, 1]))


if __name__ == "__main__":
    main()
