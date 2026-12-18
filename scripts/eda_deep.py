from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def haversine_miles(lat1, lon1, lat2, lon2):
    r = 3958.7613
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def main() -> None:
    train = pd.read_csv(ROOT / "train-test.csv")
    val = pd.read_csv(ROOT / "validation.csv")
    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    train["month"] = train["date_dt"].dt.to_period("M").astype(str)
    val["month"] = val["date_dt"].dt.to_period("M").astype(str)
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["hav"] = haversine_miles(train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"])
    val["hav"] = haversine_miles(val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"])
    train["circuity"] = train["distance"] / train["hav"]
    val["circuity"] = val["distance"] / val["hav"]

    # 1. Inspect negative/zero weights
    neg_w_tr = train[train["weight"] <= 0]["weight"]
    neg_w_va = val[val["weight"] <= 0]["weight"]
    print("=== NEGATIVE / ZERO WEIGHTS ===")
    print("Train <=0 count:", len(neg_w_tr), " ==0 count:", int((train["weight"] == 0).sum()), " <0 count:", int((train["weight"] < 0).sum()))
    print("Train <0 min/max/quantiles:", neg_w_tr.describe().to_dict())
    print("Train <0 by month:", train[train["weight"] < 0].groupby("month").size().to_dict())
    print("Val <=0 count:", len(neg_w_va), " ==0 count:", int((val["weight"] == 0).sum()), " <0 count:", int((val["weight"] < 0).sum()))
    print("Val <0 min/max/quantiles:", neg_w_va.describe().to_dict())
    print("Val <0 by month:", val[val["weight"] < 0].groupby("month").size().to_dict())
    # Compare posted_rate/rpm of negative weight vs positive weight of same abs magnitude
    train["abs_weight"] = train["weight"].abs()
    print("Train mean rpm when weight < 0:", train[train["weight"] < 0]["rpm"].mean(), "vs weight > 0:", train[train["weight"] > 0]["rpm"].mean())
    print("Train corr(weight, rpm) where weight>0:", train[train["weight"] > 0][["weight", "rpm"]].corr().iloc[0, 1])

    # 2. Inspect quote_signal by month!
    print("\n=== QUOTE SIGNAL BY MONTH (TRAIN) ===")
    for m, g in train.groupby("month"):
        corr_rpm = g[["quote_signal", "rpm"]].corr().iloc[0, 1]
        mae_qs = (g["posted_rate"] - g["quote_signal"] * g["distance"]).abs().mean()
        med_ae_qs = (g["posted_rate"] - g["quote_signal"] * g["distance"]).abs().median()
        print(f"{m}: n={len(g)}, corr(qs,rpm)={corr_rpm:.4f}, qs_mean={g['quote_signal'].mean():.4f}, qs_std={g['quote_signal'].std():.4f}, rpm_mean={g['rpm'].mean():.4f}, MAE(qs*dist)={mae_qs:.2f}, MedAE(qs*dist)={med_ae_qs:.2f}")

    print("\n=== QUOTE SIGNAL BY MONTH (VAL) ===")
    for m, g in val.groupby("month"):
        corr_dist = g[["quote_signal", "distance"]].corr().iloc[0, 1]
        corr_mi = g[["quote_signal", "market_index"]].corr().iloc[0, 1]
        print(f"{m}: n={len(g)}, qs_mean={g['quote_signal'].mean():.4f}, qs_std={g['quote_signal'].std():.4f}, corr(qs,dist)={corr_dist:.4f}, corr(qs,mi)={corr_mi:.4f}")
    # Check quote_signal vs equipment in val vs train
    print("\n=== QUOTE SIGNAL BY EQUIPMENT IN VAL vs TRAIN ===")
    print("Train:", train.groupby("equipment")["quote_signal"].agg(["mean", "std"]).to_dict())
    print("Val:", val.groupby("equipment")["quote_signal"].agg(["mean", "std"]).to_dict())
    print("Train Oct:", train[train["month"] == "2025-10"].groupby("equipment")["quote_signal"].agg(["mean", "std"]).to_dict())

    # 3. Inspect RPM outliers and posted_rate outliers!
    print("\n=== RPM / RATE OUTLIERS ===")
    for thresh_lo, thresh_hi in [(0.8, 4.0), (1.0, 3.8), (1.1, 3.5)]:
        n_lo = int((train["rpm"] < thresh_lo).sum())
        n_hi = int((train["rpm"] > thresh_hi).sum())
        print(f"RPM < {thresh_lo}: {n_lo} ({n_lo/len(train)*100:.2f}%), RPM > {thresh_hi}: {n_hi} ({n_hi/len(train)*100:.2f}%)")
    print("Top 15 highest RPM rows:")
    print(train.nlargest(15, "rpm")[["date", "pickup", "delivery", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate", "rpm", "circuity"]].to_string())
    print("\nTop 15 lowest RPM rows:")
    print(train.nsmallest(15, "rpm")[["date", "pickup", "delivery", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate", "rpm", "circuity"]].to_string())

    # 4. Inspect circuity outliers (distance / haversine)
    print("\n=== CIRCUITY OUTLIERS ===")
    print("Train circuity > 1.5 count:", int((train["circuity"] > 1.5).sum()), " > 2.0:", int((train["circuity"] > 2.0).sum()))
    print("Val circuity > 1.5 count:", int((val["circuity"] > 1.5).sum()), " > 2.0:", int((val["circuity"] > 2.0).sum()))
    print("Top 10 train circuity:")
    print(train.nlargest(10, "circuity")[["pickup", "delivery", "distance", "hav", "circuity", "posted_rate", "rpm"]].to_string())

    # 5. Inspect unseen cities in val
    unseen_cities = sorted(set(val["pickup"]) - set(train["pickup"]))
    print("\n=== UNSEEN CITIES IN VAL ===")
    for c in unseen_cities:
        sub = val[val["pickup"] == c].iloc[0]
        cnt_p = int((val["pickup"] == c).sum())
        cnt_d = int((val["delivery"] == c).sum())
        print(f"{c}: lat={sub['pickup_lat']}, lon={sub['pickup_lon']}, pickup_n={cnt_p}, delivery_n={cnt_d}")

    # 6. Check market_index relationship with date/day-of-week and RPM
    print("\n=== MARKET INDEX & DOW & RPM ===")
    train["dow"] = train["date_dt"].dt.dayofweek
    print("Train mean by DOW:")
    print(train.groupby("dow")[["rpm", "market_index", "quote_signal", "posted_rate"]].mean().to_string())
    print("\nVal mean by DOW:")
    val["dow"] = val["date_dt"].dt.dayofweek
    print(val.groupby("dow")[["market_index", "quote_signal"]].mean().to_string())

    # Check within-month correlation of market_index and rpm
    print("\nWithin-month corr(market_index, rpm):")
    for m, g in train.groupby("month"):
        print(f"  {m}: corr(mi, rpm)={g[['market_index', 'rpm']].corr().iloc[0,1]:.4f}")

    # 7. Check missingness of weight and market_index in train & val by date/route
    print("\n=== MISSINGNESS CHECK ===")
    print("Train rows with both weight & mi missing:", int((train["weight"].isna() & train["market_index"].isna()).sum()))
    print("Val rows with both weight & mi missing:", int((val["weight"].isna() & val["market_index"].isna()).sum()))
    # Check if market_index is constant per day or varies within a day!
    mi_day_std = train.groupby("date")["market_index"].std()
    print("Within-day std of market_index (mean/max):", float(mi_day_std.mean()), float(mi_day_std.max()))
    print("Sample 2025-01-01 market_index values:", train[train["date"] == "2025-01-01"]["market_index"].head(10).tolist())

    # 8. Check load_id ordering vs date
    print("\n=== LOAD_ID ORDERING ===")
    print("Train is sorted by date:", bool(train["date_dt"].is_monotonic_increasing))
    print("Val is sorted by date:", bool(val["date_dt"].is_monotonic_increasing))


if __name__ == "__main__":
    main()
