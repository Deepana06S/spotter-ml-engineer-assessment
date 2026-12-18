from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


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
    tmpl = pd.read_csv(ROOT / "validation-predictions-template (1).csv")
    dec = pd.read_csv(ROOT / "december-chart-inputs.csv")

    summary: dict = {}

    summary["shapes"] = {
        "train_test": list(train.shape),
        "validation": list(val.shape),
        "template": list(tmpl.shape),
        "december": list(dec.shape),
    }
    summary["dtypes_train"] = {k: str(v) for k, v in train.dtypes.items()}
    summary["dtypes_val"] = {k: str(v) for k, v in val.dtypes.items()}
    summary["missing_train"] = train.isna().sum().to_dict()
    summary["missing_val"] = val.isna().sum().to_dict()
    summary["missing_dec"] = dec.isna().sum().to_dict()

    summary["duplicates"] = {
        "train_exact_rows": int(train.duplicated().sum()),
        "train_without_id": int(train.drop(columns=["load_id"]).duplicated().sum()),
        "train_dup_load_id": int(train["load_id"].duplicated().sum()),
        "val_exact_rows": int(val.duplicated().sum()),
        "val_without_id": int(val.drop(columns=["load_id"]).duplicated().sum()),
        "val_dup_load_id": int(val["load_id"].duplicated().sum()),
        "val_ids_match_template_exact_order": bool((val["load_id"] == tmpl["load_id"]).all()),
    }

    train["date_dt"] = pd.to_datetime(train["date"], errors="coerce")
    val["date_dt"] = pd.to_datetime(val["date"], errors="coerce")
    dec["date_dt"] = pd.to_datetime(dec["date"], errors="coerce")

    summary["dates"] = {
        "train_min": str(train["date_dt"].min().date()),
        "train_max": str(train["date_dt"].max().date()),
        "train_unique_days": int(train["date_dt"].nunique()),
        "train_null_dates": int(train["date_dt"].isna().sum()),
        "val_min": str(val["date_dt"].min().date()),
        "val_max": str(val["date_dt"].max().date()),
        "val_unique_days": int(val["date_dt"].nunique()),
        "val_null_dates": int(val["date_dt"].isna().sum()),
        "dec_min": str(dec["date_dt"].min().date()),
        "dec_max": str(dec["date_dt"].max().date()),
        "dec_unique_days": int(dec["date_dt"].nunique()),
    }

    num_cols_train = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "weight", "market_index", "quote_signal", "posted_rate"]
    summary["numeric_train"] = train[num_cols_train].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()
    num_cols_val = [c for c in num_cols_train if c != "posted_rate"]
    summary["numeric_val"] = val[num_cols_val].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict()

    # Check equipment and locations
    summary["equipment_train"] = train["equipment"].value_counts(dropna=False).to_dict()
    summary["equipment_val"] = val["equipment"].value_counts(dropna=False).to_dict()
    summary["pickup_nunique"] = {"train": int(train["pickup"].nunique()), "val": int(val["pickup"].nunique())}
    summary["delivery_nunique"] = {"train": int(train["delivery"].nunique()), "val": int(val["delivery"].nunique())}
    summary["unseen_in_val"] = {
        "pickup": sorted(set(val["pickup"].dropna()) - set(train["pickup"].dropna())),
        "delivery": sorted(set(val["delivery"].dropna()) - set(train["delivery"].dropna())),
        "equipment": sorted(set(val["equipment"].dropna()) - set(train["equipment"].dropna())),
        "routes": len(set(zip(val["pickup"], val["delivery"], strict=True)) - set(zip(train["pickup"], train["delivery"], strict=True))),
        "val_total_unique_routes": len(set(zip(val["pickup"], val["delivery"], strict=True))),
        "train_total_unique_routes": len(set(zip(train["pickup"], train["delivery"], strict=True))),
    }
    summary["december_in_train"] = {
        "pickup_in_train": "Lexington" in set(train["pickup"]),
        "delivery_in_train": "Fort Wayne" in set(train["delivery"]),
        "route_count_train": int(((train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")).sum()),
        "route_count_val": int(((val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")).sum()),
    }

    # Check coordinate consistency per city
    p_coords = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].nunique()
    d_coords = train.groupby("delivery")[["delivery_lat", "delivery_lon"]].nunique()
    summary["coord_consistency"] = {
        "pickup_max_unique_lat": int(p_coords["pickup_lat"].max()),
        "pickup_max_unique_lon": int(p_coords["pickup_lon"].max()),
        "delivery_max_unique_lat": int(d_coords["delivery_lat"].max()),
        "delivery_max_unique_lon": int(d_coords["delivery_lon"].max()),
        "pickup_cities_with_multi_coords": int((p_coords["pickup_lat"] > 1).sum()),
        "delivery_cities_with_multi_coords": int((d_coords["delivery_lat"] > 1).sum()),
    }

    # Check same city pickup vs delivery coords
    common_cities = sorted(set(train["pickup"]).intersection(set(train["delivery"])))
    p_map = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    d_map = train.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    coord_diffs = []
    for c in common_cities:
        diff = abs(p_map.loc[c, "pickup_lat"] - d_map.loc[c, "delivery_lat"]) + abs(p_map.loc[c, "pickup_lon"] - d_map.loc[c, "delivery_lon"])
        if diff > 1e-4:
            coord_diffs.append((c, float(diff)))
    summary["city_pickup_vs_delivery_coord_diffs"] = coord_diffs

    # Check haversine vs distance
    hav = haversine_miles(train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"])
    ratio = train["distance"] / np.maximum(hav, 1e-6)
    summary["distance_vs_haversine"] = {
        "corr": float(np.corrcoef(train["distance"], hav)[0, 1]),
        "ratio_mean": float(ratio.mean()),
        "ratio_std": float(ratio.std()),
        "ratio_min": float(ratio.min()),
        "ratio_max": float(ratio.max()),
        "zero_or_neg_distance_train": int((train["distance"] <= 0).sum()),
        "zero_or_neg_distance_val": int((val["distance"] <= 0).sum()),
    }

    # Check anomalies / negative / weird values
    summary["anomalies"] = {
        "neg_or_zero_rate": int((train["posted_rate"] <= 0).sum()),
        "neg_or_zero_weight_train": int((train["weight"].dropna() <= 0).sum()),
        "neg_or_zero_weight_val": int((val["weight"].dropna() <= 0).sum()),
        "weight_gt_50000_train": int((train["weight"].dropna() > 50000).sum()),
        "weight_lt_1000_train": int((train["weight"].dropna() < 1000).sum()),
        "quote_signal_le_0_train": int((train["quote_signal"].dropna() <= 0).sum()),
        "market_index_le_0_train": int((train["market_index"].dropna() <= 0).sum()),
        "pickup_eq_delivery_train": int((train["pickup"] == train["delivery"]).sum()),
        "pickup_eq_delivery_val": int((val["pickup"] == val["delivery"]).sum()),
    }

    # Investigate rate_per_mile vs quote_signal
    train["rpm"] = train["posted_rate"] / train["distance"]
    train["qs_diff"] = train["rpm"] - train["quote_signal"]
    train["qs_pred_rate"] = train["quote_signal"] * train["distance"]
    train["qs_err"] = train["posted_rate"] - train["qs_pred_rate"]
    summary["quote_signal_relationship"] = {
        "corr_qs_rpm": float(train[["quote_signal", "rpm"]].corr().iloc[0, 1]),
        "corr_qs_x_dist_vs_rate": float(train[["qs_pred_rate", "posted_rate"]].corr().iloc[0, 1]),
        "mae_qs_x_dist": float(train["qs_err"].abs().mean()),
        "rmse_qs_x_dist": float(np.sqrt((train["qs_err"] ** 2).mean())),
        "qs_err_mean": float(train["qs_err"].mean()),
        "qs_err_std": float(train["qs_err"].std()),
        "qs_err_quantiles": train["qs_err"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_dict(),
    }

    # Correlations with posted_rate and rpm
    num_corr = train[["distance", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]].corr()
    summary["correlations"] = num_corr.to_dict()

    # Missingness patterns
    train["weight_missing"] = train["weight"].isna()
    train["mi_missing"] = train["market_index"].isna()
    val["weight_missing"] = val["weight"].isna()
    val["mi_missing"] = val["market_index"].isna()

    summary["missing_patterns"] = {
        "train_weight_missing_by_equip": train.groupby("equipment")["weight_missing"].mean().to_dict(),
        "train_mi_missing_by_equip": train.groupby("equipment")["mi_missing"].mean().to_dict(),
        "train_rate_mean_weight_missing_vs_present": train.groupby("weight_missing")["posted_rate"].agg(["count", "mean", "median"]).to_dict(),
        "train_rate_mean_mi_missing_vs_present": train.groupby("mi_missing")["posted_rate"].agg(["count", "mean", "median"]).to_dict(),
        "train_mi_missing_by_month": train.groupby(train["date_dt"].dt.to_period("M").astype(str))["mi_missing"].mean().to_dict(),
        "train_weight_missing_by_month": train.groupby(train["date_dt"].dt.to_period("M").astype(str))["weight_missing"].mean().to_dict(),
    }

    # Monthly stats
    train["month"] = train["date_dt"].dt.to_period("M").astype(str)
    val["month"] = val["date_dt"].dt.to_period("M").astype(str)
    summary["monthly_train"] = {
        "counts": train.groupby("month").size().to_dict(),
        "rate_mean": train.groupby("month")["posted_rate"].mean().to_dict(),
        "rpm_mean": train.groupby("month")["rpm"].mean().to_dict(),
        "market_index_mean": train.groupby("month")["market_index"].mean().to_dict(),
        "quote_signal_mean": train.groupby("month")["quote_signal"].mean().to_dict(),
        "distance_mean": train.groupby("month")["distance"].mean().to_dict(),
    }
    summary["monthly_val"] = {
        "counts": val.groupby("month").size().to_dict(),
        "market_index_mean": val.groupby("month")["market_index"].mean().to_dict(),
        "quote_signal_mean": val.groupby("month")["quote_signal"].mean().to_dict(),
        "distance_mean": val.groupby("month")["distance"].mean().to_dict(),
    }

    # Equipment stats
    eq_stats = train.groupby("equipment")[["posted_rate", "rpm", "distance", "weight", "quote_signal"]].agg(["mean", "median", "std"])
    eq_stats.columns = [f"{c}_{s}" for c, s in eq_stats.columns]
    summary["equipment_stats_train"] = eq_stats.to_dict(orient="index")

    # Deep check on Lexington -> Fort Wayne (December route)
    lex_fw_tr = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    lex_fw_va = val[(val["pickup"] == "Lexington") & (val["delivery"] == "Fort Wayne")]
    summary["lex_fw_train_sample"] = lex_fw_tr[["date", "distance", "equipment", "weight", "market_index", "quote_signal", "posted_rate", "rpm"]].head(15).to_dict(orient="records")
    summary["lex_fw_val_sample"] = lex_fw_va[["date", "distance", "equipment", "weight", "market_index", "quote_signal"]].head(15).to_dict(orient="records")

    # Check if weight/distance outliers or negative/extreme values exist
    summary["quantiles_extra"] = {
        "distance_min_max_train": [float(train["distance"].min()), float(train["distance"].max())],
        "weight_min_max_train": [float(train["weight"].min()), float(train["weight"].max())],
        "market_index_min_max_train": [float(train["market_index"].min()), float(train["market_index"].max())],
        "quote_signal_min_max_train": [float(train["quote_signal"].min()), float(train["quote_signal"].max())],
        "posted_rate_min_max_train": [float(train["posted_rate"].min()), float(train["posted_rate"].max())],
        "rpm_min_max_train": [float(train["rpm"].min()), float(train["rpm"].max())],
    }

    # Save summary JSON
    out_json = ROOT / "reports" / "eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Generate EDA plots
    # 1. Target and RPM distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    axes[0].hist(train["posted_rate"], bins=60, color="#064A56", alpha=0.85, edgecolor="white")
    axes[0].set_title("Posted Rate Distribution ($)")
    axes[0].set_xlabel("posted_rate ($)")
    axes[0].set_ylabel("Count")
    axes[1].hist(train["rpm"], bins=60, color="#1B7F8E", alpha=0.85, edgecolor="white")
    axes[1].set_title("Rate Per Mile Distribution ($/mile)")
    axes[1].set_xlabel("posted_rate / distance ($/mile)")
    axes[1].set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_target_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Temporal trend: daily/monthly rate, rpm, market_index, quote_signal
    daily_tr = train.groupby("date_dt")[["posted_rate", "rpm", "market_index", "quote_signal"]].mean()
    daily_va = val.groupby("date_dt")[["market_index", "quote_signal"]].mean()
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), dpi=160, sharex=True)
    axes[0].plot(daily_tr.index, daily_tr["rpm"], color="#064A56", label="Train Mean RPM ($/mi)")
    axes[0].plot(daily_tr.index, daily_tr["quote_signal"], color="#D96B27", alpha=0.8, label="Train Mean quote_signal")
    axes[0].plot(daily_va.index, daily_va["quote_signal"], color="#D96B27", linestyle="--", label="Val Mean quote_signal")
    axes[0].set_title("Daily Mean Rate-Per-Mile & Quote Signal (Jan–Nov 2025)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(daily_tr.index, daily_tr["market_index"], color="#1B7F8E", label="Train Mean market_index")
    axes[1].plot(daily_va.index, daily_va["market_index"], color="#C0392B", label="Val Mean market_index")
    axes[1].set_title("Daily Mean Market Index (Train Jan–Oct vs Val Nov)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(daily_tr.index, daily_tr["posted_rate"], color="#2C3E50", label="Train Mean posted_rate ($)")
    axes[2].set_title("Daily Mean Posted Rate ($)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_temporal_trends.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Distance & Equipment & Quote Signal vs Posted Rate
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=160)
    sample = train.sample(n=min(4000, len(train)), random_state=42)
    for eq, col in [("Dry Van", "#064A56"), ("Reefer", "#D96B27"), ("Flatbed", "#2E86AB")]:
        sub = sample[sample["equipment"] == eq]
        axes[0].scatter(sub["distance"], sub["posted_rate"], s=6, alpha=0.35, label=eq, color=col)
    axes[0].set_title("Distance vs Posted Rate by Equipment")
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("Posted Rate ($)")
    axes[0].legend()

    train.boxplot(column="rpm", by="equipment", ax=axes[1])
    axes[1].set_title("Rate Per Mile by Equipment")
    axes[1].set_xlabel("Equipment")
    axes[1].set_ylabel("$/mile")
    fig.suptitle("")

    axes[2].scatter(sample["quote_signal"] * sample["distance"], sample["posted_rate"], s=6, alpha=0.35, color="#064A56")
    lims = [0, max(sample["posted_rate"].max(), (sample["quote_signal"] * sample["distance"]).max())]
    axes[2].plot(lims, lims, "r--", linewidth=1)
    axes[2].set_title("quote_signal * distance vs posted_rate")
    axes[2].set_xlabel("quote_signal * distance")
    axes[2].set_ylabel("posted_rate ($)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_relationships.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Missingness & Day-of-week patterns
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    train["dow"] = train["date_dt"].dt.day_name()
    dow_rpm = train.groupby("dow")["rpm"].mean().reindex(dow_order)
    axes[0].bar(range(7), dow_rpm.values, color="#064A56")
    axes[0].set_xticks(range(7))
    axes[0].set_xticklabels([d[:3] for d in dow_order])
    axes[0].set_title("Mean Rate Per Mile by Day of Week")
    axes[0].set_ylabel("$/mile")

    miss_df = pd.DataFrame({
        "Train": train.isna().mean() * 100,
        "Validation": val.reindex(columns=train.columns).isna().mean() * 100,
    }).loc[["weight", "market_index"]]
    miss_df.plot(kind="bar", ax=axes[1], color=["#064A56", "#D96B27"])
    axes[1].set_title("Missing Value Percentage (%)")
    axes[1].set_ylabel("% Missing")
    axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "eda_dow_and_missing.png", bbox_inches="tight")
    plt.close(fig)

    print("EDA completed. Summary written to", out_json)
    print(json.dumps({
        "shapes": summary["shapes"],
        "missing_train": summary["missing_train"],
        "missing_val": summary["missing_val"],
        "dates": summary["dates"],
        "anomalies": summary["anomalies"],
        "quote_signal_relationship": summary["quote_signal_relationship"],
        "unseen_in_val": summary["unseen_in_val"],
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
