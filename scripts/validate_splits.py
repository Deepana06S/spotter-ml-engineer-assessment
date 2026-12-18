from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train = pd.read_csv(ROOT / "train-test.csv")
    train["date_dt"] = pd.to_datetime(train["date"])
    train["month"] = train["date_dt"].dt.to_period("M").astype(str)
    train["rpm"] = train["posted_rate"] / train["distance"]

    # Check city presence per month
    jan_sep = train[train["date_dt"] < "2025-10-01"]
    oct_df = train[train["date_dt"] >= "2025-10-01"]
    jan_aug = train[train["date_dt"] < "2025-09-01"]
    sep_oct = train[train["date_dt"] >= "2025-09-01"]

    splits_info = {
        "total_rows": len(train),
        "primary_1m_holdout": {
            "train_range": [str(jan_sep["date_dt"].min().date()), str(jan_sep["date_dt"].max().date())],
            "val_range": [str(oct_df["date_dt"].min().date()), str(oct_df["date_dt"].max().date())],
            "train_rows": len(jan_sep),
            "val_rows": len(oct_df),
            "unseen_pickup_in_oct": sorted(set(oct_df["pickup"]) - set(jan_sep["pickup"])),
            "unseen_delivery_in_oct": sorted(set(oct_df["delivery"]) - set(jan_sep["delivery"])),
            "unseen_routes_in_oct": len(set(zip(oct_df["pickup"], oct_df["delivery"], strict=True)) - set(zip(jan_sep["pickup"], jan_sep["delivery"], strict=True))),
        },
        "horizon_2m_holdout": {
            "train_range": [str(jan_aug["date_dt"].min().date()), str(jan_aug["date_dt"].max().date())],
            "val_range": [str(sep_oct["date_dt"].min().date()), str(sep_oct["date_dt"].max().date())],
            "train_rows": len(jan_aug),
            "val_rows": len(sep_oct),
        },
        "expanding_window_folds": [],
    }

    for val_month in ["2025-08", "2025-09", "2025-10"]:
        tr = train[train["month"] < val_month]
        va = train[train["month"] == val_month]
        splits_info["expanding_window_folds"].append({
            "val_month": val_month,
            "train_end": str(tr["date_dt"].max().date()),
            "train_rows": len(tr),
            "val_rows": len(va),
            "train_mean_rate": float(tr["posted_rate"].mean()),
            "val_mean_rate": float(va["posted_rate"].mean()),
            "train_mean_rpm": float(tr["rpm"].mean()),
            "val_mean_rpm": float(va["rpm"].mean()),
        })

    out_path = ROOT / "reports" / "validation_splits.json"
    out_path.write_text(json.dumps(splits_info, indent=2), encoding="utf-8")
    print(json.dumps(splits_info, indent=2))


if __name__ == "__main__":
    main()
