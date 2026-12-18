from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import pandas as pd
from experiment_models import FoldPreprocessor

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df["month"] = df["date_dt"].dt.to_period("M").astype(str)
    df["rpm"] = df["posted_rate"] / df["distance"]

    tr = df[df["date_dt"] < "2025-09-01"]
    va = df[df["date_dt"] >= "2025-09-01"].copy()

    prep = FoldPreprocessor(include_quote_signal=False, include_te=False).fit(tr)
    X_tr = prep.transform(tr)
    X_va = prep.transform(va)
    cols = [c for c in X_tr.columns if not c.endswith("2")]

    gbm = lgb.LGBMRegressor(
        objective="huber", alpha=0.15, n_estimators=500, learning_rate=0.03,
        num_leaves=31, max_depth=6, min_child_samples=80,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.85,
        reg_alpha=1.0, reg_lambda=10.0, random_state=SEED, n_jobs=-1, verbose=-1,
    ).fit(X_tr[cols], tr["rpm"].to_numpy(), sample_weight=tr["distance"].to_numpy())

    va["pred_rpm"] = gbm.predict(X_va[cols])
    va["err_rpm"] = va["rpm"] - va["pred_rpm"]
    norm = va[(va["rpm"] >= 1.0) & (va["rpm"] <= 3.8)]
    print("=== SEP & OCT DAILY/WEEKLY BIAS (trained on Jan-Aug, doy1) ===")
    norm = norm.copy()
    norm["week"] = norm["date_dt"].dt.to_period("W").astype(str)
    print(norm.groupby("week")[["rpm", "pred_rpm", "err_rpm", "market_index"]].mean().round(4).to_string())

    # Also check Jan-Oct actual daily residual after removing distance+equip+geo+dow!
    prep_all = FoldPreprocessor(include_quote_signal=False, include_te=False).fit(df)
    X_all = prep_all.transform(df)
    cols_no_time = [c for c in X_all.columns if not c.startswith("doy_") and c != "dom"]
    gbm_nt = lgb.LGBMRegressor(
        objective="huber", alpha=0.15, n_estimators=400, learning_rate=0.03,
        num_leaves=31, max_depth=6, min_child_samples=80, random_state=SEED, n_jobs=-1, verbose=-1,
    ).fit(X_all[cols_no_time], df["rpm"].to_numpy(), sample_weight=df["distance"].to_numpy())
    df["nt_res_rpm"] = df["rpm"] - gbm_nt.predict(X_all[cols_no_time])
    norm_all = df[(df["rpm"] >= 1.0) & (df["rpm"] <= 3.8)]
    print("\n=== MONTHLY MEAN RESIDUAL RPM (after distance+equip+geo+market_index+dow) ===")
    print(norm_all.groupby("month")[["rpm", "market_index", "nt_res_rpm"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
