from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from experiment_models import FoldPreprocessor

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "train-test.csv")
    df["date_dt"] = pd.to_datetime(df["date"])
    df["rpm"] = df["posted_rate"] / df["distance"]

    prep = FoldPreprocessor(include_quote_signal=False, include_te=False).fit(df)
    X = prep.transform(df)
    cols_no_time = [c for c in X.columns if not c.startswith("doy_") and c != "dom"]
    gbm = lgb.LGBMRegressor(
        objective="huber", alpha=0.15, n_estimators=400, learning_rate=0.03,
        num_leaves=31, max_depth=6, min_child_samples=80, random_state=42, n_jobs=-1, verbose=-1,
    ).fit(X[cols_no_time], df["rpm"].to_numpy(), sample_weight=df["distance"].to_numpy())
    df["res"] = df["rpm"] - gbm.predict(X[cols_no_time])
    norm = df[(df["rpm"] >= 1.0) & (df["rpm"] <= 3.8)].copy()
    norm["dom"] = norm["date_dt"].dt.day
    norm["month"] = norm["date_dt"].dt.month

    print("=== RESIDUAL BY DAY OF MONTH ===")
    print(norm.groupby("dom")["res"].mean().round(4).to_dict())

    print("\n=== RESIDUAL BY WEEK OF YEAR (1..44) ===")
    norm["woy"] = norm["date_dt"].dt.isocalendar().week.astype(int)
    print(norm.groupby("woy")["res"].mean().round(4).to_dict())

    print("\n=== CHECK END-OF-MONTH / QUARTER-END ===")
    norm["is_eom"] = norm["date_dt"].dt.is_month_end
    norm["is_eoq"] = norm["date_dt"].dt.is_quarter_end
    print("Mean res non-EOM vs EOM:", norm.groupby("is_eom")["res"].mean().to_dict())
    print("Mean res non-EOQ vs EOQ:", norm.groupby("is_eoq")["res"].mean().to_dict())

    # Check if there is a linear time trend vs sinusoid
    norm["t"] = (norm["date_dt"] - norm["date_dt"].min()).dt.days.astype(float)
    from sklearn.linear_model import HuberRegressor
    X_t = np.column_stack([norm["t"] / 365.0])
    m_lin = HuberRegressor().fit(X_t, norm["res"])
    X_sc = np.column_stack([np.sin(2*np.pi*norm["t"]/365.25), np.cos(2*np.pi*norm["t"]/365.25)])
    m_sc = HuberRegressor().fit(X_sc, norm["res"])
    X_both = np.hstack([X_t, X_sc])
    m_both = HuberRegressor().fit(X_both, norm["res"])
    print("\nMAE on residual:")
    print("  zero:", np.mean(np.abs(norm["res"])))
    print("  linear t:", np.mean(np.abs(norm["res"] - m_lin.predict(X_t))), "coef:", m_lin.coef_)
    print("  sin/cos 1:", np.mean(np.abs(norm["res"] - m_sc.predict(X_sc))), "coef:", m_sc.coef_)
    print("  t + sin/cos:", np.mean(np.abs(norm["res"] - m_both.predict(X_both))), "coef:", m_both.coef_)


if __name__ == "__main__":
    main()
