from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train = pd.read_csv(ROOT / "train-test.csv")
    val = pd.read_csv(ROOT / "validation.csv")
    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    train["month"] = train["date_dt"].dt.to_period("M").astype(str)
    val["month"] = val["date_dt"].dt.to_period("M").astype(str)
    train["rpm"] = train["posted_rate"] / train["distance"]

    print("=== QUOTE SIGNAL vs RPM BY MONTH ===")
    for m, g in train.groupby("month"):
        # Check normal rows (1.1 <= rpm <= 3.5)
        gn = g[(g["rpm"] >= 1.1) & (g["rpm"] <= 3.5)]
        corr_all = g[["quote_signal", "rpm"]].corr().iloc[0, 1]
        corr_norm = gn[["quote_signal", "rpm"]].corr().iloc[0, 1]
        corr_qs_eq = pd.get_dummies(g["equipment"]).corrwith(g["quote_signal"]).to_dict()
        print(f"{m}: corr_all={corr_all:+.4f}, corr_norm={corr_norm:+.4f}, mean_qs={g['quote_signal'].mean():.3f}, mean_rpm_norm={gn['rpm'].mean():.3f}, eq_corr={ {k: round(v,3) for k,v in corr_qs_eq.items()} }")

    print("\n=== VAL QUOTE SIGNAL CORR WITH EQUIPMENT & FEATURES ===")
    for m, g in val.groupby("month"):
        corr_qs_eq = pd.get_dummies(g["equipment"]).corrwith(g["quote_signal"]).to_dict()
        print(f"{m}: mean_qs={g['quote_signal'].mean():.4f}, std_qs={g['quote_signal'].std():.4f}, eq_corr={ {k: round(v,3) for k,v in corr_qs_eq.items()} }")

    # Check if negative weight rows match abs(weight) in posted_rate!
    print("\n=== NEGATIVE WEIGHT DIAGNOSTIC ===")
    gn = train[(train["rpm"] >= 1.1) & (train["rpm"] <= 3.5)].copy()
    pos_w = gn[gn["weight"] > 0]
    neg_w = gn[gn["weight"] < 0]
    # Regress rpm on distance, equipment, weight for pos_w
    from sklearn.linear_model import Ridge
    X_pos = pd.get_dummies(pos_w[["distance", "weight", "market_index", "equipment"]].fillna(pos_w.median(numeric_only=True)), drop_first=False)
    reg = Ridge().fit(X_pos, pos_w["rpm"])
    print("Positive weight Ridge coefs:")
    for name, c in zip(X_pos.columns, reg.coef_, strict=True):
        print(f"  {name}: {c:.6e}")
    # Predict on neg_w with raw weight vs abs(weight)
    X_neg_raw = pd.get_dummies(neg_w[["distance", "weight", "market_index", "equipment"]].fillna(pos_w.median(numeric_only=True)), drop_first=False).reindex(columns=X_pos.columns, fill_value=0)
    X_neg_abs = X_neg_raw.copy()
    X_neg_abs["weight"] = X_neg_abs["weight"].abs()
    mae_raw = np.mean(np.abs(neg_w["rpm"] - reg.predict(X_neg_raw)))
    mae_abs = np.mean(np.abs(neg_w["rpm"] - reg.predict(X_neg_abs)))
    print(f"On negative-weight rows (n={len(neg_w)}): MAE(rpm) with raw neg weight={mae_raw:.5f}, with abs(weight)={mae_abs:.5f}")

    # Check posted_rate outlier rate by month
    print("\n=== OUTLIER RATE BY MONTH (rpm < 1.0 or rpm > 3.8) ===")
    for m, g in train.groupby("month"):
        n_lo = int((g["rpm"] < 1.0).sum())
        n_hi = int((g["rpm"] > 3.8).sum())
        print(f"  {m}: lo={n_lo} ({n_lo/len(g)*100:.2f}%), hi={n_hi} ({n_hi/len(g)*100:.2f}%), total={(n_lo+n_hi)/len(g)*100:.2f}%")

    # Check city effects and regional effects on RPM (normal rows)
    print("\n=== TOP/BOTTOM PICKUP CITIES BY MEAN RPM (normal rows) ===")
    p_rpm = gn.groupby("pickup")["rpm"].agg(["count", "mean", "std"]).sort_values("mean")
    print("Lowest 5 pickup cities:\n", p_rpm.head(5))
    print("Highest 5 pickup cities:\n", p_rpm.tail(5))

    d_rpm = gn.groupby("delivery")["rpm"].agg(["count", "mean", "std"]).sort_values("mean")
    print("Lowest 5 delivery cities:\n", d_rpm.head(5))
    print("Highest 5 delivery cities:\n", d_rpm.tail(5))

    # Check Lexington -> Fort Wayne specifically!
    lex_fw = train[(train["pickup"] == "Lexington") & (train["delivery"] == "Fort Wayne")]
    print(f"\n=== LEXINGTON -> FORT WAYNE (n={len(lex_fw)}) ===")
    print(lex_fw[["date", "distance", "equipment", "weight", "market_index", "posted_rate", "rpm"]].to_string())

    # Check distance vs rpm nonlinear curve on Dry Van normal rows
    dv = gn[gn["equipment"] == "Dry Van"].copy()
    dv["dist_bin"] = pd.cut(dv["distance"], bins=[0, 200, 400, 600, 900, 1300, 1800, 2500, 4000])
    print("\n=== DRY VAN RPM BY DISTANCE BIN ===")
    print(dv.groupby("dist_bin", observed=False)["rpm"].agg(["count", "mean", "std"]))

    # Check month x equipment mean RPM on normal rows
    print("\n=== NORMAL RPM BY MONTH x EQUIPMENT ===")
    print(gn.pivot_table(index="month", columns="equipment", values="rpm", aggfunc="mean").round(4))


if __name__ == "__main__":
    main()
