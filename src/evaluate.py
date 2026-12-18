from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.data_validation import validate_input_frame
from src.model import HybridFreightRateModel
from src.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger("evaluate")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def _segmented_october_analysis(va_oct: pd.DataFrame, pred_oct: np.ndarray) -> dict[str, Any]:
    work = va_oct.copy()
    work["pred_rate"] = pred_oct
    work["true_rpm"] = work["posted_rate"] / work["distance"]
    work["err"] = work["posted_rate"] - work["pred_rate"]
    work["abs_err"] = work["err"].abs()

    norm = work[(work["true_rpm"] >= 1.0) & (work["true_rpm"] <= 3.8)]

    by_equip = {}
    for eq, g in work.groupby("equipment"):
        by_equip[str(eq)] = {"n": int(len(g)), **compute_metrics(g["posted_rate"].to_numpy(), g["pred_rate"].to_numpy())}

    work["dist_bin"] = pd.cut(work["distance"], bins=[0, 400, 900, 1600, 4000], labels=["<=400", "400-900", "900-1600", ">1600"])
    by_dist = {}
    for db, g in work.groupby("dist_bin", observed=False):
        by_dist[str(db)] = {"n": int(len(g)), **compute_metrics(g["posted_rate"].to_numpy(), g["pred_rate"].to_numpy())}

    work["week"] = pd.to_datetime(work["date"]).dt.isocalendar().week.astype(int)
    by_week = {}
    for wk, g in work.groupby("week"):
        by_week[str(wk)] = {"n": int(len(g)), **compute_metrics(g["posted_rate"].to_numpy(), g["pred_rate"].to_numpy())}

    work["route"] = work["pickup"] + " -> " + work["delivery"]
    top_routes = work["route"].value_counts().head(10).index
    by_route = {}
    for rt in top_routes:
        g = work[work["route"] == rt]
        by_route[rt] = {"n": int(len(g)), **compute_metrics(g["posted_rate"].to_numpy(), g["pred_rate"].to_numpy())}

    return {
        "all_oct": compute_metrics(work["posted_rate"].to_numpy(), work["pred_rate"].to_numpy()),
        "normal_oct": compute_metrics(norm["posted_rate"].to_numpy(), norm["pred_rate"].to_numpy()),
        "normal_oct_count": int(len(norm)),
        "outlier_oct_count": int(len(work) - len(norm)),
        "by_equipment": by_equip,
        "by_distance_bin": by_dist,
        "by_week": by_week,
        "top_routes": by_route,
    }


def _plot_october_residuals(va_oct: pd.DataFrame, pred_oct: np.ndarray, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    work = va_oct.copy()
    work["pred_rate"] = pred_oct
    work["true_rpm"] = work["posted_rate"] / work["distance"]
    work["err"] = work["posted_rate"] - work["pred_rate"]
    norm = work[(work["true_rpm"] >= 1.0) & (work["true_rpm"] <= 3.8)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=160)

    # Panel 1: Actual vs Predicted (all & normal highlighted)
    axes[0].scatter(norm["pred_rate"], norm["posted_rate"], s=7, alpha=0.35, color="#064A56", label="Normal loads")
    out = work.drop(norm.index)
    axes[0].scatter(out["pred_rate"], out["posted_rate"], s=14, alpha=0.65, color="#D96B27", label="Rate outliers (1.6%)")
    lim = max(work["pred_rate"].max(), work["posted_rate"].max()) * 0.65
    axes[0].plot([0, lim], [0, lim], "k--", linewidth=1)
    axes[0].set_title("Oct Holdout: Predicted vs Actual ($)")
    axes[0].set_xlabel("Predicted Rate ($)")
    axes[0].set_ylabel("Actual Posted Rate ($)")
    axes[0].legend(fontsize=8)

    # Panel 2: Residual distribution on normal loads
    axes[1].hist(norm["err"], bins=50, color="#1B7F8E", alpha=0.85, edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Residual Distribution (Normal Oct Loads)")
    axes[1].set_xlabel("Actual - Predicted ($)")
    axes[1].set_ylabel("Count")

    # Panel 3: MAE and MedAE by Equipment
    eq_names = ["Dry Van", "Flatbed", "Reefer"]
    maes = [mean_absolute_error(work[work["equipment"] == e]["posted_rate"], work[work["equipment"] == e]["pred_rate"]) for e in eq_names]
    meds = [median_absolute_error(work[work["equipment"] == e]["posted_rate"], work[work["equipment"] == e]["pred_rate"]) for e in eq_names]
    x = np.arange(len(eq_names))
    axes[2].bar(x - 0.18, maes, width=0.35, color="#064A56", label="MAE ($)")
    axes[2].bar(x + 0.18, meds, width=0.35, color="#D96B27", label="MedAE ($)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(eq_names)
    axes[2].set_title("Oct Holdout Error by Equipment")
    axes[2].set_ylabel("Error ($)")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "eval_residuals_oct.png", bbox_inches="tight")
    plt.close(fig)


def run_evaluation(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_config()
    seed = int(cfg["random_seed"])
    set_seed(seed)

    train_path = resolve_path(cfg["paths"]["train_data"])
    df = pd.read_csv(train_path)
    validate_input_frame(df, "train")
    df["date_dt"] = pd.to_datetime(df["date"])

    rng = np.random.default_rng(seed)
    heldout_cities = set(rng.choice(sorted(df["pickup"].unique()), size=8, replace=False))
    tr_oct = df[df["date_dt"] < "2025-10-01"]
    va_oct = df[df["date_dt"] >= "2025-10-01"]

    folds = [
        ("Fold1_Aug", df[df["date_dt"] < "2025-08-01"], df[(df["date_dt"] >= "2025-08-01") & (df["date_dt"] < "2025-09-01")]),
        ("Fold2_Sep", df[df["date_dt"] < "2025-09-01"], df[(df["date_dt"] >= "2025-09-01") & (df["date_dt"] < "2025-10-01")]),
        ("Fold3_Oct", tr_oct, va_oct),
        ("Horizon_2M_SepOct", df[df["date_dt"] < "2025-09-01"], df[df["date_dt"] >= "2025-09-01"]),
        (
            "Unseen_City_Oct",
            tr_oct[~tr_oct["pickup"].isin(heldout_cities) & ~tr_oct["delivery"].isin(heldout_cities)],
            va_oct[va_oct["pickup"].isin(heldout_cities) | va_oct["delivery"].isin(heldout_cities)],
        ),
    ]

    mcfg = cfg["model"]
    fold_results: dict[str, Any] = {}
    oct_preds = None

    for fname, tr_df, va_df in folds:
        model = HybridFreightRateModel(
            huber_alpha=mcfg["huber_alpha"],
            huber_epsilon=mcfg["huber_epsilon"],
            huber_max_iter=mcfg["huber_max_iter"],
            huber_tol=mcfg["huber_tol"],
            lgbm_params=mcfg["lgbm_params"],
            min_predicted_rpm=mcfg["min_predicted_rpm"],
            random_seed=seed,
        )
        model.fit(tr_df)
        preds = model.predict(va_df)
        metrics = compute_metrics(va_df["posted_rate"].to_numpy(dtype=float), preds)
        fold_results[fname] = {
            "train_rows": int(len(tr_df)),
            "val_rows": int(len(va_df)),
            **metrics,
        }
        if fname == "Fold3_Oct":
            oct_preds = preds
        logger.info(
            "%-18s | MAE=$%.2f | MedAE=$%.2f | RMSE=$%.2f | R2=%.4f | MAPE=%.2f%%",
            fname, metrics["mae"], metrics["medae"], metrics["rmse"], metrics["r2"], metrics["mape"] * 100,
        )

    assert oct_preds is not None
    segmented = _segmented_october_analysis(va_oct, oct_preds)
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    _plot_october_residuals(va_oct, oct_preds, figures_dir)

    summary = {
        "folds": fold_results,
        "mean_5fold_mae": float(np.mean([v["mae"] for v in fold_results.values()])),
        "mean_5fold_medae": float(np.mean([v["medae"] for v in fold_results.values()])),
        "mean_5fold_rmse": float(np.mean([v["rmse"] for v in fold_results.values()])),
        "october_segmented": segmented,
        "heldout_stress_cities": sorted(heldout_cities),
    }

    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / "final_evaluation.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", out_file)
    return summary


if __name__ == "__main__":
    run_evaluation()
