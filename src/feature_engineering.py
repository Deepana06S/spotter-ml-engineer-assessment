from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE_START_DATE = pd.Timestamp("2025-01-01")
EARTH_RADIUS_MILES = 3958.7613


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute great-circle distance in statute miles."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute sine and cosine of initial geographic bearing from origin to destination."""
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2_r - lon1_r
    x = np.sin(dlon) * np.cos(lat2_r)
    y = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    ang = np.arctan2(x, y)
    return np.sin(ang), np.cos(ang)


def build_features(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic freight-rate feature matrix from preprocessed dataframe."""
    dt = pd.to_datetime(cleaned_df["date_dt"])
    dist = cleaned_df["distance"].to_numpy(dtype=float)
    w = cleaned_df["weight_clean"].to_numpy(dtype=float)
    mi = cleaned_df["market_index_clean"].to_numpy(dtype=float)

    plat = cleaned_df["pickup_lat"].to_numpy(dtype=float)
    plon = cleaned_df["pickup_lon"].to_numpy(dtype=float)
    dlat = cleaned_df["delivery_lat"].to_numpy(dtype=float)
    dlon = cleaned_df["delivery_lon"].to_numpy(dtype=float)

    hav = haversine_miles(plat, plon, dlat, dlon)
    b_sin, b_cos = bearing_sin_cos(plat, plon, dlat, dlon)

    dow = dt.dt.day_of_week.to_numpy(dtype=float)
    dom = dt.dt.day.to_numpy(dtype=float)
    dim = dt.dt.days_in_month.to_numpy(dtype=float)

    # Quarter-end proximity (captures end-of-quarter surge uniformly across Q1-Q4)
    q_start = dt.dt.to_period("Q").dt.start_time
    q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
    days_in_q = (q_end - q_start).dt.days.to_numpy(dtype=float) + 1.0
    doq = (dt - q_start).dt.days.to_numpy(dtype=float) + 1.0
    days_to_qend = (q_end - dt).dt.days.to_numpy(dtype=float)

    t_days = (dt - REFERENCE_START_DATE).dt.days.to_numpy(dtype=float)

    return pd.DataFrame(
        {
            "distance": dist,
            "log_distance": np.log1p(dist),
            "inv_distance": 1.0 / np.maximum(dist, 1.0),
            "sqrt_distance": np.sqrt(dist),
            "weight_tons": w / 2000.0,
            "weight_per_mile": w / np.maximum(dist, 1.0),
            "weight_missing": cleaned_df["weight_missing"].to_numpy(dtype=float),
            "market_index": mi,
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
            "circuity": np.clip(dist / np.maximum(hav, 1.0), 1.0, 3.0),
            "bearing_sin": b_sin,
            "bearing_cos": b_cos,
            "dow": dow,
            "dom": dom,
            "is_weekend": (dow >= 5).astype(float),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
            "t_years": t_days / 365.0,
            "qtr_progress": doq / days_in_q,
            "days_to_qend": days_to_qend,
            "qend_exp_7": np.exp(-days_to_qend / 7.0),
            "qend_exp_14": np.exp(-days_to_qend / 14.0),
            "month_progress": dom / dim,
            "days_to_mend": dim - dom,
            "eq_dry_van": (cleaned_df["equipment"] == "Dry Van").astype(float).to_numpy(),
            "eq_flatbed": (cleaned_df["equipment"] == "Flatbed").astype(float).to_numpy(),
            "eq_reefer": (cleaned_df["equipment"] == "Reefer").astype(float).to_numpy(),
        },
        index=cleaned_df.index,
    )


LINEAR_BASE_COLS = [
    "distance",
    "log_distance",
    "inv_distance",
    "sqrt_distance",
    "weight_tons",
    "market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "haversine_miles",
    "circuity",
    "bearing_sin",
    "bearing_cos",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "eq_flatbed",
    "eq_reefer",
    "t_years",
    "qtr_progress",
    "qend_exp_7",
    "qend_exp_14",
    "month_progress",
]

RESIDUAL_TREE_COLS = [
    "distance",
    "log_distance",
    "inv_distance",
    "sqrt_distance",
    "weight_tons",
    "weight_per_mile",
    "weight_missing",
    "market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
    "abs_delta_lat",
    "abs_delta_lon",
    "mid_lat",
    "mid_lon",
    "haversine_miles",
    "circuity",
    "bearing_sin",
    "bearing_cos",
    "dow",
    "dom",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "qtr_progress",
    "days_to_qend",
    "qend_exp_7",
    "qend_exp_14",
    "month_progress",
    "days_to_mend",
    "eq_dry_van",
    "eq_flatbed",
    "eq_reefer",
]


def build_linear_design_matrix(feat_df: pd.DataFrame) -> np.ndarray:
    """Build orthogonal parametric design matrix with 2D geo quadratics & equipment interactions."""
    base = feat_df[LINEAR_BASE_COLS].to_numpy(dtype=float)

    plat = (feat_df["pickup_lat"].to_numpy(dtype=float) - 35.6) / 4.3
    plon = (feat_df["pickup_lon"].to_numpy(dtype=float) + 90.9) / 13.5
    dlat = (feat_df["delivery_lat"].to_numpy(dtype=float) - 35.6) / 4.3
    dlon = (feat_df["delivery_lon"].to_numpy(dtype=float) + 90.9) / 13.5
    geo_quad = np.column_stack(
        [
            plat**2,
            plon**2,
            plat * plon,
            dlat**2,
            dlon**2,
            dlat * dlon,
            plat * dlat,
            plon * dlon,
        ]
    )

    eq = feat_df[["eq_flatbed", "eq_reefer"]].to_numpy(dtype=float)
    inter_vars = np.column_stack(
        [
            feat_df["inv_distance"].to_numpy(dtype=float),
            feat_df["log_distance"].to_numpy(dtype=float),
            feat_df["market_index"].to_numpy(dtype=float),
            feat_df["weight_tons"].to_numpy(dtype=float),
        ]
    )
    eq_inter = np.hstack([eq[:, [i]] * inter_vars for i in range(eq.shape[1])])
    return np.hstack([base, geo_quad, eq_inter])
