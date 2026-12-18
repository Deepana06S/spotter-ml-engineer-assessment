from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class FreightPreprocessor:
    """Leakage-free preprocessor fitted strictly on training data.

    Handles:
    - Sign-flipped negative weights via ``abs(weight)``.
    - Missing weight imputation via training equipment medians (fallback global median).
    - Missing coordinate population (for December inputs) via training city lookup.
    - Missing ``market_index`` imputation via a calendar Ridge model (DOW + cyclic DOY).
    - Exclusion of ``quote_signal`` due to severe regime shift / noise in Aug & Nov-Dec.
    """

    def __init__(self) -> None:
        self.weight_medians_: dict[str, float] = {}
        self.global_weight_median_: float = 31400.0
        self.city_coords_: dict[str, tuple[float, float]] = {}
        self.mi_imputer_: Pipeline | None = None
        self.global_mi_median_: float = 1.0
        self.is_fitted_: bool = False

    @staticmethod
    def _calendar_features(dt: pd.Series) -> pd.DataFrame:
        doy = dt.dt.day_of_year.to_numpy(dtype=float)
        dow = dt.dt.day_of_week.to_numpy(dtype=float)
        return pd.DataFrame(
            {
                "dow": dow,
                "doy_sin1": np.sin(2.0 * np.pi * doy / 365.25),
                "doy_cos1": np.cos(2.0 * np.pi * doy / 365.25),
                "doy_sin2": np.sin(4.0 * np.pi * doy / 365.25),
                "doy_cos2": np.cos(4.0 * np.pi * doy / 365.25),
            }
        )

    def fit(self, df: pd.DataFrame) -> FreightPreprocessor:
        work = df.copy()
        w_abs = pd.to_numeric(work["weight"], errors="coerce").abs()
        self.global_weight_median_ = float(w_abs.median())
        self.weight_medians_ = w_abs.groupby(work["equipment"]).median().to_dict()

        self.city_coords_ = {}
        for col_city, col_lat, col_lon in [
            ("pickup", "pickup_lat", "pickup_lon"),
            ("delivery", "delivery_lat", "delivery_lon"),
        ]:
            if col_lat in work.columns and col_lon in work.columns:
                grouped = work.groupby(col_city)[[col_lat, col_lon]].median()
                for city, row in grouped.iterrows():
                    self.city_coords_[str(city)] = (float(row[col_lat]), float(row[col_lon]))

        dt = pd.to_datetime(work["date"])
        if "market_index" in work.columns:
            mi_series = pd.to_numeric(work["market_index"], errors="coerce")
            self.global_mi_median_ = float(mi_series.median())
            valid = mi_series.notna()
            if valid.sum() > 50:
                cal_X = self._calendar_features(dt[valid])
                ct = ColumnTransformer(
                    [
                        ("dow_ohe", OneHotEncoder(handle_unknown="ignore"), ["dow"]),
                        ("num", "passthrough", ["doy_sin1", "doy_cos1", "doy_sin2", "doy_cos2"]),
                    ]
                )
                self.mi_imputer_ = Pipeline([("ct", ct), ("ridge", Ridge(alpha=10.0))])
                self.mi_imputer_.fit(cal_X, mi_series[valid].to_numpy(dtype=float))

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("FreightPreprocessor must be fitted before transform().")

        work = df.copy()
        dt = pd.to_datetime(work["date"])

        # Populate coordinates if absent (e.g. december_chart_inputs.csv)
        for prefix in ("pickup", "delivery"):
            lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
            if lat_col not in work.columns or lon_col not in work.columns:
                missing_cities = sorted(set(work[prefix].astype(str)) - set(self.city_coords_.keys()))
                if missing_cities:
                    raise ValueError(f"Coordinates missing and unknown cities encountered: {missing_cities}")
                work[lat_col] = work[prefix].astype(str).map(lambda c: self.city_coords_[c][0])
                work[lon_col] = work[prefix].astype(str).map(lambda c: self.city_coords_[c][1])
            else:
                work[lat_col] = pd.to_numeric(work[lat_col], errors="coerce")
                work[lon_col] = pd.to_numeric(work[lon_col], errors="coerce")

        # Fix sign-flipped weights and impute missing values
        w_abs = pd.to_numeric(work["weight"], errors="coerce").abs()
        work["weight_missing"] = w_abs.isna().astype(float)
        equip_med = work["equipment"].map(self.weight_medians_).fillna(self.global_weight_median_)
        work["weight_clean"] = w_abs.fillna(equip_med)

        # Impute market_index using training calendar Ridge model when absent/null
        if "market_index" in work.columns:
            mi = pd.to_numeric(work["market_index"], errors="coerce")
        else:
            mi = pd.Series(np.nan, index=work.index, dtype=float)

        if mi.isna().any():
            if self.mi_imputer_ is not None:
                cal_X = self._calendar_features(dt)
                pred_mi = pd.Series(self.mi_imputer_.predict(cal_X), index=work.index)
                mi = mi.fillna(pred_mi)
            else:
                mi = mi.fillna(self.global_mi_median_)
        work["market_index_clean"] = mi.astype(float)
        work["date_dt"] = dt
        return work
