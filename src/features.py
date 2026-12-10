"""Feature engineering for household appliance energy forecasting.

All lag and rolling features use strictly past observations (shifted >= 1)
to prevent data leakage. Supports both the full UCI schema (sensors + lags +
time features) and the lite schema (timestamp + energy column only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAG_STEPS: tuple[int, ...] = (1, 2, 3, 6, 12, 36, 144)
ROLLING_WINDOWS: tuple[int, ...] = (6, 36)  # 1h (6*10m) and 6h (36*10m)

SENSOR_COLUMNS: tuple[str, ...] = (
    "lights",
    "T1", "RH_1",
    "T2", "RH_2",
    "T3", "RH_3",
    "T4", "RH_4",
    "T5", "RH_5",
    "T6", "RH_6",
    "T7", "RH_7",
    "T8", "RH_8",
    "T9", "RH_9",
    "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint",
)

TIME_FEATURE_COLUMNS: tuple[str, ...] = (
    "hour",
    "minute_of_day",
    "sin_time",
    "cos_time",
    "day_of_week",
    "is_weekend",
)

LAG_FEATURE_COLUMNS: tuple[str, ...] = (
    *(f"lag_{s}" for s in LAG_STEPS),
    "roll_mean_1h",
    "roll_std_1h",
    "roll_mean_6h",
    "roll_std_6h",
)

LITE_FEATURE_COLUMNS: tuple[str, ...] = LAG_FEATURE_COLUMNS + TIME_FEATURE_COLUMNS
FULL_FEATURE_COLUMNS: tuple[str, ...] = (
    LAG_FEATURE_COLUMNS + TIME_FEATURE_COLUMNS + SENSOR_COLUMNS
)


def parse_timestamps(series: pd.Series) -> pd.Series:
    """Parse timestamps robustly, handling UCI's compact '%Y-%m-%d%H:%M:%S' format."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d%H:%M:%S", errors="coerce")
    if parsed.isna().all():
        parsed = pd.to_datetime(s, errors="coerce")
    elif parsed.isna().any():
        fallback = pd.to_datetime(s[parsed.isna()], errors="coerce")
        parsed = parsed.fillna(fallback)
    return parsed


def load_and_clean_uci(csv_path: str) -> tuple[pd.DataFrame, dict]:
    """Load UCI Appliances Energy Prediction CSV, clean, and return (df, stats)."""
    df = pd.read_csv(csv_path)
    raw_rows = len(df)

    df["date"] = parse_timestamps(df["date"])
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Drop random noise columns rv1 and rv2 if present
    dropped_noise = [c for c in ("rv1", "rv2") if c in df.columns]
    if dropped_noise:
        df = df.drop(columns=dropped_noise)

    missing_count = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    dup_timestamps = int(df["date"].duplicated().sum())
    if dup_timestamps > 0:
        df = df.drop_duplicates(subset=["date"], keep="first").reset_index(drop=True)
    if missing_count > 0:
        df = df.ffill().bfill()

    target = df["Appliances"].astype(float)
    stats = {
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "dropped_noise_columns": dropped_noise,
        "missing_values_found": missing_count,
        "duplicate_rows_found": dup_rows,
        "duplicate_timestamps_found": dup_timestamps,
        "date_start": str(df["date"].min()),
        "date_end": str(df["date"].max()),
        "target_mean": float(target.mean()),
        "target_std": float(target.std()),
        "target_median": float(target.median()),
        "target_min": float(target.min()),
        "target_max": float(target.max()),
        "target_p10": float(target.quantile(0.10)),
        "target_p90": float(target.quantile(0.90)),
        "target_skewness": float(target.skew()),
    }
    return df, stats


def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add cyclical and calendar time-of-day features from timestamp column."""
    out = df.copy()
    dt = parse_timestamps(out[date_col])
    hour = dt.dt.hour
    minute = dt.dt.minute
    minute_of_day = hour * 60 + minute
    angle = 2.0 * np.pi * minute_of_day / 1440.0

    out["hour"] = hour.astype(float)
    out["minute_of_day"] = minute_of_day.astype(float)
    out["sin_time"] = np.sin(angle)
    out["cos_time"] = np.cos(angle)
    out["day_of_week"] = dt.dt.dayofweek.astype(float)
    out["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame, target_col: str = "Appliances"
) -> pd.DataFrame:
    """Add lagged target and shifted rolling mean/std features (no leakage)."""
    out = df.copy()
    y = out[target_col].astype(float)

    for step in LAG_STEPS:
        out[f"lag_{step}"] = y.shift(step)

    # Shift by 1 so the current step is strictly excluded
    y_past = y.shift(1)
    out["roll_mean_1h"] = y_past.rolling(window=6, min_periods=6).mean()
    out["roll_std_1h"] = y_past.rolling(window=6, min_periods=6).std().fillna(0.0)
    out["roll_mean_6h"] = y_past.rolling(window=36, min_periods=36).mean()
    out["roll_std_6h"] = y_past.rolling(window=36, min_periods=36).std().fillna(0.0)
    return out


def build_feature_dataframe(
    df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "Appliances",
    drop_na: bool = True,
) -> pd.DataFrame:
    """Build full feature table (lags, rolling stats, time features, plus any sensors)."""
    out = df.copy()
    out = add_time_features(out, date_col=date_col)
    out = add_lag_and_rolling_features(out, target_col=target_col)
    if drop_na:
        out = out.dropna(subset=list(LAG_FEATURE_COLUMNS)).reset_index(drop=True)
    return out


def compute_single_step_features_from_history(
    history_values: list[float] | np.ndarray,
    timestamp: pd.Timestamp,
    sensor_row: dict[str, float] | None = None,
) -> dict[str, float]:
    """Compute a single feature dict for recursive multi-step forecasting.

    history_values: chronological list/array of past target values ending at t-1.
    Requires at least 144 values for lag_144 (falls back to earliest available if shorter).
    """
    arr = np.asarray(history_values, dtype=float)
    n = len(arr)
    feats: dict[str, float] = {}

    for step in LAG_STEPS:
        idx = n - step
        feats[f"lag_{step}"] = float(arr[idx]) if idx >= 0 else float(arr[0])

    w1 = arr[-6:] if n >= 6 else arr
    w6 = arr[-36:] if n >= 36 else arr
    feats["roll_mean_1h"] = float(np.mean(w1))
    feats["roll_std_1h"] = float(np.std(w1, ddof=1)) if len(w1) > 1 else 0.0
    feats["roll_mean_6h"] = float(np.mean(w6))
    feats["roll_std_6h"] = float(np.std(w6, ddof=1)) if len(w6) > 1 else 0.0

    minute_of_day = timestamp.hour * 60 + timestamp.minute
    angle = 2.0 * np.pi * minute_of_day / 1440.0
    feats["hour"] = float(timestamp.hour)
    feats["minute_of_day"] = float(minute_of_day)
    feats["sin_time"] = float(np.sin(angle))
    feats["cos_time"] = float(np.cos(angle))
    feats["day_of_week"] = float(timestamp.dayofweek)
    feats["is_weekend"] = float(1.0 if timestamp.dayofweek >= 5 else 0.0)

    if sensor_row is not None:
        for col in SENSOR_COLUMNS:
            feats[col] = float(sensor_row[col])

    return feats
