"""Core forecasting, resampling, backtesting, and recommendation logic for Phase 2."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.features import (
    FULL_FEATURE_COLUMNS,
    LITE_FEATURE_COLUMNS,
    SENSOR_COLUMNS,
    build_feature_dataframe,
    compute_single_step_features_from_history,
    parse_timestamps,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_data"

APPLIANCE_TIPS: dict[str, dict[str, Any]] = {
    "ac": {
        "title": "Raise AC setpoint by 1–2°C & clean filters",
        "detail": "Each 1°C increase in cooling setpoint (e.g. 24°C -> 25°C) typically cuts compressor energy by ~6–8%. Clean air filters monthly and use sleep/eco mode overnight.",
        "saving_pct": 0.10,
    },
    "fridge": {
        "title": "Check door seals, coil dust & thermostat (3–5°C)",
        "detail": "Keep fridge at 3–5°C and freezer at -18°C, avoid placing hot food inside, and vacuum rear condenser coils every 6 months to prevent long compressor runs.",
        "saving_pct": 0.08,
    },
    "washing_machine": {
        "title": "Run full loads on cold/eco wash cycles",
        "detail": "Heating water accounts for ~75–85% of a washing machine's energy. Switching from 60°C to 30°C/cold wash and batching full loads in off-peak hours cuts usage sharply.",
        "saving_pct": 0.15,
    },
    "water_heater": {
        "title": "Lower geyser thermostat to 50–55°C & use a timer",
        "detail": "Keeping a storage water heater at 50–55°C (instead of 65°C+) and switching it on only 20–30 min before use avoids continuous standby heat loss.",
        "saving_pct": 0.18,
    },
    "lighting": {
        "title": "Replace remaining halogens/CFLs with LEDs & add timers",
        "detail": "LEDs use 75–80% less energy than incandescent bulbs. Occupancy sensors or dusk-to-dawn timers prevent daytime or empty-room lighting waste.",
        "saving_pct": 0.12,
    },
    "other": {
        "title": "Use smart power strips for phantom/standby loads",
        "detail": "Entertainment consoles, routers, chargers, and microwaves draw continuous standby power. Grouping them on a switched strip eliminates idle overnight draw.",
        "saving_pct": 0.07,
    },
}


class ModelBundle:
    """Lazy-loaded pre-trained full & lite model artifacts."""

    def __init__(self) -> None:
        self.full_model = joblib.load(MODELS_DIR / "full_model.joblib")
        self.full_q10 = joblib.load(MODELS_DIR / "full_q10.joblib")
        self.full_q90 = joblib.load(MODELS_DIR / "full_q90.joblib")
        self.full_meta = json.loads((MODELS_DIR / "full_metadata.json").read_text(encoding="utf-8"))

        self.lite_model = joblib.load(MODELS_DIR / "lite_model.joblib")
        self.lite_q10 = joblib.load(MODELS_DIR / "lite_q10.joblib")
        self.lite_q90 = joblib.load(MODELS_DIR / "lite_q90.joblib")
        self.lite_meta = json.loads((MODELS_DIR / "lite_metadata.json").read_text(encoding="utf-8"))


_BUNDLE: ModelBundle | None = None


def get_bundle() -> ModelBundle:
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = ModelBundle()
    return _BUNDLE


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded file is empty.")
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc
    if df.empty or len(df.columns) < 2:
        raise ValueError("CSV must contain at least 2 columns (timestamp and energy) and non-empty rows.")
    return df


def inspect_csv(raw_bytes: bytes) -> dict[str, Any]:
    """Inspect CSV columns and auto-detect timestamp, energy, unit hint, and UCI schema."""
    df = _read_csv_bytes(raw_bytes)
    cols = list(df.columns)

    # Auto-detect timestamp column
    ts_col = None
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in ("date", "time", "timestamp", "datetime", "dt")):
            parsed = parse_timestamps(df[c].head(20))
            if parsed.notna().mean() >= 0.7:
                ts_col = c
                break
    if ts_col is None:
        for c in cols:
            if df[c].dtype == object:
                parsed = parse_timestamps(df[c].head(20))
                if parsed.notna().mean() >= 0.7:
                    ts_col = c
                    break
    if ts_col is None:
        ts_col = cols[0]

    # Auto-detect energy column
    energy_col = None
    preferred = ("appliances", "energy", "power", "wh", "kwh", "watt", "load", "usage", "consumption")
    for key in preferred:
        for c in cols:
            if c == ts_col:
                continue
            if key in c.lower() and pd.api.types.is_numeric_dtype(df[c]):
                energy_col = c
                break
        if energy_col is not None:
            break
    if energy_col is None:
        for c in cols:
            if c != ts_col and pd.api.types.is_numeric_dtype(df[c]):
                energy_col = c
                break
    if energy_col is None:
        energy_col = [c for c in cols if c != ts_col][0]

    # Unit hint from column name
    el = energy_col.lower()
    if "kwh" in el:
        unit_hint = "kwh"
    elif "kw" in el:
        unit_hint = "kw"
    elif "watt" in el or el.endswith("_w") or el == "w":
        unit_hint = "w"
    else:
        unit_hint = "wh_per_interval"

    is_uci = all(c in cols for c in SENSOR_COLUMNS)
    return {
        "columns": cols,
        "row_count": len(df),
        "detected_timestamp_col": ts_col,
        "detected_energy_col": energy_col,
        "detected_unit_hint": unit_hint,
        "is_uci_schema": is_uci,
        "preview": df.head(5).fillna("").astype(str).to_dict(orient="records"),
    }


def _convert_and_resample(
    df: pd.DataFrame,
    timestamp_col: str,
    energy_col: str,
    unit: str,
    is_uci: bool,
) -> tuple[pd.DataFrame, float]:
    """Validate, convert units to Wh per 10 min, and resample to 10-minute grid."""
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in CSV.")
    if energy_col not in df.columns:
        raise ValueError(f"Energy column '{energy_col}' not found in CSV.")
    if timestamp_col == energy_col:
        raise ValueError("Timestamp and energy columns must be different.")

    work = df.copy()
    work["_ts"] = parse_timestamps(work[timestamp_col])
    invalid_ts = int(work["_ts"].isna().sum())
    if invalid_ts > len(work) * 0.5:
        raise ValueError(
            f"Column '{timestamp_col}' could not be parsed as timestamps ({invalid_ts}/{len(work)} invalid)."
        )
    work = work.dropna(subset=["_ts"]).sort_values("_ts").drop_duplicates(subset=["_ts"])

    work["_val"] = pd.to_numeric(work[energy_col], errors="coerce")
    nan_vals = int(work["_val"].isna().sum())
    if nan_vals > len(work) * 0.5:
        raise ValueError(
            f"Column '{energy_col}' contains mostly non-numeric or missing values ({nan_vals}/{len(work)})."
        )
    if (work["_val"].dropna() < 0).any():
        raise ValueError(f"Column '{energy_col}' contains negative energy values, which are invalid.")

    # Detect native sampling interval
    diffs = work["_ts"].diff().dropna().dt.total_seconds() / 60.0
    diffs = diffs[diffs > 0]
    if diffs.empty:
        raise ValueError("Not enough valid distinct timestamps to determine sampling interval.")
    native_interval_min = float(diffs.median())

    span_hours = (work["_ts"].max() - work["_ts"].min()).total_seconds() / 3600.0
    if span_hours < 23.5:
        raise ValueError(
            f"Uploaded data spans only {span_hours:.1f} hours. At least 24 hours of data is required for forecasting."
        )

    # Convert native values to average Power (W) before resampling so total energy is preserved
    if unit == "w":
        work["_power_w"] = work["_val"]
    elif unit == "kw":
        work["_power_w"] = work["_val"] * 1000.0
    elif unit == "wh_per_interval":
        work["_power_w"] = work["_val"] * (60.0 / native_interval_min)
    elif unit == "kwh":
        work["_power_w"] = work["_val"] * 1000.0 * (60.0 / native_interval_min)
    else:
        raise ValueError(f"Unsupported unit '{unit}'. Choose wh_per_interval, w, kw, or kwh.")

    work = work.set_index("_ts")
    keep_cols = ["_power_w"] + (list(SENSOR_COLUMNS) if is_uci else [])
    for col in keep_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    resampled = work[keep_cols].resample("10min").mean().interpolate(method="time", limit=6).ffill().bfill()
    resampled = resampled.reset_index().rename(columns={"_ts": "date"})
    # Convert 10-min mean Power (W) -> Wh per 10-min interval
    resampled["Appliances"] = resampled["_power_w"] * (10.0 / 60.0)
    resampled = resampled.drop(columns=["_power_w"])

    if len(resampled) < 144:
        raise ValueError(
            f"Only {len(resampled)} 10-minute intervals after resampling; at least 144 (24 hours) are required."
        )
    return resampled, native_interval_min


def _tariff_for_hour(
    hour: int,
    base_rate: float,
    peak_start: int | None,
    peak_end: int | None,
    peak_rate: float | None,
) -> float:
    if peak_start is not None and peak_end is not None and peak_rate is not None:
        if peak_start <= peak_end:
            in_peak = peak_start <= hour < peak_end
        else:
            in_peak = hour >= peak_start or hour < peak_end
        if in_peak:
            return peak_rate
    return base_rate


def _run_personalized_backtest(df_10m: pd.DataFrame) -> dict[str, Any] | None:
    """If 7+ days (>= 1008 rows), fit a quick lite model on first 80% and backtest on last 20%."""
    if len(df_10m) < 1008:
        return None
    feat_df = build_feature_dataframe(df_10m[["date", "Appliances"]], drop_na=True)
    if len(feat_df) < 200:
        return None

    split = int(len(feat_df) * 0.80)
    train_df = feat_df.iloc[:split]
    test_df = feat_df.iloc[split:]

    cols = list(LITE_FEATURE_COLUMNS)
    model = RandomForestRegressor(
        n_estimators=60,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[cols], train_df["Appliances"].to_numpy(float))
    preds = np.clip(model.predict(test_df[cols]), 0.0, None)
    y_true = test_df["Appliances"].to_numpy(float)
    y_pers = test_df["lag_1"].to_numpy(float)

    mae_model = float(mean_absolute_error(y_true, preds))
    rmse_model = float(np.sqrt(mean_squared_error(y_true, preds)))
    mae_pers = float(mean_absolute_error(y_true, y_pers))
    skill = float(1.0 - mae_model / mae_pers) if mae_pers > 0 else 0.0

    return {
        "enabled": True,
        "days_available": round(len(df_10m) / 144.0, 1),
        "train_points": len(train_df),
        "holdout_points": len(test_df),
        "model_mae_wh": round(mae_model, 2),
        "model_rmse_wh": round(rmse_model, 2),
        "persistence_mae_wh": round(mae_pers, 2),
        "skill_vs_persistence": round(skill, 4),
    }


def _build_recommendations(
    df_10m: pd.DataFrame,
    appliance_type: str,
    base_rate: float,
    peak_start: int | None,
    peak_end: int | None,
    peak_rate: float | None,
) -> list[dict[str, Any]]:
    """Generate quantified data-driven and appliance-specific reduction recommendations."""
    recs: list[dict[str, Any]] = []
    y = df_10m["Appliances"].to_numpy(float)
    dt = pd.to_datetime(df_10m["date"])
    hours = dt.dt.hour
    dow = dt.dt.dayofweek

    mean_wh_10m = float(np.mean(y))
    monthly_kwh = mean_wh_10m * 144.0 * 30.0 / 1000.0
    effective_peak_rate = peak_rate if peak_rate is not None else base_rate

    # 1. Load shifting (peak vs off-peak)
    hourly_mean = df_10m.assign(_h=hours).groupby("_h")["Appliances"].mean()
    if peak_start is not None and peak_end is not None:
        is_peak_mask = hours.apply(
            lambda h: (peak_start <= h < peak_end) if peak_start <= peak_end else (h >= peak_start or h < peak_end)
        )
        peak_window_label = f"{peak_start:02d}:00–{peak_end:02d}:00"
    else:
        top_hours = set(hourly_mean.nlargest(4).index.tolist())
        is_peak_mask = hours.isin(top_hours)
        sorted_h = sorted(top_hours)
        peak_window_label = ", ".join(f"{h:02d}:00" for h in sorted_h)

    peak_kwh_per_day = float(y[is_peak_mask].sum()) / (len(y) / 144.0) / 1000.0
    shiftable_kwh_month = peak_kwh_per_day * 30.0 * 0.25
    rate_diff = max(0.0, effective_peak_rate - base_rate)
    shift_rs_month = shiftable_kwh_month * rate_diff if rate_diff > 0 else shiftable_kwh_month * base_rate * 0.15
    recs.append({
        "category": "Load Shifting (Estimate)",
        "title": f"Shift flexible runs out of high-load hours ({peak_window_label})",
        "detail": (
            f"Moving ~25% of flexible usage from your peak window ({peak_window_label}) to off-peak hours "
            f"shifts ~{shiftable_kwh_month:.1f} kWh/month."
            + (f" At Rs {effective_peak_rate:.1f} vs Rs {base_rate:.1f}/kWh, this directly lowers your bill." if rate_diff > 0 else " Even on a flat tariff, shifting reduces peak circuit strain.")
        ),
        "estimated_kwh_month": round(shiftable_kwh_month * (0.15 if rate_diff == 0 else 0.0), 1),
        "estimated_rs_month": round(shift_rs_month, 0),
    })

    # 2. Standby / idle load (10th percentile)
    p10_wh = float(np.percentile(y, 10))
    p10_watts = p10_wh * 6.0
    standby_kwh_month = (p10_wh * 0.50) * 144.0 * 30.0 / 1000.0
    standby_rs_month = standby_kwh_month * base_rate
    recs.append({
        "category": "Standby / Idle Load (Estimate)",
        "title": f"Trim baseline idle draw (~{p10_watts:.0f} W / {p10_wh:.1f} Wh per 10m)",
        "detail": (
            f"Your 10th-percentile baseline load is {p10_watts:.0f} W. Cutting half of this continuous idle draw "
            f"with smart plugs or full power-off saves ~{standby_kwh_month:.1f} kWh/month."
        ),
        "estimated_kwh_month": round(standby_kwh_month, 1),
        "estimated_rs_month": round(standby_rs_month, 0),
    })

    # 3. Abnormal spikes / long run-times
    spike_thresh = float(np.mean(y) + 2.0 * np.std(y))
    spike_mask = y > spike_thresh
    n_spikes = int(spike_mask.sum())
    days_span = max(1.0, len(y) / 144.0)
    spike_excess_kwh_month = float(np.sum(np.maximum(0.0, y[spike_mask] - np.median(y)))) / days_span * 30.0 / 1000.0 * 0.25
    spike_rs_month = spike_excess_kwh_month * base_rate
    recs.append({
        "category": "Spikes & Long Runs (Estimate)",
        "title": f"Investigate {n_spikes} high-load spike intervals (> {spike_thresh * 6:.0f} W)",
        "detail": (
            f"Detected {n_spikes} intervals above {spike_thresh:.0f} Wh/10m ({spike_thresh * 6:.0f} W) over {days_span:.1f} days. "
            f"Trimming 25% of these peak surges (e.g. avoiding simultaneous heavy loads) saves ~{spike_excess_kwh_month:.1f} kWh/month."
        ),
        "estimated_kwh_month": round(spike_excess_kwh_month, 1),
        "estimated_rs_month": round(spike_rs_month, 0),
    })

    # 4. Weekday vs Weekend pattern
    wkday_mean = float(y[dow < 5].mean()) if (dow < 5).any() else mean_wh_10m
    wkend_mean = float(y[dow >= 5].mean()) if (dow >= 5).any() else mean_wh_10m
    if abs(wkend_mean - wkday_mean) > 1e-6:
        higher_lbl = "Weekends" if wkend_mean > wkday_mean else "Weekdays"
        diff_pct = abs(wkend_mean - wkday_mean) / max(1.0, min(wkend_mean, wkday_mean)) * 100.0
        excess_kwh_month = abs(wkend_mean - wkday_mean) * (288.0 if wkend_mean > wkday_mean else 720.0) * 4.3 / 1000.0 * 0.20
    else:
        higher_lbl = "Weekdays/Weekends"
        diff_pct = 0.0
        excess_kwh_month = monthly_kwh * 0.04
    recs.append({
        "category": "Weekday vs Weekend (Estimate)",
        "title": f"{higher_lbl} average {diff_pct:.0f}% higher load",
        "detail": (
            f"Weekday avg is {wkday_mean * 6:.0f} W vs Weekend avg {wkend_mean * 6:.0f} W. "
            f"Moderating {higher_lbl.lower()} peak schedules by 20% of the gap saves ~{excess_kwh_month:.1f} kWh/month."
        ),
        "estimated_kwh_month": round(excess_kwh_month, 1),
        "estimated_rs_month": round(excess_kwh_month * base_rate, 0),
    })

    # 5. Appliance-specific tip
    tip = APPLIANCE_TIPS.get(appliance_type, APPLIANCE_TIPS["other"])
    tip_kwh = monthly_kwh * tip["saving_pct"]
    recs.append({
        "category": f"Appliance Tip: {appliance_type.replace('_', ' ').title()} (Estimate)",
        "title": tip["title"],
        "detail": tip["detail"],
        "estimated_kwh_month": round(tip_kwh, 1),
        "estimated_rs_month": round(tip_kwh * base_rate, 0),
    })

    return recs


def run_forecast_pipeline(
    raw_bytes: bytes,
    timestamp_col: str,
    energy_col: str,
    unit: str,
    appliance_type: str,
    base_rate: float,
    peak_start: int | None = None,
    peak_end: int | None = None,
    peak_rate: float | None = None,
) -> dict[str, Any]:
    """Run full validation, resampling, forecasting, backtesting, and recommendations."""
    df_raw = _read_csv_bytes(raw_bytes)
    is_uci = all(c in df_raw.columns for c in SENSOR_COLUMNS)

    df_10m, native_interval_min = _convert_and_resample(
        df_raw, timestamp_col=timestamp_col, energy_col=energy_col, unit=unit, is_uci=is_uci
    )

    bundle = get_bundle()
    variant = "full" if is_uci else "lite"
    if variant == "full":
        model, q10_m, q90_m, meta = bundle.full_model, bundle.full_q10, bundle.full_q90, bundle.full_meta
        feature_cols = list(FULL_FEATURE_COLUMNS)
        reason = "All 25 UCI indoor/outdoor sensor columns were detected, so the Full sensor + lag model was used."
        last_sensors = {c: float(df_10m.iloc[-1][c]) for c in SENSOR_COLUMNS}
    else:
        model, q10_m, q90_m, meta = bundle.lite_model, bundle.lite_q10, bundle.lite_q90, bundle.lite_meta
        feature_cols = list(LITE_FEATURE_COLUMNS)
        reason = "Uploaded CSV does not include the 25 UCI sensor columns, so the Lite (timestamp + energy) model was used."
        last_sensors = None

    # Recursive 24-hour forecast (144 steps of 10 minutes)
    history = df_10m["Appliances"].to_numpy(float).tolist()
    last_ts = pd.Timestamp(df_10m["date"].iloc[-1])

    fc_timestamps: list[str] = []
    fc_point: list[float] = []
    fc_q10: list[float] = []
    fc_q90: list[float] = []

    for step in range(1, 145):
        ts = last_ts + pd.Timedelta(minutes=10 * step)
        feats = compute_single_step_features_from_history(history, ts, sensor_row=last_sensors)
        X_step = pd.DataFrame([[feats[c] for c in feature_cols]], columns=feature_cols)

        y_hat = float(max(0.0, model.predict(X_step)[0]))
        y_lo = float(max(0.0, q10_m.predict(X_step)[0]))
        y_hi = float(max(0.0, q90_m.predict(X_step)[0]))

        # Ensure coherent ordering and gentle horizon widening for recursive uncertainty
        spread_factor = 1.0 + 0.25 * (step / 144.0)
        lo = min(y_lo, y_hat)
        hi = max(y_hi, y_hat)
        y_lo_adj = max(0.0, y_hat - (y_hat - lo) * spread_factor)
        y_hi_adj = y_hat + (hi - y_hat) * spread_factor

        history.append(y_hat)
        fc_timestamps.append(ts.strftime("%Y-%m-%d %H:%M"))
        fc_point.append(round(y_hat, 2))
        fc_q10.append(round(y_lo_adj, 2))
        fc_q90.append(round(y_hi_adj, 2))

    # KPIs
    next_1h_wh = float(sum(fc_point[:6]))
    next_24h_kwh = float(sum(fc_point)) / 1000.0
    est_24h_cost_rs = sum(
        (val / 1000.0) * _tariff_for_hour(pd.Timestamp(ts_s).hour, base_rate, peak_start, peak_end, peak_rate)
        for val, ts_s in zip(fc_point, fc_timestamps)
    )
    peak_idx = int(np.argmax(fc_point))
    standby_wh_10m = float(np.percentile(df_10m["Appliances"].to_numpy(float), 10))

    # Recent history for chart (last 48 hours = 288 steps)
    hist_slice = df_10m.tail(288)
    hist_timestamps = [pd.Timestamp(t).strftime("%Y-%m-%d %H:%M") for t in hist_slice["date"]]
    hist_values = [round(float(v), 2) for v in hist_slice["Appliances"]]

    # Personalized backtest if >= 7 days
    backtest = _run_personalized_backtest(df_10m)

    # Recommendations
    recommendations = _build_recommendations(
        df_10m, appliance_type, base_rate, peak_start, peak_end, peak_rate
    )

    h10 = meta["test_horizons"]["10min"]
    h1h = meta["test_horizons"]["1hour_recursive"]
    h24h = meta["test_horizons"]["24hour_recursive"]

    return {
        "model_info": {
            "variant": variant,
            "selected_model": meta["selected_model"],
            "reason": reason,
            "native_interval_minutes": round(native_interval_min, 1),
            "resampled_points": len(df_10m),
            "days_uploaded": round(len(df_10m) / 144.0, 1),
        },
        "kpis": {
            "next_1h_wh": round(next_1h_wh, 1),
            "next_1h_kwh": round(next_1h_wh / 1000.0, 3),
            "next_24h_kwh": round(next_24h_kwh, 2),
            "est_24h_cost_rs": round(est_24h_cost_rs, 2),
            "peak_time": fc_timestamps[peak_idx],
            "peak_wh_10m": fc_point[peak_idx],
            "standby_wh_10m": round(standby_wh_10m, 1),
            "standby_watts": round(standby_wh_10m * 6.0, 1),
        },
        "trust_metrics": {
            "test_10m_mae_wh": round(h10["mae"], 2),
            "test_10m_skill": round(h10["skill_vs_persistence"], 4),
            "test_1h_mae_wh": round(h1h["mae"], 2),
            "test_1h_skill": round(h1h["skill_vs_persistence"], 4),
            "test_24h_mae_wh": round(h24h["mae"], 2),
            "test_24h_skill": round(h24h["skill_vs_persistence"], 4),
            "persistence_10m_mae_wh": round(meta["test_baselines"]["persistence"]["mae"], 2),
        },
        "personalized_backtest": backtest,
        "chart": {
            "history_timestamps": hist_timestamps,
            "history_values": hist_values,
            "forecast_timestamps": fc_timestamps,
            "forecast_values": fc_point,
            "forecast_q10": fc_q10,
            "forecast_q90": fc_q90,
        },
        "recommendations": recommendations,
    }
