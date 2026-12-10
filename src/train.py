"""Training and evaluation pipeline for household appliance energy forecasting.

Trains both:
- "full" variant: UCI sensors + lags + rolling + time features
- "lite" variant: lags + rolling + time features only (works on any uploaded CSV)

Fixes random seeds, splits chronologically (70/15/15), tunes on validation only,
evaluates once on the held-out test set across 10m, 1h, and 24h horizons,
and saves joblib models, metadata JSONs, metrics.json, and diagnostic plots.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from src.features import (
    FULL_FEATURE_COLUMNS,
    LITE_FEATURE_COLUMNS,
    SENSOR_COLUMNS,
    build_feature_dataframe,
    compute_single_step_features_from_history,
    load_and_clean_uci,
)

RANDOM_SEED = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "energydata_complete.csv"
MODELS_DIR = ROOT_DIR / "models"
PLOTS_DIR = MODELS_DIR / "plots"


def ensure_dataset(csv_path: Path = DATA_PATH) -> Path:
    """Ensure the UCI Appliances Energy Prediction CSV exists locally."""
    if csv_path.exists():
        return csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=374)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df.to_csv(csv_path, index=False)
    return csv_path


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, mae_persistence: float | None = None
) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and optional skill score vs persistence."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    out = {"mae": mae, "rmse": rmse, "r2": r2}
    if mae_persistence is not None and mae_persistence > 0:
        out["skill_vs_persistence"] = float(1.0 - (mae / mae_persistence))
    return out


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame strictly chronologically without shuffling."""
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return (
        df.iloc[:i_train].copy(),
        df.iloc[i_train:i_val].copy(),
        df.iloc[i_val:].copy(),
    )


def evaluate_baselines(
    train_df: pd.DataFrame, eval_df: pd.DataFrame, target_col: str = "Appliances"
) -> dict[str, dict[str, float]]:
    """Evaluate persistence, seasonal persistence (24h), and time-of-day mean."""
    y_true = eval_df[target_col].to_numpy(dtype=float)

    y_pers = eval_df["lag_1"].to_numpy(dtype=float)
    mae_pers = float(mean_absolute_error(y_true, y_pers))

    y_seas = eval_df["lag_144"].to_numpy(dtype=float)

    tod_means = train_df.groupby("minute_of_day")[target_col].mean()
    global_mean = float(train_df[target_col].mean())
    y_tod = eval_df["minute_of_day"].map(tod_means).fillna(global_mean).to_numpy(dtype=float)

    return {
        "persistence": compute_metrics(y_true, y_pers, mae_pers),
        "seasonal_persistence_24h": compute_metrics(y_true, y_seas, mae_pers),
        "mean_by_time_of_day": compute_metrics(y_true, y_tod, mae_pers),
    }


def _build_candidates() -> dict[str, list[tuple[str, Any]]]:
    """Return candidate model families and small validation grids."""
    ridge_grid = [
        (f"Ridge(alpha={a})", Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=a))]))
        for a in (1.0, 10.0, 100.0, 500.0)
    ]
    rf_grid = [
        (
            f"RandomForest(depth={d}, leaf={l})",
            RandomForestRegressor(
                n_estimators=150,
                max_depth=d,
                min_samples_leaf=l,
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        )
        for d, l in ((10, 5), (16, 3), (None, 5))
    ]
    if HAS_LIGHTGBM:
        gb_grid = [
            (
                f"LightGBM(leaves={nl}, lr={lr}, n={ne})",
                LGBMRegressor(
                    n_estimators=ne,
                    learning_rate=lr,
                    num_leaves=nl,
                    subsample_for_bin=50000,
                    min_child_samples=20,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    verbose=-1,
                ),
            )
            for nl, lr, ne in ((31, 0.05, 300), (63, 0.03, 400), (15, 0.05, 250))
        ]
        gb_name = "LightGBM"
    else:
        gb_grid = [
            (
                f"HistGradientBoosting(depth={d}, lr={lr})",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=lr,
                    max_depth=d,
                    random_state=RANDOM_SEED,
                ),
            )
            for d, lr in ((6, 0.05), (10, 0.03), (None, 0.05))
        ]
        gb_name = "HistGradientBoosting"

    return {"Ridge": ridge_grid, "RandomForest": rf_grid, gb_name: gb_grid}


def fit_quantile_models(
    X_train: pd.DataFrame, y_train: np.ndarray
) -> tuple[Any, Any]:
    """Train 10th and 90th percentile models for prediction intervals."""
    models = {}
    for q in (0.10, 0.90):
        if HAS_LIGHTGBM:
            m = LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                random_state=RANDOM_SEED,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=250,
                learning_rate=0.05,
                random_state=RANDOM_SEED,
            )
        m.fit(X_train, y_train)
        models[q] = m
    return models[0.10], models[0.90]


def recursive_horizon_eval(
    model: Any,
    df_full: pd.DataFrame,
    test_start_idx: int,
    feature_cols: list[str],
    horizon_steps: int,
    stride: int,
    use_sensors: bool,
) -> dict[str, float]:
    """Evaluate multi-step recursive forecast on the test set against persistence.

    Batches all rolling origins at each forecast step k=1..horizon_steps so
    model.predict() is called only `horizon_steps` times instead of O(N*H).
    """
    y_all = df_full["Appliances"].to_numpy(dtype=float)
    dates = df_full["date"].to_numpy()
    n = len(df_full)
    origins = list(range(test_start_idx, n - horizon_steps, stride))

    histories = [list(y_all[max(0, t0 - 150) : t0 + 1]) for t0 in origins]
    pers_vals = [float(y_all[t0]) for t0 in origins]
    sensor_rows = (
        [{c: float(df_full.iloc[t0][c]) for c in SENSOR_COLUMNS} for t0 in origins]
        if use_sensors
        else [None] * len(origins)
    )
    t0_timestamps = [pd.Timestamp(dates[t0]) for t0 in origins]

    all_true: list[float] = []
    all_pred: list[float] = []
    all_pers: list[float] = []

    for step in range(1, horizon_steps + 1):
        rows = []
        for idx, t0 in enumerate(origins):
            ts = t0_timestamps[idx] + pd.Timedelta(minutes=10 * step)
            feat_dict = compute_single_step_features_from_history(
                histories[idx], ts, sensor_row=sensor_rows[idx]
            )
            rows.append([feat_dict[c] for c in feature_cols])

        X_step = pd.DataFrame(rows, columns=feature_cols)
        preds = np.clip(model.predict(X_step), 0.0, None)

        for idx, t0 in enumerate(origins):
            y_hat = float(preds[idx])
            histories[idx].append(y_hat)
            all_true.append(float(y_all[t0 + step]))
            all_pred.append(y_hat)
            all_pers.append(pers_vals[idx])

    y_true_arr = np.array(all_true)
    y_pred_arr = np.array(all_pred)
    y_pers_arr = np.array(all_pers)
    mae_pers = float(mean_absolute_error(y_true_arr, y_pers_arr))
    res = compute_metrics(y_true_arr, y_pred_arr, mae_pers)
    res["persistence_mae"] = mae_pers
    res["persistence_rmse"] = float(np.sqrt(mean_squared_error(y_true_arr, y_pers_arr)))
    res["n_origins"] = len(origins)
    return res


def train_variant(
    variant_name: str,
    feature_cols: list[str],
    df_feat: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    data_stats: dict,
) -> dict[str, Any]:
    """Tune, train, evaluate, and save one model variant ('full' or 'lite')."""
    X_train, y_train = train_df[feature_cols], train_df["Appliances"].to_numpy(dtype=float)
    X_val, y_val = val_df[feature_cols], val_df["Appliances"].to_numpy(dtype=float)
    X_test, y_test = test_df[feature_cols], test_df["Appliances"].to_numpy(dtype=float)

    val_baselines = evaluate_baselines(train_df, val_df)
    val_pers_mae = val_baselines["persistence"]["mae"]

    candidates = _build_candidates()
    family_best: dict[str, dict[str, Any]] = {}
    best_overall = None

    for family, grid in candidates.items():
        best_fam = None
        for label, estimator in grid:
            estimator.fit(X_train, y_train)
            val_pred = np.clip(estimator.predict(X_val), 0.0, None)
            m = compute_metrics(y_val, val_pred, val_pers_mae)
            entry = {"label": label, "estimator": estimator, "val_metrics": m}
            if best_fam is None or m["mae"] < best_fam["val_metrics"]["mae"]:
                best_fam = entry
        family_best[family] = best_fam
        if best_overall is None or best_fam["val_metrics"]["mae"] < best_overall["val_metrics"]["mae"]:
            best_overall = best_fam

    assert best_overall is not None
    # Refit best model on train+val? Keep strictly fit on train to preserve val-tuned
    # integrity and consistent residual/feature stats, or report test once.
    best_model = best_overall["estimator"]

    # Evaluate all family winners once on test set for comparison chart
    test_baselines = evaluate_baselines(train_df, test_df)
    test_pers_mae = test_baselines["persistence"]["mae"]

    test_family_metrics: dict[str, dict[str, float]] = {}
    for family, entry in family_best.items():
        pred = np.clip(entry["estimator"].predict(X_test), 0.0, None)
        test_family_metrics[family] = compute_metrics(y_test, pred, test_pers_mae)

    test_pred_best = np.clip(best_model.predict(X_test), 0.0, None)
    test_10m_metrics = compute_metrics(y_test, test_pred_best, test_pers_mae)

    # Quantile models for 80% prediction interval
    q10_model, q90_model = fit_quantile_models(X_train, y_train)
    q10_pred = np.clip(q10_model.predict(X_test), 0.0, None)
    q90_pred = np.clip(q90_model.predict(X_test), 0.0, None)
    coverage_80 = float(np.mean((y_test >= q10_pred) & (y_test <= q90_pred)))

    # Multi-step recursive evaluation on test set
    test_start_idx = len(train_df) + len(val_df)
    use_sensors = variant_name == "full"
    h_1h = recursive_horizon_eval(
        best_model, df_feat, test_start_idx, feature_cols,
        horizon_steps=6, stride=6, use_sensors=use_sensors,
    )
    h_24h = recursive_horizon_eval(
        best_model, df_feat, test_start_idx, feature_cols,
        horizon_steps=144, stride=24, use_sensors=use_sensors,
    )
    h_24h["confidence_note"] = "Lower confidence: 144-step recursive forecast accumulates error."

    # Save joblib artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / f"{variant_name}_model.joblib")
    joblib.dump(q10_model, MODELS_DIR / f"{variant_name}_q10.joblib")
    joblib.dump(q90_model, MODELS_DIR / f"{variant_name}_q90.joblib")

    metadata = {
        "variant": variant_name,
        "selected_model": best_overall["label"],
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "split_sizes": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "training_stats": data_stats,
        "val_baselines": val_baselines,
        "val_best_metrics": best_overall["val_metrics"],
        "test_baselines": test_baselines,
        "test_family_metrics": test_family_metrics,
        "test_horizons": {
            "10min": test_10m_metrics,
            "1hour_recursive": h_1h,
            "24hour_recursive": h_24h,
        },
        "interval_80_test_coverage": coverage_80,
    }

    with open(MODELS_DIR / f"{variant_name}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "metadata": metadata,
        "best_model": best_model,
        "test_pred": test_pred_best,
        "q10_pred": q10_pred,
        "q90_pred": q90_pred,
    }


def generate_plots(
    test_df: pd.DataFrame,
    full_res: dict[str, Any],
    lite_res: dict[str, Any],
) -> None:
    """Create the 4 required diagnostic plots in models/plots/."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    y_test = test_df["Appliances"].to_numpy(dtype=float)
    dates = pd.to_datetime(test_df["date"])

    # 1. Actual vs predicted over a sample week (1008 steps = 7 days)
    week_n = min(1008, len(test_df))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(dates.iloc[:week_n], y_test[:week_n], label="Actual", color="#1e293b", lw=1.3)
    ax.plot(
        dates.iloc[:week_n],
        full_res["test_pred"][:week_n],
        label="Predicted (Full)",
        color="#2563eb",
        lw=1.2,
        alpha=0.9,
    )
    ax.fill_between(
        dates.iloc[:week_n],
        full_res["q10_pred"][:week_n],
        full_res["q90_pred"][:week_n],
        color="#93c5fd",
        alpha=0.35,
        label="80% Prediction Interval (q10–q90)",
    )
    ax.set_title("Test Set Sample Week: Actual vs Predicted Appliance Energy (10-min)")
    ax.set_ylabel("Energy (Wh / 10 min)")
    ax.set_xlabel("Timestamp")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "actual_vs_predicted_week.png", dpi=150)
    plt.close(fig)

    # 2. Residual distribution
    residuals = y_test - full_res["test_pred"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(residuals, bins=60, color="#3b82f6", edgecolor="white", alpha=0.85)
    ax.axvline(0, color="#dc2626", linestyle="--", lw=1.4, label="Zero error")
    ax.axvline(np.mean(residuals), color="#0f172a", linestyle=":", lw=1.4, label=f"Mean={np.mean(residuals):.1f}")
    ax.set_title("Test Set Residual Distribution (Actual - Predicted, Full Model)")
    ax.set_xlabel("Residual (Wh / 10 min)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "residual_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Feature importance (top 15)
    model = full_res["best_model"]
    feat_cols = full_res["metadata"]["feature_columns"]
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "named_steps") and hasattr(model.named_steps["model"], "coef_"):
        importances = np.abs(model.named_steps["model"].coef_)
    else:
        importances = np.zeros(len(feat_cols))

    order = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh([feat_cols[i] for i in order], importances[order], color="#0d9488")
    ax.set_title("Top 15 Feature Importances (Full Model)")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # 4. Model vs baseline bar chart
    full_meta = full_res["metadata"]
    lite_meta = lite_res["metadata"]
    labels = [
        "Persistence",
        "Seasonal (24h)",
        "ToD Mean",
        "Full: Ridge",
        "Full: RF",
        "Full: GB",
        "Lite: Best",
    ]
    maes = [
        full_meta["test_baselines"]["persistence"]["mae"],
        full_meta["test_baselines"]["seasonal_persistence_24h"]["mae"],
        full_meta["test_baselines"]["mean_by_time_of_day"]["mae"],
        full_meta["test_family_metrics"]["Ridge"]["mae"],
        full_meta["test_family_metrics"]["RandomForest"]["mae"],
        full_meta["test_family_metrics"][
            "LightGBM" if "LightGBM" in full_meta["test_family_metrics"] else "HistGradientBoosting"
        ]["mae"],
        lite_meta["test_horizons"]["10min"]["mae"],
    ]
    colors = ["#94a3b8", "#94a3b8", "#94a3b8", "#60a5fa", "#3b82f6", "#1d4ed8", "#0d9488"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(labels, maes, color=colors)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_title("Test Set MAE: Models vs Baselines (10-min Horizon)")
    ax.set_ylabel("MAE (Wh / 10 min)")
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_vs_baseline.png", dpi=150)
    plt.close(fig)


def run_training() -> dict[str, Any]:
    """Execute the full Phase 1 training and evaluation pipeline."""
    csv_path = ensure_dataset()
    df_clean, data_stats = load_and_clean_uci(str(csv_path))
    df_feat = build_feature_dataframe(df_clean, drop_na=True)

    train_df, val_df, test_df = chronological_split(df_feat, 0.70, 0.15)

    full_res = train_variant(
        "full", list(FULL_FEATURE_COLUMNS), df_feat, train_df, val_df, test_df, data_stats
    )
    lite_res = train_variant(
        "lite", list(LITE_FEATURE_COLUMNS), df_feat, train_df, val_df, test_df, data_stats
    )

    generate_plots(test_df, full_res, lite_res)

    summary = {
        "dataset": {
            "name": "UCI Appliances Energy Prediction (id=374)",
            "rows_raw": data_stats["raw_rows"],
            "rows_after_lags": len(df_feat),
            "target_skewness": data_stats["target_skewness"],
            "split": full_res["metadata"]["split_sizes"],
        },
        "full_model": {
            "selected_model": full_res["metadata"]["selected_model"],
            "test_baselines": full_res["metadata"]["test_baselines"],
            "test_family_metrics": full_res["metadata"]["test_family_metrics"],
            "test_horizons": full_res["metadata"]["test_horizons"],
            "interval_80_test_coverage": full_res["metadata"]["interval_80_test_coverage"],
        },
        "lite_model": {
            "selected_model": lite_res["metadata"]["selected_model"],
            "test_baselines": lite_res["metadata"]["test_baselines"],
            "test_family_metrics": lite_res["metadata"]["test_family_metrics"],
            "test_horizons": lite_res["metadata"]["test_horizons"],
            "interval_80_test_coverage": lite_res["metadata"]["interval_80_test_coverage"],
        },
    }

    for out_path in (MODELS_DIR / "metrics.json", ROOT_DIR / "metrics.json"):
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_training()
    print(json.dumps(res, indent=2))
