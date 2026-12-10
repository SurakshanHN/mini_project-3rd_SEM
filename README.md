# Forecasting Household Appliance Energy Use (SDG 7.3.1)

Academic project aligned with **UN Sustainable Development Goal 7, Target 7.3, Indicator 7.3.1 (Energy Intensity / Efficiency)**. Forecasts household appliance energy consumption (`Wh per 10 min`) from indoor temperature/humidity sensors, outdoor weather, and strictly past load history, and pairs forecasts with quantified, actionable load-reduction recommendations.

## Repository Structure

```text
├── app/
│   ├── main.py                  # FastAPI backend & API endpoints
│   ├── forecasting.py           # Resampling, unit conversion, backtest & recommendations
│   ├── sample_data/
│   │   ├── uci_sample.csv       # 10-day UCI slice (triggers Full model)
│   │   └── forcasting_ac_fridge.csv # 10-day synthetic AC/fridge load (triggers Lite model)
│   └── static/                  # Single-page UI (HTML/CSS/JS + Chart.js CDN)
├── data/
│   └── energydata_complete.csv  # UCI Appliances Energy Prediction (id=374, 19,735 rows)
├── models/
│   ├── full_model.joblib        # Full model (sensors + lags + time)
│   ├── full_q10.joblib / full_q90.joblib
│   ├── full_metadata.json
│   ├── lite_model.joblib        # Lite model (lags + time only)
│   ├── lite_q10.joblib / lite_q90.joblib
│   ├── lite_metadata.json
│   ├── metrics.json             # Full evaluation summary
│   └── plots/                   # Diagnostic plots (actual vs pred, residuals, importance, bar chart)
├── notebooks/
│   └── train_model.ipynb        # Google Colab-compatible end-to-end training notebook
├── src/
│   ├── features.py              # Leak-free lag, rolling, and cyclical time features
│   └── train.py                 # Chronological training, tuning, multi-horizon eval & plots
├── metrics.json                 # Copy of test metrics at repo root
└── requirements.txt
```

## Setup & Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Retrain (Phase 1)

```bash
python -m src.train
```

This fetches UCI dataset `id=374` (if not already in `data/`), splits chronologically `70% / 15% / 15%`, tunes Ridge, RandomForest, and LightGBM on validation only, evaluates once on the test set across **10-min**, **1-hour (recursive)**, and **24-hour (recursive)** horizons, and writes models, `metrics.json`, and plots to `models/`.

You can also run `notebooks/train_model.ipynb` top-to-bottom on Google Colab.

## How to Run the Demo Website (Phase 2)

```bash
uvicorn app.main:app
```

Then open `http://127.0.0.1:8000` in your browser.

## Results Summary (Held-out Test Set, 2,939 rows)

| Model / Baseline (10-min Horizon) | MAE (Wh) | RMSE (Wh) | R² | Skill vs Persistence |
|---|---:|---:|---:|---:|
| **Persistence (`lag_1`)** | 26.72 | 66.79 | 0.461 | 0.0% |
| **Seasonal Persistence (`24h`)** | 52.62 | 109.59 | -0.451 | -96.9% |
| **Mean by Time-of-Day** | 48.04 | 86.54 | 0.095 | -79.8% |
| **Full Model (`Ridge alpha=100`)** | 27.12 | 60.27 | 0.561 | -1.5% |
| **Lite Model (`RandomForest depth=10`)** | **25.57** | **58.89** | **0.581** | **+4.3%** |

### Multi-Horizon Evaluation (vs Persistence)
- **1-hour recursive (6 steps):** Full `Ridge` MAE = **37.14 Wh** vs Persistence **39.71 Wh** (**+6.5% skill**); Lite `RandomForest` MAE = **39.48 Wh** (**+0.6% skill**).
- **24-hour recursive (144 steps, lower confidence):** Full `Ridge` MAE = **53.28 Wh** vs Persistence **62.83 Wh** (**+15.2% skill**, R² ≈ 0.00).

### Honest Findings
- The target (`Appliances`) is heavily right-skewed (**skewness = 3.39**, median 60 Wh, mean 97.7 Wh, max 1,080 Wh). Sudden human-driven appliance spikes make 10-minute persistence a tough baseline to beat.
- Under a strict chronological split (Jan–Apr train/val, May test), indoor/outdoor temperatures drift seasonally, causing tree models on all 25 sensors to overfit winter regimes (`MAE ~40 Wh` on test), while `Ridge` and the sensor-free `Lite` `RandomForest` generalize much better.
- **Disclaimer:** Training data is whole-house "appliances" load from one house in Belgium (Jan–May 2016), not per-appliance sub-meters; predictions for other appliances use the Lite model and are indicative.
