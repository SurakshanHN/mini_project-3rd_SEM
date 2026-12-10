"""FastAPI backend for Household Appliance Energy Forecasting demo."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.forecasting import SAMPLE_DIR, inspect_csv, run_forecast_pipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"

SAMPLE_FILES = {
    "uci": SAMPLE_DIR / "uci_sample.csv",
    "synthetic": SAMPLE_DIR / "forcasting_ac_fridge.csv",
}

app = FastAPI(
    title="Household Appliance Energy Forecasting (SDG 7.3.1)",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/sample/{sample_name}")
def inspect_sample(sample_name: str) -> dict:
    if sample_name not in SAMPLE_FILES:
        raise HTTPException(status_code=404, detail=f"Unknown sample '{sample_name}'.")
    raw_bytes = SAMPLE_FILES[sample_name].read_bytes()
    try:
        info = inspect_csv(raw_bytes)
        info["sample_name"] = sample_name
        return info
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/inspect")
async def inspect_upload(file: UploadFile = File(...)) -> dict:
    raw_bytes = await file.read()
    try:
        info = inspect_csv(raw_bytes)
        info["filename"] = file.filename
        return info
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/forecast")
async def forecast_endpoint(
    file: Optional[UploadFile] = File(None),
    sample_name: Optional[str] = Form(None),
    timestamp_col: str = Form(...),
    energy_col: str = Form(...),
    unit: str = Form("wh_per_interval"),
    appliance_type: str = Form("other"),
    base_rate: float = Form(8.0),
    peak_start: Optional[str] = Form(None),
    peak_end: Optional[str] = Form(None),
    peak_rate: Optional[str] = Form(None),
) -> dict:
    if file is not None:
        raw_bytes = await file.read()
    elif sample_name and sample_name in SAMPLE_FILES:
        raw_bytes = SAMPLE_FILES[sample_name].read_bytes()
    else:
        raise HTTPException(status_code=400, detail="Please upload a CSV file or select a sample dataset.")

    def _opt_int(val: Optional[str]) -> Optional[int]:
        if val is None or val.strip() == "":
            return None
        return int(val)

    def _opt_float(val: Optional[str]) -> Optional[float]:
        if val is None or val.strip() == "":
            return None
        return float(val)

    try:
        p_start = _opt_int(peak_start)
        p_end = _opt_int(peak_end)
        p_rate = _opt_float(peak_rate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Peak hours and peak rate must be valid numbers.") from exc

    if base_rate < 0:
        raise HTTPException(status_code=400, detail="Tariff rate cannot be negative.")

    try:
        return run_forecast_pipeline(
            raw_bytes=raw_bytes,
            timestamp_col=timestamp_col,
            energy_col=energy_col,
            unit=unit,
            appliance_type=appliance_type,
            base_rate=base_rate,
            peak_start=p_start,
            peak_end=p_end,
            peak_rate=p_rate,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
