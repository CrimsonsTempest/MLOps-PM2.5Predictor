#!/usr/bin/env python3
"""
Evaluator Service - Hourly model performance evaluation

Responsibilities:
- Run evaluation on startup and every hour at HH:00:00
- Fetch last N rows with targets from Data Service
- Call model via nginx for batch predictions
- Calculate MAE, RMSE, skill vs persistence baseline
- Expose metrics for Prometheus/Grafana alerting
"""

import asyncio
import os
import time
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_SERVICE_URL = os.getenv("DATA_SERVICE_URL", "http://data-service:8001")
SERVING_PROXY_URL = os.getenv("SERVING_PROXY_URL", "http://serving-proxy:8080")
EVAL_WINDOW_HOURS = int(os.getenv("EVAL_WINDOW_HOURS", "168"))
MIN_SKILL = float(os.getenv("MIN_SKILL", "0.20"))

FEATURE_COLS = [
    "pm25", "relativehumidity", "temperature", "hour_sin", "hour_cos",
    "velocity_now", "velocity_1h", "pm25_rolling_std_6h",
    "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_6",
    "pm25_lag_12", "pm25_lag_24", "pm25_mean_3h", "pm25_mean_6h",
    "pm25_mean_12h", "pm25_mean_24h", "pm25_max_6h", "pm25_max_24h",
    "pm25_min_24h", "pm25_anom_6h",
]
TARGET_COLS = [f"target_delta_{h}" for h in range(1, 25)]

app = FastAPI(title="PM2.5 Evaluator Service", version="1.0.0")

EVAL_MAE = Gauge("eval_mae", "Evaluation MAE (overall)")
EVAL_RMSE = Gauge("eval_rmse", "Evaluation RMSE (overall)")
EVAL_SKILL = Gauge("eval_skill", "Skill score vs persistence baseline")
EVAL_PASSED = Gauge("eval_passed", "Evaluation passed: 1=pass, 0=fail")
EVAL_SAMPLES = Gauge("eval_samples", "Number of samples evaluated")
EVAL_LAST_RUN = Gauge("eval_last_run_timestamp", "Unix timestamp of last evaluation")
EVAL_DURATION = Histogram("eval_duration_seconds", "Evaluation duration", buckets=[1, 5, 10, 30, 60, 120, 300])
EVAL_HORIZON_MAE = Gauge("eval_horizon_mae", "Per-horizon MAE", ["horizon"])
EVAL_RUN_COUNT = Counter("eval_run_total", "Total evaluation runs")
EVAL_FAIL_COUNT = Counter("eval_fail_total", "Total failed evaluations")
REQUEST_COUNT = Counter("http_requests_total", "Total HTTP requests", ["method", "endpoint", "status"])


async def fetch_evaluation_data(client: httpx.AsyncClient) -> list[dict]:
    resp = await client.get(
        f"{DATA_SERVICE_URL}/data/train",
        params={"n": EVAL_WINDOW_HOURS},
        timeout=30.0,
    )
    resp.raise_for_status()
    return resp.json()


def extract_features_and_targets(rows: list[dict]) -> tuple[list[list[float]], list[list[float]]]:
    features = [[float(row[c]) for c in FEATURE_COLS] for row in rows]
    targets = [[float(row[c]) for c in TARGET_COLS] for row in rows]
    return features, targets


async def call_model_batch(client: httpx.AsyncClient, features: list[list[float]]) -> list[list[float]]:
    payload = {"inputs": features}
    resp = await client.post(
        f"{SERVING_PROXY_URL}/invocations",
        json=payload,
        timeout=60.0,
    )
    resp.raise_for_status()
    result = resp.json()
    predictions = result.get("predictions", result)
    if predictions and isinstance(predictions[0], list):
        return predictions
    return [list(predictions)]


def calculate_metrics(y_true: list[list[float]], y_pred: list[list[float]]) -> dict:
    y_true_arr = np.array(y_true, dtype=np.float64)
    y_pred_arr = np.array(y_pred, dtype=np.float64)
    
    model_mae = float(mean_absolute_error(y_true_arr, y_pred_arr, multioutput="uniform_average"))
    model_rmse = float(mean_squared_error(y_true_arr, y_pred_arr) ** 0.5)
    
    baseline_pred = np.zeros_like(y_true_arr, dtype=np.float64)
    baseline_mae = float(mean_absolute_error(y_true_arr, baseline_pred, multioutput="uniform_average"))
    
    skill = float(1.0 - (model_mae / baseline_mae)) if baseline_mae > 0 else 0.0
    passed = bool(model_mae < baseline_mae and skill >= MIN_SKILL)
    
    horizon_mae = []
    for i in range(y_true_arr.shape[1]):
        h_mae = float(mean_absolute_error(y_true_arr[:, i], y_pred_arr[:, i]))
        horizon_mae.append(h_mae)
    
    return {
        "model_mae": model_mae,
        "model_rmse": model_rmse,
        "baseline_mae": baseline_mae,
        "skill": skill,
        "passed": passed,
        "horizon_mae": horizon_mae,
        "samples": len(y_true),
    }


async def run_evaluation():
    start = time.time()
    EVAL_RUN_COUNT.inc()
    
    try:
        async with httpx.AsyncClient() as client:
            rows = await fetch_evaluation_data(client)
            if not rows:
                print("No evaluation data available", flush=True)
                return
            
            features, targets = extract_features_and_targets(rows)
            predictions = await call_model_batch(client, features)
        
        metrics = calculate_metrics(targets, predictions)
        
        EVAL_MAE.set(metrics["model_mae"])
        EVAL_RMSE.set(metrics["model_rmse"])
        EVAL_SKILL.set(metrics["skill"])
        EVAL_PASSED.set(1 if metrics["passed"] else 0)
        EVAL_SAMPLES.set(metrics["samples"])
        EVAL_LAST_RUN.set(time.time())
        
        for i, h_mae in enumerate(metrics["horizon_mae"], 1):
            EVAL_HORIZON_MAE.labels(horizon=str(i)).set(h_mae)
        
        duration = time.time() - start
        EVAL_DURATION.observe(duration)
        
        if not metrics["passed"]:
            EVAL_FAIL_COUNT.inc()
        
        print(
            f"Evaluation completed: MAE={metrics['model_mae']:.4f} "
            f"RMSE={metrics['model_rmse']:.4f} Skill={metrics['skill']:.2%} "
            f"Passed={metrics['passed']} Samples={metrics['samples']} "
            f"Duration={duration:.2f}s",
            flush=True,
        )
    
    except Exception as exc:
        EVAL_FAIL_COUNT.inc()
        print(f"Evaluation failed: {exc}", flush=True)


async def hourly_scheduler():
    while True:
        now = datetime.now(timezone.utc)
        next_hour = (now + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        sleep_seconds = (next_hour - now).total_seconds()
        print(f"Next evaluation at {next_hour.isoformat()} (in {sleep_seconds:.0f}s)", flush=True)
        await asyncio.sleep(sleep_seconds)
        await run_evaluation()


@app.on_event("startup")
async def startup():
    print("Evaluator service starting...", flush=True)
    print(f"Config: window={EVAL_WINDOW_HOURS}h min_skill={MIN_SKILL}", flush=True)
    asyncio.create_task(hourly_scheduler())
    await run_evaluation()


@app.get("/")
def root():
    return {
        "service": "pm25-evaluator-service",
        "version": "1.0.0",
        "eval_window_hours": EVAL_WINDOW_HOURS,
        "min_skill": MIN_SKILL,
        "endpoints": ["/health", "/metrics"],
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "last_run": datetime.fromtimestamp(EVAL_LAST_RUN._value.get(), tz=timezone.utc).isoformat() if EVAL_LAST_RUN._value.get() else None,
    }


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)