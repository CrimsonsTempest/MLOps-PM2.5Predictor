#!/usr/bin/env python3
"""
Data Service - Hourly pipeline + data API

Responsibilities:
- Run data pipeline hourly (ingest → preprocess → feature) when RUN_PIPELINE=true
- Serve pre-computed features from processed_data.csv via REST API
"""

import asyncio
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from fastapi.responses import PlainTextResponse

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path("/app")

DATA_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "processed_data.csv"

PIPELINE_STEPS = [
    ["python", str(PROJECT_ROOT / "src" / "data" / "ingest_data.py")],
    ["python", str(PROJECT_ROOT / "src" / "data" / "preprocess.py")],
    ["python", str(PROJECT_ROOT / "src" / "feature" / "feature_engineer.py")],
]

RUN_PIPELINE = os.getenv("RUN_PIPELINE", "true").lower() == "true"

app = FastAPI(title="PM2.5 Data Service", version="1.0.0")

# Prometheus metrics
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
PIPELINE_DURATION = Histogram(
    "data_pipeline_duration_seconds",
    "Data pipeline execution duration in seconds",
    buckets=[10, 30, 60, 120, 300, 600, 1800, 3600],
)
PIPELINE_ROWS = Gauge(
    "data_pipeline_rows",
    "Number of rows in processed data after pipeline run",
)
PIPELINE_LAST_RUN = Gauge(
    "data_pipeline_last_run_timestamp",
    "Unix timestamp of last successful pipeline run",
)
PIPELINE_STATUS = Gauge(
    "data_pipeline_status",
    "Pipeline status: 1=success, 0=failed",
)
CACHE_ROWS = Gauge(
    "data_cache_rows",
    "Number of rows in in-memory cache",
)

# In-memory cache
_df_cache: pd.DataFrame | None = None
_last_pipeline_run: float | None = None
_pipeline_enabled = RUN_PIPELINE


def load_dataframe() -> pd.DataFrame:
    """Load processed_data.csv into memory."""
    if not DATA_PROCESSED_PATH.exists():
        raise RuntimeError(f"Processed data not found: {DATA_PROCESSED_PATH}")
    df = pd.read_csv(DATA_PROCESSED_PATH, parse_dates=["datetime"])
    return df


def refresh_cache() -> pd.DataFrame:
    """Reload CSV and update cache."""
    global _df_cache, _last_pipeline_run, CACHE_ROWS
    _df_cache = load_dataframe()
    _last_pipeline_run = time.time()
    CACHE_ROWS.set(len(_df_cache))
    return _df_cache


def get_cache() -> pd.DataFrame:
    """Get cached DataFrame, loading if necessary."""
    global _df_cache
    if _df_cache is None:
        _df_cache = load_dataframe()
        CACHE_ROWS.set(len(_df_cache))
    return _df_cache


def run_pipeline_step(cmd: list[str]) -> str:
    """Run a single pipeline step."""
    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Pipeline step failed: {' '.join(cmd)}\n"
            f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}"
        )
    return result.stdout


def run_full_pipeline() -> dict:
    """Run the complete data pipeline."""
    start = time.time()
    for step in PIPELINE_STEPS:
        run_pipeline_step(step)
    duration = time.time() - start
    
    refresh_cache()
    
    PIPELINE_DURATION.observe(duration)
    PIPELINE_LAST_RUN.set(time.time())
    PIPELINE_STATUS.set(1)
    
    return {
        "status": "success",
        "duration_seconds": duration,
        "rows": len(_df_cache) if _df_cache is not None else 0,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }


async def hourly_scheduler():
    """Run pipeline every hour."""
    while _pipeline_enabled:
        await asyncio.sleep(3600)
        try:
            print(f"[{datetime.now(timezone.utc).isoformat()}] Starting hourly pipeline...", flush=True)
            result = run_full_pipeline()
            print(f"Pipeline completed: {result}", flush=True)
        except Exception as exc:
            PIPELINE_STATUS.set(0)
            print(f"Hourly pipeline failed: {exc}", file=sys.stderr, flush=True)


@app.on_event("startup")
async def startup():
    """Initialize cache and start scheduler if enabled."""
    try:
        refresh_cache()
        print(f"Initial data loaded: {len(_df_cache)} rows", flush=True)
    except Exception as exc:
        print(f"Warning: Could not load initial data: {exc}", flush=True)
    
    if _pipeline_enabled:
        asyncio.create_task(hourly_scheduler())
        print("Hourly pipeline scheduler started", flush=True)
    else:
        print("Pipeline scheduler DISABLED (RUN_PIPELINE=false)", flush=True)


@app.middleware("http")
async def metrics_middleware(request, call_next):
    method = request.method
    path = request.url.path
    endpoint = path if path in ["/data/all", "/data/train", "/data/latest", "/health", "/metrics"] else "other"
    
    start_time = time.time()
    try:
        response = await call_next(request)
        status = response.status_code
    except Exception:
        status = 500
        raise
    finally:
        duration = time.time() - start_time
        REQUEST_LATENCY.labels(method=method, endpoint=endpoint).observe(duration)
        REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=str(status)).inc()
    
    return response


@app.get("/")
def root():
    return {
        "service": "pm25-data-service",
        "version": "1.0.0",
        "pipeline_enabled": _pipeline_enabled,
        "endpoints": ["/data/all", "/data/train", "/data/latest", "/health", "/metrics"],
    }


@app.get("/health")
def health():
    cache_ok = _df_cache is not None
    pipeline_ok = PIPELINE_STATUS._value.get() == 1 if PIPELINE_STATUS._value.get() is not None else False
    
    return {
        "status": "ok" if cache_ok else "degraded",
        "cache_available": cache_ok,
        "cache_rows": len(_df_cache) if cache_ok else 0,
        "pipeline_enabled": _pipeline_enabled,
        "pipeline_status": "healthy" if pipeline_ok else "unknown" if _last_pipeline_run is None else "failed",
        "last_pipeline_run": datetime.fromtimestamp(_last_pipeline_run, tz=timezone.utc).isoformat() if _last_pipeline_run else None,
    }


@app.get("/data/all")
def get_all_data():
    df = get_cache()
    return df.to_dict(orient="records")


@app.get("/data/train")
def get_train_data(n: int | None = Query(default=None, ge=1, le=10000)):
    df = get_cache()
    target_cols = [c for c in df.columns if c.startswith("target_delta_")]
    if not target_cols:
        raise HTTPException(status_code=404, detail="No target columns found")
    
    train_df = df.dropna(subset=[target_cols[0]])
    if n is not None:
        train_df = train_df.tail(n)
    return train_df.to_dict(orient="records")


@app.get("/data/latest")
def get_latest_data(n: int = Query(default=48, ge=1, le=1000)):
    df = get_cache()
    latest = df.tail(n)
    return latest.to_dict(orient="records")


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)