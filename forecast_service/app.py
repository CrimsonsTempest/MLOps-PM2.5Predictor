#!/usr/bin/env python3
"""
Forecast Service - 24h forecast + custom inference gateway

Responsibilities:
- GET /latest-forecast: 24h PM2.5 forecast from current time
  - Calls Data Service for latest features
  - Calls MLflow via nginx for inference
  - TTL 1-hour cache keyed by base_datetime
- POST /invocations: Custom payload inference (proxies to nginx)
- NO data pipeline execution
"""

import os
import time
from datetime import datetime, timezone

import httpx
import uvicorn
from cachetools import TTLCache
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from prometheus_client import Counter, Gauge, Histogram, generate_latest

DATA_SERVICE_URL = os.getenv("DATA_SERVICE_URL", "http://data-service:8001")
SERVING_PROXY_URL = os.getenv("SERVING_PROXY_URL", "http://serving-proxy:8080")

# TTL cache: max 1 entry, 1 hour TTL
# Key: base_datetime (string), Value: forecast response dict
_forecast_cache = TTLCache(maxsize=1, ttl=3600)

app = FastAPI(title="PM2.5 Forecast Service", version="1.0.0")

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
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
FORECAST_LATENCY = Histogram(
    "forecast_duration_seconds",
    "Forecast generation latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)
CACHE_HIT = Counter(
    "forecast_cache_hit_total",
    "Forecast cache hits",
)
CACHE_MISS = Counter(
    "forecast_cache_miss_total",
    "Forecast cache misses",
)
PROXY_LATENCY = Histogram(
    "proxy_duration_seconds",
    "Proxy request latency to upstream",
    ["upstream"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
UPSTREAM_HEALTH = Gauge(
    "upstream_health",
    "Upstream service health: 1=healthy, 0=unhealthy",
    ["service"],
)


async def check_upstream_health(client: httpx.AsyncClient, url: str, service_name: str) -> bool:
    """Check if upstream service is healthy."""
    try:
        resp = await client.get(f"{url}/health", timeout=5.0)
        healthy = resp.status_code == 200
        UPSTREAM_HEALTH.labels(service=service_name).set(1 if healthy else 0)
        return healthy
    except Exception:
        UPSTREAM_HEALTH.labels(service=service_name).set(0)
        return False


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    method = request.method
    path = request.url.path
    endpoint = path if path in ["/latest-forecast", "/invocations", "/health", "/metrics"] else "other"
    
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


async def get_latest_features(client: httpx.AsyncClient) -> dict:
    """Fetch latest row with features from Data Service."""
    resp = await client.get(f"{DATA_SERVICE_URL}/data/latest", params={"n": 1}, timeout=10.0)
    resp.raise_for_status()
    data = resp.json()
    if not data:
        raise HTTPException(status_code=404, detail="No data available from Data Service")
    return data[0]


def extract_features(row: dict) -> list[float]:
    """Extract 22 features from row (drop target columns)."""
    feature_cols = [
        "pm25", "relativehumidity", "temperature", "hour_sin", "hour_cos",
        "velocity_now", "velocity_1h", "pm25_rolling_std_6h",
        "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_6",
        "pm25_lag_12", "pm25_lag_24", "pm25_mean_3h", "pm25_mean_6h",
        "pm25_mean_12h", "pm25_mean_24h", "pm25_max_6h", "pm25_max_24h",
        "pm25_min_24h", "pm25_anom_6h",
    ]
    return [row[col] for col in feature_cols]


def convert_delta_to_absolute(latest_pm25: float, deltas: list[float]) -> list[float]:
    """Convert delta predictions to absolute PM2.5 values."""
    return [float(latest_pm25 + d) for d in deltas]


async def call_mlflow_invocations(client: httpx.AsyncClient, features: list[float]) -> list[float]:
    """Call MLflow /invocations via nginx proxy."""
    payload = {"inputs": [features]}
    start = time.time()
    resp = await client.post(
        f"{SERVING_PROXY_URL}/invocations",
        json=payload,
        timeout=30.0,
    )
    PROXY_LATENCY.labels(upstream="mlflow").observe(time.time() - start)
    resp.raise_for_status()
    
    result = resp.json()
    predictions = result.get("predictions", result)
    if isinstance(predictions, list) and predictions and isinstance(predictions[0], list):
        return predictions[0]
    return list(predictions)


@app.get("/")
def root():
    return {
        "service": "pm25-forecast-service",
        "version": "1.0.0",
        "endpoints": ["/latest-forecast", "/invocations", "/health", "/metrics"],
    }


@app.get("/health")
async def health():
    async with httpx.AsyncClient() as client:
        data_ok = await check_upstream_health(client, DATA_SERVICE_URL, "data-service")
        proxy_ok = await check_upstream_health(client, SERVING_PROXY_URL, "serving-proxy")
        
        # Also check model-serving via proxy
        model_ok = False
        try:
            resp = await client.get(f"{SERVING_PROXY_URL}/ping", timeout=5.0)
            model_ok = resp.status_code == 200
        except Exception:
            pass
        UPSTREAM_HEALTH.labels(service="model-serving").set(1 if model_ok else 0)
    
    all_healthy = data_ok and proxy_ok and model_ok
    
    return {
        "status": "ok" if all_healthy else "degraded",
        "data_service": "healthy" if data_ok else "unhealthy",
        "serving_proxy": "healthy" if proxy_ok else "unhealthy",
        "model_serving": "healthy" if model_ok else "unhealthy",
        "cache_size": len(_forecast_cache),
    }


@app.get("/latest-forecast")
async def latest_forecast():
    """Get 24h PM2.5 forecast from current time."""
    start = time.time()
    
    # Check cache first
    # We need to get the latest row to know the base_datetime for cache key
    async with httpx.AsyncClient() as client:
        latest_row = await get_latest_features(client)
    
    base_datetime = latest_row.get("datetime")
    if base_datetime and base_datetime in _forecast_cache:
        CACHE_HIT.inc()
        cached = _forecast_cache[base_datetime]
        FORECAST_LATENCY.observe(time.time() - start)
        return cached
    
    CACHE_MISS.inc()
    
    # Extract features (22 features, no targets)
    features = extract_features(latest_row)
    latest_pm25 = latest_row.get("pm25", 0.0)
    
    # Call MLflow via nginx
    async with httpx.AsyncClient() as client:
        deltas = await call_mlflow_invocations(client, features)
    
    # Convert to absolute PM2.5
    absolute_predictions = convert_delta_to_absolute(latest_pm25, deltas)
    
    forecast = {
        "base_datetime": base_datetime,
        "horizon": len(absolute_predictions),
        "predictions": absolute_predictions,
        "unit": "absolute_pm25",
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    
    # Cache with base_datetime as key
    if base_datetime:
        _forecast_cache[base_datetime] = forecast
    
    FORECAST_LATENCY.observe(time.time() - start)
    return forecast


@app.post("/invocations")
async def invocations(request: Request):
    """Proxy custom payload to MLflow via nginx."""
    start = time.time()
    body = await request.body()
    
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{SERVING_PROXY_URL}/invocations",
            content=body,
            headers={"Content-Type": "application/json"},
            timeout=30.0,
        )
    PROXY_LATENCY.labels(upstream="mlflow").observe(time.time() - start)
    
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers=dict(resp.headers),
        media_type=resp.headers.get("content-type"),
    )


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)