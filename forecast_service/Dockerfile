FROM python:3.14-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    requests==2.34.2 \
    pandas==3.0.5 \
    numpy==2.5.3 \
    python-dotenv==1.2.3 \
    fastapi==0.115.0 \
    uvicorn[standard]==0.32.0 \
    prometheus-client==0.20.0 \
    cachetools==5.5.0 \
    httpx==0.27.2

COPY forecast_service/app.py /app/app.py
COPY .env /app/.env

EXPOSE 8000

CMD ["python", "/app/app.py"]