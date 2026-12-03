FROM python:3.14-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    requests==2.34.2 \
    pandas==3.0.5 \
    numpy==2.5.3 \
    polars==1.44.2 \
    python-dotenv==1.2.3 \
    fastapi==0.115.0 \
    uvicorn[standard]==0.32.0 \
    prometheus-client==0.20.0 \
    cachetools==5.5.0

COPY requirements.txt /app/requirements.txt
COPY src /app/src
COPY data /app/data
COPY .env /app/.env

COPY data_service/app.py /app/app.py

EXPOSE 8001

CMD ["python", "/app/app.py"]