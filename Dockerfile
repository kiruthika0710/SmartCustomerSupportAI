FROM python:3.12-slim

# --------------------------------------------------
# APPLICATION DIRECTORY
# --------------------------------------------------
WORKDIR /app

# --------------------------------------------------
# SYSTEM DEPENDENCIES
# --------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------
# PYTHON DEPENDENCIES
# --------------------------------------------------
COPY requirements-docker.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

# --------------------------------------------------
# APPLICATION SOURCE
# --------------------------------------------------
COPY src/ ./src/

# --------------------------------------------------
# ML MODEL ARTIFACTS
# --------------------------------------------------
COPY models/registry/ ./models/registry/
COPY models/preprocessing/ ./models/preprocessing/

# --------------------------------------------------
# FEATURE SCHEMA
# --------------------------------------------------
COPY data/processed/model_ready/feature_names.csv \
     ./data/processed/model_ready/feature_names.csv

# --------------------------------------------------
# DATABASE INITIALIZATION SCRIPT
# --------------------------------------------------
COPY docker-entrypoint.sh ./docker-entrypoint.sh

RUN chmod +x /app/docker-entrypoint.sh

# --------------------------------------------------
# RUNTIME CONFIGURATION
# --------------------------------------------------
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV API_HOST=0.0.0.0
ENV API_PORT=8000

EXPOSE 8000

# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=5)" || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
