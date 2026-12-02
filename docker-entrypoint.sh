#!/bin/sh

set -e

echo "=================================================="
echo " SMART CUSTOMER SUPPORT AI - DOCKER STARTUP"
echo "=================================================="

echo ""
echo "[1/2] Initializing database tables..."

python -m src.database.database_setup

echo ""
echo "[2/2] Starting FastAPI application..."

exec uvicorn src.api.main:app \
    --host 0.0.0.0 \
    --port 8000
