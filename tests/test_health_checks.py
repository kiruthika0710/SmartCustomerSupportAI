"""
MODULE 45
AUTOMATED HEALTH CHECK TESTING

Tests:
- Liveness endpoint
- Existing health endpoint
- Readiness endpoint
- Diagnostics endpoint
- Health-check helper functions
"""

import pytest

from fastapi.testclient import TestClient

from src.api.main import app
from src.core.config import settings

from src.api.health_checks import (
    check_ml_model,
    get_liveness,
)


# ============================================================
# 1. TEST CLIENT
# ============================================================

client = TestClient(app)

ANALYST_KEY = settings.api_key_analyst.get_secret_value()


# ============================================================
# 2. LIVENESS TEST
# ============================================================

def test_liveness_endpoint():

    response = client.get(
        "/health/live"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "alive"
    assert "timestamp" in data


# ============================================================
# 3. EXISTING HEALTH ENDPOINT
# ============================================================

def test_existing_health_endpoint():

    response = client.get(
        "/health"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] in [
        "healthy",
        "degraded"
    ]

    assert "application" in data
    assert "version" in data
    assert "ml_model_status" in data


# ============================================================
# 4. HEALTH RESPONSE VALIDATION
# ============================================================

def test_health_contains_model_information():

    response = client.get(
        "/health"
    )

    data = response.json()

    assert "ml_model_status" in data
    assert "model_version" in data


# ============================================================
# 5. READINESS ENDPOINT
# ============================================================

def test_readiness_endpoint():

    response = client.get(
        "/health/ready"
    )

    assert response.status_code in [
        200,
        503
    ]

    data = response.json()

    assert data["status"] in [
        "ready",
        "not_ready"
    ]

    assert "ready" in data
    assert "timestamp" in data
    assert "components" in data


# ============================================================
# 6. DATABASE COMPONENT
# ============================================================

def test_readiness_database_component():

    response = client.get(
        "/health/ready"
    )

    data = response.json()

    database = data["components"]["database"]

    assert "status" in database

    assert database["status"] in [
        "healthy",
        "unhealthy"
    ]


# ============================================================
# 7. ML MODEL COMPONENT
# ============================================================

def test_readiness_ml_component():

    response = client.get(
        "/health/ready"
    )

    data = response.json()

    ml_model = data["components"]["ml_model"]

    assert "status" in ml_model
    assert "model_loaded" in ml_model

    assert ml_model["status"] in [
        "healthy",
        "unavailable"
    ]


# ============================================================
# 8. DIAGNOSTICS ENDPOINT
# ============================================================

def test_diagnostics_endpoint():

    response = client.get("/health/diagnostics", headers={"X-API-Key": ANALYST_KEY})

    assert response.status_code == 200

    data = response.json()

    assert "application" in data
    assert "liveness" in data
    assert "readiness" in data
    assert "components" in data


# ============================================================
# 9. DIAGNOSTICS LIVENESS
# ============================================================

def test_diagnostics_liveness():

    response = client.get("/health/diagnostics", headers={"X-API-Key": ANALYST_KEY})

    data = response.json()

    assert data["liveness"]["status"] == "alive"


# ============================================================
# 10. DIAGNOSTICS READINESS
# ============================================================

def test_diagnostics_readiness():

    response = client.get("/health/diagnostics", headers={"X-API-Key": ANALYST_KEY})

    data = response.json()

    readiness = data["readiness"]

    assert readiness["status"] in [
        "ready",
        "not_ready"
    ]

    assert "components" in readiness


# ============================================================
# 11. ML HEALTH HELPER
# ============================================================

def test_ml_health_when_model_loaded():

    result = check_ml_model(
        model_loaded=True,
        model_name="Priority Prediction Model",
        model_version="v001"
    )

    assert result["status"] == "healthy"
    assert result["model_loaded"] is True
    assert result["model_version"] == "v001"


# ============================================================
# 12. ML HEALTH WHEN MODEL UNAVAILABLE
# ============================================================

def test_ml_health_when_model_unavailable():

    result = check_ml_model(
        model_loaded=False
    )

    assert result["status"] == "unavailable"
    assert result["model_loaded"] is False
    assert result["model_version"] is None


# ============================================================
# 13. LIVENESS HELPER
# ============================================================

def test_liveness_helper():

    result = get_liveness()

    assert result["status"] == "alive"
    assert "timestamp" in result


# ============================================================
# 14. READINESS COMPONENTS STRUCTURE
# ============================================================

def test_readiness_components_structure():

    response = client.get(
        "/health/ready"
    )

    data = response.json()

    components = data["components"]

    assert "database" in components
    assert "ml_model" in components


# ============================================================
# 15. DIAGNOSTICS COMPONENT CONSISTENCY
# ============================================================

def test_diagnostics_components():

    response = client.get("/health/diagnostics", headers={"X-API-Key": ANALYST_KEY})

    data = response.json()

    assert "database" in data["components"]
    assert "ml_model" in data["components"]


# ============================================================
# MODULE 45 COMPLETE
# ============================================================
