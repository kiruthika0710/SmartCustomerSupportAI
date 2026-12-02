
"""
MODULE 34
API RATE LIMITING TESTS

Tests:
- Rate-limit headers
- Prediction endpoint request limit
- HTTP 429 response
- Retry-After header
- Client IP isolation
"""

import pytest
from fastapi.testclient import TestClient

from src.core.config import settings
from src.api.main import app
from src.api.rate_limiting import (
    REQUEST_HISTORY,
    PREDICTION_LIMIT,
    GENERAL_LIMIT,
)


# ============================================================
# 1. TEST CONFIGURATION
# ============================================================

ADMIN_KEY = settings.api_key_admin.get_secret_value()
AUTH_HEADERS = {
    "X-API-Key": ADMIN_KEY,
}


# ============================================================
# 2. RESET RATE-LIMIT HISTORY BEFORE/AFTER EACH TEST
# ============================================================

@pytest.fixture(autouse=True)
def reset_rate_limit_history():

    REQUEST_HISTORY.clear()

    yield

    REQUEST_HISTORY.clear()


# ============================================================
# 3. GENERAL CLIENT
# ============================================================

client = TestClient(
    app,
    headers=AUTH_HEADERS,
)


# ============================================================
# 4. GENERAL RATE LIMIT HEADERS
# ============================================================

def test_general_rate_limit_headers():

    response = client.get("/")

    assert response.status_code == 200

    assert "X-RateLimit-Limit" in response.headers
    assert "X-RateLimit-Remaining" in response.headers
    assert "X-RateLimit-Reset" in response.headers

    assert (
        int(response.headers["X-RateLimit-Limit"])
        == GENERAL_LIMIT[0]
    )


# ============================================================
# 5. PREDICTION RATE LIMIT HEADERS
# ============================================================

def test_prediction_rate_limit_headers():

    prediction_client = TestClient(
        app,
        client=("198.51.100.35", 50002),
        headers=AUTH_HEADERS,
    )

    response = prediction_client.post(
        "/api/v1/predict/priority",
        json={},
    )

    # Invalid request data should return HTTP 422.
    assert response.status_code == 422

    assert "X-RateLimit-Limit" in response.headers

    assert (
        int(response.headers["X-RateLimit-Limit"])
        == PREDICTION_LIMIT[0]
    )


# ============================================================
# 6. PREDICTION RATE LIMIT EXCEEDED
# ============================================================

def test_prediction_rate_limit_exceeded():

    limited_client = TestClient(
        app,
        client=("198.51.100.36", 50003),
        headers=AUTH_HEADERS,
    )

    # Send requests up to the allowed limit.
    for _ in range(PREDICTION_LIMIT[0]):

        response = limited_client.post(
            "/api/v1/predict/priority",
            json={},
        )

        assert response.status_code == 422

    # The next request should exceed the quota.
    response = limited_client.post(
        "/api/v1/predict/priority",
        json={},
    )

    assert response.status_code == 429

    assert "Rate limit exceeded" in response.json()["detail"]

    assert (
        response.headers["X-RateLimit-Limit"]
        == str(PREDICTION_LIMIT[0])
    )

    assert (
        response.headers["X-RateLimit-Remaining"]
        == "0"
    )

    assert "Retry-After" in response.headers


# ============================================================
# 7. RATE LIMIT ISOLATED BY CLIENT IP
# ============================================================

def test_rate_limit_is_per_client_ip():

    client_a = TestClient(
        app,
        client=("198.51.100.37", 50004),
        headers=AUTH_HEADERS,
    )

    client_b = TestClient(
        app,
        client=("198.51.100.38", 50005),
        headers=AUTH_HEADERS,
    )

    # Exhaust client A's prediction quota.
    for _ in range(PREDICTION_LIMIT[0]):

        response = client_a.post(
            "/api/v1/predict/priority",
            json={},
        )

        assert response.status_code == 422

    # Client A should now be blocked.
    blocked_response = client_a.post(
        "/api/v1/predict/priority",
        json={},
    )

    assert blocked_response.status_code == 429

    # Client B has a separate IP and independent quota.
    client_b_response = client_b.post(
        "/api/v1/predict/priority",
        json={},
    )

    assert client_b_response.status_code == 422
