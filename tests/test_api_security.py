"""
MODULE 35 - API SECURITY TESTS

Tests:
1. Missing API key
2. Invalid API key
3. Admin access
4. Support Agent access
5. Analyst access
6. Role restrictions
7. Public health endpoint
"""

from fastapi.testclient import TestClient
from src.api.rate_limiting import REQUEST_HISTORY
from src.core.config import settings
from src.api.main import app


client = TestClient(app)
import pytest


@pytest.fixture(autouse=True)
def reset_rate_limit_history():

    REQUEST_HISTORY.clear()

    yield

    REQUEST_HISTORY.clear()


# ============================================================
# API KEYS
# ============================================================

ADMIN_KEY = settings.api_key_admin.get_secret_value()
AGENT_KEY = settings.api_key_agent.get_secret_value()
ANALYST_KEY = settings.api_key_analyst.get_secret_value()
INVALID_KEY = "invalid-api-key"


# ============================================================
# TEST 1 - MISSING API KEY
# ============================================================

def test_missing_api_key():

    response = client.post(
        "/api/v1/predict/priority",
        json={}
    )

    assert response.status_code == 401


# ============================================================
# TEST 2 - INVALID API KEY
# ============================================================

def test_invalid_api_key():

    response = client.post(
        "/api/v1/predict/priority",
        headers={
            "X-API-Key": INVALID_KEY
        },
        json={}
    )

    assert response.status_code == 401


# ============================================================
# TEST 3 - ADMIN ACCESS
# ============================================================

def test_admin_access():

    response = client.post(
        "/api/v1/predict/priority",
        headers={
            "X-API-Key": ADMIN_KEY
        },
        json={}
    )

    # Authentication should succeed.
    # The empty payload may fail input validation.
    assert response.status_code != 401
    assert response.status_code != 403


# ============================================================
# TEST 4 - SUPPORT AGENT ACCESS
# ============================================================

def test_support_agent_access():

    response = client.post(
        "/api/v1/predict/priority",
        headers={
            "X-API-Key": AGENT_KEY
        },
        json={}
    )

    assert response.status_code != 401
    assert response.status_code != 403


# ============================================================
# TEST 5 - ANALYST ACCESS
# ============================================================

def test_analyst_access():

    response = client.post(
        "/api/v1/predict/priority",
        headers={
            "X-API-Key": ANALYST_KEY
        },
        json={}
    )

    assert response.status_code != 401
    assert response.status_code != 403


# ============================================================
# TEST 6 - ANALYST TEAM ROUTING RESTRICTION
# ============================================================

def test_analyst_team_routing_forbidden():

    from fastapi import HTTPException
    from src.api.security import require_roles

    # Team routing is restricted to Admin and Support Agent.
    role_checker = require_roles(
        "ADMIN",
        "SUPPORT_AGENT"
    )

    # Analyst should be denied.
    try:
        role_checker(current_role="ANALYST")

        assert False, (
            "Expected HTTP 403 Forbidden "
            "for Analyst role."
        )

    except HTTPException as exc:

        assert exc.status_code == 403
        assert exc.detail == "Insufficient permissions."


# ============================================================
# TEST 7 - SUPPORT AGENT TEAM ROUTING
# ============================================================

def test_support_agent_team_routing_access():

    response = client.post(
        "/api/v1/predict/team",
        headers={
            "X-API-Key": AGENT_KEY
        },
        json={}
    )

    assert response.status_code != 401
    assert response.status_code != 403


# ============================================================
# TEST 8 - PUBLIC HEALTH ENDPOINT
# ============================================================

def test_health_endpoint_public():

    response = client.get("/health")

    assert response.status_code == 200


# ============================================================
# TEST 9 - ADMIN TEAM ROUTING
# ============================================================

def test_admin_team_routing_access():

    response = client.post(
        "/api/v1/predict/team",
        headers={
            "X-API-Key": ADMIN_KEY
        },
        json={}
    )

    assert response.status_code != 401
    assert response.status_code != 403


# ============================================================
# TEST 10 - API KEY HEADER
# ============================================================

def test_api_key_header_required():

    response = client.post(
        "/api/v1/predict/priority",
        headers={
            "X-API-Key": ""
        },
        json={}
    )

    assert response.status_code == 401