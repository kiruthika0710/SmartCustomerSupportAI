"""
MODULE 40
PREDICTION HISTORY SECURITY VALIDATION

Validates:
- Missing API key
- Invalid API key
- Role-based read access
- Statistics access restrictions
- Admin-only record deletion
- Admin-only ticket history deletion
"""

import pytest

from fastapi.testclient import TestClient

from src.core.config import settings
from src.api.main import app


# ============================================================
# 1. TEST CLIENT & API KEYS
# ============================================================

client = TestClient(app)

ADMIN_KEY = settings.api_key_admin.get_secret_value()
AGENT_KEY = settings.api_key_agent.get_secret_value()
ANALYST_KEY = settings.api_key_analyst.get_secret_value()
HISTORY_URL = "/api/v1/history"


def headers(api_key):
    return {
        "X-API-Key": api_key
    }


# ============================================================
# 2. AUTHENTICATION VALIDATION
# ============================================================

def test_missing_api_key_returns_401():

    response = client.get(
        HISTORY_URL
    )

    assert response.status_code == 401


def test_invalid_api_key_returns_401():

    response = client.get(
        HISTORY_URL,
        headers=headers("invalid-api-key"),
    )

    assert response.status_code == 401


# ============================================================
# 3. ROLE-BASED READ ACCESS
# ============================================================

def test_admin_can_view_history():

    response = client.get(
        HISTORY_URL,
        headers=headers(ADMIN_KEY),
    )

    assert response.status_code == 200


def test_support_agent_can_view_history():

    response = client.get(
        HISTORY_URL,
        headers=headers(AGENT_KEY),
    )

    assert response.status_code == 200


def test_analyst_can_view_history():

    response = client.get(
        HISTORY_URL,
        headers=headers(ANALYST_KEY),
    )

    assert response.status_code == 200


# ============================================================
# 4. STATISTICS PERMISSIONS
# ============================================================

def test_admin_can_view_statistics():

    response = client.get(
        f"{HISTORY_URL}/statistics/summary",
        headers=headers(ADMIN_KEY),
    )

    assert response.status_code == 200


def test_analyst_can_view_statistics():

    response = client.get(
        f"{HISTORY_URL}/statistics/summary",
        headers=headers(ANALYST_KEY),
    )

    assert response.status_code == 200


def test_support_agent_cannot_view_statistics():

    response = client.get(
        f"{HISTORY_URL}/statistics/summary",
        headers=headers(AGENT_KEY),
    )

    assert response.status_code == 403


# ============================================================
# 5. RECORD DELETE PERMISSIONS
# ============================================================

def test_support_agent_cannot_delete_record():

    response = client.delete(
        f"{HISTORY_URL}/999999999",
        headers=headers(AGENT_KEY),
    )

    assert response.status_code == 403


def test_analyst_cannot_delete_record():

    response = client.delete(
        f"{HISTORY_URL}/999999999",
        headers=headers(ANALYST_KEY),
    )

    assert response.status_code == 403


def test_admin_delete_missing_record_returns_404():

    response = client.delete(
        f"{HISTORY_URL}/999999999",
        headers=headers(ADMIN_KEY),
    )

    # Admin is authorized; record simply does not exist.
    assert response.status_code == 404


# ============================================================
# 6. TICKET HISTORY DELETE PERMISSIONS
# ============================================================

def test_support_agent_cannot_delete_ticket_history():

    response = client.delete(
        f"{HISTORY_URL}/ticket/TEST-TICKET-001",
        headers=headers(AGENT_KEY),
    )

    assert response.status_code == 403


def test_analyst_cannot_delete_ticket_history():

    response = client.delete(
        f"{HISTORY_URL}/ticket/TEST-TICKET-001",
        headers=headers(ANALYST_KEY),
    )

    assert response.status_code == 403


# ============================================================
# 7. MODULE 40 TEST SUMMARY
# ============================================================

if __name__ == "__main__":

    pytest.main(
        [
            __file__,
            "-v",
        ]
    )