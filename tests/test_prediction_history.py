"""
MODULE 39
PREDICTION HISTORY API TESTS

Tests:
- Authentication
- List history
- Pagination
- Filtering
- Statistics
- Missing record
- Delete missing record
"""

import pytest

from fastapi.testclient import TestClient

from src.core.config import settings
from src.api.main import app


# ============================================================
# 1. TEST CONFIGURATION
# ============================================================

ADMIN_KEY = settings.api_key_admin.get_secret_value()
ANALYST_KEY = settings.api_key_analyst.get_secret_value()
AGENT_KEY = settings.api_key_agent.get_secret_value()
client = TestClient(app)


def auth_headers(api_key=ADMIN_KEY):
    return {
        "X-API-Key": api_key
    }


# ============================================================
# 2. AUTHENTICATION TEST
# ============================================================

def test_history_requires_authentication():

    response = client.get(
        "/api/v1/history"
    )

    assert response.status_code in [401, 403]


# ============================================================
# 3. LIST HISTORY
# ============================================================

def test_get_prediction_history():

    response = client.get(
        "/api/v1/history",
        headers=auth_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert "total_records" in data
    assert "records" in data
    assert "page" in data
    assert "page_size" in data


# ============================================================
# 4. PAGINATION
# ============================================================

def test_history_pagination():

    response = client.get(
        "/api/v1/history?page=1&page_size=5",
        headers=auth_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["page"] == 1
    assert data["page_size"] == 5

    assert len(data["records"]) <= 5


# ============================================================
# 5. FILTER BY PRIORITY
# ============================================================

def test_history_priority_filter():

    response = client.get(
        "/api/v1/history?priority=High",
        headers=auth_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    for record in data["records"]:

        assert record["predicted_priority"] == "High"


# ============================================================
# 6. FILTER BY TICKET ID
# ============================================================

def test_history_ticket_filter():

    response = client.get(
        "/api/v1/history?ticket_id=TEST-TICKET-001",
        headers=auth_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    for record in data["records"]:

        assert record["ticket_id"] == "TEST-TICKET-001"


# ============================================================
# 7. HISTORY STATISTICS
# ============================================================

def test_history_statistics():

    response = client.get(
        "/api/v1/history/statistics/summary",
        headers=auth_headers(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True

    assert "total_prediction_records" in data

    assert "priority_distribution" in data

    assert "prediction_type_distribution" in data


# ============================================================
# 8. RECORD NOT FOUND
# ============================================================

def test_get_missing_record():

    response = client.get(
        "/api/v1/history/999999999",
        headers=auth_headers(),
    )

    assert response.status_code == 404


# ============================================================
# 9. DELETE MISSING RECORD
# ============================================================

def test_delete_missing_record():

    response = client.delete(
        "/api/v1/history/999999999",
        headers=auth_headers(),
    )

    assert response.status_code == 404


# ============================================================
# 10. ANALYST ACCESS TO HISTORY
# ============================================================

def test_analyst_can_view_history():

    response = client.get(
        "/api/v1/history",
        headers=auth_headers(ANALYST_KEY),
    )

    assert response.status_code == 200


# ============================================================
# 11. SUPPORT AGENT ACCESS
# ============================================================

def test_agent_can_view_history():

    response = client.get(
        "/api/v1/history",
        headers=auth_headers(AGENT_KEY),
    )

    assert response.status_code == 200


# ============================================================
# 12. SUPPORT AGENT CANNOT DELETE
# ============================================================

def test_agent_cannot_delete_history():

    response = client.delete(
        "/api/v1/history/999999999",
        headers=auth_headers(AGENT_KEY),
    )

    assert response.status_code in [401, 403]


# ============================================================
# MODULE 39 TESTS
# ============================================================

if __name__ == "__main__":

    pytest.main(
        [
            __file__,
            "-v",
        ]
    )