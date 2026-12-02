
"""
MODULE 33
REQUEST LOGGING TESTS

Tests:
- Request ID response header
- Unique request IDs
- Logging file creation
"""

from fastapi.testclient import TestClient

from src.api.main import app

from src.api.request_logging import LOG_FILE

client = TestClient(app)

# ============================================================
# TEST 1 - REQUEST ID HEADER
# ============================================================

def test_request_id_header():

    response = client.get("/")

    assert response.status_code == 200

    assert "X-Request-ID" in response.headers

    request_id = response.headers[
        "X-Request-ID"
    ]

    assert request_id

    assert len(request_id) >= 30

# ============================================================
# TEST 2 - REQUEST IDs ARE UNIQUE
# ============================================================

def test_request_ids_are_unique():

    response_1 = client.get("/")

    response_2 = client.get("/health")

    request_id_1 = (
        response_1.headers.get(
            "X-Request-ID"
        )
    )

    request_id_2 = (
        response_2.headers.get(
            "X-Request-ID"
        )
    )

    assert request_id_1 is not None

    assert request_id_2 is not None

    assert request_id_1 != request_id_2

# ============================================================
# TEST 3 - LOG FILE CREATED
# ============================================================

def test_api_log_file_exists():

    # Make a request to generate a log entry.
    response = client.get("/")

    assert response.status_code == 200

    assert LOG_FILE.exists()

    assert LOG_FILE.is_file()