"""
MODULE 36 - API RESPONSE STANDARDIZATION TESTS

Tests:
1. Success response format
2. Error response format
3. Validation error format
4. Authentication error format
5. Authorization error format
6. Timestamp format
7. API version
8. Metadata
9. Metadata endpoint
10. FastAPI documentation version
"""

from fastapi.testclient import TestClient

from src.api.main import app

from src.api.response_standardization import (
    API_VERSION,
    success_response,
    error_response,
    validation_error_response,
    authentication_error_response,
    authorization_error_response,
    api_metadata,
)


client = TestClient(app)


# ============================================================
# TEST 1 - SUCCESS RESPONSE
# ============================================================

def test_success_response_structure():

    response = success_response(
        data={"priority": "High"},
        message="Prediction completed.",
    )

    assert response["status"] == "success"
    assert response["message"] == "Prediction completed."
    assert response["api_version"] == "v1"
    assert response["data"]["priority"] == "High"
    assert "timestamp" in response


# ============================================================
# TEST 2 - REQUEST ID
# ============================================================

def test_success_response_request_id():

    response = success_response(
        data={"priority": "Medium"},
        request_id="REQ-001",
    )

    assert response["request_id"] == "REQ-001"


# ============================================================
# TEST 3 - ERROR RESPONSE
# ============================================================

def test_error_response_structure():

    response = error_response(
        message="Something went wrong.",
        error_code="INTERNAL_ERROR",
    )

    assert response["status"] == "error"
    assert response["message"] == "Something went wrong."
    assert response["error"]["code"] == "INTERNAL_ERROR"
    assert "timestamp" in response


# ============================================================
# TEST 4 - ERROR DETAILS
# ============================================================

def test_error_response_details():

    response = error_response(
        message="Invalid input.",
        error_code="INVALID_INPUT",
        details={"field": "ticket_text"},
    )

    assert response["error"]["details"]["field"] == "ticket_text"


# ============================================================
# TEST 5 - VALIDATION ERROR
# ============================================================

def test_validation_error_response():

    response = validation_error_response(
        details=[
            {
                "field": "ticket_text",
                "error": "Required field",
            }
        ]
    )

    assert response["status"] == "error"
    assert response["error"]["code"] == "VALIDATION_ERROR"


# ============================================================
# TEST 6 - AUTHENTICATION ERROR
# ============================================================

def test_authentication_error_response():

    response = authentication_error_response(
        message="Invalid API key."
    )

    assert response["status"] == "error"
    assert response["error"]["code"] == "AUTHENTICATION_ERROR"


# ============================================================
# TEST 7 - AUTHORIZATION ERROR
# ============================================================

def test_authorization_error_response():

    response = authorization_error_response()

    assert response["status"] == "error"
    assert response["error"]["code"] == "AUTHORIZATION_ERROR"


# ============================================================
# TEST 8 - API METADATA
# ============================================================

def test_api_metadata():

    metadata = api_metadata()

    assert metadata["version"] == API_VERSION
    assert metadata["status"] == "active"
    assert metadata["base_path"] == "/api/v1"
    assert metadata["documentation"] == "/docs"


# ============================================================
# TEST 9 - METADATA ENDPOINT
# ============================================================

def test_metadata_endpoint():

    response = client.get("/api/v1/metadata")

    assert response.status_code == 200

    data = response.json()

    assert data["version"] == "v1"
    assert data["status"] == "active"
    assert data["base_path"] == "/api/v1"


# ============================================================
# TEST 10 - OPENAPI VERSION
# ============================================================

def test_openapi_version():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["version"] == "1.1.0"
    assert schema["info"]["title"] == "Smart Customer Support AI API"
