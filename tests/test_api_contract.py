"""
MODULE 41
API CONTRACT & OPENAPI DOCUMENTATION VALIDATION

Tests:
- OpenAPI schema generation
- Swagger documentation availability
- API endpoint registration
- HTTP method registration
- Prediction History endpoint documentation
- API key security documentation
- Root and health endpoint contract
"""

import pytest

from fastapi.testclient import TestClient

from src.api.main import app


# ============================================================
# 1. TEST CLIENT
# ============================================================

client = TestClient(app)

OPENAPI_URL = "/openapi.json"


# ============================================================
# 2. OPENAPI SCHEMA
# ============================================================

def test_openapi_schema_is_available():

    response = client.get(OPENAPI_URL)

    assert response.status_code == 200

    data = response.json()

    assert "openapi" in data
    assert "info" in data
    assert "paths" in data


def test_openapi_schema_contains_application_information():

    schema = app.openapi()

    assert schema["info"]["title"]
    assert schema["info"]["version"]


def test_swagger_documentation_is_available():

    response = client.get("/docs")

    assert response.status_code == 200


def test_redoc_documentation_is_available():

    response = client.get("/redoc")

    assert response.status_code == 200


# ============================================================
# 3. CORE API ENDPOINT DOCUMENTATION
# ============================================================

def test_core_endpoints_are_registered():

    paths = app.openapi()["paths"]

    expected_paths = [
        "/",
        "/health",
        "/api/v1/info",
        "/api/v1/metadata",
    ]

    for path in expected_paths:

        assert path in paths, (
            f"Missing documented endpoint: {path}"
        )


def test_prediction_endpoints_are_registered():

    paths = app.openapi()["paths"]

    expected_paths = [
        "/api/v1/predict/priority",
        "/api/v1/predict/sla-risk",
        "/api/v1/predict/team",
        "/api/v1/predict/all",
    ]

    for path in expected_paths:

        assert path in paths, (
            f"Missing prediction endpoint: {path}"
        )


# ============================================================
# 4. PREDICTION HISTORY API DOCUMENTATION
# ============================================================

def test_history_endpoints_are_documented():

    paths = app.openapi()["paths"]

    expected_paths = [
        "/api/v1/history",
        "/api/v1/history/{record_id}",
        "/api/v1/history/ticket/{ticket_id}",
        "/api/v1/history/statistics/summary",
    ]

    for path in expected_paths:

        assert path in paths, (
            f"Missing history endpoint: {path}"
        )


def test_history_http_methods_are_documented():

    paths = app.openapi()["paths"]

    # List prediction history
    assert "get" in paths["/api/v1/history"]

    # Retrieve and delete by record ID
    record_path = "/api/v1/history/{record_id}"

    assert "get" in paths[record_path]
    assert "delete" in paths[record_path]

    # Retrieve history by ticket ID
    ticket_path = "/api/v1/history/ticket/{ticket_id}"

    assert "get" in paths[ticket_path]

    # Statistics
    statistics_path = (
        "/api/v1/history/statistics/summary"
    )

    assert "get" in paths[statistics_path]


# ============================================================
# 5. API SECURITY DOCUMENTATION
# ============================================================

def test_history_api_key_security_is_documented():

    schema = app.openapi()

    paths = schema["paths"]

    history_get = paths[
        "/api/v1/history"
    ]["get"]

    assert "security" in history_get, (
        "History endpoint should document API key security."
    )

    security_schemes = (
        schema.get("components", {})
        .get("securitySchemes", {})
    )

    assert security_schemes, (
        "OpenAPI security schemes are missing."
    )

    api_key_scheme_exists = any(
        scheme.get("type") == "apiKey"
        and scheme.get("in") == "header"
        and scheme.get("name") == "X-API-Key"
        for scheme in security_schemes.values()
    )

    assert api_key_scheme_exists, (
        "X-API-Key header scheme is missing from OpenAPI."
    )


# ============================================================
# 6. API RESPONSE DOCUMENTATION
# ============================================================

def test_history_list_documents_success_response():

    schema = app.openapi()

    operation = schema["paths"][
        "/api/v1/history"
    ]["get"]

    responses = operation["responses"]

    assert "200" in responses


def test_history_delete_documents_success_response():

    schema = app.openapi()

    operation = schema["paths"][
        "/api/v1/history/{record_id}"
    ]["delete"]

    responses = operation["responses"]

    assert "200" in responses
# ============================================================
# MODULE 52 - OPENAPI TAG DOCUMENTATION TESTS
# ============================================================

def test_openapi_tags_have_descriptions():

    schema = app.openapi()

    tags = {
        tag["name"]: tag
        for tag in schema.get("tags", [])
    }

    expected_tags = [
        "System",
        "Predictions",
        "Monitoring",
        "Prediction History",
    ]

    for tag_name in expected_tags:

        assert tag_name in tags, (
            f"Missing OpenAPI tag: {tag_name}"
        )

        assert tags[tag_name].get("description"), (
            f"Missing description for tag: {tag_name}"
        )


def test_prediction_endpoints_use_predictions_tag():

    schema = app.openapi()

    prediction_paths = [
        "/api/v1/predict/priority",
        "/api/v1/predict/sla-risk",
        "/api/v1/predict/team",
        "/api/v1/predict/all",
    ]

    for path in prediction_paths:

        operation = schema["paths"][path]["post"]

        assert "Predictions" in operation.get("tags", []), (
            f"Predictions tag missing for {path}"
        )


# ============================================================
# 7. MODULE 41 SUMMARY
# ============================================================

if __name__ == "__main__":

    pytest.main(
        [
            __file__,
            "-v",
        ]
    )