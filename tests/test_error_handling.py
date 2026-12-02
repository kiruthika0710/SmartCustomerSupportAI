"""
MODULE 42
API ERROR HANDLING TESTS

Tests:
- Standardized error structure
- HTTP 401 handling
- HTTP 403 handling
- HTTP 404 handling
- Validation errors
- Internal server error sanitization
- Request ID propagation
"""

import pytest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api.error_handling import register_error_handlers


# ============================================================
# 1. TEST APPLICATION
# ============================================================

app = FastAPI()

register_error_handlers(app)


@app.get("/test/unauthorized")
def unauthorized():

    raise HTTPException(
        status_code=401,
        detail="Authentication required.",
    )


@app.get("/test/forbidden")
def forbidden():

    raise HTTPException(
        status_code=403,
        detail="Access denied.",
    )


@app.get("/test/not-found")
def not_found():

    raise HTTPException(
        status_code=404,
        detail="Resource not found.",
    )


@app.get("/test/validation")
def validation_endpoint(
    quantity: int,
):

    return {
        "quantity": quantity
    }


@app.get("/test/server-error")
def server_error():

    raise RuntimeError(
        "Sensitive internal database password information"
    )


client = TestClient(
    app,
    raise_server_exceptions=False,
)


# ============================================================
# 2. RESPONSE STRUCTURE
# ============================================================

def test_error_response_has_standard_structure():

    response = client.get(
        "/test/not-found"
    )

    data = response.json()

    assert response.status_code == 404
    assert data["success"] is False
    assert "error" in data
    assert "code" in data["error"]
    assert "message" in data["error"]


# ============================================================
# 3. HTTP STATUS HANDLING
# ============================================================

def test_unauthorized_error_returns_401():

    response = client.get(
        "/test/unauthorized"
    )

    assert response.status_code == 401

    data = response.json()

    assert data["success"] is False
    assert data["error"]["code"] == "AUTHENTICATION_REQUIRED"


def test_forbidden_error_returns_403():

    response = client.get(
        "/test/forbidden"
    )

    assert response.status_code == 403

    data = response.json()

    assert data["success"] is False
    assert data["error"]["code"] == "ACCESS_DENIED"


def test_not_found_error_returns_404():

    response = client.get(
        "/test/not-found"
    )

    assert response.status_code == 404

    data = response.json()

    assert data["success"] is False
    assert data["error"]["code"] == "RESOURCE_NOT_FOUND"


# ============================================================
# 4. VALIDATION HANDLING
# ============================================================

def test_invalid_query_parameter_returns_422():

    response = client.get(
        "/test/validation?quantity=invalid"
    )

    assert response.status_code == 422

    data = response.json()

    assert data["success"] is False
    assert data["error"]["code"] == "VALIDATION_ERROR"
    assert "details" in data["error"]


# ============================================================
# 5. INTERNAL SERVER ERROR SANITIZATION
# ============================================================

def test_internal_error_does_not_expose_exception():

    response = client.get(
        "/test/server-error"
    )

    assert response.status_code == 500

    data = response.json()

    assert data["success"] is False

    assert (
        data["error"]["code"]
        == "INTERNAL_SERVER_ERROR"
    )

    assert (
        "Sensitive internal database password information"
        not in response.text
    )


# ============================================================
# 6. REQUEST ID
# ============================================================

def test_request_id_is_included_when_provided():

    request_id = "module42-test-request-001"

    response = client.get(
        "/test/not-found",
        headers={
            "X-Request-ID": request_id
        },
    )

    data = response.json()

    assert response.status_code == 404
    assert data["request_id"] == request_id


# ============================================================
# 7. MODULE 42 SUMMARY
# ============================================================

if __name__ == "__main__":

    pytest.main(
        [
            __file__,
            "-v",
        ]
    )
