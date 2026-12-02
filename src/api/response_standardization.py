"""
MODULE 36 - API RESPONSE STANDARDIZATION

Features:
- Standard success response
- Standard error response
- API version metadata
- Request ID support
- Timestamp support
- Consistent JSON structure
"""

from datetime import datetime, timezone
from typing import Any, Optional


# ============================================================
# 1. API VERSION
# ============================================================

API_VERSION = "v1"

API_NAME = (
    "Smart Customer Support Ticket Prioritization "
    "& SLA Prediction API"
)


# ============================================================
# 2. TIMESTAMP
# ============================================================

def get_timestamp() -> str:
    """
    Return current UTC timestamp in ISO-8601 format.
    """

    return datetime.now(timezone.utc).isoformat()


# ============================================================
# 3. SUCCESS RESPONSE
# ============================================================

def success_response(
    data: Any,
    message: str = "Request completed successfully.",
    request_id: Optional[str] = None,
    status: str = "success",
) -> dict:

    response = {
        "status": status,
        "message": message,
        "api_version": API_VERSION,
        "timestamp": get_timestamp(),
        "data": data,
    }

    if request_id:
        response["request_id"] = request_id

    return response


# ============================================================
# 4. ERROR RESPONSE
# ============================================================

def error_response(
    message: str,
    error_code: str = "API_ERROR",
    details: Any = None,
    request_id: Optional[str] = None,
) -> dict:

    response = {
        "status": "error",
        "message": message,
        "api_version": API_VERSION,
        "timestamp": get_timestamp(),
        "error": {
            "code": error_code,
            "details": details,
        },
    }

    if request_id:
        response["request_id"] = request_id

    return response


# ============================================================
# 5. VALIDATION ERROR RESPONSE
# ============================================================

def validation_error_response(
    details: Any,
    request_id: Optional[str] = None,
) -> dict:

    return error_response(
        message="Request validation failed.",
        error_code="VALIDATION_ERROR",
        details=details,
        request_id=request_id,
    )


# ============================================================
# 6. AUTHENTICATION ERROR RESPONSE
# ============================================================

def authentication_error_response(
    message: str = "Authentication failed.",
    request_id: Optional[str] = None,
) -> dict:

    return error_response(
        message=message,
        error_code="AUTHENTICATION_ERROR",
        request_id=request_id,
    )


# ============================================================
# 7. AUTHORIZATION ERROR RESPONSE
# ============================================================

def authorization_error_response(
    message: str = "Insufficient permissions.",
    request_id: Optional[str] = None,
) -> dict:

    return error_response(
        message=message,
        error_code="AUTHORIZATION_ERROR",
        request_id=request_id,
    )


# ============================================================
# 8. API INFORMATION
# ============================================================

def api_metadata() -> dict:

    return {
        "name": API_NAME,
        "version": API_VERSION,
        "status": "active",
        "documentation": "/docs",
        "openapi": "/openapi.json",
        "health_endpoint": "/health",
        "base_path": "/api/v1",
        "timestamp": get_timestamp(),
    }


# ============================================================
# 9. MODULE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MODULE 36 - API RESPONSE STANDARDIZATION")
    print("=" * 70)

    print("\nSUCCESS RESPONSE:")
    print(success_response(
        data={"predicted_priority": "High"},
        message="Priority prediction completed.",
        request_id="demo-request-001",
    ))

    print("\nERROR RESPONSE:")
    print(error_response(
        message="Invalid ticket data.",
        error_code="INVALID_TICKET",
        details={"field": "ticket_text"},
        request_id="demo-request-002",
    ))

    print("\nAPI METADATA:")
    print(api_metadata())

    print("\n[SUCCESS] Response standardization module loaded.")