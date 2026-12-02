"""
MODULE 42
API ERROR HANDLING & EXCEPTION MANAGEMENT

Features:
- Standardized error responses
- HTTP exception handling
- Request validation error handling
- Unexpected exception handling
- Safe error messages
- Request ID support
"""

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse


# ============================================================
# 1. LOGGER
# ============================================================

logger = logging.getLogger("api.error_handling")


# ============================================================
# 2. ERROR RESPONSE BUILDER
# ============================================================

def build_error_response(
    *,
    status_code: int,
    error_code: str,
    message: str,
    details: Any = None,
    request_id: str | None = None,
):
    """
    Build a standardized API error response.

    Includes a top-level `detail` field for compatibility
    with existing FastAPI clients and tests.
    """

    error_payload = {
        "success": False,
        "detail": message,
        "error": {
            "code": error_code,
            "message": message,
        },
    }

    if details is not None:
        error_payload["error"]["details"] = details

    if request_id:
        error_payload["request_id"] = request_id

    return JSONResponse(
        status_code=status_code,
        content=error_payload,
    )
# ============================================================
# 3. REQUEST ID HELPER
# ============================================================

def get_request_id(request: Request) -> str | None:

    return (
        request.headers.get("X-Request-ID")
        or getattr(request.state, "request_id", None)
    )


# ============================================================
# 4. HTTP EXCEPTION HANDLER
# ============================================================

async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
):

    request_id = get_request_id(request)

    if exc.status_code == 401:
        error_code = "AUTHENTICATION_REQUIRED"
        message = "Authentication is required."

    elif exc.status_code == 403:
        error_code = "ACCESS_DENIED"
        message = "You do not have permission to access this resource."

    elif exc.status_code == 404:
        error_code = "RESOURCE_NOT_FOUND"
        message = "The requested resource was not found."

    elif exc.status_code == 405:
        error_code = "METHOD_NOT_ALLOWED"
        message = "The HTTP method is not allowed for this resource."

    elif exc.status_code == 429:
        error_code = "RATE_LIMIT_EXCEEDED"
        message = "Too many requests. Please try again later."

    else:
        error_code = f"HTTP_ERROR_{exc.status_code}"

        # Preserve safe HTTP exception details for API clients.
        if isinstance(exc.detail, str):
            message = exc.detail
        else:
            message = "The request could not be completed."

    logger.warning(
        "HTTP exception: status=%s path=%s request_id=%s",
        exc.status_code,
        request.url.path,
        request_id,
    )

    return build_error_response(
        status_code=exc.status_code,
        error_code=error_code,
        message=message,
        request_id=request_id,
    )


# ============================================================
# 5. VALIDATION ERROR HANDLER
# ============================================================

async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):

    request_id = get_request_id(request)

    validation_details = []

    for error in exc.errors():

        validation_details.append({
            "field": ".".join(
                str(part)
                for part in error.get("loc", [])
            ),
            "message": error.get("msg", "Invalid value."),
            "type": error.get("type", "validation_error"),
        })

    logger.warning(
        "Request validation failed: path=%s request_id=%s",
        request.url.path,
        request_id,
    )

    return build_error_response(
        status_code=422,
        error_code="VALIDATION_ERROR",
        message="Request validation failed.",
        details=validation_details,
        request_id=request_id,
    )


# ============================================================
# 6. UNEXPECTED EXCEPTION HANDLER
# ============================================================

async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):

    request_id = get_request_id(request)

    logger.exception(
        "Unhandled exception: path=%s request_id=%s",
        request.url.path,
        request_id,
    )

    return build_error_response(
        status_code=500,
        error_code="INTERNAL_SERVER_ERROR",
        message="An unexpected internal server error occurred.",
        request_id=request_id,
    )


# ============================================================
# 7. REGISTER HANDLERS
# ============================================================

def register_error_handlers(app: FastAPI):

    """
    Register application-wide exception handlers.
    """

    app.add_exception_handler(
        StarletteHTTPException,
        http_exception_handler,
    )

    app.add_exception_handler(
        HTTPException,
        http_exception_handler,
    )

    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,
    )

    app.add_exception_handler(
        Exception,
        unexpected_exception_handler,
    )

    logger.info(
        "Module 42 exception handlers registered."
    )


# ============================================================
# 8. MODULE EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 75)
    print("MODULE 42 - API ERROR HANDLING")
    print("=" * 75)

    print("\n[INFO] Standard error response support created.")
    print("[INFO] HTTP exception handler available.")
    print("[INFO] Validation exception handler available.")
    print("[INFO] Internal exception handler available.")
    print("[INFO] Error details are sanitized.")

    print("\n[SUCCESS] Module 42 source file loaded.")