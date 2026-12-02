"""
MODULE 43
API AUDIT TRAIL & SECURITY EVENT LOGGING

Features:
- Dedicated security audit log
- JSON-formatted audit events
- Authentication event logging
- Authorization event logging
- API request audit records
- Request ID correlation
- Sensitive data protection
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi import Request


# ============================================================
# 1. AUDIT LOGGER CONFIGURATION
# ============================================================

AUDIT_LOGGER_NAME = "api.security_audit"

audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)

audit_logger.setLevel(logging.INFO)

audit_logger.propagate = False


# ============================================================
# 2. AUDIT LOG FILE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIRECTORY = PROJECT_ROOT / "logs"

LOG_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

AUDIT_LOG_FILE = LOG_DIRECTORY / "security_audit.log"


# ============================================================
# 3. JSON FORMATTER
# ============================================================

class AuditJSONFormatter(logging.Formatter):

    def format(self, record):

        try:
            event_data = record.audit_data

        except AttributeError:
            event_data = {
                "event": "AUDIT_LOG",
                "message": record.getMessage(),
            }

        return json.dumps(
            event_data,
            ensure_ascii=False,
            default=str,
        )


# ============================================================
# 4. FILE HANDLER
# ============================================================

def configure_audit_logging():

    """
    Configure a dedicated audit log handler.

    Prevent duplicate handlers during repeated imports.
    """

    if any(
        getattr(handler, "_audit_handler", False)
        for handler in audit_logger.handlers
    ):
        return

    file_handler = logging.FileHandler(
        AUDIT_LOG_FILE,
        encoding="utf-8",
    )

    file_handler.setFormatter(
        AuditJSONFormatter()
    )

    file_handler._audit_handler = True

    audit_logger.addHandler(
        file_handler
    )


configure_audit_logging()


# ============================================================
# 5. AUDIT EVENT BUILDER
# ============================================================

def audit_event(
    event: str,
    *,
    outcome: str = "INFO",
    request_id: str | None = None,
    role: str | None = None,
    method: str | None = None,
    path: str | None = None,
    status_code: int | None = None,
    details: dict[str, Any] | None = None,
):
    """
    Write a structured security audit event.

    Never pass passwords, API keys, tokens, or sensitive payloads
    through the details argument.
    """

    event_data = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "event": event,
        "outcome": outcome,

        "request_id": request_id,
        "role": role,

        "method": method,
        "path": path,

        "status_code": status_code,
        "details": details or {},
    }

    record = logging.LogRecord(
        name=AUDIT_LOGGER_NAME,
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg=event,
        args=(),
        exc_info=None,
    )

    record.audit_data = event_data

    audit_logger.handle(record)


# ============================================================
# 6. REQUEST AUDIT HELPER
# ============================================================

def audit_request(
    *,
    request_id: str | None,
    method: str,
    path: str,
    status_code: int,
):
    """
    Record API request metadata.

    Request bodies, API keys, and query values are not logged.
    """

    if status_code >= 500:
        outcome = "ERROR"

    elif status_code >= 400:
        outcome = "FAILURE"

    else:
        outcome = "SUCCESS"

    audit_event(
        event="API_REQUEST",
        outcome=outcome,
        request_id=request_id,
        method=method,
        path=path,
        status_code=status_code,
    )

# ============================================================
# 6. API REQUEST AUDIT MIDDLEWARE
# ============================================================

class AuditRequestMiddleware(BaseHTTPMiddleware):

    async def dispatch(
        self,
        request: Request,
        call_next,
    ):

        response = await call_next(request)

        request_id = (
            getattr(
                request.state,
                "request_id",
                None,
            )
            or request.headers.get("X-Request-ID")
            or response.headers.get("X-Request-ID")
        )

        audit_request(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
        )

        return response


# ============================================================
# 7. AUDIT LOGGER INFORMATION
# ============================================================

def get_audit_logging_information():

    return {
        "enabled": True,
        "logger": AUDIT_LOGGER_NAME,
        "format": "JSON",
        "log_file": str(AUDIT_LOG_FILE),
        "events": [
            "AUTHENTICATION_SUCCESS",
            "AUTHENTICATION_FAILURE",
            "AUTHORIZATION_FAILURE",
            "API_REQUEST",
        ],
    }


# ============================================================
# 8. MODULE EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 75)
    print("MODULE 43 - API AUDIT TRAIL")
    print("=" * 75)

    audit_event(
        event="MODULE_43_TEST",
        outcome="SUCCESS",
        details={
            "message": "Audit logger test event."
        },
    )

    print("\n[INFO] Audit logger:", AUDIT_LOGGER_NAME)
    print("[INFO] Audit file:", AUDIT_LOG_FILE)

    print("\n[SUCCESS] Audit event written.")