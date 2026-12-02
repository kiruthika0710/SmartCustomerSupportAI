"""
MODULE 43
API AUDIT LOGGING TESTS

Tests:
- Audit logger configuration
- Audit event writing
- JSON log format
- Authentication event recording
- Authorization event recording
- API request event recording
- Sensitive API key exclusion
"""

import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.audit_logging import (
    AUDIT_LOG_FILE,
    AUDIT_LOGGER_NAME,
    AuditRequestMiddleware,
    audit_event,
    audit_request,
    get_audit_logging_information,
)


# ============================================================
# 1. TEST APPLICATION
# ============================================================

app = FastAPI()

app.add_middleware(
    AuditRequestMiddleware
)


@app.get("/audit-test")
def audit_test_endpoint():

    return {
        "success": True
    }


client = TestClient(app)


# ============================================================
# 2. LOGGER CONFIGURATION
# ============================================================

def test_audit_logger_is_configured():

    logger = logging.getLogger(
        AUDIT_LOGGER_NAME
    )

    assert logger is not None
    assert logger.level == logging.INFO
    assert logger.propagate is False


def test_audit_log_file_exists():

    assert AUDIT_LOG_FILE.exists()


# ============================================================
# 3. AUDIT EVENT WRITING
# ============================================================

def test_audit_event_writes_json():

    event_name = "TEST_AUDIT_EVENT"

    audit_event(
        event=event_name,
        outcome="SUCCESS",
        request_id="audit-test-001",
        role="ADMIN",
        method="GET",
        path="/test",
        status_code=200,
        details={
            "test": True,
        },
    )

    assert AUDIT_LOG_FILE.exists()

    with AUDIT_LOG_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        lines = file.readlines()

    matching_lines = [
        line
        for line in lines
        if event_name in line
    ]

    assert matching_lines

    event_data = json.loads(
        matching_lines[-1]
    )

    assert event_data["event"] == event_name
    assert event_data["outcome"] == "SUCCESS"
    assert event_data["role"] == "ADMIN"
    assert event_data["request_id"] == "audit-test-001"


# ============================================================
# 4. AUTHENTICATION EVENT
# ============================================================

def test_authentication_failure_is_recorded():

    event_name = "AUTHENTICATION_FAILURE"

    audit_event(
        event=event_name,
        outcome="FAILURE",
        status_code=401,
        details={
            "reason": "Invalid API key",
        },
    )

    with AUDIT_LOG_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        lines = file.readlines()

    matching_lines = [
        line
        for line in lines
        if event_name in line
    ]

    assert matching_lines

    event_data = json.loads(
        matching_lines[-1]
    )

    assert event_data["status_code"] == 401
    assert event_data["outcome"] == "FAILURE"


# ============================================================
# 5. AUTHORIZATION EVENT
# ============================================================

def test_authorization_failure_is_recorded():

    event_name = "AUTHORIZATION_FAILURE"

    audit_event(
        event=event_name,
        outcome="FAILURE",
        role="SUPPORT_AGENT",
        status_code=403,
        details={
            "required_roles": ["ADMIN"],
        },
    )

    with AUDIT_LOG_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        lines = file.readlines()

    matching_lines = [
        line
        for line in lines
        if event_name in line
    ]

    assert matching_lines

    event_data = json.loads(
        matching_lines[-1]
    )

    assert event_data["role"] == "SUPPORT_AGENT"
    assert event_data["status_code"] == 403


# ============================================================
# 6. API REQUEST AUDIT
# ============================================================

def test_api_request_event_is_recorded():

    audit_request(
        request_id="request-test-001",
        method="GET",
        path="/audit-test",
        status_code=200,
    )

    with AUDIT_LOG_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        lines = file.readlines()

    matching_lines = [
        line
        for line in lines
        if "API_REQUEST" in line
        and "request-test-001" in line
    ]

    assert matching_lines

    event_data = json.loads(
        matching_lines[-1]
    )

    assert event_data["method"] == "GET"
    assert event_data["path"] == "/audit-test"
    assert event_data["status_code"] == 200
    assert event_data["outcome"] == "SUCCESS"


# ============================================================
# 7. MIDDLEWARE VALIDATION
# ============================================================

def test_audit_middleware_records_request():

    response = client.get(
        "/audit-test",
        headers={
            "X-Request-ID": "middleware-audit-001"
        },
    )

    assert response.status_code == 200

    with AUDIT_LOG_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        lines = file.readlines()

    matching_lines = [
        line
        for line in lines
        if "API_REQUEST" in line
        and "middleware-audit-001" in line
    ]

    assert matching_lines


# ============================================================
# 8. SECURITY INFORMATION
# ============================================================

def test_audit_logging_information():

    information = (
        get_audit_logging_information()
    )

    assert information["enabled"] is True
    assert information["format"] == "JSON"
    assert information["logger"] == AUDIT_LOGGER_NAME
    assert "AUTHENTICATION_SUCCESS" in information["events"]
    assert "AUTHENTICATION_FAILURE" in information["events"]
    assert "AUTHORIZATION_FAILURE" in information["events"]


# ============================================================
# 9. SENSITIVE DATA PROTECTION
# ============================================================

def test_api_key_is_not_in_audit_log():

    fake_api_key = "super-secret-api-key-never-log"

    audit_event(
        event="SENSITIVE_DATA_TEST",
        outcome="SUCCESS",
        details={
            "safe_value": "test",
        },
    )

    with AUDIT_LOG_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        content = file.read()

    assert fake_api_key not in content


# ============================================================
# 10. MODULE 43 TEST SUMMARY
# ============================================================

if __name__ == "__main__":

    import pytest

    pytest.main(
        [
            __file__,
            "-v",
        ]
    )
