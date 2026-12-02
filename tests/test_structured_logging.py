"""
MODULE 49
STRUCTURED LOGGING & SECURITY TESTS

Tests:
- Sensitive key detection
- Dictionary masking
- Nested data masking
- List and tuple handling
- Non-sensitive data preservation
- Logging initialization
- Duplicate-handler protection
"""

import logging

from src.api.request_logging import (
    MASKED_VALUE,
    SENSITIVE_KEYWORDS,
    configure_logging,
    is_sensitive_key,
    logger,
    mask_sensitive_data,
)


# ============================================================
# TEST 1 - SENSITIVE KEY DETECTION
# ============================================================

def test_sensitive_key_detection():

    sensitive_fields = [
        "password",
        "user_password",
        "secret",
        "access_token",
        "api_key",
        "authorization",
        "private_key",
        "credential",
    ]

    for field in sensitive_fields:

        assert is_sensitive_key(field)


# ============================================================
# TEST 2 - NON-SENSITIVE KEY DETECTION
# ============================================================

def test_non_sensitive_key_detection():

    normal_fields = [
        "username",
        "email",
        "ticket_id",
        "priority",
        "category",
        "status",
    ]

    for field in normal_fields:

        assert not is_sensitive_key(field)


# ============================================================
# TEST 3 - DICTIONARY MASKING
# ============================================================

def test_dictionary_sensitive_data_masking():

    data = {
        "username": "support_agent",
        "password": "SuperSecret123",
        "api_key": "abc-123-secret",
        "ticket_id": 1001,
    }

    result = mask_sensitive_data(
        data
    )

    assert result["username"] == (
        "support_agent"
    )

    assert result["password"] == (
        MASKED_VALUE
    )

    assert result["api_key"] == (
        MASKED_VALUE
    )

    assert result["ticket_id"] == 1001


# ============================================================
# TEST 4 - NESTED DICTIONARY MASKING
# ============================================================

def test_nested_sensitive_data_masking():

    data = {
        "user": {
            "name": "Agent",
            "credentials": {
                "password": "secret123",
                "access_token": "token123",
            },
        }
    }

    result = mask_sensitive_data(
        data
    )

    assert result["user"]["name"] == (
        "Agent"
    )

    assert (
        result["user"]["credentials"]
        ["password"]
        == MASKED_VALUE
    )

    assert (
        result["user"]["credentials"]
        ["access_token"]
        == MASKED_VALUE
    )


# ============================================================
# TEST 5 - LIST MASKING
# ============================================================

def test_list_sensitive_data_masking():

    data = [
        {
            "username": "agent1",
            "password": "secret1",
        },
        {
            "username": "agent2",
            "api_key": "secret2",
        },
    ]

    result = mask_sensitive_data(
        data
    )

    assert result[0]["username"] == (
        "agent1"
    )

    assert result[0]["password"] == (
        MASKED_VALUE
    )

    assert result[1]["username"] == (
        "agent2"
    )

    assert result[1]["api_key"] == (
        MASKED_VALUE
    )


# ============================================================
# TEST 6 - TUPLE MASKING
# ============================================================

def test_tuple_sensitive_data_masking():

    data = (
        {
            "username": "agent",
            "password": "secret",
        },
        {
            "api_key": "key-secret",
        },
    )

    result = mask_sensitive_data(
        data
    )

    assert isinstance(
        result,
        tuple,
    )

    assert (
        result[0]["password"]
        == MASKED_VALUE
    )

    assert (
        result[1]["api_key"]
        == MASKED_VALUE
    )


# ============================================================
# TEST 7 - ORIGINAL DATA NOT MODIFIED
# ============================================================

def test_masking_does_not_modify_original():

    data = {
        "username": "agent",
        "password": "original-secret",
    }

    result = mask_sensitive_data(
        data
    )

    assert data["password"] == (
        "original-secret"
    )

    assert result["password"] == (
        MASKED_VALUE
    )


# ============================================================
# TEST 8 - LOGGER INITIALIZATION
# ============================================================

def test_logger_is_initialized():

    assert isinstance(
        logger,
        logging.Logger,
    )

    assert logger.handlers

    assert logger.propagate is False


# ============================================================
# TEST 9 - CONFIGURATION IDEMPOTENCY
# ============================================================

def test_configure_logging_does_not_duplicate_handlers():

    original_handler_count = (
        len(logger.handlers)
    )

    configure_logging()

    updated_handler_count = (
        len(logger.handlers)
    )

    assert (
        updated_handler_count
        == original_handler_count
    )


# ============================================================
# TEST 10 - MASKING CONSTANT
# ============================================================

def test_masking_constant():

    assert MASKED_VALUE == (
        "***REDACTED***"
    )


# ============================================================
# TEST 11 - SENSITIVE KEYWORD COLLECTION
# ============================================================

def test_sensitive_keywords_exist():

    assert isinstance(
        SENSITIVE_KEYWORDS,
        tuple,
    )

    assert len(
        SENSITIVE_KEYWORDS
    ) > 0