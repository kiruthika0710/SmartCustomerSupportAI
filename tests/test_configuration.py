"""
MODULE 37 - CONFIGURATION TESTS

Tests:
1. Settings instance loads
2. Application configuration
3. API configuration
4. Rate-limit configuration
5. ML configuration
6. Database configuration
7. Logging configuration
8. Secrets are masked
9. Safe configuration output
10. Production validation
"""

import pytest

from pydantic import ValidationError

from src.core.config import (
    Settings,
    settings,
    get_safe_settings,
)


# ============================================================
# TEST 1 - SETTINGS LOAD
# ============================================================

def test_settings_load():

    assert settings is not None


# ============================================================
# TEST 2 - APPLICATION SETTINGS
# ============================================================

def test_application_settings():

    assert settings.app_name
    assert settings.app_version
    assert settings.app_environment in {
        "development",
        "testing",
        "production",
    }


# ============================================================
# TEST 3 - API SETTINGS
# ============================================================

def test_api_settings():

    assert settings.api_port > 0
    assert settings.api_port <= 65535

    assert settings.api_prefix == "/api/v1"


# ============================================================
# TEST 4 - RATE LIMIT SETTINGS
# ============================================================

def test_rate_limit_settings():

    assert settings.rate_limit_general > 0
    assert settings.rate_limit_prediction > 0
    assert settings.rate_limit_window_seconds > 0


# ============================================================
# TEST 5 - ML SETTINGS
# ============================================================

def test_ml_settings():

    assert settings.ml_model_path
    assert settings.ml_model_version

    assert 0.0 <= settings.ml_confidence_threshold <= 1.0


# ============================================================
# TEST 6 - DATABASE SETTINGS
# ============================================================

def test_database_settings():

    assert settings.database_host
    assert settings.database_port > 0
    assert settings.database_name


# ============================================================
# TEST 7 - LOGGING SETTINGS
# ============================================================

def test_logging_settings():

    assert settings.log_level in {
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    }

    assert settings.log_file


# ============================================================
# TEST 8 - SECRETS MASKED
# ============================================================

def test_secrets_masked():

    assert settings.api_key_admin.get_secret_value()

    # SecretStr does not reveal the secret through str().
    assert str(settings.api_key_admin) == "**********"


# ============================================================
# TEST 9 - SAFE SETTINGS
# ============================================================

def test_safe_settings():

    safe_config = get_safe_settings()

    assert safe_config["app_name"]
    assert safe_config["environment"]
    assert safe_config["secrets_displayed"] is False

    # Actual secret values must not appear in safe output.
    assert "api_key_admin" not in safe_config


# ============================================================
# TEST 10 - PRODUCTION VALIDATION
# ============================================================

def test_production_rejects_default_keys():

    with pytest.raises(ValidationError):

        Settings(
            app_environment="production",
            debug=False,
            api_host="0.0.0.0",
            api_key_admin="dev-admin-key-change-me",
            api_key_agent="dev-agent-key-change-me",
            api_key_analyst="dev-analyst-key-change-me",
        )
