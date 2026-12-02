"""
MODULE 37 - CONFIGURATION TESTS

Tests:
- Settings load correctly
- Environment defaults
- Rate limit settings
- Logging settings
- ML configuration
- API key configuration
- Configuration summary
- Environment validation
- Log level validation
- Positive value validation
"""

import pytest

from src.config import (
    Settings,
    settings,
    get_settings_summary,
)


# ============================================================
# TEST 1 - SETTINGS LOAD
# ============================================================

def test_settings_load():

    assert settings.app_name
    assert settings.app_version
    assert settings.app_environment


# ============================================================
# TEST 2 - ENVIRONMENT
# ============================================================

def test_environment_valid():

    assert settings.app_environment in {
        "development",
        "testing",
        "staging",
        "production",
    }


# ============================================================
# TEST 3 - API CONFIGURATION
# ============================================================

def test_api_configuration():

    assert settings.api_prefix == "/api/v1"
    assert settings.api_port > 0


# ============================================================
# TEST 4 - RATE LIMITS
# ============================================================

def test_rate_limit_configuration():

    assert settings.general_rate_limit > 0
    assert settings.prediction_rate_limit > 0
    assert settings.rate_limit_window_seconds > 0


# ============================================================
# TEST 5 - LOGGING CONFIGURATION
# ============================================================

def test_logging_configuration():

    assert settings.log_level in {
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    }

    assert settings.log_file
    assert settings.log_max_bytes > 0


# ============================================================
# TEST 6 - ML CONFIGURATION
# ============================================================

def test_ml_configuration():

    assert isinstance(settings.ml_enabled, bool)

    assert (
        0.0
        <= settings.ml_confidence_threshold
        <= 1.0
    )


# ============================================================
# TEST 7 - API KEYS
# ============================================================

def test_api_keys_configured():

    assert settings.admin_api_key
    assert settings.agent_api_key
    assert settings.analyst_api_key


# ============================================================
# TEST 8 - CONFIGURATION SUMMARY
# ============================================================

def test_settings_summary():

    summary = get_settings_summary()

    assert summary["app_name"] == settings.app_name

    assert summary["environment"] == (
        settings.app_environment
    )

    assert "rate_limits" in summary
    assert "logging" in summary
    assert "ml" in summary


# ============================================================
# TEST 9 - INVALID ENVIRONMENT
# ============================================================

def test_invalid_environment_rejected():

    with pytest.raises(ValueError):

        Settings(
            app_environment="invalid_environment"
        )


# ============================================================
# TEST 10 - INVALID LOG LEVEL
# ============================================================

def test_invalid_log_level_rejected():

    with pytest.raises(ValueError):

        Settings(
            log_level="INVALID"
        )


# ============================================================
# TEST 11 - POSITIVE RATE LIMIT VALIDATION
# ============================================================

def test_invalid_rate_limit_rejected():

    with pytest.raises(ValueError):

        Settings(
            general_rate_limit=0
        )


# ============================================================
# TEST 12 - INVALID ML THRESHOLD
# ============================================================

def test_invalid_ml_threshold_rejected():

    with pytest.raises(ValueError):

        Settings(
            ml_confidence_threshold=1.5
        )