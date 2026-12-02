
"""
MODULE 48 - CENTRALIZED CONFIGURATION MANAGEMENT

Canonical configuration for Smart Customer Support AI.

Features:
- Environment variables and .env support
- Development, testing, staging, production environments
- Secret masking using SecretStr
- API configuration
- Rate-limit configuration
- ML configuration
- Database configuration
- Logging configuration
- CORS configuration
- Production security validation
- Backward-compatible setting names
- Safe configuration summaries
"""

from pathlib import Path
from typing import Literal

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# 2. SETTINGS
# ============================================================

class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    # --------------------------------------------------------
    # APPLICATION
    # --------------------------------------------------------

    app_name: str = "Smart Customer Support AI"

    app_version: str = "1.0.0"

    app_environment: Literal[
        "development",
        "testing",
        "staging",
        "production",
    ] = "development"

    debug: bool = False

    # --------------------------------------------------------
    # API SERVER
    # --------------------------------------------------------

    api_host: str = "127.0.0.1"

    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
    )

    api_prefix: str = "/api/v1"

    # --------------------------------------------------------
    # SECURITY / API KEYS
    # --------------------------------------------------------

    api_key_admin: SecretStr = Field(
        default=SecretStr("dev-admin-key-change-me"),
        validation_alias=AliasChoices(
            "API_KEY_ADMIN",
            "api_key_admin",
            "admin_api_key",
        ),
    )

    api_key_agent: SecretStr = Field(
        default=SecretStr("dev-agent-key-change-me"),
        validation_alias=AliasChoices(
            "API_KEY_AGENT",
            "api_key_agent",
            "agent_api_key",
        ),
    )

    api_key_analyst: SecretStr = Field(
        default=SecretStr("dev-analyst-key-change-me"),
        validation_alias=AliasChoices(
            "API_KEY_ANALYST",
            "api_key_analyst",
            "analyst_api_key",
        ),
    )

    # --------------------------------------------------------
    # RATE LIMITING
    # --------------------------------------------------------

    rate_limit_general: int = Field(
        default=60,
        ge=1,
        validation_alias=AliasChoices(
            "RATE_LIMIT_GENERAL",
            "rate_limit_general",
            "general_rate_limit",
            "GENERAL_RATE_LIMIT",
        ),
    )

    rate_limit_prediction: int = Field(
        default=20,
        ge=1,
        validation_alias=AliasChoices(
            "RATE_LIMIT_PREDICTION",
            "rate_limit_prediction",
            "prediction_rate_limit",
            "PREDICTION_RATE_LIMIT",
        ),
    )

    rate_limit_window_seconds: int = Field(
        default=60,
        ge=1,
    )

    # --------------------------------------------------------
    # MACHINE LEARNING
    # --------------------------------------------------------

    ml_enabled: bool = True

    ml_model_path: str = "models/registry/priority_model"

    ml_model_version: str = "latest"

    ml_confidence_threshold: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
    )

    # --------------------------------------------------------
    # DATABASE
    # --------------------------------------------------------

    database_host: str = "localhost"

    database_port: int = Field(
        default=5432,
        ge=1,
        le=65535,
    )

    database_name: str = "smart_customer_support"

    database_user: str = "postgres"

    database_password: SecretStr = SecretStr("")

    database_url: SecretStr = SecretStr("")

    # --------------------------------------------------------
    # LOGGING
    # --------------------------------------------------------

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    log_file: str = "logs/api.log"

    log_max_bytes: int = Field(
        default=5_000_000,
        ge=1,
    )

    log_backup_count: int = Field(
        default=5,
        ge=1,
    )

    # --------------------------------------------------------
    # CORS
    # --------------------------------------------------------

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:8501",
            "http://127.0.0.1:8501",
        ]
    )

        # --------------------------------------------------------
    # API PERFORMANCE
    # --------------------------------------------------------

    gzip_enabled: bool = Field(
        default=True,
    )

    gzip_minimum_size: int = Field(
        default=500,
        ge=100,
    )

    # ========================================================
    # 3. BACKWARD-COMPATIBILITY PROPERTIES
    # ========================================================

    @property
    def general_rate_limit(self) -> int:
        """Compatibility alias for older configuration code."""
        return self.rate_limit_general

    @property
    def prediction_rate_limit(self) -> int:
        """Compatibility alias for older configuration code."""
        return self.rate_limit_prediction

    @property
    def admin_api_key(self) -> SecretStr:
        """Compatibility alias for older security modules."""
        return self.api_key_admin

    @property
    def agent_api_key(self) -> SecretStr:
        """Compatibility alias for older security modules."""
        return self.api_key_agent

    @property
    def analyst_api_key(self) -> SecretStr:
        """Compatibility alias for older security modules."""
        return self.api_key_analyst

    # ========================================================
    # 4. PRODUCTION SECURITY VALIDATION
    # ========================================================

    @model_validator(mode="after")
    def validate_production_configuration(self):

        if self.app_environment == "production":

            development_keys = {
                "dev-admin-key-change-me",
                "dev-agent-key-change-me",
                "dev-analyst-key-change-me",
            }

            configured_keys = {
                self.api_key_admin.get_secret_value(),
                self.api_key_agent.get_secret_value(),
                self.api_key_analyst.get_secret_value(),
            }

            if configured_keys.intersection(development_keys):
                raise ValueError(
                    "Production cannot use development API keys. "
                    "Configure strong unique API keys."
                )

            if self.debug:
                raise ValueError(
                    "DEBUG must be False in production."
                )

            if self.api_host in {
                "127.0.0.1",
                "localhost",
            }:
                raise ValueError(
                    "Production API_HOST must be configured "
                    "for the production deployment."
                )

        return self


# ============================================================
# 5. SINGLE SETTINGS INSTANCE
# ============================================================

settings = Settings()


# ============================================================
# 6. SAFE CONFIGURATION SUMMARY
# ============================================================

def get_safe_settings() -> dict:

    return {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "environment": settings.app_environment,
        "debug": settings.debug,

        "api_host": settings.api_host,
        "api_port": settings.api_port,
        "api_prefix": settings.api_prefix,

        "rate_limit_general": settings.rate_limit_general,
        "rate_limit_prediction": settings.rate_limit_prediction,
        "rate_limit_window_seconds": (
            settings.rate_limit_window_seconds
        ),

        "ml_enabled": settings.ml_enabled,
        "ml_model_path": settings.ml_model_path,
        "ml_model_version": settings.ml_model_version,
        "ml_confidence_threshold": (
            settings.ml_confidence_threshold
        ),

        "database_host": settings.database_host,
        "database_port": settings.database_port,
        "database_name": settings.database_name,
        "database_user": settings.database_user,

        "log_level": settings.log_level,
        "log_file": settings.log_file,
        "log_max_bytes": settings.log_max_bytes,
        "log_backup_count": settings.log_backup_count,
        "gzip_enabled": settings.gzip_enabled,
        "gzip_minimum_size": settings.gzip_minimum_size,

        "cors_origins": settings.cors_origins,

        "api_keys_configured": {
            "admin": bool(
                settings.api_key_admin.get_secret_value()
            ),
            "agent": bool(
                settings.api_key_agent.get_secret_value()
            ),
            "analyst": bool(
                settings.api_key_analyst.get_secret_value()
            ),
        },

        "database_password_configured": bool(
            settings.database_password.get_secret_value()
        ),

        "database_url_configured": bool(
            settings.database_url.get_secret_value()
        ),

        "secrets_displayed": False,
    }


# ============================================================
# 7. COMPATIBILITY SUMMARY
# ============================================================

def get_settings_summary() -> dict:
    """
    Backward-compatible summary for legacy src.config users.
    """

    safe_config = get_safe_settings()

    return {
        "app_name": safe_config["app_name"],
        "app_version": safe_config["app_version"],
        "environment": safe_config["environment"],
        "debug": safe_config["debug"],
        "api_prefix": safe_config["api_prefix"],
        "api_host": safe_config["api_host"],
        "api_port": safe_config["api_port"],

        "rate_limits": {
            "general": safe_config["rate_limit_general"],
            "prediction": safe_config["rate_limit_prediction"],
            "window_seconds": (
                safe_config["rate_limit_window_seconds"]
            ),
        },

        "logging": {
            "level": safe_config["log_level"],
            "file": safe_config["log_file"],
            "max_bytes": safe_config["log_max_bytes"],
            "backup_count": safe_config["log_backup_count"],
        },

        "ml": {
            "enabled": safe_config["ml_enabled"],
            "model_path": safe_config["ml_model_path"],
            "confidence_threshold": (
                safe_config["ml_confidence_threshold"]
            ),
        },

        "database_configured": (
            safe_config["database_url_configured"]
            or bool(safe_config["database_host"])
        ),

        "api_keys_configured": (
            safe_config["api_keys_configured"]
        ),
    }


# ============================================================
# 8. CONFIGURATION DIAGNOSTICS
# ============================================================

if __name__ == "__main__":

    import json

    print("=" * 75)
    print("MODULE 48 - CONFIGURATION MANAGEMENT")
    print("=" * 75)

    print("\nSAFE CONFIGURATION SUMMARY")

    print(
        json.dumps(
            get_safe_settings(),
            indent=4,
        )
    )

    print("\n[SUCCESS] Configuration loaded and validated.")
