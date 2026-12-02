from datetime import datetime

import pytest

from src.api import health_checks


def test_check_database_healthy(monkeypatch):
    monkeypatch.setattr(
        health_checks,
        "database_health_check",
        lambda: {"status": "healthy", "database": "test_db"},
    )

    result = health_checks.check_database()

    assert result["status"] == "healthy"
    assert result["database"] == "test_db"
    assert result["message"] == "Database connection successful."


def test_check_database_unhealthy(monkeypatch):
    monkeypatch.setattr(
        health_checks,
        "database_health_check",
        lambda: {"status": "unhealthy", "database": "test_db"},
    )

    result = health_checks.check_database()

    assert result["status"] == "unhealthy"
    assert result["database"] == "test_db"
    assert result["message"] == "Database connection unavailable."


def test_check_database_exception(monkeypatch):
    def raise_error():
        raise RuntimeError("Database failure")

    monkeypatch.setattr(
        health_checks,
        "database_health_check",
        raise_error,
    )

    result = health_checks.check_database()

    assert result["status"] == "unhealthy"
    assert result["database"] == "unknown"
    assert result["message"] == "Database connection unavailable."


def test_check_ml_model_loaded():
    result = health_checks.check_ml_model(
        model_loaded=True,
        model_name="priority_model",
        model_version="1.0",
    )

    assert result == {
        "status": "healthy",
        "model_loaded": True,
        "model_name": "priority_model",
        "model_version": "1.0",
    }


def test_check_ml_model_unavailable():
    result = health_checks.check_ml_model(
        model_loaded=False,
        model_name="priority_model",
        model_version="1.0",
    )

    assert result == {
        "status": "unavailable",
        "model_loaded": False,
        "model_name": None,
        "model_version": None,
    }


def test_get_liveness():
    result = health_checks.get_liveness()

    assert result["status"] == "alive"
    assert "timestamp" in result

    timestamp = datetime.fromisoformat(result["timestamp"])
    assert timestamp.tzinfo is not None


def test_get_readiness_when_all_components_healthy(monkeypatch):
    monkeypatch.setattr(
        health_checks,
        "check_database",
        lambda: {
            "status": "healthy",
            "database": "test_db",
            "message": "Database connection successful.",
        },
    )

    result = health_checks.get_readiness(
        model_loaded=True,
        model_name="priority_model",
        model_version="1.0",
    )

    assert result["status"] == "ready"
    assert result["ready"] is True
    assert result["components"]["database"]["status"] == "healthy"
    assert result["components"]["ml_model"]["status"] == "healthy"
    assert "timestamp" in result


def test_get_readiness_when_database_unhealthy(monkeypatch):
    monkeypatch.setattr(
        health_checks,
        "check_database",
        lambda: {
            "status": "unhealthy",
            "database": "test_db",
            "message": "Database connection unavailable.",
        },
    )

    result = health_checks.get_readiness(
        model_loaded=True,
        model_name="priority_model",
        model_version="1.0",
    )

    assert result["status"] == "not_ready"
    assert result["ready"] is False
    assert result["components"]["database"]["status"] == "unhealthy"
    assert result["components"]["ml_model"]["status"] == "healthy"


def test_get_readiness_when_ml_model_unavailable(monkeypatch):
    monkeypatch.setattr(
        health_checks,
        "check_database",
        lambda: {
            "status": "healthy",
            "database": "test_db",
            "message": "Database connection successful.",
        },
    )

    result = health_checks.get_readiness(
        model_loaded=False,
    )

    assert result["status"] == "not_ready"
    assert result["ready"] is False
    assert result["components"]["database"]["status"] == "healthy"
    assert result["components"]["ml_model"]["status"] == "unavailable"


def test_system_diagnostics_when_ready(monkeypatch):
    monkeypatch.setattr(
        health_checks,
        "check_database",
        lambda: {
            "status": "healthy",
            "database": "test_db",
            "message": "Database connection successful.",
        },
    )

    result = health_checks.get_system_diagnostics(
        model_loaded=True,
        model_name="priority_model",
        model_version="1.0",
    )

    assert result["application"] == "Smart Customer Support API"
    assert result["liveness"]["status"] == "alive"
    assert result["readiness"]["status"] == "ready"
    assert result["readiness"]["ready"] is True
    assert result["components"] == result["readiness"]["components"]


def test_system_diagnostics_when_not_ready(monkeypatch):
    monkeypatch.setattr(
        health_checks,
        "check_database",
        lambda: {
            "status": "healthy",
            "database": "test_db",
            "message": "Database connection successful.",
        },
    )

    result = health_checks.get_system_diagnostics(
        model_loaded=False,
    )

    assert result["application"] == "Smart Customer Support API"
    assert result["liveness"]["status"] == "alive"
    assert result["readiness"]["status"] == "not_ready"
    assert result["readiness"]["ready"] is False
    assert result["components"]["ml_model"]["status"] == "unavailable"
