"""
MODULE 38 COVERAGE TESTS

Safe unit tests for database initialization and environment diagnostics.
Database interactions are mocked; no real database is modified.
"""

import pytest

from src.database import database_setup
from src import environment_check


def test_database_setup_print_header(capsys):
    database_setup.print_header()
    output = capsys.readouterr().out
    assert "MODULE 38" in output
    assert "DATABASE INTEGRATION" in output


def test_initialize_database_calls_create_tables(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(database_setup, "create_tables", lambda: called.append(True))

    database_setup.initialize_database()

    assert called == [True]
    assert "Database tables created" in capsys.readouterr().out


def test_check_connection_healthy(monkeypatch, capsys):
    monkeypatch.setattr(
        database_setup,
        "database_health_check",
        lambda: {"status": "healthy", "database": "test_db", "message": "OK"},
    )

    database_setup.check_connection()

    output = capsys.readouterr().out
    assert "healthy" in output
    assert "test_db" in output
    assert "OK" in output


def test_check_connection_unhealthy_raises(monkeypatch, capsys):
    monkeypatch.setattr(
        database_setup,
        "database_health_check",
        lambda: {"status": "unhealthy", "database": "test_db", "message": "down"},
    )

    with pytest.raises(RuntimeError, match="Database connection check failed"):
        database_setup.check_connection()

    assert "unhealthy" in capsys.readouterr().out


def test_display_database_information(monkeypatch, capsys):
    monkeypatch.setattr(
        database_setup,
        "get_database_info",
        lambda: {"database": "mock_db", "driver": "mock_driver"},
    )

    database_setup.display_database_information()

    output = capsys.readouterr().out
    assert "mock_db" in output
    assert "mock_driver" in output


def test_display_tables_prints_table_names(monkeypatch, capsys):
    class FakeInspector:
        def get_table_names(self):
            return ["tickets", "prediction_history"]

    monkeypatch.setattr(database_setup, "inspect", lambda _engine: FakeInspector())

    database_setup.display_tables()

    output = capsys.readouterr().out
    assert "tickets" in output
    assert "prediction_history" in output


def test_display_tables_handles_empty_database(monkeypatch, capsys):
    class FakeInspector:
        def get_table_names(self):
            return []

    monkeypatch.setattr(database_setup, "inspect", lambda _engine: FakeInspector())

    database_setup.display_tables()

    assert "No tables found" in capsys.readouterr().out


def test_database_setup_main_success(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(database_setup, "initialize_database", lambda: calls.append("init"))
    monkeypatch.setattr(database_setup, "check_connection", lambda: calls.append("check"))
    monkeypatch.setattr(database_setup, "display_database_information", lambda: calls.append("info"))
    monkeypatch.setattr(database_setup, "display_tables", lambda: calls.append("tables"))

    database_setup.main()

    assert calls == ["init", "check", "info", "tables"]
    assert "COMPLETED SUCCESSFULLY" in capsys.readouterr().out


def test_database_setup_main_failure_reraises(monkeypatch, capsys):
    def fail():
        raise RuntimeError("mock setup failure")

    monkeypatch.setattr(database_setup, "initialize_database", fail)

    with pytest.raises(RuntimeError, match="mock setup failure"):
        database_setup.main()

    output = capsys.readouterr().out
    assert "initialization failed" in output
    assert "mock setup failure" in output


def test_environment_check_main(capsys):
    environment_check.main()

    output = capsys.readouterr().out
    assert "ENVIRONMENT VERIFICATION" in output
    assert "Python version:" in output
    assert "Python executable:" in output
    assert "Pandas:" in output
    assert "NumPy:" in output
    assert "Scikit-learn:" in output
    assert "FastAPI:" in output
    assert "Streamlit:" in output
    assert "ENVIRONMENT SETUP SUCCESSFUL" in output
    assert "ticket_id" in output
    assert "101" in output
    assert "[10 20 30]" in output
