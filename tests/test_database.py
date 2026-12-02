
"""
MODULE 38
DATABASE INTEGRATION TESTS

Tests:
- Database connection
- Database health
- Table initialization
- Prediction record insertion
- Prediction record retrieval
- Database information
"""

from sqlalchemy import inspect

from src.database.database import (
    engine,
    SessionLocal,
    create_tables,
    database_health_check,
    get_database_info,
)

from src.database.models import PredictionRecord


# ============================================================
# 1. DATABASE INITIALIZATION
# ============================================================

def setup_module():

    create_tables()


# ============================================================
# 2. HEALTH CHECK
# ============================================================

def test_database_health_check():

    result = database_health_check()

    assert result["status"] == "healthy"

    assert "database" in result

    assert (
        result["message"]
        == "Database connection successful."
    )


# ============================================================
# 3. DATABASE INFORMATION
# ============================================================

def test_database_information():

    info = get_database_info()

    assert info["connected"] is True

    assert "database_type" in info


# ============================================================
# 4. TABLE CREATION
# ============================================================

def test_prediction_table_exists():

    inspector = inspect(engine)

    tables = inspector.get_table_names()

    assert "prediction_records" in tables


# ============================================================
# 5. PREDICTION RECORD INSERTION
# ============================================================

def test_prediction_record_insertion():

    db = SessionLocal()

    record = PredictionRecord(
        ticket_id="MODULE38_TEST_001",
        prediction_type="integrated",
        predicted_priority="High",
        predicted_severity="Major",
        sla_risk_level="Medium",
        sla_risk_score=0.65,
        assigned_team="Technical Support",
        confidence_score=0.91,
        model_name="Logistic Regression",
        model_version="v001",
        ticket_text_hash="a" * 64,
        ticket_text_length=120,
        additional_data={
            "test": True,
            "module": 38,
        },
    )

    try:

        db.add(record)

        db.commit()

        db.refresh(record)

        assert record.id is not None

        assert (
            record.predicted_priority
            == "High"
        )

        assert (
            record.assigned_team
            == "Technical Support"
        )

        assert (
            record.confidence_score
            == 0.91
        )

        assert (
            record.additional_data["module"]
            == 38
        )

    finally:

        if record.id is not None:

            db.delete(record)

            db.commit()

        db.close()


# ============================================================
# 6. PREDICTION RECORD RETRIEVAL
# ============================================================

def test_prediction_record_retrieval():

    db = SessionLocal()

    record = PredictionRecord(
        ticket_id="MODULE38_TEST_002",
        prediction_type="priority",
        predicted_priority="Urgent",
        model_name="Test Model",
        model_version="test-v1",
    )

    try:

        db.add(record)

        db.commit()

        db.refresh(record)

        retrieved = (
            db.query(PredictionRecord)
            .filter(
                PredictionRecord.id
                == record.id
            )
            .first()
        )

        assert retrieved is not None

        assert (
            retrieved.ticket_id
            == "MODULE38_TEST_002"
        )

        assert (
            retrieved.predicted_priority
            == "Urgent"
        )

    finally:

        if record.id is not None:

            db.delete(record)

            db.commit()

        db.close()
