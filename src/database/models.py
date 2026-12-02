
"""
MODULE 38
DATABASE ORM MODELS

Defines persistent database models for:
- Prediction history
- Model prediction metadata
- Prediction confidence
- SLA risk
- Team routing
"""

from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime,
    JSON,
    Index,
)

from src.database.database import Base


# ============================================================
# 1. PREDICTION RECORD MODEL
# ============================================================

class PredictionRecord(Base):
    """
    Stores prediction history without storing raw ticket text.
    """

    __tablename__ = "prediction_records"

    # --------------------------------------------------------
    # PRIMARY KEY
    # --------------------------------------------------------

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

    # --------------------------------------------------------
    # TICKET IDENTIFICATION
    # --------------------------------------------------------

    ticket_id = Column(
        String(100),
        nullable=True,
        index=True,
    )

    # --------------------------------------------------------
    # PREDICTION TYPE
    # --------------------------------------------------------

    prediction_type = Column(
        String(50),
        nullable=False,
        default="integrated",
    )

    # --------------------------------------------------------
    # PREDICTED PRIORITY
    # --------------------------------------------------------

    predicted_priority = Column(
        String(50),
        nullable=True,
    )

    # --------------------------------------------------------
    # PREDICTED SEVERITY
    # --------------------------------------------------------

    predicted_severity = Column(
        String(50),
        nullable=True,
    )

    # --------------------------------------------------------
    # SLA RISK
    # --------------------------------------------------------

    sla_risk_level = Column(
        String(50),
        nullable=True,
    )

    sla_risk_score = Column(
        Float,
        nullable=True,
    )

    # --------------------------------------------------------
    # TEAM ROUTING
    # --------------------------------------------------------

    assigned_team = Column(
        String(100),
        nullable=True,
    )

    # --------------------------------------------------------
    # MODEL CONFIDENCE
    # --------------------------------------------------------

    confidence_score = Column(
        Float,
        nullable=True,
    )

    model_name = Column(
        String(100),
        nullable=True,
    )

    model_version = Column(
        String(100),
        nullable=True,
    )

    # --------------------------------------------------------
    # PRIVACY-PRESERVING TEXT METADATA
    # --------------------------------------------------------

    ticket_text_hash = Column(
        String(64),
        nullable=True,
    )

    ticket_text_length = Column(
        Integer,
        nullable=True,
    )

    # --------------------------------------------------------
    # ADDITIONAL METADATA
    # --------------------------------------------------------

    additional_data = Column(
        JSON,
        nullable=True,
        default=dict,
    )

    # --------------------------------------------------------
    # TIMESTAMP
    # --------------------------------------------------------

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    # --------------------------------------------------------
    # TABLE INDEXES
    # --------------------------------------------------------

    __table_args__ = (
        Index(
            "ix_prediction_ticket_created",
            "ticket_id",
            "created_at",
        ),
    )

    # --------------------------------------------------------
    # REPRESENTATION
    # --------------------------------------------------------

    def __repr__(self):

        return (
            f"<PredictionRecord("
            f"id={self.id}, "
            f"priority={self.predicted_priority}, "
            f"team={self.assigned_team}"
            f")>"
        )
