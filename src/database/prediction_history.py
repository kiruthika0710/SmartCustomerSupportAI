"""
MODULE 39
PREDICTION HISTORY CRUD OPERATIONS

Features:
- Retrieve prediction history
- Retrieve history by record ID
- Search by ticket ID
- Filter by prediction type and priority
- Pagination
- Delete individual history records
- Delete history by ticket ID
"""

from typing import Optional, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from src.api.security import require_roles
from pydantic import BaseModel, ConfigDict

from sqlalchemy.orm import Session

from src.database.database import get_db
from src.database.models import PredictionRecord


# ============================================================
# 1. ROUTER CONFIGURATION
# ============================================================

router = APIRouter(
    prefix="/api/v1/history",
    tags=["Prediction History"],
)


# ============================================================
# 2. RESPONSE SCHEMAS
# ============================================================

class PredictionHistoryResponse(BaseModel):

    id: int
    ticket_id: Optional[str] = None
    prediction_type: Optional[str] = None

    predicted_priority: Optional[str] = None
    predicted_severity: Optional[str] = None

    sla_risk_level: Optional[str] = None
    sla_risk_score: Optional[float] = None

    assigned_team: Optional[str] = None
    confidence_score: Optional[float] = None

    model_name: Optional[str] = None
    model_version: Optional[str] = None

    ticket_text_hash: Optional[str] = None
    ticket_text_length: Optional[int] = None

    additional_data: Optional[Any] = None
    created_at: Optional[Any] = None

    model_config = ConfigDict(from_attributes=True)


class PredictionHistoryListResponse(BaseModel):

    success: bool
    message: str

    total_records: int
    page: int
    page_size: int
    total_pages: int

    records: list[PredictionHistoryResponse]


class DeleteHistoryResponse(BaseModel):

    success: bool
    message: str
    deleted_records: int


# ============================================================
# 3. GET ALL PREDICTION HISTORY
# ============================================================

@router.get(
    "",
    response_model=PredictionHistoryListResponse,
)
def get_prediction_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),

    ticket_id: Optional[str] = Query(None),
    prediction_type: Optional[str] = Query(None),
    priority: Optional[str] = Query(None),

    current_role: str = Depends(
        require_roles("ADMIN", "SUPPORT_AGENT", "ANALYST")
    ),

    db: Session = Depends(get_db),
):

    query = db.query(PredictionRecord)

    # --------------------------------------------------------
    # FILTER BY TICKET ID
    # --------------------------------------------------------

    if ticket_id:

        query = query.filter(
            PredictionRecord.ticket_id == ticket_id
        )

    # --------------------------------------------------------
    # FILTER BY PREDICTION TYPE
    # --------------------------------------------------------

    if prediction_type:

        query = query.filter(
            PredictionRecord.prediction_type == prediction_type
        )

    # --------------------------------------------------------
    # FILTER BY PRIORITY
    # --------------------------------------------------------

    if priority:

        query = query.filter(
            PredictionRecord.predicted_priority == priority
        )

    # --------------------------------------------------------
    # TOTAL COUNT
    # --------------------------------------------------------

    total_records = query.count()

    total_pages = (
        (total_records + page_size - 1) // page_size
        if total_records > 0
        else 0
    )

    # --------------------------------------------------------
    # PAGINATION
    # --------------------------------------------------------

    offset = (page - 1) * page_size

    records = (
        query
        .order_by(PredictionRecord.created_at.desc())
        .offset(offset)
        .limit(page_size)
        .all()
    )

    return PredictionHistoryListResponse(
        success=True,
        message="Prediction history retrieved successfully.",
        total_records=total_records,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        records=records,
    )


# ============================================================
# 4. GET HISTORY BY RECORD ID
# ============================================================

@router.get(
    "/{record_id}",
    response_model=PredictionHistoryResponse,
)
def get_prediction_by_id(
    record_id: int,

    current_role: str = Depends(
        require_roles("ADMIN", "SUPPORT_AGENT", "ANALYST")
    ),

    db: Session = Depends(get_db),
):

    record = (
        db.query(PredictionRecord)
        .filter(
            PredictionRecord.id == record_id
        )
        .first()
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail=f"Prediction history record {record_id} not found.",
        )

    return record


# ============================================================
# 5. GET HISTORY BY TICKET ID
# ============================================================

@router.get(
    "/ticket/{ticket_id}",
    response_model=list[PredictionHistoryResponse],
)
def get_history_by_ticket(
    ticket_id: str,

    current_role: str = Depends(
        require_roles("ADMIN", "SUPPORT_AGENT", "ANALYST")
    ),

    db: Session = Depends(get_db),
):

    records = (
        db.query(PredictionRecord)
        .filter(
            PredictionRecord.ticket_id == ticket_id
        )
        .order_by(
            PredictionRecord.created_at.desc()
        )
        .all()
    )

    return records


# ============================================================
# 6. DELETE HISTORY BY RECORD ID
# ============================================================

@router.delete(
    "/{record_id}",
    response_model=DeleteHistoryResponse,
)
def delete_prediction_record(
    record_id: int,

    current_role: str = Depends(
        require_roles("ADMIN")
    ),

    db: Session = Depends(get_db),
):

    record = (
        db.query(PredictionRecord)
        .filter(
            PredictionRecord.id == record_id
        )
        .first()
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail=f"Prediction history record {record_id} not found.",
        )

    try:

        db.delete(record)
        db.commit()

        return DeleteHistoryResponse(
            success=True,
            message="Prediction history record deleted successfully.",
            deleted_records=1,
        )

    except Exception:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail="Failed to delete prediction history record.",
        )


# ============================================================
# 7. DELETE ALL HISTORY FOR A TICKET
# ============================================================

@router.delete(
    "/ticket/{ticket_id}",
    response_model=DeleteHistoryResponse,
)
def delete_ticket_history(
    ticket_id: str,

    current_role: str = Depends(
        require_roles("ADMIN")
    ),

    db: Session = Depends(get_db),
):

    try:

        deleted_records = (
            db.query(PredictionRecord)
            .filter(
                PredictionRecord.ticket_id == ticket_id
            )
            .delete(synchronize_session=False)
        )

        db.commit()

        return DeleteHistoryResponse(
            success=True,
            message=(
                f"Prediction history for ticket "
                f"{ticket_id} deleted successfully."
            ),
            deleted_records=deleted_records,
        )

    except Exception:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail="Failed to delete ticket prediction history.",
        )


# ============================================================
# 8. HEALTH / SUMMARY
# ============================================================

@router.get("/statistics/summary")
def get_history_statistics(
    current_role: str = Depends(
        require_roles("ADMIN", "ANALYST")
    ),

    db: Session = Depends(get_db),
):

    total_records = (
        db.query(PredictionRecord)
        .count()
    )

    priority_counts = (
        db.query(
            PredictionRecord.predicted_priority,
        )
        .filter(
            PredictionRecord.predicted_priority.isnot(None)
        )
        .all()
    )

    priority_summary = {}

    for row in priority_counts:

        priority_value = row[0]

        priority_summary[priority_value] = (
            priority_summary.get(priority_value, 0) + 1
        )

    prediction_type_counts = (
        db.query(
            PredictionRecord.prediction_type,
        )
        .filter(
            PredictionRecord.prediction_type.isnot(None)
        )
        .all()
    )

    prediction_type_summary = {}

    for row in prediction_type_counts:

        prediction_type_value = row[0]

        prediction_type_summary[prediction_type_value] = (
            prediction_type_summary.get(
                prediction_type_value,
                0
            ) + 1
        )

    return {
        "success": True,
        "total_prediction_records": total_records,
        "priority_distribution": priority_summary,
        "prediction_type_distribution": prediction_type_summary,
    }


# ============================================================
# MODULE 39 COMPLETE
# ============================================================

if __name__ == "__main__":

    print("=" * 75)
    print("MODULE 39 - PREDICTION HISTORY CRUD")
    print("=" * 75)

    print("\n[INFO] Prediction history CRUD router created.")
    print("[INFO] Available operations:")
    print("  - Get prediction history")
    print("  - Filter prediction history")
    print("  - Paginate prediction history")
    print("  - Get record by ID")
    print("  - Get history by ticket ID")
    print("  - Delete record")
    print("  - Delete history by ticket")
    print("  - Get history statistics")

    print("\n[SUCCESS] Module 39 source file loaded.")