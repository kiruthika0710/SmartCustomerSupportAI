"""
MODULE 32
ML MODEL INTEGRATION WITH FASTAPI

Smart Customer Support Ticket Prioritization System

Priority:
    Registered Machine Learning model (Module 23 / Module 32)

SLA Risk:
    Rule-based scoring engine

Team Routing:
    Rule-based routing engine

Endpoints:
    GET  /
    GET  /health
    GET  /api/v1/info
    POST /api/v1/predict/priority
    POST /api/v1/predict/sla-risk
    POST /api/v1/predict/team
    POST /api/v1/predict/all
"""
from contextlib import asynccontextmanager
from src.api.audit_logging import AuditRequestMiddleware
from datetime import datetime
from src.api.response_standardization import api_metadata
from fastapi import Depends
from src.api.security import require_roles
from typing import Optional, Dict, Any
from src.api.request_logging import RequestLoggingMiddleware
from src.api.rate_limiting import RateLimitMiddleware
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.database.prediction_history import router as prediction_history_router
from src.api.error_handling import register_error_handlers
import hashlib

from src.database.database import SessionLocal
from src.database.models import PredictionRecord
from src.api.ml_integration import (
    get_ml_service,
    MLModelIntegrationError,
)
from src.api.health_checks import (
    get_liveness,
    get_readiness,
    get_system_diagnostics,
)
from fastapi.responses import JSONResponse
from src.api.monitoring_metrics import (
    MetricsMiddleware,
    metrics_store,
)
from starlette.middleware.gzip import GZipMiddleware
from src.core.config import settings

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

APP_NAME = (
    "Smart Customer Support Ticket "
    "Prioritization & SLA Prediction API"
)

APP_VERSION = "1.1.0"

APP_DESCRIPTION = """
REST API for the Smart Customer Support system.

Features:
- ML-based ticket priority prediction
- Rule-based SLA risk assessment
- Rule-based support team routing
- Integrated ticket analysis
- Registered model version reporting
"""


@asynccontextmanager
async def lifespan(app):
    global ML_STATUS
    global ML_MODEL_VERSION
    global ML_LOAD_ERROR

    print("=" * 75)
    print("SMART CUSTOMER SUPPORT API STARTED")
    print("=" * 75)

    print(f"Application: {APP_NAME}")
    print(f"Version: {APP_VERSION}")
    print("API documentation: http://127.0.0.1:8000/docs")
    print("Health endpoint: http://127.0.0.1:8000/health")

    try:
        service = get_ml_service()
        service.load()

        ML_STATUS = "loaded"
        ML_MODEL_VERSION = service.model_version
        ML_LOAD_ERROR = None

        print("\n[SUCCESS] ML model loaded.")
        print(f"[INFO] Model version: {ML_MODEL_VERSION}")

    except Exception as error:
        ML_STATUS = "unavailable"
        ML_MODEL_VERSION = None
        ML_LOAD_ERROR = str(error)

        print("\n[WARNING] ML model could not be loaded.")
        print(f"[ERROR] {error}")
        print("[WARNING] Priority endpoints will return HTTP 503.")

    print("=" * 75)

    yield


app = FastAPI(
    lifespan=lifespan,
    title="Smart Customer Support AI API",
    description="""
Smart Customer Support Ticket Prioritization,
SLA Risk Prediction, and Intelligent Team Routing API.

Features:
- Machine Learning ticket priority prediction
- SLA violation risk analysis
- Intelligent support team routing
- Integrated ticket prediction
- API Key authentication
- Role-Based Access Control
- Request logging
- Rate limiting
""",
    version=APP_VERSION,
    openapi_tags=[
        {
            "name": "System",
            "description": (
                "Application information, API metadata, "
                "and system health endpoints."
            ),
        },
        {
            "name": "Predictions",
            "description": (
                "Ticket priority prediction, SLA risk analysis, "
                "team routing, and integrated predictions."
            ),
        },
        {
            "name": "Monitoring",
            "description": (
                "API monitoring metrics and monitoring "
                "management operations."
            ),
        },
        {
            "name": "Prediction History",
            "description": (
                "Retrieve, inspect, and manage stored "
                "prediction history records."
            ),
        },
    ],
)
# ============================================================
# MODULE 42 - GLOBAL ERROR HANDLERS
# ============================================================

register_error_handlers(app)
# ============================================================
# MODULE 33 - REQUEST LOGGING
# MODULE 34 - RATE LIMITING
# ============================================================

# Module 33 - Request Logging
app.add_middleware(
    RequestLoggingMiddleware
)

# Module 34 - Rate Limiting
app.add_middleware(
    RateLimitMiddleware
)

# Module 43 - Security Audit Logging
app.add_middleware(
    AuditRequestMiddleware
)

app.add_middleware(
    MetricsMiddleware
)

# Module 51 - Response Compression
if settings.gzip_enabled:
    app.add_middleware(
        GZipMiddleware,
        minimum_size=settings.gzip_minimum_size,
    )


# ============================================================
# 2. VALID VALUES
# ============================================================

VALID_PRIORITIES = [
    "Low",
    "Medium",
    "High",
    "Urgent",
]

VALID_TEAMS = [
    "Technical Support",
    "Billing & Payments",
    "Account & Access",
    "Data & Reporting",
    "General Support",
    "Escalation Team",
]

ML_STATUS = "not_loaded"
ML_MODEL_VERSION = None
ML_LOAD_ERROR = None


# ============================================================
# 3. REQUEST MODELS
# ============================================================

class TicketRequest(BaseModel):

    ticket_id: Optional[str] = Field(
        default=None,
        description="Optional support ticket identifier",
    )

    ticket_text: str = Field(
        ...,
        min_length=5,
        max_length=10000,
        description="Description of the customer issue",
    )

    customer_type: Optional[str] = Field(
        default="Regular",
        description="Customer type",
    )

    channel: Optional[str] = Field(
        default="Email",
        description="Ticket communication channel",
    )

    priority: Optional[str] = Field(
        default=None,
        description="Existing ticket priority if available",
    )

    sla_target_hours: Optional[float] = Field(
        default=24.0,
        gt=0,
        description="SLA target duration in hours",
    )

    elapsed_hours: Optional[float] = Field(
        default=0.0,
        ge=0,
        description="Hours elapsed since ticket creation",
    )

    paused_hours: Optional[float] = Field(
        default=0.0,
        ge=0,
        description="Hours during which SLA timer was paused",
    )

    team_workload: Optional[float] = Field(
        default=50.0,
        ge=0,
        le=100,
        description="Current team workload percentage",
    )

    reopen_count: Optional[int] = Field(
        default=0,
        ge=0,
        description="Number of times the ticket was reopened",
    )

    issue_complexity_score: Optional[float] = Field(
        default=5.0,
        ge=0,
        le=10,
        description="Issue complexity score from 0 to 10",
    )


# ============================================================
# 4. RESPONSE MODELS
# ============================================================

class HealthResponse(BaseModel):

    status: str

    application: str

    version: str

    timestamp: str

    ml_model_status: str

    model_version: Optional[str] = None


class PriorityResponse(BaseModel):

    ticket_id: str

    predicted_priority: str

    confidence: float

    method: str

    model_version: Optional[str] = None

    prediction_source: str

    probabilities: Dict[str, float] = Field(
        default_factory=dict
    )

    explanation: str


class SLARiskResponse(BaseModel):

    ticket_id: str

    sla_risk_score: float

    risk_level: str

    time_progress_percentage: float

    workload_percentage: float

    explanation: str


class RoutingResponse(BaseModel):

    ticket_id: str

    recommended_team: str

    alternative_team: str

    routing_confidence: float

    explanation: str


class IntegratedResponse(BaseModel):

    ticket_id: str

    predicted_priority: str

    priority_confidence: float

    priority_model_version: Optional[str] = None

    priority_prediction_source: str

    priority_probabilities: Dict[str, float] = Field(
        default_factory=dict
    )

    sla_risk_score: float

    sla_risk_level: str

    recommended_team: str

    alternative_team: str

    routing_confidence: float

    explanation: str

    method: str

    timestamp: str


# ============================================================
# 5. KEYWORD CONFIGURATION FOR ROUTING
# ============================================================

URGENT_KEYWORDS = [
    "system down",
    "production down",
    "production server",
    "server down",
    "completely down",
    "critical outage",
    "outage",
    "security breach",
    "data breach",
    "emergency",
    "critical failure",
    "all users affected",
    "service unavailable",
]

HIGH_KEYWORDS = [
    "payment failed",
    "money deducted",
    "cannot access",
    "unable to login",
    "crashing",
    "application crash",
    "service unavailable",
    "major issue",
    "data loss",
    "broken",
]

LOW_KEYWORDS = [
    "feature request",
    "suggestion",
    "general inquiry",
    "information request",
    "documentation",
    "how do i",
    "question about",
]

TECHNICAL_KEYWORDS = [
    "database error",
    "database failure",
    "database connection",
    "database",
    "server",
    "application",
    "software",
    "crashing",
    "crash",
    "bug",
    "error",
    "technical",
    "system failure",
    "api",
    "network",
]

BILLING_KEYWORDS = [
    "payment",
    "invoice",
    "billing",
    "refund",
    "subscription",
    "money deducted",
    "charged",
    "transaction",
]

ACCOUNT_KEYWORDS = [
    "password",
    "login",
    "log in",
    "account",
    "authentication",
    "access",
    "reset password",
    "locked out",
]

DATA_KEYWORDS = [
    "dashboard",
    "analytics",
    "report",
    "reports",
    "statistics",
    "data analysis",
    "visualization",
    "chart",
    "metrics",
]


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def normalize_text(text: str) -> str:

    return str(text).strip().lower()


def contains_keyword(
    text: str,
    keywords: list,
) -> bool:

    normalized = normalize_text(text)

    return any(
        keyword in normalized
        for keyword in keywords
    )


def generate_ticket_id(
    ticket_id: Optional[str],
) -> str:

    if ticket_id:
        return str(ticket_id)

    return (
        "API-"
        + datetime.now().strftime(
            "%Y%m%d%H%M%S%f"
        )
    )


def validate_priority(
    priority: Optional[str],
) -> Optional[str]:

    if priority is None:
        return None

    normalized_priority = (
        str(priority).strip().title()
    )

    if normalized_priority not in VALID_PRIORITIES:

        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid priority. Allowed values: "
                + ", ".join(VALID_PRIORITIES)
            ),
        )

    return normalized_priority


# ============================================================
# 7. ML PRIORITY PREDICTION SERVICE
# ============================================================

def get_ml_priority(
    ticket: TicketRequest,
) -> Dict[str, Any]:

    """
    Calls the registered ML model.

    Does not fall back to keyword-based priority
    prediction if the ML model fails.
    """

    ticket_id = generate_ticket_id(
        ticket.ticket_id
    )

    try:

        service = get_ml_service()

        result = service.predict_priority(
            ticket_id=ticket_id,
            ticket_text=ticket.ticket_text,
            customer_type=(
                ticket.customer_type
                or "Unknown"
            ),
            ticket_channel=(
                ticket.channel
                or "Unknown"
            ),
            issue_complexity_score=(
                ticket.issue_complexity_score
            ),
            reopen_count=(
                ticket.reopen_count
            ),
            paused_hours=(
                ticket.paused_hours
            ),
            sla_target_hours=(
                ticket.sla_target_hours
            ),
        )

        return result

    except MLModelIntegrationError as error:

        raise HTTPException(
            status_code=503,
            detail=(
                "ML priority prediction service is unavailable. "
                f"Details: {error}"
            ),
        )

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=(
                "Unexpected ML prediction error: "
                f"{error}"
            ),
        )


# ============================================================
# 8. SLA RISK ENGINE
# ============================================================

def calculate_sla_risk(
    ticket: TicketRequest,
    predicted_priority: str,
):

    sla_target = (
        ticket.sla_target_hours
        if ticket.sla_target_hours is not None
        else 24.0
    )

    elapsed = (
        ticket.elapsed_hours
        if ticket.elapsed_hours is not None
        else 0.0
    )

    paused = (
        ticket.paused_hours
        if ticket.paused_hours is not None
        else 0.0
    )

    workload = (
        ticket.team_workload
        if ticket.team_workload is not None
        else 0.0
    )

    reopen_count = (
        ticket.reopen_count
        if ticket.reopen_count is not None
        else 0
    )

    complexity = (
        ticket.issue_complexity_score
        if ticket.issue_complexity_score is not None
        else 0.0
    )

    effective_elapsed = max(
        elapsed - paused,
        0.0,
    )

    time_progress = (
        effective_elapsed
        / sla_target
        * 100
    )

    time_progress = min(
        time_progress,
        100.0,
    )

    workload_component = (
        workload * 0.20
    )

    reopen_component = (
        min(
            reopen_count / 3.0 * 100,
            100,
        )
        * 0.10
    )

    complexity_component = (
        complexity / 10.0
        * 100
        * 0.10
    )

    priority_adjustment = {
        "Urgent": 15,
        "High": 10,
        "Medium": 5,
        "Low": 0,
    }.get(
        predicted_priority,
        0,
    )

    score = (
        time_progress * 0.60
        + workload_component
        + reopen_component
        + complexity_component
        + priority_adjustment
    )

    score = max(
        0.0,
        min(score, 100.0),
    )

    if score >= 75:
        risk_level = "Critical"

    elif score >= 50:
        risk_level = "High"

    elif score >= 25:
        risk_level = "Medium"

    else:
        risk_level = "Low"

    explanation = (
        f"Effective elapsed time: "
        f"{effective_elapsed:.2f} hours. "
        f"SLA progress: {time_progress:.2f}%. "
        f"Team workload: {workload:.2f}%. "
        f"Priority adjustment: {priority_adjustment}."
    )

    return {
        "score": round(score, 2),
        "risk_level": risk_level,
        "time_progress": round(
            time_progress,
            2,
        ),
        "workload": round(
            workload,
            2,
        ),
        "explanation": explanation,
    }


# ============================================================
# 9. TEAM ROUTING ENGINE
# ============================================================

def recommend_team(
    ticket_text: str,
    priority: str,
    sla_risk_level: str,
):

    text = normalize_text(ticket_text)

    # --------------------------------------------------------
    # EMERGENCY / CRITICAL ESCALATION
    # --------------------------------------------------------

    if (
        priority == "Urgent"
        or sla_risk_level == "Critical"
        or contains_keyword(
            text,
            URGENT_KEYWORDS
        )
    ):

        return {
            "team": "Escalation Team",
            "alternative": "Technical Support",
            "confidence": 0.95,
            "explanation": (
                "Critical emergency keywords, urgent priority, "
                "or critical SLA risk detected. "
                "Ticket requires escalation."
            ),
        }

    # --------------------------------------------------------
    # BILLING
    # --------------------------------------------------------

    if contains_keyword(
        text,
        BILLING_KEYWORDS
    ):

        return {
            "team": "Billing & Payments",
            "alternative": "General Support",
            "confidence": 0.90,
            "explanation": (
                "Billing-related keywords detected."
            ),
        }

    # --------------------------------------------------------
    # ACCOUNT / ACCESS
    # --------------------------------------------------------

    if contains_keyword(
        text,
        ACCOUNT_KEYWORDS
    ):

        return {
            "team": "Account & Access",
            "alternative": "Technical Support",
            "confidence": 0.90,
            "explanation": (
                "Account or access-related keywords detected."
            ),
        }

    # --------------------------------------------------------
    # DATA / REPORTING
    # --------------------------------------------------------

    if contains_keyword(
        text,
        DATA_KEYWORDS
    ):

        return {
            "team": "Data & Reporting",
            "alternative": "Technical Support",
            "confidence": 0.85,
            "explanation": (
                "Data or reporting-related keywords detected."
            ),
        }

    # --------------------------------------------------------
    # TECHNICAL SUPPORT
    # --------------------------------------------------------

    if contains_keyword(
        text,
        TECHNICAL_KEYWORDS
    ):

        return {
            "team": "Technical Support",
            "alternative": "General Support",
            "confidence": 0.85,
            "explanation": (
                "Technical issue keywords detected."
            ),
        }

    # --------------------------------------------------------
    # DEFAULT ROUTING
    # --------------------------------------------------------

    return {
        "team": "General Support",
        "alternative": "Technical Support",
        "confidence": 0.65,
        "explanation": (
            "No specific team category was detected. "
            "General Support recommended."
        )
    }

    text = normalize_text(
        ticket_text
    )

    # Critical escalation
    if (
        priority == "Urgent"
        or sla_risk_level == "Critical"
    ):

        return {
            "team": "Escalation Team",
            "alternative": "Technical Support",
            "confidence": 0.95,
            "explanation": (
                "Urgent priority or critical SLA risk "
                "requires escalation."
            ),
        }

    # Billing
    if contains_keyword(
        text,
        BILLING_KEYWORDS,
    ):

        return {
            "team": "Billing & Payments",
            "alternative": "General Support",
            "confidence": 0.90,
            "explanation": (
                "Billing-related keywords detected."
            ),
        }

    # Account and access
    if contains_keyword(
        text,
        ACCOUNT_KEYWORDS,
    ):

        return {
            "team": "Account & Access",
            "alternative": "Technical Support",
            "confidence": 0.90,
            "explanation": (
                "Account or access-related keywords detected."
            ),
        }

    # Data and reporting
    if contains_keyword(
        text,
        DATA_KEYWORDS,
    ):

        return {
            "team": "Data & Reporting",
            "alternative": "Technical Support",
            "confidence": 0.85,
            "explanation": (
                "Data or reporting-related keywords detected."
            ),
        }

    # Technical support
    if contains_keyword(
        text,
        TECHNICAL_KEYWORDS,
    ):

        return {
            "team": "Technical Support",
            "alternative": "General Support",
            "confidence": 0.85,
            "explanation": (
                "Technical issue keywords detected."
            ),
        }

    # Default routing
    return {
        "team": "General Support",
        "alternative": "Technical Support",
        "confidence": 0.65,
        "explanation": (
            "No specific team category was detected. "
            "General Support recommended."
        ),
    }


# ============================================================
# 10. ROOT ENDPOINT
# ============================================================

@app.get(
    "/",
    summary='Service root',
    description='Returns application name, version, and basic service status.',
    tags=["System"],
)
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "status": "running",
        "ml_model_status": ML_STATUS,
        "model_version": ML_MODEL_VERSION,
        "documentation": "/docs",
        "health_endpoint": "/health",
    }


# ============================================================
# 11. HEALTH ENDPOINT
# ============================================================

@app.get(
    "/health",
    summary='Check application health',
    description="Returns the application's overall health status.",
    response_model=HealthResponse,
    tags=["System"],
)
def health_check():

    overall_status = (
        "healthy"
        if ML_STATUS == "loaded"
        else "degraded"
    )

    return HealthResponse(
        status=overall_status,
        application=APP_NAME,
        version=APP_VERSION,
        timestamp=datetime.now().isoformat(),
        ml_model_status=ML_STATUS,
        model_version=ML_MODEL_VERSION,
    )
# ============================================================
# MODULE 44 - ADDITIONAL HEALTH & DIAGNOSTIC ENDPOINTS
# ============================================================


# ------------------------------------------------------------
# 44.1 LIVENESS
# ------------------------------------------------------------

@app.get(
    "/health/live",
    summary='Check liveness',
    description='Checks whether the application process is alive.',
    tags=["System"],
)
def health_liveness():

    return get_liveness()


# ------------------------------------------------------------
# 44.2 READINESS
# ------------------------------------------------------------

@app.get(
    "/health/ready",
    summary='Check readiness',
    description='Checks whether the application is ready to serve requests.',
    tags=["System"],
)
def health_readiness():

    readiness = get_readiness(
        model_loaded=(
            ML_STATUS == "loaded"
        ),

        model_name="Priority Prediction Model",

        model_version=ML_MODEL_VERSION
    )

    if not readiness["ready"]:

        return JSONResponse(
            status_code=503,
            content=readiness
        )

    return readiness


# ------------------------------------------------------------
# 44.3 SYSTEM DIAGNOSTICS
# ------------------------------------------------------------

@app.get(
    "/health/diagnostics",
    summary='Get system diagnostics',
    description='Returns diagnostic information about application components.',
    tags=["System"],
    dependencies=[Depends(require_roles("ADMIN", "ANALYST"))],
)
def health_diagnostics():

    return get_system_diagnostics(
        model_loaded=(
            ML_STATUS == "loaded"
        ),

        model_name="Priority Prediction Model",

        model_version=ML_MODEL_VERSION
    )

# ============================================================
# 12. API INFORMATION
# ============================================================

@app.get(
    "/api/v1/info",
    summary='Get application information',
    description='Returns application details, ML status, prediction methods, and endpoint information.',
    tags=["System"],
)
def api_information():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "api_version": "v1",
        "ml_model_status": ML_STATUS,
        "registered_model_version": ML_MODEL_VERSION,
        "prediction_methods": {
            "priority": (
                "Registered Machine Learning model "
                "(Logistic Regression)"
            ),
            "sla_risk": (
                "Rule-based risk scoring"
            ),
            "team_routing": (
                "Keyword-based team routing"
            ),
        },
        "available_endpoints": [
            "/",
            "/health",
            "/api/v1/info",
            "/api/v1/predict/priority",
            "/api/v1/predict/sla-risk",
            "/api/v1/predict/team",
            "/api/v1/predict/all",
        ],
        "documentation": "/docs",
    }
# ============================================================
# PREDICTION HISTORY PERSISTENCE
# ============================================================

def save_prediction_history(
    ticket,
    prediction_type,
    predicted_priority=None,
    predicted_severity=None,
    sla_risk_level=None,
    sla_risk_score=None,
    assigned_team=None,
    confidence_score=None,
    model_name=None,
    model_version=None,
    additional_data=None,
):
    db = SessionLocal()

    try:
        ticket_text = ticket.ticket_text or ""

        text_hash = hashlib.sha256(
            ticket_text.encode("utf-8")
        ).hexdigest()

        record = PredictionRecord(
            ticket_id=generate_ticket_id(
                ticket.ticket_id
            ),
            prediction_type=prediction_type,
            predicted_priority=predicted_priority,
            predicted_severity=predicted_severity,
            sla_risk_level=sla_risk_level,
            sla_risk_score=sla_risk_score,
            assigned_team=assigned_team,
            confidence_score=confidence_score,
            model_name=model_name,
            model_version=model_version,
            ticket_text_hash=text_hash,
            ticket_text_length=len(ticket_text),
            additional_data=additional_data or {},
        )

        db.add(record)
        db.commit()

        print(
            f"[HISTORY] Saved {prediction_type} "
            f"prediction for ticket "
            f"{record.ticket_id}"
        )

        return True

    except Exception as error:
        db.rollback()

        print(
            "[HISTORY ERROR] Prediction history "
            f"save failed: {error}"
        )

        return False

    finally:
        db.close()


# ============================================================
# 13. ML PRIORITY PREDICTION ENDPOINT
# ============================================================

@app.post(
    "/api/v1/predict/priority",
    summary='Predict ticket priority',
    description='Predicts the priority of a support ticket using the registered machine learning model. Requires an authorized role.',
    tags=["Predictions"],
    dependencies=[
        Depends(
            require_roles(
                "ADMIN",
                "SUPPORT_AGENT",
                "ANALYST"
            )
        )
    ],
)
def priority_prediction(
    ticket: TicketRequest,
):

    result = get_ml_priority(
        ticket
    )

    # --------------------------------------------------------
    # SAVE PRIORITY PREDICTION HISTORY
    # --------------------------------------------------------

    save_prediction_history(
        ticket=ticket,
        prediction_type="priority",
        predicted_priority=result["predicted_priority"],
        confidence_score=float(
            result["confidence"]
        ),
        model_name="registered_ml_priority",
        model_version=result["model_version"],
        additional_data={
            "prediction_source": result[
                "prediction_source"
            ],
            "probabilities": result.get(
                "probabilities",
                {},
            ),
        },
    )

    return PriorityResponse(
        ticket_id=result[
            "ticket_id"
        ],
        predicted_priority=result[
            "predicted_priority"
        ],
        confidence=float(
            result["confidence"]
        ),
        method="Registered Machine Learning model",
        model_version=result[
            "model_version"
        ],
        prediction_source=result[
            "prediction_source"
        ],
        probabilities=result.get(
            "probabilities",
            {},
        ),
        explanation=(
            "Priority predicted by the registered "
            "Machine Learning model. "
            f"Model version: {result['model_version']}."
        ),
    )


# ============================================================
# 14. SLA RISK ENDPOINT
# ============================================================

@app.post(
    "/api/v1/predict/sla-risk",
    summary='Predict SLA violation risk',
    description='Evaluates ticket SLA risk using priority, time progress, and workload information.',
    response_model=SLARiskResponse,
    tags=["Predictions"],
    dependencies=[Depends(require_roles("ADMIN", "SUPPORT_AGENT", "ANALYST"))],
)
def sla_risk_prediction(
    ticket: TicketRequest,
):

    # Use supplied priority if valid.
    # Otherwise obtain priority from ML.

    priority = validate_priority(
        ticket.priority
    )

    if priority is None:

        ml_result = get_ml_priority(
            ticket
        )

        priority = ml_result[
            "predicted_priority"
        ]

    risk = calculate_sla_risk(
        ticket,
        priority,
    )

    # --------------------------------------------------------
    # SAVE SLA RISK PREDICTION HISTORY
    # --------------------------------------------------------

    save_prediction_history(
        ticket=ticket,
        prediction_type="sla_risk",
        predicted_priority=priority,
        sla_risk_level=risk["risk_level"],
        sla_risk_score=float(risk["score"]),
        model_name="rule_based_sla_risk",
        additional_data={
            "time_progress_percentage": risk[
                "time_progress"
            ],
            "workload_percentage": risk[
                "workload"
            ],
            "explanation": risk[
                "explanation"
            ],
        },
    )

    return SLARiskResponse(
        ticket_id=generate_ticket_id(
            ticket.ticket_id
        ),
        sla_risk_score=risk[
            "score"
        ],
        risk_level=risk[
            "risk_level"
        ],
        time_progress_percentage=risk[
            "time_progress"
        ],
        workload_percentage=risk[
            "workload"
        ],
        explanation=risk[
            "explanation"
        ],
    )


# ============================================================
# 15. TEAM ROUTING ENDPOINT
# ============================================================

@app.post(
    "/api/v1/predict/team",
    summary='Recommend support team',
    description='Recommends a support team based on ticket content, priority, and SLA risk.',
    response_model=RoutingResponse,
    tags=["Predictions"],
    dependencies=[Depends(require_roles("ADMIN", "SUPPORT_AGENT", "ANALYST"))],
)
def team_routing_prediction(
    ticket: TicketRequest,
):

    # Use supplied priority or ML priority
    priority = validate_priority(
        ticket.priority
    )

    if priority is None:

        ml_result = get_ml_priority(
            ticket
        )

        priority = ml_result[
            "predicted_priority"
        ]

    # Calculate SLA risk
    risk = calculate_sla_risk(
        ticket,
        priority,
    )

    # Route ticket
    routing = recommend_team(
        ticket.ticket_text,
        priority,
        risk["risk_level"],
    )

    # --------------------------------------------------------
    # SAVE TEAM ROUTING PREDICTION HISTORY
    # --------------------------------------------------------

    save_prediction_history(
        ticket=ticket,
        prediction_type="team_routing",
        predicted_priority=priority,
        sla_risk_level=risk["risk_level"],
        sla_risk_score=float(risk["score"]),
        assigned_team=routing["team"],
        confidence_score=float(
            routing["confidence"]
        ),
        model_name="rule_based_team_routing",
        additional_data={
            "alternative_team": routing[
                "alternative"
            ],
            "routing_confidence": routing[
                "confidence"
            ],
            "routing_explanation": routing[
                "explanation"
            ],
        },
    )

    return RoutingResponse(
        ticket_id=generate_ticket_id(
            ticket.ticket_id
        ),
        recommended_team=routing[
            "team"
        ],
        alternative_team=routing[
            "alternative"
        ],
        routing_confidence=routing[
            "confidence"
        ],
        explanation=routing[
            "explanation"
        ],
    )


# ============================================================
# 16. COMPLETE TICKET ANALYSIS ENDPOINT
# ============================================================

@app.post(
    "/api/v1/predict/all",
    summary='Analyze ticket completely',
    description='Provides integrated ticket analysis including priority prediction, SLA risk, and team routing.',
    response_model=IntegratedResponse,
    tags=["Predictions"],
    dependencies=[Depends(require_roles("ADMIN", "SUPPORT_AGENT", "ANALYST"))],
)
def complete_ticket_analysis(
    ticket: TicketRequest,
):

    # --------------------------------------------------------
    # PRIORITY - MACHINE LEARNING
    # --------------------------------------------------------

    priority_result = get_ml_priority(
        ticket
    )

    priority = priority_result[
        "predicted_priority"
    ]

    priority_confidence = float(
        priority_result[
            "confidence"
        ]
    )

    # --------------------------------------------------------
    # SLA RISK - RULE-BASED
    # --------------------------------------------------------

    risk = calculate_sla_risk(
        ticket,
        priority,
    )

    # --------------------------------------------------------
    # TEAM ROUTING - RULE-BASED
    # --------------------------------------------------------

    routing = recommend_team(
        ticket.ticket_text,
        priority,
        risk["risk_level"],
    )

    # --------------------------------------------------------
    # EXPLANATION
    # --------------------------------------------------------

    explanation = (
        "Priority analysis: Registered ML model predicted "
        f"{priority} with confidence "
        f"{priority_confidence:.4f}. "
        f"Model version: {priority_result['model_version']}. "
        "SLA analysis: "
        + risk["explanation"]
        + " Routing analysis: "
        + routing["explanation"]
    )

    # --------------------------------------------------------
    # RESPONSE
    # --------------------------------------------------------

        # --------------------------------------------------------
    # SAVE INTEGRATED PREDICTION HISTORY
    # --------------------------------------------------------

    save_prediction_history(
        ticket=ticket,
        prediction_type="integrated",
        predicted_priority=priority,
        sla_risk_level=risk["risk_level"],
        sla_risk_score=float(risk["score"]),
        assigned_team=routing["team"],
        confidence_score=priority_confidence,
        model_name="registered_ml_priority_and_rules",
        model_version=priority_result["model_version"],
        additional_data={
            "prediction_source": priority_result[
                "prediction_source"
            ],
            "priority_probabilities": priority_result.get(
                "probabilities",
                {},
            ),
            "alternative_team": routing["alternative"],
            "routing_confidence": routing["confidence"],
            "explanation": explanation,
        },
    )

    return IntegratedResponse(
        ticket_id=priority_result[
            "ticket_id"
        ],
        predicted_priority=priority,
        priority_confidence=priority_confidence,
        priority_model_version=priority_result[
            "model_version"
        ],
        priority_prediction_source=priority_result[
            "prediction_source"
        ],
        priority_probabilities=priority_result.get(
            "probabilities",
            {},
        ),
        sla_risk_score=risk[
            "score"
        ],
        sla_risk_level=risk[
            "risk_level"
        ],
        recommended_team=routing[
            "team"
        ],
        alternative_team=routing[
            "alternative"
        ],
        routing_confidence=routing[
            "confidence"
        ],
        explanation=explanation,
        method=(
            "ML priority prediction + "
            "rule-based SLA risk + "
            "rule-based team routing"
        ),
        timestamp=datetime.now().isoformat(),
    )


# ============================================================
# MODULE 36 - API METADATA ENDPOINT
# ============================================================

@app.get(
    "/api/v1/metadata",

    description='Returns metadata describing the API and its capabilities.',
    tags=["System"],
    summary="Get API metadata",
)
def get_api_metadata():
    return api_metadata()

# ============================================================
# MODULE 39 - PREDICTION HISTORY ROUTER
# ============================================================

app.include_router(
    prediction_history_router
)

# ============================================================
# MODULE 47 - API MONITORING ENDPOINTS
# ============================================================

@app.get(
    "/api/v1/monitoring/metrics",
    summary='Get monitoring metrics',
    description='Returns application monitoring and request metrics.',
    tags=["Monitoring"],
    dependencies=[Depends(require_roles("ADMIN", "ANALYST"))],
)
def get_monitoring_metrics():

    """
    Return API monitoring metrics.
    """

    return metrics_store.get_metrics()


@app.post(
    "/api/v1/monitoring/reset",
    summary='Reset monitoring metrics',
    description="Resets the application's monitoring metrics.",
    tags=["Monitoring"],
    dependencies=[Depends(require_roles("ADMIN"))],
)
def reset_monitoring_metrics():

    """
    Reset monitoring counters.

    Intended for development and testing.
    """

    metrics_store.reset()

    return {
        "message": "Monitoring metrics reset successfully.",
        "status": "success",
        "metrics": metrics_store.get_metrics(),
    }
