"""
MODULE 44
API HEALTH, READINESS & SYSTEM DIAGNOSTICS

Checks:
- API liveness
- Database connectivity
- ML model availability
- System readiness
- Component diagnostics
"""

import logging

from datetime import datetime, timezone

from src.database.database import database_health_check


logger = logging.getLogger("api.health")


# ============================================================
# 1. DATABASE HEALTH
# ============================================================

def check_database():

    try:

        result = database_health_check()

        if result["status"] == "healthy":

            return {
                "status": "healthy",
                "database": result.get("database"),
                "message": "Database connection successful."
            }

        logger.warning(
            "Database health check reported unhealthy."
        )

        return {
            "status": "unhealthy",
            "database": result.get("database"),
            "message": "Database connection unavailable."
        }

    except Exception as error:

        logger.error(
            "Database health check failed: %s",
            type(error).__name__
        )

        return {
            "status": "unhealthy",
            "database": "unknown",
            "message": "Database connection unavailable."
        }


# ============================================================
# 2. ML MODEL HEALTH
# ============================================================

def check_ml_model(
    model_loaded,
    model_name=None,
    model_version=None
):

    if model_loaded:

        return {
            "status": "healthy",
            "model_loaded": True,
            "model_name": model_name,
            "model_version": model_version
        }

    return {
        "status": "unavailable",
        "model_loaded": False,
        "model_name": None,
        "model_version": None
    }


# ============================================================
# 3. API LIVENESS
# ============================================================

def get_liveness():

    return {
        "status": "alive",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }


# ============================================================
# 4. API READINESS
# ============================================================

def get_readiness(
    model_loaded,
    model_name=None,
    model_version=None
):

    database_status = check_database()

    ml_status = check_ml_model(
        model_loaded=model_loaded,
        model_name=model_name,
        model_version=model_version
    )

    ready = (
        database_status["status"] == "healthy"
        and ml_status["status"] == "healthy"
    )

    return {
        "status": (
            "ready"
            if ready
            else "not_ready"
        ),

        "ready": ready,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "components": {
            "database": database_status,
            "ml_model": ml_status
        }
    }


# ============================================================
# 5. SYSTEM DIAGNOSTICS
# ============================================================

def get_system_diagnostics(
    model_loaded,
    model_name=None,
    model_version=None
):

    readiness = get_readiness(
        model_loaded=model_loaded,
        model_name=model_name,
        model_version=model_version
    )

    return {
        "application": (
            "Smart Customer Support API"
        ),

        "liveness": get_liveness(),

        "readiness": readiness,

        "components": readiness["components"]
    }


# ============================================================
# 6. MODULE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 75)

    print(
        "MODULE 44 - HEALTH & READINESS CHECKS"
    )

    print("=" * 75)

    print("\nLiveness:")

    print(get_liveness())

    print("\nDatabase Health:")

    print(check_database())

    print("\nML Model Health:")

    print(
        check_ml_model(
            model_loaded=False
        )
    )

    print("\nReadiness:")

    print(
        get_readiness(
            model_loaded=False
        )
    )

    print("\n[SUCCESS] Module 44 checks completed.")