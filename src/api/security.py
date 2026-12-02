"""
MODULE 35 - API SECURITY
API Key Authentication and Role-Based Access Control (RBAC)
"""

import os
import secrets
import logging
from typing import Callable
from src.core.config import settings
from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader
from fastapi import Request
from src.api.audit_logging import audit_event

# ============================================================
# 1. LOGGER
# ============================================================

logger = logging.getLogger("api.security")


# ============================================================
# 2. API KEY HEADER
# ============================================================

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


# ============================================================
# 3. ROLES
# ============================================================

ROLES = {
    "ADMIN",
    "SUPPORT_AGENT",
    "ANALYST",
}


# ============================================================
# 4. API KEY CONFIGURATION
# ============================================================

API_KEYS = {
    settings.api_key_admin.get_secret_value(): "ADMIN",
    settings.api_key_agent.get_secret_value(): "SUPPORT_AGENT",
    settings.api_key_analyst.get_secret_value(): "ANALYST",
}


# ============================================================
# 5. AUTHENTICATION
# ============================================================

def get_current_role(
    request: Request,
    api_key: str = Security(api_key_header),
) -> str:

    request_id = getattr(
        request.state,
        "request_id",
        request.headers.get("X-Request-ID"),
    )

    # --------------------------------------------------------
    # MISSING API KEY
    # --------------------------------------------------------

    if not api_key:

        audit_event(
            event="AUTHENTICATION_FAILURE",
            outcome="FAILURE",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=401,
            details={
                "reason": "Missing API key",
            },
        )

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key missing. Provide X-API-Key header.",
            headers={
                "WWW-Authenticate": "ApiKey"
            },
        )

    # --------------------------------------------------------
    # VALIDATE API KEY
    # --------------------------------------------------------

    for stored_key, role in API_KEYS.items():

        if secrets.compare_digest(
            api_key,
            stored_key,
        ):

            logger.info(
                "API authentication successful. Role=%s",
                role,
            )

            audit_event(
                event="AUTHENTICATION_SUCCESS",
                outcome="SUCCESS",
                request_id=request_id,
                role=role,
                method=request.method,
                path=request.url.path,
                status_code=200,
            )

            return role

    # --------------------------------------------------------
    # INVALID API KEY
    # --------------------------------------------------------

    logger.warning(
        "Invalid API key attempt."
    )

    audit_event(
        event="AUTHENTICATION_FAILURE",
        outcome="FAILURE",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=401,
        details={
            "reason": "Invalid API key",
        },
    )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API key.",
        headers={
            "WWW-Authenticate": "ApiKey"
        },
    )


# ============================================================
# 6. ROLE-BASED ACCESS CONTROL
# ============================================================

def require_roles(*allowed_roles: str) -> Callable:

    invalid_roles = set(allowed_roles) - ROLES

    if invalid_roles:
        raise ValueError(
            f"Invalid roles configured: {invalid_roles}"
        )

    def role_checker(
        request: Request = None,
        current_role: str = Security(get_current_role),
    ) -> str:

        if current_role not in allowed_roles:

            request_id = None

            if request is not None:

                request_id = getattr(
                    request.state,
                    "request_id",
                    request.headers.get("X-Request-ID"),
                )

            logger.warning(
                "Access denied. Role=%s. Required=%s",
                current_role,
                allowed_roles,
            )

            # Preserve security auditing for actual API requests.
            if request is not None:

                audit_event(
                    event="AUTHORIZATION_FAILURE",
                    outcome="FAILURE",
                    request_id=request_id,
                    role=current_role,
                    method=request.method,
                    path=request.url.path,
                    status_code=403,
                    details={
                        "required_roles": list(
                            allowed_roles
                        ),
                    },
                )

            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions.",
            )

        return current_role

    return role_checker
# ============================================================
# 7. SECURITY INFORMATION
# ============================================================

def get_security_information():

    return {
        "authentication": "API Key",
        "header": "X-API-Key",
        "roles": sorted(ROLES),

        "role_permissions": {
            "ADMIN": [
                "priority_prediction",
                "sla_risk_prediction",
                "team_routing",
                "integrated_prediction",
                "system_management",
            ],

            "SUPPORT_AGENT": [
                "priority_prediction",
                "sla_risk_prediction",
                "team_routing",
                "integrated_prediction",
            ],

            "ANALYST": [
                "priority_prediction",
                "sla_risk_prediction",
                "integrated_prediction",
                "analytics",
            ],
        },
    }


# ============================================================
# 8. MODULE EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("MODULE 35 - API SECURITY")
    print("=" * 70)

    print("\nAuthentication: API Key")
    print("Header: X-API-Key")

    print("\nAvailable roles:")

    for role in sorted(ROLES):
        print(f" - {role}")

    print("\nDevelopment API keys:")

    print("ADMIN:         dev-admin-key-change-me")
    print("SUPPORT_AGENT: dev-agent-key-change-me")
    print("ANALYST:       dev-analyst-key-change-me")

    print("\n[WARNING] Development keys are for local testing only.")

    print("\n[SUCCESS] Security module loaded.")