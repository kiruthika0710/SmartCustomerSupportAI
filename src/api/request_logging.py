"""
MODULE 49
STRUCTURED LOGGING & LOG MANAGEMENT

Features:
- Centralized logging configuration
- Configurable log levels
- Configurable log file path
- Configurable rotating file handler
- Structured key-value log messages
- Request ID context tracking
- Safe sensitive-data masking utility
- Console and file logging
- Duplicate-handler protection
- Request lifecycle logging
- Exception logging
- X-Request-ID response header

Privacy:
- Request bodies are NOT logged.
- Authorization headers are NOT logged.
- Query parameters are NOT logged.
- Sensitive fields can be masked before logging.

Configuration source:
    src.core.config
"""

import logging
import logging.handlers
import re
import time
import uuid

from contextvars import ContextVar
from pathlib import Path

from src.core.config import settings


# ============================================================
# 1. PROJECT PATHS & LOG CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_DIRECTORY = PROJECT_ROOT / "logs"

CONFIGURED_LOG_PATH = Path(settings.log_file)

if CONFIGURED_LOG_PATH.is_absolute():

    LOG_FILE = CONFIGURED_LOG_PATH

else:

    LOG_FILE = (
        PROJECT_ROOT
        / CONFIGURED_LOG_PATH
    )

LOG_DIRECTORY = LOG_FILE.parent


# ============================================================
# 2. REQUEST ID CONTEXT
# ============================================================

request_id_context = ContextVar(
    "request_id",
    default="N/A",
)


# ============================================================
# 3. SENSITIVE DATA MASKING
# ============================================================

SENSITIVE_KEYWORDS = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "access_key",
    "private_key",
    "credential",
)


MASKED_VALUE = "***REDACTED***"


def is_sensitive_key(key):

    """
    Determine whether a field name contains
    sensitive information.
    """

    normalized_key = (
        str(key)
        .lower()
        .replace("-", "_")
    )

    return any(
        keyword in normalized_key
        for keyword in SENSITIVE_KEYWORDS
    )


def mask_sensitive_data(data):

    """
    Recursively mask sensitive values.

    Sensitive dictionary values are masked, but
    nested dictionaries are preserved so that
    sensitive fields inside them can be masked
    individually.

    Supports:
    - Dictionaries
    - Lists
    - Tuples
    """

    if isinstance(data, dict):

        masked_data = {}

        for key, value in data.items():

            # Preserve containers so that nested
            # sensitive values can be masked.
            if isinstance(
                value,
                (dict, list, tuple),
            ):

                masked_data[key] = (
                    mask_sensitive_data(
                        value
                    )
                )

            elif is_sensitive_key(key):

                masked_data[key] = (
                    MASKED_VALUE
                )

            else:

                masked_data[key] = value

        return masked_data

    if isinstance(data, list):

        return [
            mask_sensitive_data(item)
            for item in data
        ]

    if isinstance(data, tuple):

        return tuple(
            mask_sensitive_data(item)
            for item in data
        )

    return data


# ============================================================
# 4. STRUCTURED LOG FORMATTER
# ============================================================

class RequestIDFormatter(
    logging.Formatter
):

    """
    Formatter that injects the current
    request ID into every log record.
    """

    def format(self, record):

        record.request_id = (
            request_id_context.get()
        )

        return super().format(
            record
        )


# ============================================================
# 5. CENTRALIZED LOGGER
# ============================================================

LOGGER_NAME = (
    "smart_customer_support.api"
)

logger = logging.getLogger(
    LOGGER_NAME
)


# ============================================================
# 6. LOGGING CONFIGURATION
# ============================================================

def configure_logging():

    """
    Configure console and rotating-file logging
    using centralized application settings.

    Configuration:
    - Log level
    - Log file location
    - Maximum log file size
    - Backup count

    Repeated calls do not create duplicate
    handlers.
    """

    configured_level = getattr(
        logging,
        settings.log_level,
    )

    logger.setLevel(
        configured_level
    )

    logger.propagate = False

    # --------------------------------------------------------
    # DUPLICATE HANDLER PROTECTION
    # --------------------------------------------------------

    if logger.handlers:

        return logger

    # --------------------------------------------------------
    # CREATE LOG DIRECTORY
    # --------------------------------------------------------

    LOG_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # FORMATTER
    # --------------------------------------------------------

    formatter = RequestIDFormatter(
        fmt=(
            "%(asctime)s | "
            "%(levelname)-8s | "
            "Request ID: %(request_id)s | "
            "%(message)s"
        ),
        datefmt=(
            "%Y-%m-%d %H:%M:%S"
        ),
    )

    # --------------------------------------------------------
    # CONSOLE HANDLER
    # --------------------------------------------------------

    console_handler = (
        logging.StreamHandler()
    )

    console_handler.setLevel(
        configured_level
    )

    console_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        console_handler
    )

    # --------------------------------------------------------
    # ROTATING FILE HANDLER
    # --------------------------------------------------------

    file_handler = (
        logging.handlers.RotatingFileHandler(
            filename=LOG_FILE,
            maxBytes=(
                settings.log_max_bytes
            ),
            backupCount=(
                settings.log_backup_count
            ),
            encoding="utf-8",
        )
    )

    file_handler.setLevel(
        configured_level
    )

    file_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        file_handler
    )

    # --------------------------------------------------------
    # INITIALIZATION MESSAGE
    # --------------------------------------------------------

    logger.info(
        (
            "LOGGING INITIALIZED | "
            "Level=%s | "
            "File=%s | "
            "MaxBytes=%s | "
            "BackupCount=%s"
        ),
        settings.log_level,
        LOG_FILE,
        settings.log_max_bytes,
        settings.log_backup_count,
    )

    return logger


# Initialize logging.
configure_logging()


# ============================================================
# 7. PURE ASGI REQUEST LOGGING MIDDLEWARE
# ============================================================

class RequestLoggingMiddleware:

    """
    Pure ASGI request logging middleware.

    Logs:
    - HTTP method
    - Request path
    - HTTP status code
    - Execution duration
    - Request ID

    Adds:
    - X-Request-ID response header

    Privacy protections:
    - Does not log request body.
    - Does not log authorization headers.
    - Does not log query parameters.
    """

    def __init__(
        self,
        app,
    ):

        self.app = app

    async def __call__(
        self,
        scope,
        receive,
        send,
    ):

        # ----------------------------------------------------
        # NON-HTTP REQUESTS
        # ----------------------------------------------------

        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        # ----------------------------------------------------
        # REQUEST INITIALIZATION
        # ----------------------------------------------------

        request_id = str(
            uuid.uuid4()
        )

        context_token = (
            request_id_context.set(
                request_id
            )
        )

        start_time = (
            time.perf_counter()
        )

        method = scope.get(
            "method",
            "UNKNOWN",
        )

        # Log path only. Never log the query string.
        path = scope.get(
            "path",
            "/",
        )

        status_code = 500

        logger.info(
            (
                "REQUEST START | "
                "Method=%s | "
                "Path=%s"
            ),
            method,
            path,
        )

        # ----------------------------------------------------
        # RESPONSE INTERCEPTION
        # ----------------------------------------------------

        async def send_wrapper(
            message,
        ):

            nonlocal status_code

            if (
                message["type"]
                == "http.response.start"
            ):

                status_code = (
                    message.get(
                        "status",
                        500,
                    )
                )

                headers = list(
                    message.get(
                        "headers",
                        [],
                    )
                )

                # Remove existing request ID headers.
                headers = [
                    (key, value)
                    for key, value in headers
                    if key.lower()
                    != b"x-request-id"
                ]

                # Attach our request ID.
                headers.append(
                    (
                        b"x-request-id",
                        request_id.encode(
                            "utf-8"
                        ),
                    )
                )

                message = {
                    **message,
                    "headers": headers,
                }

            await send(
                message
            )

        # ----------------------------------------------------
        # PROCESS REQUEST
        # ----------------------------------------------------

        try:

            await self.app(
                scope,
                receive,
                send_wrapper,
            )

            duration_ms = (
                time.perf_counter()
                - start_time
            ) * 1000

            logger.info(
                (
                    "REQUEST COMPLETED | "
                    "Method=%s | "
                    "Path=%s | "
                    "Status=%s | "
                    "Duration=%.2f ms"
                ),
                method,
                path,
                status_code,
                duration_ms,
            )

        except Exception:

            duration_ms = (
                time.perf_counter()
                - start_time
            ) * 1000

            logger.exception(
                (
                    "REQUEST FAILED | "
                    "Method=%s | "
                    "Path=%s | "
                    "Duration=%.2f ms"
                ),
                method,
                path,
                duration_ms,
            )

            raise

        finally:

            # Restore previous request context.
            request_id_context.reset(
                context_token
            )