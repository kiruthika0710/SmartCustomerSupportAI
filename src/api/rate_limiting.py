
"""
MODULE 34
API RATE LIMITING AND ABUSE PROTECTION

Features:
- IP-based request rate limiting
- General API request limit
- Prediction endpoint limit
- HTTP 429 Too Many Requests
- Rate-limit response headers
- Retry-After header
- Configurable limits
- In-memory tracking

IMPORTANT:
This implementation is suitable for a single-instance project demo.
For multi-worker or production deployment, use shared storage
such as Redis for distributed rate limiting.
"""

import time

from collections import defaultdict, deque


# ============================================================
# 1. RATE LIMIT CONFIGURATION
# ============================================================

# Limits are:
# (maximum requests, time window in seconds)

GENERAL_LIMIT = (
    60,
    60,
)

PREDICTION_LIMIT = (
    20,
    60,
)

# Prediction endpoints receive stricter limits.
PREDICTION_PATHS = {
    "/api/v1/predict/priority",
    "/api/v1/predict/sla-risk",
    "/api/v1/predict/team",
    "/api/v1/predict/all",
}


# ============================================================
# 2. RATE LIMIT STORAGE
# ============================================================

# Stores request timestamps.
#
# Structure:
# {
#     (client_ip, route_group): deque([timestamps])
# }
#
# Each client is tracked separately.

REQUEST_HISTORY = defaultdict(
    deque
)


# ============================================================
# 3. RATE LIMITING ASGI MIDDLEWARE
# ============================================================

class RateLimitMiddleware:

    """
    IP-based rate limiting middleware.

    Prediction endpoints:
        20 requests per minute per IP.

    Other endpoints:
        60 requests per minute per IP.

    Exceeded limit:
        HTTP 429 Too Many Requests.
    """

    def __init__(
        self,
        app,
    ):

        self.app = app

    # --------------------------------------------------------
    # DETERMINE CLIENT IP
    # --------------------------------------------------------

    @staticmethod
    def get_client_ip(
        scope,
    ):

        client = scope.get(
            "client"
        )

        if client:

            return str(
                client[0]
            )

        return "unknown"

    # --------------------------------------------------------
    # DETERMINE LIMIT FOR PATH
    # --------------------------------------------------------

    @staticmethod
    def get_limit(
        path,
    ):

        if path in PREDICTION_PATHS:

            return PREDICTION_LIMIT

        return GENERAL_LIMIT

    # --------------------------------------------------------
    # BUILD JSON ERROR RESPONSE
    # --------------------------------------------------------

    @staticmethod
    async def send_rate_limit_response(
        send,
        limit,
        remaining,
        reset_timestamp,
        retry_after,
    ):

        body = (
            b'{"detail":"Rate limit exceeded. '
            b'Please try again later."}'
        )

        headers = [
            (
                b"content-type",
                b"application/json",
            ),
            (
                b"content-length",
                str(len(body)).encode(),
            ),
            (
                b"x-ratelimit-limit",
                str(limit).encode(),
            ),
            (
                b"x-ratelimit-remaining",
                str(remaining).encode(),
            ),
            (
                b"x-ratelimit-reset",
                str(
                    int(reset_timestamp)
                ).encode(),
            ),
            (
                b"retry-after",
                str(
                    max(
                        1,
                        int(retry_after),
                    )
                ).encode(),
            ),
        ]

        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": headers,
            }
        )

        await send(
            {
                "type": "http.response.body",
                "body": body,
            }
        )

    # --------------------------------------------------------
    # ASGI REQUEST PROCESSING
    # --------------------------------------------------------

    async def __call__(
        self,
        scope,
        receive,
        send,
    ):

        # Only apply limits to HTTP requests.
        if scope["type"] != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        # ----------------------------------------------------
        # REQUEST INFORMATION
        # ----------------------------------------------------

        path = scope.get(
            "path",
            "/",
        )

        client_ip = (
            self.get_client_ip(
                scope
            )
        )

        limit, window_seconds = (
            self.get_limit(
                path
            )
        )

        # Use a separate bucket for each route group.
        route_group = (
            "prediction"
            if path in PREDICTION_PATHS
            else "general"
        )

        storage_key = (
            client_ip,
            route_group,
        )

        current_time = time.time()

        request_timestamps = (
            REQUEST_HISTORY[
                storage_key
            ]
        )

        # ----------------------------------------------------
        # REMOVE EXPIRED REQUESTS
        # ----------------------------------------------------

        cutoff_time = (
            current_time
            - window_seconds
        )

        while (
            request_timestamps
            and request_timestamps[0]
            <= cutoff_time
        ):

            request_timestamps.popleft()

        # ----------------------------------------------------
        # CHECK REQUEST LIMIT
        # ----------------------------------------------------

        if len(
            request_timestamps
        ) >= limit:

            oldest_timestamp = (
                request_timestamps[0]
            )

            reset_timestamp = (
                oldest_timestamp
                + window_seconds
            )

            retry_after = (
                reset_timestamp
                - current_time
            )

            await self.send_rate_limit_response(
                send=send,
                limit=limit,
                remaining=0,
                reset_timestamp=reset_timestamp,
                retry_after=retry_after,
            )

            return

        # ----------------------------------------------------
        # ACCEPT REQUEST
        # ----------------------------------------------------

        request_timestamps.append(
            current_time
        )

        remaining = (
            limit
            - len(
                request_timestamps
            )
        )

        reset_timestamp = (
            request_timestamps[0]
            + window_seconds
        )

        # ----------------------------------------------------
        # ADD RATE LIMIT HEADERS
        # ----------------------------------------------------

        async def send_with_headers(
            message,
        ):

            if (
                message["type"]
                == "http.response.start"
            ):

                headers = list(
                    message.get(
                        "headers",
                        [],
                    )
                )

                headers.extend(
                    [
                        (
                            b"x-ratelimit-limit",
                            str(
                                limit
                            ).encode(),
                        ),
                        (
                            b"x-ratelimit-remaining",
                            str(
                                remaining
                            ).encode(),
                        ),
                        (
                            b"x-ratelimit-reset",
                            str(
                                int(
                                    reset_timestamp
                                )
                            ).encode(),
                        ),
                    ]
                )

                message = {
                    **message,
                    "headers": headers,
                }

            await send(
                message
            )

        # ----------------------------------------------------
        # CALL APPLICATION
        # ----------------------------------------------------

        await self.app(
            scope,
            receive,
            send_with_headers,
        )
