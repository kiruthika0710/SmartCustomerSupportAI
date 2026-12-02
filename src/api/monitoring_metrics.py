"""
MODULE 47
API MONITORING & METRICS

Features:
- Total request count
- Successful request count
- Failed request count
- HTTP status-code distribution
- Endpoint request count
- Endpoint-level latency statistics
- Average latency
- Minimum latency
- Maximum latency
- Error rate
- Thread-safe metrics storage

This is an in-memory monitoring system for the project demo.
Metrics reset when the application restarts.
"""

import time
import threading

from collections import defaultdict


# ============================================================
# 1. METRICS STORAGE
# ============================================================

class MetricsStore:

    """
    Thread-safe storage for API monitoring metrics.
    """

    def __init__(self):

        self._lock = threading.Lock()

        self.reset()

    # --------------------------------------------------------
    # RESET METRICS
    # --------------------------------------------------------

    def reset(self):

        with self._lock:

            self.total_requests = 0

            self.successful_requests = 0

            self.failed_requests = 0

            self.status_codes = defaultdict(int)

            self.endpoint_requests = defaultdict(int)

            self.endpoint_successes = defaultdict(int)

            self.endpoint_failures = defaultdict(int)

            self.endpoint_latency_total = defaultdict(float)

            self.endpoint_latency_min = defaultdict(
                lambda: float("inf")
            )

            self.endpoint_latency_max = defaultdict(float)

            self.total_latency_ms = 0.0

            self.minimum_latency_ms = float("inf")

            self.maximum_latency_ms = 0.0

            self.start_time = time.time()

    # --------------------------------------------------------
    # RECORD REQUEST
    # --------------------------------------------------------

    def record_request(
        self,
        endpoint,
        status_code,
        latency_ms,
    ):

        with self._lock:

            self.total_requests += 1

            self.status_codes[
                str(status_code)
            ] += 1

            self.endpoint_requests[
                endpoint
            ] += 1

            self.total_latency_ms += (
                latency_ms
            )

            self.minimum_latency_ms = min(
                self.minimum_latency_ms,
                latency_ms,
            )

            self.maximum_latency_ms = max(
                self.maximum_latency_ms,
                latency_ms,
            )

            self.endpoint_latency_total[
                endpoint
            ] += latency_ms

            self.endpoint_latency_min[
                endpoint
            ] = min(
                self.endpoint_latency_min.get(
                    endpoint,
                    float("inf"),
                ),
                latency_ms,
            )

            self.endpoint_latency_max[
                endpoint
            ] = max(
                self.endpoint_latency_max.get(
                    endpoint,
                    0.0,
                ),
                latency_ms,
            )

            # HTTP 2xx and 3xx are considered successful
            # application responses here.
            if 200 <= status_code < 400:

                self.successful_requests += 1

                self.endpoint_successes[
                    endpoint
                ] += 1

            else:

                self.failed_requests += 1

                self.endpoint_failures[
                    endpoint
                ] += 1

    # --------------------------------------------------------
    # GET METRICS SNAPSHOT
    # --------------------------------------------------------

    def get_metrics(self):

        with self._lock:

            current_time = time.time()

            uptime_seconds = (
                current_time
                - self.start_time
            )

            if self.total_requests > 0:

                average_latency = (
                    self.total_latency_ms
                    / self.total_requests
                )

            else:

                average_latency = 0.0

            if self.total_requests > 0:

                error_rate = (
                    self.failed_requests
                    / self.total_requests
                    * 100
                )

                success_rate = (
                    self.successful_requests
                    / self.total_requests
                    * 100
                )

            else:

                error_rate = 0.0

                success_rate = 0.0

            if self.total_requests > 0:

                minimum_latency = (
                    self.minimum_latency_ms
                )

            else:

                minimum_latency = 0.0

            # ------------------------------------------------
            # ENDPOINT STATISTICS
            # ------------------------------------------------

            endpoint_metrics = {}

            for endpoint in (
                self.endpoint_requests
            ):

                request_count = (
                    self.endpoint_requests[
                        endpoint
                    ]
                )

                if request_count > 0:

                    endpoint_average = (
                        self.endpoint_latency_total[
                            endpoint
                        ]
                        / request_count
                    )

                else:

                    endpoint_average = 0.0

                endpoint_metrics[
                    endpoint
                ] = {
                    "requests": (
                        request_count
                    ),

                    "successful_requests": (
                        self.endpoint_successes.get(
                            endpoint,
                            0,
                        )
                    ),

                    "failed_requests": (
                        self.endpoint_failures.get(
                            endpoint,
                            0,
                        )
                    ),

                    "average_latency_ms": round(
                        endpoint_average,
                        2,
                    ),

                    "min_latency_ms": round(
                        self.endpoint_latency_min.get(
                            endpoint,
                            0.0,
                        ),
                        2,
                    ),

                    "max_latency_ms": round(
                        self.endpoint_latency_max.get(
                            endpoint,
                            0.0,
                        ),
                        2,
                    ),
                }

            # ------------------------------------------------
            # RETURN SNAPSHOT
            # ------------------------------------------------

            return {
                "monitoring_status": "active",

                "uptime_seconds": round(
                    uptime_seconds,
                    2,
                ),

                "total_requests": (
                    self.total_requests
                ),

                "successful_requests": (
                    self.successful_requests
                ),

                "failed_requests": (
                    self.failed_requests
                ),

                "success_rate_percent": round(
                    success_rate,
                    2,
                ),

                "error_rate_percent": round(
                    error_rate,
                    2,
                ),

                "average_latency_ms": round(
                    average_latency,
                    2,
                ),

                "minimum_latency_ms": round(
                    minimum_latency,
                    2,
                ),

                "maximum_latency_ms": round(
                    self.maximum_latency_ms,
                    2,
                ),

                "status_code_distribution": (
                    dict(
                        self.status_codes
                    )
                ),

                "endpoint_metrics": (
                    endpoint_metrics
                ),
            }


# ============================================================
# 2. GLOBAL METRICS INSTANCE
# ============================================================

metrics_store = MetricsStore()


# ============================================================
# 3. MONITORING MIDDLEWARE
# ============================================================

class MetricsMiddleware:

    """
    ASGI middleware for API metrics collection.

    Records:
    - Request endpoint
    - HTTP status code
    - Request latency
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

        # Ignore non-HTTP traffic.
        if scope.get(
            "type"
        ) != "http":

            await self.app(
                scope,
                receive,
                send,
            )

            return

        # ----------------------------------------------------
        # REQUEST INFORMATION
        # ----------------------------------------------------

        endpoint = scope.get(
            "path",
            "/",
        )

        start_time = (
            time.perf_counter()
        )

        status_code = 500

        # ----------------------------------------------------
        # CAPTURE RESPONSE STATUS
        # ----------------------------------------------------

        async def send_wrapper(
            message,
        ):

            nonlocal status_code

            if (
                message.get(
                    "type"
                )
                == "http.response.start"
            ):

                status_code = (
                    message.get(
                        "status",
                        500,
                    )
                )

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

        except Exception:

            status_code = 500

            raise
        finally:

            # ------------------------------------------------
            # CALCULATE LATENCY
            # ------------------------------------------------

            end_time = time.perf_counter()

            latency_ms = (
                end_time - start_time
            ) * 1000

            # ------------------------------------------------
            # NORMALIZE ENDPOINT
            # ------------------------------------------------

            route = scope.get("route")

            route_path = getattr(
                route,
                "path",
                None,
            )

            if (
                isinstance(route_path, str)
                and route_path
            ):
                endpoint = route_path

            # ------------------------------------------------
            # RECORD METRICS
            # ------------------------------------------------

            metrics_store.record_request(
                endpoint=endpoint,
                status_code=status_code,
                latency_ms=latency_ms,
            )